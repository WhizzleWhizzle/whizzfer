#!/usr/bin/env python3
"""
Lossless Streaming Merger: S2S-OPSD r=16 LoRA (L24..L51) -> Meta Muse-Glimmer-1.5-30B BF16 Safetensors.

Key properties:
  - Streams ONE safetensors shard at a time (< 6 GB peak host RAM; runs cleanly on CPU or Colab A100/H100!).
  - Exact FP32 matmul accumulation: W_merged = BF16(FP32(W_base) + (alpha / r) * (FP32(B) @ FP32(A))).
  - Preserves ALL untouched tensors (L0..L23, embed_tokens, lm_head, norms, vision tower) byte-for-byte.
  - Copies all JSON/tokenizer/jinja metadata so the output directory is immediately ready for:
      1) ExLlamaV3 quantization (EXL3 2.55 bpw / 3.10 bpw -> TabbyAPI OpenEvals + Whizzfer mg2!)
      2) llama.cpp convert_hf_to_gguf.py + imatrix + sensitivity-aware GGUF (2.5 bpw / 3.1 bpw -> OpenEvals!)

Usage:
  python tools/merge_s2s_opsd.py \
      --base-dir /path/to/Muse-Glimmer-1.5-30B-BF16 \
      --lora-pt  /path/to/lora_s2s_opsd.pt \
      --out-dir  /path/to/Muse-Glimmer-1.5-30B-S2S-OPSD-BF16 \
      --alpha 32.0 --scale 1.0
"""
import argparse
import glob
import json
import os
import shutil
import time
import numpy as np


PROJ_MAP = {
    "q_proj":    "self_attn.q_proj.weight",
    "k_proj":    "self_attn.k_proj.weight",
    "v_proj":    "self_attn.v_proj.weight",
    "g_proj":    "self_attn.gate_proj.weight",
    "gate_proj": "self_attn.gate_proj.weight",
    "o_proj":    "self_attn.o_proj.weight",
    "mlp_gate":  "mlp.gate_proj.weight",
    "mlp_up":    "mlp.up_proj.weight",
    "mlp_down":  "mlp.down_proj.weight",
    "up_proj":   "mlp.up_proj.weight",
    "down_proj": "mlp.down_proj.weight",
}


def load_lora_dict(lora_pt_path: str):
    """Load PyTorch lora_s2s_opsd.pt into {hf_weight_name: (A_fp32, B_fp32)}."""
    import torch
    ckpt = torch.load(lora_pt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("lora", ckpt))
    pairs = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        # Parse layer index & projection name from PEFT or custom keys:
        # e.g. "layers.24.q_proj.A", "layers.24.mlp_gate.B",
        # or "model.language_model.layers.24.self_attn.q_proj.lora_A.weight"
        parts = k.split(".")
        l_idx = None
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                l_idx = int(parts[i + 1])
                rest = parts[i + 2:]
                break
        if l_idx is None:
            continue
        is_a = any(x in ("lora_A", "A", "lora_a") for x in rest)
        is_b = any(x in ("lora_B", "B", "lora_b") for x in rest)
        if not (is_a or is_b):
            continue
        clean = [x for x in rest if x not in ("lora_A", "lora_B", "A", "B", "lora_a", "lora_b", "default", "weight")]
        joined = ".".join(clean)
        if len(clean) == 1 and clean[0] in PROJ_MAP:
            suffix = PROJ_MAP[clean[0]]
        elif joined.startswith("self_attn.") or joined.startswith("mlp."):
            suffix = joined + ".weight"
        else:
            suffix = PROJ_MAP.get(joined, joined + ".weight")
        wname = f"model.language_model.layers.{l_idx}.{suffix}"
        entry = pairs.setdefault(wname, {})
        entry["A" if is_a else "B"] = v.detach().float()
    valid = {k: (v["A"], v["B"]) for k, v in pairs.items() if "A" in v and "B" in v}
    return valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True, help="HF BF16 Muse-Glimmer-1.5-30B directory")
    ap.add_argument("--lora-pt",  required=True, help="Path to lora_s2s_opsd.pt")
    ap.add_argument("--out-dir",  required=True, help="Output merged BF16 safetensors directory (may equal --base-dir with --in-place)")
    ap.add_argument("--alpha",    type=float, default=32.0, help="LoRA alpha (default 32.0)")
    ap.add_argument("--scale",    type=float, default=1.0,  help="Extra multiplier (default 1.0)")
    ap.add_argument("--in-place", action="store_true", help="Modify only LoRA-touched shards in-place (saves ~60 GB disk on Colab!)")
    ap.add_argument("--skip-vision", action="store_true", help="Drop vision_tower weights (ONLY for GGUF; keep vision for ExLlamaV3!)")
    ap.add_argument("--dry-run",  action="store_true", help="Verify key matching without writing output")
    args = ap.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    t0 = time.time()
    lora_map = load_lora_dict(args.lora_pt)
    print(f"[merge] Loaded {len(lora_map)} LoRA (A, B) pairs from {args.lora_pt}")
    if not lora_map:
        raise RuntimeError("No LoRA pairs found in checkpoint — check key format!")
    sample_k, (sA, sB) = next(iter(lora_map.items()))
    rank = sA.shape[0]
    eff_scale = (args.alpha / float(rank)) * args.scale
    print(f"[merge] Detected rank={rank}, alpha={args.alpha}, effective_scale={eff_scale:.4f} (sample: {sample_k} A={tuple(sA.shape)} B={tuple(sB.shape)})")

    if args.in_place:
        args.out_dir = args.base_dir
    os.makedirs(args.out_dir, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(args.base_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {args.base_dir}")

    # Fast index lookup for --in-place so untouched shards (L0..L23, embed, vision) are skipped in 0s!
    idx_in = os.path.join(args.base_dir, "model.safetensors.index.json")
    touched_shards = None
    if args.in_place and not args.skip_vision and os.path.isfile(idx_in):
        with open(idx_in, "r", encoding="utf-8") as fp:
            wm_in = json.load(fp).get("weight_map", {})
        touched_shards = {wm_in[k] for k in lora_map if k in wm_in}
        print(f"[merge] --in-place fast path: {len(touched_shards)}/{len(shards)} shards contain LoRA targets")

    matched = set()
    rel_deltas = []
    new_weight_map = {}
    total_bytes = 0

    for idx, spath in enumerate(shards, 1):
        fname = os.path.basename(spath)
        if touched_shards is not None and fname not in touched_shards:
            print(f"  [{idx}/{len(shards)}] {fname}: untouched (skipped in-place)")
            continue
        tensors = load_file(spath, device="cpu")
        out_tensors = {}
        n_merged_here = 0
        for name, w in tensors.items():
            if args.skip_vision and ("vision_tower" in name or "vision_adapter" in name or "vision_projection" in name):
                continue
            if name in lora_map:
                A, B = lora_map[name]
                # Verify orientation: W is [out_f, in_f], A is [r, in_f], B is [out_f, r]
                if B.shape[0] != w.shape[0] or A.shape[1] != w.shape[1]:
                    raise ValueError(f"Shape mismatch on {name}: W={tuple(w.shape)} A={tuple(A.shape)} B={tuple(B.shape)}")
                wf = w.float()
                delta = (B @ A) * eff_scale
                rel = float(delta.norm() / (wf.norm() + 1e-12))
                rel_deltas.append(rel)
                out_w = (wf + delta).to(w.dtype)
                if not torch.isfinite(out_w).all():
                    raise RuntimeError(f"Non-finite value produced while merging {name}!")
                out_tensors[name] = out_w
                matched.add(name)
                n_merged_here += 1
            else:
                out_tensors[name] = w
            new_weight_map[name] = fname
            total_bytes += out_tensors[name].numel() * out_tensors[name].element_size()

        print(f"  [{idx}/{len(shards)}] {fname}: {len(out_tensors)} tensors ({n_merged_here} merged)")
        if not args.dry_run and out_tensors:
            dst = os.path.join(args.out_dir, fname)
            if args.in_place:
                tmp = dst + ".tmp_merge"
                save_file(out_tensors, tmp)
                os.replace(tmp, dst)
            else:
                save_file(out_tensors, dst)

    missing = set(lora_map.keys()) - matched
    if missing:
        raise RuntimeError(f"{len(missing)}/{len(lora_map)} LoRA keys did not match base safetensors! First 5: {sorted(missing)[:5]}")
    print(f"[OK] ALL {len(matched)}/{len(lora_map)} LoRA matrices merged cleanly! "
          f"Mean rel delta = {np.mean(rel_deltas):.5f}, max = {np.max(rel_deltas):.5f}")

    if not args.dry_run and not args.in_place:
        # Write updated index + copy all non-safetensors metadata files
        idx_path = os.path.join(args.out_dir, "model.safetensors.index.json")
        with open(idx_path, "w", encoding="utf-8") as fp:
            json.dump({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, fp, indent=2)
        for fn in os.listdir(args.base_dir):
            if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
                continue
            src = os.path.join(args.base_dir, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(args.out_dir, fn))
        print(f"[DONE] Saved merged S2S-OPSD BF16 model ({total_bytes/1e9:.2f} GB) to {args.out_dir} in {time.time()-t0:.1f}s")
    elif not args.dry_run and args.in_place:
        print(f"[DONE] Merged S2S-OPSD LoRA in-place into {args.out_dir} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
