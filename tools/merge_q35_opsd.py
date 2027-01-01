#!/usr/bin/env python3
"""Lossless Streaming BF16 Merger for Qwen3.5-9B / pewdsiepie/Ajax-9B + Multi-LoRA (ajax-adapter + S2S-OPSD).

Merges one or more LoRA adapters (in .pt, .safetensors, or .gguf format) into a HuggingFace BF16
Qwen3.5-9B / Ajax-9B safetensors checkpoint with exact FP32 matmul accumulation, streaming one shard
at a time so host RAM stays low. The resulting BF16 folder is immediately ready for:
  1) ExLlamaV3 quantization -> Whizzfer q35 EXL3 backend
  2) llama.cpp convert_hf_to_gguf.py + quantization -> Whizzfer q35 GGUF backend

Usage:
  python tools/merge_q35_opsd.py \
      --base-dir /path/to/Ajax-9B-BF16 \
      --lora /path/to/ajax-adapter/adapter_model.safetensors:64.0:1.0 \
      --lora /path/to/lora_q35_s2s_opsd_r1.pt:32.0:1.0 \
      --out-dir /path/to/Ajax-9B-S2S-OPSD-BF16
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_q35_lora as conv  # noqa: E402


def load_adapter_spec(spec: str):
    """Parse 'path[:alpha[:scale]]' (handles Windows drive letters like F:\\foo\\bar.pt:32.0:1.0)."""
    # Split from the right on ':' only for numeric alpha/scale tokens
    parts = spec.rsplit(":", 2)
    alpha_ov = None
    scale = 1.0
    path = spec
    if len(parts) == 3:
        try:
            alpha_ov = float(parts[1])
            scale = float(parts[2])
            path = parts[0]
        except ValueError:
            pass
    if path == spec and len(spec.rsplit(":", 1)) == 2:
        p0, p1 = spec.rsplit(":", 1)
        try:
            alpha_ov = float(p1)
            path = p0
        except ValueError:
            pass

    ext = os.path.splitext(path)[1].lower()
    if ext == ".gguf":
        pairs, alpha = conv.load_from_gguf(path, alpha_ov if alpha_ov is not None else 64.0)
    elif ext == ".safetensors":
        pairs, alpha = conv.load_from_safetensors(path, alpha_ov if alpha_ov is not None else 64.0)
    else:
        pairs, alpha = conv.load_from_pt(path, alpha_ov if alpha_ov is not None else 32.0)
    if alpha_ov is not None:
        alpha = float(alpha_ov)
    return path, pairs, alpha, scale


def hf_weight_candidates(layer: int, mod_id: int):
    cname = conv.MOD_SPECS[mod_id][0]
    return [
        f"model.language_model.layers.{layer}.{cname}.weight",
        f"model.layers.{layer}.{cname}.weight",
    ]


def main():
    ap = argparse.ArgumentParser(description="Merge 1+ Qwen3.5 LoRAs (Ajax + S2S-OPSD) into BF16 safetensors")
    ap.add_argument("--base-dir", required=True, help="HF BF16 Qwen3.5-9B / Ajax-9B directory")
    ap.add_argument("--lora", action="append", required=True,
                    help="LoRA spec path[:alpha[:scale]] (repeatable to compose ajax-adapter + s2s-opsd!)")
    ap.add_argument("--out-dir", required=True, help="Output merged BF16 safetensors directory")
    ap.add_argument("--dry-run", action="store_true", help="Verify matching without writing files")
    args = ap.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    t0 = time.time()
    # Map hf_weight_name -> list of (A_f32, B_f32, eff_scale, tag)
    merge_plan = {}
    for spec in args.lora:
        path, pairs, alpha, scale = load_adapter_spec(spec)
        tag = os.path.basename(path)
        n_mod = 0
        for (layer, mod_id), d in pairs.items():
            A = d["A"].astype(np.float32)
            B = d["B"].astype(np.float32)
            _, exp_in, exp_out = conv.MOD_SPECS[mod_id]
            if A.shape[1] != exp_in and A.shape[0] == exp_in:
                A = A.T
            if B.shape[0] != exp_out and B.shape[1] == exp_out:
                B = B.T
            rank = A.shape[0]
            eff_scale = (alpha / float(rank)) * scale
            for cand in hf_weight_candidates(layer, mod_id):
                merge_plan.setdefault(cand, []).append((A, B, eff_scale, tag))
            n_mod += 1
        print(f"[merge_q35] Queued {tag}: {n_mod} modules (alpha={alpha:.1f}, scale={scale:.3f})")

    shards = sorted(glob.glob(os.path.join(args.base_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {args.base_dir}")
    if not args.dry_run:
        os.makedirs(args.out_dir, exist_ok=True)

    matched = set()
    rel_deltas = []
    new_wm = {}
    total_bytes = 0
    for idx, spath in enumerate(shards, 1):
        fname = os.path.basename(spath)
        tensors = load_file(spath, device="cpu")
        out_tensors = {}
        n_merged = 0
        for name, w in tensors.items():
            if name in merge_plan:
                wf = w.float()
                delta_tot = torch.zeros_like(wf)
                for A, B, eff_scale, tag in merge_plan[name]:
                    tA = torch.from_numpy(A)
                    tB = torch.from_numpy(B)
                    if tB.shape[0] != wf.shape[0] or tA.shape[1] != wf.shape[1]:
                        raise ValueError(f"Shape mismatch on {name} ({tag}): W={tuple(wf.shape)} A={tuple(tA.shape)} B={tuple(tB.shape)}")
                    delta_tot.addmm_(tB, tA, alpha=eff_scale)
                rel = float(delta_tot.norm() / (wf.norm() + 1e-12))
                rel_deltas.append(rel)
                out_w = (wf + delta_tot).to(w.dtype)
                if not torch.isfinite(out_w).all():
                    raise RuntimeError(f"Non-finite value produced on {name}!")
                out_tensors[name] = out_w
                matched.add(name)
                n_merged += 1
            else:
                out_tensors[name] = w
            new_wm[name] = fname
            total_bytes += out_tensors[name].numel() * out_tensors[name].element_size()
        print(f"  [{idx}/{len(shards)}] {fname}: {len(out_tensors)} tensors ({n_merged} merged)")
        if not args.dry_run:
            save_file(out_tensors, os.path.join(args.out_dir, fname))

    print(f"[merge_q35] Merged {len(matched)} weight matrices | mean rel delta={np.mean(rel_deltas) if rel_deltas else 0:.5f}")
    if not args.dry_run:
        with open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as fp:
            json.dump({"metadata": {"total_size": total_bytes}, "weight_map": new_wm}, fp, indent=2)
        for fn in os.listdir(args.base_dir):
            if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
                continue
            src = os.path.join(args.base_dir, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(args.out_dir, fn))
        print(f"[merge_q35] Done ({total_bytes/1e9:.2f} GB) in {time.time()-t0:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
