#!/usr/bin/env python3
"""Convert Qwen3.5-9B / Ajax-9B LoRA checkpoints to Whizzfer q35 FP16 binary (q35_lora.bin).

Supports ALL three input formats with ZERO PyTorch dependency (stdlib + numpy only):
  1. S2S-OPSD PyTorch checkpoints (*.pt): keys like "L16.linear_attn.in_proj_qkv.A" / ".B"
  2. HuggingFace PEFT adapters (*.safetensors + optional adapter_config.json):
     keys like "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"
  3. llama.cpp GGUF LoRA adapters (*.gguf, e.g., pewdsiepie/Ajax-9B-GGUF/ajax-adapter-f32.gguf):
     keys like "blk.0.attn_qkv.weight.lora_a" / ".lora_b"

Usage:
  python tools/convert_q35_lora.py <input.{pt|safetensors|gguf}> <output.bin> [--alpha 32.0]
"""
import argparse
import io
import json
import os
import pickle
import re
import struct
import sys
import zipfile
import numpy as np

Q35L_MAGIC = 0x4C353351  # "Q35L"
Q35L_VERSION = 1

# (mod_id, canonical_name, in_f, out_f)
MOD_SPECS = {
    0:  ("linear_attn.in_proj_qkv", 4096,  8192),
    1:  ("linear_attn.in_proj_z",   4096,  4096),
    2:  ("linear_attn.in_proj_a",   4096,    32),
    3:  ("linear_attn.in_proj_b",   4096,    32),
    4:  ("linear_attn.out_proj",    4096,  4096),
    5:  ("self_attn.q_proj",        4096,  8192),
    6:  ("self_attn.k_proj",        4096,  1024),
    7:  ("self_attn.v_proj",        4096,  1024),
    8:  ("self_attn.o_proj",        4096,  4096),
    9:  ("mlp.gate_proj",           4096, 12288),
    10: ("mlp.up_proj",             4096, 12288),
    11: ("mlp.down_proj",          12288,  4096),
}

NAME_TO_MOD = {
    # HF / S2S-OPSD names
    "linear_attn.in_proj_qkv": 0, "in_proj_qkv": 0,
    "linear_attn.in_proj_z":   1, "in_proj_z":   1,
    "linear_attn.in_proj_a":   2, "in_proj_a":   2,
    "linear_attn.in_proj_b":   3, "in_proj_b":   3,
    "linear_attn.out_proj":    4, "out_proj":    4,
    "self_attn.q_proj":        5, "q_proj":      5,
    "self_attn.k_proj":        6, "k_proj":      6,
    "self_attn.v_proj":        7, "v_proj":      7,
    "self_attn.o_proj":        8, "o_proj":      8,
    "mlp.gate_proj":           9, "gate_proj":   9,
    "mlp.up_proj":            10, "up_proj":    10,
    "mlp.down_proj":          11, "down_proj":  11,
    # GGUF llama.cpp names
    "attn_qkv":    0,
    "attn_gate":   1,
    "ssm_alpha":   2,
    "ssm_beta":    3,
    "ssm_out":     4,
    "attn_q":      5,
    "attn_k":      6,
    "attn_v":      7,
    "attn_output": 8,
    "ffn_gate":    9,
    "ffn_up":     10,
    "ffn_down":   11,
}

# ---- Zero-PyTorch ZIP+pickle reader ----
DTYPE_MAP = {
    "FloatStorage":    (np.float32, 4),
    "HalfStorage":     (np.float16, 2),
    "BFloat16Storage": (None, 2),
    "DoubleStorage":   (np.float64, 8),
}


class StorageStub:
    def __init__(self, key, dtype_name, numel):
        self.key = key
        self.dtype_name = dtype_name
        self.numel = numel


class TensorStub:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage
        self.offset = offset
        self.size = tuple(size)
        self.stride = tuple(stride)


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
    return TensorStub(storage, storage_offset, size, stride)


def _rebuild_tensor(storage, storage_offset, size, stride):
    return TensorStub(storage, storage_offset, size, stride)


class TorchZipUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_tensor":
            return _rebuild_tensor
        if module == "collections" and name == "OrderedDict":
            return dict
        if module == "torch" and name in DTYPE_MAP:
            return name
        return super().find_class(module, name)

    def persistent_load(self, pid):
        assert pid[0] == "storage", f"unexpected persistent_load: {pid}"
        _, stype, key, _loc, numel = pid
        return StorageStub(str(key), str(stype), int(numel))


def _bf16_bytes_to_f32(raw: bytes, count: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16, count=count)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _read_pt_tensor_f16(zf: zipfile.ZipFile, prefix: str, ts: TensorStub) -> np.ndarray:
    raw = zf.read(f"{prefix}/data/{ts.storage.key}")
    if ts.storage.dtype_name == "BFloat16Storage":
        arr = _bf16_bytes_to_f32(raw, ts.storage.numel)
    else:
        dt, _ = DTYPE_MAP[ts.storage.dtype_name]
        arr = np.frombuffer(raw, dtype=dt, count=ts.storage.numel)
    n_elems = 1
    for s in ts.size:
        n_elems *= s
    sub = arr[ts.offset : ts.offset + n_elems].reshape(ts.size)
    return np.ascontiguousarray(sub, dtype=np.float16)


def _parse_key(key: str):
    """Return (layer_idx, mod_id, 'A'|'B') or None."""
    # Pattern 1: S2S-OPSD: "L16.linear_attn.in_proj_qkv.A"
    m = re.match(r"^L(\d+)\.([A-Za-z0-9_.]+)\.(A|B)$", key)
    if m:
        layer = int(m.group(1))
        mod_id = NAME_TO_MOD.get(m.group(2))
        if mod_id is not None:
            return layer, mod_id, m.group(3)
    # Pattern 2: GGUF: "blk.0.attn_qkv.weight.lora_a"
    m = re.match(r"^blk\.(\d+)\.([A-Za-z0-9_]+)\.weight\.lora_(a|b)$", key)
    if m:
        layer = int(m.group(1))
        mod_id = NAME_TO_MOD.get(m.group(2))
        if mod_id is not None:
            return layer, mod_id, m.group(3).upper()
    # Pattern 3: HF PEFT safetensors / pt:
    # "...layers.16.linear_attn.in_proj_qkv.lora_A.weight" or "...layers.16.mlp.gate_proj.lora_B.default.weight"
    m = re.search(r"layers\.(\d+)\.([A-Za-z0-9_.]+?)\.(lora_A|lora_B|A|B)(?:\.default)?(?:\.weight)?$", key)
    if m:
        layer = int(m.group(1))
        mod_name = m.group(2)
        mod_id = NAME_TO_MOD.get(mod_name)
        if mod_id is None and "." in mod_name:
            mod_id = NAME_TO_MOD.get(mod_name.split(".")[-1])
        if mod_id is not None:
            ab = "A" if m.group(3).lower().endswith("a") else "B"
            return layer, mod_id, ab
    return None


def load_from_pt(path: str, default_alpha: float):
    pairs = {}
    alpha = default_alpha
    with zipfile.ZipFile(path, "r") as zf:
        pkl_name = [n for n in zf.namelist() if n.endswith("/data.pkl")][0]
        prefix = pkl_name.rsplit("/", 1)[0]
        obj = TorchZipUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if isinstance(obj, dict):
            if "alpha" in obj and isinstance(obj["alpha"], (int, float)):
                alpha = float(obj["alpha"])
            elif "lora_alpha" in obj and isinstance(obj["lora_alpha"], (int, float)):
                alpha = float(obj["lora_alpha"])
        if isinstance(obj, dict) and "state_dict" in obj:
            sd = obj["state_dict"]
        elif isinstance(obj, dict) and "lora" in obj:
            sd = obj["lora"]
        else:
            sd = obj
        for k, v in sd.items():
            if not isinstance(v, TensorStub):
                continue
            parsed = _parse_key(k)
            if not parsed:
                continue
            layer, mod_id, ab = parsed
            arr = _read_pt_tensor_f16(zf, prefix, v)
            pairs.setdefault((layer, mod_id), {})[ab] = arr
    return pairs, alpha


def load_from_safetensors(path: str, default_alpha: float):
    alpha = default_alpha
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)), "adapter_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            ac = json.load(f)
            if "lora_alpha" in ac:
                alpha = float(ac["lora_alpha"])
    pairs = {}
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            parsed = _parse_key(k)
            if not parsed:
                continue
            layer, mod_id, ab = parsed
            dt = meta["dtype"]
            shape = tuple(meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_base + off0)
            raw = f.read(off1 - off0)
            numel = 1
            for s in shape:
                numel *= s
            if dt == "F32":
                arr = np.frombuffer(raw, dtype=np.float32, count=numel).reshape(shape).astype(np.float16)
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype=np.float16, count=numel).reshape(shape).copy()
            elif dt == "BF16":
                arr = _bf16_bytes_to_f32(raw, numel).reshape(shape).astype(np.float16)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for {k}")
            pairs.setdefault((layer, mod_id), {})[ab] = np.ascontiguousarray(arr, dtype=np.float16)
    return pairs, alpha


def load_from_gguf(path: str, default_alpha: float):
    # Minimal GGUF reader (supports F32, F16, BF16 lora tensors)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gguf_info as gi
    _ver, kv, tensors, ds = gi.read(path)
    alpha = float(kv.get("adapter.lora.alpha", default_alpha))
    pairs = {}
    with open(path, "rb") as f:
        for name, dims, t, off in tensors:
            parsed = _parse_key(name)
            if not parsed:
                continue
            layer, mod_id, ab = parsed
            # ggml dims: ne[0] fastest -> row-major shape is [ne[1], ne[0]]!
            # lora_a: ne=[in_f, rank] -> [rank, in_f]
            # lora_b: ne=[rank, out_f] -> [out_f, rank]
            shape = (int(dims[1]), int(dims[0]))
            numel = shape[0] * shape[1]
            nb = gi.nbytes(dims, t)
            f.seek(ds + off)
            raw = f.read(nb)
            if t == 0:  # F32
                arr = np.frombuffer(raw, dtype=np.float32, count=numel).reshape(shape).astype(np.float16)
            elif t == 1:  # F16
                arr = np.frombuffer(raw, dtype=np.float16, count=numel).reshape(shape).copy()
            elif t == 30:  # BF16
                arr = _bf16_bytes_to_f32(raw, numel).reshape(shape).astype(np.float16)
            else:
                raise ValueError(f"Unsupported GGUF LoRA tensor type {t} for {name}")
            pairs.setdefault((layer, mod_id), {})[ab] = np.ascontiguousarray(arr, dtype=np.float16)
    return pairs, alpha


def write_q35_lora_bin(out_bin: str, pairs: dict, alpha: float):
    entries = []
    for (layer, mod_id), d in sorted(pairs.items()):
        if "A" not in d or "B" not in d:
            raise ValueError(f"Incomplete LoRA pair for L{layer} mod {mod_id}: keys={list(d.keys())}")
        A = d["A"]
        B = d["B"]
        cname, exp_in, exp_out = MOD_SPECS[mod_id]
        # Auto-handle transposed layouts if needed
        if A.shape[1] != exp_in and A.shape[0] == exp_in:
            A = np.ascontiguousarray(A.T, dtype=np.float16)
        if B.shape[0] != exp_out and B.shape[1] == exp_out:
            B = np.ascontiguousarray(B.T, dtype=np.float16)
        rank = int(A.shape[0])
        if A.shape != (rank, exp_in) or B.shape != (exp_out, rank):
            raise ValueError(f"L{layer}.{cname}: bad shapes A={A.shape} B={B.shape}, expected ({rank},{exp_in}) & ({exp_out},{rank})")
        entries.append((layer, mod_id, rank, exp_in, exp_out, alpha, A, B))

    if not entries:
        raise RuntimeError("No valid Qwen3.5 LoRA pairs found in input!")

    default_rank = entries[0][2]
    n_layers = max(e[0] for e in entries) + 1
    os.makedirs(os.path.dirname(os.path.abspath(out_bin)), exist_ok=True)
    max_a, max_b, tot_params = 0.0, 0.0, 0
    with open(out_bin, "wb") as fout:
        fout.write(struct.pack("<IIiifiii", Q35L_MAGIC, Q35L_VERSION, len(entries), default_rank, float(alpha), max(32, n_layers), 0, 0))
        for layer, mod_id, rank, in_f, out_f, al, A, B in entries:
            fout.write(struct.pack("<iiiiif", layer, mod_id, rank, in_f, out_f, float(al)))
            fout.write(A.tobytes())
            fout.write(B.tobytes())
            max_a = max(max_a, float(np.max(np.abs(A))))
            max_b = max(max_b, float(np.max(np.abs(B))))
            tot_params += A.size + B.size

    layers_set = sorted({e[0] for e in entries})
    mb = os.path.getsize(out_bin) / (1024 * 1024)
    print(f"[convert_q35_lora] Wrote {out_bin}: {mb:.2f} MiB | {len(entries)} modules | "
          f"L{layers_set[0]}..L{layers_set[-1]} ({len(layers_set)} layers) | rank={default_rank} alpha={alpha:.1f} | "
          f"{tot_params:,} FP16 params | max|A|={max_a:.4f} max|B|={max_b:.4f}")
    return len(entries)


def main():
    ap = argparse.ArgumentParser(description="Convert Qwen3.5 / Ajax-9B LoRA (.pt / .safetensors / .gguf) to q35_lora.bin")
    ap.add_argument("input", help="Input LoRA file (.pt, .safetensors, or .gguf)")
    ap.add_argument("output", help="Output q35_lora.bin path")
    ap.add_argument("--alpha", type=float, default=None, help="Override LoRA alpha (auto-detected for .gguf/.safetensors, default 32.0 for .pt)")
    args = ap.parse_args()

    ext = os.path.splitext(args.input)[1].lower()
    if ext == ".gguf":
        pairs, alpha = load_from_gguf(args.input, args.alpha if args.alpha is not None else 64.0)
    elif ext == ".safetensors":
        pairs, alpha = load_from_safetensors(args.input, args.alpha if args.alpha is not None else 64.0)
    else:
        pairs, alpha = load_from_pt(args.input, args.alpha if args.alpha is not None else 32.0)

    if args.alpha is not None:
        alpha = float(args.alpha)
    write_q35_lora_bin(args.output, pairs, alpha)


if __name__ == "__main__":
    main()
