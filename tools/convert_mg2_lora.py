#!/usr/bin/env python3
"""Convert PyTorch S2S-OPSD / Ref-PMO LoRA checkpoint (*.pt) to Whizzfer mg2 FP16 binary (mg2_lora.bin).
Zero PyTorch dependency — parses standard PyTorch ZIP+pickle checkpoints directly using stdlib + numpy!
"""
import io
import os
import pickle
import struct
import sys
import zipfile
import numpy as np

PROJS = [
    ("q_proj",   6656,  4096),
    ("k_proj",   6656,   256),
    ("v_proj",   6656,   256),
    ("g_proj",   6656,  4096),
    ("o_proj",   4096,  6656),
    ("mlp_gate", 6656, 19968),
    ("mlp_up",   6656, 19968),
    ("mlp_down", 19968, 6656),
]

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
        # pid = ('storage', storage_type_name, key, location, numel)
        assert pid[0] == "storage", f"unexpected persistent_load: {pid}"
        _, stype, key, _loc, numel = pid
        return StorageStub(str(key), str(stype), int(numel))


def read_tensor_f16(zf: zipfile.ZipFile, prefix: str, ts: TensorStub) -> np.ndarray:
    raw = zf.read(f"{prefix}/data/{ts.storage.key}")
    dt, esz = DTYPE_MAP[ts.storage.dtype_name]
    if ts.storage.dtype_name == "BFloat16Storage":
        u16 = np.frombuffer(raw, dtype=np.uint16, count=ts.storage.numel)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    else:
        arr = np.frombuffer(raw, dtype=dt, count=ts.storage.numel)
    n_elems = 1
    for s in ts.size:
        n_elems *= s
    sub = arr[ts.offset : ts.offset + n_elems].reshape(ts.size)
    return np.ascontiguousarray(sub, dtype=np.float16)


def main():
    if len(sys.argv) < 3:
        print("Usage: convert_mg2_lora.py <input.pt> <output.bin> [--alpha 32.0]")
        sys.exit(1)
    in_pt = sys.argv[1]
    out_bin = sys.argv[2]
    alpha = 32.0
    if "--alpha" in sys.argv:
        alpha = float(sys.argv[sys.argv.index("--alpha") + 1])

    with zipfile.ZipFile(in_pt, "r") as zf:
        pkl_name = [n for n in zf.namelist() if n.endswith("/data.pkl")][0]
        prefix = pkl_name.rsplit("/", 1)[0]
        obj = TorchZipUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if isinstance(obj, dict) and "state_dict" in obj:
            sd = obj["state_dict"]
        elif isinstance(obj, dict) and "lora" in obj:
            sd = obj["lora"]
        else:
            sd = obj

        # Auto-detect layer range & rank
        layers_found = set()
        rank = None
        for k, v in sd.items():
            parts = k.split(".")
            if len(parts) == 4 and parts[0] == "layers" and parts[3] == "A":
                layers_found.add(int(parts[1]))
                if rank is None:
                    rank = int(v.size[0])
        if not layers_found or rank is None:
            print("Sample keys:", list(sd.keys())[:20])
            raise RuntimeError("Could not detect layers.{l}.{proj}.A keys in checkpoint!")

        start_layer = min(layers_found)
        end_layer = max(layers_found) + 1
        assert len(layers_found) == (end_layer - start_layer), f"Non-contiguous layers: {sorted(layers_found)}"
        print(f"[convert_mg2_lora] Detected L{start_layer}..L{end_layer - 1} ({end_layer - start_layer} layers), rank={rank}, alpha={alpha}")

        os.makedirs(os.path.dirname(os.path.abspath(out_bin)), exist_ok=True)
        total_params = 0
        max_abs_a, max_abs_b = 0.0, 0.0
        with open(out_bin, "wb") as fout:
            # LoraFileHeader: magic('LORA'), version=1, start_layer, end_layer, rank, alpha
            fout.write(struct.pack("<Iiiiif", 0x41524F4C, 1, start_layer, end_layer, rank, alpha))
            for l in range(start_layer, end_layer):
                for pname, in_f, out_f in PROJS:
                    ka = f"layers.{l}.{pname}.A"
                    kb = f"layers.{l}.{pname}.B"
                    if ka not in sd or kb not in sd:
                        raise KeyError(f"Missing {ka} or {kb}")
                    A = read_tensor_f16(zf, prefix, sd[ka])
                    B = read_tensor_f16(zf, prefix, sd[kb])
                    assert A.shape == (rank, in_f), f"{ka} shape {A.shape} != {(rank, in_f)}"
                    assert B.shape == (out_f, rank), f"{kb} shape {B.shape} != {(out_f, rank)}"
                    max_abs_a = max(max_abs_a, float(np.max(np.abs(A))))
                    max_abs_b = max(max_abs_b, float(np.max(np.abs(B))))
                    fout.write(A.tobytes())
                    fout.write(B.tobytes())
                    total_params += A.size + B.size

        mb = os.path.getsize(out_bin) / (1024 * 1024)
        print(f"[convert_mg2_lora] Wrote {out_bin}: {mb:.2f} MiB ({total_params:,} FP16 params, max|A|={max_abs_a:.4f}, max|B|={max_abs_b:.4f})")


if __name__ == "__main__":
    main()
