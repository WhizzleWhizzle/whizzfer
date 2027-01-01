#!/usr/bin/env python3
"""Unit & integration tests for Whizzfer q35 (Qwen3.5-9B / Ajax-9B GGUF & EXL3),
composable Multi-LoRA converters (.pt / .safetensors / .gguf -> q35_lora.bin),
catalog registration, and Q35Chat formatting. Zero GPU required for CPU unit tests!
"""
import io
import json
import os
import pickle
import struct
import sys
import tempfile
import unittest
import zipfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "server"))

import convert_q35_lora as conv  # noqa: E402
import catalog as cat  # noqa: E402
from serve_q35 import Q35Chat  # noqa: E402


def _make_synthetic_opsd_pt(path: str, rank: int = 16, alpha: float = 32.0):
    """Build a genuine PyTorch ZIP+pickle .pt checkpoint matching qwen35_bf16_engine.py's exact schema
    (L16..L31, 100 modules: 12 GDN x 3 + 4 FullAttn x 4 + 16 MLP x 3 = 36 + 16 + 48 = 100 modules)."""
    rng = np.random.default_rng(123)
    storages = {}

    class _FakeRebuild:
        def __init__(self, key, dtype_name, shape, numel):
            self.key = key
            self.dtype_name = dtype_name
            self.shape = shape
            self.numel = numel

    # Custom pickler emitting exact torch._utils._rebuild_tensor_v2 + persistent storage PIDs
    class _TorchPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, tuple) and len(obj) == 5 and obj[0] == "storage":
                return obj
            return None

    # Use a tiny helper module-level callable trick via pickle opcodes or direct reducer
    # Even simpler: emit standard PyTorch pickle bytes with persistent_id!
    sd_specs = []
    idx = 0
    for li in range(16, 32):
        is_full = (li % 4 == 3)
        mods = (
            [("self_attn.q_proj", 4096, 8192), ("self_attn.k_proj", 4096, 1024),
             ("self_attn.v_proj", 4096, 1024), ("self_attn.o_proj", 4096, 4096)]
            if is_full else
            [("linear_attn.in_proj_qkv", 4096, 8192), ("linear_attn.in_proj_z", 4096, 4096),
             ("linear_attn.out_proj", 4096, 4096)]
        )
        mods += [("mlp.gate_proj", 4096, 12288), ("mlp.up_proj", 4096, 12288), ("mlp.down_proj", 12288, 4096)]
        for mname, inf, outf in mods:
            # Small non-zero values (zeros on B so residual stays tiny if loaded in smoke test!)
            A = (rng.standard_normal((rank, inf)) * 0.001).astype(np.float32)
            B = np.zeros((outf, rank), dtype=np.float32)
            B[0, 0] = 1e-4
            for suf, arr in (("A", A), ("B", B)):
                key = str(idx)
                idx += 1
                storages[key] = arr.tobytes()
                sd_specs.append((f"L{li}.{mname}.{suf}", key, arr.shape, arr.size))

    # Build valid pickle protocol 2 stream calling torch._utils._rebuild_tensor_v2
    # Construct via custom reducer class whose __reduce__ emits global('torch._utils', '_rebuild_tensor_v2')
    class _FloatStorageType:
        pass
    _FloatStorageType.__module__ = "torch"
    _FloatStorageType.__qualname__ = "FloatStorage"
    _FloatStorageType.__name__ = "FloatStorage"

    import types
    fake_torch = types.ModuleType("torch")
    fake_torch.FloatStorage = _FloatStorageType
    fake_utils = types.ModuleType("torch._utils")
    def _rebuild_tensor_v2(*a): pass
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    fake_utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    sys.modules["torch"] = fake_torch
    sys.modules["torch._utils"] = fake_utils
    try:
        class _TProxy:
            def __init__(self, key, shape, numel):
                self.key, self.shape, self.numel = key, shape, numel
            def __reduce__(self):
                pid = ("storage", _FloatStorageType, self.key, "cpu", self.numel)
                stride = (self.shape[1], 1)
                return (_rebuild_tensor_v2, (pid, 0, self.shape, stride, False, ()))

        payload = {
            "alpha": alpha,
            "state_dict": {name: _TProxy(k, sh, ne) for name, k, sh, ne in sd_specs},
        }
        buf = io.BytesIO()
        _TorchPickler(buf, protocol=2).dump(payload)
        pkl_bytes = buf.getvalue()
    finally:
        sys.modules.pop("torch", None)
        sys.modules.pop("torch._utils", None)

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", pkl_bytes)
        for k, raw in storages.items():
            zf.writestr(f"archive/data/{k}", raw)
    return len(sd_specs) // 2


def _make_synthetic_peft_safetensors(dir_path: str, rank: int = 8, alpha: float = 16.0):
    with open(os.path.join(dir_path, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump({"r": rank, "lora_alpha": alpha}, f)
    tensors = {}
    for name, shape in [
        ("base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", (rank, 4096)),
        ("base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", (8192, rank)),
        ("base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight", (rank, 4096)),
        ("base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight", (8192, rank)),
    ]:
        tensors[name] = np.full(shape, 0.01, dtype=np.float16)
    hdr = {}
    body = bytearray()
    for name, arr in tensors.items():
        b = arr.tobytes()
        off0 = len(body)
        body.extend(b)
        hdr[name] = {"dtype": "F16", "shape": list(arr.shape), "data_offsets": [off0, len(body)]}
    hb = json.dumps(hdr).encode("utf-8")
    st_path = os.path.join(dir_path, "adapter_model.safetensors")
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)
    return st_path


class TestQ35LoraAndCatalog(unittest.TestCase):
    def test_opsd_pt_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            pt_path = os.path.join(td, "lora_q35_s2s_opsd_r1.pt")
            bin_path = os.path.join(td, "lora_q35_s2s_opsd_r1.bin")
            n_mods = _make_synthetic_opsd_pt(pt_path, rank=16, alpha=32.0)
            self.assertEqual(n_mods, 100)
            pairs, alpha = conv.load_from_pt(pt_path, 32.0)
            self.assertEqual(len(pairs), 100)
            self.assertAlmostEqual(alpha, 32.0)
            written = conv.write_q35_lora_bin(bin_path, pairs, alpha)
            self.assertEqual(written, 100)
            with open(bin_path, "rb") as f:
                magic, ver, n_ent, dr, al, nl, _, _ = struct.unpack("<IIiifiii", f.read(32))
            self.assertEqual(magic, conv.Q35L_MAGIC)
            self.assertEqual(ver, 1)
            self.assertEqual(n_ent, 100)
            self.assertEqual(dr, 16)
            self.assertAlmostEqual(al, 32.0)
            self.assertEqual(nl, 32)

    def test_peft_safetensors_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            st_path = _make_synthetic_peft_safetensors(td, rank=8, alpha=16.0)
            bin_path = os.path.join(td, "peft.bin")
            pairs, alpha = conv.load_from_safetensors(st_path, 64.0)
            self.assertEqual(len(pairs), 2)
            self.assertAlmostEqual(alpha, 16.0)
            self.assertEqual(conv.write_q35_lora_bin(bin_path, pairs, alpha), 2)

    def test_catalog_registers_q35_and_ajax(self):
        engs = cat.engines()
        self.assertIn("q35", engs)
        self.assertEqual(engs["q35"]["script"], "serve_q35.py")
        self.assertTrue(engs["q35"]["available"])
        m, v_gguf = cat.variant("ajax-9b", "q4_k_m")
        self.assertIsNotNone(m)
        self.assertIsNotNone(v_gguf)
        self.assertIn("q35", v_gguf["engines"])
        _, v_exl3 = cat.variant("ajax-9b", "exl3-4.25bpw")
        self.assertIsNotNone(v_exl3)
        self.assertIn("q35", v_exl3["engines"])

    def test_q35_chat_prompt_format(self):
        tok_dir = r"F:\LLM\ajax-9b-gguf"
        if not os.path.isfile(os.path.join(tok_dir, "tokenizer.json")):
            self.skipTest("Ajax-9B tokenizer.json not downloaded locally")
        chat = Q35Chat(tok_dir)
        p_think = chat.render_prompt([{"role": "user", "content": "Hello"}], enable_thinking=True)
        self.assertTrue(p_think.endswith("<|im_start|>assistant\n<think>\n"))
        p_nothink = chat.render_prompt([{"role": "user", "content": "Hello"}], enable_thinking=False)
        self.assertTrue(p_nothink.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        ids = chat.encode_messages([{"role": "user", "content": "Hello"}], enable_thinking=False)
        self.assertGreater(len(ids), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
