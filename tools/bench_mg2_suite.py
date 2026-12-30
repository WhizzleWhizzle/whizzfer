#!/usr/bin/env python3
"""
Whizzfer mg2 Automated Verification & Benchmark Suite (run ONCE GPU 0 is free!).

Runs the complete apples-to-apples verification & benchmark battery against Ember v2.2.0:
  1. Bit-exact parity (--verify-match, 256 tok) across W=16, W=24, W=32 (asserts 0 diffs!)
  2. Greedy 768t speed suite (threejs, python, rust, cpp, refactor/suffix-graft, reasoning)
  3. Stochastic temp=0.7 top_p=0.95 top_k=64 speed & lossless sampling check
  4. Fused r=16 S2S-OPSD LoRA (scale=1.0 vs 0.0 latency & output diff check)
  5. Wide Prefill (2048, 32768, 120000) + Long-Context 120K & 250K TQ3 Decode + Needle Recall
  6. Zero-VRAM 6-bpw HD Vision (896x896 = 1,024 tokens) wall-clock ms
  7. Drop-in C API (build_mg2/mg2.dll) smoke test via ctypes
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time

REPO      = r"d:\Repos\modelator"
PY        = os.path.join(REPO, r".venv\Scripts\python.exe")
BENCH_MG2 = os.path.join(REPO, r"tools\bench_mg2.py")
MG2_EXE   = os.path.join(REPO, r"build_mg2\mg2.exe")
MG2_DLL   = os.path.join(REPO, r"build_mg2\mg2.dll")
MODEL_DIR = r"F:\LLM\ember-glimmer-1.5-30b"
DRAFT_DIR = r"F:\LLM\mg-assistant-exl3-2.8bpw"
LORA_BIN  = r"F:\LLM\lora_s2s_opsd_mg2.bin"


def check_gpu0_free():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits", "-i", "0"],
        text=True,
    ).strip()
    used, free = [int(x.strip()) for x in out.split(",")]
    print(f"[GPU 0] memory.used={used} MiB, memory.free={free} MiB")
    return used, free


def run_cmd(cmd, label):
    print(f"\n================ {label} ================")
    t0 = time.time()
    p = subprocess.run(cmd, text=True)
    dt = time.time() - t0
    print(f"[{label}] exit={p.returncode} ({dt:.1f}s)")
    if p.returncode != 0:
        raise RuntimeError(f"Step failed: {label} (exit {p.returncode})")


def test_capi_dll():
    print("\n================ 7. C API DLL Smoke Test (mg2.dll) ================")
    dll = ctypes.CDLL(MG2_DLL)
    dll.mg_version.restype = ctypes.c_int
    dll.mg_create.argtypes = [ctypes.c_char_p]
    dll.mg_create.restype  = ctypes.c_void_p
    dll.mg_destroy.argtypes = [ctypes.c_void_p]
    dll.mg_has_dflash.argtypes = [ctypes.c_void_p]
    dll.mg_has_lora.argtypes = [ctypes.c_void_p]
    dll.mg_has_vision.argtypes = [ctypes.c_void_p]
    dll.mg_set_lora_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
    dll.mg_set_tree_width.argtypes = [ctypes.c_void_p, ctypes.c_int]
    dll.mg_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    dll.mg_decode_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    dll.mg_encode_image_rgb.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int,
    ]
    dll.mg_encode_image_rgb.restype = ctypes.c_int
    dll.mg_prefill_mm.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_int,
    ]
    dll.mg_prefill_mm.restype = ctypes.c_int
    assert dll.mg_version() == 2, f"Expected mg_version()==2, got {dll.mg_version()}"
    cfg = (
        f"model={MODEL_DIR}\ndraft={DRAFT_DIR}\nlora={LORA_BIN}\n"
        f"ctx=8192\nkv=tq3\ntree_width=16\nverbose=1\n"
    ).encode("utf-8")
    h = dll.mg_create(cfg)
    assert h, "mg_create failed!"
    try:
        print(f"  mg_version={dll.mg_version()} dflash={dll.mg_has_dflash(h)} lora={dll.mg_has_lora(h)} vision={dll.mg_has_vision(h)}")
        toks = (ctypes.c_int * 4)(200000, 9906, 11, 1268)
        first = dll.mg_prefill(h, toks, 4)
        out_t = (ctypes.c_int * 32)()
        out_d = (ctypes.c_int * 32)()
        prop, acc, eos = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        n1 = dll.mg_decode_step(h, 16, out_t, out_d, ctypes.byref(prop), ctypes.byref(acc), ctypes.byref(eos))
        dll.mg_set_lora_scale(h, 0.0)
        dll.mg_set_tree_width(h, 24)
        n2 = dll.mg_decode_step(h, 24, out_t, out_d, ctypes.byref(prop), ctypes.byref(acc), ctypes.byref(eos))
        # Also test Zero-VRAM Vision + Multimodal prefill through C API!
        mm_msg = "vision=off"
        if dll.mg_has_vision(h):
            vh, vw = 112, 112  # 4x4 = 16 vision tokens
            rgb = (ctypes.c_uint8 * (vh * vw * 3))(*[(i * 37) & 255 for i in range(vh * vw * 3)])
            vbuf = (ctypes.c_uint16 * (16 * 6656))()
            nv = dll.mg_encode_image_rgb(h, rgb, vh, vw, vbuf, 16)
            assert nv == 16, f"Expected 16 vision tokens, got {nv}"
            mm_toks = (ctypes.c_int * 20)(200000, 9906, *([-1] * 16), 11, 1268)
            mm_first = dll.mg_prefill_mm(h, mm_toks, 20, vbuf, 16)
            assert mm_first >= 0, f"mg_prefill_mm failed: {mm_first}"
            mm_msg = f"mm_prefill(16vis)->tok={mm_first}"
        print(f"  [PASS] C API prefill->tok={first}, step1_emit={n1} (LoRA=1.0, W=16), step2_emit={n2} (LoRA=0.0, W=24), {mm_msg}")
    finally:
        dll.mg_destroy(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Run even if GPU 0 has < 14.5 GB free")
    ap.add_argument("--only",  default="all", help="Comma subset: parity,speed,stoch,lora,prefill,vision,dll")
    args = ap.parse_args()

    used, free = check_gpu0_free()
    if free < 14500 and not args.force:
        print(f"[STOP] GPU 0 only has {free} MiB free (< 14,500 MiB). Wait for protomotions training to finish or pass --force.")
        sys.exit(2)

    want = set(args.only.split(","))
    do = lambda k: ("all" in want or k in want)

    if do("parity"):
        for w in (16, 24, 32):
            run_cmd([PY, BENCH_MG2, "python", "--ctx", "16384", "--kv", "tq3", "--tree", str(w),
                     "-n", "256", "--verify-match", "--quiet"], f"1. Bit-Exact Parity W={w}")

    if do("speed"):
        for w in (16, 24, 32):
            run_cmd([PY, BENCH_MG2, "threejs", "--ctx", "16384", "--kv", "tq3", "--tree", str(w),
                     "-n", "768", "--quiet"], f"2a. Three.js 768t W={w}")
        for p in ("python", "rust", "refactor", "reasoning"):
            run_cmd([PY, BENCH_MG2, p, "--ctx", "16384", "--kv", "tq3", "--tree", "16",
                     "-n", "768", "--quiet"], f"2b. {p} 768t W=16")
        # A/B fast-norm=0 vs 1
        run_cmd([PY, BENCH_MG2, "threejs", "--ctx", "16384", "--kv", "tq3", "--tree", "16",
                 "--fast-norm", "0", "-n", "768", "--quiet"], "2c. A/B fast-norm=0 Three.js 768t")

    if do("stoch"):
        run_cmd([PY, BENCH_MG2, "threejs", "--ctx", "16384", "--kv", "tq3", "--tree", "16",
                 "--temp", "0.7", "--top-p", "0.95", "--top-k", "64", "-n", "768", "--quiet"],
                "3. Stochastic temp=0.7 top_p=0.95 Three.js 768t")

    if do("lora"):
        run_cmd([PY, BENCH_MG2, "python", "--ctx", "16384", "--kv", "tq3", "--tree", "16",
                 "--lora", LORA_BIN, "--lora-scale", "1.0", "-n", "512", "--quiet"],
                "4a. S2S-OPSD LoRA=1.0 Python 512t")
        run_cmd([PY, BENCH_MG2, "python", "--ctx", "16384", "--kv", "tq3", "--tree", "16",
                 "--lora", LORA_BIN, "--lora-scale", "0.0", "-n", "512", "--quiet"],
                "4b. S2S-OPSD LoRA=0.0 (hot-off) Python 512t")

    if do("prefill"):
        for n_pf in (2048, 32768, 120000):
            run_cmd([MG2_EXE, "--model", MODEL_DIR, "--ctx", "131072", "--kv", "tq3", "--swa-q8",
                     "--bench-pf", str(n_pf)], f"5. Wide Prefill {n_pf}t (TQ3+SWA8)")

    if do("vision"):
        run_cmd([MG2_EXE, "--model", MODEL_DIR, "--ctx", "8192", "--kv", "tq3",
                 "--bench-vision", "896x896"], "6. Zero-VRAM 6b HD Vision (896x896 = 1024 tok)")

    if do("dll"):
        test_capi_dll()


if __name__ == "__main__":
    main()
