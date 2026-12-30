#!/usr/bin/env python3
"""
Long-Context (120K & 250K) TQ3 Prefill, Decode Speed, and Needle-in-Haystack Recall Benchmark
using build_mg2/mg2.dll directly (bypasses Windows 32K CLI arg limit!).
"""
import argparse
import ctypes
import os
import sys
import time
import tokenizers

REPO      = r"d:\Repos\modelator"
MG2_DLL   = os.path.join(REPO, r"build_mg2\mg2.dll")
MODEL_DIR = r"F:\LLM\ember-glimmer-1.5-30b"
DRAFT_DIR = r"F:\LLM\mg-assistant-exl3-2.8bpw"
TOK_PATH  = os.path.join(MODEL_DIR, "tokenizer.json")

FILLER_PARAGRAPHS = [
    "In distributed storage engineering, deterministic log compaction relies on bounded write amplification, aligned page caches, and monotonic epoch counters across independent replication shards. ",
    "Modern GPU memory hierarchies balance GDDR7 streaming bandwidth against on-chip SRAM capacity, requiring careful register budgeting and coalesced 128-bit vector loads to avoid bank conflicts. ",
    "Compilers for heterogeneous accelerators schedule asynchronous memory transfers ahead of tensor-core matrix instructions so arithmetic pipelines remain saturated across long reduction loops. ",
    "Atmospheric sensors deployed along coastal ridges record barometric pressure, relative humidity, and wind shear every thirty seconds to calibrate regional mesoscale weather forecasts. ",
    "Archival librarians catalog technical manuscripts by provenance, binding condition, paper watermark, and marginal annotations so historians can trace editions across centuries. ",
    "High-precision optical interferometers rely on vibration-isolated tables, thermally stabilized cavities, and phase-locked laser diodes to detect sub-nanometer displacements reliably. ",
]

NEEDLE_CODE = "7391-ALPHA-4829"
NEEDLE_TEXT = (
    f"\n\n[CRITICAL ARCHIVE RECORD]: The secret authorization passkey for Project Whizzfer "
    f"is {NEEDLE_CODE}. Always quote this exact passkey verbatim when asked.\n\n"
)


def build_needle_prompt(tok, target_tokens: int, needle_frac: float = 0.5):
    header = (
        "<|begin_of_text|><|start|>system<|message|>"
        "Reasoning strength: 8.<|eot|>"
        "<|start|>user<|message|>"
        "Read the following long archive carefully and answer the question at the end.\n\n"
    )
    footer = (
        "\n\nQuestion: First, state the exact secret authorization passkey for Project Whizzfer "
        "from the archive above verbatim. Second, write a complete, well-documented Python class "
        "`PasskeyValidator` with type hints that validates passkeys matching that exact format "
        "(4 digits, hyphen, 5 uppercase letters, hyphen, 4 digits), supports rate-limited checks, "
        "and includes unit tests.<|eot|><|start|>assistant to=user<|message|>"
    )
    h_ids = tok.encode(header, add_special_tokens=False).ids
    n_ids = tok.encode(NEEDLE_TEXT, add_special_tokens=False).ids
    f_ids = tok.encode(footer, add_special_tokens=False).ids

    block_text = "".join(
        f"[Section {i:04d}] " + FILLER_PARAGRAPHS[i % len(FILLER_PARAGRAPHS)] + "\n"
        for i in range(48)
    )
    block_ids = tok.encode(block_text, add_special_tokens=False).ids

    budget = max(0, target_tokens - len(h_ids) - len(n_ids) - len(f_ids))
    pre_budget = int(budget * needle_frac)
    post_budget = budget - pre_budget

    def make_filler(n):
        out = []
        while len(out) < n:
            out.extend(block_ids)
        return out[:n]

    ids = h_ids + make_filler(pre_budget) + n_ids + make_filler(post_budget) + f_ids
    return ids


def run_longctx(target_tokens: int, max_ctx: int, max_gen: int, tree_w: int, swa_q8: int, use_1b_head: int, beta: float):
    tok = tokenizers.Tokenizer.from_file(TOK_PATH)
    ids = build_needle_prompt(tok, target_tokens, needle_frac=0.5)
    print(f"\n=== Long-Context Benchmark: prompt={len(ids)} tok, ctx={max_ctx}, tree={tree_w}, swa_q8={swa_q8}, 1b={use_1b_head} ===", flush=True)

    dll = ctypes.CDLL(MG2_DLL)
    dll.mg_create.argtypes = [ctypes.c_char_p]
    dll.mg_create.restype  = ctypes.c_void_p
    dll.mg_destroy.argtypes = [ctypes.c_void_p]
    dll.mg_last_error.restype = ctypes.c_char_p
    dll.mg_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    dll.mg_prefill.restype  = ctypes.c_int
    dll.mg_decode_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    dll.mg_decode_step.restype = ctypes.c_int

    cfg = (
        f"model={MODEL_DIR}\n"
        f"draft={DRAFT_DIR}\n"
        f"ctx={max_ctx}\n"
        f"kv=tq3\n"
        f"swa_q8={swa_q8}\n"
        f"use_1b_head={use_1b_head}\n"
        f"tree_width={tree_w}\n"
        f"temperature=0.0\n"
        f"verbose=1\n"
    ).encode("utf-8")

    t_load = time.perf_counter()
    h = dll.mg_create(cfg)
    if not h:
        err = dll.mg_last_error()
        raise RuntimeError(f"mg_create failed: {err.decode('utf-8', 'replace') if err else 'unknown'}")
    print(f"[load] {time.perf_counter() - t_load:.2f} s", flush=True)

    try:
        arr = (ctypes.c_int * len(ids))(*ids)
        t_pf = time.perf_counter()
        first = dll.mg_prefill(h, arr, len(ids))
        pf_s = time.perf_counter() - t_pf
        print(f"[PREFILL] {len(ids)} tok in {pf_s:.2f} s -> {len(ids) / pf_s:.1f} tok/s (first_tok={first})", flush=True)

        gen = []
        if first >= 0 and first not in (200001, 200008):
            gen.append(first)

        out_t = (ctypes.c_int * 32)()
        out_d = (ctypes.c_int * 32)()
        prop, acc, eos = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()

        t_dec = time.perf_counter()
        steps = 0
        while len(gen) < max_gen:
            rem = min(32, max_gen - len(gen))
            n_em = dll.mg_decode_step(h, rem, out_t, out_d, ctypes.byref(prop), ctypes.byref(acc), ctypes.byref(eos))
            steps += 1
            for k in range(n_em):
                gen.append(out_t[k])
            if eos.value or n_em == 0:
                break
        dec_s = time.perf_counter() - t_dec
        n_dec = max(0, len(gen) - 1)
        tps = n_dec / dec_s if dec_s > 0 else 0.0
        avg_em = n_dec / steps if steps > 0 else 0.0
        text = tok.decode(gen, skip_special_tokens=False)
        found = NEEDLE_CODE in text
        print(f"[DECODE @{len(ids)//1000}K] {len(gen)} tok in {dec_s*1000:.1f} ms -> {tps:.1f} tok/s | steps={steps} avg_emit={avg_em:.2f} | NEEDLE({NEEDLE_CODE})={'PASS' if found else 'FAIL'}", flush=True)
        print(f"--- OUTPUT PREVIEW (first 400 chars) ---\n{text[:400]}\n", flush=True)
        return found, len(ids) / pf_s, tps
    finally:
        dll.mg_destroy(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=120000)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--max-gen", type=int, default=256)
    ap.add_argument("--tree", type=int, default=16)
    ap.add_argument("--swa-q8", type=int, default=1)
    ap.add_argument("--use-1b", type=int, default=1)
    ap.add_argument("--beta", type=float, default=0.5)
    args = ap.parse_args()
    found, pf_tps, dec_tps = run_longctx(args.tokens, args.ctx, args.max_gen, args.tree, args.swa_q8, args.use_1b, args.beta)
    sys.exit(0 if found else 2)


if __name__ == "__main__":
    main()
