#!/usr/bin/env python3
"""
Local RTX 5070 Ti Frontier Combo Benchmark via build_mg2/mg2.dll:
  4.06 bpw EXL3-KFC (Base, lora_scale=0.0) vs 4.06 bpw EXL3-KFC + S2S-OPSD FP16 LoRA (lora_scale=1.0)

Matches eval_suite_v2.py (BF16 S2S-OPSD evaluation) bit-for-bit on:
  - Datasets & shuffle seed (AIME 2025+2026 = 60, LiveCodeBench v6 = 100 with seed 2026)
  - Prompt formatting (build_mg_prompt, effort="medium" -> Reasoning strength: 32.)
  - Generation limits & wrapup injection (AIME: 2560 + 192 wrapup; LCB: 2048 + 384 wrapup)
  - Exact grading (extract_aime_int, grade_lcb_one) and McNemar significance test
Plus records real-world tok/s, avg_emit, tokens/problem, and wall-clock time-to-solve!
"""
import argparse
import base64
import ctypes
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO      = r"d:\Repos\modelator"
MG2_DLL   = os.path.join(REPO, r"build_mg2\mg2.dll")
MODEL_DIR = r"F:\LLM\ember-glimmer-1.5-30b"
DRAFT_DIR = r"F:\LLM\mg-assistant-exl3-2.8bpw"
LORA_BIN  = r"F:\LLM\lora_s2s_opsd_mg2.bin"

BF16_REF_DIR = Path(r"C:\Users\HomeServer\.gemini\antigravity\brain\f501396d-a384-4306-af7a-4a4cbd7bbd7e\scratch\s2s_opsd\results")
OUT_DIR      = Path(r"C:\Users\HomeServer\.gemini\antigravity\brain\66c605a5-2995-4429-a90c-01280c2ca224\scratch\eval_mg2_frontier")

RECIPIENTS_TEXT = (
    "Use the appropriate recipient for each message:\n\n"
    '- "self": private reasoning and tool planning.\n'
    '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
    '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n'
    '# Valid recipients: "self", "commentary", "user".'
)
EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
STOP_IDS = {200001, 200008}


def esc_mg(s: str) -> str:
    return str(s).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def build_mg_prompt(user_msg: str, sys_extra: str = None, effort: str = "medium", force_user: bool = False) -> str:
    parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        "Knowledge cutoff: 2026-02-28.",
    ]
    if sys_extra:
        parts.append(esc_mg(sys_extra))
    parts.append(f"Reasoning strength: {EFFORT_MAP[effort]}.")
    parts.append(RECIPIENTS_TEXT)
    sys_str = "<|begin_of_text|><|start|>system<|message|>" + "\n\n".join(parts) + "<|eot|>"
    usr_str = "<|start|>user<|message|>" + esc_mg(user_msg) + "<|eot|>"
    gen_str = "<|start|>assistant to=user<|message|>" if force_user else "<|start|>assistant"
    return sys_str + usr_str + gen_str


def run_py(code: str, stdin_str: str = "", timeout: float = 2.5):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        fn = f.name
    try:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        r = subprocess.run([sys.executable, fn], input=stdin_str, capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode == 0, r.stdout
    except Exception:
        return False, ""
    finally:
        try:
            os.unlink(fn)
        except Exception:
            pass


def extract_python_block(text: str) -> str:
    blks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return blks[-1].strip() if blks else text.strip()


def extract_aime_int(text: str):
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        nums = re.findall(r"\d+", boxed[-1])
        if nums:
            return int(nums[-1]) % 1000 if len(nums[-1]) <= 4 else int(nums[-1])
    m = re.findall(r"(?:answer\s*(?:is|:)\s*|^\s*)\$?(\d{1,3})\$?", text, flags=re.I | re.M)
    if m:
        return int(m[-1])
    nums = re.findall(r"\b(\d{1,3})\b", text[-200:])
    return int(nums[-1]) if nums else None


def grade_lcb_one(args):
    ex, ans = args
    code = extract_python_block(ans)
    if len(code) < 10:
        return False
    tests = ex["public_tests"] + ex["private_tests"]
    if not tests:
        return False
    if ex["starter_code"].strip() and tests[0].get("testtype") == "functional":
        fn = ex["func_name"]
        h = (
            "import json, sys, math, collections, heapq, bisect, itertools, functools\nfrom typing import *\n"
            + code
            + f"\n_tests={repr(tests)}\nsol=Solution() if 'Solution' in globals() else None\n"
            + f"fn=getattr(sol,{fn!r}) if sol and hasattr(sol,{fn!r}) else globals().get({fn!r})\nassert fn\n"
            + "for tc in _tests:\n  args=[json.loads(x) for x in tc['input'].splitlines() if x.strip()]\n"
            + "  got=fn(*args)\n  if isinstance(got,tuple): got=list(got)\n  assert got==json.loads(tc['output'])\n"
        )
        return run_py(h, timeout=6.0)[0]
    for tc in tests:
        ok, out = run_py(code, stdin_str=tc["input"], timeout=2.0)
        if not ok:
            return False
        if [l.strip() for l in out.strip().splitlines() if l.strip()] != [l.strip() for l in tc["output"].strip().splitlines() if l.strip()]:
            return False
    return True


def exact_mcnemar_p(a_vec: list, b_vec: list) -> dict:
    n01 = sum(1 for a, b in zip(a_vec, b_vec) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_vec, b_vec) if a and (not b))
    n = n01 + n10
    if n == 0:
        return {"b_wins": 0, "a_wins": 0, "delta": 0, "p_two_sided": 1.0, "p_one_sided_b_gt_a": 0.5}
    k_min = min(n01, n10)
    p_tail = sum(math.comb(n, k) for k in range(k_min + 1)) / (2.0 ** n)
    p_two = min(1.0, 2.0 * p_tail)
    p_one = sum(math.comb(n, k) for k in range(n01, n + 1)) / (2.0 ** n)
    return {
        "b_wins": n01, "a_wins": n10, "delta": n01 - n10,
        "p_two_sided": round(p_two, 5), "p_one_sided_b_gt_a": round(p_one, 5),
    }


def load_frontier_datasets():
    p6 = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
    lcb_all = []
    with open(p6, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pub = json.loads(r["public_test_cases"])
            ptc = r["private_test_cases"]
            try:
                priv = json.loads(zlib.decompress(base64.b64decode(ptc.encode())).decode())
            except Exception:
                priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(ptc.encode()))))
            meta = json.loads(r["metadata"]) if isinstance(r.get("metadata"), str) and r["metadata"] else (r.get("metadata") or {})
            lcb_all.append({
                "id": r["question_id"], "date": str(r.get("contest_date") or "")[:10], "difficulty": r["difficulty"],
                "starter_code": r.get("starter_code") or "", "content": r["question_content"],
                "func_name": meta.get("func_name", ""), "public_tests": pub, "private_tests": priv[:20],
            })
    rng = random.Random(2026)
    rng.shuffle(lcb_all)
    lcb_100 = lcb_all[:100]

    aime_60 = []
    p_a25 = hf_hub_download("math-ai/aime25", "test.jsonl", repo_type="dataset")
    with open(p_a25, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            aime_60.append({"id": f"aime25_{i+1}", "year": 2025, "problem": r["problem"].strip(), "answer": int(str(r["answer"]).strip())})
    for r in load_dataset("MathArena/aime_2026", split="train"):
        aime_60.append({"id": f"aime26_{r['problem_idx']}", "year": 2026, "problem": r["problem"].strip(), "answer": int(str(r["answer"]).strip())})
    print(f"[DATA] Loaded AIME 25+26 = {len(aime_60)} | LiveCodeBench v6 = {len(lcb_100)}", flush=True)
    return aime_60, lcb_100


class MG2Runner:
    def __init__(self, use_lora: bool = False, lora_scale: float = 1.0, ctx: int = 12288, kv: str = "fp16", tree_width: int = 16):
        self.dll = ctypes.CDLL(MG2_DLL)
        self.dll.mg_create.argtypes = [ctypes.c_char_p]
        self.dll.mg_create.restype = ctypes.c_void_p
        self.dll.mg_destroy.argtypes = [ctypes.c_void_p]
        self.dll.mg_last_error.restype = ctypes.c_char_p
        self.dll.mg_set_lora_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.dll.mg_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.dll.mg_prefill.restype = ctypes.c_int
        self.dll.mg_extend.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.dll.mg_extend.restype = ctypes.c_int
        self.dll.mg_cur_tok.argtypes = [ctypes.c_void_p]
        self.dll.mg_cur_tok.restype = ctypes.c_int
        self.dll.mg_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        self.dll.mg_decode_step.restype = ctypes.c_int

        lines = [
            f"model={MODEL_DIR}",
            f"draft={DRAFT_DIR}",
            f"ctx={ctx}",
            f"kv={kv}",
            f"tree_width={tree_width}",
            "temperature=0.0",
            "verbose=1",
        ]
        if use_lora:
            lines.append(f"lora={LORA_BIN}")
            lines.append(f"lora_scale={lora_scale}")
        cfg = ("\n".join(lines) + "\n").encode("utf-8")
        t0 = time.perf_counter()
        self.h = self.dll.mg_create(cfg)
        if not self.h:
            err = self.dll.mg_last_error()
            raise RuntimeError(f"mg_create failed: {err.decode('utf-8', 'replace') if err else 'unknown'}")
        tag = f"LoRA(scale={lora_scale})" if use_lora else "Base(no-LoRA)"
        print(f"[MG2] Loaded {tag} in {time.perf_counter() - t0:.2f} s", flush=True)
        self.out_t = (ctypes.c_int * 32)()
        self.out_d = (ctypes.c_int * 32)()
        self.prop = ctypes.c_int()
        self.acc = ctypes.c_int()
        self.eos = ctypes.c_int()

    def set_lora_scale(self, scale: float):
        self.dll.mg_set_lora_scale(self.h, ctypes.c_float(scale))

    def _decode_loop(self, gen: list, limit_total: int):
        steps = 0
        hit_eos = False
        while len(gen) < limit_total:
            rem = min(32, limit_total - len(gen))
            n_em = self.dll.mg_decode_step(
                self.h, rem, self.out_t, self.out_d,
                ctypes.byref(self.prop), ctypes.byref(self.acc), ctypes.byref(self.eos)
            )
            steps += 1
            for k in range(n_em):
                gen.append(self.out_t[k])
            if self.eos.value or n_em == 0:
                hit_eos = True
                break
        return steps, hit_eos

    def generate(self, prompt_ids: list, max_new: int, wrapup_prefix_ids: list, wrapup_tokens: int, user_marker_ids: list):
        arr = (ctypes.c_int * len(prompt_ids))(*prompt_ids)
        t_start = time.perf_counter()
        first = self.dll.mg_prefill(self.h, arr, len(prompt_ids))
        t_pf = time.perf_counter() - t_start

        gen = []
        hit_eos = False
        if first < 0 or first in STOP_IDS:
            hit_eos = True
        else:
            gen.append(first)

        t_dec0 = time.perf_counter()
        steps = 0
        if not hit_eos and len(gen) < max_new:
            steps, hit_eos = self._decode_loop(gen, max_new)

        wrapped = False
        if (not hit_eos) and wrapup_tokens > 0 and wrapup_prefix_ids:
            m = len(user_marker_ids)
            has_user = m > 0 and any(
                gen[j:j + m] == user_marker_ids
                for j in range(max(0, len(gen) - m - 256), len(gen) - m + 1)
            )
            if not has_user:
                wrapped = True
                cur = self.dll.mg_cur_tok(self.h)
                ext = ([cur] if cur >= 0 else []) + list(wrapup_prefix_ids)
                earr = (ctypes.c_int * len(ext))(*ext)
                gen.extend(wrapup_prefix_ids)
                first_w = self.dll.mg_extend(self.h, earr, len(ext))
                if first_w >= 0 and first_w not in STOP_IDS:
                    gen.append(first_w)
                    w_steps, _ = self._decode_loop(gen, len(gen) - 1 + wrapup_tokens)
                    steps += w_steps

        t_dec = time.perf_counter() - t_dec0
        t_tot = time.perf_counter() - t_start
        return {
            "gen_ids": gen,
            "n_tok": len(gen),
            "steps": steps,
            "t_pf": t_pf,
            "t_dec": t_dec,
            "t_tot": t_tot,
            "wrapped": wrapped,
        }

    def close(self):
        if self.h:
            self.dll.mg_destroy(self.h)
            self.h = None


def split_ta(tok: Tokenizer, gen_ids: list, user_marker_ids: list):
    m = len(user_marker_ids)
    pos = -1
    for i in range(len(gen_ids) - m, -1, -1):
        if gen_ids[i:i + m] == user_marker_ids:
            pos = i
            break
    if pos >= 0:
        return tok.decode(gen_ids[:pos], skip_special_tokens=True).strip(), tok.decode(gen_ids[pos + m:], skip_special_tokens=True).strip()
    return "", tok.decode(gen_ids, skip_special_tokens=True).strip()


def run_aime_arm(runner: MG2Runner, tok: Tokenizer, aime: list, arm_name: str, lora_scale: float,
                 wrapup_ids: list, user_marker_ids: list, out_dir: Path, force: bool = False):
    out_f = out_dir / f"aime_{arm_name}.json"
    if out_f.exists() and not force:
        res = json.loads(out_f.read_text(encoding="utf-8"))
        if len(res.get("greedy_vec", [])) == len(aime):
            print(f"[CACHE] Loaded {out_f.name}: {res['greedy_1x']}/{len(aime)} ({res['greedy_pct']:.2f}%) | {res['decode_tps']:.1f} tok/s", flush=True)
            return res

    runner.set_lora_scale(lora_scale)
    t0 = time.perf_counter()
    vec, toks, steps_l, dec_s_l, tot_s_l, preds = [], [], [], [], [], []
    n_wrap = 0

    for i, r in enumerate(aime):
        prompt = build_mg_prompt(
            r["problem"] + "\n\nSolve the problem step by step and put your final integer answer (between 0 and 999) inside \\boxed{}.",
            effort="medium", force_user=False,
        )
        pids = tok.encode(prompt, add_special_tokens=False).ids
        o = runner.generate(pids, max_new=2560, wrapup_prefix_ids=wrapup_ids, wrapup_tokens=192, user_marker_ids=user_marker_ids)
        th, ans = split_ta(tok, o["gen_ids"], user_marker_ids)
        p = extract_aime_int(ans)
        if p is None:
            p = extract_aime_int(th)
        ok = int(p is not None and int(p) == int(r["answer"]))
        vec.append(ok)
        toks.append(o["n_tok"])
        steps_l.append(o["steps"])
        dec_s_l.append(o["t_dec"])
        tot_s_l.append(o["t_tot"])
        preds.append({"id": r["id"], "gold": r["answer"], "pred": p, "ok": ok, "n_tok": o["n_tok"], "t_tot": round(o["t_tot"], 2), "wrapped": o["wrapped"]})
        if o["wrapped"]:
            n_wrap += 1

        if (i + 1) % 10 == 0 or (i + 1) == len(aime):
            cur_tps = sum(toks) / max(1e-6, sum(dec_s_l))
            cur_em = sum(toks) / max(1, sum(steps_l))
            print(f"  [AIME {arm_name}] {i+1:2d}/{len(aime)} | pass={sum(vec):2d}/{i+1:2d} ({100*sum(vec)/(i+1):5.1f}%) | avg_tok={np.mean(toks):6.1f} | {cur_tps:5.1f} tok/s (em={cur_em:.2f}) | wrap={n_wrap} | {(time.perf_counter()-t0)/60:.1f}m", flush=True)

    tot_tok = sum(toks)
    tot_dec = sum(dec_s_l)
    tot_steps = sum(steps_l)
    elapsed_s = time.perf_counter() - t0
    res = {
        "arm": arm_name, "lora_scale": lora_scale, "n": len(aime),
        "greedy_1x": sum(vec), "greedy_pct": round(100.0 * sum(vec) / len(aime), 2),
        "avg_tok_greedy": round(float(np.mean(toks)), 1),
        "total_tokens": tot_tok, "total_steps": tot_steps,
        "decode_tps": round(tot_tok / max(1e-6, tot_dec), 1),
        "e2e_tps": round(tot_tok / max(1e-6, sum(tot_s_l)), 1),
        "avg_emit": round(tot_tok / max(1, tot_steps), 2),
        "ms_per_step": round(1000.0 * tot_dec / max(1, tot_steps), 2),
        "avg_sec_per_prob": round(sum(tot_s_l) / len(aime), 2),
        "elapsed_min": round(elapsed_s / 60.0, 2),
        "n_wrapped": n_wrap,
        "greedy_vec": vec,
        "details": preds,
    }
    out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f">>> [AIME DONE {arm_name}] {res['greedy_1x']}/{len(aime)} ({res['greedy_pct']:.2f}%) | tok={res['avg_tok_greedy']:.1f} | {res['decode_tps']:.1f} tok/s | {res['avg_sec_per_prob']:.2f} s/prob | {res['elapsed_min']:.2f}m", flush=True)
    return res


def run_lcb_arm(runner: MG2Runner, tok: Tokenizer, lcb: list, arm_name: str, lora_scale: float,
                wrapup_ids: list, user_marker_ids: list, out_dir: Path, force: bool = False):
    out_f = out_dir / f"lcb_{arm_name}.json"
    if out_f.exists() and not force:
        res = json.loads(out_f.read_text(encoding="utf-8"))
        if len(res.get("greedy_vec", [])) == len(lcb):
            print(f"[CACHE] Loaded {out_f.name}: {res['greedy_1x']}/{len(lcb)} ({res['greedy_pct']:.2f}%) | {res['decode_tps']:.1f} tok/s", flush=True)
            return res

    runner.set_lora_scale(lora_scale)
    t0 = time.perf_counter()
    ans_list, toks, steps_l, dec_s_l, tot_s_l, wrapped_l = [], [], [], [], [], []
    n_wrap = 0

    for i, r in enumerate(lcb):
        if r["starter_code"].strip():
            msg = f"Solve in Python 3.\n\n{r['content']}\n\nStarter code:\n```python\n{r['starter_code']}\n```\nOutput complete Python 3 code inside a ```python``` block."
        else:
            msg = f"Solve in Python 3 (stdin/stdout).\n\n{r['content']}\n\nOutput complete Python 3 code inside a ```python``` block."
        prompt = build_mg_prompt(msg, effort="medium", force_user=False)
        pids = tok.encode(prompt, add_special_tokens=False).ids
        o = runner.generate(pids, max_new=2048, wrapup_prefix_ids=wrapup_ids, wrapup_tokens=384, user_marker_ids=user_marker_ids)
        _, ans = split_ta(tok, o["gen_ids"], user_marker_ids)
        ans_list.append(ans)
        toks.append(o["n_tok"])
        steps_l.append(o["steps"])
        dec_s_l.append(o["t_dec"])
        tot_s_l.append(o["t_tot"])
        wrapped_l.append(o["wrapped"])
        if o["wrapped"]:
            n_wrap += 1

        if (i + 1) % 10 == 0 or (i + 1) == len(lcb):
            cur_tps = sum(toks) / max(1e-6, sum(dec_s_l))
            cur_em = sum(toks) / max(1, sum(steps_l))
            print(f"  [LCB-GEN {arm_name}] {i+1:3d}/{len(lcb)} | avg_tok={np.mean(toks):6.1f} | {cur_tps:5.1f} tok/s (em={cur_em:.2f}) | wrap={n_wrap} | {(time.perf_counter()-t0)/60:.1f}m", flush=True)

    t_grade0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=12) as pool:
        vec = [int(x) for x in pool.map(grade_lcb_one, zip(lcb, ans_list))]
    t_grade = time.perf_counter() - t_grade0

    tot_tok = sum(toks)
    tot_dec = sum(dec_s_l)
    tot_steps = sum(steps_l)
    elapsed_s = time.perf_counter() - t0
    details = [
        {"id": lcb[i]["id"], "difficulty": lcb[i]["difficulty"], "ok": vec[i], "n_tok": toks[i], "t_tot": round(tot_s_l[i], 2), "wrapped": wrapped_l[i]}
        for i in range(len(lcb))
    ]
    res = {
        "arm": arm_name, "lora_scale": lora_scale, "n": len(lcb),
        "greedy_1x": sum(vec), "greedy_pct": round(100.0 * sum(vec) / len(lcb), 2),
        "avg_tok_greedy": round(float(np.mean(toks)), 1),
        "total_tokens": tot_tok, "total_steps": tot_steps,
        "decode_tps": round(tot_tok / max(1e-6, tot_dec), 1),
        "e2e_tps": round(tot_tok / max(1e-6, sum(tot_s_l)), 1),
        "avg_emit": round(tot_tok / max(1, tot_steps), 2),
        "ms_per_step": round(1000.0 * tot_dec / max(1, tot_steps), 2),
        "avg_sec_per_prob": round(sum(tot_s_l) / len(lcb), 2),
        "grade_sec": round(t_grade, 1),
        "elapsed_min": round(elapsed_s / 60.0, 2),
        "n_wrapped": n_wrap,
        "greedy_vec": vec,
        "details": details,
    }
    out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f">>> [LCB DONE {arm_name}] {res['greedy_1x']}/{len(lcb)} ({res['greedy_pct']:.2f}%) | tok={res['avg_tok_greedy']:.1f} | {res['decode_tps']:.1f} tok/s | {res['avg_sec_per_prob']:.2f} s/prob | grade={t_grade:.1f}s | {res['elapsed_min']:.2f}m", flush=True)
    return res


def print_summary(aime_base, aime_lora, lcb_base, lcb_lora, is_full: bool):
    print("\n" + "=" * 92)
    print("FRONTIER COMBO RESULTS: 4.06 bpw EXL3-KFC (Base) vs 4.06 bpw + S2S-OPSD FP16 LoRA (5070 Ti)")
    print("=" * 92)

    if aime_base and aime_lora:
        m_a = exact_mcnemar_p(aime_base["greedy_vec"], aime_lora["greedy_vec"])
        print(f"AIME 25+26 ({aime_base['n']}):")
        print(f"  EXL3 4.06 Base : {aime_base['greedy_1x']:2d}/{aime_base['n']} ({aime_base['greedy_pct']:5.2f}%) | avg_tok={aime_base['avg_tok_greedy']:6.1f} | {aime_base['decode_tps']:5.1f} tok/s | {aime_base['avg_sec_per_prob']:5.2f} s/prob | {aime_base['ms_per_step']:5.2f} ms/step")
        print(f"  EXL3 4.06+LoRA : {aime_lora['greedy_1x']:2d}/{aime_lora['n']} ({aime_lora['greedy_pct']:5.2f}%) | avg_tok={aime_lora['avg_tok_greedy']:6.1f} | {aime_lora['decode_tps']:5.1f} tok/s | {aime_lora['avg_sec_per_prob']:5.2f} s/prob | {aime_lora['ms_per_step']:5.2f} ms/step")
        print(f"  Delta          : {m_a['delta']:+d} solves (+{m_a['b_wins']} / -{m_a['a_wins']}) | McNemar p(1-sided)={m_a['p_one_sided_b_gt_a']:.5f} p(2-sided)={m_a['p_two_sided']:.5f}")

    if lcb_base and lcb_lora:
        m_l = exact_mcnemar_p(lcb_base["greedy_vec"], lcb_lora["greedy_vec"])
        print(f"\nLiveCodeBench v6 ({lcb_base['n']}):")
        print(f"  EXL3 4.06 Base : {lcb_base['greedy_1x']:3d}/{lcb_base['n']} ({lcb_base['greedy_pct']:5.2f}%) | avg_tok={lcb_base['avg_tok_greedy']:6.1f} | {lcb_base['decode_tps']:5.1f} tok/s | {lcb_base['avg_sec_per_prob']:5.2f} s/prob | {lcb_base['ms_per_step']:5.2f} ms/step")
        print(f"  EXL3 4.06+LoRA : {lcb_lora['greedy_1x']:3d}/{lcb_lora['n']} ({lcb_lora['greedy_pct']:5.2f}%) | avg_tok={lcb_lora['avg_tok_greedy']:6.1f} | {lcb_lora['decode_tps']:5.1f} tok/s | {lcb_lora['avg_sec_per_prob']:5.2f} s/prob | {lcb_lora['ms_per_step']:5.2f} ms/step")
        print(f"  Delta          : {m_l['delta']:+d} solves (+{m_l['b_wins']} / -{m_l['a_wins']}) | McNemar p(1-sided)={m_l['p_one_sided_b_gt_a']:.5f} p(2-sided)={m_l['p_two_sided']:.5f}")

    if aime_base and aime_lora and lcb_base and lcb_lora:
        comb_base = aime_base["greedy_vec"] + lcb_base["greedy_vec"]
        comb_lora = aime_lora["greedy_vec"] + lcb_lora["greedy_vec"]
        m_c = exact_mcnemar_p(comb_base, comb_lora)
        n_tot = len(comb_base)
        print(f"\nCombined Frontier ({n_tot}):")
        print(f"  EXL3 4.06 Base : {sum(comb_base):3d}/{n_tot} ({100*sum(comb_base)/n_tot:5.2f}%)")
        print(f"  EXL3 4.06+LoRA : {sum(comb_lora):3d}/{n_tot} ({100*sum(comb_lora)/n_tot:5.2f}%)")
        print(f"  Delta          : {m_c['delta']:+d} solves (+{m_c['b_wins']} / -{m_c['a_wins']}) | McNemar p(1-sided)={m_c['p_one_sided_b_gt_a']:.5f} p(2-sided)={m_c['p_two_sided']:.5f}")

        if is_full and (BF16_REF_DIR / "eval_v2_base_bf16.json").exists() and (BF16_REF_DIR / "eval_v2_s2s_opsd.json").exists():
            ref_b = json.loads((BF16_REF_DIR / "eval_v2_base_bf16.json").read_text(encoding="utf-8"))
            ref_l = json.loads((BF16_REF_DIR / "eval_v2_s2s_opsd.json").read_text(encoding="utf-8"))
            print("\n4-WAY COMPARISON VS TRUE UNQUANTIZED BF16 (Colab A100):")
            print(f"  AIME 25+26 (60)  | BF16 Base={ref_b['aime_25_26']['greedy_1x']}/60 ({ref_b['aime_25_26']['avg_tok_greedy']:.0f}t) | BF16+LoRA={ref_l['aime_25_26']['greedy_1x']}/60 ({ref_l['aime_25_26']['avg_tok_greedy']:.0f}t) | EXL3 Base={aime_base['greedy_1x']}/60 ({aime_base['avg_tok_greedy']:.0f}t) | EXL3+LoRA={aime_lora['greedy_1x']}/60 ({aime_lora['avg_tok_greedy']:.0f}t)")
            print(f"  LCB v6 (100)     | BF16 Base={ref_b['lcb_v6']['greedy_1x']}/100 ({ref_b['lcb_v6']['avg_tok_greedy']:.0f}t) | BF16+LoRA={ref_l['lcb_v6']['greedy_1x']}/100 ({ref_l['lcb_v6']['avg_tok_greedy']:.0f}t) | EXL3 Base={lcb_base['greedy_1x']}/100 ({lcb_base['avg_tok_greedy']:.0f}t) | EXL3+LoRA={lcb_lora['greedy_1x']}/100 ({lcb_lora['avg_tok_greedy']:.0f}t)")
            bf_b_c = ref_b["aime_25_26"]["greedy_1x"] + ref_b["lcb_v6"]["greedy_1x"]
            bf_l_c = ref_l["aime_25_26"]["greedy_1x"] + ref_l["lcb_v6"]["greedy_1x"]
            print(f"  Combined (160)   | BF16 Base={bf_b_c}/160 | BF16+LoRA={bf_l_c}/160 | EXL3 Base={sum(comb_base)}/160 | EXL3+LoRA={sum(comb_lora)}/160")
            m_q_b = exact_mcnemar_p(ref_b["aime_25_26"]["greedy_vec"] + ref_b["lcb_v6"]["greedy_vec"], comb_base)
            m_q_l = exact_mcnemar_p(ref_l["aime_25_26"]["greedy_vec"] + ref_l["lcb_v6"]["greedy_vec"], comb_lora)
            print(f"  EXL3 vs BF16     | Base delta={m_q_b['delta']:+d} (p2={m_q_b['p_two_sided']:.4f}) | LoRA delta={m_q_l['delta']:+d} (p2={m_q_l['p_two_sided']:.4f})")
    print("=" * 92, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="If >0, run only first N problems of AIME & LCB in a separate smoke dir")
    ap.add_argument("--only", choices=["all", "aime", "lcb"], default="all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--kv", default="fp16")
    ap.add_argument("--tree", type=int, default=16)
    args = ap.parse_args()

    out_dir = (OUT_DIR / "smoke") if args.smoke > 0 else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    wrapup_ids = tok.encode("<|eom|><|start|>assistant to=user<|message|>", add_special_tokens=False).ids
    user_marker_ids = tok.encode("assistant to=user<|message|>", add_special_tokens=False).ids

    aime, lcb = load_frontier_datasets()
    if args.smoke > 0:
        aime = aime[:args.smoke]
        lcb = lcb[:args.smoke]

    # Run Base arm cleanly WITHOUT LoRA loaded (zero LoRA overhead!), then LoRA arm WITH LoRA loaded!
    aime_base = aime_lora = lcb_base = lcb_lora = None

    need_base = (
        args.force
        or (args.only in ("all", "aime") and not (out_dir / "aime_base_exl3_406.json").exists())
        or (args.only in ("all", "lcb") and not (out_dir / "lcb_base_exl3_406.json").exists())
    )
    if need_base:
        runner = MG2Runner(use_lora=False, ctx=args.ctx, kv=args.kv, tree_width=args.tree)
        try:
            if args.only in ("all", "aime"):
                aime_base = run_aime_arm(runner, tok, aime, "base_exl3_406", 0.0, wrapup_ids, user_marker_ids, out_dir, force=args.force)
            if args.only in ("all", "lcb"):
                lcb_base = run_lcb_arm(runner, tok, lcb, "base_exl3_406", 0.0, wrapup_ids, user_marker_ids, out_dir, force=args.force)
        finally:
            runner.close()
    else:
        if args.only in ("all", "aime"):
            aime_base = json.loads((out_dir / "aime_base_exl3_406.json").read_text(encoding="utf-8"))
        if args.only in ("all", "lcb"):
            lcb_base = json.loads((out_dir / "lcb_base_exl3_406.json").read_text(encoding="utf-8"))

    need_lora = (
        args.force
        or (args.only in ("all", "aime") and not (out_dir / "aime_lora_exl3_406.json").exists())
        or (args.only in ("all", "lcb") and not (out_dir / "lcb_lora_exl3_406.json").exists())
    )
    if need_lora:
        runner = MG2Runner(use_lora=True, lora_scale=1.0, ctx=args.ctx, kv=args.kv, tree_width=args.tree)
        try:
            if args.only in ("all", "aime"):
                aime_lora = run_aime_arm(runner, tok, aime, "lora_exl3_406", 1.0, wrapup_ids, user_marker_ids, out_dir, force=args.force)
            if args.only in ("all", "lcb"):
                lcb_lora = run_lcb_arm(runner, tok, lcb, "lora_exl3_406", 1.0, wrapup_ids, user_marker_ids, out_dir, force=args.force)
        finally:
            runner.close()
    else:
        if args.only in ("all", "aime"):
            aime_lora = json.loads((out_dir / "aime_lora_exl3_406.json").read_text(encoding="utf-8"))
        if args.only in ("all", "lcb"):
            lcb_lora = json.loads((out_dir / "lcb_lora_exl3_406.json").read_text(encoding="utf-8"))

    print_summary(aime_base, aime_lora, lcb_base, lcb_lora, is_full=(args.smoke == 0))


if __name__ == "__main__":
    main()
