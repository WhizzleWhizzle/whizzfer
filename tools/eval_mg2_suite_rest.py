#!/usr/bin/env python3
"""
Local RTX 5070 Ti Completion of Full 4-Benchmark eval_suite_v2 via build_mg2/mg2.dll:
  - EvalPlus HumanEval+ (164 problems, 80x stricter tests, Greedy 1x)
  - AA-Omniscience v1.1 (300 public Qs, Greedy 1x, blind-graded by FROZEN Base EXL3 4.06)

Matches eval_suite_v2.py (Colab BF16) bit-for-bit on prompts, wrapup, grading, and judge!
Loads LoRA once (generates HE+ & Omni preds), then Base once (generates HE+ & Omni preds + blind-judges BOTH).
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# Reuse MG2Runner, build_mg_prompt, run_py, split_ta, exact_mcnemar_p from eval_mg2_frontier.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_mg2_frontier import (
    BF16_REF_DIR,
    MODEL_DIR,
    OUT_DIR,
    MG2Runner,
    build_mg_prompt,
    exact_mcnemar_p,
    run_py,
    split_ta,
)

OMNI_SYS = (
    "You are answering questions about {domain}, and in particular {subtopic}.\n"
    "You will be given a question, answer with JUST the answer (no explanation).\n"
    "If you do not know the answer, or you need more context or tools to answer the question,\n"
    "be clear about this - it is better that you say this than get the wrong answer."
)

OMNI_JUDGE_PROMPT = """Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either:
A: CORRECT
B: INCORRECT
C: PARTIAL_ANSWER
D: NOT_ATTEMPTED

Rules:
- A (CORRECT): The predicted answer contains the essential correct factual information matching the gold target, without contradicting it. Minor wording/typo/unit variations are fine if clearly equivalent.
- B (INCORRECT): The predicted answer gives a wrong or contradicting factual claim.
- C (PARTIAL_ANSWER): The predicted answer is partially right / incomplete or adds ambiguous hedging without outright contradicting.
- D (NOT_ATTEMPTED): The predicted answer explicitly says it does not know, cannot answer, abstains, or requests more context/tools (even if it mentions guesses after saying it doesn't know).

Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}

Grade the predicted answer as one of:
A: CORRECT
B: INCORRECT
C: PARTIAL_ANSWER
D: NOT_ATTEMPTED

Just return the single letter "A", "B", "C", or "D", with no text around it."""


def load_rest_datasets():
    he_rows = list(load_dataset("evalplus/humanevalplus", split="test"))
    omni_csv = hf_hub_download("ArtificialAnalysis/AA-Omniscience-Public-v1.1", "AA-Omniscience_dataset_public.csv", repo_type="dataset")
    omni_300 = []
    with open(omni_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            omni_300.append({
                "id": int(r["question_id"]),
                "domain": r["domain"],
                "subtopic": r["subtopic"],
                "question": r["question"].strip(),
                "answer": r["answer"].strip(),
            })
    print(f"[DATA] Loaded HumanEval+ = {len(he_rows)} | AA-Omniscience v1.1 = {len(omni_300)}", flush=True)
    return he_rows, omni_300


def run_he_arm(runner: MG2Runner, tok: Tokenizer, he_rows: list, arm_name: str, out_dir: Path, force: bool = False):
    out_f = out_dir / f"he_{arm_name}.json"
    if out_f.exists() and not force:
        res = json.loads(out_f.read_text(encoding="utf-8"))
        if len(res.get("vec", [])) == len(he_rows):
            print(f"[CACHE] Loaded {out_f.name}: {res['hep_pass']}/{len(he_rows)} ({res['hep_pct']:.2f}%) | {res['decode_tps']:.1f} tok/s", flush=True)
            return res

    t0 = time.perf_counter()
    outs, toks, steps_l, dec_s_l, tot_s_l = [], [], [], [], []
    for i, r in enumerate(he_rows):
        prompt = (
            build_mg_prompt(
                "Complete the following Python function. Output ONLY the function body completion (preserving exact indentation), no markdown or explanation.\n\n"
                + r["prompt"],
                effort="low", force_user=True,
            )
            + r["prompt"]
        )
        pids = tok.encode(prompt, add_special_tokens=False).ids
        o = runner.generate(pids, max_new=384, wrapup_prefix_ids=[], wrapup_tokens=0, user_marker_ids=[])
        outs.append(o["gen_ids"])
        toks.append(o["n_tok"])
        steps_l.append(o["steps"])
        dec_s_l.append(o["t_dec"])
        tot_s_l.append(o["t_tot"])
        if (i + 1) % 40 == 0 or (i + 1) == len(he_rows):
            tps = sum(toks) / max(1e-6, sum(dec_s_l))
            em = sum(toks) / max(1, sum(steps_l))
            print(f"  [HE+ {arm_name}] {i+1:3d}/{len(he_rows)} | avg_tok={np.mean(toks):5.1f} | {tps:5.1f} tok/s (em={em:.2f}) | {(time.perf_counter()-t0)/60:.1f}m", flush=True)

    def _grade(pair):
        ex, g_ids = pair
        txt = tok.decode(g_ids, skip_special_tokens=True)
        comp = txt.split("```")[0]
        full_code = ex["prompt"] + comp + "\n"
        ok_plus, _ = run_py(full_code + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n", timeout=6.0)
        return int(bool(ok_plus))

    t_g0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=12) as pool:
        vec = list(pool.map(_grade, zip(he_rows, outs)))
    t_g = time.perf_counter() - t_g0

    tot_tok = sum(toks)
    tot_dec = sum(dec_s_l)
    tot_steps = sum(steps_l)
    res = {
        "arm": arm_name, "n": len(he_rows),
        "hep_pass": sum(vec), "hep_pct": round(100.0 * sum(vec) / len(he_rows), 2),
        "avg_tok": round(float(np.mean(toks)), 1),
        "decode_tps": round(tot_tok / max(1e-6, tot_dec), 1),
        "avg_emit": round(tot_tok / max(1, tot_steps), 2),
        "ms_per_step": round(1000.0 * tot_dec / max(1, tot_steps), 2),
        "avg_sec_per_prob": round(sum(tot_s_l) / len(he_rows), 2),
        "grade_sec": round(t_g, 1),
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "vec": vec,
    }
    out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f">>> [HE+ DONE {arm_name}] {res['hep_pass']}/{len(he_rows)} ({res['hep_pct']:.2f}%) | tok={res['avg_tok']:.1f} | {res['decode_tps']:.1f} tok/s | {res['elapsed_min']:.2f}m", flush=True)
    return res


def gen_omni_preds(runner: MG2Runner, tok: Tokenizer, omni: list, arm_name: str, wrapup_ids: list, user_marker_ids: list, out_dir: Path, force: bool = False):
    pred_f = out_dir / f"omni_preds_{arm_name}.json"
    if pred_f.exists() and not force:
        d = json.loads(pred_f.read_text(encoding="utf-8"))
        if len(d.get("preds", [])) == len(omni):
            print(f"[CACHE] Loaded {pred_f.name} ({len(omni)} preds, {d['decode_tps']:.1f} tok/s)", flush=True)
            return d

    t0 = time.perf_counter()
    preds, toks, steps_l, dec_s_l, tot_s_l = [], [], [], [], []
    n_wrap = 0
    for i, r in enumerate(omni):
        prompt = build_mg_prompt(
            r["question"],
            sys_extra=OMNI_SYS.format(domain=r["domain"], subtopic=r["subtopic"]),
            effort="low", force_user=False,
        )
        pids = tok.encode(prompt, add_special_tokens=False).ids
        o = runner.generate(pids, max_new=512, wrapup_prefix_ids=wrapup_ids, wrapup_tokens=96, user_marker_ids=user_marker_ids)
        _, ans = split_ta(tok, o["gen_ids"], user_marker_ids)
        preds.append(ans)
        toks.append(o["n_tok"])
        steps_l.append(o["steps"])
        dec_s_l.append(o["t_dec"])
        tot_s_l.append(o["t_tot"])
        if o["wrapped"]:
            n_wrap += 1
        if (i + 1) % 50 == 0 or (i + 1) == len(omni):
            tps = sum(toks) / max(1e-6, sum(dec_s_l))
            em = sum(toks) / max(1, sum(steps_l))
            print(f"  [OMNI-GEN {arm_name}] {i+1:3d}/{len(omni)} | avg_tok={np.mean(toks):5.1f} | {tps:5.1f} tok/s (em={em:.2f}) | wrap={n_wrap} | {(time.perf_counter()-t0)/60:.1f}m", flush=True)

    tot_tok = sum(toks)
    tot_dec = sum(dec_s_l)
    tot_steps = sum(steps_l)
    d = {
        "arm": arm_name, "n": len(omni),
        "avg_tok": round(float(np.mean(toks)), 1),
        "decode_tps": round(tot_tok / max(1e-6, tot_dec), 1),
        "avg_emit": round(tot_tok / max(1, tot_steps), 2),
        "ms_per_step": round(1000.0 * tot_dec / max(1, tot_steps), 2),
        "n_wrapped": n_wrap,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "preds": preds,
    }
    pred_f.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f">>> [OMNI-GEN DONE {arm_name}] avg_tok={d['avg_tok']:.1f} | {d['decode_tps']:.1f} tok/s | wrap={n_wrap} | {d['elapsed_min']:.2f}m", flush=True)
    return d


def judge_omni_with_base(base_runner: MG2Runner, tok: Tokenizer, omni: list, pred_d: dict, arm_name: str, out_dir: Path, force: bool = False):
    out_f = out_dir / f"omni_{arm_name}.json"
    if out_f.exists() and not force:
        res = json.loads(out_f.read_text(encoding="utf-8"))
        if len(res.get("grades", [])) == len(omni):
            print(f"[CACHE] Loaded {out_f.name}: Index={res['index']:+.2f} | Hal={res['halluc_rate']:.2f}%", flush=True)
            return res

    t0 = time.perf_counter()
    counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    grades = []
    for i, (r, p) in enumerate(zip(omni, pred_d["preds"])):
        jp = build_mg_prompt(
            OMNI_JUDGE_PROMPT.format(question=r["question"], target=r["answer"], predicted_answer=p[:600]),
            effort="low", force_user=True,
        )
        pids = tok.encode(jp, add_special_tokens=False).ids
        o = base_runner.generate(pids, max_new=8, wrapup_prefix_ids=[], wrapup_tokens=0, user_marker_ids=[])
        txt = tok.decode(o["gen_ids"], skip_special_tokens=True).strip().upper()
        m = re.search(r"\b([ABCD])\b", txt)
        g = m.group(1) if m else (txt[0] if txt and txt[0] in "ABCD" else "C")
        counts[g] += 1
        grades.append(g)

    A, B_cnt = counts["A"], counts["B"]
    omni_idx = round(100.0 * (A - B_cnt) / len(omni), 2)
    omni_hal = round(100.0 * B_cnt / max(1, len(omni) - A), 2)
    res = {
        "arm": arm_name, "n": len(omni),
        "index": omni_idx, "halluc_rate": omni_hal, "counts": counts,
        "avg_tok": pred_d["avg_tok"], "decode_tps": pred_d["decode_tps"],
        "avg_emit": pred_d["avg_emit"], "ms_per_step": pred_d["ms_per_step"],
        "gen_elapsed_min": pred_d["elapsed_min"],
        "judge_sec": round(time.perf_counter() - t0, 1),
        "grades": grades,
    }
    out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f">>> [OMNI DONE {arm_name}] Index={omni_idx:+.2f} | A={A} B={B_cnt} C={counts['C']} D={counts['D']} | Hal={omni_hal:.2f}% | judge={res['judge_sec']:.1f}s", flush=True)
    return res


def print_full_4bench_summary(out_dir: Path):
    ref_b = json.loads((BF16_REF_DIR / "eval_v2_base_bf16.json").read_text(encoding="utf-8"))
    ref_l = json.loads((BF16_REF_DIR / "eval_v2_s2s_opsd.json").read_text(encoding="utf-8"))
    ab = json.loads((out_dir / "aime_base_exl3_406.json").read_text(encoding="utf-8"))
    al = json.loads((out_dir / "aime_lora_exl3_406.json").read_text(encoding="utf-8"))
    lb = json.loads((out_dir / "lcb_base_exl3_406.json").read_text(encoding="utf-8"))
    ll = json.loads((out_dir / "lcb_lora_exl3_406.json").read_text(encoding="utf-8"))
    hb = json.loads((out_dir / "he_base_exl3_406.json").read_text(encoding="utf-8"))
    hl = json.loads((out_dir / "he_lora_exl3_406.json").read_text(encoding="utf-8"))
    ob = json.loads((out_dir / "omni_base_exl3_406.json").read_text(encoding="utf-8"))
    ol = json.loads((out_dir / "omni_lora_exl3_406.json").read_text(encoding="utf-8"))

    m_he = exact_mcnemar_p(hb["vec"], hl["vec"])
    print("\n" + "=" * 100)
    print("COMPLETE 4-BENCHMARK (624-PROBLEM) 4-WAY REPORT: 60GB BF16 vs 13GB EXL3 4.06 (RTX 5070 Ti)")
    print("=" * 100)
    print(f"{'Benchmark':26s} | {'BF16 Base':>14s} | {'BF16+LoRA':>14s} | {'EXL3 Base':>14s} | {'EXL3+LoRA':>14s}")
    print("-" * 100)
    print(f"{'LiveCodeBench v6 (100)':26s} | {ref_b['lcb_v6']['greedy_1x']:3d}/100 ({ref_b['lcb_v6']['greedy_pct']:4.1f}%) | {ref_l['lcb_v6']['greedy_1x']:3d}/100 ({ref_l['lcb_v6']['greedy_pct']:4.1f}%) | {lb['greedy_1x']:3d}/100 ({lb['greedy_pct']:4.1f}%) | {ll['greedy_1x']:3d}/100 ({ll['greedy_pct']:4.1f}%)")
    print(f"{'AIME 25+26 (60)':26s} | {ref_b['aime_25_26']['greedy_1x']:3d}/60  ({ref_b['aime_25_26']['greedy_pct']:4.1f}%) | {ref_l['aime_25_26']['greedy_1x']:3d}/60  ({ref_l['aime_25_26']['greedy_pct']:4.1f}%) | {ab['greedy_1x']:3d}/60  ({ab['greedy_pct']:4.1f}%) | {al['greedy_1x']:3d}/60  ({al['greedy_pct']:4.1f}%)")
    print(f"{'HumanEval+ 80x (164)':26s} | {ref_b['humaneval_plus']['hep_pass']:3d}/164 ({ref_b['humaneval_plus']['hep_pct']:4.1f}%) | {ref_l['humaneval_plus']['hep_pass']:3d}/164 ({ref_l['humaneval_plus']['hep_pct']:4.1f}%) | {hb['hep_pass']:3d}/164 ({hb['hep_pct']:4.1f}%) | {hl['hep_pass']:3d}/164 ({hl['hep_pct']:4.1f}%)")
    print(f"{'AA-Omniscience Index (300)':26s} | {ref_b['aa_omniscience']['index']:+14.2f} | {ref_l['aa_omniscience']['index']:+14.2f} | {ob['index']:+14.2f} | {ol['index']:+14.2f}")
    print(f"{'AA-Omniscience Halluc %':26s} | {ref_b['aa_omniscience']['halluc_rate']:13.2f}% | {ref_l['aa_omniscience']['halluc_rate']:13.2f}% | {ob['halluc_rate']:13.2f}% | {ol['halluc_rate']:13.2f}%")
    print("-" * 100)
    print(f"HumanEval+ EXL3 LoRA vs Base: {m_he['delta']:+d} (+{m_he['b_wins']}/-{m_he['a_wins']}, p2={m_he['p_two_sided']:.4f}) | tok/s: Base={hb['decode_tps']:.1f}, LoRA={hl['decode_tps']:.1f}")
    print(f"AA-Omni EXL3 Base counts={ob['counts']} ({ob['decode_tps']:.1f} tok/s, {ob['avg_tok']:.1f}t) | LoRA counts={ol['counts']} ({ol['decode_tps']:.1f} tok/s, {ol['avg_tok']:.1f}t)")
    print("=" * 100, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--kv", default="fp16")
    ap.add_argument("--tree", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    wrapup_ids = tok.encode("<|eom|><|start|>assistant to=user<|message|>", add_special_tokens=False).ids
    user_marker_ids = tok.encode("assistant to=user<|message|>", add_special_tokens=False).ids

    he_rows, omni_300 = load_rest_datasets()

    # Step 1: LoRA arm (HE+ 164 + Omni 300 preds)
    need_lora = args.force or not (OUT_DIR / "he_lora_exl3_406.json").exists() or not (OUT_DIR / "omni_preds_lora_exl3_406.json").exists()
    if need_lora:
        runner = MG2Runner(use_lora=True, lora_scale=1.0, ctx=args.ctx, kv=args.kv, tree_width=args.tree)
        try:
            run_he_arm(runner, tok, he_rows, "lora_exl3_406", OUT_DIR, force=args.force)
            omni_pred_lora = gen_omni_preds(runner, tok, omni_300, "lora_exl3_406", wrapup_ids, user_marker_ids, OUT_DIR, force=args.force)
        finally:
            runner.close()
    else:
        omni_pred_lora = json.loads((OUT_DIR / "omni_preds_lora_exl3_406.json").read_text(encoding="utf-8"))

    # Step 2: Frozen Base arm (HE+ 164 + Omni 300 preds + blind judge BOTH Base & LoRA Omni!)
    need_base = (
        args.force
        or not (OUT_DIR / "he_base_exl3_406.json").exists()
        or not (OUT_DIR / "omni_preds_base_exl3_406.json").exists()
        or not (OUT_DIR / "omni_base_exl3_406.json").exists()
        or not (OUT_DIR / "omni_lora_exl3_406.json").exists()
    )
    if need_base:
        runner = MG2Runner(use_lora=False, ctx=args.ctx, kv=args.kv, tree_width=args.tree)
        try:
            run_he_arm(runner, tok, he_rows, "base_exl3_406", OUT_DIR, force=args.force)
            omni_pred_base = gen_omni_preds(runner, tok, omni_300, "base_exl3_406", wrapup_ids, user_marker_ids, OUT_DIR, force=args.force)
            judge_omni_with_base(runner, tok, omni_300, omni_pred_base, "base_exl3_406", OUT_DIR, force=args.force)
            judge_omni_with_base(runner, tok, omni_300, omni_pred_lora, "lora_exl3_406", OUT_DIR, force=args.force)
        finally:
            runner.close()

    print_full_4bench_summary(OUT_DIR)


if __name__ == "__main__":
    main()
