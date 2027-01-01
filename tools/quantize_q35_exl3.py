#!/usr/bin/env python3
"""Quantize Qwen3.5-9B / pewdsiepie/Ajax-9B (optionally with merged ajax-adapter + S2S-OPSD LoRA)
to ExLlamaV3 (EXL3) format for Whizzfer q35 Option B CUDA backend.

Features:
  - Optional pre-merge of 1+ LoRAs (ajax-adapter + lora_q35_s2s_opsd_*.pt) via tools/merge_q35_opsd.py
  - Sensitivity-aware Qwen3.5 EXL3 recipe:
      * Keeps small GatedDeltaNet in_proj_a / in_proj_b (4096x32) in exact FP16/BF16 (handled natively by q35!)
      * Higher precision (5.0-6.0 bpw) on attention k/v/q/o & lm_head, 4.0 bpw (zero-sW fast path!) on MLP & GDN!
      * Resulting 4.25 bpw EXL3 Ajax-9B is ~5.2 GB -> fits comfortably on 8 GB GPUs (RTX 3070) & runs at peak Tensor Core speed!

Example (single GPU 1 / RTX 3070 or Colab A100/L4):
  CUDA_VISIBLE_DEVICES=1 python tools/quantize_q35_exl3.py \
      --model /path/to/Ajax-9B-BF16 \
      --out   /path/to/Ajax-9B-EXL3-4.25bpw \
      --bpw 4.25 --head-bpw 6.0 \
      --lora /path/to/ajax-adapter/adapter_model.safetensors:64.0:1.0 \
      --lora /path/to/lora_q35_s2s_opsd_r1.pt:32.0:1.0
"""
import argparse
import os
import shutil
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description="Quantize Qwen3.5-9B / Ajax-9B (+ optional LoRAs) to EXL3 for Whizzfer q35")
    ap.add_argument("--model", required=True, help="Input HF BF16 Qwen3.5-9B / Ajax-9B directory")
    ap.add_argument("--out", required=True, help="Output EXL3 directory")
    ap.add_argument("--work-dir", default="", help="Scratch work directory for ExLlamaV3 converter")
    ap.add_argument("--bpw", type=float, default=4.25, help="Target average bits/weight (default 4.25; 4.0 triggers zero-sW fast path!)")
    ap.add_argument("--head-bpw", type=float, default=6.0, help="LM head bits/weight (default 6.0)")
    ap.add_argument("--lora", action="append", default=[], help="Optional LoRA(s) to merge before quantizing (path[:alpha[:scale]])")
    ap.add_argument("--exl3-convert", default="", help="Path to exllamav3 convert.py (auto-detected if omitted)")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = ap.parse_args()

    src_dir = os.path.abspath(args.model)
    out_dir = os.path.abspath(args.out)
    work_dir = os.path.abspath(args.work_dir) if args.work_dir else (out_dir + "_work")
    os.makedirs(work_dir, exist_ok=True)

    # 1. Optional lossless multi-LoRA BF16 merge before EXL3 quantization
    if args.lora:
        merged_dir = os.path.join(work_dir, "merged_bf16")
        cmd = [
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "merge_q35_opsd.py"),
            "--base-dir", src_dir,
            "--out-dir", merged_dir,
        ]
        for spec in args.lora:
            cmd += ["--lora", spec]
        print("[quantize_q35_exl3] Step 1 (Merge LoRAs):", " ".join(cmd))
        if not args.dry_run:
            subprocess.check_call(cmd)
        src_dir = merged_dir

    # 2. Locate ExLlamaV3 converter
    conv_py = args.exl3_convert
    if not conv_py:
        for cand in (
            shutil.which("exl3_convert"),
            os.path.expanduser("~/exllamav3/convert.py"),
            "/content/exllamav3/convert.py",
        ):
            if cand and os.path.isfile(cand):
                conv_py = cand
                break

    cmd = [
        sys.executable,
        conv_py or "exllamav3/convert.py",
        "-i", src_dir,
        "-o", out_dir,
        "-w", work_dir,
        "-b", f"{args.bpw:.2f}",
        "-hb", f"{args.head_bpw:.1f}",
    ]
    print("[quantize_q35_exl3] Step 2 (ExLlamaV3 Quantize):", " ".join(cmd))
    if args.dry_run:
        return
    if not conv_py:
        raise FileNotFoundError(
            "ExLlamaV3 convert.py not found. Install exllamav3 (git clone https://github.com/turboderp-org/exllamav3) "
            "and pass --exl3-convert /path/to/exllamav3/convert.py"
        )
    subprocess.check_call(cmd)
    print(f"[quantize_q35_exl3] Done! Serve with:\n  python server/serve_q35.py --model {out_dir}")


if __name__ == "__main__":
    main()
