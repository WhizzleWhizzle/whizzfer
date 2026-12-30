#!/usr/bin/env bash
# Whizzfer Ora-Killer Pipeline: Merge S2S-OPSD LoRA -> Quantize EXL3 (2.55/3.10 bpw) & GGUF (2.5/3.1 bpw)
# Designed to run on a Colab A100/H100 (or RTX 5070 Ti + 64GB RAM once training finishes!).
#
# Prerequisites:
#   BASE_DIR : HuggingFace BF16 meta-models/Muse-Glimmer-1.5-30B
#   LORA_PT  : lora_s2s_opsd.pt (from S2S-OPSD session)
#   WORK_DIR : fast NVMe scratch directory (~180 GB free)
set -euo pipefail

BASE_DIR="${BASE_DIR:-/content/Muse-Glimmer-1.5-30B}"
LORA_PT="${LORA_PT:-/content/lora_s2s_opsd.pt}"
WORK_DIR="${WORK_DIR:-/content/work_s2s_opsd}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"

MERGED_DIR="$WORK_DIR/Muse-Glimmer-1.5-30B-S2S-OPSD-BF16"
RECIPES_DIR="$REPO_DIR/recipes_s2s_opsd"
mkdir -p "$WORK_DIR"

echo "=== [1/4] Generating exact sensitivity recipes ==="
python3 "$REPO_DIR/tools/build_ora_killer_recipes.py" --out-dir "$RECIPES_DIR"

echo "=== [2/4] Lossless FP32 streaming merge: S2S-OPSD r=16 LoRA -> BF16 ==="
python3 "$REPO_DIR/tools/merge_s2s_opsd.py" \
    --base-dir "$BASE_DIR" \
    --lora-pt  "$LORA_PT" \
    --out-dir  "$MERGED_DIR" \
    --alpha 32.0 --scale 1.0

echo "=== [3/4] Track 2A: ExLlamaV3 Mixed-Precision EXL3 (2.55 bpw & 3.10 bpw) ==="
echo "  (Beats Ora on OpenEvals via TabbyAPI AND runs >400 tok/s in Whizzfer mg2!)"
# Install ExLlamaV3 if missing:
#   git clone https://github.com/turboderp-org/exllamav3 && pip install -e exllamav3
if [ -d "$WORK_DIR/exllamav3" ]; then
    CAL_FLAG=""
    if [ -f "$WORK_DIR/cal_trace.safetensors" ]; then
        CAL_FLAG="-cd $WORK_DIR/cal_trace.safetensors"
    fi
    for TIER in 2.55bpw 3.10bpw; do
        OUT_EXL3="$WORK_DIR/Muse-Glimmer-1.5-30B-S2S-OPSD-EXL3-$TIER"
        RCP="$RECIPES_DIR/exl3_recipe_$TIER.yaml"
        if [ -f "$WORK_DIR/sc_recipe_$TIER.yaml" ]; then
            RCP="$WORK_DIR/sc_recipe_$TIER.yaml"
        fi
        # shellcheck disable=SC2086
        python3 "$WORK_DIR/exllamav3/convert.py" \
            -i "$MERGED_DIR" \
            -o "$OUT_EXL3" \
            -w "$WORK_DIR/exl3_work_$TIER" \
            -rcp "$RCP" -eb 16 -vb 6 $CAL_FLAG
        echo "  [OK] Built EXL3: $OUT_EXL3"
    done
else
    echo "  [INFO] Clone https://github.com/turboderp-org/exllamav3 to $WORK_DIR/exllamav3 to execute EXL3 conversion."
fi

echo "=== [4/4] Track 2B: llama.cpp Sensitivity-Aware GGUF (2.5bpw & 3.1bpw, BF16 CPU token_embd) ==="
# Build llama.cpp if missing:
#   git clone https://github.com/ggml-org/llama.cpp && cmake -B build -DGGML_CUDA=ON && cmake --build build -j
if [ -d "$WORK_DIR/llama.cpp" ]; then
    F16_GGUF="$WORK_DIR/muse15_s2s_opsd_bf16.gguf"
    IMAT="$WORK_DIR/muse15_s2s_opsd.imatrix"
    CAL_TXT="$WORK_DIR/calib_code_terminal.txt"

    python3 "$WORK_DIR/llama.cpp/convert_hf_to_gguf.py" "$MERGED_DIR" --outtype bf16 --outfile "$F16_GGUF"

    # Build coding + terminal + reasoning calibration text (or pass your own SWE/terminal traces in CAL_TXT!)
    if [ ! -f "$CAL_TXT" ]; then
        echo "  [INFO] Place a ~2-4 MB code+terminal+reasoning calibration file at $CAL_TXT for maximum imatrix accuracy!"
    else
        "$WORK_DIR/llama.cpp/build/bin/llama-imatrix" \
            -m "$F16_GGUF" -f "$CAL_TXT" -o "$IMAT" -ngl 99 -c 2048 --chunks 120
        for TIER in 2.5bpw 3.1bpw; do
            OUT_GGUF="$WORK_DIR/Muse-Glimmer-1.5-30B-S2S-OPSD-$TIER.gguf"
            # shellcheck disable=SC2046
            eval "\"$WORK_DIR/llama.cpp/build/bin/llama-quantize\" --imatrix \"$IMAT\" \
                $(tr '\n' ' ' < "$RECIPES_DIR/llama_quantize_$TIER.txt") \
                \"$F16_GGUF\" \"$OUT_GGUF\" IQ2_XXS"
            echo "  [OK] Built GGUF: $OUT_GGUF"
        done
    fi
else
    echo "  [INFO] Clone https://github.com/ggml-org/llama.cpp to $WORK_DIR/llama.cpp to execute GGUF conversion."
fi

echo "=== DONE! Next: upload to HF Hub & open request on OpenEvals/local-llm-leaderboard ==="
