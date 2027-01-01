#!/usr/bin/env bash
# Build Whizzfer q35 (Unified Qwen3.5-9B / Ajax-9B GGUF + EXL3 + Multi-LoRA + Continuous Batching) on Linux:
#   build_q35/q35        (CLI benchmark & test driver)
#   build_q35/libq35.so  (shared library used by server/serve_q35.py)
set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-all}"
if [[ -z "${CUDA_PATH:-}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    CUDA_PATH="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    CUDA_PATH=/usr/local/cuda
  elif [[ -x "$HOME/cuda/bin/nvcc" ]]; then
    CUDA_PATH="$HOME/cuda"
  fi
fi
export PATH="$CUDA_PATH/bin:$PATH"

OUTDIR="${OUTDIR:-build_q35}"
CUDA_ARCH="${CUDA_ARCH:-80 86 120}"
OBJ="$OUTDIR/obj_linux"
mkdir -p "$OUTDIR" "$OBJ"

ARCH=""
for a in $CUDA_ARCH; do
  ARCH="$ARCH -gencode arch=compute_${a},code=sm_${a}"
done

NVFLAGS="-O3 --use_fast_math -lineinfo -std=c++17 -Xcompiler -O3,-fPIC,-pthread,-mavx2,-mfma $ARCH -Isrc/q35 -Isrc/mg2 -Isrc -diag-suppress 550,177"
CXXFLAGS="-O3 -std=c++17 -fPIC -pthread -mavx2 -mfma -Isrc/q35 -Isrc/mg2 -Isrc -I$CUDA_PATH/include"
CXX="${CXX:-g++}"

echo "building q35 into $OUTDIR for sm $CUDA_ARCH"
# shellcheck disable=SC2086
$CXX $CXXFLAGS -c src/gguf.cpp -o "$OBJ/gguf.o"
# shellcheck disable=SC2086
$CXX $CXXFLAGS -c src/mg2/mg2_load.cpp -o "$OBJ/mg2_load.o"

GEMM_O="build_mg2/obj_linux/mg2_gemm.o"
if [[ ! -f "$GEMM_O" ]]; then
  GEMM_O="$OBJ/mg2_gemm.o"
  # shellcheck disable=SC2086
  nvcc $NVFLAGS --threads 0 -c src/mg2/mg2_gemm.cu -o "$GEMM_O"
fi

# shellcheck disable=SC2086
nvcc $NVFLAGS --threads 0 -c src/q35/q35_engine.cu -o "$OBJ/q35_engine.o"

SHARED=("$OBJ/q35_engine.o" "$GEMM_O" "$OBJ/gguf.o" "$OBJ/mg2_load.o")

if [[ "$TARGET" != "so" ]]; then
  # shellcheck disable=SC2086
  $CXX $CXXFLAGS -c src/q35/q35_main.cpp -o "$OBJ/q35_main.o"
  # shellcheck disable=SC2086
  nvcc $NVFLAGS "${SHARED[@]}" "$OBJ/q35_main.o" -o "$OUTDIR/q35" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/q35"
fi

if [[ "$TARGET" != "exe" ]]; then
  # shellcheck disable=SC2086
  $CXX $CXXFLAGS -c src/q35/q35_capi.cpp -o "$OBJ/q35_capi.o"
  # shellcheck disable=SC2086
  nvcc $NVFLAGS -shared "${SHARED[@]}" "$OBJ/q35_capi.o" -o "$OUTDIR/libq35.so" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/libq35.so"
fi
