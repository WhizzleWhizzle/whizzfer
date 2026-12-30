#!/usr/bin/env bash
# Build Whizzfer mg2 (EXL3 + DFlash-2 + Fused LoRA + Continuous Batching) on Linux:
#   build_mg2/mg2        (CLI benchmark & test driver)
#   build_mg2/libmg2.so  (shared library used by server/serve_mg2.py & whizzfer_batch.py)
# Usage: ./build_mg2.sh [all|exe|so|gemm]
# Options (environment variables):
#   CUDA_PATH   CUDA toolkit root (auto-detected from nvcc in PATH, /usr/local/cuda, or $HOME/cuda)
#   OUTDIR      output folder (default: build_mg2)
#   CUDA_ARCH   GPU architectures, e.g. "80" for A100, or "80 86 89 120" (default: "80 86 120")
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

if [[ -z "${CUDA_PATH:-}" || ! -x "$CUDA_PATH/bin/nvcc" ]]; then
  echo "build_mg2.sh: CUDA toolkit (nvcc >= 12.0) not found; set CUDA_PATH or put nvcc in PATH" >&2
  exit 1
fi
export PATH="$CUDA_PATH/bin:$PATH"

OUTDIR="${OUTDIR:-build_mg2}"
CUDA_ARCH="${CUDA_ARCH:-80 86 120}"
OBJ="$OUTDIR/obj_linux"
mkdir -p "$OUTDIR" "$OBJ"

ARCH=""
for a in $CUDA_ARCH; do
  ARCH="$ARCH -gencode arch=compute_${a},code=sm_${a}"
done

NVFLAGS="-O3 --use_fast_math -lineinfo -std=c++17 -Xcompiler -O3,-fPIC,-pthread,-mavx2,-mfma $ARCH -Isrc/mg2 -diag-suppress 550,177"
CXXFLAGS="-O3 -std=c++17 -fPIC -pthread -mavx2 -mfma -Isrc/mg2 -I$CUDA_PATH/include"
CXX="${CXX:-g++}"

echo "building mg2 into $OUTDIR for sm $CUDA_ARCH (nvcc: $(command -v nvcc))"

# Cache mg2_gemm.o unless rebuilt explicitly or source/arch changed
ARCH_STAMP="$OBJ/.cuda_arch"
REBUILD_GEMM=0
if [[ "$TARGET" == "gemm" || ! -f "$OBJ/mg2_gemm.o" || ! -f "$ARCH_STAMP" ]]; then
  REBUILD_GEMM=1
elif [[ "$(cat "$ARCH_STAMP")" != "$CUDA_ARCH" ]]; then
  REBUILD_GEMM=1
elif [[ "src/mg2/mg2_gemm.cu" -nt "$OBJ/mg2_gemm.o" || "src/mg2/mg2_exl3.cuh" -nt "$OBJ/mg2_gemm.o" || "src/mg2/mg2_gemm.h" -nt "$OBJ/mg2_gemm.o" ]]; then
  REBUILD_GEMM=1
fi

echo "compiling src/mg2/mg2_load.cpp"
# shellcheck disable=SC2086
$CXX $CXXFLAGS -c src/mg2/mg2_load.cpp -o "$OBJ/mg2_load.o"

if [[ "$REBUILD_GEMM" == "1" ]]; then
  echo "compiling src/mg2/mg2_gemm.cu"
  # shellcheck disable=SC2086
  nvcc $NVFLAGS --threads 0 -c src/mg2/mg2_gemm.cu -o "$OBJ/mg2_gemm.o"
  echo "$CUDA_ARCH" > "$ARCH_STAMP"
else
  echo "reusing cached $OBJ/mg2_gemm.o"
fi

echo "compiling src/mg2/mg2_engine.cu"
# shellcheck disable=SC2086
nvcc $NVFLAGS --threads 0 -c src/mg2/mg2_engine.cu -o "$OBJ/mg2_engine.o"

SHARED=("$OBJ/mg2_engine.o" "$OBJ/mg2_gemm.o" "$OBJ/mg2_load.o")

if [[ "$TARGET" != "so" && "$TARGET" != "dll" ]]; then
  echo "compiling src/mg2/mg2_main.cpp"
  # shellcheck disable=SC2086
  $CXX $CXXFLAGS -c src/mg2/mg2_main.cpp -o "$OBJ/mg2_main.o"
  echo "linking $OUTDIR/mg2"
  # shellcheck disable=SC2086
  nvcc $NVFLAGS "${SHARED[@]}" "$OBJ/mg2_main.o" -o "$OUTDIR/mg2" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/mg2"
fi

if [[ "$TARGET" != "exe" ]]; then
  echo "compiling src/mg2/mg2_capi.cpp"
  # shellcheck disable=SC2086
  $CXX $CXXFLAGS -c src/mg2/mg2_capi.cpp -o "$OBJ/mg2_capi.o"
  echo "linking $OUTDIR/libmg2.so"
  # shellcheck disable=SC2086
  nvcc $NVFLAGS -shared "${SHARED[@]}" "$OBJ/mg2_capi.o" -o "$OUTDIR/libmg2.so" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/libmg2.so"
fi
