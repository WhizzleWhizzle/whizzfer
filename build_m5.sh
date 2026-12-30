#!/usr/bin/env bash
# Build the Mistral 5 Nano engine CLI (build_m5/m5) and shared library (build_m5/libm5.so) on Linux.
# Usage: ./build_m5.sh [exe|so|dll]
# Options (environment variables):
#   CUDA_PATH   CUDA toolkit root (auto-detected from nvcc in PATH, /usr/local/cuda, or $HOME/cuda)
#   OUTDIR      output folder (default: build_m5)
#   CUDA_ARCH   GPU architectures, e.g. "80 86 89 120" (default: "80 86 120")
#   USE_AVXVNNI 1 to enable -mavxvnni (default: 0 for portable AVX2 across Xeon/EPYC A100 VMs)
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
  echo "build_m5.sh: CUDA toolkit (nvcc >= 12.8) not found; set CUDA_PATH or put nvcc in PATH" >&2
  exit 1
fi
export PATH="$CUDA_PATH/bin:$PATH"

OUTDIR="${OUTDIR:-build_m5}"
CUDA_ARCH="${CUDA_ARCH:-80 86 120}"
USE_AVXVNNI="${USE_AVXVNNI:-0}"
OBJ="$OUTDIR/obj_linux"
mkdir -p "$OUTDIR" "$OBJ"

ARCH=""
for a in $CUDA_ARCH; do
  ARCH="$ARCH -gencode arch=compute_${a},code=sm_${a}"
done

CPU_FLAGS="-O3,-fPIC,-pthread,-mavx2,-mfma,-mbmi,-mbmi2,-mpopcnt"
if [[ "$USE_AVXVNNI" == "1" ]]; then
  CPU_FLAGS="${CPU_FLAGS},-mavxvnni"
fi
COMMON="-O3 -lineinfo -std=c++17 -Xcompiler ${CPU_FLAGS} $ARCH -Isrc/m5 -diag-suppress 550,177"

echo "building m5 into $OUTDIR for sm $CUDA_ARCH (nvcc: $(command -v nvcc))"

SRCS=(src/m5/m5_engine.cu src/m5/m5_cpu.cpp src/m5/m5_load.cpp)
if [[ "$TARGET" != "so" && "$TARGET" != "dll" ]]; then
  SRCS+=(src/m5/m5_main.cpp)
fi
if [[ "$TARGET" != "exe" ]]; then
  SRCS+=(src/m5/m5_capi.cpp)
fi

for f in "${SRCS[@]}"; do
  base="$(basename "${f%.*}")"
  echo "compiling $f"
  # shellcheck disable=SC2086
  nvcc $COMMON --threads 0 -c "$f" -o "$OBJ/${base}.o"
done

SHARED=("$OBJ/m5_engine.o" "$OBJ/m5_cpu.o" "$OBJ/m5_load.o")
if [[ "$TARGET" != "so" && "$TARGET" != "dll" ]]; then
  echo "linking $OUTDIR/m5"
  # shellcheck disable=SC2086
  nvcc $COMMON "${SHARED[@]}" "$OBJ/m5_main.o" -o "$OUTDIR/m5" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/m5"
fi
if [[ "$TARGET" != "exe" ]]; then
  echo "linking $OUTDIR/libm5.so"
  # shellcheck disable=SC2086
  nvcc $COMMON -shared "${SHARED[@]}" "$OBJ/m5_capi.o" -o "$OUTDIR/libm5.so" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/libm5.so"
fi
