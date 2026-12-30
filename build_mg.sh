#!/usr/bin/env bash
# Build the Muse Glimmer 1.5 + DFlash-2 engine CLI (build_mg/mg) and shared library (build_mg/libmg.so) on Linux.
# Usage: ./build_mg.sh [exe|so|dll]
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
  echo "build_mg.sh: CUDA toolkit (nvcc >= 12.8) not found; set CUDA_PATH or put nvcc in PATH" >&2
  exit 1
fi
export PATH="$CUDA_PATH/bin:$PATH"

OUTDIR="${OUTDIR:-build_mg}"
CUDA_ARCH="${CUDA_ARCH:-80 86 120}"
OBJ="$OUTDIR/obj_linux"
mkdir -p "$OUTDIR" "$OBJ"

ARCH=""
for a in $CUDA_ARCH; do
  ARCH="$ARCH -gencode arch=compute_${a},code=sm_${a}"
done

COMMON="-O3 -lineinfo -std=c++17 -Xcompiler -O3,-fPIC,-pthread,-mavx2,-mfma $ARCH -Isrc/mg -diag-suppress 550,177"

echo "building mg into $OUTDIR for sm $CUDA_ARCH (nvcc: $(command -v nvcc))"

SRCS=(src/mg/mg_engine.cu src/mg/mg_load.cpp)
if [[ "$TARGET" != "so" && "$TARGET" != "dll" ]]; then
  SRCS+=(src/mg/mg_main.cpp)
fi
if [[ "$TARGET" != "exe" ]]; then
  SRCS+=(src/mg/mg_capi.cpp)
fi

for f in "${SRCS[@]}"; do
  base="$(basename "${f%.*}")"
  echo "compiling $f"
  # shellcheck disable=SC2086
  nvcc $COMMON --threads 0 -c "$f" -o "$OBJ/${base}.o"
done

SHARED=("$OBJ/mg_engine.o" "$OBJ/mg_load.o")
if [[ "$TARGET" != "so" && "$TARGET" != "dll" ]]; then
  echo "linking $OUTDIR/mg"
  # shellcheck disable=SC2086
  nvcc $COMMON "${SHARED[@]}" "$OBJ/mg_main.o" -o "$OUTDIR/mg" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/mg"
fi
if [[ "$TARGET" != "exe" ]]; then
  echo "linking $OUTDIR/libmg.so"
  # shellcheck disable=SC2086
  nvcc $COMMON -shared "${SHARED[@]}" "$OBJ/mg_capi.o" -o "$OUTDIR/libmg.so" -lcudart_static -ldl -lpthread -lrt
  echo "built $OUTDIR/libmg.so"
fi
