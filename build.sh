#!/usr/bin/env bash
# Build whizzfer (CLI) and libwhizzfer.so (shared library used by server/serve.py) on Linux.
# Usage: ./build.sh [release|debug] [exe|so|dll]
# Options (environment variables):
#   CUDA_PATH   CUDA toolkit root (auto-detected from nvcc in PATH, /usr/local/cuda, or $HOME/cuda)
#   OUTDIR      output folder (default: build)
#   CUDA_ARCH   GPU architectures, e.g. "80 86 89 120" (default: "80 86 120")
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-release}"
TARGET="${2:-all}"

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
  echo "build.sh: CUDA toolkit (nvcc >= 12.8) not found; set CUDA_PATH or put nvcc in PATH" >&2
  exit 1
fi
export PATH="$CUDA_PATH/bin:$PATH"

OUTDIR="${OUTDIR:-build}"
CUDA_ARCH="${CUDA_ARCH:-80 86 120}"
OBJ="$OUTDIR/obj_linux"
mkdir -p "$OUTDIR" "$OBJ"

ARCH=""
for a in $CUDA_ARCH; do
  ARCH="$ARCH -gencode arch=compute_${a},code=sm_${a}"
done

OPT="-O3 -lineinfo"
HOST_OPT="-O3"
if [[ "$MODE" == "debug" ]]; then
  OPT="-O0 -G"
  HOST_OPT="-O0 -g"
fi

COMMON="$OPT -std=c++17 -Xcompiler ${HOST_OPT},-fPIC,-pthread $ARCH -Isrc -diag-suppress 550"

echo "building into $OUTDIR for sm $CUDA_ARCH (nvcc: $(command -v nvcc))"

SRCS=(src/engine.cu src/vision.cu src/gguf.cpp src/sysutil.cpp)
if [[ "$TARGET" != "so" && "$TARGET" != "dll" ]]; then
  SRCS+=(src/main.cu)
fi
if [[ "$TARGET" != "exe" ]]; then
  SRCS+=(src/capi.cu)
fi

# Two parallel ptxas processes (sm_86 + sm_120) can peak at ~15 GiB RAM; cap concurrency on <=24 GiB hosts (WSL2/CI)
if [[ -z "${NVCC_THREADS:-}" ]]; then
  MEM_KB=$(awk '/MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
  if [[ "$MEM_KB" -gt 0 && "$MEM_KB" -lt 25165824 ]]; then
    NVCC_THREADS=1
    SPLIT_COMPILE="${SPLIT_COMPILE:-4}"
  else
    NVCC_THREADS=0
    SPLIT_COMPILE="${SPLIT_COMPILE:-0}"
  fi
else
  SPLIT_COMPILE="${SPLIT_COMPILE:-0}"
fi

for f in "${SRCS[@]}"; do
  base="$(basename "${f%.*}")"
  echo "compiling $f"
  SC=""
  if [[ "$f" == *.cu && "$MODE" != "debug" ]]; then
    SC="--split-compile $SPLIT_COMPILE"
  fi
  # shellcheck disable=SC2086
  nvcc $COMMON $SC --threads "$NVCC_THREADS" -c "$f" -o "$OBJ/${base}.o"
done

SHARED=("$OBJ/engine.o" "$OBJ/vision.o" "$OBJ/gguf.o" "$OBJ/sysutil.o")
if [[ "$TARGET" != "so" && "$TARGET" != "dll" ]]; then
  echo "linking $OUTDIR/whizzfer"
  # shellcheck disable=SC2086
  nvcc $COMMON "$OBJ/main.o" "${SHARED[@]}" -o "$OUTDIR/whizzfer" -lcudart_static -ldl -lpthread -lrt
fi
if [[ "$TARGET" != "exe" ]]; then
  echo "linking $OUTDIR/libwhizzfer.so"
  # shellcheck disable=SC2086
  nvcc $COMMON -shared "$OBJ/capi.o" "${SHARED[@]}" -o "$OUTDIR/libwhizzfer.so" -lcudart_static -ldl -lpthread -lrt
fi
echo "built $OUTDIR"
