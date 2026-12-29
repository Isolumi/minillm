#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
work=${1:-benchmarks/runs/pctree}
mkdir -p "$work"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -shared -O3 --use_fast_math -std=c++17 -arch=sm_120 \
    -Xcompiler=-fPIC "$src/frontier.cu" -o "$work/pctree.so"
