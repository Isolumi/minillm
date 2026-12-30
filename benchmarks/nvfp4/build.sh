#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$(realpath "$0")")
work=${1:-benchmarks/runs/nvfp4}
mkdir -p "$work"
# The block-scaled MMA instruction requires the architecture-specific target.
compile() {
    "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -shared -O3 --use_fast_math -std=c++17 \
        -gencode=arch=compute_120a,code=sm_120a -Xcompiler=-fPIC "$src/$1.cu" -o "$work/$2.so" "${@:3}"
}
compile matrix nvfp4 "$src/select.cu" "$src/bridge.cu"
compile feedback feedback
compile ../pctree/frontier bucket -DPCTREE_SHORTLIST=512
compile ../pctree/diagnostics/extend extend -DPCTREE_SHORTLIST=512
compile diagnostics/rows rows
compile diagnostics/tree tree -DPCTREE_SHORTLIST=512
compile prices spine -DPCTREE_SHORTLIST=128 -DPCTREE_DEPTH=31
compile diagnostics/tree tree_spine -DPCTREE_SHORTLIST=128 -DPCTREE_DEPTH=31
compile diagnostics/levels levels
compile diagnostics/three three
compile diagnostics/shortlist shortlist
