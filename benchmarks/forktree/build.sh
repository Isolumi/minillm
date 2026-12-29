#!/usr/bin/env bash
# Build outside the source tree. Use PyTorch's cuBLASLt, as in the original sweep.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
work=${1:-benchmarks/runs/forktree}
mkdir -p "$work"
cuda=${CUDA_HOME:-/usr/local/cuda}
wheel=$("${PYTHON:-.venv/bin/python}" -c 'import sysconfig;print(sysconfig.get_path("purelib")+"/nvidia/cu13")')
"$cuda/bin/nvcc" -c -O3 --use_fast_math -std=c++17 -arch=sm_120 -Xcompiler=-fPIC \
    "$src/search.cu" -o "$work/search.o"
g++ -shared -O3 -fPIC -std=c++17 -I"$wheel/include" -I"$cuda/include" \
    "$src/linear.cpp" "$work/search.o" -L"$wheel/lib" -L"$cuda/lib64" \
    -Wl,-rpath,"$wheel/lib:$cuda/lib64" -l:libcublasLt.so.13 -lcudart -o "$work/forktree.so"
