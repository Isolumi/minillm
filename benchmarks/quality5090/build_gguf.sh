#!/usr/bin/env bash
# Link the quality harnesses against the existing benchmark builds.
set -euo pipefail
src="$(dirname "$(realpath "$0")")/gguf.cpp"
llama=${1:?llama.cpp benchmark root containing src and build}
tq=${2:?tqLLM benchmark root containing src and build}
dest=${3:?destination directory}
cuda=${CUDA_HOME:-/usr/local/cuda}
mkdir -p "$dest"
test "$(git -C "$llama/src" rev-parse HEAD)" = 2bbde6cd123cb9e344cb7fe4f58746c7f28a204d
test "$(cat "$tq/sha")" = d1c788e835035d225416db1428d3b0850ed6d270
lib=$(realpath "$llama/build/bin")
c++ -O2 -std=c++20 "$src" -I"$llama/src/include" -I"$llama/src/ggml/include" \
    -L"$lib" -Wl,-rpath,"$lib" -lllama -o "$dest/score-llama"
c++ -O3 -std=c++20 -DNDEBUG -DQUALITY_TQLLM -DCUDA_API_PER_THREAD_DEFAULT_STREAM=1 \
    -DTQLLM_ENABLE_MONGRELKV=0 -DTQLLM_WITH_CUDA=1 -I"$tq/src/include" -I"$cuda/include" \
    "$src" "$tq/build/libtqllm.a" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" \
    -lcudart -lcuda -ldl -lrt -lcusolver -lcublas -lculibos -lcublasLt -lcusparse \
    -lnvJitLink -lcudadevrt -lcudart_static -lrt -lpthread -ldl -o "$dest/score-tqllm"
