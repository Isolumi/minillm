# Compare tqLLM with DSpine on one RTX 5090

This benchmark uses [tqLLM](https://github.com/turbo-tan/tqllm/tree/d1c788e835035d225416db1428d3b0850ed6d270)
through the project's native `Model` API. The [upstream implementation](https://github.com/turbo-tan/tqllm/blob/d1c788e835035d225416db1428d3b0850ed6d270/docs/models/dspine.md)
implements chain verification for Qwen3's 128-wide attention. Keep the default 16
verification columns. The first column holds the anchor, leaving up to 15 proposals.
The [native probe](tqllm.cpp) submits one formatted prompt, checks both Qwen stop
IDs as blocks arrive and times through the final GPU synchronization. The outer
clock also includes pipe transport. Each record keeps both times and the native
counter for reused prompt tokens. Prefix reuse is disabled.

## Build the control

Use the model files prepared for the [llama.cpp comparison](llama.md) and
the BF16 DSpine checkpoint in the [SGLang instructions](../REPRODUCE.md).
Keep the upstream checkout, including its NOTICE, in the local work directory.

```bash
area="$PWD/$work/tqllm"
rev=d1c788e835035d225416db1428d3b0850ed6d270
mkdir -p "$area/src"
git init -q "$area/repo"
git -C "$area/repo" fetch --depth=1 https://github.com/turbo-tan/tqllm.git "$rev"
git -C "$area/repo" archive "$rev" | tar -x -C "$area/src"
git -C "$area/repo" rev-parse FETCH_HEAD > "$area/sha"
export CUDA_HOME=/usr/local/cuda
cmake -S "$area/src" -B "$area/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTQLLM_MODELS=qwen -DTQLLM_MOE_ENGINES=OFF -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DBUILD_TESTING=OFF
cmake --build "$area/build" --target tqllm -j 4
c++ -std=c++20 -O3 -DNDEBUG -DCUDA_API_PER_THREAD_DEFAULT_STREAM=1 \
    -DTQLLM_ENABLE_MONGRELKV=0 -DTQLLM_WITH_CUDA=1 -I"$area/src/include" \
    -I"$CUDA_HOME/include" -c benchmarks/nvfp4/comparison/tqllm.cpp -o "$area/runner.o"
c++ -O3 "$area/runner.o" "$area/build/libtqllm.a" -L"$CUDA_HOME/lib64" \
    -Wl,-rpath,"$CUDA_HOME/lib64" -lcudart -lcuda -ldl -lrt -lcusolver -lcublas \
    -lculibos -lcublasLt -lcusparse -lnvJitLink -lcudadevrt -lcudart_static \
    -lrt -lpthread -ldl -o "$area/runner"
PYTHONPATH="$probe/src/gguf-py" "$py" "$area/src/tools/convert/dflash/dspine_hf_to_gguf.py" \
    "$rival/dspine" "$area/spine.gguf"
```

## Run the comparison

The logical context is 1,152 positions. The library requires another 17 scratch
rows even for the last shorter draft. Use BF16 KV, one slot and greedy sampling.
The `exact` field records the requested tqLLM precision setting. This build
warns at load time that Qwen3 still runs its approximate path with the flag
enabled. Its Qwen weights are quantized. Test agreement with FP16 separately.

```bash
control=("$py" -m benchmarks.nvfp4.comparison.tqllm --path "$rival" \
    --work "$area" --models "$models" --out "$work/competitors")
for width in 5 7 11 15; do
    "${control[@]}" --width "$width" --precision Q4_K_M
done
"${control[@]}" --width 11 --precision Q4_K_M --no-exact
```

By default this runs the 30 pilots. Add `--groups instructions math` to replay
the 320 initial requests. Use a new output directory for each repeat. Change
`--window` to limit drafter attention history while leaving the target context
unchanged. The default of `-1` reads the drafter's setting. Zero uses all prior
positions. The launcher records the file digests and checks the loaded model,
each prompt length and every stop.
