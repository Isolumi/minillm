# Reproduce the llama.cpp comparison

Use the CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d) and its native server context. The [probe](llama.cpp) passes the same already formatted token IDs as MiniLLM and checks zero cached prompt tokens. The C++ wall timer starts before posting a task and ends after collecting the final tokens. It includes scheduling and internal copies. The Python pipe, JSON conversion of requests and replies, warmup, model load and process startup are outside that timer. The request limit is 1,152 tokens even if the backend rounds its physical cache capacity up.

Use the Bash variables in [the main reproduction instructions](../REPRODUCE.md) after staging the prompt manifest and DSpark. All build changes below go into a new, disposable directory.

```bash
probe="$PWD/$work/llama"
src="$probe/src"
build="$probe/build"
models="$probe/models"
mkdir -p "$models"
git init -q "$src"
git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git 2bbde6cd123cb9e344cb7fe4f58746c7f28a204d
git -C "$src" checkout -q --detach FETCH_HEAD
cp benchmarks/nvfp4/comparison/llama.cpp "$probe/runner.cpp"
cat >> "$src/tools/server/CMakeLists.txt" <<'EOF'

add_executable(minillm-probe "${PROJECT_SOURCE_DIR}/../runner.cpp")
target_include_directories(minillm-probe PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(minillm-probe PRIVATE server-context)
EOF
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_OPENSSL=OFF
cmake --build "$build" --target minillm-probe llama-quantize -j 3
```

[The GGUF repository](https://huggingface.co/ggml-org/Qwen3-8B-GGUF/blob/f437082300e3441b3c9247d181dfa1c27fc13eed/.src_sha) records the original Qwen and seven-token DSpark revisions. The fifteen-token model comes from the exact tensor file staged for vLLM. Preserve the whole directory during conversion. This comparison uses about 42 GB for models alone.

```bash
.venv/bin/hf download ggml-org/Qwen3-8B-GGUF .src_sha Qwen3-8B-BF16.gguf \
    dspark-Qwen3-8B-BF16.gguf dspark-Qwen3-8B-Q8_0.gguf \
    --revision f437082300e3441b3c9247d181dfa1c27fc13eed --local-dir "$models"
uv pip install --python "$py" --target "$probe/deps" protobuf==7.37.1 sentencepiece==0.2.3
PYTHONPATH="$probe/deps:$src/gguf-py" "$py" "$src/convert_hf_to_gguf.py" "$rival/flat_dspark" \
    --target-model-dir models/qwen3-8b --outtype bf16 --outfile "$models/dspark15.gguf"
(
    cd "$models" || exit 1
    for type in Q4_0 Q4_K_M; do
        "$build/bin/llama-quantize" Qwen3-8B-BF16.gguf "Qwen3-8B-$type.gguf" "$type" 4
        "$build/bin/llama-quantize" dspark15.gguf "dspark15-$type.gguf" "$type" 4
        "$build/bin/llama-quantize" dspark-Qwen3-8B-BF16.gguf "dspark-Qwen3-8B-$type.gguf" "$type" 4
    done
    "$build/bin/llama-quantize" dspark15.gguf dspark15-Q8_0.gguf Q8_0 4
    for type in Q4_K_S Q3_K_S IQ4_XS IQ4_NL; do
        "$build/bin/llama-quantize" Qwen3-8B-BF16.gguf "Qwen3-8B-$type.gguf" "$type" 4
    done
)
PYTHONPATH="$probe/deps:$src/gguf-py" "$py" "$src/convert_hf_to_gguf.py" "$work/nvidia" \
    --outtype auto --outfile "$models/Qwen3-8B-NVFP4.gguf"
(cd "$models" && sha256sum -c "$OLDPWD/benchmarks/nvfp4/comparison/llama.sha256")
```

The [file digests](llama.sha256) identify this machine's quantization outputs. Build and toolchain differences may affect the generated files. The pilot uses the same 12 development instructions and 18 development math problems as the vLLM sweep. Change the draft length, maximum guesses, quantization or probability threshold to match a pilot setting. Compare the selected configuration on both complete groups.

```bash
llama=("$py" -m benchmarks.nvfp4.comparison.llama --path "$rival" --out "$probe/out"
    --models "$models" --exe "$build/bin/minillm-probe")
choice=(--target Q4_K_S --draft 7 --length 7 --precision Q4_0 --threshold 0)
"${llama[@]}" "${choice[@]}" --groups pilot_instructions pilot_math
"$py" -m benchmarks.nvfp4.comparison.pilots --fork "$fork" --out "$probe/pilots.json" "$probe/out"
"${llama[@]}" "${choice[@]}" --groups instructions math
```

For the target precision sweep change only `--target`. The `NVFP4` option starts from the same pinned NVIDIA ModelOpt checkpoint as vLLM. Conversion repacks the FP4 weights and their per-tensor and per-block scales. The other targets use the pinned GGUF source. All runs use Qwen's original tokenizer IDs.

## Test the parent-conditioned tree fork

The [getraid fork](https://github.com/getraid/llama.cpp-dspark-pctree/tree/8aa1aa3ae189539fa4b5fce375824b93f366dba1) has its own DSpark tree builder. Reuse the same GGUF files and server probe. Build a separate binary for this revision, which uses an older stop-reason enum. Test a chain in that same binary to separate tree effects from changes between revisions.

```bash
pc="$probe/pctree"
mkdir -p "$pc"
git init -q "$pc/src"
git -C "$pc/src" fetch --depth 1 https://github.com/getraid/llama.cpp-dspark-pctree.git \
    8aa1aa3ae189539fa4b5fce375824b93f366dba1
git -C "$pc/src" checkout --detach FETCH_HEAD
cp benchmarks/nvfp4/comparison/llama.cpp "$pc/runner.cpp"
cat >> "$pc/src/tools/server/CMakeLists.txt" <<'EOF'

add_executable(minillm-probe "${PROJECT_SOURCE_DIR}/../runner.cpp")
target_include_directories(minillm-probe PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(minillm-probe PRIVATE server-context)
target_compile_definitions(minillm-probe PRIVATE MINILLM_PCTREE)
EOF
cmake -S "$pc/src" -B "$pc/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$pc/build" --target minillm-probe -j 3
tree_trial=("$py" -m benchmarks.nvfp4.comparison.llama --path "$rival" \
    --exe "$pc/build/bin/minillm-probe" --models "$models" --out "$work/competitors" \
    --target Q4_K_S --draft 7 --precision Q4_0 --length 7)
"${tree_trial[@]}" --fork-chain --groups instructions math
"${tree_trial[@]}" --pctree 3 16 --groups instructions math
```

The two numbers after `--pctree` specify local branching and total verifier nodes including the root. Omit `--groups` for the small pilot. The runner checks the requested tree mode against the binary and validates cached prompt counts, input length, stop IDs and the presence of speculative verification steps.
