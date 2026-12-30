# Two more transfer checks

These one-launch checks use a single Python completion per problem and one short-answer question per passage. Keep their speeds and scores separate from the main mix. [The input builder](tasks.py) reads prompt columns only, verifies the parquet digests and requires the same 512-token output budget. All engines receive the same token IDs. Grading runs later in a separate process.

* [OpenAI HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) supplies 164 Python tasks. Use a chat prompt asking for self-contained code. Grade the first Python fence, or the raw text if there is no fence. No retries, test feedback, automatic imports or repairs. The number that pass all tests is a result of this chat protocol.
* [SQuAD 1.1](https://huggingface.co/datasets/rajpurkar/squad) supplies passages with multiple questions. Select the first question per distinct passage that fits in context. This gives 2,061 prompts, with a median of 199 input tokens. Report normalized exact match and token F1 against the best human answer. Exact token agreement with the FP16 model is a separate metric.

Use the variables and environment from [the reproduction instructions](../REPRODUCE.md). Use the same vLLM options for all three transfer groups. Set `baseline` and the `selected` array using the comparison chosen before testing.

```bash
extra="$work/external"
.venv/bin/hf download --repo-type dataset openai/openai_humaneval \
    --revision 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544 \
    openai_humaneval/test-00000-of-00001.parquet --local-dir "$extra"
.venv/bin/hf download --repo-type dataset rajpurkar/squad \
    --revision 7b6d24c440a36b6815f21b70d25016731768db1f \
    plain_text/validation-00000-of-00001.parquet --local-dir "$extra"
tasks=("$py" -m benchmarks.nvfp4.comparison.tasks "${paths[@]}" --data "$extra")
"${tasks[@]}" export --out "$work/taskstage/data.json"
for subdir in flat_dspark nv_kv16; do
    ln -s "$(realpath "$rival/$subdir")" "$work/taskstage/$subdir"
done
"${tasks[@]}" run --policy quick4 --out "$work/tasks-own.json"
"$vp" -m benchmarks.nvfp4.comparison.rival "${selected[@]}" --path "$work/taskstage" \
    --out "$work/tasks-v" --groups humaneval squad
"${tasks[@]}" run --policy reference --out "$work/tasks-fp16.json"
```

## Grade generated Python

[HumanEval's authors warn against running model-generated code directly](https://github.com/openai/human-eval#usage). The [judge](wasm.py) passes each answer to a fresh, fuel-limited CPython WebAssembly instance using [Wasmtime](https://docs.wasmtime.dev/security.html). It preopens only the guest standard library, read-only, and passes no host environment, network handles or standard streams. Limit guest memory to 160 MiB and fuel to 20 billion units per run. The host never interprets generated source. Verify the canonical solution and an empty submission for every task. Keep failures in the denominator.

```bash
uv venv --python 3.12 "$extra/judge"
judge="$extra/judge/bin/python"
uv pip install --python "$judge" wasmtime==51.0.0
curl -fsSL 'https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.3/python-3.15.3-wasi_sdk-33.zip' \
    -o "$extra/python.zip"
echo "5c16423350e8ea3fc91d197ba17a3bff79e3ff17e4378c8e47f8f69be277ae09  $extra/python.zip" | sha256sum -c - &&
    "$judge" -m zipfile -e "$extra/python.zip" "$extra/cpython"
CUDA_VISIBLE_DEVICES='' "${tasks[@]}" report --policy quick4 --against "$baseline" \
    --local-runs "$work/tasks-own.json" --external-runs "$work/tasks-v/"*.results.json \
    --fp16-runs "$work/tasks-fp16.json" --judge "$judge" --guest "$extra/cpython" \
    --out "$work/tasks-report.json"
```

## Compare several frozen runtimes

Use the same exported prompt IDs, greedy stops and 512-token cap with every runtime. For both the tasks and SPEED-Bench reports, add one `--control ENGINE DATA_DIRECTORY` per extra runtime. Engine names must match their recorded trials. Replace the directory with a list of raw files to select individual runs.

Each report keeps the named vLLM comparison and independently ranks all supplied alternatives on that workload. It recomputes the fastest runtime in each paired resample. On HumanEval and SQuAD it repeats the ranking with correct replies per second. The FP16 reference provides the task and exact-reply controls. These workloads remain separate from the instruction and math speed test.
