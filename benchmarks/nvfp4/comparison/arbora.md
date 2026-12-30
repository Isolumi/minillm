# Run the Arbora comparison on SM120

Use a clean copy of [SGLang](https://github.com/sgl-project/sglang/tree/f5866545186f27a8a01c1a083e8c32809b5506f3)
with the [Arbora authors' patches](https://github.com/FutureMLS-Lab/Arbora/tree/54018897a08a3c6b39388271f75bbf6c9554cc4a).
The [setup script](arbora_setup.py) builds separate trees for the single drafter
and the expert model. It checks the draft model source, the upstream patches
and the two generated SM120 kernel files. Run from the MiniLLM root after
[staging the NVIDIA checkpoint, prompts and DFlash2 weights](../REPRODUCE.md#give-vllm-a-dflash2-draft).

```bash
area="$PWD/$work/arbora"
mkdir -p "$area"
checkout() {
    git init -q "$area/$1"
    git -C "$area/$1" fetch --depth=1 "https://github.com/$2.git" "$3"
    git -C "$area/$1" checkout -q --detach FETCH_HEAD
}
checkout sg sgl-project/sglang f5866545186f27a8a01c1a083e8c32809b5506f3
checkout src FutureMLS-Lab/Arbora 54018897a08a3c6b39388271f75bbf6c9554cc4a
"$py" -m benchmarks.nvfp4.comparison.arbora_setup \
    --sglang "$area/sg" --arbora "$area/src" --out "$area"
uv venv --python 3.12 --seed "$area/venv"
ap="$area/venv/bin/python"
sed 's/^torch==2.13.0+cu130$/torch==2.13.0/' \
    "$area/src/arbora/requirements-sglang-main.txt" > "$area/pins.txt"
uv pip install --python "$ap" --no-deps -r "$area/pins.txt"
.venv/bin/hf download FutureMLS-Lab/Arbora \
    --revision 4f454a494401b4428ed3833709b8d85060ef3f4b \
    --include 'qwen3-8b/path-scorer/*' 'qwen3-8b/experts/*' --local-dir "$area/weights"
"$ap" "$area/src/arbora/path_scorer/build_scorer_export.py" "$rival/dflash2_arbora" \
    "$area/weights/qwen3-8b/path-scorer/qwen3-8b-path-scorer.safetensors" "$area/path"
```

The upstream lock file pins the kernel package separately. Use the PyPI build of
PyTorch 2.13.0 with CUDA 13, matching the [recorded environment](arbora.py).
Select the patched runtime in its own process. The first invocation compiles
kernels and can take several minutes. Initialization and warmup finish before
the timer starts.

```bash
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export CUDA_PATH="$CUDA_HOME" PATH="$area/venv/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=2 FLASHINFER_JIT_PREBUILD_MAX_JOBS=2 TORCHINDUCTOR_COMPILE_THREADS=4
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH="$area/venv/lib:${LD_LIBRARY_PATH:-}"
arbora_control() {
    local src=tree
    if [[ $1 != 0 ]]; then src=experts; fi
    if [[ " $* " == *" --packed-scorer "* ]]; then src=packed/$src; fi
    PYTHONPATH="$area/$src:$PWD" "$ap" -m benchmarks.nvfp4.comparison.arbora \
        --work "$area" --path "$rival" --out "$work/competitors" --experts "$@"
}
arbora_control 0 --n 16
arbora_control 0 --n 64
arbora_control 0 --method ddtree
arbora_control 0 --n 64 --draft fp8
arbora_control 0 --n 64 --head nv4
arbora_control 8
for count in 2 4 8; do arbora_control "$count" --fast; done
```

These commands run the 30-prompt pilot. Append `--groups instructions math`
for the 320-prompt trial. Each call passes one request and requires zero reused
tokens. A wider tree still uses a 16-row draft block. In expert mode the extra
request slots are internal branches in the draft graph. Qwen captures a batch
of one. Capping the pool at 16,384 tokens leaves room for graph capture without
changing the 1,152-token request limit.

## Which kernels changed?

* In the conventional expert control, Marlin handles the INT4 expert weights.
  Both variants use an output projection tile of 64 input features so its
  shared storage fits the 5090.
* With `--fast`, only the separate-stream expert path uses the local SM120
  adaptation. The frozen MLP runs on cuBLAS. The combined Hopper routine uses
  warp-group instructions unavailable on SM120. The adaptation removes those
  instructions, leaves one producer warp and eight expert warps, and traps if
  the combined path is requested. It keeps the expert arithmetic, tiles and
  transfers from the pinned source.
* The upstream fused selector and DDTree read a dense output matrix directly.
  The ordinary selector already supports packed heads. Use `--head nv4` or
  `--head fp8` after staging the corresponding output weights.

For a separate test of the fused scorer with a packed matrix, add
`--packed-scorer`. This selects a second source tree. Its candidate projection
checks for SGLang's quantized head and calls the existing quantization method.
It preserves the rest of the fused ranking kernel. These local variants have
the suffix `_packed` and include the modified module's SHA-256 in every trial.
DDTree needs this variant to use a quantized head.

Check the adapted kernel against PyTorch on the same unpacked four-bit weights.
The [GPU test](../../../tests/test_nvfp4_arbora.py) changes the active experts
and inputs, poisons the output buffers and checks both projections and the
complete expert after graph replay.

```bash
uv pip install --python "$ap" --target "$area/testenv" pytest==9.1.1
MINILLM_ARBORA_WORK="$area" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    PYTHONPATH="$area/testenv:$PWD:$area/experts" "$ap" -m pytest -q tests/test_nvfp4_arbora.py
```
