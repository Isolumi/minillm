#!/usr/bin/env bash
# One process per score file, using the staged environments of the frozen trial.
# Run from the repo root. X, V, F and W refer to private artifacts, see README.
set -euo pipefail
: "${X:?study root}" "${V:?absolute rival root}" "${F:?fork root}" "${W:?absolute quality output directory}"
kind=$1
Q="$PWD/benchmarks/quality5090"
export MINILLM_NVFP4_WORK="$X/release287" MINILLM_PCTREE_WORK="$X/clean232/tree"
mkdir -p "$W"
case "$kind" in
    reference)
        exec "$F/safe" -m benchmarks.quality5090.reference "$W" \
            --parquet "$X"/wiki/wikitext-2-raw-v1/test-00000-of-00001.parquet \
            --audit "$X/language.json" ;;
    vllm)
        exec "$V/run" vllm -m benchmarks.quality5090.vllm --path "$V" --out "$W" \
            --xpress --xpress-passes 4 --xpress-topc 128 --xpress-kernel split \
            --variant noasync --lm-head nv4 ;;
    tensorrt_llm)
        exec "$V/run" trt -m benchmarks.quality5090.tensorrt_llm --path "$V" --out "$W" ;;
    sglang)
        a=$(realpath "$X/arb147")
        export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} CUDA_PATH=${CUDA_PATH:-/usr/local/cuda}
        export MAX_JOBS=2 FLASHINFER_JIT_PREBUILD_MAX_JOBS=2 TORCHINDUCTOR_COMPILE_THREADS=4
        export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
        export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
        export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
        export PATH="$V/arb/bin:$CUDA_HOME/bin:$PATH" PYTHONPATH="$a/packed/tree:$PWD"
        export LD_LIBRARY_PATH="$V/arb/lib:${LD_LIBRARY_PATH:-}"
        exec systemd-run --user --scope --quiet --collect -p MemoryMax=28G -p MemorySwapMax=0 \
            -p CPUQuota=600% "$V/arb/bin/python" -u -m benchmarks.quality5090.sglang \
            --path "$V" --out "$W" --n 64 --experts 0 --work "$a" --head nv4 --packed-scorer ;;
    minillm|dual3|fixed3)
        exec "$F/safe" -m benchmarks.quality5090.minillm --work "$MINILLM_NVFP4_WORK" \
            --fork "$X/clean232/fork" --pctree "$MINILLM_PCTREE_WORK" --out "$W" --variant "$kind" ;;
    torch_compile)
        exec "$V/run" vllm -m benchmarks.quality5090.torch_chain --path "$X/stage" --out "$W" ;;
    exllamav3)
        p=$(realpath "$X/exl")
        export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda
        export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MAX_JOBS=2 OPENBLAS_NUM_THREADS=1
        export PATH="$p/venv/bin:$CUDA_HOME/bin:$PATH"
        exec systemd-run --user --scope --quiet --collect -p MemoryMax=26G -p MemorySwapMax=0 \
            -p CPUQuota=550% "$p/venv/bin/python" -u -m benchmarks.quality5090.exllama \
            --model "$p/model3" --draft "$F/dflash" --out "$W" ;;
    llama_cpp|tqllm)
        exec "$F/safe" -m benchmarks.quality5090.gguf "$kind" \
            --models "$X/lcpp/models" --tq "$X/tq187" --out "$W" ;;
    tensorrt_edge)
        p=$(realpath "$V/dspark")
        lib="$V/ed/lib/python3.12/site-packages"
        exec podman run --rm --network=none --device=nvidia.com/gpu=0 --userns=keep-id \
            --security-opt=label=disable --memory=28g --memory-swap=28g --cpus=6 --shm-size=2g \
            -v "$PWD/benchmarks/baseline:$PWD/benchmarks/baseline:ro" \
            -v "$PWD/benchmarks/nvfp4:$PWD/benchmarks/nvfp4:ro" -v "$Q:$Q:ro" \
            -v "$V:$V:ro" -v "$p:$p:ro" -v "$W:$W:rw" -w "$V/edwork" \
            -e "LD_LIBRARY_PATH=$lib/tensorrt_libs:$lib/nvidia/cu13/lib:$lib/nvidia/cudnn/lib:/usr/lib/x86_64-linux-gnu" \
            -e "PATH=$V/ed/bin:/usr/bin:/bin" -e "PYTHONPATH=$V:$PWD" -e PYTHONDONTWRITEBYTECODE=1 \
            -e OMP_NUM_THREADS=2 -e MAX_JOBS=2 -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 \
            -e HF_HUB_DISABLE_PROGRESS_BARS=1 -e TOKENIZERS_PARALLELISM=false -e HOME=/tmp \
            -e "V=$V" -e "R=$PWD" localhost/minillm-edgellm:24.04 \
            python -u -m benchmarks.quality5090.edge --checkpoint "$V/ed_target" \
            --draft draft_nvfp4 --path "$V" --out "$W" --engine quick64 --width 64 --topk 8 \
            --proposal-tokens 15 ;;
    *) echo "Unknown scorer $kind" >&2; exit 64 ;;
esac
