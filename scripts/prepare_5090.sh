#!/usr/bin/env bash
# Build just the fitted 5090 server and its timing control, using the pinned
# Qwen3-8B checkpoint from README.md. No comparisons or evaluation runs.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."

case "${1:-all}" in
    all|fetch|build|fit|check|dual|fixed) stage=${1:-all} ;;
    -h|--help)
        echo "bash scripts/prepare_5090.sh [all|fetch|build|fit|check|dual|fixed]"
        echo "By default, fetch, build, fit and check the four-bit decoder."
        echo "After setup, dual or fixed fits the selected three-bit MLP."
        echo "Use an idle RTX 5090 for fit, check, dual and fixed."
        exit 0
        ;;
    *) echo "Expected all, fetch, build, fit, check, dual or fixed" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "Use one stage per invocation." >&2; exit 2; fi

py=.venv/bin/python
model=${MINILLM_MODEL_PATH:-models/qwen3-8b}
fork=${MINILLM_FORK_WORK:-benchmarks/runs/forktree}
tree=${MINILLM_PCTREE_WORK:-benchmarks/runs/pctree}
work=${MINILLM_NVFP4_WORK:-benchmarks/runs/nvfp4}
train=$work/train
paths=(--model "$model" --fork "$fork" --pctree "$tree" --work "$work")
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PYTHONPATH="$fork/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

if [[ ! -x "$py" || ! -s "$model/model.safetensors.index.json" ]]; then
    echo "First install the project and download Qwen3-8B as described in README.md." >&2
    exit 1
fi

if [[ $stage == all || $stage == fetch ]]; then
    if ! "$py" -c 'import pyarrow; assert pyarrow.__version__ == "27.0.0"' 2>/dev/null; then
        uv pip install --python "$py" --target "$fork/deps" --no-deps pyarrow==27.0.0
    fi
    "$py" -m benchmarks.forktree.prepare --work "$fork"
    "$py" -m benchmarks.pctree.prepare --work "$tree"
    if [[ ! -s "$work/spine/config.json" || ! -s "$work/spine/model.safetensors" ]]; then
        .venv/bin/hf download tencent/Qwen3-8B-DSpine-b16 \
            --revision bdf1fb7373e72ef19139f66b4b259b9cac49bee6 \
            --local-dir "$work/spine" --include config.json --include model.safetensors
    fi
    if [[ ! -s "$train/instructions/data/train-00000-of-00001.parquet" ]]; then
        .venv/bin/hf download allenai/tulu-3-sft-personas-instruction-following \
            --repo-type dataset --revision fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e \
            data/train-00000-of-00001.parquet --local-dir "$train/instructions"
    fi
    if [[ ! -s "$train/math/main/train-00000-of-00001.parquet" ]]; then
        .venv/bin/hf download openai/gsm8k --repo-type dataset \
            --revision 740312add88f781978c0658806c59bc2815b9866 \
            main/train-00000-of-00001.parquet --local-dir "$train/math"
    fi
    # Catch incomplete local files before starting any GPU work.
    "$py" - "$work" "$train" <<'PY'
import sys
from pathlib import Path
from benchmarks.forktree.prepare import verify
from benchmarks.nvfp4.bridge.data import PARQUET, SOURCES
from benchmarks.nvfp4.spine import HASHES

work, train = map(Path, sys.argv[1:])
for name, sha in HASHES.items():
    verify(work / "spine" / name, sha)
for name, folder, _, _, sha in SOURCES:
    verify(train / name / folder / PARQUET, sha)
print("Verified DSpine and both training splits.")
PY
fi

if [[ $stage == all || $stage == build ]]; then
    PYTHON="$py" bash benchmarks/forktree/build.sh "$fork"
    bash benchmarks/pctree/build.sh "$tree"
    bash benchmarks/nvfp4/build.sh "$work"
fi

if [[ $stage == all || $stage == fit ]]; then
    # Never append to a failed fit or mix its tensors with a new attempt.
    # The individual collectors require a new destination for an incomplete stage.
    if [[ ! -s "$work/dev.json" ]]; then
        "$py" -m benchmarks.nvfp4.benchmark "${paths[@]}" \
            --suite dev --policies compact --out "$work/dev.json"
    fi
    if [[ ! -s "$work/calibration/manifest.json" ]]; then
        "$py" -m benchmarks.nvfp4.calibration "${paths[@]}" --dev "$work/dev.json"
    elif [[ ! -s "$work/output.safetensors" ]]; then
        "$py" -m benchmarks.nvfp4.calibration "${paths[@]}" --dev "$work/dev.json" --head-only
    fi
    if [[ ! -s "$work/spine.safetensors" ]]; then
        "$py" -m benchmarks.nvfp4.spine_basis "${paths[@]}" --out "$work/spine.safetensors"
    fi
    if [[ ! -s "$work/traces-2000/manifest.json" ]]; then
        "$py" -m benchmarks.nvfp4.bridge.data "${paths[@]}" --data "$train" \
            --count 2000 --out "$work/traces-2000"
    fi
    # The benchmark loads the unfitted-mask control too. The server uses
    # only the jointly fitted writes and masks from the second run.
    for name in bridge masks; do
        if [[ -s "$work/$name.json" && -s "$work/$name.safetensors" ]]; then continue; fi
        flags=()
        if [[ $name == masks ]]; then flags+=(--learn-masks); fi
        "$py" -m benchmarks.nvfp4.bridge.fit --model "$model" --work "$work" \
            --data "$work/traces-2000" --epochs 3 --rate 0.000025 --decay 0.06 \
            "${flags[@]}" --out "$work/$name.safetensors"
    done
fi

if [[ $stage == all || $stage == check ]]; then
    "$py" -m benchmarks.nvfp4.measure "${paths[@]}" --policies prompt_tiles4 \
        --prompt 'Which NBA team is based in Toronto?' --limit 32 --repeats 3
fi

if [[ $stage == dual || $stage == fixed ]]; then
    if [[ ! -s "$work/dev.json" || ! -s "$work/masks.safetensors" || ! -s "$work/three.so" ]]; then
        echo "Run bash scripts/prepare_5090.sh first." >&2
        exit 1
    fi
    if [[ ! -s "$work/three-$stage/manifest.json" ]]; then
        "$py" -m benchmarks.nvfp4.diagnostics.three "${paths[@]}" "--$stage" --dev "$work/dev.json"
    fi
fi
