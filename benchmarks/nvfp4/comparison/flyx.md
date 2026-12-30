# Reproduce the flyx comparison

Use the Bash variables and staged input IDs in [REPRODUCE.md](../REPRODUCE.md).
The [flyx checkout](https://github.com/enwove/flyx/tree/204261645738d01f808b078bf3c0345ca6b66df8)
stays separate from MiniLLM. This build targets the RTX 5090.

```bash
probe="$PWD/$work/flyx"
src="$probe/src"
build="$probe/build"
mkdir -p "$probe"
git init -q "$src"
git -C "$src" fetch --depth=1 https://github.com/enwove/flyx.git \
    204261645738d01f808b078bf3c0345ca6b66df8
git -C "$src" checkout -q --detach FETCH_HEAD
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DFLYX_CUDA_ARCHS=120-real -DFLYX_TESTS=OFF -DFLYX_TUNE_CANDIDATES=OFF \
    -DFLYX_CUDA_LINEINFO=OFF -DFLYX_COMPILER_CACHE=OFF -DFLYX_BUILD_UI=OFF
cmake --build "$build" --target libflyx.so libflyx-cuda.so -j3
g++ -c benchmarks/nvfp4/comparison/flyx.cpp -std=gnu++20 -O3 -fPIC \
    -DNDEBUG -DUTF8PROC_STATIC -I"$src" -I"$src/include" -I"$src/third_party" \
    -I"$src/third_party/utf8proc" -o "$probe/probe.o"
(
    cd "$build"
    g++ -shared -O3 "$probe/probe.o" libflyx_core.a libflyx_utf8proc.a \
        libflyx_jinja.a libflyx_xgrammar.a -ldl -pthread -Wl,-z,defs -o "$probe/probe.so"
)
```

Convert the pinned NVIDIA target once. The converter sees 1,155 tensors after we
exclude exactly 36 K and 36 V calibration scales. This control uses either 16-bit
KV entries or flyx's dynamic KV scaling. The original model files stay intact.

```bash
PYTHONPATH="$src/python/convert:$PWD" "$py" - "$rival/nv_kv16" "$probe/qwen.flyx" <<'PY'
import sys
from pathlib import Path
from benchmarks.nvfp4.comparison.flyx import export
export(*map(Path, sys.argv[1:]))
PY
sha256sum "$probe/qwen.flyx"
```

The target used here has SHA-256 `2b244263c33af7ed3e6a7ff0076e3052244d66a322a4d52e3a25124c595a1bbf`.
The standalone DSpine directory belongs at `$rival/dspine`. Use
`$rival/dspark`, `$rival/dflash2_arbora` and `$rival/dflash2_zeng` for
the other draft checkpoints.

```bash
fx=("$py" -m benchmarks.nvfp4.comparison.flyx --work "$probe" \
    --path "$rival" --out "$rival")
"${fx[@]}" --draft spine --shape chain --width 15 --kv 16
"${fx[@]}" --draft spine --shape auto --width 0 --kv 0
```

Start a separate process for each configuration. Leave the `FLYX_*` environment
variables unset. Omit `--groups` for the disjoint pilot, then pass
`--groups instructions math` for the 320-request comparison. Use a new
output directory for each repeat. The recorded active plan lists the draft
weight format and the rounds offered to the controller.

The [native adapter](flyx.cpp) reads the stop ID and checks the visible token count,
finish reason and zero reused prompt tokens on every request. Both relaxed
acceptance thresholds are zero. The [common timer](rival.py) includes passing
prompt IDs to the session, prefill, speculative decoding, native text handling
and copying the result back to Python. It excludes model loading, calibration,
warmup, file checksums and writing the results.
