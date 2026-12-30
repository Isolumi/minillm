"""Prepare two scratch SGLang source trees with the pinned Arbora patches.

Arbora's combined Hopper kernel uses warp-group MMA. On SM120 we specialize
only the separate-stream INT4 path. Its frozen MLP already runs on cuBLAS.
The Marlin option does not call the architecture-specific kernel at all.
"""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

SGLANG = "f5866545186f27a8a01c1a083e8c32809b5506f3"
ARBORA = "54018897a08a3c6b39388271f75bbf6c9554cc4a"
PATCHES = {
    "base": "5c58cde3447e1efefa3747037f372fb4682ab691cf5078068c2f77d3cfa145e4",
    "tree": "3d9926e926d84cab1d13b4428097f73439d88a361090a240065751050a0ea9c0",
    "experts": "ea08bb8817b359ee2931b5f577bc90dc6c530be3d36ddbb95991169b360164c4",
}
KERNEL = "93c5cd940b6ca7ba92c39b2e0c5197cf16aacd8b16061a6f47e3bb27d9aee31b"
LAUNCH = "4c5d2a6ac381eb7d8f0e241716f1b1c33408ad71fe705351fe42cad36d03f828"


def read_checked(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Unexpected Arbora revision in {path.name}")
    return blob.decode()


def sm120(models):
    """Keep the upstream expert tiles, TMA transfers and arithmetic intact."""
    path = models / "exd_fused27.cu"
    src = read_checked(path, "09db5fe461ed4bc4df766991fd3d0637522c47604955c883d6f1eb0f2d8d7f9d")

    def replace_region(start, stop, value=""):
        nonlocal src
        i = src.index(start)
        src = src[:i] + value + src[src.index(stop, i) :]

    replace_region(
        "      if (kind == 0) {",
        "        const uint8_t* xs = st;",
        """      // Only Arbora's separate-stream expert path can enter this SM120 kernel.
      // The frozen MLP still runs through cuBLAS on the primary stream.
      if (kind != 1) __trap();
      {
""",
    )
    replace_region(
        "          if (item.x == 0) {",
        "            const size_t blk =",
        """          if (item.x != 1) __trap();
          {
""",
    )
    replace_region("DEVINL void wg_fence", "DEVINL int ld_acquire")
    replace_region("template <int N> DEVINL void wgmma_bf16", "#ifndef EXD_H")
    src = "\n".join(line for line in src.split("\n") if "setmaxnreg." not in line)
    # One producer warp and the eight expert warps. Reserve shared space
    # for the expert pipeline only, leaving room for its static buffers.
    src = src.replace("227 * 1024", "99 * 1024").replace("(SSB > ESB ? SSB : ESB)", "ESB")
    src = src.replace("bounds__(384, 1)", "bounds__(288, 1)").replace(
        "grid, 384, sm", "grid, 288, sm"
    )
    path.write_text(src)
    launcher = models / "dflash2_exd_fused27.py"
    code = launcher.read_text().replace("compute_90a,code=sm_90a", "compute_120a,code=sm_120a")
    launcher.write_text(code.replace('"9.0a"', '"12.0a"'))
    check_expert(models)


def check_expert(models):
    read_checked(models / "exd_fused27.cu", KERNEL)
    read_checked(models / "dflash2_exd_fused27.py", LAUNCH)


PACKED = "c3c2562dec2757d0b1296f3ec6adf6e2d80801f07067c23174e29e4c42d6edf6"


def packed_selector(full, out):
    """Make a separate overlay where fused callers use SGLang's packed-head dispatch."""
    source = Path("sglang/srt/models/dflash.py")
    code = read_checked(
        full / source,
        "5ba352261a0c5afef2268fbeddebe62862926f20e3729d4fe9cdcab48c23ac45",
    )
    old = "    if not use_quant_head:\n"
    if code.count(old) != 1:
        raise ValueError("Unexpected candidate projection")
    new = (
        "    use_quant_head = should_apply_lm_head_quant_method(\n"
        "        lm_head, getattr(lm_head, 'quant_method', None)\n"
        "    )\n"
        "    if not use_quant_head:\n"
        "        raise ValueError('This overlay requires a quantized head')\n"
    )
    end = code.index("    # A packed weight", code.index(old))
    shutil.copytree(full, out, ignore=shutil.ignore_patterns("__pycache__", "*.upstream"))
    (out / source).write_text(code[: code.index(old)] + new + code[end:])
    read_checked(out / source, PACKED)


def prepare(sglang, arbora, out):
    """Do not patch an installed runtime or reuse a previous overlay."""
    read_checked(
        sglang / "python/sglang/srt/models/dflash.py",
        "bfdef4b6ebe54f0ed88e04295310102c88b4b85798604f736cdb46320f3929ef",
    )
    patches = arbora / "arbora/serving/patches"
    checked = {
        key: read_checked(patches / f"f5866545-{key}.patch", sha) for key, sha in PATCHES.items()
    }
    # A source checkout has no generated _version.py. The patch is pinned
    # and its first hunk supplies both version values.
    _, base = checked["base"].split("--- a/sglang/srt/", 1)
    checked["base"] = "--- a/sglang/srt/" + base
    if any((out / name).exists() for name in ("tree", "experts", "packed")):
        raise FileExistsError("Prepare the overlays in a new directory")
    for mode in ("tree", "experts"):
        root = out / mode
        src = root / "sglang"
        shutil.copytree(
            sglang / "python/sglang",
            src,
            ignore=shutil.ignore_patterns("__pycache__", "_version.py"),
        )
        (src / "_version.py").write_text(
            "__version__ = version = '0.5.6.post3.dev9913+gf58665451'\n"
            "__version_tuple__ = version_tuple = (0, 5, 6, 'post3', 'dev9913', 'gf58665451')\n"
            "__commit_id__ = commit_id = 'gf58665451'\n"
        )
        for key in ("base", mode):
            subprocess.run(
                ["patch", "--batch", "--no-backup-if-mismatch", "-s", "-p1"],
                cwd=root,
                input=checked[key],
                text=True,
                check=True,
            )
        if mode == "experts":
            sm120(src / "srt/models")
        packed_selector(root, out / "packed" / mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang", type=Path, required=True)
    parser.add_argument("--arbora", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.sglang, args.arbora, args.out)
