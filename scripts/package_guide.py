"""Build the downloadable guide examples and static MDX data from the repo root."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

parser = argparse.ArgumentParser()
parser.add_argument("site", type=Path, help="Path to hubert-xu-dotcom")
site = parser.parse_args().site
pages = site / "app/minillm"
runs = Path("benchmarks/baseline")
paths = [*sorted(Path("guide").glob("*.py")), *sorted(Path("minillm").rglob("*.py")),
         Path("main.py"), Path("benchmark.py")]
sources = {str(p): p.read_text() for p in paths if p.stem not in ("__init__", "triton_attention")}
(pages / "labSources.json").write_text(json.dumps(sources, indent=2) + "\n")

reports = {}
for name in ("minillm", "vllm"):
    run = json.loads((runs / f"{name}.json").read_text())
    reports[name] = {
        "stats": run["stats"], "environment": run["environment"]["packages"],
        "ms": [row["total_ms"] for row in run["rows"]],
    }
(pages / "labResults.json").write_text(json.dumps(reports, indent=2) + "\n")

# Keep the paired runner trials separate from the new, single-engine comparison.
norm = Path("benchmarks/rmsnorm")
runner = json.loads((norm / "runner.json").read_text())
kernels = json.loads((norm / "kernels.json").read_text())
results = {
    "paired": runner["stats"],
    "standalone": {name: json.loads((norm / f"{name}.json").read_text())["stats"]
                   for name in ("minillm", "vllm")},
    "shapes": {
        label: {
            "shape": row["shape"],
            "backends": {
                name: {key: run[key] for key in ("us", "torch_scratch_bytes", "kernel_launches", "error")}
                for name, run in row["backends"].items()
            },
        }
        for label, row in kernels["shapes"].items()
    },
}
(pages / "rmsnormResults.json").write_text(json.dumps(results, indent=2) + "\n")

with ZipFile(site / "public/minillm-lab.zip", "w", compression=ZIP_DEFLATED) as z:
    for p in paths + [Path("pyproject.toml"), Path("uv.lock"), Path(".python-version")]:
        z.write(p)
    z.write("guide/README.md", "README.md")
    for name in ("request.json", "verified.json", "minillm.json", "vllm.json", "vllm-requirements.txt"):
        z.write(runs / name)
    for name in ("kernels.json", "runner.json", "verified.json", "minillm.json", "vllm.json"):
        z.write(norm / name)
    z.write("tests/test_rmsnorm.py")
