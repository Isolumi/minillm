"""Build the downloadable Part II examples and static MDX data from the repo root."""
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
with ZipFile(site / "public/minillm-lab.zip", "w", compression=ZIP_DEFLATED) as z:
    for p in paths + [Path("pyproject.toml"), Path("uv.lock"), Path(".python-version")]:
        z.write(p)
    z.write("guide/README.md", "README.md")
    for name in ("request.json", "verified.json", "minillm.json", "vllm.json", "vllm-requirements.txt"):
        z.write(runs / name)
