"""07 · Time one engine per process. Run after guide.verify --baseline."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

from guide.request import BASELINE, CAPACITY, EOS, MODEL, REQUEST, REVISION, RUNS

WARMUPS, SAMPLES = 5, 30


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    files = [REQUEST, *sorted(Path("guide").glob("*.py")),
             *sorted(Path("minillm").rglob("*.py"))]
    return {str(p): digest(p) for p in files}


def latest_run():
    runs = sorted(RUNS.glob("*/verified.json"))
    return runs[-1].parent if runs else None


def environment():
    import torch
    def run(*args):
        cmd = subprocess.run(args, capture_output=True, text=True)
        return cmd.stdout.strip() if cmd.returncode == 0 else None

    packages = {}
    for name in ["torch", "triton", "transformers", "vllm"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(python=platform.python_version(), cuda=torch.version.cuda,
                gpu=run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
                commit=run("git", "rev-parse", "HEAD"),
                local_changes=run("git", "status", "--short", "--", "minillm", "guide"),
                packages=packages)


def prepare(name, request):
    ids = request["ids"]
    if name == "minillm":
        from minillm.runner import Runner
        model = Runner.from_pretrained(MODEL, capacity=CAPACITY)
        assert model.eos_ids == set(EOS)

        def generate():
            marks = []
            output = model.generate(ids, request["max_tokens"], marks)
            return output, marks

        return generate, dict(attention="PyTorch SDPA", cache="contiguous FP16",
                              rmsnorm=model.model.rmsnorm)

    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    from vllm import LLM, SamplingParams
    options = dict(model=str(MODEL), dtype="float16", kv_cache_dtype="auto",
                   max_model_len=CAPACITY, max_num_seqs=1, enable_prefix_caching=False,
                   gpu_memory_utilization=0.85, generation_config="vllm",
                   disable_log_stats=False, seed=0, attention_backend="FLASH_ATTN")
    model = LLM(**options)
    params = SamplingParams(temperature=0, max_tokens=request["max_tokens"],
                            stop_token_ids=EOS, detokenize=False)
    prompt = {"prompt_token_ids": ids}

    def generate():
        result = model.generate([prompt], params, use_tqdm=False)[0]
        assert list(result.prompt_token_ids) == ids
        return list(result.outputs[0].token_ids), result.metrics

    return generate, options


def summary(values):
    return dict(median=statistics.median(values),
                p95=sorted(values)[math.ceil(0.95 * len(values)) - 1])


def benchmark(name):
    import torch
    run = latest_run()
    if run is None:
        raise ValueError("Run python -m guide.verify --baseline first")
    path = run / f"{name}.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Start a new run with guide.verify --baseline.")
    request = json.loads(REQUEST.read_text())
    verified = json.loads((run / "verified.json").read_text())
    if verified["inputs"] != inputs():
        raise ValueError("Source or request changed. Repeat guide.verify --baseline.")
    assert request["revision"] == REVISION and len(request["ids"]) == 1024
    assert request["stop_ids"] == EOS and request["max_tokens"] == 128
    assert request["temperature"] == 0 and not request["enable_thinking"]
    generate, options = prepare(name, request)
    if name == "minillm" and options["rmsnorm"] != verified.get("rmsnorm", "eager"):
        raise ValueError("RMSNorm changed. Repeat guide.verify --baseline.")
    reference = verified["ids"]
    rows = []
    for i in range(WARMUPS + SAMPLES):
        if i == WARMUPS and name == "minillm":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        ids, marks = generate()
        elapsed = time.perf_counter() - start
        mismatch = next((j for j, (a, b) in enumerate(zip(reference, ids)) if a != b), None)
        if mismatch is None and len(ids) != len(reference):
            mismatch = min(len(ids), len(reference))
        if name == "minillm":
            ttft = marks[0] - start
            decode = marks[-1] - marks[0]
        else:
            ttft = marks.first_token_latency
            decode = marks.last_token_ts - marks.first_token_ts
        rows.append(dict(warmup=i < WARMUPS, total_ms=elapsed * 1000,
                         ttft_ms=ttft * 1000, mean_gap_ms=decode * 1000 / max(1, len(ids) - 1),
                         first_difference=mismatch, output_ids=ids))
        print(name, i + 1, round(elapsed, 3), "s", len(ids), "tokens, first difference:", mismatch, flush=True)
    measured = rows[WARMUPS:]
    stats = {key: summary([r[key] for r in measured]) for key in ("total_ms", "ttft_ms", "mean_gap_ms")}
    stats["tokens_per_second"] = sum(len(r["output_ids"]) for r in measured) * 1000 / sum(r["total_ms"] for r in measured)
    if name == "minillm":
        stats.update(peak_allocated=torch.cuda.max_memory_allocated(),
                     peak_reserved=torch.cuda.max_memory_reserved())
    python = ".venv/bin/python" if name == "minillm" else ".venv/vllm/bin/python"
    report = dict(engine=name, inputs=verified["inputs"], settings=options,
                  command=f"{python} -m guide.baseline {name}", environment=environment(),
                  context=CAPACITY, prefix_reuse=False, dtype="float16", kv_dtype="float16",
                  warmups=WARMUPS, samples=SAMPLES, stats=stats, rows=rows)
    with path.open("x") as f:
        f.write(json.dumps(report) + "\n")
    print(path)
    print(stats)


def compare(*, recorded=False):
    run = BASELINE if recorded else latest_run() or BASELINE
    print(f"Comparing {run}")
    checked = json.loads((run / "verified.json").read_text())
    if run != BASELINE and checked["inputs"] != inputs():
        raise ValueError("Source or request changed. Repeat guide.verify --baseline.")
    if (run / "request.json").read_bytes() != REQUEST.read_bytes():
        raise ValueError("Request differs from Section 07")
    reports = []
    for name in ("minillm", "vllm"):
        path = run / f"{name}.json"
        if not path.exists():
            raise ValueError(f"Missing {path}. Run guide.baseline {name}, or compare --recorded.")
        report = json.loads(path.read_text())
        if report["inputs"] != checked["inputs"] or report["engine"] != name:
            raise ValueError(f"{name} verification does not match")
        if [row["warmup"] for row in report["rows"]] != [True] * WARMUPS + [False] * SAMPLES:
            raise ValueError(f"{name} sample count differs")
        for row in report["rows"]:
            if row["first_difference"] is not None or row["output_ids"] != checked["ids"]:
                raise ValueError(f"{name} output diverged. Inspect raw results.")
        print(name, report["stats"])
        reports.append(report)
    a, b = reports
    original = json.loads((BASELINE / "minillm.json").read_text())
    if run != BASELINE:
        print("MiniLLM median speedup vs Section 07:",
              original["stats"]["total_ms"]["median"] / a["stats"]["total_ms"]["median"])
    print("MiniLLM / vLLM tokens per second:",
          a["stats"]["tokens_per_second"] / b["stats"]["tokens_per_second"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["minillm", "vllm", "compare"])
    parser.add_argument("--recorded", action="store_true", help="Compare the original Section 07 reports")
    args = parser.parse_args()
    if args.mode == "compare":
        compare(recorded=args.recorded)
    elif args.recorded:
        parser.error("--recorded is only available with compare")
    else:
        benchmark(args.mode)
