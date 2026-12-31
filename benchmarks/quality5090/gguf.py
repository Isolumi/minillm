"""Read unmodified native target scores. Use a separate readout for tqLLM's shortlist."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .common import ROWS, START, VOCAB, Evaluation, check_runtime, sha

REVISIONS = {
    "llama_cpp": {"llama.cpp": "2bbde6cd123cb9e344cb7fe4f58746c7f28a204d"},
    "tqllm": {"tqllm": "d1c788e835035d225416db1428d3b0850ed6d270"},
}


def native(program, target, draft, mode, ids):
    with tempfile.TemporaryFile(dir="/dev/shm") as shared:
        shared.truncate(4 * ROWS * (1 + VOCAB))
        picks = np.memmap(shared, mode="r+", dtype=np.uint32, shape=(ROWS,))
        scores = np.memmap(
            shared,
            mode="r+",
            dtype=np.float32,
            offset=picks.nbytes,
            shape=(ROWS, VOCAB),
        )
        fd = shared.fileno()
        with subprocess.Popen(
            [program, target, draft, mode, str(fd)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            pass_fds=(fd,),
        ) as p:
            try:
                if p.stdout.readline() != b"ready\n":
                    raise RuntimeError("Native scorer initialization failed")
                for i, x in enumerate(ids):
                    p.stdin.write(x.astype(np.uint32).tobytes())
                    p.stdin.flush()
                    if p.stdout.readline() != b"done\n":
                        raise RuntimeError(f"Native scoring error on window {i}")
                    if picks.max() >= VOCAB:
                        raise ValueError("Invalid native argmax")
                    yield i, picks.copy(), scores
                p.stdin.close()
                if p.wait():
                    raise RuntimeError("Native scorer failed")
            finally:
                if p.poll() is None:
                    p.terminate()


@torch.inference_mode()
def run(args):
    tq = args.family == "tqllm"
    cfg = check_runtime(args.family, REVISIONS[args.family])
    model = args.models / cfg["target"]
    program = args.out / ("score-tqllm" if tq else "score-llama")
    draft = "-"
    digest = sha(model)
    evidence = {"target_sha256": digest, "width": 8, "library": REVISIONS[args.family]}
    if tq:
        draft = args.tq / "spine.gguf"
        if (
            digest != cfg["target_sha256"]
            or sha(draft) != cfg["draft_sha256"]
            or (args.tq / "sha").read_text().strip() != REVISIONS["tqllm"]["tqllm"]
            or (cfg["width"], cfg["kv"], cfg["exact"], cfg["draft_window"])
            != (7, "bf16", True, 0)
        ):
            raise ValueError("Wrong tqLLM target, draft or precision")
        mode = "runtime_choices_dense_readout"
        evidence["trace"] = (
            "Native Model.verify at width 8. Record ordinary choices first. Separate fresh model with set_full_logits(true) for dense scores only."
        )
    else:
        hashes = Path(__file__).resolve().parents[1] / "nvfp4/comparison/llama.sha256"
        if digest + "  " + model.name not in hashes.read_text().splitlines():
            raise ValueError("Wrong llama.cpp target")
        mode = "runtime_verifier"
        evidence["trace"] = (
            "Native llama_process with one 1152-token context, Flash Attention and the Q4_K_S target. Eight causal rows per evaluation. Draft and scheduler bypassed."
        )
    job = Evaluation(args.out, args.family, mode, evidence)
    selected = []
    if tq:
        evidence.update(
            shortlist_width=16,
            labels_strictly_below_cutoff=[],
            screen_top1_differs_from_selected=[],
        )
        for i, choices, screen in native(program, model, draft, "selected", job.ids):
            selected.append(choices)
            x = torch.from_numpy(screen).cuda()
            cutoff = x.topk(16).values[:, -1]
            greedy = torch.as_tensor(choices.astype(np.int64), device="cuda")
            labels = torch.as_tensor(job.ids[i, START:], device="cuda")
            if not (x.gather(1, greedy[:, None]).flatten() >= cutoff).all():
                raise ValueError("tqLLM choice missing from the preselection scores")
            misses = (x.gather(1, labels[:, None]).flatten() < cutoff).sum()
            evidence["labels_strictly_below_cutoff"].append(int(misses))
            # Verify that verify_logits() exposes the screening pass, even if
            # reranking and the separate full head eventually agree on top-1.
            evidence["screen_top1_differs_from_selected"].append(
                int((x.argmax(1) != greedy).sum())
            )
            del x
            if (i + 1) % 32 == 0:
                print("native shortlist", i + 1, flush=True)
    for i, picks, scores in native(program, model, draft, "dense", job.ids):
        y = torch.from_numpy(scores).cuda()
        best = torch.tensor(picks.astype(np.int64), device="cuda")
        if not torch.equal(y.max(-1).values, y.gather(1, best[:, None]).flatten()):
            raise ValueError("Native top-1 does not attain the exported maximum")
        choices = torch.tensor(
            (selected[i] if tq else picks).astype(np.int64), device="cuda"
        )
        job.accept(i, y, choices)
    job.finish()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=list(REVISIONS))
    for key in ("models", "tq", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
