"""Observe SGLang's actual 64-slot Arbora verification path at teacher-forced prefixes."""

import os
from pathlib import Path

from benchmarks.nvfp4.comparison import arbora, arbora_setup, servers

from .common import (
    LENGTH,
    PREFIX,
    WINDOWS,
    Evaluation,
    check_nvidia,
    check_runtime,
    load_ids,
    lock,
    verify_config,
)
from .trace import Tape, instrument


def scheduler(*args, **kwargs):
    """Run the original scheduler with a trace hook confined to this worker."""
    import torch
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.speculative import dflash2_tree_kernels as tree
    from sglang.srt.speculative import dflash_worker_v2 as worker

    directory = Path(os.environ["WIKITEXT_SCORING"])
    job = Evaluation(
        directory,
        "sglang",
        "runtime_trace",
        {
            "trace": "Arbora ran its packed scorer, tree, attention and commit. Replace only the decisions passed to tree acceptance, then gather pre-override logits along the accepted path.",
            "packed_scorer": arbora_setup.PACKED,
            "weights": check_nvidia(Path(os.environ["WIKITEXT_TARGET"]), "sglang"),
        },
    )
    job.dest = directory / "sglang.unconfirmed"
    tape = None

    def start(original):
        def prefill(self, *, bonus_tokens, seq_lens):
            nonlocal tape
            if (directory / "sglang.active").is_file():
                if tape is None:
                    tape = Tape()
                if seq_lens.tolist() != [PREFIX]:
                    raise ValueError("Unexpected SGLang prompt size")
                tape.begin(job.ids[len(job.rows)])
                bonus_tokens.copy_(tape.expected[PREFIX].expand_as(bonus_tokens))
            return original(self, bonus_tokens=bonus_tokens, seq_lens=seq_lens)

        return prefill

    def observe(original):
        def step(w, **opts):
            if tape is None or not tape.active:
                return original(w, **opts)
            prefix = opts["prefix_lens"].clone().long()
            picked = []

            def override(accept):
                def apply(tokens, parent, depth, predict, anc, locations, out):
                    if tokens.shape != (1, 64):
                        raise ValueError("Unexpected SGLang verifier width")
                    next_ids = tape.expected[prefix[:, None] + depth.long() + 1].to(
                        predict.dtype
                    )
                    result = accept(
                        tokens, parent, depth, next_ids, anc, locations, out
                    )
                    count = int(result["commit_lens"][0])
                    indices = result["path"][0, :count].long()
                    positions = prefix + depth[0, indices].long()
                    if not torch.equal(
                        positions, prefix + torch.arange(count, device=positions.device)
                    ):
                        raise ValueError("Noncontiguous SGLang path")
                    picked.append((positions, tokens[0, indices], indices))
                    return result

                return apply

            with instrument(tree, "tree_accept", override):
                result = original(w, **opts)
            ((positions, inputs, idx),) = picked
            tape.record(positions, inputs, result.logits_output.next_token_logits[idx])
            if int(positions[-1]) >= LENGTH - 2:
                job.accept(len(job.rows), tape.finish())
                if len(job.rows) == WINDOWS:
                    job.finish()
            return result

        return step

    with (
        instrument(worker.DFlashWorkerV2, "_make_next_draft_input_prefill", start),
        instrument(worker, "_D2T_TREE_STEP", observe),
    ):
        return run_scheduler_process(*args, **kwargs)


def run(args):
    if not args.packed_scorer or args.experts or args.n != 64 or args.head != "nv4":
        raise ValueError("Use the frozen Arbora settings")
    tree = arbora.tree_options(args)
    name, cfg = arbora.configuration(args)
    study = lock()
    if name != study["families"]["sglang"]:
        raise ValueError(name)
    folder = args.work / "packed/tree/sglang"
    arbora_setup.read_checked(folder / "srt/models/dflash.py", arbora_setup.PACKED)
    if any(k.startswith("ARBORA_") for k in os.environ):
        raise ValueError("Expected clean SGLang environment")
    os.environ.update(tree)
    os.environ["WIKITEXT_SCORING"] = str(args.out.resolve())
    os.environ["WIKITEXT_TARGET"] = cfg["model_path"]
    import sglang as sg
    from sglang.srt.entrypoints.engine import Engine

    if not Path(sg.__file__).samefile(folder / "__init__.py"):
        raise ValueError("Wrong SGLang overlay")
    frozen = check_runtime("sglang", {"sglang": sg.__version__})
    if frozen["tree"] != tree or frozen["adapted_scorer_sha256"] != arbora_setup.PACKED:
        raise ValueError("Arbora scorer changed")
    verify_config("sglang", cfg, keys=cfg)
    active = args.out / "sglang.active"
    dest = args.out / "sglang.json"
    temp = args.out / "sglang.unconfirmed"
    if any(p.exists() for p in (active, dest, temp)):
        raise FileExistsError("Use a fresh directory for SGLang results")
    with instrument(
        Engine, "run_scheduler_process_func", lambda _: staticmethod(scheduler)
    ):
        engine = Engine(**cfg)
        try:
            forward = servers.sglang_generator(engine)
            active.touch(exist_ok=False)
            for window in load_ids(args.out):
                ids, _ = forward(window[:PREFIX].tolist(), LENGTH - PREFIX)
                expected = window[PREFIX:].tolist()
                if list(ids) != expected:
                    mismatch = next(
                        (i for i, (a, b) in enumerate(zip(ids, expected)) if a != b),
                        min(len(ids), len(expected)),
                    )
                    raise ValueError(
                        f"SGLang trace mismatch at index {mismatch} of {len(ids)} returned IDs"
                    )
            temp.rename(dest)
        finally:
            active.unlink(missing_ok=True)
            engine.shutdown()


if __name__ == "__main__":
    run(arbora.parser().parse_args())
