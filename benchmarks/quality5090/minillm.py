"""Score the frozen four-bit and both calibrated three-bit decoders without refitting."""

import copy
from pathlib import Path

import torch

from benchmarks.forktree.native import WIDTH
from benchmarks.nvfp4 import benchmark as bm
from benchmarks.nvfp4 import language, output
from benchmarks.nvfp4.diagnostics import three

from .common import HIDDEN, ROWS, START, Evaluation, lock, sha
from .trace import instrument


def observe(engine):
    # Observe both the final RMSNorm and the chosen candidate IDs at graph capture.
    normal = engine.normalize
    states = torch.empty(WIDTH, HIDDEN, device="cuda", dtype=torch.float16)

    def capture(x, w):
        z = normal(x, w)
        if w is engine.norm and tuple(z.shape) == (1, WIDTH, HIDDEN):
            states.copy_(z[0])
        return z

    if not (engine.deferred and engine.use_buckets):
        raise ValueError("Expected the frozen bucketed shortlist")
    retained = torch.empty(
        WIDTH, output.BUCKETS * output.KEEP, dtype=torch.int32, device="cuda"
    )

    def shortlist(original):
        def collect(logits):
            ids = original(logits)
            if ids.shape == retained.shape:
                retained.copy_(ids)
            return ids

        return collect

    with (
        instrument(engine, "normalize", lambda _: capture),
        instrument(output, "bucket_ids", shortlist),
    ):
        engine.capture(ordered=False, fast_context=True)
    return states, retained


def window_scores(engine, state, retained, window):
    """Use the original scorer unchanged, saving the 256 candidates before each buffer reuse."""
    graph = engine.target_graph
    captured = []

    class Observer:
        def replay(self):
            retained.fill_(-1)
            graph.replay()
            captured.append(retained.clone())

    with instrument(engine, "target_graph", lambda _: Observer()):
        hidden, choices = language.hidden(engine, state, window.tolist())
    ids = torch.cat(captured)
    if (
        len(ids) != ROWS
        or (ids < 0).any()
        or not (ids == choices[:, None]).any(1).all()
    ):
        raise ValueError("Shortlist missing or inconsistent with chosen IDs")
    labels = torch.as_tensor(window[START:], device=ids.device)
    return hidden, choices, int((ids != labels[:, None]).all(1).sum())


def check(args):
    p = lock()
    key = three.CONTROL
    if (
        p["candidate"] != key
        or bm.POLICIES[key] != p["settings"]
        or bm.source_sha() != p["fingerprints"]["nvfp4_sha"]
    ):
        raise ValueError("Frozen model code or settings changed")
    for group, directory in (
        ("fork", args.fork),
        ("tree", args.pctree),
        ("work", args.work),
    ):
        for name, digest in p["library_sha256"][group].items():
            if sha(directory / name) != digest:
                raise ValueError(f"Frozen artifact changed: {name}")
    if (
        sha(args.work / "calibration/manifest.json")
        != p["fingerprints"]["calibration_sha"]
    ):
        raise ValueError("Changed four-bit calibration")
    return p


@torch.inference_mode()
def run(args):
    torch.manual_seed(5090)
    plan = check(args)
    args.policies = [three.CONTROL]
    if args.local:
        raise ValueError("Use the calibrated target")
    base, _ = bm.prepare_engine(args, draft=False)
    try:
        evidence = {
            "calibration": plan["fingerprints"]["calibration_sha"],
            "width": WIDTH,
            "head": "Actual bucketed shortlist for selections. Full FP16 vocabulary projection of the same hidden states for distribution statistics.",
        }
        blocks = None
        if args.variant != "minillm":
            table, spec = {
                "dual3": (three.Table.DUAL, "secondary_mlp"),
                "fixed3": (three.Table.FIXED, "secondary_fixed_mlp"),
            }[args.variant]
            selection = plan["protocol"][spec]
            evidence["three_fit"] = sha(
                three.directory(args.work, table) / "manifest.json"
            )
            if (
                evidence["three_fit"] != selection["calibration_sha256"]
                or sha(Path(three.__file__)) != selection["driver_sha256"]
                or sha(Path(three.__file__).with_suffix(".cu"))
                != selection["loader_sha256"]
                or sha(Path(bm.__file__).with_name("runtime.py"))
                != selection["runtime_sha256"]
                or sha(args.work / "three.so") != selection["kernel_sha256"]
            ):
                raise ValueError("Changed three-bit calibration or kernel")
            blocks = three.load_blocks(base, args.work, table=table)
        p = copy.copy(base)
        bm.configure(p, three.CONTROL, draft=False)
        if blocks is not None:
            p = three.select(p, blocks, "all")
            if three.settings("all", p) != selection["settings"]["all"]:
                raise ValueError("Unexpected three-bit layer selection")
        if (
            p.basis[2] != plan["fingerprints"]["basis_sha"]
            or p.prompt_tiles.signature != plan["fingerprints"]["prompt_tiles_sha"]
        ):
            raise ValueError("Changed basis or prompt tiles")
        state, retained = observe(p)
        evidence.update(shortlist_width=retained.shape[1], labels_outside_shortlist=[])
        job = Evaluation(
            args.out, args.variant, "runtime_choices_dense_readout", evidence
        )
        if not torch.equal(p.head.cpu(), torch.from_numpy(job.weight)):
            raise ValueError("Different teacher and verifier heads")
        job.head = p.head
        for i, window in enumerate(job.ids):
            x, choices, misses = window_scores(p, state, retained, window)
            evidence["labels_outside_shortlist"].append(misses)
            job.accept(i, lambda span, x=x: x[span] @ p.head.T, choices)
        job.finish()
    finally:
        base.close()


if __name__ == "__main__":
    cli = bm.parser(__doc__)
    cli.add_argument("--variant", choices=("minillm", "fixed3", "dual3"), required=True)
    run(cli.parse_args())
