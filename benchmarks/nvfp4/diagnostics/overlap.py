"""How much draft work can the GPU hide if the next prefix is already known?"""

import copy
import json
from functools import partial

import torch

from benchmarks.forktree.data import cases, digest
from benchmarks.forktree.engine import lookup, prompt_index

from ..bandwidth import times
from ..benchmark import prepare_engine, spine_parser, variant

# Number of target layers already finished when the speculative stream starts.
DEPTHS = (0, 9, 18, 24, 26, 27, 30, 33, 34, 35)


def snapshot(p, case, wanted):
    """Find adjacent model-drafted passes, then retain both actual starting states."""
    prompt = case["prompt"]
    table = prompt_index(prompt)
    ids = [p.prefill(prompt)]
    p.search.reset(prompt, ids[0], 512)
    while ids[-1] not in p.eos and len(ids) < 512:
        guessed = lookup(table, prompt, ids)
        if guessed:
            p._copy_plan(ids[-1], guessed)
        else:
            p.draft_graph.replay()
        pos = len(prompt) + len(ids) - 1
        p.target_graph.replay()
        result = p.search.result.tolist()
        ids.extend(result[1 : result[0] + 1])
        if (
            pos < wanted
            or guessed
            or ids[-1] in p.eos
            or len(ids) >= 512
            or lookup(table, prompt, ids)
        ):
            continue
        # Commit has advanced pos and compacted the cache. Verification rewrites
        # everything past the old prefix before reading it, including each sibling.
        previous = copy.copy(p)
        previous.tree = p.tree.clone()
        previous.pos = p.pos - result[0]
        previous.device_search = False
        # _features writes future draft KV. Keep those writes separate from the
        # real draft input, which already has the correct committed rows.
        previous.cache = torch.empty_like(p.cache[-10:])
        decisions = p.choices.clone()
        p.draft_graph.replay()
        return previous, decisions, p.tree.clone(), pos, result[0]
    return None


def experiment(p, q, decisions, following, pos, accepted):
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(main)
    checked = {}
    q._verify()
    if not torch.equal(q.choices, decisions):
        raise ValueError("Verifier snapshot changed predictions")

    def draft():
        p._draft()

    def run(key, fork=None):
        if fork is None:
            q._verify()
            if key == "serial":
                draft()
        elif fork == 0:
            # With a first-layer lookup, layer zero never calls qkv.norm.
            side.wait_stream(main)
            with torch.cuda.stream(side):
                draft()
            q._verify()
            main.wait_stream(side)
        else:
            # The Python callback runs at capture time only. The resulting
            # graph forks before the chosen layer and joins after verification.
            block = q.target_blocks[fork]
            before = block.qkv
            hooked = copy.copy(before)
            launched = False

            def launch(*args):
                nonlocal launched
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    draft()
                launched = True
                return before.norm(*args)

            hooked.norm = launch
            block.qkv = hooked
            try:
                q._verify()
                main.wait_stream(side)
                if not launched:
                    raise ValueError(f"Did not launch draft at layer {fork}")
            finally:
                block.qkv = before
        checked[key] = q.choices, p.tree.clone()

    ops = {"draft": draft, "verify": partial(run, "verify"), "serial": partial(run, "serial")}
    for depth in DEPTHS:
        ops[str(depth)] = partial(run, str(depth), depth)
    measured = times(ops)
    for name, (output, tree) in checked.items():
        if not torch.equal(output, decisions) or not torch.equal(tree, following):
            raise ValueError(f"Overlapping at {name} changed verifier or draft output")
    elapsed = {k: v["median_ms"] for k, v in measured.items()}
    return {
        "context": pos,
        "decisions_before_next_draft": accepted,
        "measured": measured,
        "saved_ms": {d: elapsed["serial"] - elapsed[str(d)] for d in DEPTHS},
        "speedup_if_always_correct": {d: elapsed["serial"] / elapsed[str(d)] for d in DEPTHS},
    }


@torch.inference_mode()
def run(args):
    if args.out.exists() or args.local:
        raise ValueError("Use calibrated weights and a new output path")
    args.policies = [args.policy]
    inputs = cases(args.fork, args.model)
    base, w = prepare_engine(args)
    rows = []
    try:
        p = variant(base, w, args.policy, args.pctree)
        for group, wanted in (
            ("instructions", 64),
            ("math", 128),
            ("instructions", 256),
            ("instructions", 480),
        ):
            for case in inputs[group]:
                sample = snapshot(p, case, wanted)
                if sample:
                    observation = experiment(p, *sample)
                    rows.append(
                        dict(
                            observation, group=group, input_sha=digest([case]), index=case["index"]
                        )
                    )
                    print(
                        wanted,
                        observation["context"],
                        {k: round(v["median_ms"], 4) for k, v in observation["measured"].items()},
                        flush=True,
                    )
                    break
            else:
                raise ValueError("No pair of adjacent draft and verify steps")
    finally:
        base.close()
    out = {
        "policy": args.policy,
        "scope": (
            "Snapshot of consecutive passes. The next draft gets the correct root and KV for free. "
            "Target verification includes the next KV projections but omits commit and readback. "
            "Both paths are checked against sequential execution. Times are GPU graph replay medians, "
            "not achievable request times. Depth is the number of completed verifier layers at launch."
        ),
        "samples": rows,
    }
    with args.out.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = spine_parser(__doc__)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cli.parse_args())
