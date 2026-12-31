"""Time the same requests with short output budgets. Keep ordinary stop handling."""

import argparse
import hashlib
import json
from pathlib import Path

from . import edge, rival

LIMITS = (1, 8, 32, 128)
GROUPS = ("instructions", "math")


def measure(policy, configuration, inputs, generate):
    # Both engines use identical warmup IDs and the same order of real requests.
    for limit in LIMITS:
        generate(rival.REQUEST["ids"], limit)
    groups = {}
    for g in GROUPS:
        rows = inputs[g]
        messages = json.dumps([(r["index"], r["prompt"]) for r in rows], separators=(",", ":"))
        groups[g] = {"input_sha": hashlib.sha256(messages.encode()).hexdigest(), "runs": {}}
        for limit in LIMITS:
            records = rival.measure(rows, limit, generate)
            groups[g]["runs"][str(limit)] = records
            print(g, limit, len(records), sum(r["total_ms"] for r in records) / len(records))
    return {"policy": policy, "configuration": configuration, "groups": groups}


def local(args, experiment=measure):
    import torch

    from benchmarks.forktree.data import cases

    from ..benchmark import POLICIES, prepare_engine, variant

    args.policies = [args.policy]
    data = cases(args.fork, args.model)
    with torch.inference_mode():
        engine, weights = prepare_engine(args)
        try:
            p = variant(engine, weights, args.policy, args.pctree)
            return experiment(args.policy, POLICIES[args.policy], data, p.generate)
        finally:
            engine.close()


def external(args, experiment=measure):
    data = json.loads((args.path / "data.json").read_bytes())
    if args.mode == "edge":
        generate, config, _ = edge.load(args)
        return experiment(edge.name_for(args), config, data, generate)
    generate, config, _ = rival.selected(args, limits=LIMITS)
    return experiment(rival.name_for(args), config, data, generate)


def compare(a, b, limit):
    from .paired import decode_budget, relative, timing

    x, y = ([r for group in engine for r in group] for engine in (a, b))
    local = timing(x)
    other = timing(y)
    stats = {
        "candidate": local,
        "rival": other,
        "comparison": relative(a, b),
        "decode": decode_budget(x, 2 * other["tokens_s"]),
    }
    # A cap comparison can still be affected by different stop positions.
    # This additional subset has exactly the same visible work on both sides.
    matched = []
    for g, h in zip(a, b, strict=True):
        pairs = [
            (r, s)
            for r, s in zip(g, h, strict=True)
            if len(r["output_ids"]) == len(s["output_ids"]) == limit
        ]
        if pairs:
            matched.append(list(zip(*pairs, strict=True)))
    if matched:
        stats["both_at_limit"] = relative(*zip(*matched, strict=True))
    return stats


def check_rival(ext, primary=None):
    """Pin the drafter associated with the measured runtime and check its full-length run."""
    policy = ext["policy"]
    revisions = {
        **{f"edge_{kind}_": rev for kind, rev in edge.DRAFT_REVISIONS.items()},
        "edge_": rival.DSREV,
        "v_ds_": rival.DSREV,
        "v_xpress_": rival.xpress.REVISION,
        "v_spine_": rival.SPINE_REV,
        "v_eagle3_": rival.EAGLE_REV,
        **{f"v_dflash2_{name}_": data["revision"] for name, data in rival.DFLASH2.items()},
    }
    revision = next((value for key, value in revisions.items() if policy.startswith(key)), None)
    config = ext["configuration"]
    if (
        revision is None
        or config.get("enable_prefix_caching", config.get("prefix_reuse")) is not False
        or config.get("input_tokenizer_revision") != rival.REQUEST["revision"]
        or config.get("checkpoint_revision") != rival.NVREV
        or config.get("draft_revision") != revision
    ):
        raise ValueError("Unexpected rival setup")
    if primary is not None and (policy != primary["engine"] or config != primary["configuration"]):
        raise ValueError("Rival differs from the full-length run")


def report(args):
    from benchmarks.forktree.data import cases

    from ..benchmark import POLICIES
    from .protocol import validate

    inputs = cases(args.fork, args.model)
    local, ext = (json.loads(p.read_bytes()) for p in args.files)
    if local["configuration"] != POLICIES[local["policy"]]:
        raise ValueError("Candidate configuration changed")
    primary = args.rival_run.read_bytes() if args.rival_run else None
    check_rival(ext, json.loads(primary) if primary is not None else None)
    result = {
        "candidate": local["policy"],
        "rival": ext["policy"],
        "sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.files],
        "limits": {},
    }
    if primary is not None:
        result["rival_run_sha256"] = hashlib.sha256(primary).hexdigest()
    for limit in LIMITS:
        groups = [[], []]
        for i, data in enumerate((local, ext)):
            for name in GROUPS:
                batch = data["groups"][name]
                rows = batch["runs"][str(limit)]
                validate(dict(batch, limit=limit), name, inputs[name], rows, limit=limit)
                groups[i].append(rows)
        result["limits"][limit] = compare(*groups, limit)
    return result


if __name__ == "__main__":
    # The vLLM environment does not have the rest of this project's dependencies.
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    env = modes.add_parser("rival")
    rival.arguments(env)
    edge.arguments(modes.add_parser("edge"))
    own = modes.add_parser("run")
    own.add_argument("--work", type=Path, required=True)
    own.add_argument("--pctree", type=Path, required=True)
    own.add_argument("--policy", required=True)
    summary = modes.add_parser("report")
    summary.add_argument("files", type=Path, nargs=2)
    summary.add_argument(
        "--rival-run", type=Path, help="Also check the full-length runtime settings"
    )
    for p in (own, summary):
        p.add_argument("--fork", type=Path, required=True)
        p.add_argument("--model", type=Path)
        p.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.mode in ("run", "report"):
        from minillm.tokenizer import DEFAULT_MODEL

        args.model = args.model or DEFAULT_MODEL
        args.local = False
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"report": report, "run": local, "rival": external, "edge": external}[args.mode](args)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2 if args.mode == "report" else None, allow_nan=False)
        f.write("\n")
