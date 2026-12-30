"""Profile synchronous vLLM Qwen3-8B passes outside the speed trial."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import torch

from benchmarks.nvfp4.comparison import rival, rival_counts

PASSES = 8


def _draft_head(names, draft, xpress_passes):
    """Find the vocabulary projection before any XPress refinement products."""
    if not xpress_passes:
        if len(draft) != 27:
            raise ValueError("Unexpected matrix count for draft")
        return draft[-1], None
    # In the split path, the two input maps and one latent projection
    # precede two MLP products per round. The last GEMM is not the head.
    if len(draft) != 30 + 2 * xpress_passes:
        raise ValueError("Unexpected matrix count for XPress")
    start = [i for i, name in enumerate(names) if name == "_xpress_latent_kernel"]
    end = [i for i, name in enumerate(names) if name == "_xpress_topc_argmax_to_blk_kernel"]
    if len(start) != xpress_passes or len(end) != xpress_passes:
        raise ValueError("Unexpected XPress refinement count")
    previous = draft[29]
    for j, (left, right) in enumerate(zip(start, end, strict=True)):
        gate, down = draft[30 + 2 * j : 32 + 2 * j]
        if not previous < left < gate < down < right:
            raise ValueError("Unexpected XPress kernel order")
        previous = right
    return draft[26], (start[0], end[-1])


def split(events, *, xpress_passes=0):
    """Require the exact captured graph layout before assigning any times.

    Inspect the target and draft matrix counts separately. A full pass
    contains 36 x 4 target matrices, 6 feature/cache maps, 5 x 4 draft
    matrices, and one output matrix for each of the two models. XPress
    runs its extra projections after the draft vocabulary projection.
    """
    starts = [i for i, (name, _, _) in enumerate(events) if name == "_prepare_pos_seq_lens_kernel"]
    if len(starts) != PASSES:
        raise ValueError("Expected eight complete vLLM steps")
    starts[0] = 0
    starts.append(len(events))
    totals = Counter()
    for left, right in itertools.pairwise(starts):
        step = events[left:right]
        names = [name for name, _, _ in step]
        split_at = names.index("_prepare_dflash_inputs_kernel")
        pick = names.index("_gather_draft_sampled_kernel")
        products = [
            i
            for i, name in enumerate(names)
            if name.startswith(("_ZN7cutlass", "void cutlass::Kernel2"))
        ]
        layers = [i for i in products if i < pick]
        draft = [i for i in products if i > split_at]
        attn = [i for i, name in enumerate(names[:pick]) if "flash_fwd_splitkv" in name]
        if not (len(layers) == 145 and len(attn) == 36):
            raise ValueError("Unexpected matrix count or attention backend")
        head, rounds = _draft_head(names, draft, xpress_passes)
        if any(not layers[4 * i] < j < layers[4 * i + 1] for i, j in enumerate(attn)) or not (
            layers[-1] + 1 == pick < split_at < head
        ):
            raise ValueError("Unexpected kernel order")
        what = dict(zip(layers[:-1], ["qkv", "out", "gate_up", "down"] * 36, strict=True))
        what.update(dict.fromkeys(attn, "attention"))
        what[layers[-1]] = "target_head"
        what[head] = "draft_head"
        for i, (name, a, b) in enumerate(step):
            if i in what:
                label = what[i]
            elif name.startswith("Memcpy "):
                label = "copies"
            elif i < pick:
                label = "activation_pack" if "cvt_fp16_to_fp4" in name else "other_target_and_setup"
            elif i < split_at:
                label = "selection"
            elif i < head:
                label = "draft_and_features"
            elif rounds and rounds[0] <= i <= rounds[1]:
                label = "xpress_refinement"
            else:
                label = "draft_search_and_update"
            totals[label] += (b - a) / (1000 * PASSES)
    return {**totals, "total": totals.total()}


def summary(policy, proof, windows, *, xpress_passes=0):
    samples = []
    for window in windows:
        events = window["events"]
        info = {k: window[k] for k in ("group", "index", "start", "prompt_len")}
        times = split(events, xpress_passes=xpress_passes)
        samples.append({**info, "events": len(events), "mean_ms": times})
    if len(samples) != 8:
        raise ValueError("Incomplete profiling run")
    mean = {k: sum(r["mean_ms"][k] for r in samples) / len(samples) for k in samples[0]["mean_ms"]}
    return {
        "engine": policy,
        "trial_sha": proof,
        "passes": PASSES * len(samples),
        "scope": "Sum of sampled GPU event durations. Overlap is counted, CPU gaps are excluded.",
        "mean_ms": mean,
        "windows": samples,
    }


def sample(model, prompt, expected, first):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    engine = model.llm_engine
    sampler = SamplingParams(
        temperature=0.0,
        max_tokens=512,
        stop_token_ids=rival.STOP,
        detokenize=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    model.enqueue([{"prompt_token_ids": prompt}], sampler, use_tqdm=False)
    for _ in range(first):
        if engine.step():
            raise ValueError("Output finished before the selected span")
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for _ in range(PASSES):
            if engine.step():
                raise ValueError("Output finished during the selected span")
        torch.cuda.synchronize()
    result = []
    while engine.has_unfinished_requests():
        result.extend(engine.step())
    (reply,) = result
    if (
        list(reply.prompt_token_ids) != prompt
        or reply.num_cached_tokens
        or list(reply.outputs[0].token_ids) != expected
    ):
        raise ValueError("Profile no longer matches the original request")
    events = sorted(
        (e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    if not events:
        raise ValueError("No GPU events")
    return [(e.name, e.time_range.start, e.time_range.end) for e in events]


def replay(args):
    if args.out.exists() or args.variant != "noasync":
        raise ValueError("Use a fresh destination and the synchronous loop")
    inputs = json.loads((args.path / "data.json").read_bytes())
    generate, settings, model = rival.selected(args)
    generate(rival.REQUEST["ids"], 32)
    proof = {}
    traces = []
    for path in args.files:
        raw = path.read_bytes()
        batch = json.loads(raw)
        group = batch["group"]
        if batch["engine"] != rival.name_for(args) or batch["limit"] != 512:
            raise ValueError("Changed runtime config")
        cases = inputs[group]
        rival_counts.check_inputs(batch, cases, settings)
        proof[group] = hashlib.sha256(raw).hexdigest()
        choices = [
            (a, b) for a, b in zip(cases, batch["rows"], strict=True) if len(b["output_ids"]) >= 216
        ]
        steps = [3, 4, 6, 8, 12, 16] if group == "instructions" else [3, 6]
        for i, count in enumerate(steps):
            a, b = choices[i * len(choices) // len(steps)]
            if a["index"] != b["index"]:
                raise ValueError("Changed request order")
            seq = b["output_ids"] + ([] if b["terminal_id"] is None else [b["terminal_id"]])
            request = generate(a["prompt"], 512)
            if request[0] != seq:
                raise ValueError("Warm replay diverged")
            # 216 output tokens require at least 14 drafts at depth 15.
            count = min(count, (len(seq) - 2) // (args.length + 1) - PASSES)
            events = sample(model, a["prompt"], seq, count)
            trace = {
                "group": group,
                "index": a["index"],
                "prompt_len": len(a["prompt"]),
                "start": count,
                "events": events,
            }
            print(
                group,
                i,
                len(events),
                round(sum(b - a for _, a, b in events) / 8000, 4),
                events[0][0][:45],
                flush=True,
            )
            traces.append(trace)
    result = summary(
        rival.name_for(args), proof, traces, xpress_passes=settings.get("xpress_passes", 0)
    )
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    rival.arguments(cli)
    cli.add_argument("files", nargs="+", type=Path)
    replay(cli.parse_args())
