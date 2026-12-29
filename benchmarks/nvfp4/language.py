"""Check dense next-token distributions on real text, separately from timed generation.

Each 1,024-token window starts a new KV cache. Condition on the first 128
tokens, then grade 896 teacher-forced predictions. No sampling or drafting.
This protocol is specific to this study, not a standard WikiText score.
"""

import copy
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from benchmarks.forktree.engine import REQUEST
from benchmarks.forktree.native import WIDTH
from benchmarks.forktree.prepare import verify_target
from minillm.model import load_checkpoint

from .benchmark import CONTROL, POLICIES, configure, parser, prepare_engine
from .comparison.paired import interval, resample

SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
LENGTH = 1024
START = 128


def read(path, model):
    import pyarrow.parquet as pq

    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the pinned WikiText-2 raw test split")
    texts = pq.read_table(path, columns=["text"])["text"].to_pylist()
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokens = tok.encode("\n\n".join(texts), add_special_tokens=False).ids
    n, tail = divmod(len(tokens), LENGTH)
    return torch.tensor(tokens[: n * LENGTH]).reshape(n, LENGTH), tail


def reference(model, windows):
    # Keep only normalized hidden states on CPU so the two weight sets
    # need never be resident on the GPU at the same time.
    transformer = load_checkpoint(model).model
    result = torch.empty(len(windows), LENGTH - START, 4096, dtype=torch.float16)
    for out, x in zip(result, windows, strict=True):
        outputs = transformer(input_ids=x[None, :-1].cuda(), use_cache=False)
        out.copy_(outputs.last_hidden_state[0, START - 1 :])
    return result


def capture(base, policy):
    p = copy.copy(base)
    configure(p, policy, draft=False)
    normalize, final_weight = p.normalize, p.norm
    state = torch.empty(WIDTH, 4096, device="cuda", dtype=torch.float16)

    def observe(x, w):
        result = normalize(x, w)
        if w is final_weight and tuple(result.shape) == (1, WIDTH, 4096):
            state.copy_(result[0])
        return result

    p.normalize = observe
    p.capture(ordered=False, fast_context=True)
    return p, state


def hidden(p, state, window):
    # The target sees rows 0..126 as a prompt. Row 127 then predicts 128.
    # No row sees a label before scoring it, including within a chunk.
    p.prefill(window[: START - 1])
    rows = LENGTH - START
    x = state.new_empty((rows, 4096))
    choices = torch.empty(rows, device=state.device, dtype=torch.long)
    for i in range(0, rows, WIDTH):
        tokens = window[START - 1 + i : START - 1 + i + WIDTH]
        p._copy_plan(tokens[0], tokens[1:])
        state.fill_(float("nan"))
        p.target_graph.replay()
        x[i : i + WIDTH].copy_(state)
        choices[i : i + WIDTH].copy_(p.choices)
        p.pos.add_(WIDTH)
        p.lengths[1:].add_(WIDTH)
    if not torch.isfinite(x).all():
        raise ValueError("Missing or invalid final hidden state")
    return x, choices


def scores(left, right, labels, choices):
    """FP16 and candidate log probabilities on exactly the same prefixes."""
    p, q = left.float().log_softmax(-1), right.float().log_softmax(-1)
    a, b = p.argmax(-1), q.argmax(-1)
    return torch.stack(
        [
            -p.gather(1, labels[:, None]).mean(),
            -q.gather(1, labels[:, None]).mean(),
            (p.exp() * (p - q)).sum(-1).mean(),
            (a == labels).float().sum(),
            (b == labels).float().sum(),
            (choices == labels).float().sum(),
            (b == a).float().sum(),
            (choices == a).float().sum(),
            (choices != b).float().sum(),
        ]
    )


def summarize(stats):
    n = len(stats)
    rows = n * (LENGTH - START)
    total = torch.stack(stats).double().sum(0).tolist()
    a, b, kl, ref, exact, picked, dense_match, match, misses = total
    samples = resample([torch.stack(stats)[:, :2].cpu().tolist()]).T
    delta = (samples[1] - samples[0]) / n
    return {
        "positions": rows,
        "fp16_perplexity": math.exp(a / n),
        "dense_perplexity": math.exp(b / n),
        "dense_nats_per_token_delta": (b - a) / n,
        "dense_nats_per_token_delta_95": interval(delta),
        "mean_kl_from_fp16": kl / n,
        "fp16_correct": int(ref),
        "dense_correct": int(exact),
        "selected_correct": int(picked),
        "dense_top1_matches_fp16": int(dense_match),
        "selected_top1_matches_fp16": int(match),
        "selected_differs_from_dense": int(misses),
    }


@torch.inference_mode()
def run(args):
    verify_target(args.model)
    windows, tail = read(args.parquet, args.model)
    teacher = reference(args.model, windows)
    gc.collect()
    torch.cuda.empty_cache()
    base, _ = prepare_engine(args, draft=False)
    result = {
        "revision": REQUEST["revision"],
        "data": "Salesforce/wikitext wikitext-2-raw-v1 test",
        "dataset_revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "parquet_sha256": SHA,
        "ids_sha256": hashlib.sha256(windows.numpy().tobytes()).hexdigest(),
        "complete_windows": len(windows),
        "window_length": LENGTH,
        "excluded_prefix": START,
        "unused_tail": tail,
        "policies": {},
    }
    try:
        for name in args.policies:
            p, state = capture(base, name)
            stats = []
            for i, (window, saved) in enumerate(zip(windows, teacher, strict=True)):
                x, choices = hidden(p, state, window.tolist())
                y = window[START:].cuda()
                ref = saved.cuda()
                pieces = [
                    scores(a @ p.head.T, b @ p.head.T, gold, chosen)
                    for a, b, gold, chosen in zip(
                        ref.split(128), x.split(128), y.split(128), choices.split(128), strict=True
                    )
                ]
                values = torch.stack(pieces).sum(0)
                values[:3] /= len(pieces)
                stats.append(values.cpu())
                if (i + 1) % 64 == 0:
                    print(name, i + 1, len(windows))
            result["policies"][name] = summarize(stats)
            print(name, result["policies"][name])
            del p
    finally:
        base.close()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--parquet", type=Path, required=True)
    cli.add_argument("--policies", nargs="+", choices=tuple(POLICIES), default=[CONTROL, "both4"])
    run(cli.parse_args())
