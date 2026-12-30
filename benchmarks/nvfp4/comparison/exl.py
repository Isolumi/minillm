"""Run the native ExLlamaV3 generator with an EXL3 target and a DFlash draft."""

import argparse
import tempfile
from importlib.metadata import version
from pathlib import Path

from benchmarks.forktree.prepare import CHECKSUMS, SOURCES, TARGET, verify

from .rival import REQUEST, STOP, record

REVISIONS = {
    3: (
        "c663f6db9256da28873d311634f481caeb81a2ef",
        "199616bdcbda69f8d427597e747342054a82c7d44e5e9cf8fd33c0fb04439a26",
        "4a117a7a61fc10e2c1c95d23230e614af4ed957d92a8bd27472afb8cb811aa29",
    ),
    4: (
        "1fd66d10f8fbdf071a0ff35842a2d1bf0df94b45",
        "62274dbc520878ace6c92e59d5f07264a9e4ba965790b54a14fb2118e766fb1d",
        "9fd0879e561b07e6ed6d6bced3cfdf78c0c7320cfd8e87c5ed867248c9cdb5bb",
    ),
}


def build(path):
    from exllamav3 import Cache, Config, Model

    cfg = Config.from_directory(str(path.resolve()))
    model = Model.from_config(cfg)
    # Round up to full pages and leave space for a final speculative block.
    cache = Cache(model, max_num_tokens=1536)
    model.load(progressbar=False, device="cuda:0")
    return model, cache, cfg


def completed(step, sequence, prompt, limit):
    if step.get("cached_tokens") or step.get("cached_pages") or sequence[: len(prompt)] != prompt:
        raise ValueError("Unexpected cached prefix or changed input IDs")
    ids = sequence[len(prompt) :]
    if not ids or len(ids) != step["new_tokens"] or len(ids) > limit:
        raise ValueError("Generated length changed")
    if step["eos_reason"] == "stop_token":
        if step["eos_triggering_token_id"] != ids[-1] or ids[-1] not in STOP:
            raise ValueError("Incorrect stop ID")
    elif step["eos_reason"] != "max_new_tokens" or len(ids) != limit or ids[-1] in STOP:
        raise ValueError("Expected stop token or output limit")
    fields = ("accepted_draft_tokens", "rejected_draft_tokens", "cached_tokens")
    return ids, {k: step[k] for k in fields if k in step}


def run(args):
    import torch
    from exllamav3 import Generator, GreedySampler, Job, Tokenizer

    rev, config, sha = REVISIONS[args.bits]
    verify(args.model / "config.json", config)
    verify(args.model / "model.safetensors", sha)
    verify(args.model / "tokenizer.json", TARGET["tokenizer.json"])
    for filename in ("config.json", "model.safetensors"):
        verify(args.draft / filename, CHECKSUMS[f"dflash/{filename}"])
    torch.manual_seed(5090)
    draft, dc, _ = build(args.draft)
    model, cache, cfg = build(args.model)
    engine = Generator(
        model=model,
        cache=cache,
        tokenizer=Tokenizer.from_config(cfg),
        max_batch_size=1,
        max_chunk_size=1024,
        max_q_size=max(8, args.length + 1),
        draft_model=draft,
        draft_cache=dc,
        num_draft_tokens=args.length,
        enable_defrag=False,
        dynamic_draft_tokens=args.dynamic,
        sparse_draft_head=args.sparse,
    )
    sampler = GreedySampler()

    def generate(prompt, limit):
        if len(prompt) + limit > 1152:
            raise ValueError("Request exceeds comparison context")
        engine.pagetable.reset_page_table()
        job = Job(
            torch.tensor([prompt], dtype=torch.long),
            sampler=sampler,
            max_new_tokens=limit,
            stop_conditions=STOP,
            decode_special_tokens=True,
        )
        engine.enqueue(job)
        while True:
            for step in engine.iterate():
                if step["eos"]:
                    # The streamed text can omit the stop token. Keep its actual ID.
                    ids = job.sequences[0].sequence_ids.torch()[0].tolist()
                    return completed(step, ids, prompt, limit)

    name = f"exl3_b{args.bits}_d{args.length}_a{int(args.dynamic)}_s{args.sparse}"
    settings = {
        "source": "turboderp/Qwen3-8B-exl3",
        "checkpoint_revision": rev,
        "bits": args.bits,
        "draft": SOURCES["dflash"][0],
        "draft_revision": SOURCES["dflash"][1],
        "num_draft_tokens": args.length,
        "dynamic_draft_tokens": args.dynamic,
        "sparse_draft_head": args.sparse,
        "input_tokenizer_revision": REQUEST["revision"],
    }
    env = {"packages": {p: version(p) for p in ("torch", "exllamav3")}}
    record(args, name, generate, settings, env)


if __name__ == "__main__":
    import torch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", required=True, type=Path)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--bits", required=True, type=int, choices=REVISIONS)
    cli.add_argument("--draft", required=True, type=Path)
    cli.add_argument("--length", default=15, type=int, choices=range(1, 16))
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--sparse", type=int, default=0)
    cli.add_argument("--groups", required=True, nargs="+")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.sparse:
        from exllamav3.modules import sparse_head

        # ExLlama normally persists a token frequency profile across processes.
        # Give this launch its own empty directory until the runtime has exited.
        profile = tempfile.TemporaryDirectory()
        sparse_head.TOKEN_STATS_DIR = profile.name
    with torch.inference_mode():
        run(args)
