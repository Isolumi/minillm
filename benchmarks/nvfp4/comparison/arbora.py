"""Batch-one SGLang controls using the Arbora selector, DDTree or expert drafts."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

from . import arbora_setup, rival, servers

WEIGHTS = "4f454a494401b4428ed3833709b8d85060ef3f4b"


def tree_options(args):
    """Set options before SGLang imports its draft implementation."""
    if args.fast and not args.experts:
        raise ValueError("The fused expert kernel needs experts")
    if args.packed_scorer and args.head == "bf16":
        raise ValueError("The adapted scorer requires a packed target head")
    if args.method == "ddtree" and (
        args.experts or (args.head != "bf16" and not args.packed_scorer)
    ):
        raise ValueError("DDTree needs a single drafter and the matching head implementation")
    options = {
        "ARBORA_D2_TREE": "1",
        "ARBORA_D2_TREE_SCORE": args.method,
        "ARBORA_D2M_BUILD": "sort",
    }
    # The upstream fused scorer reads dense weights directly. Its unfused
    # selector dispatches through the target's quantization method.
    if args.method == "selector" and (args.head == "bf16" or args.packed_scorer):
        options["ARBORA_D2M_TAIL"] = "fused"
    if args.n != 16:
        options["ARBORA_D2_DRAFT_BLOCK"] = "16"
    if args.experts:
        if args.n != 16 or args.draft != "unquant":
            raise ValueError("Expert mode requires 16 rows and the original draft")
        options.update(
            ARBORA_D2_DRAFTERS=str(args.experts),
            ARBORA_D2_NO_DRAFTER0="1",
            ARBORA_D2_DRAFTER_EXPERTS=",".join(map(str, range(args.experts))),
            ARBORA_D2M_EXPERTS="marlin",
            ARBORA_D2M_STREAM="1",
            ARBORA_D2M_EXPAND="triton",
            ARBORA_D2M_LMH="triton",
            ARBORA_D2M_TARGET_OPT="1",
            ARBORA_D2M_QKNR="1",
            ARBORA_D2M_LMH_TP1="1",
            # Keep the head projection within the SM120 shared memory limit.
            ARBORA_D2M_LMH_BK="64",
            ARBORA_D2M_LMH_STAGES="3",
        )
        if args.fast:
            options["ARBORA_D2M_FEXP"] = "1"
    return options


def configuration(args):
    a = args.experts
    draft = args.work / ("weights/qwen3-8b/experts" if a else "path")
    if args.method == "ddtree":
        draft = args.path / "dflash2_arbora"
    kind = "arbora" if args.method == "selector" else "ddtree"
    name = f"s_nv_kv16_{kind}_t{args.n}_e{a}"
    if args.fast:
        name += "_fast"
    if args.draft != "unquant":
        name += "_" + args.draft
    if args.head != "bf16":
        name += "_head_" + args.head
    target = servers.checkpoint(args.path, args.head)
    cfg = {
        "model_path": str(target),
        "dtype": "bfloat16",
        "skip_tokenizer_init": True,
        "context_length": 1152,
        "max_running_requests": max(1, a),
        "disable_radix_cache": True,
        "mem_fraction_static": 0.85,
        "random_seed": 0,
        "log_level": "info",
        "kv_cache_dtype": "auto",
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(draft),
        "speculative_draft_model_quantization": args.draft,
        "speculative_num_draft_tokens": args.n,
        "cuda_graph_max_bs_decode": 1,
        "attention_backend": "flashinfer",
        "page_size": 1,
    }
    if a:
        # The draft graph allocates one request slot per expert and captures
        # that many branches. The target graph and request stream stay at one.
        cfg["max_total_tokens"] = 16384
    if args.draft_backend:
        name += "_attn" + args.draft_backend
        cfg["speculative_draft_attention_backend"] = args.draft_backend
    if args.head == "fp8":
        cfg["model_path"] = str(servers.sglang_mixed(target))
        cfg["quantization"] = "modelopt_mixed"
    if args.packed_scorer:
        name += "_packed"
    return name, cfg


def run(args):
    if "sglang" in sys.modules or any(k.startswith("ARBORA_") for k in os.environ):
        raise ValueError("Launch each Arbora control in a clean process")
    options = tree_options(args)
    name, cfg = configuration(args)
    source = args.work / "packed" if args.packed_scorer else args.work
    overlay = source / ("experts" if args.experts else "tree")
    root = overlay / "sglang"
    if args.packed_scorer:
        arbora_setup.read_checked(root / "srt/models/dflash.py", arbora_setup.PACKED)
    if args.fast:
        arbora_setup.check_expert(root / "srt/models")
    sys.path.insert(0, str(overlay))
    os.environ.update(options)
    import sglang as sg

    if (
        not Path(sg.__file__).samefile(root / "__init__.py")
        or arbora_setup.SGLANG[:9] not in sg.__version__
    ):
        raise RuntimeError("Wrong SGLang source tree")
    model = sg.Engine(**cfg)
    try:
        if args.head != "bf16":
            cfg["head_export"] = json.loads(
                (servers.checkpoint(args.path, args.head) / "head.json").read_bytes()
            )
        ref = rival.DFLASH2["arbora"]
        cfg.update(
            source="nvidia/Qwen3-8B-NVFP4",
            checkpoint_revision=rival.NVREV,
            draft_source=ref["source"] if args.method == "ddtree" else "FutureMLS-Lab/Arbora",
            draft_revision=ref["revision"] if args.method == "ddtree" else WEIGHTS,
            arbora_revision=arbora_setup.ARBORA,
            sglang_revision=arbora_setup.SGLANG,
            tree=options,
            input_tokenizer_revision=rival.REQUEST["revision"],
        )
        if not args.experts and args.method == "selector":
            cfg["base_drafter_revision"] = ref["revision"]
        if args.packed_scorer:
            cfg["adapted_scorer_sha256"] = arbora_setup.PACKED
        packages = {
            k: version(k) for k in ("torch", "transformers", "flashinfer-python", "sglang-kernel")
        }
        packages["sglang"] = sg.__version__
        rival.record(
            args,
            name,
            servers.sglang_generator(model),
            cfg,
            {"packages": packages},
            inputs_file=args.inputs_file,
        )
    finally:
        model.shutdown()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, choices=(16, 32, 48, 64, 80, 96, 128), default=16)
    p.add_argument("--experts", type=int, choices=(0, 2, 4, 8), default=0)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--groups", nargs="+", default=["pilot_instructions", "pilot_math"])
    p.add_argument("--inputs-file", type=Path)
    p.add_argument("--fast", action="store_true", help="Use the SM120 expert kernel")
    p.add_argument("--method", choices=("selector", "ddtree"), default="selector")
    p.add_argument("--draft", choices=("unquant", "fp8"), default="unquant")
    p.add_argument("--head", choices=("bf16", "fp8", "nv4"), default="bf16")
    p.add_argument("--draft-backend", choices=("triton",))
    p.add_argument(
        "--packed-scorer", action="store_true", help="Use the adapted packed-head dispatch"
    )
    return p


if __name__ == "__main__":
    run(parser().parse_args())
