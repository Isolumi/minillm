"""Score Edge-LLM's exact serialized target, with a causal chain in the verify slots.

Binding definitions follow TensorRT-Edge-LLM v0.12.2 at 7ad7470671b08f2061a94849f0ca85275ed55c00:
cpp/runtime/exec/registryBuilder.cpp, cpp/runtime/config/llmEngineConfig.cpp,
cpp/common/executionPhase.h and cpp/kernels/posEncoding/initializeCosSinCache.cu.
No ONNX conversion, refit, engine build, quantization or alternate target.
"""

import argparse
import gc
import json
import mmap

import torch
from safetensors import safe_open

from benchmarks.nvfp4.comparison import edge

from .common import (
    LENGTH,
    PREFIX,
    START,
    VOCAB,
    Evaluation,
    check_nvidia,
    check_runtime,
    lock,
    sha,
    verify_config,
)

WIDTH = 64
PROBES = (PREFIX, START, START + WIDTH - 1, LENGTH - 1)


def causal_mask(width, device):
    """Bit j in row i means input i is allowed to read input j."""
    bits = torch.arange(width, device=device)
    readable = bits[:, None] >= bits[None, :]
    powers = 1 << torch.arange(32, device=device)
    return (readable.reshape(width, width // 32, 32) * powers).sum(-1).int()


def external(directory, cfg):
    """Load exactly the serialized plan's 146 external FP16 parameters and embedding."""
    index = json.loads((directory / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    entries = cfg["checkpoint_weight_bindings"]
    bindings = {}
    for shard in sorted(set(index.values())):
        with safe_open(directory / shard, framework="pt", device="cpu") as file:
            for item in entries:
                (key,) = item["checkpoint_keys"]
                if index[key] != shard:
                    continue
                if (
                    item["source_layout"] != "fp16"
                    or item["dtype"] != "F16"
                    or item.get("embedding_scale", 1) != 1
                    or item["engine_name"] in bindings
                ):
                    raise ValueError(f"Unexpected external binding: {key}")
                tensor = file.get_tensor(key)
                if list(tensor.shape) != item["shape"]:
                    raise ValueError("Wrong checkpoint tensor shape")
                bindings[item["engine_name"]] = tensor.to(
                    "cuda", torch.float16
                ).contiguous()
    if len(bindings) != 147 or "lm_head.weight" not in bindings:
        raise ValueError("External target bindings changed")
    return bindings


class Target:
    """Use the original prefill and verify profiles with one shared FP8 KV pool."""

    def __init__(self, args, cfg):
        import tensorrt as trt
        from tensorrt_edgellm.runtime import load

        self.native = load()  # load the same packaged SM120 plugin library
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with (
            (args.engine / "spec_base.engine").open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            self.engine = self.runtime.deserialize_cuda_engine(data)
        e = self.engine
        if e is None or e.num_optimization_profiles < 2:
            raise ValueError("Saved engine unavailable")
        self.ctx = e.create_execution_context()
        self.profile = 0
        self.inputs = set()
        self.outputs = set()
        for i in range(e.num_io_tensors):
            name = e.get_tensor_name(i)
            if e.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.add(name)
            else:
                self.outputs.add(name)
            if not name.startswith(
                ("model.layers.", "past_key_values_", "present_key_values_")
            ) or name.endswith("_0"):
                print(
                    name, e.get_tensor_shape(name), e.get_tensor_dtype(name), flush=True
                )
        self.base = external(args.checkpoint, cfg)
        self.embedding = self.base.pop("__embedding__")
        self.cache = {}
        for i in range(36):
            name = f"past_key_values_{i}"
            if e.get_tensor_dtype(name) != trt.fp8:
                raise ValueError("Unexpected KV data type")
            data = torch.zeros(
                (2, 10, 128, 8, 128), dtype=torch.float8_e4m3fn, device="cuda"
            )
            self.base[name] = data
            self.cache[f"present_key_values_{i}"] = data
        self.base["kv_page_table"] = torch.arange(
            20, device="cuda", dtype=torch.int32
        ).view(1, 2, 10)
        self.mask = causal_mask(WIDTH, "cuda")
        self.positions = torch.arange(1280, dtype=torch.int32, device="cuda")
        dim = torch.arange(64, device="cuda").float()
        angles = self.positions.float()[:, None] / torch.pow(
            float(cfg["rope_theta"]), dim / 64
        )
        self.rope = torch.cat([angles.cos(), angles.sin()], dim=-1)
        self.metadata = {}
        self.outputs_for = {}
        self.stream = torch.cuda.current_stream().cuda_stream

    def buffers(self, n, verify):
        key = (n, verify)
        if key in self.metadata:
            return self.metadata[key]

        def ints(values):
            return torch.tensor(values, device="cuda", dtype=torch.int32)

        def empty(n):
            # A zero-sized shape still needs a valid address.
            return torch.zeros(max(n, 1), device="cuda", dtype=torch.int32)[:n]

        rows = self.positions[:n].clone()
        data = dict(
            self.base,
            inputs_embeds=torch.empty((n, 4096), device="cuda", dtype=torch.float16),
            positions=rows,
            query_start_offsets=ints([0, n]),
            query_lengths=ints([n]),
            past_lengths=ints([0]),
            attention_sequence_lengths=ints([n]),
            state_indices=ints([0]),
            logits_indices=rows.long() if verify else rows[-1:].long(),
            execution_phase_marker=empty(5 if verify else 1),
            context_sequence_count_carrier=empty(0 if verify else 1),
            rope_rotary_cos_sin=self.rope[:n].clone(),
            packed_attention_mask=self.mask if verify else empty(n).view(n, 1),
            attention_position_ids=rows,
        )
        if "spec_verify_layout" in self.inputs:
            data["spec_verify_layout"] = empty(2 if verify else 0)
        if set(data) != self.inputs:
            raise ValueError(f"Unexpected input bindings {self.inputs ^ set(data)}")
        self.metadata[key] = data
        return data

    def forward(self, tokens, past=0):
        verify = past > 0
        n = len(tokens)
        if (verify and n != WIDTH) or (not verify and n not in PROBES):
            raise ValueError("Unexpected number of rows")
        data = self.buffers(n, verify)
        data["inputs_embeds"].copy_(self.embedding[tokens])
        data["positions"].copy_(self.positions[past : past + n])
        data["rope_rotary_cos_sin"].copy_(self.rope[past : past + n])
        data["past_lengths"].fill_(past)
        data["attention_sequence_lengths"].fill_(past + n)
        ctx = self.ctx
        profile = int(verify)
        changed = self.profile != profile
        if changed:
            if not ctx.set_optimization_profile_async(profile, self.stream):
                raise ValueError("Unable to select target profile")
            self.profile = profile
        slot = (n, verify)
        if slot not in self.outputs_for or not verify or changed:
            for name, t in data.items():
                if not ctx.set_input_shape(name, tuple(t.shape)):
                    raise ValueError(f"Unexpected input dimensions for {name}")
                addr = t.data_ptr() if t.numel() else t.untyped_storage().data_ptr()
                if not ctx.set_tensor_address(name, addr):
                    raise ValueError(f"Failed to bind {name}")
            missing = ctx.infer_shapes()
            if missing:
                raise ValueError(f"Missing inputs: {missing}")
            if slot not in self.outputs_for:
                outputs = dict(self.cache)
                for key, dtype in (
                    ("logits", torch.float32),
                    ("hidden_states", torch.float16),
                ):
                    shape = tuple(ctx.get_tensor_shape(key))
                    outputs[key] = torch.empty(shape, device="cuda", dtype=dtype)
                if outputs["logits"].shape != (WIDTH if verify else 1, VOCAB):
                    raise ValueError(
                        "Expected one complete distribution per selected row"
                    )
                if self.outputs != set(outputs):
                    raise ValueError(f"Unknown outputs {self.outputs ^ set(outputs)}")
                self.outputs_for[slot] = outputs
            for name, t in self.outputs_for[slot].items():
                if tuple(ctx.get_tensor_shape(name)) != tuple(
                    t.shape
                ) or not ctx.set_tensor_address(name, t.data_ptr()):
                    raise ValueError(f"Incorrect output binding: {name}")
        if not ctx.execute_async_v3(self.stream):
            raise ValueError("Saved target execution failed")
        return self.outputs_for[slot]["logits"].clone()


def probes(args, ids):
    """Ask the original DSpark runtime for a prefill decision and a verified reply."""
    generate, settings, runtime = edge.load(args)
    verify_config("tensorrt_edge", settings)
    answers = []
    for i, window in enumerate(ids):
        row = []
        for n in PROBES:
            x = window[:n].tolist()
            initial = generate(x, 1)[0]
            reply = generate(x, 8)[0]
            if len(reply) < 2 or initial != reply[:1]:
                raise ValueError("Inconsistent native prefill or missing verification")
            row.append(reply)
        answers.append(row)
        if (i + 1) % 64 == 0:
            print("native prefix checks", i + 1, flush=True)
    del generate, runtime
    gc.collect()
    torch.cuda.empty_cache()
    return answers


def validate_profiles(model, ids, answers, *, device="cuda"):
    """Compare like with like. Keep live replies out of the WikiText scoring loop."""
    prefill = [0] * len(PROBES)
    root = [0] * len(PROBES)
    paths = [0] * len(PROBES)
    decisions = [0] * len(PROBES)
    prefill_max = [0] * len(PROBES)
    root_max = [0] * len(PROBES)
    path_max = [0] * len(PROBES)
    for i, (window, replies) in enumerate(zip(ids, answers, strict=True)):
        x = torch.as_tensor(window, device=device)
        for k, (n, reply) in enumerate(zip(PROBES, replies, strict=True)):
            first = model.forward(x[:n]).flatten()
            prefill[k] += int(first.argmax().item() == reply[0])
            prefill_max[k] += int(first[reply[0]] == first.max())
            # Replay the runtime's own continuation in the saved verify profile.
            # The first slot is exactly the live root with the same KV and position.
            # Later nodes can occupy other tree slots in the actual generator.
            block = torch.zeros(WIDTH, dtype=torch.long, device=device)
            block[: len(reply)] = torch.as_tensor(reply, device=device)
            logits = model.forward(block, n)[: len(reply) - 1]
            maximum, argmax = logits.max(-1)
            chosen = logits.gather(1, block[1 : len(reply), None]).flatten()
            scored = argmax.tolist()
            # Edge-LLM's two-stage top-1 reduction can return a different ID than
            # argmax on ties. Require exact equality with the maximum score.
            root_max[k] += int(chosen[0] == maximum[0])
            path_max[k] += int((chosen == maximum).sum())
            if first[reply[0]] != first.max() or chosen[0] != maximum[0]:
                print(
                    "native maximum mismatch",
                    i,
                    n,
                    float(first.max() - first[reply[0]]),
                    float(maximum[0] - chosen[0]),
                    flush=True,
                )
            root[k] += int(scored[0] == reply[1])
            paths[k] += sum(a == b for a, b in zip(scored, reply[1:], strict=True))
            decisions[k] += len(scored)
        if i % 64 == 0 or i + 1 == len(ids):
            print(
                "matched native prefill, root, path",
                prefill,
                root,
                paths,
                "of",
                i + 1,
                flush=True,
            )
    if min(*prefill_max, *root_max) != len(ids):
        raise ValueError(
            f"Same-profile mismatch in prefill {prefill_max} or verify roots {root_max}"
        )
    return {
        "prefill_matches": prefill,
        "verify_root_matches": root,
        "path_matches": paths,
        "path_decisions": decisions,
        "prefill_at_maximum": prefill_max,
        "verify_root_at_maximum": root_max,
        "path_at_maximum": path_max,
    }


@torch.inference_mode()
def run(args):
    check_runtime("tensorrt_edge")
    if edge.name_for(args) != lock()["families"]["tensorrt_edge"]:
        raise ValueError("Wrong Edge engine")
    data = args.engine / "base_config.json"
    cfg = json.loads(data.read_bytes())
    if (
        cfg["kv_cache_dtype"] != "fp8"
        or cfg["model"] != "qwen3"
        or cfg["edgellm_version"] != "0.12.2"
        or cfg["builder_config"]["max_kv_pool_pages"] != 10
    ):
        raise ValueError("Expected the original 64-position FP8-cache engine")
    job = Evaluation(
        args.out,
        "tensorrt_edge",
        "runtime_verifier",
        {
            "trace": "Unmodified serialized spec_base.engine, FP16 external bindings and FP8 cache. Use 64 causal slots in the target verify profile, bypassing the DSpark generator.",
            "weights": check_nvidia(args.checkpoint, "tensorrt_edge"),
            "target_plan": sha(args.engine / "spec_base.engine"),
            "target_config": sha(data),
            "width": WIDTH,
            "kv": "fp8",
        },
    )
    answers = probes(args, job.ids)
    model = Target(args, cfg)
    checks = validate_profiles(model, job.ids, answers)
    tally = [0] * len(PROBES)
    for i, window in enumerate(job.ids):
        x = torch.as_tensor(window, device="cuda")
        prompt = model.forward(x[:PREFIX])
        blocks = []
        for j in range(PREFIX, LENGTH - 1, WIDTH):
            logits = model.forward(x[j : j + WIDTH], j)
            if i == 0 and j == PREFIX:
                altered = x[j : j + WIDTH].clone()
                altered[32:] = x[:32]
                changed = model.forward(altered, j)
                if not torch.equal(changed[:32], logits[:32]) or torch.equal(
                    changed[32:], logits[32:]
                ):
                    raise ValueError(
                        "Future input modified its prefix or had no effect"
                    )
                logits = model.forward(x[j : j + WIDTH], j)
            blocks.append(logits)
        scores = torch.cat(blocks)
        picks = [int(prompt.argmax())] + [
            int(scores[n - START].argmax()) for n in PROBES[1:]
        ]
        for k, (left, right) in enumerate(zip(picks, answers[i], strict=True)):
            tally[k] += int(left == right[0])
        if i % 32 == 0:
            print("matching independent prefill top-1", tally, "of", i + 1, flush=True)
        job.accept(i, scores)
    if tally[0] != len(job.ids):
        raise ValueError(f"Changed initial prefill during scoring: {tally}")
    # Retain the original cross-profile check, including any failures. The direct
    # binding check above compares both profiles to native execution separately.
    job.meta["evidence"].update(
        prefix_lengths=list(PROBES),
        **checks,
        scoring_vs_fresh_prefill=tally,
        original_90pct_cross_profile_check_passed=min(tally[1:]) >= 0.90 * len(job.ids),
        windows=len(job.ids),
        changed_suffix_preserves_prefix=True,
    )
    job.finish()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    edge.arguments(cli)
    options = cli.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(options)
