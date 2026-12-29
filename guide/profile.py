"""Profile a warmed Qwen3 prefill or eight decode passes outside benchmark timing."""
import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from guide.request import CAPACITY, REQUEST
from minillm.runner import Runner


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prefill", "decode"))
    parser.add_argument("--trace", type=Path, help="Optional Chrome trace file")
    args = parser.parse_args()
    prompt = json.loads(REQUEST.read_text())["ids"]
    runner = Runner.from_pretrained(capacity=CAPACITY)
    model = runner.model
    for _ in range(5):
        runner.generate(prompt, 10)
    model.reset()
    ids = prompt
    if args.phase == "decode":
        ids = [model.forward(prompt).argmax().item()]
    torch.cuda.synchronize()
    count = 8 if args.phase == "decode" else 1
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(count):
            ids = [model.forward(ids).argmax().item()]
    print(f"{count} {args.phase} call(s), including greedy selection")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))
    if args.trace:
        prof.export_chrome_trace(str(args.trace))


if __name__ == "__main__":
    main()
