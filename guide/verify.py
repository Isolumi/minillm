"""Compare each generation step against an independent Transformers forward pass."""
import argparse
import json
from datetime import datetime, timezone
from shutil import copyfile

import torch

from guide.baseline import inputs
from guide.request import CAPACITY, EOS, REQUEST, RUNS, TEAM
from minillm.model import load_checkpoint
from minillm.runner import Runner
from minillm.tokenizer import encode, tokenizer


@torch.inference_mode()
def verify(model, runner, prompt, limit):
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    runner.model.reset()
    rows, output, errors = prompt, [], []
    for step in range(limit):
        expected = model(
            input_ids=torch.tensor([rows], device="cuda"),
            past_key_values=cache, use_cache=True, logits_to_keep=1,
        ).logits[0, -1]
        actual = runner.model.forward(rows)
        pos = len(prompt) + step - 1
        assert cache.get_seq_length() == pos + 1
        assert all(layer.length == pos + 1 for layer in runner.model.caches)
        errors.append((actual.float() - expected.float()).abs().max().item())
        token, ref = actual.argmax().item(), expected.argmax().item()
        if token != ref:
            raise AssertionError(f"First divergence after position {pos}: MiniLLM {token}, HF {ref}")
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.002,
                                   msg=lambda msg: f"Position {pos}: {msg}")
        output.append(token)
        if token in EOS:
            break
        rows = [token]
    # Compare all cached rows and layers, including the final decode position.
    for i, layer in enumerate(runner.model.caches):
        keys, values = layer.read_prefix()
        for actual, ref in [(keys, cache.layers[i].keys), (values, cache.layers[i].values)]:
            torch.testing.assert_close(actual.transpose(1, 2), ref, atol=0.02, rtol=0.002)
    assert output == runner.generate(prompt, limit)
    print(f"Matched {len(output)} IDs and all 36 KV prefixes. Max logit error {max(errors):.6g}.")
    return dict(ids=output, logit_errors=errors, atol=0.02, rtol=0.002)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    tok = tokenizer()
    model = load_checkpoint()
    runner = Runner.from_checkpoint(model, capacity=CAPACITY)
    assert runner.eos_ids == set(EOS)
    prompt = encode(tok, TEAM)
    result = verify(model, runner, prompt, 2)
    print(prompt, result["ids"], tok.decode(result["ids"]))
    if args.baseline:
        request = json.loads(REQUEST.read_text())
        assert request["ids"] == encode(tok, request["message"])
        result = verify(model, runner, request["ids"], request["max_tokens"])
        assert len(result["ids"]) == 128
        result["inputs"] = inputs()
        result["rmsnorm"] = runner.model.rmsnorm
        run = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        run.mkdir(parents=True)
        copyfile(REQUEST, run / "request.json")
        (run / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"Verified run: {run}")


if __name__ == "__main__":
    main()
