"""Freeze the tokenizer, template and workload for the baseline."""
import json
from pathlib import Path

from minillm.tokenizer import DEFAULT_MODEL, encode, format_chat, tokenizer

MODEL = DEFAULT_MODEL
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TEAM = "Which NBA team is based in Toronto?"
EOS = [151645, 151643]
CAPACITY = 1152
BASELINE = Path("benchmarks/baseline")
REQUEST = BASELINE / "request.json"
RUNS = Path("benchmarks/runs")


def freeze():
    tok = tokenizer()
    # Synthetic schedule. Use complete lines, then adjust only a separator.
    intro = ("Copy this fictional schedule exactly, starting at Game 001. "
             "Return all rows, one per line, with no heading or commentary.\n")
    teams = ["Boston Celtics", "Chicago Bulls", "Miami Heat", "Phoenix Suns"]
    games = ""
    for i in range(1, 129):
        row = f"Game {i:03d} | Toronto Raptors vs {teams[(i - 1) % 4]}\n"
        if len(encode(tok, intro + games + row)) > 1024:
            break
        games += row
    for n in range(32):
        message = intro + (" =" * n + "\n" if n else "") + games
        ids = encode(tok, message)
        if len(ids) == 1024:
            break
    else:
        raise ValueError("Could not format exactly 1,024 prompt tokens")
    request = dict(
        model="Qwen/Qwen3-8B", revision=REVISION, tokenizer_revision=REVISION,
        chat_template=tok.chat_template, enable_thinking=False,
        message=message, formatted=format_chat(tok, message), ids=ids,
        temperature=0, max_tokens=128, stop_ids=EOS,
    )
    if request != json.loads(REQUEST.read_text()):
        raise ValueError("The formatted request differs from the frozen Section 07 input")
    print(f"Matched {REQUEST}: {len(ids)} in, up to 128 out")


if __name__ == "__main__":
    freeze()
