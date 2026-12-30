import ast
from pathlib import Path

import pytest

from benchmarks.nvfp4.comparison.monitor import consumption


def test_comparison_scripts_parse_in_the_python_312_rival_environments():
    from benchmarks.nvfp4 import comparison

    for source in Path(comparison.__file__).parent.glob("*.py"):
        ast.parse(source.read_text(), str(source), feature_version=(3, 12))


def test_interval_uses_gpu_energy_delta_and_excludes_stop():
    rows = [
        {"output_ids": [1, 2], "terminal_id": 151645},
        {"output_ids": [3, 4, 5], "terminal_id": None},
    ]
    assert consumption(1800000, 2100000, 1.5, rows) == {
        "interval_s": 1.5,
        "visible_tokens": 5,
        "gpu_joules": 300,
        "mean_gpu_w": 200,
        "gpu_joules_per_visible_token": 60,
    }
    assert consumption(None, None, 1.5, rows) is None
    with pytest.raises(ValueError, match="counter"):
        consumption(100, 50, 1.5, rows)


def test_cpu_playback_checks_original_request():
    from benchmarks.nvfp4.diagnostics.frontend import Playback, reconstruct

    class Fake:
        def decode(self, ids, **kwargs):
            return bytes(ids).decode()

        def encode(self, text, **kwargs):
            return list(text.encode())

        def apply_chat_template(self, messages, **kwargs):
            return "USER\n" + messages[0]["content"] + "\nANSWER\n"

    prompt = list(b"USER\nThe Lakers!\nANSWER\n")
    assert reconstruct(Fake(), prompt) == "The Lakers!"
    with pytest.raises(ValueError, match="user turn"):
        reconstruct(Fake(), prompt[1:])
    p = Playback()
    p.prompt, p.outputs, p.limit = prompt, [1, 2, 3], 3
    assert p.generate(prompt, 3) == [1, 2, 3]
    with pytest.raises(ValueError):
        p.generate(prompt, 2)
