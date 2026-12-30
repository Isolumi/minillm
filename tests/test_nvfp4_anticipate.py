from collections import Counter
from types import SimpleNamespace

import pytest

from benchmarks.nvfp4.diagnostics.anticipate import LAYERS, Tap, endpoint, observe


def test_probe_preserves_the_native_query_rotation_and_records_the_residual():
    projected, residual, cache, query = object(), object(), object(), object()

    def rotate(z, kv):
        assert z is projected and kv is cache
        return query

    tap = Tap(SimpleNamespace(norm=lambda: (projected, residual), rotate=rotate))
    z, state = tap.norm()
    assert state is tap.state is residual
    assert tap.rotate(z, cache) is query


def test_endpoint_stops_at_missing_or_terminal_edges():
    edges = {(0, 2): 1, (0, 3): 2, (2, 5): 3}
    choices = [3, 4, 5, 9]
    assert endpoint(edges, choices, {5}) == (2, 5)
    assert endpoint(edges, choices, set()) == (3, 9)
    assert endpoint(edges, [8, 2, 0, 1], set()) == (0, 8)
    with pytest.raises(ValueError, match="Cyclic"):
        endpoint({(0, 2): 0}, [2], set())


def test_correct_bonus_at_the_wrong_slot_cannot_seed_the_next_draft():
    # Both children predict token 5. Only the right child inherits the real prefix.
    true = [3, 5, 5]
    other = [2, 5, 5]
    rows = [[1, 2, 3], [-1, 0, 0], true, other, *([true] * (len(LAYERS) - 1))]
    result = [2, 3, 5] + [0] * 31 + [0b101]
    counts = {depth: Counter() for depth in LAYERS}
    observe(counts, rows, result, set())
    assert counts[LAYERS[0]]["correction_if_slot_known"] == 1
    assert counts[LAYERS[0]]["joint"] == 0
    assert counts[LAYERS[-1]]["joint"] == 1
    result[2] = 6
    with pytest.raises(ValueError, match="endpoint"):
        observe(counts, rows, result, set())
