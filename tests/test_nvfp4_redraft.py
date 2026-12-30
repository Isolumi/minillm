"""Exercise the join on CUDA or with TRITON_INTERPRET=1 on CPU."""

import os

import pytest
import torch

from benchmarks.forktree.native import CONTEXT, WIDTH
from benchmarks.nvfp4.diagnostics import redraft


def test_preview_limits_leave_room_for_the_endpoint_and_remaining_tree():
    assert redraft.PLANS["halfspine"] == ()
    for caps in redraft.PLANS.values():
        assert len(caps) <= 2
        assert all(a < b for a, b in zip((0, *caps), caps))
        if caps:
            assert caps[-1] < WIDTH - 1
        # The native accept kernel always emits at least one token, even
        # when only the provisional cursor has reached the output cap.
        for start in (0, CONTEXT - 2):
            for limit in range(start + 1, CONTEXT):
                pos = start
                for cap in caps:
                    assert pos < CONTEXT
                    pos = max(pos + 1, min(start + cap, limit))
                assert pos + WIDTH <= CONTEXT + WIDTH


def _device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("Use TRITON_INTERPRET=1 or a GPU")


@pytest.mark.parametrize("a,b", [(1, 0), (19, 0), (1, 1), (13, 1), (1, 24), (13, 12)])
def test_redraft_reuses_endpoint_exactly_once_and_shifts_every_ancestor(a, b):
    device = _device()
    ids = torch.arange(100, 100 + WIDTH)
    first = torch.full((35,), -1, dtype=torch.int32)
    second = first.clone()
    first[0], second[0] = a, b
    first[1 : a + 1] = ids[1 : a + 1]
    second[1 : b + 1] = ids[a + 1 : a + b + 1]
    length = a + b
    # A branching tail catches spurious attention to siblings. Include bit
    # 31 in the output mask, which must not be sign-extended into the high half.
    tail = torch.zeros((3, WIDTH), dtype=torch.long)
    tail[0] = torch.arange(200, 200 + WIDTH)
    tail[0, 0] = ids[length]
    src = torch.tensor([(i - 1) // 2 for i in range(WIDTH)], dtype=torch.int32)
    tail[2, 0] = 1
    for i in range(1, WIDTH):
        tail[1, i] = tail[1, src[i]] + 1
        tail[2, i] = (1 << i) | tail[2, src[i]]
    result = torch.empty_like(tail, device=device)
    parents = torch.empty_like(src, device=device)
    redraft._join[(1,)](
        ids.to(device),
        first.to(device),
        second.to(device),
        tail.to(device),
        src.to(device),
        result,
        parents,
        TWO=bool(b),
        num_warps=1,
    )
    tokens, depths, paths = result.tolist()
    parents = parents.tolist()
    assert tokens[: length + 1] == ids[: length + 1].tolist()
    assert tokens[length:] == tail[0, : WIDTH - length].tolist()
    for i, parent in enumerate(parents):
        assert parent == (i - 1 if i < length else int(src[i - length]) + length)
        assert depths[i] == (depths[parent] + 1 if i else 0)
        assert paths[i] == ((1 << i) | (paths[parent] if i else 0))


def test_guard_keeps_only_alternates_on_the_chosen_path():
    device = _device()
    scores = torch.tensor([[4, 4, 3, 1], [7, 6, 6, -1]] * 16, dtype=torch.float16, device=device)
    ids = torch.tensor([[71, 31, 21, 11]] * WIDTH, dtype=torch.int32, device=device)
    best = torch.empty(WIDTH, dtype=torch.long, device=device)
    alt = torch.empty((2, WIDTH), dtype=torch.float32, device=device)
    redraft._two_best[(WIDTH,)](scores, ids, best, alt, 4, num_warps=1)
    assert best.tolist() == [31, 71] * 16
    assert alt[0].tolist() == [0.0, 1.0] * 16
    assert alt[1].tolist() == [71, 21] * 16

    # First pass kept source rows 0 and 31, second kept 0 and 8. All
    # non-path rows have smaller gaps. Signed bit 31 must survive the join.
    a = torch.zeros(35, dtype=torch.int32, device=device)
    b = a.clone()
    a[34], b[34] = 1 - (1 << 31), (1 << 8) | 1
    left = torch.zeros_like(alt)
    right = torch.zeros_like(alt)
    left[0, 0], left[0, 31] = 4, 2
    right[0, 0], right[0, 8] = 1, 2
    left[1, 0], left[1, 31] = 45, 75
    right[1, 0], right[1, 8] = 80, 90
    tree = torch.full((3, WIDTH), -1, dtype=torch.long, device=device)
    parents = torch.full((WIDTH,), -1, dtype=torch.int32, device=device)
    redraft._guard[(1,)](a, b, left, right, tree, parents, COUNT=6, GAP=4.0, num_warps=2)
    assert parents.tolist() == [-1] * 28 + [0, 3, 1, 2]
    assert tree[0].tolist() == [-1] * 28 + [45, 90, 75, 80]
    for slot, parent in enumerate(parents.tolist()[28:], 28):
        assert tree[1, slot] == parent + 1
        assert tree[2, slot] == ((1 << slot) | ((1 << (parent + 1)) - 1))
    parents.fill_(-1)
    redraft._guard[(1,)](a, b, left, right, tree, parents, COUNT=3, GAP=1.0, num_warps=2)
    assert parents.tolist() == [-1] * 31 + [2]
