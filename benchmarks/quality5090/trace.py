"""Record raw target logits before the verifier is told the next reference ID."""

from contextlib import contextmanager

import torch

from .common import LENGTH, PREFIX, START, VOCAB


class Tape:
    """Overlapping speculative blocks rewrite the rejected suffix on the next pass.

    At completion the last writer at every position must have consumed the
    WikiText input ID at that position. Actual committed inputs are checked,
    including the final block, independently of the returned continuation.
    """

    def __init__(self, device="cuda"):
        self.logits = torch.empty((1152, VOCAB), device=device, dtype=torch.float32)
        self.consumed = torch.empty(1152, dtype=torch.long, device=device)
        self.expected = torch.zeros(1153, dtype=torch.long, device=device)
        self.calls = torch.zeros((), dtype=torch.int32, device=device)
        self.active = False

    def begin(self, window):
        if self.active or len(window) != LENGTH:
            raise ValueError("Expected exactly one fresh WikiText window")
        self.active = True
        self.expected[:LENGTH].copy_(torch.as_tensor(window))
        self.consumed.fill_(-1)
        self.calls.zero_()
        if self.logits.is_cuda:
            torch.cuda.synchronize()

    def record(self, positions, inputs, logits):
        positions = positions.flatten().long()
        inputs = inputs.flatten().long()
        if len(inputs) != len(positions) or logits.shape != (len(positions), VOCAB):
            raise ValueError(
                f"Unexpected verify rows {inputs.shape} {positions.shape} {logits.shape}"
            )
        if not len(inputs):
            return
        # A lucky matching ID *after* a rejected token still has the wrong
        # context. Invalidate that entire suffix until a later pass replaces it.
        path = positions[0] + torch.arange(len(inputs), device=inputs.device)
        matches = (positions == path) & (
            inputs == self.expected.index_select(0, positions)
        )
        valid = torch.cumprod(matches, 0, dtype=torch.int32).bool()
        self.logits.index_copy_(0, positions, logits.float())
        self.consumed.index_copy_(0, positions, torch.where(valid, inputs, -2))
        self.calls.add_(1)

    def finish(self, reply=None):
        if self.logits.is_cuda:
            torch.cuda.synchronize()
        if reply is not None and list(reply) != self.expected[PREFIX:LENGTH].tolist():
            raise ValueError("Forced continuation differs from WikiText")
        span = slice(PREFIX, LENGTH - 1)
        if not self.active or not torch.equal(self.consumed[span], self.expected[span]):
            raise ValueError("Incorrect or missing target inputs on the committed path")
        if not 1 <= self.calls.item() <= LENGTH - START + 4:
            raise ValueError("No traced verifier steps or unexpected request count")
        self.active = False
        return self.logits[span]


@contextmanager
def instrument(owner, name, factory):
    """Install a temporary observation hook only in the scorer process."""
    original = getattr(owner, name)
    had_own = name in vars(owner)
    saved = vars(owner).get(name)
    setattr(owner, name, factory(original))
    try:
        yield
    finally:
        if had_own:
            setattr(owner, name, saved)
        else:
            delattr(owner, name)
