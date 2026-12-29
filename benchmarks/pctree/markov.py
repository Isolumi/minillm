"""Full-vocabulary DSpark and parent-conditioned draft tree controls."""

import copy
import json

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from benchmarks.forktree.native import VOCAB, WIDTH, Search

DEPTH = 15
RANK = 256
BRANCHES = 4


def install(base, path):
    """Share the original target, head and cache. Replace only the draft weights."""
    cfg = json.loads((path / "config.json").read_bytes())
    ds = cfg["dspark_config"]
    if not (
        cfg["block_size"] == DEPTH
        and cfg["num_hidden_layers"] == 5
        and ds["target_layer_ids"] == base.features
        and ds["mask_token_id"] == base.mask
        and ds["markov_rank"] == RANK
        and ds["markov_head_type"] == "vanilla"
    ):
        raise ValueError("Expected DSpark Budget16 for Qwen3-8B")
    state = load_file(path / "model.safetensors", device="cpu")
    dspark = copy.copy(base)
    dspark.install_backbone(state, DEPTH)
    weights = tuple(state[f"markov_head.markov_w{i}.weight"].cuda() for i in (1, 2))
    for w in weights:
        assert w.shape == (VOCAB, RANK) and w.is_contiguous() and w.dtype == torch.bfloat16
    return dspark, weights


def pack(tokens, scores, parents, depths):
    """Select by decreasing path probability, then depth and creation order."""
    # Parents have no greater cost than their children. Stable ties keep ancestors first.
    order = torch.argsort(scores, descending=True, stable=True)[:WIDTH]
    slots = torch.arange(WIDTH, device=tokens.device)
    inverse = torch.empty_like(parents).scatter_(0, order, slots)
    parent = inverse[parents[order]]
    # Pointer doubling reaches the root in four jumps for a 15-level tree.
    ancestor = parent
    mask = 1 << slots
    for _ in range(4):
        mask = mask | mask[ancestor]
        ancestor = ancestor[ancestor]
    parent[:1].fill_(-1)
    return torch.stack((tokens[order], depths[order], mask)), parent.int()


def full_tree(root, logits, weights, *, shared=False):
    """Algorithm 1 of PCTree. Expand four children per node, keeping four live parents."""
    left, right = weights
    k = BRANCHES
    frontier = torch.zeros_like(root)
    cost = torch.zeros_like(root, dtype=torch.float32)
    previous = root
    ids, scores, parents, depths = [root], [cost], [frontier], [frontier]
    offset = 1
    for level, base in enumerate(logits.unbind(), start=1):
        bias = F.linear(left.index_select(0, previous), right)
        logp = F.log_softmax(base.float() + bias.float(), -1)
        values, children = logp.topk(k)
        # The shared control follows one greedy chain. Its siblings all see the
        # same next-token distribution, including after they leave that chain.
        children = children.expand(frontier.numel(), k).reshape(-1)
        total = (values + cost[:, None]).reshape(-1)
        ids.append(children)
        scores.append(total)
        parents.append(frontier[:, None].expand(-1, k).reshape(-1))
        depths.append(torch.full_like(children, level))
        if level < DEPTH:
            chosen = torch.argsort(total, descending=True, stable=True)[:k]
            previous = children[:1] if shared else children.index_select(0, chosen)
            frontier = chosen + offset
            cost = total.index_select(0, chosen)
            offset += children.numel()
    return pack(*[torch.cat(t) for t in (ids, scores, parents, depths)])


def chain(root, logits, weights):
    """Greedy DSpark, with exactly one parent at each depth."""
    left, right = weights
    tokens = [root]
    for base in logits.unbind():
        bias = F.linear(left.index_select(0, tokens[-1]), right)
        tokens.append((base.float() + bias.float()).argmax(-1))
    return torch.cat(tokens)


class FullSearch(Search):
    def __init__(self, lib, weights, method):
        super().__init__(lib, None)
        self.weights = weights
        self.method = method
        self.depth = torch.arange(WIDTH, device="cuda")
        self.masks = (2 << self.depth) - 1

    def plan(self, root, logits, tree):
        root = root.view(-1)[:1]
        assert logits.shape == (DEPTH, VOCAB)
        if self.method == "chain":
            # The other rows are masked from commit, just as in the copy shortcut.
            tree[0].zero_()
            tree[0, : DEPTH + 1].copy_(chain(root, logits, self.weights))
            tree[1].copy_(self.depth)
            tree[2].copy_(self.masks)
            self.linear(DEPTH)
        elif self.method in ("shared", "pctree"):
            nodes, parents = full_tree(root, logits, self.weights, shared=self.method == "shared")
            tree.copy_(nodes)
            self.parents.copy_(parents)
        else:
            raise ValueError(self.method)
