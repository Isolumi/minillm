"""04 · Project Q, K, V and compare grouped attention with PyTorch."""
import torch
import torch.nn.functional as F

from minillm.attention import HEAD, KV_HEADS, WIDTH, angles, project, reference_attention, rotate, sdpa

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sample():
    """One synthetic sequence with the target shapes, no checkpoint needed."""
    torch.manual_seed(42)
    def matrix(rows):
        return torch.randn(rows, WIDTH, device=DEVICE, dtype=torch.float16) / 64

    scale = torch.ones(HEAD, device=DEVICE, dtype=torch.float16)
    weights = {
        "q_proj.weight": matrix(WIDTH), "q_norm.weight": scale,
        "k_proj.weight": matrix(KV_HEADS * HEAD), "k_norm.weight": scale,
        "v_proj.weight": matrix(KV_HEADS * HEAD), "o_proj.weight": matrix(WIDTH),
    }
    x = matrix(21)[None] * 64
    q, k, v = project(x, weights)
    pos = torch.arange(21, device=DEVICE)
    rotation = angles(pos, q.dtype)
    return rotate(q, rotation), rotate(k, rotation), v, pos, weights["o_proj.weight"]


def check(name, actual, expected, tol=0.002):
    error = (actual.float() - expected.float()).abs().max().item()
    print(f"{name}: max abs error {error:.6g}")
    torch.testing.assert_close(actual.float(), expected.float(), rtol=tol, atol=tol)
    return error


@torch.inference_mode()
def main():
    q, k, v, pos, out_weight = sample()
    for name, start, end in [("prefill", 0, 20), ("decode", 20, 21)]:
        rows = pos[start:end]
        allowed = pos[None, :end] <= rows[:, None]
        ref = reference_attention(q[:, start:end], k[:, :end], v[:, :end], rows, pos[:end])
        result = sdpa(q[:, start:end], k[:, :end], v[:, :end], mask=allowed)
        check(name, result, ref)
        update = F.linear(result.flatten(2), out_weight)
        print("Attention update", list(update.shape))


if __name__ == "__main__":
    main()
