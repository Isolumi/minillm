"""Tests for the Arbora SGLang overlay, plus an opt-in SM120 expert check."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.nvfp4.comparison import arbora, arbora_setup, rival, servers


def options(*flags):
    return arbora.parser().parse_args(["--work", "a", "--path", "b", "--out", "c", *flags])


def test_arbora_keeps_request_and_expert_counts_separate():
    args = options("--experts", "8", "--fast")
    tree = arbora.tree_options(args)
    name, cfg = arbora.configuration(args)
    assert name == "s_nv_kv16_arbora_t16_e8_fast"
    assert cfg["cuda_graph_max_bs_decode"] == 1
    assert cfg["max_running_requests"] == 8
    assert cfg["disable_radix_cache"]
    assert tree["ARBORA_D2_DRAFTER_EXPERTS"] == "0,1,2,3,4,5,6,7"
    assert tree["ARBORA_D2M_FEXP"] == "1"
    assert tree["ARBORA_D2M_STREAM"] == "1"
    assert tree["ARBORA_D2M_LMH_BK"] == "64"


def test_arbora_wider_tree_keeps_draft_length():
    args = options("--n", "64", "--draft", "fp8")
    name, cfg = arbora.configuration(args)
    assert name == "s_nv_kv16_arbora_t64_e0_fp8"
    assert cfg["max_running_requests"] == 1
    assert cfg["speculative_num_draft_tokens"] == 64
    assert arbora.tree_options(args)["ARBORA_D2_DRAFT_BLOCK"] == "16"
    assert cfg["speculative_draft_model_quantization"] == "fp8"
    for head in ("nv4", "fp8"):
        assert "ARBORA_D2M_TAIL" not in arbora.tree_options(options("--head", head))
    _, dd = arbora.configuration(options("--method", "ddtree"))
    assert Path(dd["speculative_draft_model_path"]).name == "dflash2_arbora"
    opts = options("--n", "64", "--head", "nv4", "--packed-scorer")
    assert arbora.tree_options(opts)["ARBORA_D2M_TAIL"] == "fused"


@pytest.mark.parametrize(
    "params",
    [
        ["--fast"],
        ["--packed-scorer"],
        ["--experts", "2", "--n", "32"],
        ["--experts", "8", "--draft", "fp8"],
        ["--experts", "8", "--method", "ddtree"],
        ["--method", "ddtree", "--head", "fp8"],
    ],
)
def test_arbora_rejects_incompatible_kernel_settings(params):
    with pytest.raises(ValueError):
        arbora.tree_options(options(*params))


def test_arbora_rejects_wrong_revision_before_writing(tmp_path):
    f = tmp_path / "python/sglang/srt/models/dflash.py"
    f.parent.mkdir(parents=True)
    f.write_text("not the pinned source")
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="revision"):
        arbora_setup.prepare(tmp_path, tmp_path, out)
    assert not out.exists()


def test_sglang_checks_input_and_cache():
    info = {"prompt_tokens": 2, "spec_verify_ct": 4, "cached_tokens": 0}

    def generate(input_ids, sampling_params):
        assert input_ids == [1, 2]
        assert sampling_params == {
            "temperature": 0.0,
            "max_new_tokens": 5,
            "stop_token_ids": rival.STOP,
        }
        return {"meta_info": info, "output_ids": [3, rival.STOP[0]]}

    call = servers.sglang_generator(SimpleNamespace(generate=generate))
    assert call([1, 2], 5) == ([3, rival.STOP[0]], {"cached_tokens": 0, "spec_verify_ct": 4})
    for count, cached in ((1, 0), (2, 1)):
        info.update(prompt_tokens=count, cached_tokens=cached)
        with pytest.raises(ValueError, match="reuse or prompt"):
            call([1, 2], 5)


@pytest.mark.skipif(
    "MINILLM_ARBORA_WORK" not in os.environ, reason="Requires the Arbora CUDA environment"
)
def test_fused_expert_graph(monkeypatch):
    """Check both factors and the full expert with changing inputs and poisoned outputs."""
    work = Path(os.environ["MINILLM_ARBORA_WORK"])
    models = work / "experts/sglang/srt/models"
    arbora_setup.check_expert(models)
    monkeypatch.syspath_prepend(str(models))
    import dflash2_exd_fast as F
    import dflash2_exd_fused27 as MF
    import dflash2_w4_experts as W4
    import torch
    from safetensors import safe_open

    torch.manual_seed(174)
    MF.configure(4096, 12288, 1536)
    lib = MF.build()
    bf = torch.bfloat16
    with safe_open(
        work / "weights/qwen3-8b/experts/model.safetensors", framework="pt", device="cuda"
    ) as g:

        def fetch(x, k):
            return g.get_tensor(f"layers.0.{x}.{k}_proj.weight").to(bf)

        def gather(k):
            return torch.stack([fetch(f"specialists.{u}", k) for u in range(8)])

        w13 = torch.cat([gather("gate"), gather("up")], 1)
        wd = gather("down")
        Wsh = MF.prep_shared(
            torch.cat([fetch("shared_expert", k) for k in ("gate", "up")]),
            fetch("shared_expert", "down"),
        )
    q13, s13, _, qd, sd, _ = W4.quantize(w13, wd, F, (128, 64))
    E = MF.prep_experts(q13, s13, qd, sd)

    def full(q, s, g):
        return (
            torch.stack([(q & 15).float(), (q >> 4).float()], -1).flatten(-2) - 8.0
        ) * s.float().repeat_interleave(g, -1)

    ref13 = full(q13, s13, 128)
    refd = full(qd, sd, 64)
    out = []

    def check(U):
        n = 16 * U
        G = 16 if n <= 32 else 66
        x = torch.randn(n, 4096, device="cuda", dtype=bf)
        uids = torch.randperm(8, dtype=torch.int32, device="cuda")[:U]
        w = MF.workspace(n, x.device)

        def i32(v):
            return torch.tensor(v, dtype=torch.int32, device=x.device)

        for ph, nb in ((0, MF.ENB0), (1, MF.ENB1)):
            lists = [[] for _ in range(G)]
            k = 0
            for b in range(nb):
                for u in range(U):
                    lists[k % G].append((1, u, b, 0))
                    k += 1
            offs, items = [0], []
            for q in range(G):
                items += lists[q]
                offs.append(len(items))
            w[f"it{ph}"] = i32(items)
            w[f"of{ph}"] = i32(offs)

        def launch():
            st = torch.cuda.current_stream().cuda_stream
            lib.exd27_run(
                0,
                x,
                Wsh[0],
                E["c13"],
                E["s13"],
                uids,
                x,
                w["h"],
                w["he"],
                w["part0"],
                w["sm0"],
                w["ctr0"],
                w["it0"],
                w["of0"],
                w["ti0"],
                w["ctr0"],
                0,
                G,
                st,
                0,
            )
            lib.exd27_run(
                1,
                w["h"],
                Wsh[1],
                E["cd"],
                E["sd"],
                uids,
                w["he"],
                w["y"],
                w["ex"],
                w["part1"],
                w["sm1"],
                w["ctr1"],
                w["it1"],
                w["of1"],
                w["ti1"],
                w["ctr1"],
                0,
                G,
                st,
                0,
            )

        def verify(tag):
            g, u = torch.bmm(
                x.view(U, 16, 4096).float(), ref13[uids.long()].float().transpose(1, 2)
            ).chunk(2, -1)
            g, u = g.to(bf).float(), u.to(bf).float()
            h = (g / (1.0 + torch.exp(-g)) * u).to(bf)
            y = torch.bmm(h.float(), refd[uids.long()].float().transpose(1, 2)).to(bf)
            down = torch.bmm(
                w["he"].reshape(U, 16, 1536).float(), refd[uids.long()].float().transpose(1, 2)
            ).to(bf)
            for which, key, val in [("gate", "he", h), ("full", "ex", y), ("down", "ex", down)]:
                a = w[key].float()
                b = val.reshape_as(a).float()
                err = (a - b).norm() / b.norm()
                rec = {
                    "n": n,
                    "run": tag,
                    "buf": which,
                    "maxerr": (a - b).abs().max().item(),
                    "relerr": err.item(),
                    "equal_fraction": (a == b).float().mean().item(),
                }
                out.append(rec)
                assert float(err) < 0.0007 and rec["equal_fraction"] > 0.999

        for name in ["he", "ex"]:
            w[name].fill_(float("nan"))
        launch()
        verify(0)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            launch()
        for i in range(1, 5):
            x.normal_()
            uids.copy_(torch.randperm(8, dtype=torch.int32, device="cuda")[:U])
            for name in ["he", "ex"]:
                w[name].fill_(float("nan"))
            gr.replay()
            verify(i)

    for U in (2, 4, 8):
        check(U)

    assert len(out) == 45
