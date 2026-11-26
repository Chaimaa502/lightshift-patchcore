import torch

from lightshift.alignment import Aligner, RunningStats


def _fake_maps(n, c, mix, scale, shift):
    z = torch.randn(n, c, 8, 8)
    x = torch.einsum("bchw,cd->bdhw", z, mix)
    return x * scale.view(1, -1, 1, 1) + shift.view(1, -1, 1, 1)


def _stats(maps, dim):
    stats = RunningStats(dim, "cpu")
    stats.update(maps)
    return stats


def test_aligners_match_source_statistics():
    torch.manual_seed(0)
    c = 6
    mix = torch.randn(c, c) * 0.5 + torch.eye(c)
    src_maps = _fake_maps(400, c, mix, torch.ones(c), torch.zeros(c))
    tgt_maps = _fake_maps(400, c, mix, torch.rand(c) + 1.5, torch.randn(c) * 2)

    src = {"layer2": _stats(src_maps, c)}
    tgt = {"layer2": _stats(tgt_maps, c)}

    for mode in ["adabn", "coral", "instance"]:
        out = Aligner(mode, src, tgt if mode != "instance" else None)({"layer2": tgt_maps})
        stats = _stats(out["layer2"], c)

        mean_gap = (stats.mean - src["layer2"].mean).abs().max().item()
        std_gap = (stats.std / src["layer2"].std - 1).abs().max().item()
        assert mean_gap < 0.3, (mode, mean_gap)
        assert std_gap < 0.3, (mode, std_gap)


def test_coral_matches_covariance():
    torch.manual_seed(1)
    c = 6
    mix = torch.randn(c, c) * 0.5 + torch.eye(c)
    src_maps = _fake_maps(400, c, mix, torch.ones(c), torch.zeros(c))
    tgt_maps = _fake_maps(400, c, mix, torch.rand(c) + 1.5, torch.randn(c) * 2)

    src = {"layer2": _stats(src_maps, c)}
    tgt = {"layer2": _stats(tgt_maps, c)}
    out = Aligner("coral", src, tgt)({"layer2": tgt_maps})

    cov_gap = (_stats(out["layer2"], c).cov - src["layer2"].cov).abs().max().item()
    assert cov_gap < 0.5, cov_gap
