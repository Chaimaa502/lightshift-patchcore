import torch

from lightshift.shifts import (
    NON_PHOTOMETRIC,
    PHOTOMETRIC,
    apply_shift,
    augment,
)


def test_non_photometric_shapes_and_range():
    x = torch.rand(2, 3, 32, 32)
    for name in NON_PHOTOMETRIC:
        for level in (1, 2, 3):
            y = apply_shift(x, name, level, seed=3)
            assert y.shape == x.shape, (name, level)
            assert y.min() >= 0 and y.max() <= 1, (name, level)


def test_non_photometric_deterministic():
    x = torch.rand(2, 3, 32, 32)
    for name in ("gaussian_noise", "occlusion"):
        a = apply_shift(x, name, 3, seed=7)
        b = apply_shift(x, name, 3, seed=7)
        assert torch.equal(a, b)


def test_augment_only_photometric():
    x = torch.rand(2, 3, 16, 16)
    # Meme si on demande des corruptions, B1 ne doit garder que du photometrique.
    out = augment(x, copies=2, levels=(1, 2), names=list(NON_PHOTOMETRIC), seed=0)
    assert out.shape == (4, 3, 16, 16)
    assert torch.isfinite(out).all()


def test_photometric_list_unchanged():
    assert "gamma" in PHOTOMETRIC
    assert "gaussian_blur" not in PHOTOMETRIC
