import torch

from lightshift.shifts import PARAMS, apply_shift, augment, condition_list


def test_identity_at_level_zero():
    x = torch.rand(2, 3, 32, 32)
    assert torch.equal(apply_shift(x, "gamma", 0), x)
    assert torch.equal(apply_shift(x, "none", 3), x)


def test_shapes_and_range():
    x = torch.rand(2, 3, 32, 32)
    for name in PARAMS:
        y = apply_shift(x, name, 4)
        assert y.shape == x.shape
        assert y.min() >= 0 and y.max() <= 1


def test_brightness_darkens():
    x = torch.rand(2, 3, 32, 32)
    assert apply_shift(x, "brightness", 4).mean() < x.mean()


def test_deterministic_augment():
    x = torch.rand(4, 3, 16, 16)
    a = augment(x, copies=2, levels=(1, 2), seed=7)
    b = augment(x, copies=2, levels=(1, 2), seed=7)
    assert a.shape == (8, 3, 16, 16)
    assert torch.equal(a, b)


def test_condition_list():
    conditions = condition_list(["gamma", "contrast"], [1, 2])
    assert conditions == [
        ("none", 0),
        ("gamma", 1),
        ("gamma", 2),
        ("contrast", 1),
        ("contrast", 2),
    ]
