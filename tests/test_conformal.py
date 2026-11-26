import numpy as np
import pytest

from lightshift.conformal import conformal_threshold, has_guarantee, n_min


def test_threshold_hand_example():
    # n = 19, k = ceil(20 * 0.9) = 18 -> 18e plus petit score = 18
    assert conformal_threshold(np.arange(1, 20), 0.1) == 18


def test_n_min():
    assert n_min(0.05) == 19
    assert n_min(0.1) == 9
    assert has_guarantee(18, 0.05) is False
    assert has_guarantee(19, 0.05) is True


def test_coverage_on_exchangeable_data():
    """FPR moyen <= alpha sur des donnees simulees echangeables."""
    rng = np.random.default_rng(0)
    alpha, n = 0.1, 20
    fprs = []
    for _ in range(1000):
        cal = rng.lognormal(size=n)
        new = rng.lognormal(size=2000)
        fprs.append((new > conformal_threshold(cal, alpha)).mean())
    fpr = float(np.mean(fprs))
    assert fpr <= alpha + 0.01, fpr


def test_invalid_alpha():
    with pytest.raises(ValueError):
        conformal_threshold([1, 2, 3], 0.0)
