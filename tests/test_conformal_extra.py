import numpy as np

from lightshift.conformal import (
    calibrate,
    conformal_pvalue,
    conformal_threshold,
    coverage_simulation,
    has_guarantee,
    n_min,
)


def test_calibrate_metadata():
    info = calibrate(np.arange(19), alpha=0.1)
    assert info["threshold"] == 17
    assert info["n"] == 19
    assert info["k"] == 18
    assert info["guarantee"] is True
    assert info["n_min"] == n_min(0.1)


def test_pvalue_extremes():
    cal = np.array([1.0, 2.0, 3.0])
    assert conformal_pvalue(cal, 4.0) == 0.25
    assert conformal_pvalue(cal, 0.0) == 1.0


def test_coverage_simulation():
    result = coverage_simulation(n=19, alpha=0.1, trials=300, test_size=500, seed=0)
    assert result["fpr_mean"] <= 0.12
    assert result["guarantee"] is True


def test_small_n_has_no_guarantee():
    assert has_guarantee(5, 0.05) is False
    assert conformal_threshold([1, 2, 3], 0.05) == 3
