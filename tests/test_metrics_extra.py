import numpy as np

from lightshift.metrics import (
    au_pro,
    bootstrap_ci_paired,
    bootstrap_image_metric,
    mean_ci,
    paired_wilcoxon,
    pixel_auroc,
    pro_curve,
    threshold_at_fpr,
)


def test_au_pro_perfect_map():
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:8, 4:8] = True
    amap = mask.astype(float)
    assert au_pro([amap], [mask], fpr_limit=0.3) > 0.99


def test_pro_curve_shape():
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:4, 2:4] = True
    amap = np.random.default_rng(0).random((8, 8))
    fprs, pros = pro_curve([amap], [mask])
    assert fprs[0] == 0 and pros[0] == 0
    assert fprs[-1] == 1 and pros[-1] == 1
    assert np.all(np.diff(fprs) >= 0)


def test_threshold_at_fpr():
    scores = np.arange(100)
    assert threshold_at_fpr(scores, 0.10) == 89


def test_pixel_auroc_per_image():
    maps = np.array([[[0.0, 0.0], [0.9, 0.8]], [[0.1, 0.2], [0.3, 0.4]]])
    masks = np.array([[[False, False], [True, True]], [[False, False], [False, False]]])
    assert pixel_auroc(maps, masks, per_image=True) == 1.0


def test_bootstrap_image_metric_ci():
    rng = np.random.default_rng(0)
    scores = np.r_[rng.normal(0, 1, 30), rng.normal(2, 1, 30)]
    labels = np.r_[np.zeros(30), np.ones(30)]
    lo, hi = bootstrap_image_metric(scores, labels, 0.5, metric="auroc", n_boot=200)
    assert lo <= hi
    assert 0.5 <= lo <= 1.0


def test_paired_bootstrap_and_wilcoxon():
    a = np.linspace(0.6, 0.9, 20)
    b = a - 0.1
    diff, lo, hi = bootstrap_ci_paired(a, b, n_boot=200)
    assert abs(diff - 0.1) < 1e-9
    assert lo > 0
    test = paired_wilcoxon(a, b)
    assert test["p_value"] < 0.01


def test_mean_ci_ignores_nan():
    result = mean_ci([1.0, 2.0, np.nan, 3.0], n_boot=100)
    assert result["mean"] == 2.0
    assert result["n"] == 3
