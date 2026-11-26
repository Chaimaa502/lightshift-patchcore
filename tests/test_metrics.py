import numpy as np

from lightshift.metrics import bootstrap_ci, image_metrics, oracle_f1, pixel_auroc, ranking_metrics


def test_perfect_separation():
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1])
    metrics = image_metrics(scores, labels, threshold=0.5)
    assert metrics["auroc"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["fpr"] == 0.0
    assert metrics["ap"] == 1.0


def test_oracle_is_upper_bound():
    scores = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1, 1])
    assert oracle_f1(scores, labels) >= image_metrics(scores, labels, 0.5)["f1"]


def test_ranking_ignores_threshold():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert ranking_metrics(scores, labels)["auroc"] == 1.0


def test_pixel_auroc():
    maps = np.array([[[0.0, 0.0], [0.9, 0.8]]])
    masks = np.array([[[False, False], [True, True]]])
    assert pixel_auroc(maps, masks) == 1.0


def test_bootstrap_ci():
    values = np.arange(100)
    low, high = bootstrap_ci(values, n_boot=200, seed=0)
    assert low < np.mean(values) < high
