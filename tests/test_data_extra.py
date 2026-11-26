import numpy as np
import pytest

from lightshift.data import split_calibration_pool


def test_split_calibration_pool_disjoint():
    pool = list(range(100))
    align, calib, disjoint = split_calibration_pool(pool, 20, 50, seed=0)
    assert len(align) == 20
    assert len(calib) == 50
    assert disjoint
    assert set(align).isdisjoint(calib)


def test_split_calibration_pool_zero_align():
    align, calib, disjoint = split_calibration_pool(list(range(10)), 0, 5, seed=0)
    assert align == []
    assert len(calib) == 5
    assert disjoint


def test_split_calibration_pool_raises_when_too_small():
    with pytest.raises(ValueError):
        split_calibration_pool(list(range(10)), 20, 50, seed=0)


def test_split_calibration_pool_overlap_allowed():
    align, calib, disjoint = split_calibration_pool(
        list(range(10)), 20, 50, seed=0, allow_overlap=True
    )
    assert len(align) == 10
    assert len(calib) == 10
    assert not disjoint


def test_stratified_indices_keep_all_classes():
    from lightshift.data import _stratified_indices

    labels = [0] * 90 + [1] * 5 + [2] * 5
    idx = _stratified_indices(labels, max_n=20, seed=0)
    chosen = np.asarray(labels)[idx]
    assert len(idx) == 20
    assert set(np.unique(chosen)) == {0, 1, 2}
