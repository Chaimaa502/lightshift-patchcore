import numpy as np
from PIL import Image

from lightshift.data import load_images, load_masks, split_category


def _make_toy_mvtec(root):
    rng = np.random.default_rng(0)
    cat = root / "toy"
    for i in range(10):
        path = cat / "train" / "good"
        path.mkdir(parents=True, exist_ok=True)
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(
            path / f"{i:03d}.png"
        )
    for i in range(4):
        path = cat / "test" / "good"
        path.mkdir(parents=True, exist_ok=True)
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(
            path / f"{i:03d}.png"
        )
    for i in range(4):
        path = cat / "test" / "scratch"
        path.mkdir(parents=True, exist_ok=True)
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(
            path / f"{i:03d}.png"
        )
        mask_dir = cat / "ground_truth" / "scratch"
        mask_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(
            mask_dir / f"{i:03d}_mask.png"
        )
    return cat


def test_split_is_disjoint(tmp_path):
    _make_toy_mvtec(tmp_path)
    d = split_category(tmp_path, "toy", holdout_frac=0.2, holdout_max=50, seed=0)

    train, cal, test = set(d["train"]), set(d["cal"]), set(d["test"])
    assert train and cal and test
    assert train.isdisjoint(cal)
    assert train.isdisjoint(test)
    assert cal.isdisjoint(test)
    assert d["labels"].sum() == 4
    assert len(d["labels"]) == 8


def test_load_images_and_masks(tmp_path):
    _make_toy_mvtec(tmp_path)
    d = split_category(tmp_path, "toy", holdout_frac=0.2, holdout_max=50, seed=0)

    images = load_images(d["test"], size=32, resize=40)
    masks = load_masks(d["masks"], size=32, resize=40)

    assert images.shape == (8, 3, 32, 32)
    assert images.min() >= 0 and images.max() <= 1
    assert masks.shape == (8, 32, 32)
    assert masks.dtype == bool
    assert masks[d["labels"] == 1].all()
