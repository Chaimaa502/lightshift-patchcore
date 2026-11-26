import numpy as np
import torch

from lightshift.alignment import RunningStats
from lightshift.pipeline import LightShiftDetector


class FakeModel:
    """Modele factice : remplace WRN50 pour tester le pipeline sans GPU."""

    def __init__(self, channels: int = 4):
        self.channels = channels
        self.bank = torch.zeros(1, 1)
        self.device = torch.device("cpu")
        self.layers = ["layer2"]
        self.seed = 0
        self.score_mode = "max"
        self.pretrained = False
        self.src = {"layer2": self._stats(torch.randn(40, channels, 8, 8))}

    def _stats(self, maps):
        stats = RunningStats(maps.shape[1], "cpu")
        stats.update(maps)
        return stats

    def _maps(self, images):
        base = images.mean(dim=(1, 2, 3), keepdim=True)  # (N, 1, 1, 1)
        return torch.randn(len(images), self.channels, 8, 8) * 0.1 + base

    def channel_stats(self, images, batch_size=16):
        return {"layer2": self._stats(self._maps(images))}

    def score(self, images, align=None, batch_size=16, return_maps=False):
        maps = self._maps(images)
        if align is not None:
            maps = align({"layer2": maps})["layer2"]
        scores = maps.flatten(1).max(dim=1).values.numpy()
        if return_maps:
            return scores, maps[:, 0].numpy()
        return scores

    @property
    def bank_size(self):
        return 1

    def info(self):
        return {"layers": self.layers, "channels": {"layer2": self.channels}, "bank_size": 1}


def test_pipeline_calibrate_and_predict():
    torch.manual_seed(0)
    detector = LightShiftDetector(model=FakeModel())

    cal = torch.rand(30, 3, 16, 16)
    align, calib = cal[:10], cal[10:30]
    source = detector.calibrate_source(calib, alpha=0.1)
    assert np.isfinite(source)

    calibration = detector.calibrate(align, calib, alpha=0.1, mode="adabn")
    assert calibration.n == 20
    assert calibration.n_align == 10
    assert calibration.disjoint is True
    assert np.isfinite(calibration.threshold)

    prediction = detector.predict(torch.rand(5, 3, 16, 16), return_maps=True)
    assert prediction.scores.shape == (5,)
    assert prediction.maps.shape == (5, 8, 8)
    assert prediction.threshold == calibration.threshold
    assert prediction.is_anomaly.shape == (5,)

    comparison = detector.compare(torch.rand(2, 3, 16, 16))
    assert comparison["vanilla"].mode == "vanilla"
    assert "B2" in comparison["proposed"].mode

    drift = detector.drift(torch.rand(4, 3, 16, 16))
    assert "layer2" in drift

    info = detector.info()
    assert info["bank_size"] == 1
    assert info["calibration"]["mode"] == "adabn"


def test_pipeline_instance_needs_no_target():
    detector = LightShiftDetector(model=FakeModel())
    cal = torch.rand(20, 3, 16, 16)
    calibration = detector.calibrate(cal[:0], cal, alpha=0.1, mode="instance")
    assert calibration.n_align == 0
    assert calibration.mode == "instance"
