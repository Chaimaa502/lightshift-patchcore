"""LightShift-PatchCore.

Detection d'anomalies industrielles robuste aux changements d'eclairage :
alignement de statistiques de caracteristiques (B2) + seuil conforme (B3),
avec banque memoire invariante (B1) en option.

Exemple minimal :

    from lightshift.pipeline import LightShiftDetector
    detector = LightShiftDetector(device="cpu")
    detector.fit(train_images, ratio=0.10)
    detector.calibrate_source(cal_images, alpha=0.05)
    detector.calibrate(align_images, calib_images, alpha=0.05, mode="adabn")
    prediction = detector.predict(test_images)
"""

from .alignment import Aligner, RunningStats
from .conformal import calibrate, conformal_threshold, has_guarantee, n_min
from .patchcore import PatchCore
from .pipeline import Calibration, LightShiftDetector, Prediction

__version__ = "0.2.0"

__all__ = [
    "Aligner",
    "RunningStats",
    "PatchCore",
    "LightShiftDetector",
    "Calibration",
    "Prediction",
    "calibrate",
    "conformal_threshold",
    "has_guarantee",
    "n_min",
    "__version__",
]
