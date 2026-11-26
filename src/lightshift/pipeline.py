"""Pipeline de haut niveau : banque -> B2 -> B3 -> decision.

`LightShiftDetector` est l'objet unique utilise par les scripts et par l'API.
Il encapsule :

  1. le modele PatchCore (banque memoire + statistiques source) ;
  2. l'alignement B2 (adabn / instance / coral) construit sur des normales
     cibles non annotees ;
  3. le seuil conforme B3 calibre sur d'autres normales cibles.

Regle de fuite : `fit` ne voit que `train`, `calibrate` ne voit que `cal`, et
`predict` ne voit que `test`. Aucun appel a `predict` ne doit etre fait pendant
la calibration.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .alignment import Aligner
from .conformal import calibrate as conformal_calibrate
from .patchcore import PatchCore, drift
from .shifts import augment


@dataclass
class Calibration:
    threshold: float
    alpha: float
    n: int
    k: int
    guarantee: bool
    n_min: int
    n_align: int
    mode: str
    disjoint: bool = True
    source_threshold: float = float("nan")
    seconds: float = float("nan")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Prediction:
    scores: np.ndarray
    threshold: float
    is_anomaly: np.ndarray
    maps: np.ndarray | None = None
    latency_ms: float = float("nan")
    mode: str = "vanilla"
    extra: dict = field(default_factory=dict)


class LightShiftDetector:
    """PatchCore + B2 + B3, pret pour l'evaluation et pour l'API."""

    def __init__(
        self,
        model: PatchCore | None = None,
        device: str | torch.device = "cpu",
        layers: tuple[str, ...] | list[str] = ("layer2", "layer3"),
        pretrained: bool = True,
        seed: int = 0,
        score_mode: str = "max",
    ):
        self.model = model or PatchCore(
            device=device,
            pretrained=pretrained,
            layers=layers,
            seed=seed,
            score_mode=score_mode,
        )
        self.aligner: Aligner | None = None
        self.calibration: Calibration | None = None
        self.source_threshold: float = float("nan")
        self.bank_size: int = int(getattr(self.model, "bank_size", 0))
        self.metadata: dict = {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def fit(
        self,
        train_images: torch.Tensor,
        ratio: float = 0.10,
        bank_size: int | None = None,
        batch_size: int = 16,
        b1: bool = False,
        b1_copies: int = 1,
        b1_levels: tuple[int, ...] | list[int] = (1, 2),
        b1_names: list[str] | None = None,
        seed: int | None = None,
    ) -> "LightShiftDetector":
        """Construit la banque. Si b1=True, ajoute des augmentations photometriques
        et garde la taille de banque du modele vanilla (budget egal)."""
        seed = self.model.seed if seed is None else seed
        vanilla = self.model.clone(seed=seed).fit(
            train_images, ratio=ratio, batch_size=batch_size
        )

        if not b1:
            self.model = vanilla
        else:
            augmented = torch.cat(
                [
                    train_images,
                    augment(
                        train_images,
                        copies=b1_copies,
                        levels=b1_levels,
                        names=b1_names,
                        seed=seed,
                    ),
                ]
            )
            self.model = self.model.clone(seed=seed).fit(
                augmented, bank_size=vanilla.bank_size, batch_size=batch_size
            )

        self.bank_size = self.model.bank_size
        return self

    def fit_both(
        self,
        train_images: torch.Tensor,
        ratio: float = 0.10,
        batch_size: int = 16,
        b1_copies: int = 1,
        b1_levels: tuple[int, ...] | list[int] = (1, 2),
        b1_names: list[str] | None = None,
        seed: int = 0,
    ) -> tuple[PatchCore, PatchCore]:
        """Retourne (vanilla, B1) avec exactement la meme taille de banque."""
        vanilla = self.model.clone(seed=seed).fit(
            train_images, ratio=ratio, batch_size=batch_size
        )

        augmented = torch.cat(
            [
                train_images,
                augment(
                    train_images,
                    copies=b1_copies,
                    levels=b1_levels,
                    names=b1_names,
                    seed=seed,
                ),
            ]
        )
        b1 = self.model.clone(seed=seed).fit(
            augmented, bank_size=vanilla.bank_size, batch_size=batch_size
        )
        return vanilla, b1

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def calibrate_source(self, cal_images: torch.Tensor, alpha: float = 0.05) -> float:
        """Seuil de reference (eclairage source), sans B2."""
        scores = self.model.score(cal_images)
        info = conformal_calibrate(scores, alpha)
        self.source_threshold = info["threshold"]
        return self.source_threshold

    def calibrate(
        self,
        align_images: torch.Tensor,
        calib_images: torch.Tensor,
        alpha: float = 0.05,
        mode: str = "adabn",
        disjoint: bool = True,
        source_threshold: float | None = None,
    ) -> Calibration:
        """Construit B2 sur `align_images`, puis B3 sur `calib_images`.

        Les deux lots doivent etre disjoints (verifie par l'appelant, qui a les
        chemins). `disjoint=False` doit etre documente dans le rapport.
        """
        start = time.perf_counter()
        if mode not in Aligner.MODES:
            raise ValueError(f"Mode B2 inconnu : {mode}")
        if len(calib_images) == 0:
            raise ValueError("calib_images est vide : B3 a besoin d'au moins 1 image")

        tgt = self.model.channel_stats(align_images) if mode in ("adabn", "coral") else None
        self.aligner = Aligner(mode, self.model.src, tgt)

        scores = self.model.score(calib_images, align=self.aligner)
        info = conformal_calibrate(scores, alpha)
        elapsed = time.perf_counter() - start

        self.calibration = Calibration(
            threshold=info["threshold"],
            alpha=info["alpha"],
            n=info["n"],
            k=info["k"],
            guarantee=info["guarantee"],
            n_min=info["n_min"],
            n_align=int(len(align_images)),
            mode=mode,
            disjoint=bool(disjoint),
            source_threshold=(
                self.source_threshold if source_threshold is None else source_threshold
            ),
            seconds=float(elapsed),
        )
        return self.calibration

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(
        self,
        images: torch.Tensor,
        use_alignment: bool = True,
        use_conformal: bool = True,
        return_maps: bool = False,
    ) -> Prediction:
        start = time.perf_counter()
        aligner = self.aligner if (use_alignment and self.aligner is not None) else None

        if use_conformal and self.calibration is not None:
            threshold = self.calibration.threshold
            mode = f"B2:{self.calibration.mode}+B3" if aligner is not None else "B3"
        else:
            threshold = self.source_threshold
            mode = f"B2:{self.aligner.mode}" if aligner is not None else "vanilla"

        if return_maps:
            scores, maps = self.model.score(images, align=aligner, return_maps=True)
        else:
            scores, maps = self.model.score(images, align=aligner), None

        elapsed = (time.perf_counter() - start) * 1000
        return Prediction(
            scores=np.asarray(scores, dtype=float),
            threshold=float(threshold),
            is_anomaly=np.asarray(scores, dtype=float) > float(threshold),
            maps=maps,
            latency_ms=float(elapsed),
            mode=mode,
        )

    def compare(
        self,
        images: torch.Tensor,
        return_maps: bool = False,
    ) -> dict:
        """Compare PatchCore vanilla (seuil source) et la methode proposee."""
        vanilla = self.predict(
            images, use_alignment=False, use_conformal=False, return_maps=return_maps
        )
        proposed = self.predict(
            images, use_alignment=True, use_conformal=True, return_maps=return_maps
        )
        return {"vanilla": vanilla, "proposed": proposed}

    def drift(self, images: torch.Tensor) -> dict:
        """Derive des statistiques de canal entre source et `images`."""
        tgt = self.model.channel_stats(images)
        return drift(self.model.src, tgt)

    # ------------------------------------------------------------------
    # Persistance
    # ------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(directory / "detector.pt")
        payload = {
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "source_threshold": self.source_threshold,
            "bank_size": self.bank_size,
            "metadata": self.metadata,
        }
        torch.save(payload, directory / "calibration.pt")
        return directory

    @classmethod
    def load(
        cls,
        directory: str | Path,
        device: str | torch.device = "cpu",
        pretrained: bool = True,
    ) -> "LightShiftDetector":
        directory = Path(directory)
        model = PatchCore.load(directory / "detector.pt", device=device, pretrained=pretrained)
        detector = cls(model=model)
        payload = torch.load(directory / "calibration.pt", map_location="cpu", weights_only=False)
        cal = payload.get("calibration")
        detector.calibration = Calibration(**cal) if cal else None
        detector.source_threshold = float(payload.get("source_threshold", float("nan")))
        detector.bank_size = int(payload.get("bank_size", model.bank_size))
        detector.metadata = payload.get("metadata", {}) or {}
        return detector

    def info(self) -> dict:
        return {
            **self.model.info(),
            "bank_size": self.bank_size,
            "source_threshold": self.source_threshold,
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "metadata": self.metadata,
        }
