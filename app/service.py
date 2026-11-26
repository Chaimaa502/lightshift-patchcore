"""Service metier de l'API : chargement d'artefact, calibration, prediction."""

from __future__ import annotations

import base64
import io
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lightshift.data import images_from_bytes, imagenet_normalize
from lightshift.pipeline import LightShiftDetector


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _map_to_png(amap: np.ndarray) -> str:
    """Carte d'anomalie -> PNG colore en base64 (pour l'UI)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    amap = np.asarray(amap, dtype=np.float32)
    lo, hi = float(amap.min()), float(amap.max())
    norm = (amap - lo) / (hi - lo + 1e-8)
    colored = (plt.get_cmap("turbo")(norm)[..., :3] * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(colored).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _image_to_png(image: torch.Tensor) -> str:
    array = (image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class ModelService:
    """Etat mutable : un artefact charge + une calibration cible eventuelle."""

    def __init__(self, artifact_dir: str | Path | None = None, device: str = "auto"):
        self.device = device
        self.detector: LightShiftDetector | None = None
        self.metadata: dict = {}
        self.calibration: dict | None = None
        self.artifact_dir: Path | None = None
        self.history: list[dict] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Chargement
    # ------------------------------------------------------------------
    def load(self, artifact_dir: str | Path, pretrained: bool = True) -> dict:
        artifact_dir = Path(artifact_dir)
        metadata_path = artifact_dir / "metadata.json"
        if not (artifact_dir / "detector.pt").exists():
            raise FileNotFoundError(f"Artefact introuvable : {artifact_dir / 'detector.pt'}")

        detector = LightShiftDetector.load(
            artifact_dir, device=self.device, pretrained=pretrained
        )
        self.detector = detector
        self.artifact_dir = artifact_dir
        self.metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else detector.metadata
        )
        self.calibration = detector.calibration.to_dict() if detector.calibration else None
        return self.info()

    @property
    def ready(self) -> bool:
        return self.detector is not None

    def require(self) -> LightShiftDetector:
        if self.detector is None:
            raise RuntimeError(
                "Aucun modele charge. Construire un artefact avec "
                "`python scripts/build_artifact.py --category bottle` puis definir "
                "LIGHTSHIFT_ARTIFACT."
            )
        return self.detector

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def calibrate(
        self,
        images: torch.Tensor,
        alpha: float = 0.05,
        mode: str = "adabn",
        n_align: int = 10,
        n_cal: int = 20,
        allow_overlap: bool = False,
    ) -> dict:
        detector = self.require()
        n = len(images)
        if n == 0:
            raise ValueError("Aucune image de calibration recue")

        if mode == "instance":
            n_align = 0
        if n_cal <= 0:
            raise ValueError("n_cal doit etre > 0")

        if n_align + n_cal > n:
            if not allow_overlap:
                raise ValueError(
                    f"{n} images recues, il en faut {n_align + n_cal} "
                    f"(n_align={n_align} + n_cal={n_cal}). "
                    "Envoyer plus d'images ou reduire n_align / n_cal."
                )
            # Chevauchement explicite : on prend les premiers pour chaque role.
            align_images = images[:n_align] if n_align else images[:0]
            calib_images = images[:n_cal]
            disjoint = False
        else:
            align_images = images[:n_align] if n_align else images[:0]
            calib_images = images[n_align : n_align + n_cal]
            disjoint = True

        with self._lock:
            cal = detector.calibrate(
                align_images,
                calib_images,
                alpha=alpha,
                mode=mode,
                disjoint=disjoint,
                source_threshold=detector.source_threshold,
            )
            self.calibration = cal.to_dict()
        return self.calibration

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(
        self,
        image: torch.Tensor,
        use_alignment: bool = True,
        use_conformal: bool = True,
        return_map: bool = True,
    ) -> dict:
        detector = self.require()
        with self._lock:
            proposed = detector.predict(
                image,
                use_alignment=use_alignment,
                use_conformal=use_conformal,
                return_maps=return_map,
            )
            vanilla = detector.predict(
                image,
                use_alignment=False,
                use_conformal=False,
                return_maps=False,
            )

        score = float(proposed.scores[0])
        result = {
            "score": score,
            "threshold": float(proposed.threshold),
            "is_anomaly": bool(proposed.is_anomaly[0]),
            "mode": proposed.mode,
            "latency_ms": float(proposed.latency_ms),
            "calibrated": bool(self.calibration is not None and use_conformal),
            "vanilla": {
                "score": float(vanilla.scores[0]),
                "threshold": float(vanilla.threshold),
                "is_anomaly": bool(vanilla.is_anomaly[0]),
                "latency_ms": float(vanilla.latency_ms),
            },
            "proposed": {
                "score": score,
                "threshold": float(proposed.threshold),
                "is_anomaly": bool(proposed.is_anomaly[0]),
                "latency_ms": float(proposed.latency_ms),
            },
            "drift": detector.drift(image),
        }
        if return_map and proposed.maps is not None:
            result["anomaly_map_png"] = _map_to_png(proposed.maps[0])
            result["image_png"] = _image_to_png(image[0])

        with self._lock:
            self.history.append(
                {
                    "timestamp": _now(),
                    "score": score,
                    "threshold": float(proposed.threshold),
                    "is_anomaly": bool(proposed.is_anomaly[0]),
                    "mode": proposed.mode,
                    "latency_ms": float(proposed.latency_ms),
                }
            )
            self.history = self.history[-500:]
        return result

    def predict_batch(
        self,
        images: torch.Tensor,
        use_alignment: bool = True,
        use_conformal: bool = True,
        return_map: bool = False,
    ) -> dict:
        results = []
        for i in range(len(images)):
            results.append(
                self.predict(
                    images[i : i + 1],
                    use_alignment=use_alignment,
                    use_conformal=use_conformal,
                    return_map=return_map,
                )
            )
        scores = [r["score"] for r in results]
        flags = [r["is_anomaly"] for r in results]
        return {
            "n": len(results),
            "n_anomalies": int(sum(flags)),
            "scores": scores,
            "is_anomaly": flags,
            "results": results,
        }

    # ------------------------------------------------------------------
    # Metadonnees / suivi
    # ------------------------------------------------------------------
    def info(self) -> dict:
        detector = self.detector
        return {
            "ready": self.ready,
            "artifact_dir": str(self.artifact_dir) if self.artifact_dir else None,
            "metadata": self.metadata,
            "model": detector.info() if detector else None,
            "calibration": self.calibration,
            "history_size": len(self.history),
            "device": self.device,
        }

    def metrics(self, results_dir: str | Path | None = None) -> dict:
        results_dir = Path(results_dir) if results_dir else Path("results")
        payload = {"history": self._history_summary()}
        for name in ["phase2_pilot.json", "phase3_summary.json", "n_sweep.json", "latency.json"]:
            path = results_dir / name
            if path.exists():
                try:
                    payload[name.replace(".json", "")] = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return payload

    def _history_summary(self) -> dict:
        if not self.history:
            return {"n": 0}
        scores = np.array([h["score"] for h in self.history], dtype=float)
        thresholds = np.array([h["threshold"] for h in self.history], dtype=float)
        return {
            "n": len(self.history),
            "score_mean": float(scores.mean()),
            "score_std": float(scores.std()),
            "score_min": float(scores.min()),
            "score_max": float(scores.max()),
            "threshold_mean": float(thresholds.mean()),
            "anomaly_rate": float(np.mean([h["is_anomaly"] for h in self.history])),
            "latency_p50_ms": float(np.percentile([h["latency_ms"] for h in self.history], 50)),
            "latency_p95_ms": float(np.percentile([h["latency_ms"] for h in self.history], 95)),
        }

    def reset(self) -> dict:
        with self._lock:
            self.calibration = None
            self.history = []
            if self.detector is not None:
                self.detector.aligner = None
                self.detector.calibration = None
        return {"ok": True, "calibration": None, "history_size": 0}

    # ------------------------------------------------------------------
    # Echantillons de demo
    # ------------------------------------------------------------------
    def samples(self) -> list[dict]:
        if self.artifact_dir is None:
            return []
        sample_dir = self.artifact_dir / "samples"
        if not sample_dir.is_dir():
            return []
        return [
            {"name": p.name, "url": f"/samples/{p.name}", "size": p.stat().st_size}
            for p in sorted(sample_dir.iterdir())
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]

    def sample_path(self, name: str) -> Path | None:
        if self.artifact_dir is None:
            return None
        path = (self.artifact_dir / "samples" / name).resolve()
        root = (self.artifact_dir / "samples").resolve()
        if root not in path.parents or not path.exists():
            return None
        return path


def images_from_uploads(items: list[bytes], size: int, resize: int) -> torch.Tensor:
    return images_from_bytes(items, size=size, resize=resize)
