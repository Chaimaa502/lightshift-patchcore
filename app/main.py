"""API FastAPI : /health, /model/info, /calibrate, /predict, /metrics, /demo.

Lancer :
    uvicorn app.main:app --reload --port 8000

Variables d'environnement :
    LIGHTSHIFT_ARTIFACT  dossier de l'artefact (defaut: artifacts/<categorie>)
    LIGHTSHIFT_DEVICE    auto | cpu | cuda
    LIGHTSHIFT_RESULTS   dossier des resultats (defaut: results)
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    BatchPredictionResponse,
    CalibrationResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from app.service import ModelService
from lightshift import __version__
from lightshift.config import resolve_device
from lightshift.data import images_from_bytes

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DEFAULT_ARTIFACT = Path("artifacts") / "bottle"


def _load_default_artifact(service: ModelService) -> None:
    candidate = os.getenv("LIGHTSHIFT_ARTIFACT")
    path = Path(candidate) if candidate else DEFAULT_ARTIFACT
    if path.exists() and (path / "detector.pt").exists():
        try:
            service.load(path)
        except Exception as exc:  # pragma: no cover - depend de l'artefact
            print(f"[api] artefact non charge ({path}) : {exc}")


def create_app(service: ModelService | None = None) -> FastAPI:
    app = FastAPI(
        title="LightShift-PatchCore",
        version=__version__,
        description=(
            "Detection d'anomalies industrielles robuste aux changements d'eclairage. "
            "PatchCore + alignement de statistiques (B2) + seuil conforme (B3)."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if service is None:
        service = ModelService(device=resolve_device(os.getenv("LIGHTSHIFT_DEVICE", "auto")))
        _load_default_artifact(service)

    app.state.service = service
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def svc() -> ModelService:
        return app.state.service

    def require() -> ModelService:
        s = svc()
        if not getattr(s, "ready", False):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Aucun modele charge. Construire un artefact : "
                    "python scripts/build_artifact.py --category bottle"
                ),
            )
        return s

    # ------------------------------------------------------------------
    # Sante / info
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    def health():
        s = svc()
        metadata = getattr(s, "metadata", {}) or {}
        return HealthResponse(
            status="ok",
            ready=bool(getattr(s, "ready", False)),
            version=__version__,
            device=str(getattr(s, "device", "cpu")),
            category=metadata.get("category"),
            calibration_active=getattr(s, "calibration", None) is not None,
        )

    @app.get("/model/info", response_model=ModelInfoResponse)
    def model_info():
        return ModelInfoResponse(**svc().info())

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics():
        return MetricsResponse(
            **svc().metrics(results_dir=os.getenv("LIGHTSHIFT_RESULTS", "results"))
        )

    @app.get("/history")
    def history():
        return {"history": getattr(svc(), "history", [])[-200:]}

    # ------------------------------------------------------------------
    # Calibration B2 + B3
    # ------------------------------------------------------------------
    @app.post("/calibrate", response_model=CalibrationResponse)
    async def calibrate(
        files: list[UploadFile] = File(..., description="n images normales du nouvel eclairage"),
        alpha: float = Form(0.05),
        mode: str = Form("adabn"),
        n_align: int = Form(10),
        n_cal: int = Form(20),
        allow_overlap: bool = Form(False),
    ):
        s = require()
        if not 0 < alpha < 1:
            raise HTTPException(status_code=400, detail="alpha doit etre dans (0, 1)")
        if mode not in ("adabn", "instance", "coral", "identity"):
            raise HTTPException(status_code=400, detail="mode doit etre adabn|instance|coral|identity")

        metadata = getattr(s, "metadata", {}) or {}
        size = int(metadata.get("image_size", 224))
        resize = int(metadata.get("resize", 256))
        payloads = [await f.read() for f in files]
        try:
            images = images_from_bytes(payloads, size=size, resize=resize)
            result = s.calibrate(
                images,
                alpha=alpha,
                mode=mode,
                n_align=n_align,
                n_cal=n_cal,
                allow_overlap=allow_overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return CalibrationResponse(**result)

    @app.post("/reset")
    def reset():
        return svc().reset()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    @app.post("/predict", response_model=PredictionResponse)
    async def predict(
        file: UploadFile = File(...),
        use_alignment: bool = Form(True),
        use_conformal: bool = Form(True),
        return_map: bool = Form(True),
    ):
        s = require()
        metadata = getattr(s, "metadata", {}) or {}
        size = int(metadata.get("image_size", 224))
        resize = int(metadata.get("resize", 256))
        payload = await file.read()
        try:
            image = images_from_bytes([payload], size=size, resize=resize)
            return PredictionResponse(
                **s.predict(
                    image,
                    use_alignment=use_alignment,
                    use_conformal=use_conformal,
                    return_map=return_map,
                )
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/predict/batch", response_model=BatchPredictionResponse)
    async def predict_batch(
        files: list[UploadFile] = File(...),
        use_alignment: bool = Form(True),
        use_conformal: bool = Form(True),
        return_map: bool = Form(False),
    ):
        s = require()
        metadata = getattr(s, "metadata", {}) or {}
        size = int(metadata.get("image_size", 224))
        resize = int(metadata.get("resize", 256))
        payloads = [await f.read() for f in files]
        try:
            images = images_from_bytes(payloads, size=size, resize=resize)
            result = s.predict_batch(
                images,
                use_alignment=use_alignment,
                use_conformal=use_conformal,
                return_map=return_map,
            )
            return BatchPredictionResponse(**result)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Echantillons + demo
    # ------------------------------------------------------------------
    @app.get("/samples")
    def samples():
        return {"samples": svc().samples()}

    @app.get("/samples/{name}")
    def sample(name: str):
        path = svc().sample_path(name)
        if path is None:
            raise HTTPException(status_code=404, detail="Echantillon introuvable")
        return FileResponse(path)

    @app.get("/")
    @app.get("/demo")
    def demo():
        index = STATIC_DIR / "index.html"
        if not index.exists():
            return {"message": "UI absente. Voir /docs pour l'API."}
        return FileResponse(index)

    return app


app = create_app()
