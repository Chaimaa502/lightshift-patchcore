"""Schemas Pydantic de l'API (documentation /validation des reponses)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    ready: bool
    version: str
    device: str
    category: str | None = None
    calibration_active: bool = False


class ModelInfoResponse(BaseModel):
    ready: bool
    artifact_dir: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    model: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None
    history_size: int = 0
    device: str = "cpu"


class CalibrationResponse(BaseModel):
    threshold: float
    alpha: float
    n: int
    k: int
    guarantee: bool
    n_min: int
    n_align: int
    mode: str
    disjoint: bool
    source_threshold: float
    seconds: float


class ScoreBlock(BaseModel):
    score: float
    threshold: float
    is_anomaly: bool
    latency_ms: float


class PredictionResponse(BaseModel):
    score: float
    threshold: float
    is_anomaly: bool
    mode: str
    latency_ms: float
    calibrated: bool
    vanilla: ScoreBlock
    proposed: ScoreBlock
    drift: dict[str, float] = Field(default_factory=dict)
    anomaly_map_png: str | None = None
    image_png: str | None = None


class BatchPredictionResponse(BaseModel):
    n: int
    n_anomalies: int
    scores: list[float]
    is_anomaly: list[bool]
    results: list[PredictionResponse]


class MetricsResponse(BaseModel):
    history: dict[str, Any] = Field(default_factory=dict)
    phase2_pilot: dict[str, Any] | None = None
    phase3_summary: dict[str, Any] | None = None
    n_sweep: dict[str, Any] | None = None
    latency: dict[str, Any] | None = None
