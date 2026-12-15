"""Pydantic request and response schemas for the HarpyAI FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    model_name: str
    capturing: bool


class InterfaceInfo(BaseModel):
    name: str
    description: str
    ip: str


class ModelInfoResponse(BaseModel):
    model_name: str
    num_features: int
    classes: list[str]
    bot_threshold: float
    anomaly_audit: bool
    experimental_notice: str = (
        "Live predictions are experimental; cross-dataset generalization remains unresolved."
    )


class ModelSelectRequest(BaseModel):
    model: Literal["improved", "baseline"]


class CaptureStartRequest(BaseModel):
    interface: str = Field(..., min_length=1, description="Authorized network interface name")
    duration_s: float | None = Field(default=None, gt=0, le=86400)
    batch_size: int = Field(default=32, ge=1, le=1024)
    max_queue_size: int = Field(default=10_000, ge=100, le=200_000)
    log_benign: bool = Field(default=False)


class CaptureStatusResponse(BaseModel):
    running: bool
    interface: str | None
    model_name: str
    started_at_utc: str | None
    last_error: str | None


class SingleFlowRequest(BaseModel):
    flow: dict[str, float | int]


class PredictionResponse(BaseModel):
    is_attack: bool
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    validation: dict[str, int]


class CSVPredictionSummary(BaseModel):
    model_name: str
    validation_stats: dict[str, int]
    elapsed_ms: float
    label_counts: dict[str, int]
    sample_predictions: list[dict[str, Any]]
