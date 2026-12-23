"""Pydantic schemas for FastAPI request/response validation."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class VideoUploadResponse(BaseModel):
    video_id: str
    filename: str
    duration: float
    fps: float
    width: int
    height: int
    total_frames: int
    codec: str | None = None
    file_size_bytes: int
    stream_url: str


class PredictRequest(BaseModel):
    video_id: str
    query: str = Field(..., min_length=2, max_length=500)
    model_key: str = "baseline"
    sampling_mode: str = Field(default="fixed", pattern="^(fixed|dynamic)$")
    fps: float = Field(default=1.0, gt=0.1, le=4.0)
    gt_start: float | None = Field(default=None, ge=0.0)
    gt_end: float | None = Field(default=None, ge=0.0)


class PredictCreateResponse(BaseModel):
    task_id: str
    status: str
    video_id: str
    model_key: str


class TaskResultResponse(BaseModel):
    task_id: str
    video_id: str
    filename: str | None = None
    duration: float | None = None
    stream_url: str | None = None
    query: str
    model_key: str
    sampling_mode: str
    fps: float
    status: str
    pred_start: float | None = None
    pred_end: float | None = None
    gt_start: float | None = None
    gt_end: float | None = None
    tiou: float | None = None
    json_valid: bool | None = None
    time_valid: bool | None = None
    error_type: str | None = None
    raw_output: str | None = None
    sampled_timestamps: list[float] | None = None
    coarse_proposal: list[float] | None = None
    num_frames: int | None = None
    latency_sec: float | None = None
    peak_vram_mb: float | None = None
    error_message: str | None = None
    created_at: datetime | None = None
    finished_at: datetime | None = None


class ModelInfo(BaseModel):
    key: str
    label: str
    kind: str  # baseline | sft | grpo
    adapter_path: str | None = None
    available: bool = True
    loaded: bool = False


class HealthResponse(BaseModel):
    status: str
    loaded_model: str | None = None
    database: str
    system: dict[str, Any]
