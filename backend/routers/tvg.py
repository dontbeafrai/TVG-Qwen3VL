"""Temporal video grounding prediction, task polling, and history endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.database.models import InferenceTask, VideoRecord
from backend.database.session import get_db
from backend.schemas.tvg import PredictCreateResponse, PredictRequest, TaskResultResponse
from backend.services.model_registry import registry
from backend.services.task_runner import submit_inference_task

router = APIRouter(prefix="/api/tvg", tags=["tvg"])


def _task_to_response(task: InferenceTask) -> TaskResultResponse:
    video = task.video
    return TaskResultResponse(
        task_id=task.id,
        video_id=task.video_id,
        filename=video.filename if video else None,
        duration=video.duration if video else None,
        stream_url=f"/api/video/{task.video_id}/stream",
        query=task.query,
        model_key=task.model_key,
        sampling_mode=task.sampling_mode,
        fps=task.fps,
        status=task.status,
        pred_start=task.pred_start,
        pred_end=task.pred_end,
        gt_start=task.gt_start,
        gt_end=task.gt_end,
        tiou=task.tiou,
        json_valid=bool(task.json_valid) if task.json_valid is not None else None,
        time_valid=bool(task.time_valid) if task.time_valid is not None else None,
        error_type=task.error_type,
        raw_output=task.raw_output,
        sampled_timestamps=task.sampled_timestamps,
        coarse_proposal=task.coarse_proposal,
        num_frames=task.num_frames,
        latency_sec=task.latency_sec,
        peak_vram_mb=task.peak_vram_mb,
        error_message=task.error_message,
        created_at=task.created_at,
        finished_at=task.finished_at,
    )


@router.post("/predict", response_model=PredictCreateResponse)
def create_prediction(req: PredictRequest, db: Session = Depends(get_db)) -> PredictCreateResponse:
    video = db.get(VideoRecord, req.video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Video '{req.video_id}' not found.")

    catalog = {m["key"]: m for m in registry.list_models()}
    if req.model_key not in catalog or not catalog[req.model_key]["available"]:
        raise HTTPException(status_code=400, detail=f"Unavailable model_key '{req.model_key}'.")

    if (req.gt_start is None) != (req.gt_end is None):
        raise HTTPException(status_code=400, detail="Provide both gt_start and gt_end, or neither.")
    if req.gt_start is not None and req.gt_end is not None and req.gt_end <= req.gt_start:
        raise HTTPException(status_code=400, detail="gt_end must be greater than gt_start.")

    task_id = uuid.uuid4().hex[:16]
    task = InferenceTask(
        id=task_id,
        video_id=req.video_id,
        query=req.query.strip(),
        model_key=req.model_key,
        sampling_mode=req.sampling_mode,
        fps=req.fps,
        gt_start=req.gt_start,
        gt_end=req.gt_end,
        status="pending",
    )
    db.add(task)
    db.commit()

    submit_inference_task(task_id)
    return PredictCreateResponse(
        task_id=task_id,
        status="pending",
        video_id=req.video_id,
        model_key=req.model_key,
    )


@router.get("/result/{task_id}", response_model=TaskResultResponse)
def get_prediction_result(task_id: str, db: Session = Depends(get_db)) -> TaskResultResponse:
    task = db.get(InferenceTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return _task_to_response(task)


@router.get("/history", response_model=list[TaskResultResponse])
def get_prediction_history(
    limit: int = Query(default=30, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[TaskResultResponse]:
    tasks = db.query(InferenceTask).order_by(desc(InferenceTask.created_at)).limit(limit).all()
    return [_task_to_response(t) for t in tasks]
