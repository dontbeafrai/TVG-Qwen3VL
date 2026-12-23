"""Experiment metrics & cross-model comparison endpoints (strictly real on-disk results)."""

from __future__ import annotations

from fastapi import APIRouter

from backend.services.experiment_service import compare_experiments, list_experiments

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.get("")
def get_experiments():
    return {"experiments": list_experiments()}


@router.get("/compare")
def get_experiments_comparison():
    return compare_experiments()
