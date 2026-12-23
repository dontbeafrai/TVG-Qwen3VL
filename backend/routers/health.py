"""Health and model inventory endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.core.config import PROJECT_ROOT
from backend.database.session import get_db
from backend.schemas.tvg import HealthResponse, ModelInfo
from backend.services.model_registry import registry
from src.utils.device import get_system_resources

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = f"error: {exc}"
    sys_info = get_system_resources(PROJECT_ROOT).to_dict()
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        loaded_model=registry.get_loaded_key(),
        database=db_status,
        system=sys_info,
    )


@router.get("/models", response_model=list[ModelInfo])
def list_available_models() -> list[ModelInfo]:
    return [ModelInfo(**m) for m in registry.list_models()]
