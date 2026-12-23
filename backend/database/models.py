"""SQLAlchemy ORM models for uploaded videos and async TVG inference tasks."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class VideoRecord(Base):
    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(512), nullable=False)
    duration: Mapped[float] = mapped_column(Float, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    codec: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    tasks: Mapped[list["InferenceTask"]] = relationship(back_populates="video", cascade="all, delete-orphan")


class InferenceTask(Base):
    __tablename__ = "inference_tasks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), nullable=False, index=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    model_key: Mapped[str] = mapped_column(String(128), nullable=False)
    sampling_mode: Mapped[str] = mapped_column(String(32), default="fixed")
    fps: Mapped[float] = mapped_column(Float, default=1.0)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)  # pending|running|completed|failed

    pred_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    pred_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    gt_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    gt_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    tiou: Mapped[float | None] = mapped_column(Float, nullable=True)
    json_valid: Mapped[bool | None] = mapped_column(Integer, nullable=True)
    time_valid: Mapped[bool | None] = mapped_column(Integer, nullable=True)
    error_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_output: Mapped[str | None] = mapped_column(Text, nullable=True)
    sampled_timestamps: Mapped[list | None] = mapped_column(JSON, nullable=True)
    coarse_proposal: Mapped[list | None] = mapped_column(JSON, nullable=True)
    num_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_vram_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    video: Mapped["VideoRecord"] = relationship(back_populates="tasks")
