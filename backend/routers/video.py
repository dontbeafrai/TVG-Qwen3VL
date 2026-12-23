"""Video upload, validation, and byte-range streaming endpoints."""

from __future__ import annotations

import mimetypes
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from backend.core.config import ALLOWED_VIDEO_EXTENSIONS, MAX_UPLOAD_SIZE_MB, UPLOAD_DIR
from backend.database.models import VideoRecord
from backend.database.session import get_db
from backend.schemas.tvg import VideoUploadResponse
from src.data.video_loader import get_video_metadata

router = APIRouter(prefix="/api/video", tags=["video"])


@router.post("/upload", response_model=VideoUploadResponse)
async def upload_video(file: UploadFile = File(...), db: Session = Depends(get_db)) -> VideoUploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    video_id = uuid.uuid4().hex[:12]
    safe_name = f"{video_id}{suffix}"
    dst = UPLOAD_DIR / safe_name

    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    written = 0
    try:
        with dst.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit.")
                out.write(chunk)
    except HTTPException:
        if dst.exists():
            dst.unlink()
        raise

    meta = get_video_metadata(dst)
    if not meta.is_valid:
        dst.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted video file: {meta.error}")

    rec = VideoRecord(
        id=video_id,
        filename=Path(file.filename).name,
        stored_path=str(dst.resolve()),
        duration=meta.duration,
        fps=meta.fps,
        width=meta.width,
        height=meta.height,
        total_frames=meta.total_frames,
        file_size_bytes=meta.file_size_bytes,
        codec=meta.codec,
    )
    db.add(rec)
    db.commit()

    return VideoUploadResponse(
        video_id=video_id,
        filename=rec.filename,
        duration=rec.duration,
        fps=rec.fps,
        width=rec.width,
        height=rec.height,
        total_frames=rec.total_frames,
        codec=rec.codec,
        file_size_bytes=rec.file_size_bytes,
        stream_url=f"/api/video/{video_id}/stream",
    )


@router.get("/{video_id}/stream")
def stream_video(video_id: str, request: Request, db: Session = Depends(get_db)):
    rec = db.get(VideoRecord, video_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    path = Path(rec.stored_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video file missing on disk.")

    file_size = path.stat().st_size
    content_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type=content_type)

    try:
        units, rng = range_header.split("=", 1)
        if units.strip() != "bytes":
            raise ValueError
        start_str, end_str = rng.split("-", 1)
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else file_size - 1
        start = max(0, min(start, file_size - 1))
        end = max(start, min(end, file_size - 1))
    except ValueError:
        return FileResponse(path, media_type=content_type)

    chunk_len = end - start + 1

    def iter_file():
        with path.open("rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                data = f.read(min(remaining, 1024 * 512))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(iter_file(), status_code=206, headers=headers, media_type=content_type)
