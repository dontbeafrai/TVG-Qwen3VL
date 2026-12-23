"""Robust video decoding, metadata extraction, corruption checks, and exact timestamp mapping.

Primary backend: PyAV (reads true container PTS * time_base per frame, handles VFR videos accurately).
Fallback backends: Decord (if installed), OpenCV (cv2).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}


@dataclass
class VideoMetadata:
    """Structured metadata for a single video file."""

    path: str
    exists: bool
    is_valid: bool
    duration: float
    fps: float
    width: int
    height: int
    total_frames: int
    backend: str
    codec: str | None = None
    file_size_bytes: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecodedFrames:
    """Container holding decoded RGB frames aligned with exact original timestamps (seconds)."""

    frames: list[Image.Image]
    timestamps: list[float]          # Real PTS timestamp in seconds for each frame
    frame_indices: list[int]         # Corresponding original frame index in source video
    metadata: VideoMetadata
    sampled_fps: float | None = None

    def __len__(self) -> int:
        return len(self.frames)

    def frame_index_to_time(self, sampled_idx: int) -> float:
        """Map sampled frame ordinal index back to exact source video timestamp (seconds)."""
        if sampled_idx < 0 or sampled_idx >= len(self.timestamps):
            raise IndexError(f"Sampled frame index {sampled_idx} out of range [0, {len(self.timestamps) - 1}]")
        return self.timestamps[sampled_idx]

    def time_to_nearest_frame(self, sec: float) -> tuple[int, float]:
        """Return (sampled_idx, actual_timestamp) closest to the given timestamp in seconds."""
        if not self.timestamps:
            raise ValueError("No frames available.")
        arr = np.asarray(self.timestamps, dtype=np.float64)
        idx = int(np.argmin(np.abs(arr - sec)))
        return idx, float(self.timestamps[idx])

    def to_qwen_video_metadata(self, time_base: int = 1000) -> dict[str, Any]:
        """Build Qwen3-VL `video_metadata` that encodes the TRUE decoded PTS timestamps.

        Qwen3VLProcessor (transformers 5.x) renders `<t seconds>` tokens via
        `t = frames_indices[i] / fps` (averaged per temporal patch of 2 frames).
        Using source `avg_fps` with source frame indices drifts on VFR videos, so we use a
        virtual millisecond clock: fps=1000 and frames_indices=round(pts*1000). The rendered
        timestamps then equal real PTS (to 1 ms) regardless of source frame rate.
        """
        indices = [int(round(t * time_base)) for t in self.timestamps]
        return {
            "total_num_frames": max(int(round(self.metadata.duration * time_base)) + 1, max(indices, default=0) + 1),
            "fps": float(time_base),
            "duration": float(self.metadata.duration),
            "frames_indices": indices,
        }

    def qwen_patch_timestamps(self, temporal_patch_size: int = 2) -> list[float]:
        """Timestamps exactly as Qwen3-VL renders them (mean of each temporal patch)."""
        ts = list(self.timestamps)
        if len(ts) % temporal_patch_size:
            ts.extend([ts[-1]] * (temporal_patch_size - len(ts) % temporal_patch_size))
        return [
            round(sum(ts[i:i + temporal_patch_size]) / temporal_patch_size, 3)
            for i in range(0, len(ts), temporal_patch_size)
        ]


def compute_video_fingerprint(video_path: str | Path) -> str:
    """Fast stable fingerprint based on resolved path, size, and mtime."""
    p = Path(video_path).resolve()
    stat = p.stat()
    raw = f"{p}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _detect_backend(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    for name in ("av", "decord", "cv2"):
        try:
            __import__(name)
            return name
        except ImportError:
            continue
    raise RuntimeError(
        "No video decoding backend available. Install at least one of: av (PyAV), opencv-python, or decord."
    )


def get_video_metadata(video_path: str | Path, backend: str = "auto") -> VideoMetadata:
    """Inspect a video file, detect corruption, and return exact metadata."""
    p = Path(video_path)
    if not p.exists():
        return VideoMetadata(
            path=str(p), exists=False, is_valid=False, duration=0.0, fps=0.0,
            width=0, height=0, total_frames=0, backend="none", error="File does not exist"
        )
    if p.stat().st_size == 0:
        return VideoMetadata(
            path=str(p), exists=True, is_valid=False, duration=0.0, fps=0.0,
            width=0, height=0, total_frames=0, backend="none", file_size_bytes=0, error="Empty file (0 bytes)"
        )

    chosen = _detect_backend(backend)
    file_size = p.stat().st_size

    if chosen == "av":
        return _metadata_av(p, file_size)
    if chosen == "decord":
        return _metadata_decord(p, file_size)
    if chosen == "cv2":
        return _metadata_cv2(p, file_size)
    raise ValueError(f"Unknown video backend: {chosen}")


def _metadata_av(p: Path, file_size: int) -> VideoMetadata:
    import av

    try:
        with av.open(str(p)) as container:
            if not container.streams.video:
                return VideoMetadata(
                    path=str(p), exists=True, is_valid=False, duration=0.0, fps=0.0,
                    width=0, height=0, total_frames=0, backend="av",
                    file_size_bytes=file_size, error="No video stream found"
                )
            stream = container.streams.video[0]
            width = int(stream.codec_context.width or 0)
            height = int(stream.codec_context.height or 0)
            codec = stream.codec_context.name

            fps = float(stream.average_rate) if stream.average_rate else 0.0
            if fps <= 0 and stream.base_rate:
                fps = float(stream.base_rate)

            duration = 0.0
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration / av.time_base)

            total_frames = int(stream.frames or 0)

            # Verify at least one frame decodes cleanly (corruption check)
            first_pts_sec = None
            decoded_count = 0
            last_pts_sec = 0.0
            for frame in container.decode(video=0):
                if frame.pts is not None and stream.time_base is not None:
                    t = float(frame.pts * stream.time_base)
                    if first_pts_sec is None:
                        first_pts_sec = t
                    last_pts_sec = t
                decoded_count += 1
                if total_frames > 0 and duration > 0 and fps > 0 and decoded_count >= 1:
                    break

            if decoded_count == 0:
                return VideoMetadata(
                    path=str(p), exists=True, is_valid=False, duration=0.0, fps=fps,
                    width=width, height=height, total_frames=0, backend="av", codec=codec,
                    file_size_bytes=file_size, error="Unable to decode any video frame"
                )

            # If container header lacked frame count or duration, infer from full scan
            if total_frames <= 0 and decoded_count > 1:
                total_frames = decoded_count
            if duration <= 0 and last_pts_sec > 0:
                duration = last_pts_sec + (1.0 / fps if fps > 0 else 0.0)
            if fps <= 0 and duration > 0 and total_frames > 0:
                fps = total_frames / duration
            if total_frames <= 0 and duration > 0 and fps > 0:
                total_frames = int(round(duration * fps))

            is_valid = bool(width > 0 and height > 0 and duration > 0 and total_frames > 0)
            return VideoMetadata(
                path=str(p), exists=True, is_valid=is_valid,
                duration=round(duration, 4), fps=round(fps, 4),
                width=width, height=height, total_frames=total_frames,
                backend="av", codec=codec, file_size_bytes=file_size,
                error=None if is_valid else "Invalid video metadata (zero dims/duration/frames)",
            )
    except Exception as exc:
        return VideoMetadata(
            path=str(p), exists=True, is_valid=False, duration=0.0, fps=0.0,
            width=0, height=0, total_frames=0, backend="av",
            file_size_bytes=file_size, error=f"{type(exc).__name__}: {exc}"
        )


def _metadata_decord(p: Path, file_size: int) -> VideoMetadata:
    import decord

    try:
        vr = decord.VideoReader(str(p), ctx=decord.cpu(0))
        total_frames = len(vr)
        fps = float(vr.get_avg_fps())
        if total_frames <= 0:
            raise ValueError("Zero frames in video")
        sample = vr[0].asnumpy()
        height, width = sample.shape[:2]
        duration = total_frames / fps if fps > 0 else 0.0
        return VideoMetadata(
            path=str(p), exists=True, is_valid=bool(duration > 0),
            duration=round(duration, 4), fps=round(fps, 4),
            width=int(width), height=int(height), total_frames=total_frames,
            backend="decord", file_size_bytes=file_size,
        )
    except Exception as exc:
        return VideoMetadata(
            path=str(p), exists=True, is_valid=False, duration=0.0, fps=0.0,
            width=0, height=0, total_frames=0, backend="decord",
            file_size_bytes=file_size, error=f"{type(exc).__name__}: {exc}"
        )


def _metadata_cv2(p: Path, file_size: int) -> VideoMetadata:
    import cv2

    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            return VideoMetadata(
                path=str(p), exists=True, is_valid=False, duration=0.0, fps=0.0,
                width=0, height=0, total_frames=0, backend="cv2",
                file_size_bytes=file_size, error="cv2.VideoCapture failed to open file"
            )
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, _ = cap.read()
        if not ok:
            return VideoMetadata(
                path=str(p), exists=True, is_valid=False, duration=0.0, fps=fps,
                width=width, height=height, total_frames=0, backend="cv2",
                file_size_bytes=file_size, error="Failed to decode first frame"
            )
        duration = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
        is_valid = bool(width > 0 and height > 0 and duration > 0 and total_frames > 0)
        return VideoMetadata(
            path=str(p), exists=True, is_valid=is_valid,
            duration=round(duration, 4), fps=round(fps, 4),
            width=width, height=height, total_frames=total_frames,
            backend="cv2", file_size_bytes=file_size,
            error=None if is_valid else "Invalid video metadata",
        )
    finally:
        cap.release()


def smart_resize_dimensions(
    width: int,
    height: int,
    min_pixels: int = 16384,
    max_pixels: int = 128000,
    factor: int = 32,
) -> tuple[int, int]:
    """Compute aspect-ratio-preserving dimensions aligned to Qwen3-VL spatial factor (patch 16 * merge 2 = 32)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame size: {width}x{height}")

    target_w = max(factor, round(width / factor) * factor)
    target_h = max(factor, round(height / factor) * factor)
    pixels = target_w * target_h

    if pixels > max_pixels:
        scale = (max_pixels / (width * height)) ** 0.5
        target_w = max(factor, int((width * scale) // factor) * factor)
        target_h = max(factor, int((height * scale) // factor) * factor)
    elif pixels < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
        target_w = max(factor, int(np.ceil((width * scale) / factor)) * factor)
        target_h = max(factor, int(np.ceil((height * scale) / factor)) * factor)

    return target_w, target_h


def resize_frame(
    image: Image.Image,
    min_pixels: int = 16384,
    max_pixels: int = 128000,
    factor: int = 32,
) -> Image.Image:
    """Resize PIL RGB image to align with Qwen3-VL patch grid."""
    w, h = image.size
    tw, th = smart_resize_dimensions(w, h, min_pixels=min_pixels, max_pixels=max_pixels, factor=factor)
    if (tw, th) == (w, h):
        return image
    return image.resize((tw, th), Image.BICUBIC)


def decode_video_at_timestamps(
    video_path: str | Path,
    target_timestamps: list[float],
    min_pixels: int = 16384,
    max_pixels: int = 128000,
    backend: str = "auto",
    metadata: VideoMetadata | None = None,
) -> DecodedFrames:
    """Decode frames closest to each requested timestamp (in seconds), preserving TRUE PTS timestamps.

    This guarantees timestamps never drift on VFR videos or non-integer FPS sources.
    """
    p = Path(video_path)
    meta = metadata or get_video_metadata(p, backend=backend)
    if not meta.is_valid:
        raise ValueError(f"Invalid or corrupted video '{p}': {meta.error}")
    if not target_timestamps:
        raise ValueError("target_timestamps must be non-empty.")

    targets = sorted(float(np.clip(t, 0.0, max(0.0, meta.duration))) for t in target_timestamps)
    chosen = _detect_backend(backend)

    if chosen == "av":
        frames, real_ts, indices = _decode_targets_av(p, targets, meta)
    elif chosen == "decord":
        frames, real_ts, indices = _decode_targets_decord(p, targets, meta)
    elif chosen == "cv2":
        frames, real_ts, indices = _decode_targets_cv2(p, targets, meta)
    else:
        raise ValueError(f"Unknown backend: {chosen}")

    resized = [resize_frame(im, min_pixels=min_pixels, max_pixels=max_pixels) for im in frames]
    return DecodedFrames(
        frames=resized,
        timestamps=[round(float(t), 4) for t in real_ts],
        frame_indices=[int(i) for i in indices],
        metadata=meta,
    )


def _decode_targets_av(
    p: Path,
    targets: list[float],
    meta: VideoMetadata,
) -> tuple[list[Image.Image], list[float], list[int]]:
    """Single-pass sequential PyAV decode picking the exact nearest frame by true PTS."""
    import av

    selected_frames: list[Image.Image] = []
    selected_ts: list[float] = []
    selected_indices: list[int] = []

    with av.open(str(p)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base) if stream.time_base is not None else (1.0 / max(meta.fps, 1e-6))

        t_ptr = 0
        prev_img: Image.Image | None = None
        prev_t = 0.0
        prev_idx = 0
        frame_idx = 0
        first_pts: float | None = None

        for frame in container.decode(video=0):
            if frame.pts is not None:
                raw_t = float(frame.pts * tb)
                if first_pts is None:
                    first_pts = raw_t
                curr_t = max(0.0, raw_t - first_pts)
            else:
                curr_t = frame_idx / max(meta.fps, 1e-6)

            curr_img = frame.to_image().convert("RGB")

            while t_ptr < len(targets) and curr_t >= targets[t_ptr]:
                if prev_img is not None and abs(prev_t - targets[t_ptr]) <= abs(curr_t - targets[t_ptr]):
                    pick_img, pick_t, pick_idx = prev_img, prev_t, prev_idx
                else:
                    pick_img, pick_t, pick_idx = curr_img, curr_t, frame_idx

                # Deduplicate identical frame index when targets fall close together
                if not selected_indices or selected_indices[-1] != pick_idx:
                    selected_frames.append(pick_img)
                    selected_ts.append(pick_t)
                    selected_indices.append(pick_idx)
                t_ptr += 1

            prev_img, prev_t, prev_idx = curr_img, curr_t, frame_idx
            frame_idx += 1

            if t_ptr >= len(targets):
                break

        # Any remaining targets beyond last decoded frame map to the last frame
        while t_ptr < len(targets) and prev_img is not None:
            if not selected_indices or selected_indices[-1] != prev_idx:
                selected_frames.append(prev_img)
                selected_ts.append(prev_t)
                selected_indices.append(prev_idx)
            t_ptr += 1

    if not selected_frames:
        raise RuntimeError(f"PyAV decoded zero frames for {p}")
    return selected_frames, selected_ts, selected_indices


def _decode_targets_decord(
    p: Path,
    targets: list[float],
    meta: VideoMetadata,
) -> tuple[list[Image.Image], list[float], list[int]]:
    import decord

    vr = decord.VideoReader(str(p), ctx=decord.cpu(0))
    n = len(vr)
    # Decord exposes true per-frame timestamp ranges via get_frame_timestamp
    ts_ranges = vr.get_frame_timestamp(np.arange(n))
    frame_times = ts_ranges[:, 0].astype(np.float64)
    if len(frame_times) > 0:
        frame_times = frame_times - frame_times[0]

    picked_indices: list[int] = []
    for t in targets:
        idx = int(np.argmin(np.abs(frame_times - t)))
        if not picked_indices or picked_indices[-1] != idx:
            picked_indices.append(idx)

    batch = vr.get_batch(picked_indices).asnumpy()
    frames = [Image.fromarray(arr).convert("RGB") for arr in batch]
    real_ts = [float(frame_times[i]) for i in picked_indices]
    return frames, real_ts, picked_indices


def _decode_targets_cv2(
    p: Path,
    targets: list[float],
    meta: VideoMetadata,
) -> tuple[list[Image.Image], list[float], list[int]]:
    import cv2

    cap = cv2.VideoCapture(str(p))
    try:
        fps = meta.fps if meta.fps > 0 else float(cap.get(cv2.CAP_PROP_FPS) or 1.0)
        picked_indices: list[int] = []
        frames: list[Image.Image] = []
        real_ts: list[float] = []

        for t in targets:
            idx = int(np.clip(round(t * fps), 0, max(0, meta.total_frames - 1)))
            if picked_indices and picked_indices[-1] == idx:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                continue
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            actual_t = pos_msec / 1000.0 if pos_msec > 0 else (idx / fps)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
            real_ts.append(actual_t)
            picked_indices.append(idx)

        if not frames:
            raise RuntimeError(f"OpenCV decoded zero frames for {p}")
        return frames, real_ts, picked_indices
    finally:
        cap.release()
