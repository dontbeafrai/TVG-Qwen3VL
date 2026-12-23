"""Fixed-FPS and dynamic coarse-to-fine frame samplers with disk caching and exact PTS timestamps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.video_loader import (
    DecodedFrames,
    VideoMetadata,
    compute_video_fingerprint,
    decode_video_at_timestamps,
    get_video_metadata,
)


class FrameCache:
    """Disk cache storing resized sampled frames (RGB uint8) and exact timestamp metadata."""

    def __init__(self, cache_dir: str | Path = "data/cache/frames"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(
        self,
        video_path: str | Path,
        tag: str,
    ) -> Path:
        fp = compute_video_fingerprint(video_path)
        safe_tag = "".join(c if c.isalnum() or c in "._-" else "_" for c in tag)
        return self.cache_dir / f"{Path(video_path).stem}_{fp}_{safe_tag}"

    def load(self, video_path: str | Path, tag: str) -> DecodedFrames | None:
        base = self._cache_key(video_path, tag)
        npz_path = base.with_suffix(".npz")
        meta_path = base.with_suffix(".json")
        if not npz_path.exists() or not meta_path.exists():
            return None
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                info = json.load(f)
            data = np.load(npz_path)
            arrs = data["frames"]
            frames = [Image.fromarray(arrs[i]).convert("RGB") for i in range(arrs.shape[0])]
            return DecodedFrames(
                frames=frames,
                timestamps=info["timestamps"],
                frame_indices=info["frame_indices"],
                metadata=VideoMetadata(**info["metadata"]),
                sampled_fps=info.get("sampled_fps"),
            )
        except Exception:
            return None

    def save(self, video_path: str | Path, tag: str, decoded: DecodedFrames) -> None:
        base = self._cache_key(video_path, tag)
        npz_path = base.with_suffix(".npz")
        meta_path = base.with_suffix(".json")

        # Frames may vary slightly if resized identically they all share (H, W, 3)
        shapes = {im.size for im in decoded.frames}
        if len(shapes) != 1:
            return  # Skip tensor packing if heterogeneous frame sizes

        arr = np.stack([np.asarray(im, dtype=np.uint8) for im in decoded.frames], axis=0)
        np.savez(npz_path, frames=arr)
        info = {
            "timestamps": decoded.timestamps,
            "frame_indices": decoded.frame_indices,
            "metadata": decoded.metadata.to_dict(),
            "sampled_fps": decoded.sampled_fps,
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)


def compute_fixed_timestamps(
    duration: float,
    fps: float = 1.0,
    min_frames: int = 4,
    max_frames: int = 64,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[float]:
    """Compute target timestamps in [start_sec, end_sec] for fixed-FPS sampling with min/max caps."""
    if duration <= 0:
        raise ValueError(f"Video duration must be > 0, got {duration}")
    if fps <= 0:
        raise ValueError(f"Sampling fps must be > 0, got {fps}")

    end = duration if end_sec is None else min(float(end_sec), duration)
    start = max(0.0, min(float(start_sec), end))
    span = max(0.0, end - start)

    if span <= 1e-6:
        return [start]

    desired = int(np.floor(span * fps)) + 1
    n_frames = max(min_frames, min(desired, max_frames))
    # Avoid asking for more frames than distinct intervals when video is very short
    if n_frames == 1:
        return [start]
    # Note: Even frame count guarantees clean pairing with Qwen3-VL temporal_patch_size=2
    if n_frames % 2 == 1 and n_frames + 1 <= max_frames:
        n_frames += 1
    return [float(t) for t in np.linspace(start, max(start, end - 1e-3), n_frames)]


def sample_fixed_fps(
    video_path: str | Path,
    fps: float = 1.0,
    min_frames: int = 4,
    max_frames: int = 64,
    min_pixels: int = 16384,
    max_pixels: int = 128000,
    backend: str = "auto",
    cache_enabled: bool = True,
    cache_dir: str | Path = "data/cache/frames",
    metadata: VideoMetadata | None = None,
) -> DecodedFrames:
    """Sample frames uniformly at target FPS while preserving true source PTS timestamps."""
    tag = f"fixed_fps{fps}_min{min_frames}_max{max_frames}_px{max_pixels}"
    cache = FrameCache(cache_dir) if cache_enabled else None

    if cache is not None:
        cached = cache.load(video_path, tag)
        if cached is not None:
            return cached

    meta = metadata or get_video_metadata(video_path, backend=backend)
    if not meta.is_valid:
        raise ValueError(f"Invalid video '{video_path}': {meta.error}")

    targets = compute_fixed_timestamps(
        duration=meta.duration,
        fps=fps,
        min_frames=min_frames,
        max_frames=max_frames,
    )
    decoded = decode_video_at_timestamps(
        video_path=video_path,
        target_timestamps=targets,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        backend=backend,
        metadata=meta,
    )

    # Ensure even frame count for Qwen3-VL temporal_patch_size=2 (duplicate last frame only if odd)
    if len(decoded.frames) % 2 == 1:
        decoded.frames.append(decoded.frames[-1].copy())
        decoded.timestamps.append(decoded.timestamps[-1])
        decoded.frame_indices.append(decoded.frame_indices[-1])

    decoded.sampled_fps = (
        round(len(decoded.frames) / max(meta.duration, 1e-6), 4)
    )

    if cache is not None:
        cache.save(video_path, tag, decoded)
    return decoded


def merge_coarse_and_fine_timestamps(
    duration: float,
    coarse_timestamps: list[float],
    candidate_windows: list[tuple[float, float]],
    fine_fps: float = 2.0,
    padding_sec: float = 3.0,
    max_total_frames: int = 48,
    min_gap_sec: float = 0.15,
) -> list[float]:
    """Merge low-FPS global timestamps with dense local timestamps inside predicted candidate windows.

    Strictly operates on model-predicted windows (NEVER ground truth).
    """
    fine_points: list[float] = []
    for s, e in candidate_windows:
        ws = max(0.0, float(s) - padding_sec)
        we = min(duration, float(e) + padding_sec)
        if we <= ws:
            continue
        step = 1.0 / max(fine_fps, 0.1)
        t = ws
        while t <= we + 1e-6:
            fine_points.append(min(duration, t))
            t += step

    combined = sorted(coarse_timestamps + fine_points)
    deduped: list[float] = []
    for t in combined:
        if not deduped or abs(t - deduped[-1]) >= min_gap_sec:
            deduped.append(round(t, 3))

    # Enforce strict token/frame budget while preserving all coarse anchors first
    if len(deduped) > max_total_frames:
        keep_indices = np.linspace(0, len(deduped) - 1, max_total_frames, dtype=int)
        deduped = [deduped[int(i)] for i in keep_indices]

    if len(deduped) % 2 == 1 and len(deduped) + 1 <= max_total_frames:
        deduped.append(deduped[-1])
    elif len(deduped) % 2 == 1 and len(deduped) > 2:
        deduped = deduped[:-1]

    return deduped


def sample_dynamic_from_windows(
    video_path: str | Path,
    candidate_windows: list[tuple[float, float]],
    coarse_fps: float = 0.25,
    coarse_min_frames: int = 6,
    coarse_max_frames: int = 16,
    fine_fps: float = 2.0,
    padding_sec: float = 3.0,
    max_total_frames: int = 48,
    min_pixels: int = 16384,
    max_pixels: int = 128000,
    backend: str = "auto",
    metadata: VideoMetadata | None = None,
) -> DecodedFrames:
    """Decode combined global + high-density local frames around model-proposed candidate windows."""
    meta = metadata or get_video_metadata(video_path, backend=backend)
    if not meta.is_valid:
        raise ValueError(f"Invalid video '{video_path}': {meta.error}")

    coarse_ts = compute_fixed_timestamps(
        duration=meta.duration,
        fps=coarse_fps,
        min_frames=coarse_min_frames,
        max_frames=coarse_max_frames,
    )
    merged_ts = merge_coarse_and_fine_timestamps(
        duration=meta.duration,
        coarse_timestamps=coarse_ts,
        candidate_windows=candidate_windows,
        fine_fps=fine_fps,
        padding_sec=padding_sec,
        max_total_frames=max_total_frames,
    )
    decoded = decode_video_at_timestamps(
        video_path=video_path,
        target_timestamps=merged_ts,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        backend=backend,
        metadata=meta,
    )
    if len(decoded.frames) % 2 == 1:
        decoded.frames.append(decoded.frames[-1].copy())
        decoded.timestamps.append(decoded.timestamps[-1])
        decoded.frame_indices.append(decoded.frame_indices[-1])
    decoded.sampled_fps = round(len(decoded.frames) / max(meta.duration, 1e-6), 4)
    return decoded
