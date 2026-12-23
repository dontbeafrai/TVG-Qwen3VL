"""Dynamic coarse-to-fine frame sampling predictor (strictly ZERO Ground Truth leakage)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.data.frame_sampler import sample_dynamic_from_windows, sample_fixed_fps
from src.data.video_loader import get_video_metadata
from src.models.inference import PredictionRecord, TVGPredictor


def predict_dynamic_coarse_to_fine(
    predictor: TVGPredictor,
    video_path: str | Path,
    query: str,
    dynamic_cfg: dict[str, Any],
    video_id: str | None = None,
    gt_start: float | None = None,
    gt_end: float | None = None,
    dataset: str = "custom",
) -> dict[str, Any]:
    """Run two-stage dynamic sampling without touching Ground Truth during window proposal."""
    if dynamic_cfg.get("allow_gt_proposal", False):
        raise ValueError("Ground Truth leakage in dynamic sampling is forbidden (allow_gt_proposal must be False).")

    t0 = time.perf_counter()
    vpath = Path(video_path)
    meta = get_video_metadata(vpath, backend=predictor.video_cfg.get("backend", "auto"))

    coarse_decoded = sample_fixed_fps(
        video_path=vpath,
        fps=float(dynamic_cfg.get("coarse_fps", 0.25)),
        min_frames=int(dynamic_cfg.get("coarse_min_frames", 6)),
        max_frames=int(dynamic_cfg.get("coarse_max_frames", 12)),
        min_pixels=int(predictor.video_cfg.get("min_pixels", 16384)),
        max_pixels=int(predictor.video_cfg.get("max_pixels", 65536)),
        backend=predictor.video_cfg.get("backend", "auto"),
        cache_enabled=bool(predictor.video_cfg.get("cache_enabled", True)),
        cache_dir=predictor.video_cfg.get("cache_dir", "data/cache/frames"),
        metadata=meta,
    )
    coarse_rec: PredictionRecord = predictor.predict_one(
        video_path=vpath,
        query=query,
        video_id=video_id,
        dataset=dataset,
        decoded=coarse_decoded,
    )

    p = coarse_rec.parsed
    if p["clamped_start"] is not None and p["clamped_end"] is not None and p["clamped_end"] > p["clamped_start"]:
        proposal = (float(p["clamped_start"]), float(p["clamped_end"]))
    else:
        proposal = (0.25 * meta.duration, 0.75 * meta.duration)

    fine_decoded = sample_dynamic_from_windows(
        video_path=vpath,
        candidate_windows=[proposal],
        coarse_fps=float(dynamic_cfg.get("coarse_fps", 0.25)),
        coarse_min_frames=int(dynamic_cfg.get("coarse_min_frames", 6)),
        coarse_max_frames=int(dynamic_cfg.get("coarse_max_frames", 12)),
        fine_fps=float(dynamic_cfg.get("fine_fps", 2.0)),
        padding_sec=float(dynamic_cfg.get("proposal_padding_sec", 3.0)),
        max_total_frames=int(dynamic_cfg.get("max_total_frames", 24)),
        min_pixels=int(predictor.video_cfg.get("min_pixels", 16384)),
        max_pixels=int(predictor.video_cfg.get("max_pixels", 65536)),
        backend=predictor.video_cfg.get("backend", "auto"),
        metadata=meta,
    )

    fine_rec: PredictionRecord = predictor.predict_one(
        video_path=vpath,
        query=query,
        video_id=video_id,
        gt_start=gt_start,
        gt_end=gt_end,
        dataset=dataset,
        decoded=fine_decoded,
    )

    total_sec = round(time.perf_counter() - t0, 4)
    out = fine_rec.to_dict()
    out["sampling_mode"] = "dynamic"
    out["coarse_proposal"] = [round(proposal[0], 3), round(proposal[1], 3)]
    out["coarse_num_frames"] = coarse_rec.num_frames
    out["fine_num_frames"] = fine_rec.num_frames
    out["total_frames_processed"] = coarse_rec.num_frames + fine_rec.num_frames
    out["coarse_latency_sec"] = coarse_rec.latency_sec
    out["fine_latency_sec"] = fine_rec.latency_sec
    out["latency_sec"] = total_sec
    out["peak_vram_mb"] = max(coarse_rec.peak_vram_mb, fine_rec.peak_vram_mb)
    return out
