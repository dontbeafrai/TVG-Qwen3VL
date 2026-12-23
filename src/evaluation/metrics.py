"""Core Temporal Video Grounding evaluation metrics (tIoU, Recall@k, Boundary Error)."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_tiou(
    pred_start: float,
    pred_end: float,
    gt_start: float,
    gt_end: float,
) -> float:
    """Compute Temporal Intersection over Union (tIoU) in [0, 1].

    intersection = max(0, min(pred_end, gt_end) - max(pred_start, gt_start))
    union        = max(pred_end, gt_end) - min(pred_start, gt_start)
    """
    if pred_end <= pred_start or gt_end <= gt_start:
        return 0.0
    intersection = max(0.0, min(pred_end, gt_end) - max(pred_start, gt_start))
    union = max(pred_end, gt_end) - min(pred_start, gt_start)
    if union <= 0.0:
        return 0.0
    return float(intersection / union)


def compute_boundary_error(
    pred_start: float,
    pred_end: float,
    gt_start: float,
    gt_end: float,
) -> dict[str, float]:
    """Return absolute start/end error and mean boundary error (seconds)."""
    start_err = abs(float(pred_start) - float(gt_start))
    end_err = abs(float(pred_end) - float(gt_end))
    return {
        "start_error_sec": round(start_err, 4),
        "end_error_sec": round(end_err, 4),
        "mean_boundary_error_sec": round((start_err + end_err) / 2.0, 4),
    }


def summarize_predictions(
    records: list[dict[str, Any]],
    thresholds: list[float] | None = None,
    use_clamped: bool = False,
) -> dict[str, Any]:
    """Compute aggregate TVG metrics across prediction records."""
    thresholds = thresholds or [0.3, 0.5, 0.7]
    total = len(records)
    if total == 0:
        return {"count": 0, "mean_tiou": 0.0}

    tious: list[float] = []
    boundary_errs: list[float] = []
    latencies: list[float] = []
    json_valid_count = 0
    time_valid_count = 0
    has_gt_count = 0

    for rec in records:
        parsed = rec.get("parsed", {})
        if parsed.get("json_valid"):
            json_valid_count += 1
        if parsed.get("time_valid"):
            time_valid_count += 1
        if rec.get("latency_sec") is not None:
            latencies.append(float(rec["latency_sec"]))

        gt_s = rec.get("gt_start")
        gt_e = rec.get("gt_end")
        if gt_s is None or gt_e is None:
            continue
        has_gt_count += 1

        if use_clamped:
            ps, pe = parsed.get("clamped_start"), parsed.get("clamped_end")
            if ps is not None and pe is not None and pe > ps:
                tiou = compute_tiou(ps, pe, gt_s, gt_e)
                boundary_errs.append(compute_boundary_error(ps, pe, gt_s, gt_e)["mean_boundary_error_sec"])
            else:
                tiou = 0.0
        else:
            ps, pe = parsed.get("start_time"), parsed.get("end_time")
            if parsed.get("time_valid") and ps is not None and pe is not None:
                tiou = compute_tiou(ps, pe, gt_s, gt_e)
                boundary_errs.append(compute_boundary_error(ps, pe, gt_s, gt_e)["mean_boundary_error_sec"])
            else:
                tiou = 0.0
        tious.append(tiou)

    summary: dict[str, Any] = {
        "count": total,
        "gt_count": has_gt_count,
        "json_valid_rate": round(json_valid_count / total, 4),
        "time_valid_rate": round(time_valid_count / total, 4),
        "mean_latency_sec": round(float(np.mean(latencies)), 4) if latencies else 0.0,
    }
    if tious:
        arr = np.asarray(tious, dtype=np.float64)
        summary["mean_tiou"] = round(float(arr.mean()), 4)
        for thr in thresholds:
            summary[f"R@{thr}"] = round(float((arr >= thr).mean()), 4)
        summary["mean_boundary_error_sec"] = (
            round(float(np.mean(boundary_errs)), 4) if boundary_errs else None
        )
    return summary
