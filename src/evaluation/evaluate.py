"""Comprehensive standalone evaluation engine for TVG-Qwen3VL."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import compute_boundary_error, compute_tiou, summarize_predictions

ACTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "open/close": ("open", "close", "shut", "unlock"),
    "sit/stand/lie": ("sit", "stand", "lie", "lying", "couch", "chair", "bed"),
    "walk/run/enter": ("walk", "run", "enter", "leave", "go", "come", "step"),
    "hold/pick/put": ("hold", "pick", "put", "take", "grab", "place", "drop", "throw", "carry"),
    "eat/drink/cook": ("eat", "drink", "cook", "cut", "pour", "kitchen", "food", "cup", "fridge", "refrigerator"),
    "phone/book/screen": ("phone", "book", "read", "laptop", "computer", "tv", "television", "watch", "write"),
    "clean/dress": ("clean", "wash", "wipe", "broom", "sweep", "dress", "shirt", "jacket", "shoe", "towel", "clothes"),
    "light/door/window": ("light", "switch", "door", "window", "curtain"),
}


def classify_action_category(query: str) -> str:
    low = re.sub(r"[^a-z0-9\s]", " ", (query or "").lower())
    tokens = set(low.split())
    for cat, kws in ACTION_KEYWORDS.items():
        if any(kw in tokens or kw in low for kw in kws):
            return cat
    return "other"


def bucket_moment_duration(span_sec: float) -> str:
    if span_sec < 3.0:
        return "<3s"
    if span_sec <= 10.0:
        return "3-10s"
    return ">10s"


def bucket_video_length(duration_sec: float) -> str:
    if duration_sec <= 30.0:
        return "<=30s"
    if duration_sec <= 90.0:
        return "30-90s"
    return ">90s"


def compute_qvhighlights_multi_window_tiou(
    pred_start: float,
    pred_end: float,
    relevant_windows: list[list[float]],
) -> float:
    """Official QVHighlights single-prediction vs multi-window max tIoU."""
    if not relevant_windows:
        return 0.0
    return max(compute_tiou(pred_start, pred_end, float(s), float(e)) for s, e in relevant_windows)


def evaluate_prediction_records(
    records: list[dict[str, Any]],
    thresholds: list[float] | None = None,
    use_clamped: bool = False,
) -> dict[str, Any]:
    """Run full multi-dimensional TVG evaluation over prediction records."""
    thresholds = thresholds or [0.3, 0.5, 0.7]
    overall = summarize_predictions(records, thresholds=thresholds, use_clamped=use_clamped)

    by_moment_dur: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_video_len: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_action: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    qvh_multi_tious: list[float] = []
    per_sample: list[dict[str, Any]] = []

    for rec in records:
        parsed = rec.get("parsed", {})
        gt_s, gt_e = rec.get("gt_start"), rec.get("gt_end")
        dur = float(rec.get("duration") or 0.0)
        ds = rec.get("dataset", "unknown")
        cat = classify_action_category(rec.get("query", ""))

        ps = parsed.get("clamped_start") if use_clamped else parsed.get("start_time")
        pe = parsed.get("clamped_end") if use_clamped else parsed.get("end_time")
        valid = bool(parsed.get("time_valid")) if not use_clamped else (ps is not None and pe is not None and pe > ps)

        tiou = 0.0
        b_err = None
        if gt_s is not None and gt_e is not None:
            if valid and ps is not None and pe is not None:
                tiou = compute_tiou(ps, pe, gt_s, gt_e)
                b_err = compute_boundary_error(ps, pe, gt_s, gt_e)["mean_boundary_error_sec"]
            span = max(0.0, float(gt_e) - float(gt_s))
            by_moment_dur[bucket_moment_duration(span)].append(rec)

        if dur > 0:
            by_video_len[bucket_video_length(dur)].append(rec)
        by_action[cat].append(rec)
        by_dataset[ds].append(rec)

        qvh_tiou = None
        if rec.get("relevant_windows") and valid and ps is not None and pe is not None:
            qvh_tiou = compute_qvhighlights_multi_window_tiou(ps, pe, rec["relevant_windows"])
            qvh_multi_tious.append(qvh_tiou)

        per_sample.append({
            "video_id": rec.get("video_id"),
            "dataset": ds,
            "action_category": cat,
            "duration": dur,
            "query": rec.get("query"),
            "gt_start": gt_s,
            "gt_end": gt_e,
            "pred_start": parsed.get("start_time"),
            "pred_end": parsed.get("end_time"),
            "json_valid": parsed.get("json_valid"),
            "time_valid": parsed.get("time_valid"),
            "error_type": parsed.get("error_type"),
            "tiou": round(tiou, 4),
            "qvh_multi_window_tiou": round(qvh_tiou, 4) if qvh_tiou is not None else None,
            "mean_boundary_error_sec": b_err,
            "num_frames": rec.get("num_frames"),
            "latency_sec": rec.get("latency_sec"),
            "peak_vram_mb": rec.get("peak_vram_mb"),
        })

    result: dict[str, Any] = {
        "overall": overall,
        "by_moment_duration": {
            k: summarize_predictions(by_moment_dur[k], thresholds=thresholds, use_clamped=use_clamped)
            for k in ("<3s", "3-10s", ">10s") if k in by_moment_dur
        },
        "by_video_length": {
            k: summarize_predictions(by_video_len[k], thresholds=thresholds, use_clamped=use_clamped)
            for k in ("<=30s", "30-90s", ">90s") if k in by_video_len
        },
        "by_action_category": {
            k: summarize_predictions(v, thresholds=thresholds, use_clamped=use_clamped)
            for k, v in sorted(by_action.items())
        },
        "by_dataset": {
            k: summarize_predictions(v, thresholds=thresholds, use_clamped=use_clamped)
            for k, v in sorted(by_dataset.items())
        },
        "per_sample": per_sample,
    }
    if qvh_multi_tious:
        arr = np.asarray(qvh_multi_tious, dtype=np.float64)
        result["qvhighlights_multi_window_protocol"] = {
            "note": "Official QVHighlights max-tIoU across all relevant_windows (reported separately).",
            "count": len(qvh_multi_tious),
            "mean_tiou": round(float(arr.mean()), 4),
            **{f"R@{thr}": round(float((arr >= thr).mean()), 4) for thr in thresholds},
        }
    return result


def export_evaluation_outputs(eval_report: dict[str, Any], output_dir: str | Path, prefix: str = "eval") -> dict[str, str]:
    """Export evaluation summary JSON + per-sample CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_payload = {k: v for k, v in eval_report.items() if k != "per_sample"}
    json_path = out / f"{prefix}_report.json"
    json_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out / f"{prefix}_per_sample.csv"
    rows = eval_report.get("per_sample", [])
    if rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return {"report_json": str(json_path), "per_sample_csv": str(csv_path)}
