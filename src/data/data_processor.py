"""Data cleaning, deduplication, leakage-free video-level splitting, statistics, and JSONL export."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def validate_and_clean_records(
    records: list[dict[str, Any]],
    allow_missing_gt: bool = False,
    clip_tolerance_sec: float = 0.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate timestamps, remove corrupted/duplicate entries, and enforce temporal legality.

    Checks:
    - Non-empty query and video_id
    - `0 <= start < end <= duration` (allows tiny floating-point rounding overshoot up to `clip_tolerance_sec`
      only by explicitly recording `clipped: true`, never blindly keeping clearly illegal rows)
    - Exact duplicate removal on `(dataset, video_id, normalized_query, start, end)`
    """
    cleaned: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    for rec in records:
        vid = str(rec.get("video_id", "")).strip()
        query = " ".join(str(rec.get("query", "")).strip().split())
        if not vid or not query:
            dropped.append({"record": rec, "reason": "missing_id_or_query"})
            continue

        start = rec.get("start")
        end = rec.get("end")
        duration = rec.get("duration")

        if start is None or end is None:
            if allow_missing_gt:
                rec_out = dict(rec)
                rec_out["query"] = query
                cleaned.append(rec_out)
                continue
            dropped.append({"video_id": vid, "reason": "missing_gt"})
            continue

        start = float(start)
        end = float(end)
        if start < -clip_tolerance_sec:
            dropped.append({"video_id": vid, "start": start, "end": end, "reason": "negative_start"})
            continue

        clipped = False
        if start < 0.0:
            start = 0.0
            clipped = True

        if duration is not None:
            duration = float(duration)
            if duration <= 0:
                dropped.append({"video_id": vid, "reason": "invalid_duration"})
                continue
            if end > duration + clip_tolerance_sec:
                dropped.append({"video_id": vid, "start": start, "end": end, "duration": duration, "reason": "exceeds_duration"})
                continue
            if end > duration:
                end = duration
                clipped = True

        if end <= start:
            dropped.append({"video_id": vid, "start": start, "end": end, "reason": "non_positive_span"})
            continue

        dedup_key = (rec.get("dataset", ""), vid, query.lower(), round(start, 3), round(end, 3))
        if dedup_key in seen:
            dropped.append({"video_id": vid, "query": query, "reason": "duplicate"})
            continue
        seen.add(dedup_key)

        out = dict(rec)
        out["query"] = query
        out["start"] = round(start, 4)
        out["end"] = round(end, 4)
        if clipped:
            out["clipped"] = True
        cleaned.append(out)

    return cleaned, dropped


def video_level_train_val_split(
    records: list[dict[str, Any]],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split an official TRAIN split into train/val strictly by `video_id` to prevent video leakage.

    Never mix official test split into this function.
    """
    if not (0.0 < val_ratio < 0.5):
        raise ValueError(f"val_ratio should be in (0, 0.5), got {val_ratio}")

    video_ids = sorted({str(r["video_id"]) for r in records})
    rng = random.Random(seed)
    rng.shuffle(video_ids)
    n_val = max(1, int(round(len(video_ids) * val_ratio)))
    val_vids = set(video_ids[:n_val])

    train_recs = [dict(r, split="train") for r in records if str(r["video_id"]) not in val_vids]
    val_recs = [dict(r, split="val") for r in records if str(r["video_id"]) in val_vids]

    # Assert strict video isolation
    assert not ({r["video_id"] for r in train_recs} & {r["video_id"] for r in val_recs})
    return train_recs, val_recs


def verify_no_video_leakage(splits: dict[str, list[dict[str, Any]]]) -> dict[str, list[str]]:
    """Return overlapping video_ids between every pair of splits (empty dict values means zero leakage)."""
    names = sorted(splits.keys())
    overlaps: dict[str, list[str]] = {}
    vid_sets = {name: {str(r["video_id"]) for r in splits[name]} for name in names}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = sorted(vid_sets[a] & vid_sets[b])
            if inter:
                overlaps[f"{a}_vs_{b}"] = inter
    return overlaps


def compute_dataset_stats(records: list[dict[str, Any]], dropped: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compute summary statistics over unified TVG records."""
    n = len(records)
    unique_vids = len({r["video_id"] for r in records})
    durations = [float(r["duration"]) for r in records if r.get("duration") is not None]
    spans = [float(r["end"]) - float(r["start"]) for r in records if r.get("start") is not None and r.get("end") is not None]
    exists_count = sum(1 for r in records if r.get("video_exists", False))

    bucket_counts = {"<3s": 0, "3-10s": 0, ">10s": 0}
    for sp in spans:
        if sp < 3.0:
            bucket_counts["<3s"] += 1
        elif sp <= 10.0:
            bucket_counts["3-10s"] += 1
        else:
            bucket_counts[">10s"] += 1

    drop_reasons = dict(Counter(d.get("reason", "unknown") for d in (dropped or [])))
    return {
        "num_annotations": n,
        "num_unique_videos": unique_vids,
        "videos_present_on_disk": exists_count,
        "video_duration_sec": {
            "mean": round(float(np.mean(durations)), 2) if durations else None,
            "median": round(float(np.median(durations)), 2) if durations else None,
            "min": round(float(np.min(durations)), 2) if durations else None,
            "max": round(float(np.max(durations)), 2) if durations else None,
        },
        "moment_duration_sec": {
            "mean": round(float(np.mean(spans)), 2) if spans else None,
            "median": round(float(np.median(spans)), 2) if spans else None,
            "min": round(float(np.min(spans)), 2) if spans else None,
            "max": round(float(np.max(spans)), 2) if spans else None,
        },
        "moment_duration_buckets": bucket_counts,
        "dropped_count": len(dropped or []),
        "dropped_reasons": drop_reasons,
    }


def export_jsonl(records: list[dict[str, Any]], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items
