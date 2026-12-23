"""Parser for official ActivityNet Captions annotations (`train.json`, `val_1.json`, `val_2.json`).

Official format:
    {
        "v_xxx": {
            "duration": 182.5,
            "timestamps": [[12.5, 45.2], ...],
            "sentences": ["...", ...]
        }
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.video_loader import SUPPORTED_VIDEO_EXTENSIONS, get_video_metadata

DATASET_NAME = "ActivityNet Captions"


def _find_video_file(videos_dir: Path | None, video_id: str) -> Path | None:
    if videos_dir is None or not videos_dir.exists():
        return None
    candidates = [video_id]
    if video_id.startswith("v_"):
        candidates.append(video_id[2:])
    else:
        candidates.append(f"v_{video_id}")
    for stem in candidates:
        for ext in SUPPORTED_VIDEO_EXTENSIONS:
            cand = videos_dir / f"{stem}{ext}"
            if cand.exists():
                return cand
    return None


class ActivityNetParser:
    """Parse ActivityNet Captions dense event JSON annotations into unified TVG records."""

    def __init__(
        self,
        videos_dir: str | Path | None = None,
        check_videos: bool = True,
        backend: str = "auto",
    ):
        self.videos_dir = Path(videos_dir) if videos_dir else None
        self.check_videos = check_videos
        self.backend = backend

    def parse(self, annotation_path: str | Path, split: str = "unknown") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ann_path = Path(annotation_path)
        if not ann_path.exists():
            raise FileNotFoundError(f"ActivityNet Captions annotation file not found: {ann_path}")

        with ann_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Expected dict root in ActivityNet annotation JSON: {ann_path}")

        records: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for video_id, item in raw.items():
            duration = item.get("duration")
            timestamps = item.get("timestamps", [])
            sentences = item.get("sentences", [])
            if len(timestamps) != len(sentences):
                skipped.append({
                    "video_id": video_id, "reason": "mismatched_lengths",
                    "detail": f"timestamps={len(timestamps)}, sentences={len(sentences)}",
                })
                continue

            video_file = _find_video_file(self.videos_dir, video_id)
            video_exists = video_file is not None

            if self.check_videos and video_file is None:
                skipped.append({"video_id": video_id, "reason": "missing_video"})
                continue

            if self.check_videos and video_file is not None:
                meta = get_video_metadata(video_file, backend=self.backend)
                if not meta.is_valid:
                    skipped.append({
                        "video_id": video_id, "reason": "corrupted_video", "detail": meta.error,
                    })
                    continue
                duration = meta.duration

            for idx, (ts, sent) in enumerate(zip(timestamps, sentences)):
                if not isinstance(ts, (list, tuple)) or len(ts) != 2:
                    skipped.append({"video_id": video_id, "event_idx": idx, "reason": "bad_timestamp"})
                    continue
                try:
                    start, end = float(ts[0]), float(ts[1])
                except (TypeError, ValueError):
                    skipped.append({"video_id": video_id, "event_idx": idx, "reason": "non_numeric_time"})
                    continue
                query = str(sent).strip()
                if not query:
                    skipped.append({"video_id": video_id, "event_idx": idx, "reason": "empty_query"})
                    continue

                records.append({
                    "video_id": video_id,
                    "video_path": str(video_file) if video_file else str((self.videos_dir or Path("data/videos/activitynet_captions")) / f"{video_id}.mp4"),
                    "video_exists": video_exists,
                    "duration": round(float(duration), 4) if duration is not None else None,
                    "query": query,
                    "start": round(start, 4),
                    "end": round(end, 4),
                    "dataset": DATASET_NAME,
                    "split": split,
                })

        return records, skipped
