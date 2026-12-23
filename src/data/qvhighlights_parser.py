"""Parser for official QVHighlights annotations (`highlight_*_release.jsonl`).

Official JSONL record:
    {
        "qid": 8737,
        "query": "...",
        "duration": 126,
        "vid": "bP5KfdFJzC4_660.0_810.0",
        "relevant_windows": [[0, 16]],
        "relevant_clip_ids": [...],
        "saliency_scores": [...]
    }

Note on evaluation protocol:
QVHighlights can have multiple `relevant_windows` per query. For unified single-interval
TVG formatting, the primary window (`relevant_windows[0]`) is stored in `start`/`end` while
ALL windows are preserved in `relevant_windows` so official multi-window tIoU evaluation
is never lost.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.video_loader import SUPPORTED_VIDEO_EXTENSIONS, get_video_metadata

DATASET_NAME = "QVHighlights"


def _find_video_file(videos_dir: Path | None, vid: str) -> Path | None:
    if videos_dir is None or not videos_dir.exists():
        return None
    for ext in SUPPORTED_VIDEO_EXTENSIONS:
        cand = videos_dir / f"{vid}{ext}"
        if cand.exists():
            return cand
    return None


class QVHighlightsParser:
    """Parse QVHighlights JSONL annotations into unified TVG records."""

    def __init__(
        self,
        videos_dir: str | Path | None = None,
        check_videos: bool = True,
        backend: str = "auto",
        single_window_only: bool = False,
    ):
        self.videos_dir = Path(videos_dir) if videos_dir else None
        self.check_videos = check_videos
        self.backend = backend
        self.single_window_only = single_window_only

    def parse(self, annotation_path: str | Path, split: str = "unknown") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ann_path = Path(annotation_path)
        if not ann_path.exists():
            raise FileNotFoundError(f"QVHighlights annotation file not found: {ann_path}")

        records: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        meta_cache: dict[str, Any] = {}

        with ann_path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    skipped.append({"line": line_no, "reason": "json_error", "detail": str(exc)})
                    continue

                vid = str(item.get("vid", "")).strip()
                query = str(item.get("query", "")).strip()
                qid = item.get("qid")
                duration = item.get("duration")
                windows = item.get("relevant_windows")

                if not vid or not query:
                    skipped.append({"line": line_no, "reason": "missing_vid_or_query"})
                    continue

                if windows is None:
                    # Official test split hides ground truth
                    start, end = None, None
                else:
                    if not isinstance(windows, list) or len(windows) == 0:
                        skipped.append({"line": line_no, "qid": qid, "video_id": vid, "reason": "empty_windows"})
                        continue
                    if self.single_window_only and len(windows) > 1:
                        skipped.append({"line": line_no, "qid": qid, "video_id": vid, "reason": "multi_window_filtered"})
                        continue
                    start, end = float(windows[0][0]), float(windows[0][1])

                video_file = _find_video_file(self.videos_dir, vid)
                video_exists = video_file is not None

                if self.check_videos and video_file is None:
                    skipped.append({"line": line_no, "qid": qid, "video_id": vid, "reason": "missing_video"})
                    continue

                if self.check_videos and video_file is not None:
                    if vid not in meta_cache:
                        meta_cache[vid] = get_video_metadata(video_file, backend=self.backend)
                    meta = meta_cache[vid]
                    if not meta.is_valid:
                        skipped.append({
                            "line": line_no, "qid": qid, "video_id": vid,
                            "reason": "corrupted_video", "detail": meta.error,
                        })
                        continue
                    duration = meta.duration

                rec: dict[str, Any] = {
                    "qid": qid,
                    "video_id": vid,
                    "video_path": str(video_file) if video_file else str((self.videos_dir or Path("data/videos/qvhighlights")) / f"{vid}.mp4"),
                    "video_exists": video_exists,
                    "duration": round(float(duration), 4) if duration is not None else None,
                    "query": query,
                    "start": round(start, 4) if start is not None else None,
                    "end": round(end, 4) if end is not None else None,
                    "dataset": DATASET_NAME,
                    "split": split,
                }
                if windows is not None:
                    rec["relevant_windows"] = [[round(float(s), 4), round(float(e), 4)] for s, e in windows]
                if "saliency_scores" in item:
                    rec["saliency_scores"] = item["saliency_scores"]
                records.append(rec)

        return records, skipped
