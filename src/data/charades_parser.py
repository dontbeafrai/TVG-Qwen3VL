"""Parser for official Charades-STA annotations (`charades_sta_train.txt` / `charades_sta_test.txt`).

Official format (one annotation per line):
    <video_id> <start_time> <end_time>##<natural_language_query>

Example:
    ZHRPD 15.6 21.6##the person takes a phone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.video_loader import SUPPORTED_VIDEO_EXTENSIONS, get_video_metadata

DATASET_NAME = "Charades-STA"


def _find_video_file(videos_dir: Path | None, video_id: str) -> Path | None:
    if videos_dir is None or not videos_dir.exists():
        return None
    for ext in SUPPORTED_VIDEO_EXTENSIONS:
        cand = videos_dir / f"{video_id}{ext}"
        if cand.exists():
            return cand
    return None


class CharadesParser:
    """Parse Charades-STA official text annotations into unified TVG records."""

    def __init__(
        self,
        videos_dir: str | Path | None = None,
        durations_csv: str | Path | None = None,
        check_videos: bool = True,
        backend: str = "auto",
    ):
        self.videos_dir = Path(videos_dir) if videos_dir else None
        self.check_videos = check_videos
        self.backend = backend
        self.durations_map: dict[str, float] = {}
        if durations_csv and Path(durations_csv).exists():
            if str(durations_csv).endswith(".json"):
                import json

                self.durations_map = {k: float(v) for k, v in json.loads(Path(durations_csv).read_text()).items()}
            else:
                self._load_durations_csv(Path(durations_csv))

    def _load_durations_csv(self, csv_path: Path) -> None:
        """Load optional official Charades_v1_train.csv / test.csv for duration lookup when videos are absent."""
        import csv

        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vid = row.get("id", "").strip()
                length = row.get("length", "").strip()
                if vid and length:
                    try:
                        self.durations_map[vid] = float(length)
                    except ValueError:
                        pass

    def parse(self, annotation_path: str | Path, split: str = "unknown") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (valid_records, skipped_records)."""
        ann_path = Path(annotation_path)
        if not ann_path.exists():
            raise FileNotFoundError(f"Charades-STA annotation file not found: {ann_path}")

        records: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        meta_cache: dict[str, Any] = {}

        with ann_path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line:
                    continue
                if "##" not in line:
                    skipped.append({"line": line_no, "reason": "missing_delimiter", "raw": line})
                    continue

                header, query = line.split("##", 1)
                parts = header.strip().split()
                if len(parts) < 3:
                    skipped.append({"line": line_no, "reason": "bad_header", "raw": line})
                    continue

                video_id = parts[0].strip()
                try:
                    start = float(parts[1])
                    end = float(parts[2])
                except ValueError:
                    skipped.append({"line": line_no, "reason": "non_numeric_time", "raw": line})
                    continue

                query = query.strip()
                if not query:
                    skipped.append({"line": line_no, "reason": "empty_query", "raw": line})
                    continue

                video_file = _find_video_file(self.videos_dir, video_id)
                duration = self.durations_map.get(video_id)
                video_exists = video_file is not None

                if self.check_videos and video_file is not None:
                    if video_id not in meta_cache:
                        meta_cache[video_id] = get_video_metadata(video_file, backend=self.backend)
                    meta = meta_cache[video_id]
                    if not meta.is_valid:
                        skipped.append({
                            "line": line_no, "video_id": video_id,
                            "reason": "corrupted_video", "detail": meta.error,
                        })
                        continue
                    duration = meta.duration
                elif self.check_videos and video_file is None:
                    skipped.append({"line": line_no, "video_id": video_id, "reason": "missing_video"})
                    continue

                records.append({
                    "video_id": video_id,
                    "video_path": str(video_file) if video_file else str((self.videos_dir or Path("data/videos/charades_sta")) / f"{video_id}.mp4"),
                    "video_exists": video_exists,
                    "duration": round(float(duration), 4) if duration is not None else None,
                    "query": query,
                    "start": round(start, 4),
                    "end": round(end, 4),
                    "dataset": DATASET_NAME,
                    "split": split,
                })

        return records, skipped
