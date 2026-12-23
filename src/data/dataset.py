"""PyTorch Dataset wrapper for unified TVG JSONL manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from src.data.data_processor import load_jsonl
from src.data.frame_sampler import sample_fixed_fps
from src.models.prompt import build_tvg_prompt, format_target_json


class TVGDataset(Dataset):
    """Loads unified TVG JSONL records with on-demand cached frame sampling."""

    def __init__(
        self,
        manifest_path: str | Path,
        video_cfg: dict[str, Any] | None = None,
        prompt_cfg: dict[str, Any] | None = None,
        require_video_exists: bool = True,
        max_samples: int | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.video_cfg = video_cfg or {}
        self.prompt_cfg = prompt_cfg or {}

        records = load_jsonl(self.manifest_path)
        if require_video_exists:
            records = [r for r in records if Path(r["video_path"]).exists()]
        if max_samples is not None:
            records = records[:max_samples]
        if not records:
            raise ValueError(f"No valid records loaded from {self.manifest_path}")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        decoded = sample_fixed_fps(
            video_path=rec["video_path"],
            fps=float(self.video_cfg.get("fps", 1.0)),
            min_frames=int(self.video_cfg.get("min_frames", 4)),
            max_frames=int(self.video_cfg.get("max_frames", 32)),
            min_pixels=int(self.video_cfg.get("min_pixels", 16384)),
            max_pixels=int(self.video_cfg.get("max_pixels", 128000)),
            backend=self.video_cfg.get("backend", "auto"),
            cache_enabled=bool(self.video_cfg.get("cache_enabled", True)),
            cache_dir=self.video_cfg.get("cache_dir", "data/cache/frames"),
        )
        prompt = build_tvg_prompt(
            query=rec["query"],
            duration=decoded.metadata.duration,
            timestamps=decoded.timestamps,
            language=self.prompt_cfg.get("language", "zh"),
            include_duration_hint=bool(self.prompt_cfg.get("include_duration_hint", True)),
            include_frame_timestamps=bool(self.prompt_cfg.get("include_frame_timestamps", True)),
        )
        target_text = None
        if rec.get("start") is not None and rec.get("end") is not None:
            target_text = format_target_json(rec["start"], rec["end"], precision=2)

        return {
            "video_id": rec["video_id"],
            "video_path": rec["video_path"],
            "query": rec["query"],
            "duration": decoded.metadata.duration,
            "start": rec.get("start"),
            "end": rec.get("end"),
            "dataset": rec.get("dataset", "unknown"),
            "decoded": decoded,
            "prompt": prompt,
            "target_text": target_text,
        }
