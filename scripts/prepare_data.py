"""CLI script to parse, validate, deduplicate, split, and export TVG datasets into unified JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.activitynet_parser import ActivityNetParser
from src.data.charades_parser import CharadesParser
from src.data.data_processor import (
    compute_dataset_stats,
    export_jsonl,
    validate_and_clean_records,
    verify_no_video_leakage,
    video_level_train_val_split,
)
from src.data.qvhighlights_parser import QVHighlightsParser
from src.utils.logger import get_logger

logger = get_logger("prepare_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Charades-STA, ActivityNet Captions, or QVHighlights.")
    parser.add_argument("--dataset", required=True, choices=["charades_sta", "activitynet", "qvhighlights"])
    parser.add_argument("--annotation", required=True, help="Path to official annotation file.")
    parser.add_argument("--split", required=True, help="Split label (train / val / test / val_1 / val_2).")
    parser.add_argument("--videos-dir", default=None, help="Directory containing video files.")
    parser.add_argument("--durations-csv", default=None, help="Optional Charades_v1_*.csv for durations.")
    parser.add_argument("--output-dir", default="data/splits", help="Output directory for JSONL splits and stats.")
    parser.add_argument("--skip-video-check", action="store_true", help="Parse annotations even before videos are downloaded.")
    parser.add_argument("--val-ratio", type=float, default=0.0, help="If >0 on official train split, carve video-level val split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-missing-gt", action="store_true", help="Allow test splits without GT timestamps (e.g. QVHighlights test).")
    parser.add_argument("--single-window-only", action="store_true", help="QVHighlights: keep only single-window queries.")
    parser.add_argument("--backend", default="auto", choices=["auto", "av", "decord", "cv2"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_videos = not args.skip_video_check

    if args.dataset == "charades_sta":
        parser_obj = CharadesParser(
            videos_dir=args.videos_dir,
            durations_csv=args.durations_csv,
            check_videos=check_videos,
            backend=args.backend,
        )
    elif args.dataset == "activitynet":
        parser_obj = ActivityNetParser(
            videos_dir=args.videos_dir,
            check_videos=check_videos,
            backend=args.backend,
        )
    else:
        parser_obj = QVHighlightsParser(
            videos_dir=args.videos_dir,
            check_videos=check_videos,
            backend=args.backend,
            single_window_only=args.single_window_only,
        )

    raw_records, parse_skipped = parser_obj.parse(args.annotation, split=args.split)
    logger.info(f"Parsed {len(raw_records)} raw records (skipped during parse: {len(parse_skipped)})")

    cleaned, clean_dropped = validate_and_clean_records(
        raw_records,
        allow_missing_gt=args.allow_missing_gt,
    )
    all_dropped = parse_skipped + clean_dropped

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{args.split}"

    if args.val_ratio > 0:
        if args.split.lower() != "train":
            raise SystemExit("--val-ratio can ONLY be used on the official 'train' split (never mix official test).")
        train_recs, val_recs = video_level_train_val_split(cleaned, val_ratio=args.val_ratio, seed=args.seed)
        overlaps = verify_no_video_leakage({"train": train_recs, "val": val_recs})
        assert not overlaps, f"Video leakage detected: {overlaps}"

        tr_path = export_jsonl(train_recs, out_dir / f"{args.dataset}_train.jsonl")
        va_path = export_jsonl(val_recs, out_dir / f"{args.dataset}_val.jsonl")
        stats = {
            "dataset": args.dataset,
            "source_annotation": str(args.annotation),
            "video_check_enabled": check_videos,
            "leakage_check": overlaps,
            "train": compute_dataset_stats(train_recs),
            "val": compute_dataset_stats(val_recs),
            "dropped_total": len(all_dropped),
            "dropped_breakdown": compute_dataset_stats([], dropped=all_dropped)["dropped_reasons"],
        }
        stats_path = out_dir / f"{args.dataset}_train_val_stats.json"
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"Exported train -> {tr_path} ({len(train_recs)}) | val -> {va_path} ({len(val_recs)})")
        logger.info(f"Stats saved -> {stats_path}")
        return

    out_path = export_jsonl(cleaned, out_dir / f"{stem}.jsonl")
    stats = compute_dataset_stats(cleaned, dropped=all_dropped)
    stats["dataset"] = args.dataset
    stats["split"] = args.split
    stats["source_annotation"] = str(args.annotation)
    stats["video_check_enabled"] = check_videos
    stats_path = out_dir / f"{stem}_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(f"Exported {len(cleaned)} records -> {out_path}")
    logger.info(f"Stats saved -> {stats_path}: {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
