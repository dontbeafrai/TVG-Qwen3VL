"""CLI entry point for running real Qwen3-VL-2B Baseline TVG inference."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import summarize_predictions
from src.models.inference import TVGPredictor
from src.utils.config import load_config, save_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("run_baseline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TVG-Qwen3VL Baseline inference on real video(s).")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--profile", type=str, default="local", choices=["local", "cloud"])
    parser.add_argument("--video", type=str, default=None, help="Single video file path.")
    parser.add_argument("--query", type=str, default=None, help="Natural language query for single video.")
    parser.add_argument("--gt-start", type=float, default=None, help="Optional GT start time (sec).")
    parser.add_argument("--gt-end", type=float, default=None, help="Optional GT end time (sec).")
    parser.add_argument("--manifest", type=str, default=None, help="JSONL manifest file for batch evaluation.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of manifest samples.")
    parser.add_argument("--adapter", type=str, default=None, help="Optional LoRA adapter path.")
    parser.add_argument("--input-mode", type=str, default=None, choices=["custom_frames", "native_qwen"])
    parser.add_argument("--fps", type=float, default=None, help="Override sampling FPS.")
    parser.add_argument("--max-frames", type=int, default=None, help="Override max sampled frames.")
    parser.add_argument("--max-pixels", type=int, default=None, help="Override max pixels per frame.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    return parser.parse_args()


def load_manifest(path: str | Path, max_samples: int | None = None) -> list[dict]:
    samples = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def main() -> None:
    args = parse_args()
    overrides: dict = {}
    if args.input_mode:
        overrides.setdefault("video", {})["input_mode"] = args.input_mode
    if args.fps is not None:
        overrides.setdefault("video", {})["fps"] = args.fps
    if args.max_frames is not None:
        overrides.setdefault("video", {})["max_frames"] = args.max_frames
    if args.max_pixels is not None:
        overrides.setdefault("video", {})["max_pixels"] = args.max_pixels
    if args.output_dir:
        overrides.setdefault("project", {})["output_dir"] = args.output_dir

    cfg = load_config(args.config, profile=args.profile, overrides=overrides or None)
    set_seed(int(cfg.get("project", {}).get("seed", 42)))

    out_dir = Path(cfg.get("project", {}).get("output_dir", "experiments/baseline"))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "effective_config.yaml")

    if not args.video and not args.manifest:
        raise SystemExit("Provide either --video + --query or --manifest <file.jsonl>.")
    if args.video and not args.query:
        raise SystemExit("--query is required when using --video.")

    predictor = TVGPredictor(cfg, adapter_path=args.adapter)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.video:
        rec = predictor.predict_one(
            video_path=args.video,
            query=args.query,
            gt_start=args.gt_start,
            gt_end=args.gt_end,
            dataset="single_video_smoke",
        )
        out_json = out_dir / f"single_{Path(args.video).stem}_{timestamp}.json"
        out_json.write_text(json.dumps(rec.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n" + "=" * 72)
        print("Baseline Single-Video TVG Result")
        print("=" * 72)
        print(f"Video          : {rec.video_path} (duration={rec.duration:.2f}s)")
        print(f"Query          : {rec.query}")
        print(f"Input Mode     : {rec.input_mode} | frames={rec.num_frames}")
        print(f"Timestamps (s) : {rec.sampled_timestamps}")
        print(f"Raw Output     : {rec.raw_output}")
        print(f"Parsed         : {json.dumps(rec.parsed, ensure_ascii=False)}")
        if rec.gt_start is not None and rec.gt_end is not None:
            print(f"Ground Truth   : [{rec.gt_start:.2f}, {rec.gt_end:.2f}]")
            print(f"tIoU (raw)     : {rec.tiou} | tIoU (clamped): {rec.tiou_clamped}")
        print(f"Latency        : {rec.latency_sec:.2f}s (decode={rec.decode_sec:.2f}s, gen={rec.generate_sec:.2f}s)")
        print(f"Tokens         : prompt={rec.prompt_tokens}, generated={rec.generated_tokens}")
        print(f"Peak VRAM      : alloc={rec.peak_vram_mb:.1f} MB | reserved={rec.peak_reserved_vram_mb:.1f} MB")
        print(f"Saved Result   : {out_json}")
        print("=" * 72)
        return

    samples = load_manifest(args.manifest, max_samples=args.max_samples)
    pred_jsonl = out_dir / f"predictions_{timestamp}.jsonl"
    records = predictor.predict_batch(samples, output_jsonl=pred_jsonl)
    summary = summarize_predictions([r.to_dict() for r in records])
    summary_path = out_dir / f"summary_{timestamp}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info(f"Batch Baseline complete. Summary: {json.dumps(summary, ensure_ascii=False)}")
    logger.info(f"Predictions: {pred_jsonl} | Summary: {summary_path}")


if __name__ == "__main__":
    main()
