"""Experiment B / Sampling CLI: compare fixed FPS (0.5 / 1.0 / 2.0 / 4.0) vs coarse-to-fine dynamic sampling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_processor import load_jsonl
from src.evaluation.metrics import summarize_predictions
from src.evaluation.visualize import plot_metric_comparison
from src.models.dynamic_sampler import predict_dynamic_coarse_to_fine
from src.models.inference import TVGPredictor
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("sampling_exp")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare fixed-FPS vs dynamic sampling on real videos.")
    ap.add_argument("--baseline-config", default="configs/baseline.yaml")
    ap.add_argument("--sampling-config", default="configs/sampling.yaml")
    ap.add_argument("--profile", default="local", choices=["local", "cloud"])
    ap.add_argument("--manifest", default="data/splits/charades_sta_test.jsonl")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--modes", nargs="+", default=["0.5", "1.0", "2.0", "dynamic"])
    ap.add_argument("--max-samples", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--output-dir", default="experiments/sampling")
    args = ap.parse_args()

    cfg = load_config(args.baseline_config, profile=args.profile)
    samp_cfg = load_config(args.sampling_config)
    set_seed(int(cfg.get("project", {}).get("seed", 42)))
    if args.max_frames is not None:
        cfg["video"]["max_frames"] = args.max_frames
    dyn_cfg = dict(samp_cfg.get("dynamic", {}))
    if args.profile == "local":
        dyn_cfg["coarse_max_frames"] = min(int(dyn_cfg.get("coarse_max_frames", 12)), 10)
        dyn_cfg["max_total_frames"] = min(int(dyn_cfg.get("max_total_frames", 20)), 20)

    samples = load_jsonl(args.manifest)[: args.max_samples]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = TVGPredictor(cfg, adapter_path=args.adapter)
    comparison: dict[str, dict] = {}

    for mode in args.modes:
        records: list[dict] = []
        mode_tag = f"fps_{mode}" if mode != "dynamic" else "dynamic"
        logger.info(f"Running sampling mode: {mode_tag} ({len(samples)} samples)")
        if mode == "dynamic":
            for s in samples:
                rec = predict_dynamic_coarse_to_fine(
                    predictor, s["video_path"], s["query"], dyn_cfg,
                    video_id=s.get("video_id"), gt_start=s.get("start"), gt_end=s.get("end"),
                    dataset=s.get("dataset", "Charades-STA"),
                )
                records.append(rec)
        else:
            predictor.video_cfg["fps"] = float(mode)
            for s in samples:
                rec_obj = predictor.predict_one(
                    s["video_path"], s["query"],
                    video_id=s.get("video_id"), gt_start=s.get("start"), gt_end=s.get("end"),
                    dataset=s.get("dataset", "Charades-STA"),
                )
                records.append(rec_obj.to_dict())

        pred_path = out_dir / f"predictions_{mode_tag}.jsonl"
        pred_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

        summary = summarize_predictions(records)
        summary["mean_frames"] = round(float(np.mean([r.get("total_frames_processed", r.get("num_frames", 0)) for r in records])), 2)
        summary["max_peak_vram_mb"] = round(float(max(r.get("peak_vram_mb", 0.0) for r in records)), 1)
        comparison[mode_tag] = summary
        logger.info(f"Mode {mode_tag}: {json.dumps(summary)}")

    comp_path = out_dir / "sampling_comparison.json"
    comp_path.write_text(json.dumps({"manifest": args.manifest, "num_samples": len(samples), "modes": comparison},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    plot_metric_comparison(comparison, out_dir / "sampling_comparison.png", title="Frame Sampling Strategy Comparison")
    logger.info(f"Saved sampling comparison -> {comp_path}")


if __name__ == "__main__":
    main()
