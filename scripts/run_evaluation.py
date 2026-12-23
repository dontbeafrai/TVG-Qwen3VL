"""CLI script for standalone evaluation, breakdown analysis, CSV/JSON export, and plotting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_processor import load_jsonl
from src.evaluation.evaluate import evaluate_prediction_records, export_evaluation_outputs
from src.evaluation.visualize import plot_timeline_comparison


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate TVG predictions JSONL and export reports & plots.")
    ap.add_argument("--predictions", required=True, help="Path to predictions .jsonl file.")
    ap.add_argument("--output-dir", default="experiments/evaluation")
    ap.add_argument("--prefix", default="eval")
    ap.add_argument("--use-clamped", action="store_true")
    args = ap.parse_args()

    records = load_jsonl(args.predictions)
    report = evaluate_prediction_records(records, use_clamped=args.use_clamped)
    paths = export_evaluation_outputs(report, args.output_dir, prefix=args.prefix)
    plot_path = plot_timeline_comparison(
        report["per_sample"], Path(args.output_dir) / f"{args.prefix}_timeline.png",
        title=f"TVG Predictions vs GT ({args.prefix})",
    )
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2))
    print("Exported:", {**paths, "timeline_plot": str(plot_path)})


if __name__ == "__main__":
    main()
