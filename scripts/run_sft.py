"""CLI: LoRA SFT on real videos.

Examples:
  python scripts/run_sft.py --profile local --max-train-samples 16 --max-steps 4     # smoke test (6GB GPU)
  python scripts/run_sft.py --profile cloud                                          # full training
  python scripts/run_sft.py --profile cloud --resume checkpoints/sft/checkpoint-400  # resume
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train_sft import run_sft
from src.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft.yaml")
    ap.add_argument("--profile", default="local", choices=["local", "cloud"])
    ap.add_argument("--train-manifest", default=None)
    ap.add_argument("--val-manifest", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--experiment-dir", default=None)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-eval-samples", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    ov: dict = {"data": {}, "training": {}, "project": {}}
    if args.train_manifest:
        ov["data"]["train_manifest"] = args.train_manifest
    if args.val_manifest:
        ov["data"]["val_manifest"] = args.val_manifest
    if args.fps:
        ov["data"]["fps"] = args.fps
    if args.max_steps:
        ov["training"]["max_steps"] = args.max_steps
    if args.output_dir:
        ov["project"]["output_dir"] = args.output_dir
    if args.experiment_dir:
        ov["project"]["experiment_dir"] = args.experiment_dir
    cfg = load_config(args.config, profile=args.profile, overrides=ov)
    run_sft(cfg, resume_from=args.resume, max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples)


if __name__ == "__main__":
    main()
