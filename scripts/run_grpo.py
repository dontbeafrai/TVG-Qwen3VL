"""CLI entry point for Multimodal Video GRPO training & reward ablation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.train_grpo import run_grpo
from src.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description="Run multimodal video GRPO on Qwen3-VL + LoRA.")
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--profile", default="local", choices=["local", "cloud"])
    ap.add_argument("--scheme", default=None, choices=["iou_only", "iou_boundary", "composite"])
    ap.add_argument("--sft-adapter", default=None, help="Path to SFT LoRA adapter.")
    ap.add_argument("--train-manifest", default=None)
    ap.add_argument("--val-manifest", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--experiment-dir", default=None)
    ap.add_argument("--group-size", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-eval-samples", type=int, default=None)
    args = ap.parse_args()

    ov: dict = {"model": {}, "reward": {}, "grpo": {}, "data": {}, "project": {}}
    if args.scheme:
        ov["reward"]["scheme"] = args.scheme
    if args.sft_adapter:
        ov["model"]["sft_adapter_path"] = args.sft_adapter
    if args.train_manifest:
        ov["data"]["train_manifest"] = args.train_manifest
    if args.val_manifest:
        ov["data"]["val_manifest"] = args.val_manifest
    if args.group_size:
        ov["grpo"]["group_size"] = args.group_size
    if args.max_steps:
        ov["grpo"]["max_steps"] = args.max_steps
    if args.grad_accum:
        ov["grpo"]["gradient_accumulation_steps"] = args.grad_accum
    if args.output_dir:
        ov["project"]["output_dir"] = args.output_dir
    if args.experiment_dir:
        ov["project"]["experiment_dir"] = args.experiment_dir

    cfg = load_config(args.config, profile=args.profile, overrides=ov)
    run_grpo(cfg, max_train_samples=args.max_train_samples, max_eval_samples=args.max_eval_samples)


if __name__ == "__main__":
    main()
