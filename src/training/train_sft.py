"""LoRA SFT pipeline: load Qwen3-VL -> inject verified LoRA -> real video DataLoader -> train -> save."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import TVGDataset
from src.models.lora import apply_lora_to_qwen3_vl, count_trainable_parameters
from src.models.qwen_loader import load_qwen3_vl
from src.training.collator import TVGSFTCollator
from src.training.trainer import TVGSFTTrainer
from src.utils.config import save_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("train_sft")


def build_video_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    d = cfg["data"]
    return {
        "fps": d.get("fps", 1.0), "min_frames": d.get("min_frames", 4), "max_frames": d.get("max_frames", 32),
        "min_pixels": d.get("min_pixels", 16384), "max_pixels": d.get("max_pixels", 128000),
        "cache_enabled": True, "cache_dir": d.get("cache_dir", "data/cache/frames"), "backend": d.get("backend", "auto"),
    }


def run_sft(cfg: dict[str, Any], resume_from: str | None = None, max_train_samples: int | None = None,
            max_eval_samples: int | None = None) -> dict[str, Any]:
    set_seed(int(cfg["project"].get("seed", 42)))
    out_dir = Path(cfg["project"]["output_dir"])
    exp_dir = Path(cfg["project"].get("experiment_dir", "experiments/sft"))
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, exp_dir / "effective_config.yaml")

    model_cfg = dict(cfg["model"])
    model, processor = load_qwen3_vl(model_cfg)
    model.config.use_cache = False
    is_quant = str(model_cfg.get("quantization", "none")).lower() in ("4bit", "8bit")
    if model_cfg.get("gradient_checkpointing", True) and not is_quant:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    model, lora_stats = apply_lora_to_qwen3_vl(model, cfg["lora"], is_quantized=is_quant)
    (exp_dir / "lora_param_stats.json").write_text(json.dumps(lora_stats, indent=2), encoding="utf-8")

    video_cfg = build_video_cfg(cfg)
    prompt_cfg = cfg.get("prompt", {})
    train_ds = TVGDataset(cfg["data"]["train_manifest"], video_cfg, prompt_cfg, max_samples=max_train_samples)
    eval_ds = None
    val_path = cfg["data"].get("val_manifest")
    if val_path and Path(val_path).exists():
        eval_ds = TVGDataset(val_path, video_cfg, prompt_cfg, max_samples=max_eval_samples)
    logger.info(f"Train samples={len(train_ds)} | Eval samples={len(eval_ds) if eval_ds else 0}")

    collator = TVGSFTCollator(processor, train=True)
    nw = int(cfg["data"].get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=int(cfg["training"]["per_device_train_batch_size"]),
                              shuffle=True, collate_fn=collator, num_workers=nw,
                              generator=torch.Generator().manual_seed(int(cfg["project"].get("seed", 42))))
    eval_loader = DataLoader(eval_ds, batch_size=1, shuffle=False, collate_fn=collator, num_workers=nw) if eval_ds else None

    trainer = TVGSFTTrainer(model, processor, train_loader, eval_loader, cfg, out_dir,
                            tb_dir=cfg["project"].get("tensorboard_dir"))
    if resume_from:
        trainer.resume(resume_from)
    result = trainer.train()

    final_eval = trainer.evaluate(max_batches=cfg["training"].get("eval_max_batches")) if eval_loader else {}
    if final_eval:
        with (exp_dir / "final_eval_predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in final_eval["records"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        result["final_eval"] = final_eval["summary"]
    result["trainable_params"] = count_trainable_parameters(model)
    (exp_dir / "train_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                                               encoding="utf-8")
    (exp_dir / "train_history.json").write_text(json.dumps(trainer.history, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    logger.info(f"SFT done: {json.dumps(result, default=str)[:800]}")
    return result
