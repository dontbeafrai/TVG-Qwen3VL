"""Custom multimodal SFT trainer for Qwen3-VL + LoRA (explicit loop for full control on 6GB..80GB GPUs).

Features: gradient accumulation, bf16 autocast, grad clipping, cosine/linear warmup schedule,
TensorBoard logging, periodic validation (generation + tIoU), LoRA checkpointing, full resume
(adapter + optimizer + scheduler + RNG + step), rope_deltas reset, and explicit LoRA-update verification.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_tiou, summarize_predictions
from src.models.inference import reset_qwen_rope_deltas
from src.models.lora import save_lora_adapter, snapshot_lora_weights, verify_lora_weights_updated
from src.models.prompt import parse_tvg_output
from src.utils.logger import get_logger

logger = get_logger("trainer")


def build_scheduler(optimizer, total_steps: int, warmup_ratio: float, kind: str = "cosine"):
    warmup = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        if kind == "linear":
            return max(0.0, 1.0 - progress)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def move_to_device(batch: dict[str, Any], device) -> dict[str, Any]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def model_inputs(batch: dict[str, Any]) -> dict[str, Any]:
    keys = ("input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids", "labels")
    return {k: batch[k] for k in keys if k in batch}


@torch.no_grad()
def generate_predictions(model, processor, batch: dict[str, Any], max_new_tokens: int = 64) -> list[str]:
    reset_qwen_rope_deltas(model)
    inputs = {k: v for k, v in model_inputs(batch).items() if k != "labels"}
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = out[:, inputs["input_ids"].shape[1]:]
    return [s.strip() for s in processor.batch_decode(trimmed, skip_special_tokens=True)]


class TVGSFTTrainer:
    def __init__(
        self,
        model,
        processor,
        train_loader: DataLoader,
        eval_loader: DataLoader | None,
        cfg: dict[str, Any],
        output_dir: str | Path,
        tb_dir: str | Path | None = None,
    ):
        self.model = model
        self.processor = processor
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.cfg = cfg
        self.tcfg = cfg["training"]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = next(p for p in model.parameters()).device

        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            params, lr=float(self.tcfg["learning_rate"]), weight_decay=float(self.tcfg.get("weight_decay", 0.0))
        )
        self.grad_accum = int(self.tcfg.get("gradient_accumulation_steps", 1))
        epochs = float(self.tcfg.get("num_train_epochs", 1))
        max_steps = self.tcfg.get("max_steps")
        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.grad_accum))
        self.total_steps = int(max_steps) if max_steps else max(1, int(steps_per_epoch * epochs))
        self.scheduler = build_scheduler(
            self.optimizer, self.total_steps, float(self.tcfg.get("warmup_ratio", 0.05)),
            self.tcfg.get("lr_scheduler_type", "cosine"),
        )
        self.use_bf16 = bool(self.tcfg.get("bf16", True)) and torch.cuda.is_available()
        self.global_step = 0
        self.best_metric = -1.0
        self.writer = None
        if tb_dir is not None:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(tb_dir))
        self.history: list[dict[str, Any]] = []

    def save_checkpoint(self, tag: str, extra: dict[str, Any] | None = None) -> Path:
        ckpt = self.output_dir / tag
        save_lora_adapter(self.model, ckpt, extra_meta={"global_step": self.global_step, **(extra or {})})
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "global_step": self.global_step,
                "best_metric": self.best_metric,
                "rng": {
                    "python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            },
            ckpt / "trainer_state.pt",
        )
        (ckpt / "history.json").write_text(json.dumps(self.history, ensure_ascii=False, indent=2), encoding="utf-8")
        self._rotate_checkpoints()
        return ckpt

    def _rotate_checkpoints(self) -> None:
        limit = int(self.tcfg.get("save_total_limit", 3))
        ckpts = sorted(self.output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        for old in ckpts[:-limit] if limit > 0 else []:
            for f in sorted(old.rglob("*"), reverse=True):
                f.unlink() if f.is_file() else f.rmdir()
            old.rmdir()

    def resume(self, ckpt_dir: str | Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        ckpt = Path(ckpt_dir)
        weights = ckpt / "adapter_model.safetensors"
        set_peft_model_state_dict(self.model, load_file(str(weights)))
        state = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.global_step = int(state["global_step"])
        self.best_metric = float(state.get("best_metric", -1.0))
        rng = state.get("rng", {})
        if rng:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if rng.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])
        hist = ckpt / "history.json"
        if hist.exists():
            self.history = json.loads(hist.read_text(encoding="utf-8"))
        logger.info(f"Resumed from {ckpt} at global_step={self.global_step}")

    @torch.no_grad()
    def evaluate(self, max_batches: int | None = None) -> dict[str, Any]:
        if self.eval_loader is None:
            return {}
        self.model.eval()
        records, losses = [], []
        for i, batch in enumerate(self.eval_loader):
            if max_batches is not None and i >= max_batches:
                break
            batch = move_to_device(batch, self.device)
            reset_qwen_rope_deltas(self.model)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                out = self.model(**model_inputs(batch))
            losses.append(float(out.loss.item()))
            gen_batch = self._prompt_only_batch(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                texts = generate_predictions(self.model, self.processor, gen_batch)
            for meta, txt in zip(batch["meta"], texts):
                parsed = parse_tvg_output(txt, duration=meta["duration"])
                tiou = (
                    compute_tiou(parsed.start_time, parsed.end_time, meta["start"], meta["end"])
                    if parsed.time_valid else 0.0
                )
                records.append({**meta, "raw_output": txt, "parsed": parsed.to_dict(), "gt_start": meta["start"],
                                "gt_end": meta["end"], "tiou": round(tiou, 4)})
        self.model.train()
        summary = summarize_predictions(records)
        summary["eval_loss"] = round(float(np.mean(losses)), 5) if losses else None
        return {"summary": summary, "records": records}

    def _prompt_only_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        labels = batch["labels"]
        assert labels.shape[0] == 1, "Generation eval expects eval batch size 1."
        ans_pos = (labels[0] != -100).nonzero()
        cut = int(ans_pos[0].item()) if len(ans_pos) else labels.shape[1]
        out = dict(batch)
        out["input_ids"] = batch["input_ids"][:, :cut]
        out["attention_mask"] = batch["attention_mask"][:, :cut]
        if "mm_token_type_ids" in batch:
            out["mm_token_type_ids"] = batch["mm_token_type_ids"][:, :cut]
        out.pop("labels", None)
        return out

    def train(self) -> dict[str, Any]:
        self.model.train()
        log_every = int(self.tcfg.get("logging_steps", 10))
        eval_every = int(self.tcfg.get("eval_steps", 200))
        save_every = int(self.tcfg.get("save_steps", 200))
        max_grad_norm = float(self.tcfg.get("max_grad_norm", 1.0))
        eval_max_batches = self.tcfg.get("eval_max_batches")

        snapshot = snapshot_lora_weights(self.model)
        update_check: dict[str, Any] | None = None
        micro_step, running_loss, running_tokens = 0, 0.0, 0
        t0 = time.time()
        skip_micro = self.global_step * self.grad_accum
        logger.info(f"SFT start | total_optimizer_steps={self.total_steps} | grad_accum={self.grad_accum}")

        while self.global_step < self.total_steps:
            for batch in self.train_loader:
                if skip_micro > 0:
                    skip_micro -= 1
                    continue
                batch = move_to_device(batch, self.device)
                reset_qwen_rope_deltas(self.model)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    out = self.model(**model_inputs(batch))
                    loss = out.loss / self.grad_accum
                loss.backward()
                running_loss += float(out.loss.item())
                running_tokens += int((batch["labels"] != -100).sum().item())
                micro_step += 1

                if micro_step % self.grad_accum != 0:
                    continue

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], max_grad_norm
                )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

                if update_check is None:
                    update_check = verify_lora_weights_updated(snapshot, self.model)
                    cur_lr = self.scheduler.get_last_lr()[0]
                    logger.info(f"LoRA update check after first step (lr={cur_lr:.2e}): {update_check}")
                    if cur_lr > 0 and not update_check["updated"]:
                        raise RuntimeError("LoRA weights did not change after optimizer step with lr > 0!")
                    del snapshot

                if self.global_step % log_every == 0 or self.global_step == 1:
                    denom = self.grad_accum * (log_every if (self.global_step > 1 and micro_step >= log_every * self.grad_accum) else 1)
                    avg_loss = running_loss / max(1, denom)
                    lr = self.scheduler.get_last_lr()[0]
                    peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
                    rec = {"step": self.global_step, "loss": round(avg_loss, 5), "lr": lr,
                           "grad_norm": round(float(grad_norm), 4), "answer_tokens": running_tokens,
                           "elapsed_sec": round(time.time() - t0, 1), "peak_vram_mb": round(peak, 1)}
                    self.history.append(rec)
                    logger.info(json.dumps(rec))
                    if self.writer:
                        self.writer.add_scalar("train/loss", avg_loss, self.global_step)
                        self.writer.add_scalar("train/lr", lr, self.global_step)
                        self.writer.add_scalar("train/grad_norm", float(grad_norm), self.global_step)
                        self.writer.add_scalar("train/peak_vram_mb", peak, self.global_step)
                    running_loss, running_tokens = 0.0, 0

                if self.eval_loader is not None and self.global_step % eval_every == 0:
                    ev = self.evaluate(max_batches=eval_max_batches)["summary"]
                    ev["step"] = self.global_step
                    self.history.append({"eval": ev})
                    logger.info(f"EVAL step {self.global_step}: {json.dumps(ev)}")
                    if self.writer:
                        for k in ("mean_tiou", "R@0.3", "R@0.5", "R@0.7", "eval_loss", "json_valid_rate"):
                            if ev.get(k) is not None:
                                self.writer.add_scalar(f"eval/{k}", ev[k], self.global_step)
                    metric = ev.get("mean_tiou", -1.0)
                    if metric is not None and metric > self.best_metric:
                        self.best_metric = metric
                        self.save_checkpoint("best", extra={"eval": ev})

                if self.global_step % save_every == 0:
                    self.save_checkpoint(f"checkpoint-{self.global_step}")

                if self.global_step >= self.total_steps:
                    break

        final = self.save_checkpoint("final", extra={"lora_update_check": update_check})
        if self.writer:
            self.writer.flush()
        return {"final_dir": str(final), "global_step": self.global_step,
                "lora_update_check": update_check, "best_mean_tiou": self.best_metric}
