"""Multimodal Video GRPO Reinforcement Learning trainer for Qwen3-VL + LoRA.

Key engineering properties:
1. True multimodal video input: every rollout and policy/reference log-prob forward pass feeds
   real decoded `pixel_values_videos`, `video_grid_thw`, and PTS-accurate `<t seconds>` tokens.
2. Memory-efficient dual-adapter reference policy: instead of loading two copies of the 2B model,
   loads the SFT LoRA twice into PEFT as `"policy"` (trainable) and `"ref"` (frozen) — adding
   only ~20 MB VRAM for exact KL regularization against the SFT policy!
   (If no SFT adapter is provided, `"ref"` uses `disable_adapter()` = base Qwen3-VL policy.)
3. Resets `rope_deltas = None` before every multimodal forward/generation pass to avoid
   Qwen3-VL M-RoPE cache mismatch between generation and training.
4. Supports all 3 reward ablation schemes (`iou_only`, `iou_boundary`, `composite`) via YAML config.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.data.dataset import TVGDataset
from src.evaluation.metrics import compute_tiou, summarize_predictions
from src.models.inference import reset_qwen_rope_deltas
from src.models.lora import (
    apply_lora_to_qwen3_vl,
    count_trainable_parameters,
    save_lora_adapter,
    snapshot_lora_weights,
    verify_lora_weights_updated,
)
from src.models.prompt import parse_tvg_output
from src.models.qwen_loader import load_qwen3_vl
from src.training.reward import compute_group_rewards_and_advantages
from src.training.train_sft import build_video_cfg
from src.training.trainer import build_scheduler
from src.utils.config import save_config
from src.utils.device import cleanup_memory
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("train_grpo")


def _build_prompt_inputs(processor: Any, item: dict[str, Any], device) -> dict[str, Any]:
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": item["prompt"]}]}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    decoded = item["decoded"]
    proc_kwargs: dict[str, Any] = {
        "text": [prompt_text],
        "videos": [decoded.frames],
        "video_metadata": [decoded.to_qwen_video_metadata()],
        "do_sample_frames": False,
        "do_resize": False,
        "cap_pixels_per_frame": False,
        "return_tensors": "pt",
    }
    try:
        inputs = processor(**proc_kwargs)
    except TypeError:
        proc_kwargs.pop("cap_pixels_per_frame", None)
        inputs = processor(**proc_kwargs)
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}


def _compute_completion_logprobs(
    model: Any,
    prompt_inputs: dict[str, Any],
    completion_ids: torch.Tensor,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Compute per-token log P(y_t | y_<t, video, query) for completion_ids shape (1, L_comp)."""
    reset_qwen_rope_deltas(model)
    prompt_ids = prompt_inputs["input_ids"]
    prompt_len = prompt_ids.shape[1]
    comp_len = completion_ids.shape[1]
    full_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    full_mask = torch.ones_like(full_ids)

    fwd_kwargs: dict[str, Any] = {
        "input_ids": full_ids,
        "attention_mask": full_mask,
        "use_cache": False,
    }
    for k in ("pixel_values_videos", "video_grid_thw"):
        if k in prompt_inputs:
            fwd_kwargs[k] = prompt_inputs[k]
    if "mm_token_type_ids" in prompt_inputs:
        comp_mm = torch.zeros_like(completion_ids, dtype=prompt_inputs["mm_token_type_ids"].dtype)
        fwd_kwargs["mm_token_type_ids"] = torch.cat([prompt_inputs["mm_token_type_ids"], comp_mm], dim=1)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(**fwd_kwargs).logits

    shift_logits = logits[:, prompt_len - 1 : prompt_len + comp_len - 1, :].float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.squeeze(0)


def _setup_policy_and_ref_model(cfg: dict[str, Any]):
    """Load Qwen3-VL + SFT adapter (if present) with trainable 'policy' adapter and frozen 'ref' adapter."""
    from peft import PeftModel

    model_cfg = dict(cfg["model"])
    sft_path = model_cfg.get("sft_adapter_path")
    has_sft = bool(sft_path and Path(sft_path).exists() and (Path(sft_path) / "adapter_config.json").exists())
    is_quant = str(model_cfg.get("quantization", "none")).lower() in ("4bit", "8bit")

    base_model, processor = load_qwen3_vl(model_cfg)
    base_model.config.use_cache = False
    if model_cfg.get("gradient_checkpointing", True) and not is_quant:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    if has_sft:
        logger.info(f"Initializing GRPO policy & frozen ref adapters from SFT checkpoint: {sft_path}")
        if is_quant:
            from peft import prepare_model_for_kbit_training

            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
        model = PeftModel.from_pretrained(base_model, sft_path, adapter_name="policy", is_trainable=True)
        model.load_adapter(sft_path, adapter_name="ref", is_trainable=False)
        model.set_adapter("policy")
        has_ref_adapter = True
    else:
        logger.warning(
            f"SFT adapter not found at '{sft_path}'; initializing fresh LoRA policy and using base Qwen3-VL as ref."
        )
        model, _ = apply_lora_to_qwen3_vl(base_model, cfg["lora"], is_quantized=is_quant)
        has_ref_adapter = False

    for name, p in model.named_parameters():
        if has_ref_adapter:
            p.requires_grad = ("lora_" in name.lower()) and (".policy." in name or name.endswith(".policy"))
        else:
            p.requires_grad = "lora_" in name.lower()

    stats = count_trainable_parameters(model)
    logger.info(
        f"GRPO model ready | trainable={stats['trainable_params']:,} ({stats['trainable_ratio_pct']:.4f}%) | "
        f"ref_mode={'sft_ref_adapter' if has_ref_adapter else 'base_model'}"
    )
    return model, processor, has_ref_adapter, stats


def run_grpo(
    cfg: dict[str, Any],
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> dict[str, Any]:
    set_seed(int(cfg["project"].get("seed", 42)))
    out_dir = Path(cfg["project"]["output_dir"])
    exp_dir = Path(cfg["project"].get("experiment_dir", "experiments/grpo"))
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, exp_dir / "effective_config.yaml")

    model, processor, has_ref_adapter, param_stats = _setup_policy_and_ref_model(cfg)
    device = next(model.parameters()).device
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    video_cfg = build_video_cfg(cfg)
    prompt_cfg = cfg.get("prompt", {})
    train_ds = TVGDataset(cfg["data"]["train_manifest"], video_cfg, prompt_cfg, max_samples=max_train_samples)
    eval_ds = None
    val_path = cfg["data"].get("val_manifest")
    if val_path and Path(val_path).exists():
        eval_ds = TVGDataset(val_path, video_cfg, prompt_cfg, max_samples=max_eval_samples)

    gcfg = cfg["grpo"]
    rcfg = cfg["reward"]
    group_size = int(gcfg.get("group_size", 4))
    grad_accum = int(gcfg.get("gradient_accumulation_steps", 4))
    beta_kl = float(gcfg.get("beta_kl", 0.04))
    eps_clip = float(gcfg.get("epsilon_clip", 0.2))
    max_comp_len = int(gcfg.get("max_completion_length", 96))
    temperature = float(gcfg.get("temperature", 0.9))
    top_p = float(gcfg.get("top_p", 0.95))
    max_grad_norm = float(gcfg.get("max_grad_norm", 1.0))

    epochs = int(gcfg.get("num_train_epochs", 1))
    max_steps = gcfg.get("max_steps")
    steps_per_epoch = max(1, math.ceil(len(train_ds) / grad_accum))
    total_steps = int(max_steps) if max_steps else max(1, steps_per_epoch * epochs)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("GRPO found zero trainable policy parameters!")
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(gcfg.get("learning_rate", 2e-5)),
        weight_decay=float(gcfg.get("weight_decay", 0.01)),
    )
    scheduler = build_scheduler(optimizer, total_steps, float(gcfg.get("warmup_ratio", 0.05)), "cosine")

    writer = None
    if cfg["project"].get("tensorboard_dir"):
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(cfg["project"]["tensorboard_dir"]))

    scheme = rcfg.get("scheme", "composite")
    weights = rcfg.get("weights") if scheme == "composite" else None
    invalid_penalty = float(rcfg.get("invalid_penalty", -0.5))
    duplicate_penalty = float(rcfg.get("duplicate_penalty", 0.05))
    adv_eps = float(gcfg.get("advantage_eps", 1e-4))

    snapshot = snapshot_lora_weights(model)
    update_check: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    rollout_logs: list[dict[str, Any]] = []
    global_step = 0
    micro = 0
    t0 = time.time()

    indices = list(range(len(train_ds)))
    rng = np.random.default_rng(int(cfg["project"].get("seed", 42)))

    logger.info(
        f"GRPO start | samples={len(train_ds)} | G={group_size} | scheme={scheme} | "
        f"beta_kl={beta_kl} | total_steps={total_steps} | grad_accum={grad_accum}"
    )

    while global_step < total_steps:
        rng.shuffle(indices)
        for idx in indices:
            item = train_ds[int(idx)]
            if item.get("start") is None or item.get("end") is None:
                continue

            prompt_inputs = _build_prompt_inputs(processor, item, device)
            prompt_len = prompt_inputs["input_ids"].shape[1]

            # 1) Rollout G candidates from current policy (real video visual tokens)
            model.eval()
            if has_ref_adapter:
                model.set_adapter("policy")
            model.config.use_cache = True

            comp_id_list: list[torch.Tensor] = []
            comp_texts: list[str] = []
            with torch.no_grad():
                for _ in range(group_size):
                    reset_qwen_rope_deltas(model)
                    gen = model.generate(
                        **prompt_inputs,
                        max_new_tokens=max_comp_len,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                    )
                    c_ids = gen[:, prompt_len:].detach().clone()
                    if c_ids.shape[1] == 0:
                        continue
                    comp_id_list.append(c_ids)
                    comp_texts.append(processor.batch_decode(c_ids, skip_special_tokens=True)[0].strip())

            model.config.use_cache = False
            if not comp_id_list:
                continue

            # 2) Compute temporal-boundary-aware rewards & group-normalized advantages
            breakdowns, advantages = compute_group_rewards_and_advantages(
                completions=comp_texts,
                gt_start=float(item["start"]),
                gt_end=float(item["end"]),
                duration=float(item["duration"]),
                scheme=scheme,
                weights=weights,
                invalid_penalty=invalid_penalty,
                duplicate_penalty=duplicate_penalty,
                advantage_eps=adv_eps,
            )

            # 3) Reference & old-policy log-probs (no grad)
            ref_logps: list[torch.Tensor] = []
            old_logps: list[torch.Tensor] = []
            with torch.no_grad():
                for c_ids in comp_id_list:
                    old_logps.append(_compute_completion_logprobs(model, prompt_inputs, c_ids, use_bf16=use_bf16).detach())
                if has_ref_adapter:
                    model.set_adapter("ref")
                    for c_ids in comp_id_list:
                        ref_logps.append(_compute_completion_logprobs(model, prompt_inputs, c_ids, use_bf16=use_bf16).detach())
                    model.set_adapter("policy")
                else:
                    with model.disable_adapter():
                        for c_ids in comp_id_list:
                            ref_logps.append(_compute_completion_logprobs(model, prompt_inputs, c_ids, use_bf16=use_bf16).detach())

            # 4) Policy gradient + KL penalty over each candidate in the group
            model.train()
            sample_loss_val = 0.0
            sample_kl_val = 0.0
            for c_ids, old_lp, ref_lp, adv in zip(comp_id_list, old_logps, ref_logps, advantages):
                cur_lp = _compute_completion_logprobs(model, prompt_inputs, c_ids, use_bf16=use_bf16)
                log_ratio = cur_lp - old_lp
                ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                adv_t = torch.tensor(float(adv), device=device, dtype=torch.float32)

                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv_t
                pg_loss = -torch.minimum(surr1, surr2)

                kl_diff = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                per_tok_kl = torch.exp(kl_diff) - kl_diff - 1.0

                cand_loss = (pg_loss + beta_kl * per_tok_kl).mean() / (len(comp_id_list) * grad_accum)
                cand_loss.backward()
                sample_loss_val += float(cand_loss.item()) * grad_accum
                sample_kl_val += float(per_tok_kl.mean().item()) / len(comp_id_list)

            micro += 1
            mean_r = float(np.mean([b.total_reward for b in breakdowns]))
            mean_iou = float(np.mean([b.r_iou for b in breakdowns]))
            valid_rate = float(np.mean([1.0 if b.time_valid else 0.0 for b in breakdowns]))
            rollout_logs.append({
                "video_id": item["video_id"], "query": item["query"],
                "gt": [item["start"], item["end"]], "duration": item["duration"],
                "mean_reward": round(mean_r, 4), "mean_iou": round(mean_iou, 4),
                "valid_rate": round(valid_rate, 4),
                "candidates": [b.to_dict() for b in breakdowns],
                "advantages": [round(float(a), 4) for a in advantages],
            })

            if micro % grad_accum != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if update_check is None:
                update_check = verify_lora_weights_updated(snapshot, model)
                logger.info(f"GRPO LoRA update check: {update_check}")
                del snapshot

            peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0
            rec = {
                "step": global_step,
                "loss": round(sample_loss_val, 5),
                "mean_reward": round(mean_r, 4),
                "mean_iou": round(mean_iou, 4),
                "valid_rate": round(valid_rate, 4),
                "kl": round(sample_kl_val, 5),
                "grad_norm": round(float(grad_norm), 4),
                "lr": scheduler.get_last_lr()[0],
                "peak_vram_mb": round(peak, 1),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            logger.info(json.dumps(rec))
            if writer:
                for k in ("loss", "mean_reward", "mean_iou", "valid_rate", "kl", "grad_norm"):
                    writer.add_scalar(f"grpo/{k}", rec[k], global_step)

            if global_step % int(gcfg.get("save_steps", 100)) == 0:
                if has_ref_adapter:
                    model.set_adapter("policy")
                save_lora_adapter(model, out_dir / f"checkpoint-{global_step}",
                                  extra_meta={"step": global_step, "scheme": scheme})

            if global_step % 5 == 0:
                cleanup_memory()
            if global_step >= total_steps:
                break

    if has_ref_adapter:
        model.set_adapter("policy")
        model.delete_adapter("ref")
    final_dir = save_lora_adapter(model, out_dir / "final", extra_meta={"global_step": global_step, "scheme": scheme})

    eval_summary = None
    if eval_ds is not None:
        model.eval()
        model.config.use_cache = True
        eval_recs = []
        limit = min(len(eval_ds), int(gcfg.get("eval_max_samples", len(eval_ds))))
        for i in range(limit):
            it = eval_ds[i]
            p_in = _build_prompt_inputs(processor, it, device)
            with torch.inference_mode():
                reset_qwen_rope_deltas(model)
                gen = model.generate(**p_in, max_new_tokens=max_comp_len, do_sample=False)
            txt = processor.batch_decode(gen[:, p_in["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            parsed = parse_tvg_output(txt, duration=it["duration"])
            tiou = compute_tiou(parsed.start_time, parsed.end_time, it["start"], it["end"]) if parsed.time_valid else 0.0
            eval_recs.append({
                "video_id": it["video_id"], "query": it["query"], "duration": it["duration"],
                "raw_output": txt, "parsed": parsed.to_dict(), "gt_start": it["start"], "gt_end": it["end"],
                "tiou": round(tiou, 4),
            })
        eval_summary = summarize_predictions(eval_recs)
        (exp_dir / "eval_predictions.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_recs) + "\n", encoding="utf-8"
        )

    result = {
        "final_dir": str(final_dir),
        "global_step": global_step,
        "scheme": scheme,
        "group_size": group_size,
        "lora_update_check": update_check,
        "param_stats": param_stats,
        "eval_summary": eval_summary,
    }
    (exp_dir / "grpo_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (exp_dir / "grpo_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (exp_dir / "rollout_samples.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rollout_logs[:50]) + "\n", encoding="utf-8"
    )
    if writer:
        writer.flush()
    logger.info(f"GRPO complete: {json.dumps(result, default=str)[:800]}")
    return result
