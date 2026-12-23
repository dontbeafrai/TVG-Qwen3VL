"""LoRA parameter-efficient fine-tuning module tailored for Qwen3-VL-2B-Instruct.

Strictly enforces:
- Freeze Vision Encoder (ViT)
- Freeze Multimodal Projector / Merger
- Freeze Language Backbone weights
- Inject LoRA adapters ONLY into verified target linear attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
- Never silently skip missing target modules!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

logger = get_logger("lora")


def find_verified_lora_targets(
    model: Any,
    target_names: list[str],
    target_scope: str = "language_model",
) -> list[str]:
    """Dynamically scan model Linear layers and return exact full module names matching config.

    Raises RuntimeError if any requested target suffix is absent in the actual model architecture.
    """
    import torch.nn as nn

    linear_types: tuple[type, ...] = (nn.Linear,)
    try:
        import bitsandbytes as bnb

        bnb_types = tuple(
            t for t in (getattr(bnb.nn, "Linear4bit", None), getattr(bnb.nn, "Linear8bitLt", None)) if t is not None
        )
        linear_types = linear_types + bnb_types
    except Exception:
        pass

    found_by_suffix: dict[str, list[str]] = {t: [] for t in target_names}

    for name, module in model.named_modules():
        if not isinstance(module, linear_types):
            continue
        low = name.lower()
        is_vision_or_merger = ("visual" in low or "vision_tower" in low or "merger" in low or "projector" in low)
        if target_scope == "language_model" and is_vision_or_merger:
            continue

        leaf = name.split(".")[-1]
        if leaf in found_by_suffix:
            found_by_suffix[leaf].append(name)

    missing = [t for t, mods in found_by_suffix.items() if len(mods) == 0]
    if missing:
        sample_linear = [
            name for name, m in model.named_modules() if isinstance(m, nn.Linear)
        ][:30]
        raise RuntimeError(
            f"Requested LoRA target modules {missing} were NOT found in scope='{target_scope}'. "
            f"Refusing to silently skip LoRA injection! Sample Linear modules: {sample_linear}"
        )

    matched = sorted({m for mods in found_by_suffix.values() for m in mods})
    logger.info(
        "Verified LoRA targets in scope='%s': %s (total %d Linear layers)",
        target_scope,
        {k: len(v) for k, v in found_by_suffix.items()},
        len(matched),
    )
    return matched


def freeze_non_lora_components(
    model: Any,
    freeze_vision: bool = True,
    freeze_projector: bool = True,
    freeze_lm_backbone: bool = True,
) -> None:
    """Explicitly freeze vision encoder, projector/merger, and base LLM backbone parameters."""
    for name, param in model.named_parameters():
        low = name.lower()
        if "lora_" in low:
            param.requires_grad = True
            continue
        if "visual" in low or "vision_tower" in low:
            if "merger" in low or "projector" in low:
                param.requires_grad = not freeze_projector
            else:
                param.requires_grad = not freeze_vision
        elif "merger" in low or "projector" in low:
            param.requires_grad = not freeze_projector
        else:
            param.requires_grad = not freeze_lm_backbone


def count_trainable_parameters(model: Any) -> dict[str, Any]:
    """Return detailed parameter breakdown across Vision / Projector / LoRA / LM-backbone."""
    buckets = {
        "vision_encoder": {"total": 0, "trainable": 0},
        "projector_merger": {"total": 0, "trainable": 0},
        "lora_adapters": {"total": 0, "trainable": 0},
        "lm_backbone": {"total": 0, "trainable": 0},
    }
    for name, param in model.named_parameters():
        n = param.numel()
        t = n if param.requires_grad else 0
        low = name.lower()
        if "lora_" in low:
            key = "lora_adapters"
        elif "merger" in low or "projector" in low:
            key = "projector_merger"
        elif "visual" in low or "vision_tower" in low:
            key = "vision_encoder"
        else:
            key = "lm_backbone"
        buckets[key]["total"] += n
        buckets[key]["trainable"] += t

    total = sum(b["total"] for b in buckets.values())
    trainable = sum(b["trainable"] for b in buckets.values())
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_ratio_pct": round(100.0 * trainable / max(total, 1), 4),
        "breakdown": buckets,
    }


def apply_lora_to_qwen3_vl(model: Any, lora_cfg: dict[str, Any], is_quantized: bool = False):
    """Apply PEFT LoRA strictly to verified Qwen3-VL language-model attention projections."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    target_names = list(lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))
    target_scope = lora_cfg.get("target_scope", "language_model")

    # Resolve full module paths BEFORE wrapping so vision tower layers with same suffix are never touched
    verified_full_names = find_verified_lora_targets(model, target_names=target_names, target_scope=target_scope)

    if is_quantized:
        logger.info("Preparing quantized model for k-bit LoRA training (gradient checkpointing aware).")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=verified_full_names,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_config)

    freeze_non_lora_components(
        peft_model,
        freeze_vision=bool(lora_cfg.get("freeze_vision_encoder", True)),
        freeze_projector=bool(lora_cfg.get("freeze_projector", True)),
        freeze_lm_backbone=bool(lora_cfg.get("freeze_lm_backbone", True)),
    )

    stats = count_trainable_parameters(peft_model)
    if stats["breakdown"]["lora_adapters"]["trainable"] == 0:
        raise RuntimeError("LoRA injection resulted in 0 trainable LoRA parameters!")
    if lora_cfg.get("freeze_vision_encoder", True) and stats["breakdown"]["vision_encoder"]["trainable"] > 0:
        raise RuntimeError("Vision encoder parameters are unexpectedly trainable!")
    if lora_cfg.get("freeze_projector", True) and stats["breakdown"]["projector_merger"]["trainable"] > 0:
        raise RuntimeError("Projector/merger parameters are unexpectedly trainable!")

    logger.info(
        "LoRA ready | total=%s | trainable=%s (%.4f%%) | vision_trainable=%d | projector_trainable=%d",
        f"{stats['total_params']:,}",
        f"{stats['trainable_params']:,}",
        stats["trainable_ratio_pct"],
        stats["breakdown"]["vision_encoder"]["trainable"],
        stats["breakdown"]["projector_merger"]["trainable"],
    )
    return peft_model, stats


def snapshot_lora_weights(model: Any) -> dict[str, Any]:
    """Capture a lightweight CPU snapshot of LoRA weights to verify gradient updates occurred."""
    import torch

    snap = {}
    for name, param in model.named_parameters():
        if "lora_" in name.lower() and param.requires_grad:
            snap[name] = param.detach().float().cpu().clone()
    return snap


def verify_lora_weights_updated(before: dict[str, Any], model: Any, atol: float = 1e-8) -> dict[str, Any]:
    """Verify at least one LoRA parameter changed after an optimizer step."""
    import torch

    changed = 0
    max_delta = 0.0
    for name, prev in before.items():
        param = dict(model.named_parameters()).get(name)
        if param is None:
            continue
        delta = float((param.detach().float().cpu() - prev).abs().max().item())
        if delta > atol:
            changed += 1
        if delta > max_delta:
            max_delta = delta
    return {"checked_tensors": len(before), "changed_tensors": changed, "max_abs_delta": max_delta, "updated": changed > 0}


def save_lora_adapter(model: Any, output_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> Path:
    import json

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    if extra_meta is not None:
        (out / "tvg_adapter_meta.json").write_text(
            json.dumps(extra_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    logger.info(f"Saved LoRA adapter to {out}")
    return out
