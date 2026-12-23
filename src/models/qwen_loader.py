"""Official Qwen3-VL-2B-Instruct model & processor loader with architecture inspection."""

from __future__ import annotations

import inspect
from typing import Any

from src.utils.device import resolve_torch_dtype
from src.utils.logger import get_logger

logger = get_logger("qwen_loader")


def inspect_qwen3_vl_modules(model: Any) -> dict[str, Any]:
    """Dynamically inspect real submodule names to verify vision encoder, projector, and LLM LoRA targets."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    vision_modules: list[str] = []
    projector_modules: list[str] = []
    lm_attn_targets: dict[str, list[str]] = {"q_proj": [], "k_proj": [], "v_proj": [], "o_proj": []}
    vision_attn_targets: list[str] = []
    top_children = [name for name, _ in model.named_children()]

    for name, module in model.named_modules():
        cls_name = type(module).__name__
        low = name.lower()
        if ("visual" in low or "vision" in low) and "merger" not in low:
            if len(vision_modules) < 10:
                vision_modules.append(f"{name} ({cls_name})")
            if any(k in low for k in ("qkv", "q_proj", "k_proj", "v_proj", "proj")):
                vision_attn_targets.append(name)
        elif "merger" in low or "projector" in low:
            if len(projector_modules) < 10:
                projector_modules.append(f"{name} ({cls_name})")
        else:
            for suffix in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if name.endswith(f".{suffix}") or name == suffix:
                    lm_attn_targets[suffix].append(name)

    return {
        "model_class": type(model).__name__,
        "top_children": top_children,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "sample_vision_modules": vision_modules[:6],
        "sample_projector_modules": projector_modules[:6],
        "lm_attention_counts": {k: len(v) for k, v in lm_attn_targets.items()},
        "lm_attention_examples": {k: v[:2] for k, v in lm_attn_targets.items()},
        "vision_attention_count": len(vision_attn_targets),
    }


def _build_quantization_config(model_cfg: dict[str, Any]):
    quant = str(model_cfg.get("quantization", "none")).lower()
    if quant in ("none", "false", "null", ""):
        return None

    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise ImportError(
            f"Quantization '{quant}' requested, but bitsandbytes/BitsAndBytesConfig is unavailable."
        ) from exc

    if quant == "4bit":
        compute_dtype = resolve_torch_dtype(model_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=compute_dtype,
        )
    if quant == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)

    raise ValueError(f"Unsupported quantization mode: {quant}. Choose none | 4bit | 8bit.")


def load_qwen3_vl(
    model_cfg: dict[str, Any],
    adapter_path: str | None = None,
    merge_adapter: bool = False,
):
    """Load official Qwen3VLForConditionalGeneration and AutoProcessor."""
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelCls
        logger.warning(
            "Qwen3VLForConditionalGeneration not found directly; falling back to AutoModelForImageTextToText."
        )

    model_source = model_cfg.get("local_path") or model_cfg.get("model_id", "Qwen/Qwen3-VL-2B-Instruct")
    cache_dir = model_cfg.get("cache_dir")
    attn_impl = model_cfg.get("attn_implementation", "sdpa")
    device_map = model_cfg.get("device_map", "auto")
    dtype_val = resolve_torch_dtype(model_cfg.get("dtype", "bfloat16"))
    quant_cfg = _build_quantization_config(model_cfg)

    logger.info(
        f"Loading Qwen3-VL model from '{model_source}' "
        f"(dtype={dtype_val}, quantization={model_cfg.get('quantization', 'none')}, "
        f"attn={attn_impl}, device_map={device_map})"
    )

    load_kwargs: dict[str, Any] = {
        "device_map": device_map if torch.cuda.is_available() else "cpu",
        "low_cpu_mem_usage": bool(model_cfg.get("low_cpu_mem_usage", True)),
        "cache_dir": cache_dir,
    }

    # Transformers 4.57+/5.x prefers `dtype=` over deprecated `torch_dtype=`
    sig_params = inspect.signature(ModelCls.from_pretrained).parameters
    if "dtype" in sig_params:
        load_kwargs["dtype"] = dtype_val
    else:
        load_kwargs["torch_dtype"] = dtype_val
    # Transformers 5.x accepts `use_kernels` via **kwargs and enables Hub `kernels` download by default
    load_kwargs["use_kernels"] = bool(model_cfg.get("use_kernels", False))

    if attn_impl:
        load_kwargs["attn_implementation"] = attn_impl
    if quant_cfg is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit/8-bit bitsandbytes quantization requires a CUDA GPU.")
        load_kwargs["quantization_config"] = quant_cfg

    model = ModelCls.from_pretrained(model_source, **load_kwargs)
    processor = AutoProcessor.from_pretrained(model_source, cache_dir=cache_dir)

    if adapter_path:
        from peft import PeftModel

        logger.info(f"Loading LoRA adapter from '{adapter_path}' (merge={merge_adapter})")
        model = PeftModel.from_pretrained(model, adapter_path)
        if merge_adapter:
            model = model.merge_and_unload()

    info = inspect_qwen3_vl_modules(model)
    logger.info(
        f"Loaded {info['model_class']} | total_params={info['total_params']:,} | "
        f"lm_attn_counts={info['lm_attention_counts']}"
    )
    return model, processor
