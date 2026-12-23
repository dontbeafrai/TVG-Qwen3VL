"""Model registry & single-slot GPU predictor cache (safe for 6GB VRAM)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from backend.core.config import CHECKPOINTS_DIR, CONFIGS_DIR, DEFAULT_PROFILE
from src.utils.config import load_config
from src.utils.device import cleanup_memory
from src.utils.logger import get_logger

logger = get_logger("model_registry")


class ModelRegistry:
    """Discovers real available base model and LoRA adapters, lazy-loading one at a time."""

    def __init__(self, profile: str = DEFAULT_PROFILE):
        self.profile = profile
        self._lock = threading.Lock()
        self._loaded_key: str | None = None
        self._predictor: Any = None

    def list_models(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = [
            {
                "key": "baseline",
                "label": "Qwen3-VL-2B-Instruct (Baseline)",
                "kind": "baseline",
                "adapter_path": None,
                "available": True,
                "loaded": self._loaded_key == "baseline",
            }
        ]
        for kind in ("sft", "grpo"):
            base = CHECKPOINTS_DIR / kind
            if not base.exists():
                continue
            for adapter_cfg in sorted(base.rglob("adapter_config.json")):
                adapter_dir = adapter_cfg.parent
                rel = adapter_dir.relative_to(CHECKPOINTS_DIR).as_posix()
                key = rel.replace("/", ":")
                models.append({
                    "key": key,
                    "label": f"Qwen3-VL-2B + LoRA ({rel})",
                    "kind": kind,
                    "adapter_path": str(adapter_dir),
                    "available": (adapter_dir / "adapter_model.safetensors").exists(),
                    "loaded": self._loaded_key == key,
                })
        return models

    def get_loaded_key(self) -> str | None:
        return self._loaded_key

    def get_predictor(self, model_key: str):
        """Return TVGPredictor for `model_key`, unloading previous model before switching."""
        with self._lock:
            if self._loaded_key == model_key and self._predictor is not None:
                return self._predictor

            catalog = {m["key"]: m for m in self.list_models()}
            if model_key not in catalog:
                raise ValueError(f"Unknown model_key '{model_key}'. Available: {list(catalog.keys())}")
            entry = catalog[model_key]
            if not entry["available"]:
                raise RuntimeError(f"Model '{model_key}' adapter weights are missing.")

            # Release previous model before loading a new one so 6GB VRAM never OOMs
            if self._predictor is not None:
                logger.info(f"Unloading previous model '{self._loaded_key}' before loading '{model_key}'")
                self._predictor = None
                self._loaded_key = None
                cleanup_memory()

            from src.models.inference import TVGPredictor

            cfg = load_config(CONFIGS_DIR / "baseline.yaml", profile=self.profile)
            predictor = TVGPredictor(cfg, adapter_path=entry["adapter_path"])
            self._predictor = predictor
            self._loaded_key = model_key
            return predictor


registry = ModelRegistry()
