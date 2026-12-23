"""Service layer exposing real saved experiment metrics from `experiments/`."""

from __future__ import annotations

from typing import Any

from backend.core.config import EXPERIMENTS_DIR
from src.evaluation.benchmark import build_comparison_table, load_experiment_summaries


def list_experiments() -> list[dict[str, Any]]:
    items = load_experiment_summaries(EXPERIMENTS_DIR)
    return [
        {
            "id": it["id"],
            "name": it["name"],
            "category": it["category"],
            "file": it["file"],
            "metrics": it["metrics"],
        }
        for it in items
    ]


def compare_experiments() -> dict[str, Any]:
    return build_comparison_table(EXPERIMENTS_DIR)
