"""Matplotlib experiment visualization tools for TVG-Qwen3VL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_timeline_comparison(
    samples: list[dict[str, Any]],
    output_path: str | Path,
    title: str = "Predicted vs Ground Truth Temporal Intervals",
    max_items: int = 12,
) -> Path:
    items = samples[:max_items]
    n = len(items)
    fig, ax = plt.subplots(figsize=(11, max(3.5, 0.75 * n + 1.2)))

    for idx, s in enumerate(items):
        y = n - 1 - idx
        dur = max(float(s.get("duration") or 1.0), 1e-3)
        ax.barh(y, dur, height=0.55, color="#e5e7eb", edgecolor="#cbd5e1", zorder=1)
        gt_s, gt_e = s.get("gt_start"), s.get("gt_end")
        if gt_s is not None and gt_e is not None:
            ax.barh(y + 0.14, max(0.0, gt_e - gt_s), left=gt_s, height=0.22,
                    color="#10b981", label="Ground Truth" if idx == 0 else "", zorder=3)
        ps, pe = s.get("pred_start"), s.get("pred_end")
        if ps is not None and pe is not None and pe > ps:
            ax.barh(y - 0.14, max(0.0, pe - ps), left=ps, height=0.22,
                    color="#3b82f6", label="Prediction" if idx == 0 else "", zorder=3)
        tiou = float(s.get("tiou") or 0.0)
        q = (s.get("query") or "")[:36]
        ax.text(dur + 0.4, y, f"tIoU={tiou:.2f} | {q}", va="center", fontsize=8.5, color="#1f2937")

    ax.set_yticks(range(n))
    ax.set_yticklabels([str(s.get("video_id", i)) for i, s in enumerate(reversed(items))], fontsize=8.5)
    ax.set_xlabel("Time (seconds)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_metric_comparison(
    experiments: dict[str, dict[str, Any]],
    output_path: str | Path,
    metrics: tuple[str, ...] = ("mean_tiou", "R@0.3", "R@0.5", "R@0.7"),
    title: str = "TVG Model Comparison",
) -> Path:
    names = list(experiments.keys())
    x = np.arange(len(metrics))
    width = 0.72 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#64748b", "#3b82f6", "#10b981", "#f59e0b", "#ef4444"]

    for i, name in enumerate(names):
        vals = [float(experiments[name].get(m) or 0.0) * 100.0 for m in metrics]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width=width * 0.92,
                      label=name, color=colors[i % len(colors)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
