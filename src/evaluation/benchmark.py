"""Cross-experiment comparison & benchmark aggregation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_SAMPLING_LABELS: dict[str, tuple[str, int]] = {
    "fps_0.5": ("0.5 FPS", 10),
    "fps_1.0": ("1.0 FPS", 20),
    "fps_2.0": ("2.0 FPS", 30),
    "fps_4.0": ("4.0 FPS", 40),
    "dynamic": ("Dynamic 动态抽帧", 50),
}

_MAIN_LABELS: dict[str, tuple[str, str, int, str, int]] = {
    # Cloud RTX 4090 test_eval300
    "cloud_4090/baseline_test300": ("cloud_4090_main", "云端 RTX 4090 主实验 & 消融 (test_eval300)", 1, "Baseline (BF16)", 10),
    "cloud_4090/sft_eval_test300": ("cloud_4090_main", "云端 RTX 4090 主实验 & 消融 (test_eval300)", 1, "+ 全量 LoRA SFT", 20),
    "cloud_4090/eval_grpo_composite_test300": ("cloud_4090_main", "云端 RTX 4090 主实验 & 消融 (test_eval300)", 1, "+ GRPO (composite)", 30),
    "cloud_4090/eval_grpo_iou_boundary_test300": ("cloud_4090_main", "云端 RTX 4090 主实验 & 消融 (test_eval300)", 1, "+ GRPO (iou_boundary)", 40),
    "cloud_4090/eval_grpo_iou_only_test300": ("cloud_4090_main", "云端 RTX 4090 主实验 & 消融 (test_eval300)", 1, "+ GRPO (iou_only)", 50),
    # Local RTX 3060 6GB test30
    "baseline/charades_test30": ("local_3060_main", "本地 RTX 3060 6GB 验证 (n=30)", 3, "Baseline (4-bit)", 10),
    "sft/eval_test30": ("local_3060_main", "本地 RTX 3060 6GB 验证 (n=30)", 3, "+ LoRA SFT (4步)", 20),
    "grpo/eval_test30": ("local_3060_main", "本地 RTX 3060 6GB 验证 (n=30)", 3, "+ GRPO (2步)", 30),
    # Training / val logs
    "cloud_4090/sft_bf16": ("train_val", "训练过程验证日志 (val)", 5, "4090 SFT 验证 (val80)", 10),
    "cloud_4090/grpo_iou_only": ("train_val", "训练过程验证日志 (val)", 5, "4090 GRPO iou_only (val50)", 20),
    "cloud_4090/grpo_iou_boundary": ("train_val", "训练过程验证日志 (val)", 5, "4090 GRPO iou_boundary (val50)", 30),
    "cloud_4090/grpo_composite": ("train_val", "训练过程验证日志 (val)", 5, "4090 GRPO composite (val50)", 40),
    "sft/local_smoke": ("train_val", "训练过程验证日志 (val)", 5, "本地 SFT 冒烟 (val4)", 50),
    "grpo/local_smoke": ("train_val", "训练过程验证日志 (val)", 5, "本地 GRPO 冒烟 (val4)", 60),
}


def _classify_experiment(
    rel_path: str,
    name: str,
    mode_key: str | None = None,
) -> tuple[str, str, int, str, int]:
    """Return `(group, group_label, group_order, display_name, sort_order)`."""
    parent_rel = Path(rel_path).parent.as_posix()
    if mode_key is not None:
        label, order = _SAMPLING_LABELS.get(mode_key, (mode_key, 90))
        if rel_path.startswith("cloud_4090/"):
            return ("cloud_4090_sampling", "云端 RTX 4090 抽帧 & 动态采样 (n=60)", 2, label, order)
        return ("local_3060_sampling", "本地 RTX 3060 抽帧验证 (n=10)", 4, label, order)

    if parent_rel in _MAIN_LABELS:
        return _MAIN_LABELS[parent_rel]
    if rel_path.startswith("cloud_4090/"):
        return ("cloud_4090_main", "云端 RTX 4090 主实验 & 消融 (test_eval300)", 1, name, 90)
    return ("other", "其他实验", 99, name, 50)


def load_experiment_summaries(experiments_root: str | Path = "experiments") -> list[dict[str, Any]]:
    """Discover real saved experiment summary/result JSON files under `experiments/`.

    Deduplicates `summary_*.json` when a richer `*_report.json` exists in the same
    directory, ignores meta-maps (`master_summary*.json`), and expands sampling
    `modes` dicts into individual entries.
    """
    root = Path(experiments_root)
    if not root.exists():
        return []

    # Step 1: Collect candidate files per parent directory (excluding master_summary*).
    dir_reports: dict[Path, list[Path]] = {}
    dir_summaries: dict[Path, list[Path]] = {}
    other_files: list[Path] = []

    for p in sorted(root.rglob("*_report.json")):
        dir_reports.setdefault(p.parent, []).append(p)
    for p in sorted(root.rglob("*summary*.json")):
        if p.name.startswith("master_summary"):
            continue
        dir_summaries.setdefault(p.parent, []).append(p)
    for pattern in ("train_result.json", "grpo_result.json", "sampling_comparison.json"):
        other_files.extend(sorted(root.rglob(pattern)))

    selected_files: list[Path] = []
    # Prefer *_report.json over summary_*.json within each directory
    all_eval_dirs = sorted(set(dir_reports.keys()) | set(dir_summaries.keys()), key=lambda x: x.as_posix())
    for d in all_eval_dirs:
        if d in dir_reports:
            selected_files.append(dir_reports[d][-1])
        else:
            selected_files.append(dir_summaries[d][-1])
    selected_files.extend(other_files)

    # Preserve stable unique order
    seen: set[Path] = set()
    found: list[dict[str, Any]] = []
    for p in selected_files:
        if p in seen:
            continue
        seen.add(p)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        rel = p.relative_to(root).as_posix()
        category = rel.split("/")[0] if "/" in rel else "misc"
        base_name = p.parent.name if p.parent != root else p.stem

        # Expand sampling_comparison.json `modes` dict into individual rows
        if p.name == "sampling_comparison.json" and isinstance(data.get("modes"), dict):
            for mode_key, mode_metrics in data["modes"].items():
                if not isinstance(mode_metrics, dict):
                    continue
                found.append({
                    "id": f"{rel}#{mode_key}",
                    "name": f"{base_name}/{mode_key}",
                    "category": category,
                    "file": rel,
                    "mode_key": mode_key,
                    "metrics": mode_metrics,
                    "raw": mode_metrics,
                })
            continue

        metrics = None
        if "overall" in data and isinstance(data["overall"], dict):
            metrics = data["overall"]
        elif "final_eval" in data and isinstance(data["final_eval"], dict):
            metrics = data["final_eval"]
        elif "eval_summary" in data and isinstance(data["eval_summary"], dict):
            metrics = data["eval_summary"]
        elif "mean_tiou" in data:
            metrics = data

        found.append({
            "id": rel,
            "name": base_name,
            "category": category,
            "file": rel,
            "mode_key": None,
            "metrics": metrics,
            "raw": data,
        })
    return found


def build_comparison_table(experiments_root: str | Path = "experiments") -> dict[str, Any]:
    """Return deduplicated, grouped comparison rows strictly from real on-disk metrics."""
    items = load_experiment_summaries(experiments_root)
    enriched: list[tuple[int, int, str, dict[str, Any], str]] = []

    for it in items:
        m = it.get("metrics")
        if not m or not isinstance(m, dict):
            continue
        group, group_label, group_order, display_name, sort_order = _classify_experiment(
            it["file"],
            it["name"],
            mode_key=it.get("mode_key"),
        )
        row = {
            "id": it["id"],
            "name": it["name"],
            "display_name": display_name,
            "group": group,
            "group_label": group_label,
            "category": it["category"],
            "count": m.get("gt_count") or m.get("count"),
            "mean_tiou": m.get("mean_tiou"),
            "R@0.3": m.get("R@0.3"),
            "R@0.5": m.get("R@0.5"),
            "R@0.7": m.get("R@0.7"),
            "json_valid_rate": m.get("json_valid_rate"),
            "time_valid_rate": m.get("time_valid_rate"),
            "mean_latency_sec": m.get("mean_latency_sec"),
            "mean_boundary_error_sec": m.get("mean_boundary_error_sec"),
            "mean_frames": m.get("mean_frames"),
            "max_peak_vram_mb": m.get("max_peak_vram_mb"),
        }
        enriched.append((group_order, sort_order, it["id"], row, group_label))

    enriched.sort(key=lambda x: (x[0], x[1], x[2]))
    rows = [x[3] for x in enriched]

    group_meta: dict[str, dict[str, Any]] = {}
    for g_order, _, _, row, g_label in enriched:
        g_key = row["group"]
        if g_key not in group_meta:
            group_meta[g_key] = {"key": g_key, "label": g_label, "order": g_order, "count": 0}
        group_meta[g_key]["count"] += 1

    groups = [
        {"key": g["key"], "label": g["label"], "count": g["count"]}
        for g in sorted(group_meta.values(), key=lambda x: x["order"])
    ]
    return {"count": len(rows), "rows": rows, "groups": groups}
