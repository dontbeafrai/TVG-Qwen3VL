"""Unit tests for evaluation breakdowns, QVHighlights multi-window protocol, plots, and reward schemes."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from src.evaluation.evaluate import (
    bucket_moment_duration,
    bucket_video_length,
    classify_action_category,
    compute_qvhighlights_multi_window_tiou,
    evaluate_prediction_records,
    export_evaluation_outputs,
)
from src.evaluation.visualize import plot_metric_comparison, plot_timeline_comparison
from src.training.reward import compute_single_reward


def test_reward_ablation_schemes():
    a = compute_single_reward('{"start_time": 10.0, "end_time": 20.0}', 10.0, 20.0, 60.0, scheme="iou_only")
    b = compute_single_reward('{"start_time": 12.0, "end_time": 20.0}', 10.0, 20.0, 60.0, scheme="iou_boundary")
    c = compute_single_reward('{"start_time": 12.0, "end_time": 20.0}', 10.0, 20.0, 60.0, scheme="composite")
    bad = compute_single_reward("not json", 10.0, 20.0, 60.0, scheme="iou_only")
    assert math.isclose(a.total_reward, 1.0, abs_tol=1e-5)
    assert 0.0 < b.total_reward < 1.0
    assert 0.0 < c.total_reward < 1.0
    assert bad.total_reward < 0.0


def test_evaluate_breakdowns_and_qvh_multi_window():
    records = [
        {
            "video_id": "v1", "dataset": "Charades-STA", "duration": 25.0,
            "query": "A person opens a door.",
            "gt_start": 2.0, "gt_end": 4.0,  # <3s
            "parsed": {"json_valid": True, "time_valid": True, "start_time": 2.0, "end_time": 4.0},
            "latency_sec": 1.2, "num_frames": 10, "peak_vram_mb": 2000.0,
        },
        {
            "video_id": "v2", "dataset": "Charades-STA", "duration": 45.0,
            "query": "A man reads a book on the couch.",
            "gt_start": 10.0, "gt_end": 18.0,  # 3-10s
            "parsed": {"json_valid": True, "time_valid": True, "start_time": 12.0, "end_time": 20.0},
            "latency_sec": 1.5, "num_frames": 12, "peak_vram_mb": 2100.0,
        },
        {
            "video_id": "v3", "dataset": "QVHighlights", "duration": 120.0,
            "query": "A person walks outside.",
            "gt_start": 10.0, "gt_end": 25.0,  # >10s
            "relevant_windows": [[10.0, 25.0], [60.0, 80.0]],
            "parsed": {"json_valid": True, "time_valid": True, "start_time": 60.0, "end_time": 80.0},
            "latency_sec": 2.0, "num_frames": 16, "peak_vram_mb": 2300.0,
        },
    ]
    assert classify_action_category("A person opens a door.") == "open/close"
    assert bucket_moment_duration(2.0) == "<3s"
    assert bucket_moment_duration(6.0) == "3-10s"
    assert bucket_moment_duration(15.0) == ">10s"
    assert bucket_video_length(25.0) == "<=30s"
    assert bucket_video_length(45.0) == "30-90s"
    assert bucket_video_length(120.0) == ">90s"
    assert math.isclose(compute_qvhighlights_multi_window_tiou(60.0, 80.0, [[10.0, 25.0], [60.0, 80.0]]), 1.0)

    report = evaluate_prediction_records(records)
    assert set(report["by_moment_duration"].keys()) == {"<3s", "3-10s", ">10s"}
    assert set(report["by_video_length"].keys()) == {"<=30s", "30-90s", ">90s"}
    assert report["qvhighlights_multi_window_protocol"]["mean_tiou"] == 1.0
    assert report["overall"]["mean_tiou"] < 1.0  # primary single-window tIoU kept strictly separate

    with tempfile.TemporaryDirectory() as tmp:
        paths = export_evaluation_outputs(report, tmp, prefix="unit")
        assert Path(paths["report_json"]).exists()
        assert Path(paths["per_sample_csv"]).exists()
        p1 = plot_timeline_comparison(report["per_sample"], Path(tmp) / "timeline.png")
        p2 = plot_metric_comparison(
            {"baseline": {"mean_tiou": 0.2, "R@0.3": 0.4, "R@0.5": 0.2, "R@0.7": 0.1},
             "sft": {"mean_tiou": 0.4, "R@0.3": 0.6, "R@0.5": 0.4, "R@0.7": 0.2}},
            Path(tmp) / "compare.png",
        )
        assert p1.stat().st_size > 1000
        assert p2.stat().st_size > 1000
