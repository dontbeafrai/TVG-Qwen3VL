"""Unit tests for Phase 1 core modules: config, prompt parsing, metrics, and frame timestamp logic."""

from __future__ import annotations

import math

from src.data.frame_sampler import compute_fixed_timestamps, merge_coarse_and_fine_timestamps
from src.data.video_loader import smart_resize_dimensions
from src.evaluation.metrics import compute_boundary_error, compute_tiou, summarize_predictions
from src.models.prompt import build_tvg_prompt, format_target_json, parse_tvg_output
from src.utils.config import load_config


def test_load_config_profiles():
    cfg_local = load_config("configs/baseline.yaml", profile="local")
    cfg_cloud = load_config("configs/baseline.yaml", profile="cloud")
    assert cfg_local["_profile"] == "local"
    assert cfg_local["model"]["quantization"] == "4bit"
    assert cfg_cloud["model"]["quantization"] == "none"
    assert cfg_cloud["video"]["max_frames"] >= cfg_local["video"]["max_frames"]


def test_tiou_exact_cases():
    assert math.isclose(compute_tiou(10.0, 20.0, 10.0, 20.0), 1.0)
    assert math.isclose(compute_tiou(10.0, 20.0, 20.0, 30.0), 0.0)
    assert math.isclose(compute_tiou(10.0, 20.0, 15.0, 25.0), 5.0 / 15.0, rel_tol=1e-6)
    # Reversed or zero-length intervals yield 0
    assert compute_tiou(20.0, 10.0, 10.0, 20.0) == 0.0
    assert compute_tiou(10.0, 10.0, 10.0, 20.0) == 0.0


def test_boundary_error():
    err = compute_boundary_error(11.0, 19.0, 10.0, 21.0)
    assert math.isclose(err["start_error_sec"], 1.0)
    assert math.isclose(err["end_error_sec"], 2.0)
    assert math.isclose(err["mean_boundary_error_sec"], 1.5)


def test_parse_tvg_output_valid_and_invalid():
    ok = parse_tvg_output('```json\n{"start_time": 12.5, "end_time": 18.3}\n```', duration=30.0)
    assert ok.json_valid is True
    assert ok.time_valid is True
    assert ok.start_time == 12.5 and ok.end_time == 18.3

    oob = parse_tvg_output('{"start_time": 10.0, "end_time": 40.0}', duration=30.0)
    assert oob.json_valid is True
    assert oob.time_valid is False
    assert oob.error_type == "out_of_bounds"
    assert oob.clamped_end == 30.0

    rev = parse_tvg_output('{"start_time": 20.0, "end_time": 10.0}', duration=30.0)
    assert rev.json_valid is True
    assert rev.time_valid is False
    assert rev.error_type == "reversed"

    zero = parse_tvg_output('{"start_time": 10.0, "end_time": 10.0}', duration=30.0)
    assert zero.time_valid is False
    assert zero.error_type == "zero_length"

    bad = parse_tvg_output("The action happens around ten seconds.", duration=30.0)
    assert bad.json_valid is False
    assert bad.time_valid is False
    assert bad.error_type == "json_error"

    missing = parse_tvg_output('{"start": 1, "end": 5}', duration=30.0)
    assert missing.json_valid is False
    assert missing.error_type == "missing_fields"


def test_prompt_and_target_json():
    prompt = build_tvg_prompt(
        query="A person opens the refrigerator.",
        duration=25.0,
        timestamps=[0.0, 5.0, 10.0, 15.0, 20.0, 24.9],
        language="zh",
    )
    assert "A person opens the refrigerator." in prompt
    assert "25.00 秒" in prompt
    target = format_target_json(12.5, 18.3)
    parsed = parse_tvg_output(target, duration=25.0)
    assert parsed.time_valid is True


def test_fixed_and_dynamic_timestamps():
    ts = compute_fixed_timestamps(duration=20.0, fps=1.0, min_frames=4, max_frames=32)
    assert len(ts) % 2 == 0
    assert ts[0] == 0.0
    assert ts[-1] <= 20.0

    merged = merge_coarse_and_fine_timestamps(
        duration=60.0,
        coarse_timestamps=[0.0, 15.0, 30.0, 45.0, 59.9],
        candidate_windows=[(20.0, 26.0)],
        fine_fps=2.0,
        padding_sec=2.0,
        max_total_frames=24,
    )
    assert len(merged) <= 24
    assert len(merged) % 2 == 0
    assert all(0.0 <= t <= 60.0 for t in merged)
    assert merged == sorted(merged)


def test_smart_resize_alignment():
    w, h = smart_resize_dimensions(1920, 1080, min_pixels=16384, max_pixels=65536, factor=32)
    assert w % 32 == 0 and h % 32 == 0
    assert w * h <= 65536 * 1.25  # Allow modest rounding margin
    assert w > h


def test_summarize_predictions():
    records = [
        {"parsed": {"json_valid": True, "time_valid": True, "start_time": 10.0, "end_time": 20.0}, "gt_start": 10.0, "gt_end": 20.0, "latency_sec": 2.0},
        {"parsed": {"json_valid": True, "time_valid": True, "start_time": 10.0, "end_time": 15.0}, "gt_start": 10.0, "gt_end": 20.0, "latency_sec": 4.0},
        {"parsed": {"json_valid": False, "time_valid": False, "start_time": None, "end_time": None}, "gt_start": 5.0, "gt_end": 10.0, "latency_sec": 3.0},
    ]
    s = summarize_predictions(records, thresholds=[0.3, 0.5, 0.7])
    assert s["count"] == 3
    assert math.isclose(s["mean_tiou"], 0.5, abs_tol=1e-4)
    assert math.isclose(s["R@0.5"], 2.0 / 3.0, abs_tol=1e-3)
    assert math.isclose(s["R@0.7"], 1.0 / 3.0, abs_tol=1e-3)
    assert math.isclose(s["json_valid_rate"], 2.0 / 3.0, abs_tol=1e-3)
