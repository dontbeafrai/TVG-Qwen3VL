"""Temporal-boundary-aware reward functions for GRPO reinforcement learning and ablation studies.

Supports three research ablation schemes:
- A (`iou_only`):     R = R_iou (invalid outputs receive explicit negative penalty)
- B (`iou_boundary`): R = w_iou * R_iou + w_boundary * R_boundary (normalized)
- C (`composite`):    R = 0.6 * R_iou + 0.2 * R_boundary + 0.1 * R_format + 0.1 * R_valid (configurable)

Strict safety:
Invalid JSON, reversed times, zero-length intervals, or out-of-bounds intervals are explicitly penalized
and can NEVER score higher than a valid accurate prediction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.evaluation.metrics import compute_tiou
from src.models.prompt import parse_tvg_output

REWARD_SCHEMES: dict[str, dict[str, float]] = {
    "iou_only": {"iou": 1.0, "boundary": 0.0, "format": 0.0, "valid": 0.0},
    "iou_boundary": {"iou": 0.75, "boundary": 0.25, "format": 0.0, "valid": 0.0},
    "composite": {"iou": 0.6, "boundary": 0.2, "format": 0.1, "valid": 0.1},
}


@dataclass
class RewardBreakdown:
    total_reward: float
    r_iou: float
    r_boundary: float
    r_format: float
    r_valid: float
    penalty: float
    scheme: str
    json_valid: bool
    time_valid: bool
    pred_start: float | None
    pred_end: float | None
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_boundary_reward(
    pred_start: float,
    pred_end: float,
    gt_start: float,
    gt_end: float,
    duration: float,
) -> float:
    """R_boundary = 1 - (|pred_start - gt_start| + |pred_end - gt_end|) / (2 * duration), clipped to [0, 1]."""
    denom = max(2.0 * float(duration), 1e-6)
    err = abs(float(pred_start) - float(gt_start)) + abs(float(pred_end) - float(gt_end))
    return float(np.clip(1.0 - err / denom, 0.0, 1.0))


def compute_single_reward(
    completion_text: str,
    gt_start: float,
    gt_end: float,
    duration: float,
    scheme: str = "composite",
    weights: dict[str, float] | None = None,
    invalid_penalty: float = -0.5,
) -> RewardBreakdown:
    """Compute decomposed temporal grounding reward for one generated candidate."""
    if scheme not in REWARD_SCHEMES and weights is None:
        raise ValueError(f"Unknown reward scheme '{scheme}'. Choose from {list(REWARD_SCHEMES.keys())}")
    w = dict(REWARD_SCHEMES[scheme]) if weights is None else dict(weights)

    parsed = parse_tvg_output(completion_text, duration=duration)
    r_format = 1.0 if parsed.json_valid else 0.0
    r_valid = 1.0 if parsed.time_valid else 0.0

    if parsed.time_valid and parsed.start_time is not None and parsed.end_time is not None:
        r_iou = compute_tiou(parsed.start_time, parsed.end_time, gt_start, gt_end)
        r_boundary = compute_boundary_reward(parsed.start_time, parsed.end_time, gt_start, gt_end, duration)
        penalty = 0.0
    else:
        r_iou = 0.0
        r_boundary = 0.0
        # Explicit negative handling: malformed or temporally illegal outputs cannot earn net positive reward
        penalty = float(invalid_penalty) if not parsed.json_valid else float(invalid_penalty) * 0.6

    total = (
        w.get("iou", 0.0) * r_iou
        + w.get("boundary", 0.0) * r_boundary
        + w.get("format", 0.0) * r_format
        + w.get("valid", 0.0) * r_valid
        + penalty
    )
    if not parsed.time_valid:
        total = min(total, -0.05)

    return RewardBreakdown(
        total_reward=round(float(total), 6),
        r_iou=round(float(r_iou), 6),
        r_boundary=round(float(r_boundary), 6),
        r_format=round(float(r_format), 6),
        r_valid=round(float(r_valid), 6),
        penalty=round(float(penalty), 6),
        scheme=scheme,
        json_valid=parsed.json_valid,
        time_valid=parsed.time_valid,
        pred_start=parsed.start_time,
        pred_end=parsed.end_time,
        error_type=parsed.error_type,
    )


def compute_group_rewards_and_advantages(
    completions: list[str],
    gt_start: float,
    gt_end: float,
    duration: float,
    scheme: str = "composite",
    weights: dict[str, float] | None = None,
    invalid_penalty: float = -0.5,
    duplicate_penalty: float = 0.05,
    advantage_eps: float = 1e-4,
) -> tuple[list[RewardBreakdown], np.ndarray]:
    """Score a group of G candidates, apply duplicate diversity penalty, and compute normalized group advantages."""
    breakdowns = [
        compute_single_reward(
            c, gt_start=gt_start, gt_end=gt_end, duration=duration,
            scheme=scheme, weights=weights, invalid_penalty=invalid_penalty,
        )
        for c in completions
    ]

    # Mildly penalize exact duplicate rounded predictions to preserve exploration diversity inside a group
    if duplicate_penalty > 0:
        seen_intervals: set[tuple[float | None, float | None]] = set()
        for b in breakdowns:
            key = (
                round(b.pred_start, 2) if b.pred_start is not None else None,
                round(b.pred_end, 2) if b.pred_end is not None else None,
            )
            if key in seen_intervals and key != (None, None):
                b.penalty = round(b.penalty - duplicate_penalty, 6)
                b.total_reward = round(b.total_reward - duplicate_penalty, 6)
            else:
                seen_intervals.add(key)

    rewards = np.asarray([b.total_reward for b in breakdowns], dtype=np.float32)
    mean_r = float(rewards.mean())
    std_r = float(rewards.std())
    if std_r < advantage_eps:
        advantages = np.zeros_like(rewards)
    else:
        advantages = (rewards - mean_r) / (std_r + advantage_eps)
    return breakdowns, advantages
