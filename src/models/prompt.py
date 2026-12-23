"""Unified prompt templates, JSON parsing, and temporal prediction validation for TVG-Qwen3VL."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

TVG_PROMPT_ZH = """你是一个视频时间片段定位模型。

请根据输入的完整视频和自然语言描述，找到对应动作发生的准确时间区间。
{extra_context}
视频描述：
{query}

请输出 JSON：
{{
    "start_time": 0.0,
    "end_time": 0.0
}}

要求：
1. 只定位与描述相关的动作。
2. 不要根据常识虚构动作。
3. 开始时间必须早于结束时间。
4. 时间单位为秒。
5. 时间范围不得超出视频时长。
6. 严格输出 JSON。"""

TVG_PROMPT_EN = """You are a temporal video grounding model.

Given the full video and a natural language description, localize the exact time interval where the described action occurs.
{extra_context}
Description:
{query}

Output JSON only:
{{
    "start_time": 0.0,
    "end_time": 0.0
}}

Requirements:
1. Localize only the action matching the description.
2. Do not hallucinate events.
3. start_time must be strictly less than end_time.
4. Time unit is seconds.
5. Predictions must stay within the video duration.
6. Output valid JSON strictly."""


def format_timestamp_hint(
    duration: float | None = None,
    timestamps: list[float] | None = None,
    language: str = "zh",
    include_duration: bool = True,
    include_frame_timestamps: bool = True,
) -> str:
    """Build explicit duration and sampled-frame timestamp context to ground temporal reasoning."""
    parts: list[str] = []
    if include_duration and duration is not None and duration > 0:
        if language == "zh":
            parts.append(f"视频总时长：{duration:.2f} 秒。")
        else:
            parts.append(f"Total video duration: {duration:.2f} seconds.")
    if include_frame_timestamps and timestamps:
        ts_str = ", ".join(f"{t:.1f}s" for t in timestamps)
        if language == "zh":
            parts.append(f"输入视频帧对应的真实时间戳（共 {len(timestamps)} 帧）：[{ts_str}]。")
        else:
            parts.append(f"Real timestamps of the {len(timestamps)} input frames: [{ts_str}].")
    if not parts:
        return ""
    return "\n" + "\n".join(parts) + "\n"


def build_tvg_prompt(
    query: str,
    duration: float | None = None,
    timestamps: list[float] | None = None,
    language: str = "zh",
    include_duration_hint: bool = True,
    include_frame_timestamps: bool = True,
) -> str:
    """Format the unified TVG prompt."""
    extra = format_timestamp_hint(
        duration=duration,
        timestamps=timestamps,
        language=language,
        include_duration=include_duration_hint,
        include_frame_timestamps=include_frame_timestamps,
    )
    template = TVG_PROMPT_ZH if language == "zh" else TVG_PROMPT_EN
    return template.format(query=query.strip(), extra_context=extra)


def format_target_json(start_time: float, end_time: float, precision: int = 2) -> str:
    """Format Ground Truth target interval as canonical JSON string for SFT supervision."""
    payload = {
        "start_time": round(float(start_time), precision),
        "end_time": round(float(end_time), precision),
    }
    return json.dumps(payload, ensure_ascii=False, indent=4)


@dataclass
class ParsedPrediction:
    """Structured result of parsing and validating a model's TVG output."""

    raw_text: str
    json_valid: bool
    time_valid: bool
    start_time: float | None
    end_time: float | None
    clamped_start: float | None
    clamped_end: float | None
    error_type: str | None = None  # None | json_error | missing_fields | non_numeric | reversed | zero_length | out_of_bounds
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _extract_json_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    for m in _CODE_FENCE_RE.finditer(stripped):
        candidates.append(m.group(1).strip())
    for m in _JSON_OBJ_RE.finditer(stripped):
        candidates.append(m.group(0).strip())
    return candidates


def parse_tvg_output(
    raw_text: str,
    duration: float | None = None,
    eps: float = 1e-4,
) -> ParsedPrediction:
    """Parse model output into start_time/end_time with strict format and range validation.

    Notes:
    - `json_valid` is True ONLY when a valid JSON object containing numeric `start_time` and `end_time` is found.
    - `time_valid` is True ONLY when `0 <= start_time < end_time <= duration` (when duration is given).
    - Clamped values are computed separately for optional diagnostics and never mask invalid raw predictions.
    """
    if not raw_text or not raw_text.strip():
        return ParsedPrediction(
            raw_text=raw_text or "", json_valid=False, time_valid=False,
            start_time=None, end_time=None, clamped_start=None, clamped_end=None,
            error_type="json_error", error_message="Empty model output",
        )

    parsed_obj: dict[str, Any] | None = None
    last_err: str | None = None
    for cand in _extract_json_candidates(raw_text):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                parsed_obj = obj
                break
        except json.JSONDecodeError as exc:
            last_err = str(exc)

    if parsed_obj is None:
        return ParsedPrediction(
            raw_text=raw_text, json_valid=False, time_valid=False,
            start_time=None, end_time=None, clamped_start=None, clamped_end=None,
            error_type="json_error", error_message=last_err or "No valid JSON object found",
        )

    # Support exact keys first; record if missing
    if "start_time" not in parsed_obj or "end_time" not in parsed_obj:
        return ParsedPrediction(
            raw_text=raw_text, json_valid=False, time_valid=False,
            start_time=None, end_time=None, clamped_start=None, clamped_end=None,
            error_type="missing_fields",
            error_message=f"Expected keys 'start_time' and 'end_time', got {list(parsed_obj.keys())}",
        )

    try:
        start = float(parsed_obj["start_time"])
        end = float(parsed_obj["end_time"])
    except (TypeError, ValueError):
        return ParsedPrediction(
            raw_text=raw_text, json_valid=False, time_valid=False,
            start_time=None, end_time=None, clamped_start=None, clamped_end=None,
            error_type="non_numeric",
            error_message=f"Non-numeric timestamps: start={parsed_obj['start_time']!r}, end={parsed_obj['end_time']!r}",
        )

    if not (start == start and end == end):  # NaN check
        return ParsedPrediction(
            raw_text=raw_text, json_valid=False, time_valid=False,
            start_time=None, end_time=None, clamped_start=None, clamped_end=None,
            error_type="non_numeric", error_message="NaN timestamp values",
        )

    # Compute diagnostics-only clamped range
    if duration is not None and duration > 0:
        c_start = max(0.0, min(start, duration))
        c_end = max(0.0, min(end, duration))
    else:
        c_start = max(0.0, start)
        c_end = max(0.0, end)

    error_type: str | None = None
    error_message: str | None = None
    time_valid = True

    if start < -eps:
        time_valid = False
        error_type = "out_of_bounds"
        error_message = f"start_time ({start}) < 0"
    elif duration is not None and duration > 0 and end > duration + 0.05:
        time_valid = False
        error_type = "out_of_bounds"
        error_message = f"end_time ({end}) > video duration ({duration:.2f}s)"
    elif duration is not None and duration > 0 and start > duration + 0.05:
        time_valid = False
        error_type = "out_of_bounds"
        error_message = f"start_time ({start}) > video duration ({duration:.2f}s)"
    elif start > end:
        time_valid = False
        error_type = "reversed"
        error_message = f"start_time ({start}) > end_time ({end})"
    elif abs(end - start) <= eps:
        time_valid = False
        error_type = "zero_length"
        error_message = f"Zero-length interval: [{start}, {end}]"

    return ParsedPrediction(
        raw_text=raw_text,
        json_valid=True,
        time_valid=time_valid,
        start_time=round(start, 4),
        end_time=round(end, 4),
        clamped_start=round(c_start, 4),
        clamped_end=round(c_end, 4),
        error_type=error_type,
        error_message=error_message,
    )
