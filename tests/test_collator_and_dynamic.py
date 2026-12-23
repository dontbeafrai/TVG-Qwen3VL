"""Unit tests for multimodal TVGSFTCollator answer-only masking and zero-GT dynamic sampling guard."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from src.data.frame_sampler import sample_fixed_fps
from src.models.dynamic_sampler import predict_dynamic_coarse_to_fine
from src.models.prompt import build_tvg_prompt, format_target_json, parse_tvg_output
from src.training.collator import IGNORE_INDEX, TVGSFTCollator, _find_assistant_start


def test_dynamic_sampler_blocks_gt_leakage():
    with pytest.raises(ValueError, match="Ground Truth leakage"):
        predict_dynamic_coarse_to_fine(
            predictor=None,  # type: ignore[arg-type]
            video_path="data/videos/qwen_sample_baby.mp4",
            query="A baby is reading.",
            dynamic_cfg={"allow_gt_proposal": True},
        )


def test_find_assistant_start_helper():
    im_start = 151644
    assistant_ids = [77091, 198]
    seq = [im_start, 872, 198, 10, 20, 151645, 198, im_start, 77091, 198, 50, 60, 151645]
    idx = _find_assistant_start(seq, im_start, assistant_ids)
    assert seq[idx:] == [50, 60, 151645]


def test_sft_collator_real_video_and_answer_only_mask():
    model_dir = Path("data/models/Qwen3-VL-2B-Instruct")
    video_path = Path("data/videos/qwen_sample_baby.mp4")
    if not model_dir.exists() or not video_path.exists():
        pytest.skip("Local model processor or sample video unavailable.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_dir))
    decoded = sample_fixed_fps(
        video_path, fps=1.0, min_frames=4, max_frames=8,
        min_pixels=16384, max_pixels=49152, cache_enabled=False,
    )
    prompt = build_tvg_prompt(
        query="A baby is sitting and reading a book.",
        duration=decoded.metadata.duration,
        include_frame_timestamps=False,
    )
    target = format_target_json(1.5, 6.25, precision=2)
    collator = TVGSFTCollator(processor, train=True)
    batch = collator([{
        "video_id": "baby", "video_path": str(video_path),
        "query": "A baby is sitting and reading a book.",
        "duration": decoded.metadata.duration, "start": 1.5, "end": 6.25,
        "dataset": "smoke", "decoded": decoded,
        "prompt": prompt, "target_text": target,
    }])

    assert "pixel_values_videos" in batch and batch["pixel_values_videos"].numel() > 0
    assert "video_grid_thw" in batch and batch["video_grid_thw"].shape == (1, 3)

    labels = batch["labels"][0]
    input_ids = batch["input_ids"][0]
    unmasked_pos = (labels != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    assert len(unmasked_pos) > 0
    first_ans = int(unmasked_pos[0].item())
    # Every video & prompt token before the assistant answer MUST be masked to -100
    assert torch.all(labels[:first_ans] == IGNORE_INDEX)
    assert int((input_ids[:first_ans] == 151656).sum().item()) > 0  # video tokens present & masked

    decoded_target = processor.tokenizer.decode(labels[unmasked_pos].tolist(), skip_special_tokens=True)
    parsed = parse_tvg_output(decoded_target, duration=decoded.metadata.duration)
    assert parsed.json_valid and parsed.time_valid
    assert parsed.start_time == 1.5 and parsed.end_time == 6.25
