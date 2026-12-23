"""Unit tests for dataset parsers, leakage-free splitting, and GRPO reward functions."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from src.data.activitynet_parser import ActivityNetParser
from src.data.charades_parser import CharadesParser
from src.data.data_processor import (
    compute_dataset_stats,
    validate_and_clean_records,
    verify_no_video_leakage,
    video_level_train_val_split,
)
from src.data.qvhighlights_parser import QVHighlightsParser
from src.training.reward import compute_group_rewards_and_advantages, compute_single_reward


def test_charades_parser_and_cleaning():
    with tempfile.TemporaryDirectory() as tmp:
        ann = Path(tmp) / "charades_sta_train.txt"
        ann.write_text(
            "VID01 2.0 8.5##a person opens a door.\n"
            "VID01 10.0 15.0##the person sits down.\n"
            "VID02 1.0 5.0##a person drinks water.\n"
            "VID02 1.0 5.0##a person drinks water.\n"  # duplicate
            "VID03 8.0 4.0##invalid reversed interval.\n"
            "BAD_LINE_WITHOUT_DELIM\n",
            encoding="utf-8",
        )
        parser = CharadesParser(check_videos=False)
        raw, skipped = parser.parse(ann, split="train")
        assert len(raw) == 5
        assert len(skipped) == 1

        cleaned, dropped = validate_and_clean_records(raw)
        assert len(cleaned) == 3
        assert len(dropped) == 2

        stats = compute_dataset_stats(cleaned, dropped)
        assert stats["num_unique_videos"] == 2
        assert stats["dropped_reasons"]["duplicate"] == 1
        assert stats["dropped_reasons"]["non_positive_span"] == 1


def test_activitynet_parser():
    with tempfile.TemporaryDirectory() as tmp:
        ann = Path(tmp) / "val_1.json"
        ann.write_text(
            json.dumps({
                "v_ABC123": {
                    "duration": 100.0,
                    "timestamps": [[5.0, 25.0], [30.0, 80.0]],
                    "sentences": ["A man jumps.", "He walks away."],
                }
            }),
            encoding="utf-8",
        )
        recs, skipped = ActivityNetParser(check_videos=False).parse(ann, split="val_1")
        assert len(recs) == 2
        assert len(skipped) == 0
        assert recs[0]["dataset"] == "ActivityNet Captions"


def test_qvhighlights_parser_multi_window():
    with tempfile.TemporaryDirectory() as tmp:
        ann = Path(tmp) / "highlight_val_release.jsonl"
        ann.write_text(
            json.dumps({
                "qid": 1,
                "vid": "abc_0.0_150.0",
                "duration": 150,
                "query": "A dog runs on the grass.",
                "relevant_windows": [[10, 20], [50, 70]],
                "saliency_scores": [[4, 3, 4]],
            }) + "\n",
            encoding="utf-8",
        )
        recs, skipped = QVHighlightsParser(check_videos=False).parse(ann, split="val")
        assert len(recs) == 1 and len(skipped) == 0
        assert recs[0]["start"] == 10.0 and recs[0]["end"] == 20.0
        assert len(recs[0]["relevant_windows"]) == 2


def test_video_level_split_no_leakage():
    records = [
        {"video_id": f"V{i // 2}", "query": f"q{i}", "start": 1.0, "end": 5.0, "duration": 20.0, "dataset": "Charades-STA"}
        for i in range(20)
    ]
    tr, va = video_level_train_val_split(records, val_ratio=0.2, seed=42)
    assert len(tr) + len(va) == 20
    assert verify_no_video_leakage({"train": tr, "val": va}) == {}


def test_reward_ordering_and_penalties():
    perfect = compute_single_reward('{"start_time": 10.0, "end_time": 20.0}', 10.0, 20.0, 60.0, scheme="composite")
    partial = compute_single_reward('{"start_time": 12.0, "end_time": 22.0}', 10.0, 20.0, 60.0, scheme="composite")
    oob = compute_single_reward('{"start_time": 10.0, "end_time": 80.0}', 10.0, 20.0, 60.0, scheme="composite")
    bad_json = compute_single_reward("around ten to twenty seconds", 10.0, 20.0, 60.0, scheme="composite")

    assert math.isclose(perfect.total_reward, 1.0, abs_tol=1e-5)
    assert perfect.total_reward > partial.total_reward > 0.0
    assert oob.total_reward < 0.0
    assert bad_json.total_reward < oob.total_reward

    # Group advantage normalization + duplicate penalty check
    group = [
        '{"start_time": 10.0, "end_time": 20.0}',
        '{"start_time": 10.0, "end_time": 20.0}',
        '{"start_time": 15.0, "end_time": 25.0}',
        'bad output',
    ]
    bds, adv = compute_group_rewards_and_advantages(group, 10.0, 20.0, 60.0, duplicate_penalty=0.05)
    assert bds[1].total_reward < bds[0].total_reward
    assert adv[0] > adv[2] > adv[3]
    assert abs(float(adv.mean())) < 1e-4
