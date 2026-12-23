"""Multimodal SFT data collator for Qwen3-VL video temporal grounding.

Builds `<|im_start|>user <video><prompt><|im_end|><|im_start|>assistant <target JSON><|im_end|>`
through the official processor (real `pixel_values_videos` + `video_grid_thw`), then masks every label
token except the assistant answer tokens (+ closing `<|im_end|>`), so the loss is

    L_SFT = - sum_t log P(y_t | y_<t, video, query)   over answer tokens only.
"""

from __future__ import annotations

from typing import Any

import torch

IGNORE_INDEX = -100


def _find_assistant_start(ids: list[int], im_start_id: int, assistant_ids: list[int]) -> int:
    """Return index of first answer token (after the LAST `<|im_start|>assistant\\n`)."""
    n = len(assistant_ids)
    for i in range(len(ids) - n - 1, -1, -1):
        if ids[i] == im_start_id and ids[i + 1 : i + 1 + n] == assistant_ids:
            return i + 1 + n
    raise ValueError("Assistant header not found in input_ids; chat template mismatch.")


class TVGSFTCollator:
    """Collate TVGDataset items into padded multimodal training batches with answer-only labels."""

    def __init__(self, processor: Any, max_length: int | None = None, train: bool = True):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.train = train
        self.im_start_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.assistant_ids = self.tokenizer.encode("assistant\n", add_special_tokens=False)
        self.pad_id = (
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        )

    def build_texts(self, item: dict[str, Any]) -> tuple[str, str]:
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": item["prompt"]}]}]
        prompt_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not self.train:
            return prompt_text, prompt_text
        if item.get("target_text") is None:
            raise ValueError(f"Training sample {item.get('video_id')} has no target.")
        full_text = prompt_text + item["target_text"] + "<|im_end|>\n"
        return prompt_text, full_text

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        texts, videos, metas = [], [], []
        for it in items:
            _, full = self.build_texts(it)
            texts.append(full)
            videos.append(it["decoded"].frames)
            metas.append(it["decoded"].to_qwen_video_metadata())

        self.tokenizer.padding_side = "right" if self.train else "left"
        proc_kwargs: dict[str, Any] = {
            "text": texts,
            "videos": videos,
            "video_metadata": metas,
            "do_sample_frames": False,
            "do_resize": False,
            "cap_pixels_per_frame": False,
            "padding": True,
            "return_tensors": "pt",
        }
        try:
            batch = self.processor(**proc_kwargs)
        except TypeError:
            proc_kwargs.pop("cap_pixels_per_frame", None)
            batch = self.processor(**proc_kwargs)

        if self.train:
            labels = torch.full_like(batch["input_ids"], IGNORE_INDEX)
            for b in range(batch["input_ids"].shape[0]):
                ids = batch["input_ids"][b].tolist()
                valid_len = int(batch["attention_mask"][b].sum().item())
                start = _find_assistant_start(ids[:valid_len], self.im_start_id, self.assistant_ids)
                labels[b, start:valid_len] = batch["input_ids"][b, start:valid_len]
            batch["labels"] = labels

        batch["meta"] = [
            {
                "video_id": it["video_id"], "video_path": it["video_path"], "query": it["query"],
                "duration": it["duration"], "start": it.get("start"), "end": it.get("end"),
                "dataset": it.get("dataset"), "num_frames": len(it["decoded"].frames),
            }
            for it in items
        ]
        return batch
