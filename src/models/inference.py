"""Baseline & adapter TVG inference engine with real video inputs, latency, and VRAM monitoring."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.data.frame_sampler import sample_fixed_fps
from src.data.video_loader import DecodedFrames, get_video_metadata
from src.evaluation.metrics import compute_tiou
from src.models.prompt import ParsedPrediction, build_tvg_prompt, parse_tvg_output
from src.models.qwen_loader import load_qwen3_vl
from src.utils.device import cleanup_memory, track_vram
from src.utils.logger import get_logger

logger = get_logger("inference")


@dataclass
class PredictionRecord:
    """Full auditable record for a single TVG prediction."""

    video_id: str
    video_path: str
    query: str
    duration: float
    dataset: str
    input_mode: str
    num_frames: int
    sampled_timestamps: list[float]
    prompt: str
    raw_output: str
    parsed: dict[str, Any]
    gt_start: float | None = None
    gt_end: float | None = None
    tiou: float | None = None
    tiou_clamped: float | None = None
    latency_sec: float = 0.0
    decode_sec: float = 0.0
    generate_sec: float = 0.0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    peak_vram_mb: float = 0.0
    peak_reserved_vram_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prepare_multimodal_inputs(
    processor: Any,
    prompt: str,
    video_path: str | Path,
    video_cfg: dict[str, Any],
    decoded: DecodedFrames | None = None,
):
    """Build exact model inputs for Qwen3-VL using either timestamped custom frames or native qwen-vl-utils."""
    import torch

    input_mode = video_cfg.get("input_mode", "custom_frames")

    if input_mode == "custom_frames":
        if decoded is None:
            decoded = sample_fixed_fps(
                video_path=video_path,
                fps=float(video_cfg.get("fps", 1.0)),
                min_frames=int(video_cfg.get("min_frames", 4)),
                max_frames=int(video_cfg.get("max_frames", 32)),
                min_pixels=int(video_cfg.get("min_pixels", 16384)),
                max_pixels=int(video_cfg.get("max_pixels", 128000)),
                backend=video_cfg.get("backend", "auto"),
                cache_enabled=bool(video_cfg.get("cache_enabled", True)),
                cache_dir=video_cfg.get("cache_dir", "data/cache/frames"),
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        video_metadata = decoded.to_qwen_video_metadata()

        # Pass true video_metadata + do_resize=False since frames were already patch-aligned resized
        proc_kwargs: dict[str, Any] = {
            "text": [chat_text],
            "videos": [decoded.frames],
            "video_metadata": [video_metadata],
            "do_sample_frames": False,
            "do_resize": False,
            "cap_pixels_per_frame": False,
            "return_tensors": "pt",
        }
        try:
            inputs = processor(**proc_kwargs)
        except TypeError:
            # Compatibility fallback if processor version rejects optional flags
            proc_kwargs.pop("cap_pixels_per_frame", None)
            proc_kwargs.pop("do_sample_frames", None)
            inputs = processor(**proc_kwargs)

        return inputs, decoded

    if input_mode == "native_qwen":
        from qwen_vl_utils import process_vision_info

        meta = get_video_metadata(video_path, backend=video_cfg.get("backend", "auto"))
        video_elem: dict[str, Any] = {
            "type": "video",
            "video": str(Path(video_path).resolve()),
            "fps": float(video_cfg.get("fps", 1.0)),
            "max_frames": int(video_cfg.get("max_frames", 32)),
            "max_pixels": int(video_cfg.get("max_pixels", 128000)),
            "min_pixels": int(video_cfg.get("min_pixels", 16384)),
        }
        messages = [
            {
                "role": "user",
                "content": [
                    video_elem,
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            [messages],
            return_video_kwargs=True,
            image_patch_size=16,
            return_video_metadata=True,
        )
        video_metadatas = None
        if video_inputs is not None:
            video_inputs, video_metadatas = zip(*video_inputs)
            video_inputs, video_metadatas = list(video_inputs), list(video_metadatas)

        inputs = processor(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            video_metadata=video_metadatas,
            do_resize=False,
            return_tensors="pt",
            **video_kwargs,
        )

        # Build lightweight DecodedFrames summary for logging real metadata
        vmeta = video_metadatas[0] if video_metadatas else {}
        ts_list: list[float] = []
        if isinstance(vmeta, dict) and vmeta.get("frames_indices") and vmeta.get("fps"):
            ts_list = [round(i / float(vmeta["fps"]), 4) for i in vmeta["frames_indices"]]
        dummy_decoded = DecodedFrames(
            frames=[],
            timestamps=ts_list,
            frame_indices=list(vmeta.get("frames_indices", [])) if isinstance(vmeta, dict) else [],
            metadata=meta,
            sampled_fps=float(video_cfg.get("fps", 1.0)),
        )
        return inputs, dummy_decoded

    raise ValueError(f"Unsupported video.input_mode: {input_mode}")


def reset_qwen_rope_deltas(model: Any) -> None:
    """Clear cached M-RoPE deltas across wrapped/unwrapped Qwen3VL models to prevent stale offsets."""
    candidates = [model]
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates.append(inner)
    base = getattr(model, "base_model", None)
    if base is not None:
        candidates.append(base)
        base_model = getattr(base, "model", None)
        if base_model is not None:
            candidates.append(base_model)
            if getattr(base_model, "model", None) is not None:
                candidates.append(base_model.model)
    for obj in candidates:
        if hasattr(obj, "rope_deltas"):
            obj.rope_deltas = None


class TVGPredictor:
    """Single-video and batch TVG predictor backed by real Qwen3-VL inference."""

    def __init__(self, cfg: dict[str, Any], adapter_path: str | None = None):
        self.cfg = cfg
        self.model, self.processor = load_qwen3_vl(cfg["model"], adapter_path=adapter_path)
        self.model.eval()
        self.video_cfg = cfg.get("video", {})
        self.prompt_cfg = cfg.get("prompt", {})
        self.gen_cfg = cfg.get("generation", {})

    def predict_one(
        self,
        video_path: str | Path,
        query: str,
        video_id: str | None = None,
        gt_start: float | None = None,
        gt_end: float | None = None,
        dataset: str = "custom",
        decoded: DecodedFrames | None = None,
    ) -> PredictionRecord:
        import torch

        t0 = time.perf_counter()
        vpath = Path(video_path)
        vid = video_id or vpath.stem
        input_mode = self.video_cfg.get("input_mode", "custom_frames")

        t_dec0 = time.perf_counter()
        if input_mode == "custom_frames" and decoded is None:
            decoded = sample_fixed_fps(
                video_path=vpath,
                fps=float(self.video_cfg.get("fps", 1.0)),
                min_frames=int(self.video_cfg.get("min_frames", 4)),
                max_frames=int(self.video_cfg.get("max_frames", 32)),
                min_pixels=int(self.video_cfg.get("min_pixels", 16384)),
                max_pixels=int(self.video_cfg.get("max_pixels", 128000)),
                backend=self.video_cfg.get("backend", "auto"),
                cache_enabled=bool(self.video_cfg.get("cache_enabled", True)),
                cache_dir=self.video_cfg.get("cache_dir", "data/cache/frames"),
            )
            meta = decoded.metadata
            ts_hint = decoded.timestamps
        else:
            meta = decoded.metadata if decoded is not None else get_video_metadata(
                vpath, backend=self.video_cfg.get("backend", "auto")
            )
            ts_hint = decoded.timestamps if decoded is not None else None
        decode_sec = time.perf_counter() - t_dec0

        prompt = build_tvg_prompt(
            query=query,
            duration=meta.duration,
            timestamps=ts_hint,
            language=self.prompt_cfg.get("language", "zh"),
            include_duration_hint=bool(self.prompt_cfg.get("include_duration_hint", True)),
            include_frame_timestamps=bool(self.prompt_cfg.get("include_frame_timestamps", True)),
        )

        inputs, used_decoded = prepare_multimodal_inputs(
            processor=self.processor,
            prompt=prompt,
            video_path=vpath,
            video_cfg=self.video_cfg,
            decoded=decoded,
        )

        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(self.gen_cfg.get("max_new_tokens", 128)),
            "do_sample": bool(self.gen_cfg.get("do_sample", False)),
            "repetition_penalty": float(self.gen_cfg.get("repetition_penalty", 1.0)),
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = float(self.gen_cfg.get("temperature", 0.7))
            gen_kwargs["top_p"] = float(self.gen_cfg.get("top_p", 0.9))

        with track_vram() as vram_stats:
            t_gen0 = time.perf_counter()
            reset_qwen_rope_deltas(self.model)
            with torch.inference_mode():
                generated_ids = self.model.generate(**inputs, **gen_kwargs)
            generate_sec = time.perf_counter() - t_gen0

        trimmed = [out_ids[prompt_tokens:] for out_ids in generated_ids]
        generated_tokens = int(trimmed[0].shape[-1])
        raw_output = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        parsed: ParsedPrediction = parse_tvg_output(raw_output, duration=meta.duration)

        tiou = None
        tiou_clamped = None
        if gt_start is not None and gt_end is not None:
            if parsed.time_valid and parsed.start_time is not None and parsed.end_time is not None:
                tiou = round(compute_tiou(parsed.start_time, parsed.end_time, gt_start, gt_end), 4)
            else:
                tiou = 0.0
            if (
                parsed.clamped_start is not None
                and parsed.clamped_end is not None
                and parsed.clamped_end > parsed.clamped_start
            ):
                tiou_clamped = round(
                    compute_tiou(parsed.clamped_start, parsed.clamped_end, gt_start, gt_end), 4
                )
            else:
                tiou_clamped = 0.0

        total_sec = time.perf_counter() - t0
        num_frames = len(used_decoded.timestamps)
        record = PredictionRecord(
            video_id=vid,
            video_path=str(vpath),
            query=query,
            duration=meta.duration,
            dataset=dataset,
            input_mode=input_mode,
            num_frames=num_frames,
            sampled_timestamps=used_decoded.timestamps,
            prompt=prompt,
            raw_output=raw_output,
            parsed=parsed.to_dict(),
            gt_start=gt_start,
            gt_end=gt_end,
            tiou=tiou,
            tiou_clamped=tiou_clamped,
            latency_sec=round(total_sec, 4),
            decode_sec=round(decode_sec, 4),
            generate_sec=round(generate_sec, 4),
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            peak_vram_mb=vram_stats["peak_allocated_mb"],
            peak_reserved_vram_mb=vram_stats["peak_reserved_mb"],
        )
        return record

    def predict_batch(
        self,
        samples: list[dict[str, Any]],
        output_jsonl: str | Path | None = None,
    ) -> list[PredictionRecord]:
        """Run inference over a list of sample dicts sequentially (memory-safe) and optionally save JSONL."""
        records: list[PredictionRecord] = []
        out_file = Path(output_jsonl) if output_jsonl else None
        if out_file:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text("", encoding="utf-8")

        for idx, sample in enumerate(samples, 1):
            rec = self.predict_one(
                video_path=sample["video_path"],
                query=sample["query"],
                video_id=sample.get("video_id"),
                gt_start=sample.get("start"),
                gt_end=sample.get("end"),
                dataset=sample.get("dataset", "custom"),
            )
            records.append(rec)
            if out_file:
                with out_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            logger.info(
                f"[{idx}/{len(samples)}] {rec.video_id} | valid={rec.parsed['time_valid']} | "
                f"pred=[{rec.parsed['start_time']}, {rec.parsed['end_time']}] | "
                f"tIoU={rec.tiou} | latency={rec.latency_sec:.2f}s | peak_vram={rec.peak_vram_mb:.0f}MB"
            )
            if idx % 10 == 0:
                cleanup_memory()
        return records
