"""Single-worker async background runner executing real Qwen3-VL inference tasks."""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from backend.core.config import CONFIGS_DIR
from backend.database.models import InferenceTask, VideoRecord
from backend.database.session import SessionLocal
from backend.services.model_registry import registry
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("task_runner")

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tvg_infer")


def submit_inference_task(task_id: str) -> None:
    _EXECUTOR.submit(_run_task, task_id)


def _run_task(task_id: str) -> None:
    db = SessionLocal()
    try:
        task = db.get(InferenceTask, task_id)
        if task is None:
            return
        video = db.get(VideoRecord, task.video_id)
        if video is None:
            task.status = "failed"
            task.error_message = f"Video record '{task.video_id}' missing."
            task.finished_at = datetime.now(timezone.utc)
            db.commit()
            return

        task.status = "running"
        db.commit()

        predictor = registry.get_predictor(task.model_key)
        predictor.video_cfg["fps"] = float(task.fps)

        if task.sampling_mode == "dynamic":
            from src.models.dynamic_sampler import predict_dynamic_coarse_to_fine

            samp_cfg = load_config(CONFIGS_DIR / "sampling.yaml")
            dyn_cfg = dict(samp_cfg.get("dynamic", {}))
            if registry.profile == "local":
                dyn_cfg["coarse_max_frames"] = min(int(dyn_cfg.get("coarse_max_frames", 12)), 10)
                dyn_cfg["max_total_frames"] = min(int(dyn_cfg.get("max_total_frames", 20)), 20)
            res = predict_dynamic_coarse_to_fine(
                predictor=predictor,
                video_path=video.stored_path,
                query=task.query,
                dynamic_cfg=dyn_cfg,
                video_id=video.id,
                gt_start=task.gt_start,
                gt_end=task.gt_end,
                dataset="web_upload",
            )
        else:
            rec = predictor.predict_one(
                video_path=video.stored_path,
                query=task.query,
                video_id=video.id,
                gt_start=task.gt_start,
                gt_end=task.gt_end,
                dataset="web_upload",
            )
            res = rec.to_dict()

        parsed = res.get("parsed", {})
        task.pred_start = parsed.get("start_time")
        task.pred_end = parsed.get("end_time")
        task.tiou = res.get("tiou")
        task.json_valid = bool(parsed.get("json_valid"))
        task.time_valid = bool(parsed.get("time_valid"))
        task.error_type = parsed.get("error_type")
        task.raw_output = res.get("raw_output")
        task.sampled_timestamps = res.get("sampled_timestamps")
        task.coarse_proposal = res.get("coarse_proposal")
        task.num_frames = res.get("num_frames")
        task.latency_sec = res.get("latency_sec")
        task.peak_vram_mb = res.get("peak_vram_mb")
        task.status = "completed"
        task.finished_at = datetime.now(timezone.utc)
        db.commit()
        logger.info(f"Task {task_id} completed: pred=[{task.pred_start}, {task.pred_end}] tIoU={task.tiou}")
    except Exception as exc:
        logger.error(f"Task {task_id} failed: {exc}\n{traceback.format_exc()}")
        task = db.get(InferenceTask, task_id)
        if task is not None:
            task.status = "failed"
            task.error_message = f"{type(exc).__name__}: {exc}"
            task.finished_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()
