"""Environment & Qwen3-VL-2B compatibility verification script."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.device import get_system_resources


def check_package(import_name: str, dist_name: str | None = None) -> dict:
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "installed")
        return {"name": dist_name or import_name, "installed": True, "version": str(version)}
    except Exception as exc:
        return {
            "name": dist_name or import_name,
            "installed": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def check_qwen3_vl_api() -> dict:
    result = {
        "qwen3_vl_class": False,
        "auto_image_text_class": False,
        "qwen3_vl_processor": False,
        "qwen_vl_utils_process_vision_info": False,
        "bitsandbytes_available": False,
        "trl_grpo_trainer": False,
        "notes": [],
    }
    try:
        from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
        result["qwen3_vl_class"] = True
    except Exception as exc:
        result["notes"].append(f"Qwen3VLForConditionalGeneration import failed: {exc}")

    try:
        from transformers import AutoModelForImageTextToText  # noqa: F401
        result["auto_image_text_class"] = True
    except Exception as exc:
        result["notes"].append(f"AutoModelForImageTextToText import failed: {exc}")

    try:
        from transformers import Qwen3VLProcessor  # noqa: F401
        result["qwen3_vl_processor"] = True
    except Exception as exc:
        result["notes"].append(f"Qwen3VLProcessor import failed: {exc}")

    try:
        from qwen_vl_utils import process_vision_info  # noqa: F401
        result["qwen_vl_utils_process_vision_info"] = True
    except Exception as exc:
        result["notes"].append(f"qwen_vl_utils.process_vision_info import failed: {exc}")

    try:
        import bitsandbytes  # noqa: F401
        result["bitsandbytes_available"] = True
    except Exception as exc:
        result["notes"].append(f"bitsandbytes unavailable: {exc}")

    try:
        from trl import GRPOTrainer  # noqa: F401
        result["trl_grpo_trainer"] = True
    except Exception as exc:
        result["notes"].append(f"trl.GRPOTrainer unavailable: {exc}")

    return result


def evaluate_local_capability(resources_dict: dict) -> dict:
    gpus = resources_dict.get("gpus", [])
    if not gpus:
        return {
            "recommended_profile": "cpu_debug",
            "max_vram_gb": 0.0,
            "free_vram_gb": 0.0,
            "can_run_baseline_4bit": False,
            "can_run_baseline_bf16": False,
            "can_run_qlora_sft_small": False,
            "can_run_full_sft": False,
            "can_run_full_grpo": False,
            "summary": "No GPU detected. Use local machine for data/dev/tests and cloud GPU for model runs.",
        }

    total_gb = round(gpus[0]["total_vram_mb"] / 1024.0, 2)
    free_gb = round(gpus[0]["free_vram_mb"] / 1024.0, 2)
    can_4bit = total_gb >= 5.5
    can_bf16 = total_gb >= 7.5
    can_qlora = total_gb >= 6.0
    can_full = total_gb >= 16.0
    can_grpo = total_gb >= 20.0

    notes = []
    if free_gb < total_gb - 1.5:
        notes.append(
            f"Note: {total_gb - free_gb:.2f} GB VRAM is currently occupied by other desktop processes; "
            f"closing browsers/video apps frees more headroom."
        )
    if total_gb < 12:
        notes.append(
            "Local GPU is suitable for code dev, 4-bit Baseline inference, small-scale debugging, "
            "and Web demo deployment (4-bit). Full BF16 SFT, GRPO (G>=4), and full-dataset evals "
            "should run on a cloud GPU (>=24GB VRAM, e.g., RTX 4090 / L40S / A100)."
        )

    return {
        "recommended_profile": "local" if total_gb < 16 else "cloud",
        "max_vram_gb": total_gb,
        "free_vram_gb": free_gb,
        "can_run_baseline_4bit": can_4bit,
        "can_run_baseline_bf16": can_bf16,
        "can_run_qlora_sft_small": can_qlora,
        "can_run_full_sft": can_full,
        "can_run_full_grpo": can_grpo,
        "summary": " ".join(notes) if notes else "GPU has ample VRAM for full BF16 SFT and GRPO.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check hardware, dependencies, and Qwen3-VL compatibility.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()

    resources = get_system_resources(ROOT).to_dict()
    packages_to_check = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("transformers", "transformers"),
        ("peft", "peft"),
        ("trl", "trl"),
        ("accelerate", "accelerate"),
        ("bitsandbytes", "bitsandbytes"),
        ("qwen_vl_utils", "qwen-vl-utils"),
        ("av", "av (PyAV)"),
        ("cv2", "opencv-python"),
        ("decord", "decord"),
        ("PIL", "Pillow"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("yaml", "PyYAML"),
        ("tensorboard", "tensorboard"),
        ("datasets", "datasets"),
        ("fastapi", "fastapi"),
        ("sqlalchemy", "sqlalchemy"),
        ("uvicorn", "uvicorn"),
    ]
    pkg_results = [check_package(imp, dist) for imp, dist in packages_to_check]
    api_results = check_qwen3_vl_api()
    capability = evaluate_local_capability(resources)

    report = {
        "system": resources,
        "packages": pkg_results,
        "qwen3_vl_api": api_results,
        "capability_assessment": capability,
    }

    print("=" * 72)
    print("TVG-Qwen3VL Environment Check")
    print("=" * 72)
    print(f"OS             : {resources['os_name']}")
    print(f"Python         : {resources['python_version']} ({sys.executable})")
    print(f"PyTorch        : {resources['torch_version']} | CUDA available: {resources['cuda_available']} | CUDA: {resources['cuda_version']}")
    print(f"Disk Free (E:) : {resources['disk_free_gb']} GB")
    if resources["ram_total_gb"] is not None:
        print(f"RAM            : {resources['ram_available_gb']} / {resources['ram_total_gb']} GB free")
    for g in resources["gpus"]:
        print(
            f"GPU [{g['index']}]        : {g['name']} | "
            f"{g['free_vram_mb']:.0f} / {g['total_vram_mb']:.0f} MiB free | "
            f"CC={g['compute_capability']} | BF16={g['supports_bf16']} | Driver={g['driver_version']}"
        )

    print("\n--- Package Status ---")
    for p in pkg_results:
        status = p["version"] if p["installed"] else "MISSING"
        print(f"  {p['name']:<20s}: {status}")

    print("\n--- Qwen3-VL Compatibility ---")
    for k, v in api_results.items():
        if k != "notes":
            print(f"  {k:<36s}: {v}")
    for note in api_results["notes"]:
        print(f"  NOTE: {note}")

    print("\n--- Hardware Capability Assessment ---")
    for k, v in capability.items():
        if k != "summary":
            print(f"  {k:<28s}: {v}")
    print(f"  Summary: {capability['summary']}")
    print("=" * 72)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
