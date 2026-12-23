"""Hardware introspection, GPU VRAM monitoring, and dtype helpers."""

from __future__ import annotations

import gc
import platform
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass
class GPUInfo:
    index: int
    name: str
    total_vram_mb: float
    free_vram_mb: float
    used_vram_mb: float
    compute_capability: str | None = None
    driver_version: str | None = None
    supports_bf16: bool = False


@dataclass
class SystemResources:
    os_name: str
    python_version: str
    cuda_available: bool
    cuda_version: str | None
    torch_version: str | None
    gpu_count: int
    gpus: list[GPUInfo]
    disk_free_gb: float
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_nvidia_smi() -> list[dict[str, Any]]:
    """Query GPU memory via nvidia-smi even when PyTorch CUDA is unavailable."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10)
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "total_vram_mb": float(parts[2]),
                        "used_vram_mb": float(parts[3]),
                        "free_vram_mb": float(parts[4]),
                        "driver_version": parts[5],
                    }
                )
        return gpus
    except Exception:
        return []


def get_system_resources(workspace_path: str | Path = ".") -> SystemResources:
    """Collect real hardware and PyTorch CUDA information."""
    disk = shutil.disk_usage(Path(workspace_path).resolve())
    disk_free_gb = round(disk.free / (1024**3), 2)

    ram_total_gb = None
    ram_available_gb = None
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_available_gb = round(vm.available / (1024**3), 2)
    except Exception:
        pass

    torch_version = None
    cuda_version = None
    cuda_available = False
    gpus: list[GPUInfo] = []
    smi_gpus = {g["index"]: g for g in query_nvidia_smi()}

    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                free_b, total_b = torch.cuda.mem_get_info(i)
                used_b = total_b - free_b
                supports_bf16 = bool(props.major >= 8)
                driver_ver = smi_gpus.get(i, {}).get("driver_version")
                gpus.append(
                    GPUInfo(
                        index=i,
                        name=props.name,
                        total_vram_mb=round(total_b / (1024**2), 1),
                        free_vram_mb=round(free_b / (1024**2), 1),
                        used_vram_mb=round(used_b / (1024**2), 1),
                        compute_capability=f"{props.major}.{props.minor}",
                        driver_version=driver_ver,
                        supports_bf16=supports_bf16,
                    )
                )
    except ImportError:
        pass

    if not gpus and smi_gpus:
        for idx in sorted(smi_gpus):
            g = smi_gpus[idx]
            gpus.append(
                GPUInfo(
                    index=g["index"],
                    name=g["name"],
                    total_vram_mb=g["total_vram_mb"],
                    free_vram_mb=g["free_vram_mb"],
                    used_vram_mb=g["used_vram_mb"],
                    driver_version=g["driver_version"],
                )
            )

    return SystemResources(
        os_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        torch_version=torch_version,
        gpu_count=len(gpus),
        gpus=gpus,
        disk_free_gb=disk_free_gb,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
    )


def resolve_torch_dtype(name: str):
    """Map config string to torch.dtype."""
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": "auto",
    }
    key = str(name).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}. Choose from {list(mapping.keys())}")
    return mapping[key]


def cleanup_memory() -> None:
    """Release unused Python objects and CUDA cache."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@contextmanager
def track_vram(device_index: int = 0) -> Iterator[dict[str, float]]:
    """Track allocated/reserved/peak GPU VRAM (MB) during a code block."""
    stats: dict[str, float] = {
        "allocated_before_mb": 0.0,
        "allocated_after_mb": 0.0,
        "peak_allocated_mb": 0.0,
        "peak_reserved_mb": 0.0,
    }
    try:
        import torch

        use_cuda = torch.cuda.is_available()
    except ImportError:
        use_cuda = False

    if use_cuda:
        torch.cuda.synchronize(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)
        stats["allocated_before_mb"] = round(torch.cuda.memory_allocated(device_index) / (1024**2), 1)

    try:
        yield stats
    finally:
        if use_cuda:
            torch.cuda.synchronize(device_index)
            stats["allocated_after_mb"] = round(torch.cuda.memory_allocated(device_index) / (1024**2), 1)
            stats["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated(device_index) / (1024**2), 1)
            stats["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(device_index) / (1024**2), 1)
