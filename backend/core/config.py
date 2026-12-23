"""Backend application configuration (supports SQLite locally and MySQL in production)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CONFIGS_DIR = PROJECT_ROOT / "configs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Defaults to SQLite for zero-friction local launch; set DATABASE_URL to mysql+pymysql://user:pass@host:3306/tvg for MySQL.
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'tvg_web.db').as_posix()}")

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "500"))
DEFAULT_PROFILE = os.getenv("TVG_PROFILE", "local")
