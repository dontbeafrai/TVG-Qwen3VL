"""Unified logging utility for console and file outputs."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

_CONFIGURED_LOGGERS: set[str] = set()


def get_logger(
    name: str = "tvg",
    log_dir: str | Path | None = "logs",
    log_file: str | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a configured logger writing to stdout and optionally a log file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if name in _CONFIGURED_LOGGERS and logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        fname = log_file or f"{name}_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_path / fname, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    _CONFIGURED_LOGGERS.add(name)
    return logger
