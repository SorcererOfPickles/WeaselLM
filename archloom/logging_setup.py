"""Rolling UTF-8 file logging and startup environment fingerprint."""

from __future__ import annotations

import logging
import platform
import sys
from logging.handlers import RotatingFileHandler

from archloom import __version__
from archloom.paths import get_logs_dir


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("archloom")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    log_path = get_logs_dir() / "archloom.log"
    handler = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    mode = "frozen_exe" if getattr(sys, "frozen", False) else "source"
    logger.info(
        "[UI] Startup v%s | mode=%s | OS=%s %s | Python=%s",
        __version__,
        mode,
        platform.system(),
        platform.release(),
        platform.python_version(),
    )
    return logger
