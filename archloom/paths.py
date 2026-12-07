"""Unified writable user-data paths and read-only resource resolution."""

from __future__ import annotations

import sys
from pathlib import Path


def get_resource_root() -> Path:
    """Return read-only resource root (compatible with PyInstaller _MEIPASS and source)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass) / "archloom"
    return Path(__file__).resolve().parent


def get_user_data_dir() -> Path:
    d = Path.home() / ".archloom"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_logs_dir() -> Path:
    d = get_user_data_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_projects_dir() -> Path:
    d = get_user_data_dir() / "projects"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_history_dir() -> Path:
    d = get_user_data_dir() / "history"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_exports_dir() -> Path:
    d = Path.home() / "archloom_exports"
    d.mkdir(parents=True, exist_ok=True)
    return d
