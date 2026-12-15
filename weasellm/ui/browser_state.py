"""Persistent dialog context shared by the file browser and the studio.

The in-app file browser remembers the last folder it visited in a small user-state
JSON file (``~/.weasellm/file_browser.json`` by default; tests redirect it through
``WEASELLM_FILE_BROWSER_STATE``).  This module owns that file so other parts of the
studio - notably the file-dialog defaults in :mod:`weasellm.ui.app` and the
project-aware save/load paths in :mod:`weasellm.ui.state` - can persist the last
project root next to ``last_dir`` without importing DearPyGui.

Keys:

``last_dir``
    Last directory successfully shown/navigated to by the file browser.
``recent``
    Recently visited directories, newest first.
``last_project_root``
    Absolute root of the last lightweight ``Project`` that was created, opened or
    had one of its model files saved.  It lets a fresh app session start its
    Open/Save dialogs in the project environment the user worked in last.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from weasellm import paths as weasellm_paths

#: Environment override for the remembered-state JSON, used by tests and automation.
STATE_ENV = "WEASELLM_FILE_BROWSER_STATE"
STATE_FILENAME = "file_browser.json"

LAST_DIR_KEY = "last_dir"
RECENT_KEY = "recent"
LAST_PROJECT_ROOT_KEY = "last_project_root"


def state_path() -> Path:
    """Path of the remembered-state JSON.

    Prefers ``weasellm.paths.state_dir()`` when available; otherwise uses the
    existing writable user-data directory (``~/.weasellm``).
    """
    override = os.environ.get(STATE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    state_dir = getattr(weasellm_paths, "state_dir", None)
    if callable(state_dir):
        try:
            return Path(state_dir()) / STATE_FILENAME
        except Exception:  # noqa: BLE001 - a broken helper must not break the dialog
            pass
    return weasellm_paths.get_user_data_dir() / STATE_FILENAME


def read_state() -> dict[str, Any]:
    """Load the state JSON; missing/corrupt files read as an empty mapping."""
    try:
        payload = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def write_state(payload: dict[str, Any]) -> None:
    """Atomically replace the state JSON (UTF-8, no BOM)."""
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            pass


def update_state(**updates: Any) -> None:
    """Merge ``updates`` into the state JSON, preserving unrelated keys."""
    payload = read_state()
    payload.update(updates)
    write_state(payload)


def remember_project_root(root: str | Path) -> Path:
    """Persist ``root`` as the last project environment used."""
    resolved = Path(root).expanduser().resolve(strict=False)
    if read_state().get(LAST_PROJECT_ROOT_KEY) != str(resolved):
        update_state(**{LAST_PROJECT_ROOT_KEY: str(resolved)})
    return resolved


def last_project_root() -> Path | None:
    """Return the last remembered project root if it still exists as a folder."""
    value = read_state().get(LAST_PROJECT_ROOT_KEY)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        candidate = Path(value).expanduser()
        if candidate.is_dir():
            return candidate.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        pass
    return None
