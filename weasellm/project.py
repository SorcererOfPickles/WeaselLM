"""Lightweight multi-model Project + flat export.

A *project* is a plain folder that holds several independent models::

    <project>/project.json        lightweight index (stable model_id, relative paths)
    <project>/models/*.loom       every editable model blueprint (any file name)
    <project>/exports/<name>.py   generated model source, named after the model
    <project>/exports/<name>.json generated config, matched to the model by name
    <project>/exports/train.py    ONE shared training entry for all models
    <project>/runs/<model_id>/<run_id>/architecture.json + run.json + checkpoint
    <project>/.weasellm/export_bundle/  Wind-Tunnel / explicit verify bundle only

Everything stored in ``project.json`` is relative to the project folder, so the
whole directory can be moved without breaking any reference.  A model's identity
is its immutable ``model_id``: renaming changes its display name and file names
but keeps the id (and therefore its run history); duplicating a model creates a
new id.  Exports are flat - one ``.py`` + ``.json`` pair per model - never a
timestamped directory and never a second copy of the source under another name.

``exports/`` is reserved for the flat layout: project export never writes the
old bundle (``full_model/``, ``wind_tunnel/``, ``architecture.json``,
``requirements.txt``) there, and exporting removes any such leftovers from an
older version (while keeping flat exports of other models and unrelated user
files).  The bundle layout still exists for the Wind Tunnel and the explicit
"Export & Verify" flow, but it lives in the hidden
``<project>/.weasellm/export_bundle/`` cache and is only created when one of
those flows runs.  A standalone (non-project) export keeps its bundle layout.

The compiler is untouched: this module calls the same validation/codegen path as
:func:`weasellm.main.export_blueprint` and only chooses where the artefacts land.
Opening a standalone ``.loom`` file keeps working; a Project is always optional.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_INDEX = "project.json"
MODELS_DIR = "models"
EXPORTS_DIR = "exports"
RUNS_DIR = "runs"
TRAIN_SCRIPT = "train.py"
SCHEMA_VERSION = 1
#: Hidden per-project cache for the Wind-Tunnel / explicit-verify bundle.
BUNDLE_CACHE_DIR = ".weasellm"
BUNDLE_DIR = "export_bundle"
#: Entries written by the old bundle export; project exports clean them up.
LEGACY_BUNDLE_DIRS = ("full_model", "wind_tunnel")
LEGACY_BUNDLE_FILES = ("model.py", "architecture.json", "requirements.txt")

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_TRAIN_TEMPLATE = _TEMPLATES_DIR / "project_train.py.tmpl"

#: Characters that cannot appear in a Windows file name (the strictest target).
_ILLEGAL_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _remember_project_used(root: Path) -> None:
    """Record the project as the last environment used by the studio dialogs.

    The state lives in the file browser's user-state JSON (see
    :mod:`weasellm.ui.browser_state`); it is a convenience only, so a broken or
    unwritable state file must never fail a project operation.
    """
    try:
        from weasellm.ui import browser_state

        browser_state.remember_project_root(root)
    except Exception:  # noqa: BLE001
        pass


def clean_model_name(name: object) -> str:
    """Validate and normalise a user-visible model name (Unicode/spaces allowed)."""
    text = str(name if name is not None else "").strip()
    if not text:
        raise ValueError("model name must not be empty")
    return text


def safe_filename(name: str) -> str:
    """Map a model name to a legal file stem (Unicode and spaces are preserved)."""
    cleaned = _ILLEGAL_FILENAME_CHARS.sub("_", str(name).strip())
    cleaned = cleaned.rstrip(" .")
    if not cleaned:
        cleaned = "model"
    if cleaned.upper() in _RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    # Keep the stem usable: a leading dot would make the file hidden on Unix.
    cleaned = cleaned.lstrip(".")
    return cleaned or "model"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` next to ``path`` and replace atomically (UTF-8, no BOM)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_dict(value: Any, *, label: str = "value") -> dict:
    if value is None:
        return {}
    if isinstance(value, dict):
        return copy.deepcopy(value)
    if isinstance(value, (str, Path)):
        candidate = Path(value)
        if candidate.is_file():
            loaded = _read_json(candidate)
            if not isinstance(loaded, dict):
                raise ValueError(f"{label} {candidate} must contain a JSON object")
            return loaded
        if isinstance(value, str) and value.lstrip().startswith("{"):
            loaded = json.loads(value)
            if isinstance(loaded, dict):
                return loaded
    raise ValueError(f"{label} must be a dict, a JSON string or a path to a JSON file")


def _blueprint_text(blueprint: Any) -> str:
    """Validate a blueprint and return its canonical JSON text."""
    from weasellm.schema import ArchBlueprint

    if isinstance(blueprint, ArchBlueprint):
        return blueprint.model_dump_json(indent=2, by_alias=True)
    if isinstance(blueprint, dict):
        return ArchBlueprint.model_validate(blueprint).model_dump_json(indent=2, by_alias=True)
    text = str(blueprint)
    ArchBlueprint.model_validate_json(text)  # refuse a corrupt blueprint early
    return text


def _snapshot_text(blueprint: Any, model_path: Path) -> str:
    """Return the immutable architecture snapshot text for a run."""
    if blueprint is None:
        return model_path.read_text(encoding="utf-8")
    return _blueprint_text(blueprint)


def _same_file(first: Path, second: Path) -> bool:
    try:
        return Path(first).resolve() == Path(second).resolve() or os.path.samefile(first, second)
    except OSError:
        return False


def _move_file(old: Path, new: Path) -> None:
    """Move/rename ``old`` to ``new`` (handles case-only renames on Windows)."""
    old = Path(old)
    new = Path(new)
    if not old.exists():
        return
    if new.exists() and not _same_file(old, new):
        raise ValueError(f"target file already exists: {new}")
    new.parent.mkdir(parents=True, exist_ok=True)
    if _same_file(old, new):
        if old.name == new.name and old.parent == new.parent:
            return
        # Case-only rename: Windows reports the same file for both names, so go
        # through a temporary name first.
        tmp = old.with_name(f".{old.name}.{uuid.uuid4().hex[:8]}.rename")
        old.rename(tmp)
        tmp.rename(new)
        return
    old.rename(new)


@dataclass
class ModelEntry:
    """One model in the project index (all paths are relative to the root)."""

    model_id: str
    name: str
    path: str
    python_path: str
    config_path: str
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "path": self.path,
            "exports": {"python": self.python_path, "config": self.config_path},
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelEntry":
        path = str(raw.get("path") or "")
        raw_name = str(raw.get("name") or "").strip()
        if raw_name:
            name = clean_model_name(raw_name)
        elif path:
            # No explicit project name: the loom file's stem is the default
            # model/export name (Chinese names and spaces are preserved).
            name = clean_model_name(Path(path).stem)
        else:
            name = clean_model_name(raw.get("model_id") or "model")
        default_py, default_cfg = _default_exports(name)
        exports = raw.get("exports") if isinstance(raw.get("exports"), dict) else {}
        python_path = str(exports.get("python") or raw.get("python") or default_py)
        config_path = str(exports.get("config") or raw.get("config") or default_cfg)
        if not path:
            path = f"{MODELS_DIR}/{safe_filename(name)}.loom"
        return cls(
            model_id=str(raw.get("model_id") or ""),
            name=name,
            path=Path(path).as_posix(),
            python_path=Path(python_path).as_posix(),
            config_path=Path(config_path).as_posix(),
            created_at=str(raw.get("created_at") or ""),
            updated_at=str(raw.get("updated_at") or ""),
        )


def _default_exports(name: str) -> tuple[str, str]:
    stem = safe_filename(name)
    return f"{EXPORTS_DIR}/{stem}.py", f"{EXPORTS_DIR}/{stem}.json"


@dataclass
class ExportResult:
    """What :meth:`Project.export_model` wrote for one model."""

    model_id: str
    name: str
    python_path: Path
    config_path: Path
    train_path: Path
    exports_dir: Path


@dataclass
class RunRecord:
    """A persisted run record (immutable architecture snapshot + run config)."""

    model_id: str
    run_id: str
    model_name: str
    directory: Path
    snapshot_path: Path
    record_path: Path
    architecture_hash: str
    config: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "run_id": self.run_id,
            "directory": str(self.directory),
            "snapshot_path": str(self.snapshot_path),
            "record_path": str(self.record_path),
            "architecture_hash": self.architecture_hash,
            "config": copy.deepcopy(self.config),
            "results": copy.deepcopy(self.results),
            "created_at": self.created_at,
        }


class Project:
    """Lightweight project index over a folder (see module docstring)."""

    def __init__(self, root: Path, data: dict | None = None) -> None:
        self.root = Path(root).resolve()
        self._data: dict = data if isinstance(data, dict) else {}
        self._models: list[ModelEntry] = [
            ModelEntry.from_dict(item)
            for item in (self._data.get("models") or [])
            if isinstance(item, dict)
        ]
        # Tolerate an index written without ids (hand-made / early versions).
        used: set[str] = set()
        for entry in self._models:
            if not entry.model_id or entry.model_id in used:
                entry.model_id = self._new_model_id()
            used.add(entry.model_id)

    # ------------------------------------------------------------------ paths
    @property
    def index_path(self) -> Path:
        return self.root / PROJECT_INDEX

    @property
    def models_dir(self) -> Path:
        return self.root / MODELS_DIR

    @property
    def exports_dir(self) -> Path:
        return self.root / EXPORTS_DIR

    @property
    def runs_dir(self) -> Path:
        return self.root / RUNS_DIR

    @property
    def bundle_dir(self) -> Path:
        """Where the Wind-Tunnel / explicit-verify bundle lands (never in exports/)."""
        return self.root / BUNDLE_CACHE_DIR / BUNDLE_DIR

    def resolve_path(self, path: str | Path) -> Path:
        """Resolve a project-relative path against the project root."""
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate.resolve()
        return (self.root / candidate).resolve()

    def relative_path(self, path: str | Path) -> str:
        """Return ``path`` relative to the project root (stored in project.json)."""
        resolved = self.resolve_path(path)
        try:
            return resolved.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise ValueError(f"path is outside project {self.root}: {path}") from exc

    # ------------------------------------------------------------- lifecycle
    @classmethod
    def create(cls, root: str | Path, *, name: str | None = None, exist_ok: bool = False) -> "Project":
        """Create a new project folder (``project.json`` + models/exports/runs)."""
        root_path = Path(root).expanduser().resolve()
        if (root_path / PROJECT_INDEX).exists():
            if exist_ok:
                return cls.open(root_path)
            raise FileExistsError(f"a project already exists at {root_path}")
        root_path.mkdir(parents=True, exist_ok=True)
        for directory in (MODELS_DIR, EXPORTS_DIR, RUNS_DIR):
            (root_path / directory).mkdir(exist_ok=True)
        now = _now()
        data = {
            "schema_version": SCHEMA_VERSION,
            "name": name or root_path.name,
            "created_at": now,
            "updated_at": now,
            "current_model": None,
            "models": [],
        }
        project = cls(root_path, data)
        project.save()
        _remember_project_used(project.root)
        return project

    @classmethod
    def open(cls, root_or_index: str | Path) -> "Project":
        """Open a project from its root folder or its ``project.json``."""
        candidate = Path(root_or_index).expanduser()
        if candidate.is_file() and candidate.name != PROJECT_INDEX:
            found = cls.find_for_path(candidate)
            if found is not None:
                return found
        if candidate.is_file():
            root = candidate.parent
        else:
            root = candidate
        root = root.resolve()
        index = root / PROJECT_INDEX
        if not index.is_file():
            raise FileNotFoundError(f"not a WeaselLM project (no {PROJECT_INDEX}): {root}")
        data = _read_json(index)
        if not isinstance(data, dict):
            raise ValueError(f"invalid project index: {index}")
        version = int(data.get("schema_version") or SCHEMA_VERSION)
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"project {index} was written by a newer version (schema {version})"
            )
        project = cls(root, data)
        _remember_project_used(project.root)
        return project

    @classmethod
    def is_project_dir(cls, path: str | Path) -> bool:
        return (Path(path) / PROJECT_INDEX).is_file()

    @classmethod
    def find_for_path(cls, loom_path: str | Path) -> "Project | None":
        """Return the project that owns ``loom_path`` (a model under ``models/``), or None.

        A standalone ``.loom`` file outside a project returns ``None`` - projects are
        never required.
        """
        path = Path(loom_path).expanduser()
        try:
            resolved = path.resolve()
        except OSError:
            return None
        if resolved.suffix.lower() != ".loom":
            return None
        for parent in resolved.parents:
            index = parent / PROJECT_INDEX
            if not index.is_file():
                continue
            try:
                project = cls.open(parent)
            except (OSError, ValueError):
                continue
            if project.model_for_path(resolved) is not None:
                return project
            try:
                rel = resolved.relative_to(project.root)
            except ValueError:
                continue
            if rel.parts and rel.parts[0] == MODELS_DIR:
                return project
        return None

    def save(self) -> None:
        """Write ``project.json`` atomically (all paths stay relative)."""
        self._data["schema_version"] = SCHEMA_VERSION
        self._data["name"] = str(self._data.get("name") or self.root.name)
        self._data["current_model"] = self._current_id()
        self._data["models"] = [entry.to_dict() for entry in self._models]
        self._data["updated_at"] = _now()
        _atomic_write_text(
            self.index_path,
            json.dumps(self._data, indent=2, ensure_ascii=False) + "\n",
        )
        _remember_project_used(self.root)

    def reload(self) -> None:
        loaded = Project.open(self.root)
        self._data = loaded._data
        self._models = loaded._models

    # ---------------------------------------------------------------- models
    def _new_model_id(self) -> str:
        used = {entry.model_id for entry in getattr(self, "_models", [])}
        while True:
            candidate = f"m_{uuid.uuid4().hex[:12]}"
            if candidate not in used:
                return candidate

    def _current_id(self) -> str | None:
        current = self._data.get("current_model")
        if isinstance(current, str) and any(m.model_id == current for m in self._models):
            return current
        return self._models[0].model_id if self._models else None

    def list_models(self) -> list[ModelEntry]:
        return list(self._models)

    @property
    def models(self) -> list[ModelEntry]:
        """All models in index order (read-only list copy)."""
        return list(self._models)

    def current_model(self) -> ModelEntry | None:
        current = self._current_id()
        if current is None:
            return None
        return next((m for m in self._models if m.model_id == current), None)

    @property
    def current_model_id(self) -> str | None:
        return self._current_id()

    def get_model(self, model_ref: str | ModelEntry | None = None) -> ModelEntry:
        """Resolve a model id, display name or entry (None = current model)."""
        if isinstance(model_ref, ModelEntry):
            for entry in self._models:
                if entry.model_id == model_ref.model_id:
                    return entry
            raise KeyError(f"unknown model: {model_ref.model_id}")
        if model_ref is None:
            entry = self.current_model()
            if entry is None:
                raise KeyError("the project has no models yet")
            return entry
        key = str(model_ref)
        for entry in self._models:
            if entry.model_id == key:
                return entry
        for entry in self._models:
            if entry.name == key:
                return entry
        raise KeyError(f"unknown model: {key}")

    # Old-style helper name used by parts of the UI / tests.
    _entry = get_model

    def model_for_path(self, path: str | Path) -> ModelEntry | None:
        resolved = self.resolve_path(path)
        for entry in self._models:
            if self.resolve_path(entry.path) == resolved:
                return entry
        return None

    def set_current(self, model_ref: str | ModelEntry | None) -> ModelEntry:
        entry = self.get_model(model_ref)
        self._data["current_model"] = entry.model_id
        self.save()
        return entry

    def _name_taken(self, name: str, *, exclude_id: str | None = None) -> bool:
        key = safe_filename(name).casefold()
        for entry in self._models:
            if entry.model_id == exclude_id:
                continue
            if safe_filename(entry.name).casefold() == key:
                return True
        return False

    def unique_model_name(self, base: str, *, exclude_id: str | None = None) -> str:
        candidate = clean_model_name(base)
        if not self._name_taken(candidate, exclude_id=exclude_id):
            return candidate
        index = 2
        while self._name_taken(f"{candidate} ({index})", exclude_id=exclude_id):
            index += 1
        return f"{candidate} ({index})"

    def _unique_loom_rel(self, name: str, *, exclude_id: str | None = None) -> str:
        stem = safe_filename(name)
        candidate = f"{MODELS_DIR}/{stem}.loom"
        index = 2
        while True:
            taken = any(
                entry.model_id != exclude_id and entry.path == candidate for entry in self._models
            ) or self.resolve_path(candidate).exists()
            if not taken:
                return candidate
            candidate = f"{MODELS_DIR}/{stem} ({index}).loom"
            index += 1

    def add_model(
        self,
        name: str | None = None,
        blueprint: Any = None,
        *,
        source: str | Path | None = None,
        model_id: str | None = None,
        activate: bool = False,
    ) -> ModelEntry:
        """Add a new model (blueprint object/text or an existing ``.loom`` path).

        When adding from an existing ``.loom`` file without an explicit ``name``,
        the default model/export name is the file stem.  Same-name conflicts are
        resolved deterministically with a ``(2)`` suffix so two models can never
        share an export file name.
        """
        if source is None and isinstance(blueprint, (str, Path)):
            # Accept an existing .loom path positionally as well.
            try:
                if Path(blueprint).is_file():
                    source, blueprint = blueprint, None
            except (OSError, ValueError, TypeError):
                pass
        if (blueprint is None) == (source is None):
            raise ValueError("add_model() needs exactly one of blueprint= or source=")
        source_path: Path | None = None
        if source is not None:
            source_path = Path(source)
            text = source_path.read_text(encoding="utf-8")
            _blueprint_text(text)  # validate before touching the project
        else:
            text = _blueprint_text(blueprint)
        if source_path is not None and (name is None or not str(name).strip()):
            name = source_path.stem
        final_name = self.unique_model_name(clean_model_name(name))
        if model_id is not None:
            if any(entry.model_id == model_id for entry in self._models):
                raise ValueError(f"model_id already exists: {model_id}")
            new_id = str(model_id)
        else:
            new_id = self._new_model_id()
        loom_rel = self._unique_loom_rel(final_name)
        _atomic_write_text(self.resolve_path(loom_rel), text)
        python_rel, config_rel = _default_exports(final_name)
        now = _now()
        entry = ModelEntry(
            model_id=new_id,
            name=final_name,
            path=loom_rel,
            python_path=python_rel,
            config_path=config_rel,
            created_at=now,
            updated_at=now,
        )
        self._models.append(entry)
        if self._data.get("current_model") is None or activate:
            self._data["current_model"] = entry.model_id
        self.save()
        return entry

    def register_model_file(self, path: str | Path, *, name: str | None = None) -> ModelEntry:
        """Register an existing unindexed ``models/*.loom`` file (no copy is made)."""
        resolved = self.resolve_path(path)
        existing = self.model_for_path(resolved)
        if existing is not None:
            return existing
        try:
            rel = resolved.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise ValueError(f"model file is outside the project: {resolved}") from exc
        if not rel.startswith(f"{MODELS_DIR}/") or resolved.suffix.lower() != ".loom":
            raise ValueError(f"model files must live under {MODELS_DIR}/: {resolved}")
        text = resolved.read_text(encoding="utf-8")
        _blueprint_text(text)
        requested_name = str(name).strip() if name is not None else ""
        final_name = self.unique_model_name(clean_model_name(requested_name or resolved.stem))
        python_rel, config_rel = _default_exports(final_name)
        now = _now()
        entry = ModelEntry(
            model_id=self._new_model_id(),
            name=final_name,
            path=rel,
            python_path=python_rel,
            config_path=config_rel,
            created_at=now,
            updated_at=now,
        )
        self._models.append(entry)
        if self._data.get("current_model") is None:
            self._data["current_model"] = entry.model_id
        self.save()
        return entry

    def read_model_blueprint(self, model_ref: str | ModelEntry | None = None):
        from weasellm.schema import ArchBlueprint

        entry = self.get_model(model_ref)
        path = self.resolve_path(entry.path)
        return ArchBlueprint.model_validate_json(path.read_text(encoding="utf-8"))

    #: Readable alias.
    load_model = read_model_blueprint

    def save_model(self, model_ref: str | ModelEntry | None, blueprint: Any) -> ModelEntry:
        """Write a model's editable blueprint back to its ``models/*.loom`` file."""
        entry = self.get_model(model_ref)
        text = _blueprint_text(blueprint)
        _atomic_write_text(self.resolve_path(entry.path), text)
        entry.updated_at = _now()
        self.save()
        return entry

    def touch_model(self, model_ref: str | ModelEntry | None) -> ModelEntry:
        entry = self.get_model(model_ref)
        entry.updated_at = _now()
        self.save()
        return entry

    def rename_model(
        self,
        model_ref: str | ModelEntry | None,
        new_name: str,
        *,
        on_conflict: str = "suffix",
    ) -> ModelEntry:
        """Rename a model: display name, ``.loom`` file and any existing export files.

        The ``model_id``, creation time and run history are preserved.  A name that
        collides with another model gets the usual ``(2)`` suffix unless
        ``on_conflict="error"``.
        """
        entry = self.get_model(model_ref)
        desired = clean_model_name(new_name)
        if desired == entry.name:
            return entry
        if self._name_taken(desired, exclude_id=entry.model_id):
            if on_conflict == "error":
                raise ValueError(f"model name already exists: {desired}")
            if on_conflict != "suffix":
                raise ValueError(f"unknown on_conflict mode: {on_conflict}")
            # Do not exclude this entry's own current name: a rename kept identical
            # would be a silent no-op, so an occupied name advances to the next suffix.
            desired = self.unique_model_name(desired)

        # 1) Move the blueprint file (filename follows the name unless sanitisation
        #    collapses two names onto the same legal file name).
        new_loom_rel = f"{MODELS_DIR}/{safe_filename(desired)}.loom"
        old_loom = self.resolve_path(entry.path)
        new_loom = self.resolve_path(new_loom_rel)
        if old_loom != new_loom:
            if new_loom.exists() and not _same_file(old_loom, new_loom):
                # Keep any unrelated file safe: fall back to a suffixed file name.
                new_loom_rel = self._unique_loom_rel(desired, exclude_id=entry.model_id)
                new_loom = self.resolve_path(new_loom_rel)
            _move_file(old_loom, new_loom)
            entry.path = new_loom_rel

        # 2) Keep already-exported files in sync with the new name (move, never copy).
        new_python_rel, new_config_rel = _default_exports(desired)
        for old_rel, new_rel in (
            (entry.python_path, new_python_rel),
            (entry.config_path, new_config_rel),
        ):
            if old_rel == new_rel:
                continue
            old_file = self.resolve_path(old_rel)
            new_file = self.resolve_path(new_rel)
            if old_file.is_file():
                _move_file(old_file, new_file)
        entry.python_path = new_python_rel
        entry.config_path = new_config_rel

        entry.name = desired
        entry.updated_at = _now()

        # 3) Keep the exported config metadata in sync so the shared trainer still
        #    matches foo.py to foo.json after a rename (the model_id is unchanged;
        #    historical run snapshots/records are never touched).
        config_file = self.resolve_path(entry.config_path)
        if config_file.is_file():
            try:
                config = _read_json(config_file)
            except (OSError, ValueError):
                config = None
            if isinstance(config, dict):
                config["model_file"] = Path(entry.python_path).name
                config["model_name"] = entry.name
                config["source"] = entry.path
                _atomic_write_text(
                    config_file,
                    json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                )
        self.save()
        return entry

    def duplicate_model(
        self,
        model_ref: str | ModelEntry | None = None,
        new_name: str | None = None,
        *,
        activate: bool = False,
    ) -> ModelEntry:
        """Create a new model variant with the same blueprint and a NEW model_id."""
        source_entry = self.get_model(model_ref)
        source_path = self.resolve_path(source_entry.path)
        if not source_path.is_file():
            raise FileNotFoundError(f"model file is missing: {source_path}")
        base = new_name if new_name else f"{source_entry.name} copy"
        return self.add_model(base, source_path.read_text(encoding="utf-8"), activate=activate)

    def remove_model(self, model_ref: str | ModelEntry | None, *, delete_exports: bool = True) -> ModelEntry:
        """Remove a model from the index and delete its blueprint/export files.

        Historical runs are intentionally kept: they are keyed by the stable
        ``model_id`` and are the archive of past experiments.
        """
        entry = self.get_model(model_ref)
        loom = self.resolve_path(entry.path)
        if loom.is_file():
            loom.unlink()
        if delete_exports:
            for rel in (entry.python_path, entry.config_path):
                exported = self.resolve_path(rel)
                if exported.is_file():
                    exported.unlink()
        self._models = [m for m in self._models if m.model_id != entry.model_id]
        if self._data.get("current_model") == entry.model_id:
            self._data["current_model"] = self._models[0].model_id if self._models else None
        self.save()
        return entry

    # --------------------------------------------------------------- exports
    def _ensure_train_script(self) -> Path:
        if not _TRAIN_TEMPLATE.is_file():
            raise FileNotFoundError(f"shared train template is missing: {_TRAIN_TEMPLATE}")
        target = self.exports_dir / TRAIN_SCRIPT
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(target, _TRAIN_TEMPLATE.read_text(encoding="utf-8"))
        return target

    def _flat_export_targets(self) -> set[Path]:
        """Flat ``exports/<stem>.py`` / ``.json`` targets claimed by the models."""
        targets: set[Path] = set()
        for entry in self._models:
            python_rel, config_rel = _default_exports(entry.name)
            targets.add(self.resolve_path(python_rel))
            targets.add(self.resolve_path(config_rel))
        return targets

    def clean_legacy_exports(self) -> list[str]:
        """Remove leftover old-bundle artefacts from ``exports/``.

        Old versions wrote ``full_model/``, ``wind_tunnel/``, ``architecture.json``,
        ``requirements.txt`` and a duplicate ``model.py`` into the export folder.
        The flat project layout owns only ``<stem>.py``, ``<stem>.json`` and
        ``train.py``, so those known bundle entries are removed on export/rename.
        Unrelated user files are left alone, and a legacy file name that is also a
        current model's flat target (a model named ``model`` or ``architecture``)
        is kept until that model's own export replaces it.
        """
        removed: list[str] = []
        exports = self.exports_dir
        if not exports.is_dir():
            return removed
        keep = self._flat_export_targets()
        for name in LEGACY_BUNDLE_DIRS:
            path = exports / name
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
                removed.append(f"{name}/")
        # Bytecode caches are runtime artefacts, not part of the export layout.
        pycache = exports / "__pycache__"
        if pycache.is_dir() and not pycache.is_symlink():
            shutil.rmtree(pycache)
            removed.append("__pycache__/")
        for name in LEGACY_BUNDLE_FILES:
            path = exports / name
            if path.is_file() and path.resolve() not in keep:
                path.unlink()
                removed.append(name)
        return removed

    def export_model(self, model_ref: str | ModelEntry | None = None) -> ExportResult:
        """Flat-export one model to ``exports/<name>.py`` + ``exports/<name>.json``.

        Also refreshes the single shared ``exports/train.py`` and cleans leftover
        old-bundle output from ``exports/``.  The generated model code is produced
        by the same compiler path as the bundle export; only the config metadata
        records the flat file name, model id/name and relative blueprint path so
        the shared trainer can match config to model and record runs under the
        stable id.  The export paths are always derived from the model's *current*
        name (never a stale/legacy path stored in an old ``project.json``).
        """
        entry = self.get_model(model_ref)
        model_path = self.resolve_path(entry.path)
        if not model_path.is_file():
            raise FileNotFoundError(f"model file is missing: {model_path}")
        from weasellm.main import generate_model_artifacts

        blueprint = self.read_model_blueprint(entry)
        _export_bp, art, _semantics, _dag, _inf = generate_model_artifacts(blueprint)
        config = json.loads(art.config_json)
        python_rel, config_rel = _default_exports(entry.name)
        python_path = self.resolve_path(python_rel)
        config_path = self.resolve_path(config_rel)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.clean_legacy_exports()
        python_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(python_path, art.model_py)
        config["model_file"] = python_path.name
        config["model_id"] = entry.model_id
        config["model_name"] = entry.name
        config["source"] = entry.path
        _atomic_write_text(
            config_path,
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        )
        train_path = self._ensure_train_script()
        if (entry.python_path, entry.config_path) != (python_rel, config_rel):
            # Migrate an index written by an older/legacy layout to flat paths.
            entry.python_path = python_rel
            entry.config_path = config_rel
            entry.updated_at = _now()
            self.save()
        return ExportResult(
            model_id=entry.model_id,
            name=entry.name,
            python_path=python_path,
            config_path=config_path,
            train_path=train_path,
            exports_dir=self.exports_dir,
        )

    def export_all(self) -> list[ExportResult]:
        """Export every model into the one flat ``exports/`` directory."""
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.clean_legacy_exports()
        # The shared trainer always exists, even before the first model is exported.
        self._ensure_train_script()
        return [self.export_model(entry) for entry in self._models]

    # ------------------------------------------------------------------ runs
    def _validate_run_id(self, run_id: str) -> str:
        text = str(run_id).strip()
        if not text or text in (".", ".."):
            raise ValueError("run id must not be empty")
        if any(sep in text for sep in ("/", "\\")):
            raise ValueError(f"run id must not contain path separators: {run_id!r}")
        if safe_filename(text) != text or text.endswith("."):
            raise ValueError(f"invalid run id: {run_id!r}")
        return text

    def _new_run_id(self, model_id: str) -> str:
        base = f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        while True:
            candidate = f"{base}-{uuid.uuid4().hex[:6]}"
            if not (self.runs_dir / model_id / candidate).exists():
                return candidate

    def record_run(
        self,
        model_ref: str | ModelEntry | None = None,
        run_id: str | None = None,
        *,
        blueprint: Any = None,
        config: Any = None,
        results: Any = None,
        status: str = "recorded",
    ) -> RunRecord:
        """Persist a run under ``runs/<model_id>/<run_id>/``.

        The folder contains an immutable ``architecture.json`` snapshot (taken from
        the current blueprint unless one is passed explicitly), the run config and
        a ``run.json`` metadata record.  Existing run folders are never overwritten:
        passing an existing ``run_id`` raises ``FileExistsError`` so history stays
        append-only.
        """
        entry = self.get_model(model_ref)
        model_path = self.resolve_path(entry.path)
        if blueprint is None and not model_path.is_file():
            raise FileNotFoundError(f"model file is missing: {model_path}")
        snapshot_text = _snapshot_text(blueprint, model_path)
        final_run_id = (
            self._validate_run_id(run_id) if run_id is not None else self._new_run_id(entry.model_id)
        )
        run_dir = self.runs_dir / entry.model_id / final_run_id
        if run_dir.exists():
            raise FileExistsError(f"run already exists (immutable history): {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        snapshot_path = run_dir / "architecture.json"
        record_path = run_dir / "run.json"
        try:
            snapshot_path.write_text(snapshot_text, encoding="utf-8")
            architecture_hash = "sha256:" + hashlib.sha256(
                snapshot_text.encode("utf-8")
            ).hexdigest()
            created_at = _now()
            config_payload = _json_dict(config, label="run config")
            results_payload = _json_dict(results, label="run results")
            record = RunRecord(
                model_id=entry.model_id,
                run_id=final_run_id,
                model_name=entry.name,
                directory=run_dir,
                snapshot_path=snapshot_path,
                record_path=record_path,
                architecture_hash=architecture_hash,
                config=config_payload,
                results=results_payload,
                created_at=created_at,
            )
            payload = {
                "schema_version": SCHEMA_VERSION,
                "model_id": entry.model_id,
                "model_name": entry.name,
                "run_id": final_run_id,
                "created_at": created_at,
                "status": status,
                "model_path": entry.path,
                "architecture_snapshot": "architecture.json",
                "architecture_hash": architecture_hash,
                "config": config_payload,
                "results": results_payload,
            }
            record_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except Exception:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise
        return record

    def list_runs(self, model_ref: str | ModelEntry | None = None) -> list[dict]:
        """List persisted runs for a model (newest run id last)."""
        entry = self.get_model(model_ref)
        base = self.runs_dir / entry.model_id
        if not base.is_dir():
            return []
        runs: list[dict] = []
        for run_dir in sorted(path for path in base.iterdir() if path.is_dir()):
            record_path = run_dir / "run.json"
            if not record_path.is_file():
                continue
            try:
                payload = _read_json(record_path)
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict):
                payload["directory"] = str(run_dir)
                payload["snapshot_path"] = str(run_dir / "architecture.json")
                runs.append(payload)
        return runs

    def run_path(self, model_ref: str | ModelEntry | None, run_id: str) -> Path:
        entry = self.get_model(model_ref)
        return self.runs_dir / entry.model_id / self._validate_run_id(run_id)

    # -------------------------------------------------------------- utilities
    def snapshot_model(self, model_ref: str | ModelEntry | None = None) -> dict:
        """Small read-only description used by the GUI model list."""
        entry = self.get_model(model_ref)
        config_path = self.resolve_path(entry.config_path)
        exports_exist = self.resolve_path(entry.python_path).is_file() and config_path.is_file()
        params: int | None = None
        if config_path.is_file():
            try:
                config = _read_json(config_path)
                depth = config.get("depth") if isinstance(config, dict) else None
                if isinstance(depth, dict) and depth.get("unique_params") is not None:
                    params = int(depth["unique_params"])
                elif isinstance(config, dict) and config.get("params") is not None:
                    params = int(config["params"])
            except (OSError, ValueError, TypeError):
                params = None
        return {
            "model_id": entry.model_id,
            "name": entry.name,
            "path": entry.path,
            "python_path": entry.python_path,
            "config_path": entry.config_path,
            "exports": exports_exist,
            "params": params,
        }
