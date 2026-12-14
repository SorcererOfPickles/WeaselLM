"""Legacy ``schema_version`` values must load, warn, export and re-save current.

The schema accepts missing, older semantic-version strings, legacy integers and unknown
(future/forward-compatible) strings; every input is coerced to the current
``SCHEMA_VERSION`` and the original value is reported once as a ``warn`` migration
diagnostic.  Saving always writes the current version.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset
from weasellm.schema import SCHEMA_VERSION, ArchBlueprint
from weasellm.ui.state import AppState


def _small_llama() -> ArchBlueprint:
    blueprint = build_llama_preset()
    gc = blueprint.global_config
    for field, value in {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "vocab_size": 128,
        "max_seq_len": 32,
    }.items():
        if hasattr(gc, field):
            setattr(gc, field, value)
    return blueprint


def _write_with_version(path: Path, version: object, *, missing: bool = False) -> Path:
    payload = json.loads(_small_llama().model_dump_json(by_alias=True))
    if missing:
        payload.pop("schema_version", None)
    else:
        payload["schema_version"] = version
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("version", "label", "missing"),
    [
        ("0.3.0", "'0.3.0'", False),
        (1, "1", False),
        (None, "<missing>", True),
    ],
    ids=["old-semver", "legacy-int", "missing"],
)
def test_old_schema_version_loads_warns_exports_and_resaves_current(
    tmp_path: Path, version: object, label: str, missing: bool
) -> None:
    path = _write_with_version(tmp_path / "old_project.loom", version, missing=missing)
    state = AppState()
    state.load_loom(path)

    assert state.blueprint.schema_version == SCHEMA_VERSION
    # A visible migration warning naming old vs new lands in the studio log.
    assert "schema_version" in state.last_log, state.last_log
    assert label in state.last_log, state.last_log
    assert "migrated" in state.last_log, state.last_log
    assert "0.4.0" in state.last_log, state.last_log
    assert state.inf_full is not None
    assert [d.message for d in state.inf_full.diagnostics if d.level == "error"] == []

    # The migrated blueprint still exports.
    out = tmp_path / "bundle"
    export_blueprint(state.blueprint, out)
    model_py = out / "full_model" / "model.py"
    assert model_py.exists()
    assert "class WeaselLMModel" in model_py.read_text(encoding="utf-8")

    # Re-saving writes the current schema version, never the legacy one.
    saved = tmp_path / "saved.loom"
    state.save_loom(saved)
    saved_payload = json.loads(saved.read_text(encoding="utf-8"))
    assert saved_payload["schema_version"] == SCHEMA_VERSION

    # Old load -> save -> reload is stable and no longer reports a migration.
    reloaded = AppState()
    reloaded.load_loom(saved)
    assert reloaded.blueprint.schema_version == SCHEMA_VERSION
    assert "schema_version" not in reloaded.last_log, reloaded.last_log
    assert [d.message for d in reloaded.inf_full.diagnostics if d.level == "error"] == []
    reloaded.save_loom(tmp_path / "saved2.loom")
    assert (
        json.loads((tmp_path / "saved2.loom").read_text(encoding="utf-8"))["schema_version"]
        == SCHEMA_VERSION
    )


def test_future_unknown_schema_version_loads_warns_and_keeps_params(tmp_path: Path) -> None:
    blueprint = _small_llama()
    repeat = next(n for n in blueprint.graph.nodes if n.type == "Repeat")
    repeat.params["mod_capacity"] = 0.5
    repeat.params["mod_scope"] = "ffn_only"
    repeat.params["routing_mode"] = "causal_threshold"
    payload = json.loads(blueprint.model_dump_json(by_alias=True))
    payload["schema_version"] = "9.9.9-future"
    path = tmp_path / "future.loom"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    state = AppState()
    state.load_loom(path)
    assert state.blueprint.schema_version == SCHEMA_VERSION
    assert "9.9.9-future" in state.last_log and "migrated" in state.last_log
    loaded_repeat = next(n for n in state.blueprint.graph.nodes if n.type == "Repeat")
    # The unknown version is not rejected and every parameter is preserved.
    assert loaded_repeat.params["mod_capacity"] == 0.5
    assert loaded_repeat.params["mod_scope"] == "ffn_only"
    assert loaded_repeat.params["routing_mode"] == "causal_threshold"
    state.save_loom(tmp_path / "future_saved.loom")
    assert (
        json.loads((tmp_path / "future_saved.loom").read_text(encoding="utf-8"))[
            "schema_version"
        ]
        == SCHEMA_VERSION
    )


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"schema_version": "0.3.0"},
        {"schema_version": 1},
        {"schema_version": "9.9.9-future"},
    ],
    ids=["missing", "old-semver", "legacy-int", "future"],
)
def test_schema_version_field_never_rejects_and_dumps_current(raw: dict) -> None:
    payload = json.loads(_small_llama().model_dump_json(by_alias=True))
    payload.pop("schema_version", None)
    payload.update(raw)
    model = ArchBlueprint.model_validate(payload)
    assert model.schema_version == SCHEMA_VERSION
    assert json.loads(model.model_dump_json(by_alias=True))["schema_version"] == SCHEMA_VERSION
    # An explicit legacy/unknown value is remembered for the migration diagnostic (a
    # missing field is simply the current default and is reported by the .loom loader).
    if "schema_version" in raw:
        assert model._schema_version_migration is not None
    else:
        assert model._schema_version_migration is None
