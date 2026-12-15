"""Lightweight multi-model Project + flat export coverage.

A project is one folder holding several independent models::

    project.json
    models/*.loom
    exports/<name>.py, <name>.json, train.py
    runs/<model_id>/<run_id>/...

The tests cover multi-model coexistence, same-name conflicts, Chinese names and
spaces, rename/duplicate identity, whole-directory moves, run snapshot
immutability, standalone .loom behaviour, the shared path-based trainer and the
real-viewport GUI project panel.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from weasellm.presets.llama import build_llama_preset
from weasellm.project import Project
from weasellm.ui import app as app_module
from weasellm.ui import browser_state, file_browser
from weasellm.ui.i18n import t
from weasellm.ui.state import AppState


def _small_llama(vocab_size: int = 64, d_model: int = 32):
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = vocab_size, d_model, 4, 2
    gc.n_layers, gc.max_seq_len = 1, 32
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = vocab_size, d_model, 4, 2
    return bp


def _files(folder: Path) -> list[str]:
    return sorted(
        path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()
    )


def test_multiple_models_coexist_and_export_flat_with_one_trainer(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    first = project.add_model("模型 A", _small_llama())
    second = project.add_model("Photon 模型", _small_llama(vocab_size=48))

    assert [m.name for m in project.list_models()] == ["模型 A", "Photon 模型"]
    assert first.model_id != second.model_id
    assert first.path != second.path
    assert project.current_model_id == first.model_id
    for entry in (first, second):
        assert (project.root / entry.path).is_file()
        assert (project.root / entry.path).parent == project.models_dir
        assert not Path(entry.path).is_absolute()

    results = project.export_all()
    assert [r.name for r in results] == ["模型 A", "Photon 模型"]
    exports = project.exports_dir
    listed = _files(exports)
    assert listed == sorted(
        [
            "模型 A.py",
            "模型 A.json",
            "Photon 模型.py",
            "Photon 模型.json",
            "train.py",
        ]
    ), listed
    # Flat only: no per-model directories, no model.py duplicate, no bundle folders.
    assert not any((exports / path).is_dir() for path in [])
    assert not any(p.is_dir() for p in exports.iterdir())
    assert not (exports / "model.py").exists()
    assert not (project.root / "full_model").exists()

    config = json.loads((exports / "模型 A.json").read_text(encoding="utf-8"))
    assert config["model_file"] == "模型 A.py"
    assert config["model_id"] == first.model_id
    assert config["model_name"] == "模型 A"
    assert config["source"] == first.path
    assert config["semantics"]["vocab_size"] == 64
    other = json.loads((exports / "Photon 模型.json").read_text(encoding="utf-8"))
    assert other["semantics"]["vocab_size"] == 48
    assert other["model_id"] == second.model_id

    # Generated model code keeps the documented interface.
    code = (exports / "模型 A.py").read_text(encoding="utf-8")
    assert "class WeaselLMModel" in code
    assert "SEMANTICS" in code
    assert "def FORWARD" in code


def test_same_name_conflicts_get_distinct_names_and_files(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    first = project.add_model("dup", _small_llama())
    second = project.add_model("dup", _small_llama())
    assert first.name == "dup"
    assert second.name == "dup (2)"
    assert first.model_id != second.model_id
    assert first.path != second.path

    # Renaming onto an existing name also resolves deterministically.
    renamed = project.rename_model(second.model_id, "dup")
    assert renamed.name == "dup (3)"
    assert renamed.model_id == second.model_id
    with pytest.raises(ValueError):
        project.rename_model(second.model_id, "dup", on_conflict="error")

    # Renaming the display name around sanitisation characters never collides.
    weird = project.add_model("a/b:c", _small_llama())
    assert Path(weird.path).name == "a_b_c.loom"
    assert (project.root / weird.path).is_file()
    weird_again = project.add_model("a/b:c", _small_llama())
    assert weird_again.name != weird.name
    assert weird_again.path != weird.path

    project.export_all()
    names = sorted(p.name for p in project.exports_dir.iterdir())
    # 4 models * 2 files + 1 shared trainer, and nothing overwritten.
    assert len(names) == 4 * 2 + 1
    assert len(set(p.stem for p in project.exports_dir.glob("*.py") if p.name != "train.py")) == 4


def test_rename_keeps_model_id_and_history_and_moves_files(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    entry = project.add_model("原始 模型", _small_llama())
    project.export_model(entry.model_id)
    old_py = entry.python_path
    old_loom = entry.path
    assert (project.root / old_loom).is_file()
    assert (project.root / old_py).is_file()

    run = project.record_run(entry.model_id, "run-001", config={"lr": 0.001, "steps": 3})
    snapshot_before = run.snapshot_path.read_text(encoding="utf-8")
    record_before = run.record_path.read_text(encoding="utf-8")

    renamed = project.rename_model(entry.model_id, "新的 名字")
    assert renamed.model_id == entry.model_id
    assert renamed.name == "新的 名字"
    assert not (project.root / old_loom).exists()
    assert (project.root / renamed.path).is_file()
    assert not (project.root / old_py).exists()
    assert Path(renamed.python_path).name == "新的 名字.py"
    assert (project.root / renamed.python_path).is_file()
    assert (project.root / renamed.config_path).is_file()
    moved_config = json.loads((project.root / renamed.config_path).read_text(encoding="utf-8"))
    assert moved_config["model_id"] == entry.model_id
    assert moved_config["model_file"] == "新的 名字.py"
    assert moved_config["model_name"] == "新的 名字"
    assert moved_config["source"] == renamed.path

    # History stays attached to the same model_id; the snapshot is untouched.
    runs = project.list_runs(entry.model_id)
    assert [r["run_id"] for r in runs] == ["run-001"]
    assert runs[0]["model_id"] == entry.model_id
    assert run.snapshot_path.read_text(encoding="utf-8") == snapshot_before
    assert run.record_path.read_text(encoding="utf-8") == record_before
    assert run.directory == project.runs_dir / entry.model_id / "run-001"

    # Export after rename goes to the new name and still uses the same id.
    result = project.export_model(entry.model_id)
    assert result.python_path.name == "新的 名字.py"
    assert result.config_path.name == "新的 名字.json"
    config = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert config["model_id"] == entry.model_id
    assert config["model_name"] == "新的 名字"

    reopened = Project.open(project.root)
    got = reopened.get_model(entry.model_id)
    assert got.name == "新的 名字"
    assert got.path == renamed.path


def test_duplicate_creates_new_id_and_independent_model_file(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    original = project.add_model("base", _small_llama())
    duplicate = project.duplicate_model(original.model_id)
    assert duplicate.model_id != original.model_id
    assert duplicate.name == "base copy"
    assert duplicate.path != original.path
    assert (project.root / duplicate.path).is_file()
    assert (project.root / original.path).read_text(encoding="utf-8") == (
        project.root / duplicate.path
    ).read_text(encoding="utf-8")

    # A second duplicate of the same source gets another unique name/id.
    duplicate2 = project.duplicate_model(original.model_id)
    assert duplicate2.name == "base copy (2)"
    assert len({original.model_id, duplicate.model_id, duplicate2.model_id}) == 3

    # Editing the duplicate never edits the original; the original keeps its id.
    changed = _small_llama(vocab_size=40)
    project.save_model(duplicate.model_id, changed)
    assert project.read_model_blueprint(original.model_id).global_config.vocab_size == 64
    assert project.read_model_blueprint(duplicate.model_id).global_config.vocab_size == 40
    assert project.get_model(original.model_id).model_id == original.model_id


def test_project_move_keeps_every_relative_path_and_runs(tmp_path: Path) -> None:
    original_root = tmp_path / "before" / "移动 工程"
    project = Project.create(original_root)
    a = project.add_model("模型 A", _small_llama())
    b = project.add_model("模型 B", _small_llama(vocab_size=48))
    project.export_all()
    run = project.record_run(a.model_id, "run-move", config={"seed": 7}, results={"loss": 1.5})
    run_snapshot = run.snapshot_path.read_text(encoding="utf-8")

    index_text = (project.root / "project.json").read_text(encoding="utf-8")
    index = json.loads(index_text)
    assert index["schema_version"] == 1
    assert index["current_model"] == a.model_id
    for model in index["models"]:
        for key in ("path",):
            assert not Path(model[key]).is_absolute(), model
        assert not Path(model["exports"]["python"]).is_absolute()
        assert not Path(model["exports"]["config"]).is_absolute()
    assert str(original_root) not in index_text

    moved_root = tmp_path / "after" / "移动 工程 已移动"
    moved_root.parent.mkdir(parents=True)
    shutil.move(str(project.root), str(moved_root))

    relocated = Project.open(moved_root)
    assert [m.model_id for m in relocated.list_models()] == [a.model_id, b.model_id]
    for entry in relocated.list_models():
        assert relocated.resolve_path(entry.path).is_file()
        assert str(relocated.root) in str(relocated.resolve_path(entry.path))
    assert [r["run_id"] for r in relocated.list_runs(a.model_id)] == ["run-move"]
    assert (relocated.runs_dir / a.model_id / "run-move" / "architecture.json").read_text(
        encoding="utf-8"
    ) == run_snapshot
    assert (relocated.exports_dir / "train.py").is_file()
    # Re-export after the move still works and stays inside the moved folder.
    results = relocated.export_all()
    assert all(relocated.root in r.python_path.parents for r in results)
    assert (relocated.exports_dir / "模型 A.json").is_file()


def test_runs_store_immutable_snapshot_independent_of_later_edits(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    entry = project.add_model("snap", _small_llama())
    original_text = (project.root / entry.path).read_text(encoding="utf-8")
    run = project.record_run(entry.model_id, "run-a", config={"lr": 0.1}, results={"loss": 2.0})
    snapshot_text = run.snapshot_path.read_text(encoding="utf-8")
    assert snapshot_text == original_text
    payload = json.loads(run.record_path.read_text(encoding="utf-8"))
    assert payload["model_id"] == entry.model_id
    assert payload["config"] == {"lr": 0.1}
    assert payload["results"] == {"loss": 2.0}
    assert payload["architecture_hash"].startswith("sha256:")
    assert payload["architecture_snapshot"] == "architecture.json"

    # Later edits change the editable blueprint and exports, never the old run.
    project.save_model(entry.model_id, _small_llama(vocab_size=40))
    project.export_model(entry.model_id)
    assert json.loads((project.root / entry.path).read_text(encoding="utf-8"))["global_config"][
        "vocab_size"
    ] == 40
    assert run.snapshot_path.read_text(encoding="utf-8") == snapshot_text
    assert json.loads(run.record_path.read_text(encoding="utf-8"))["config"] == {"lr": 0.1}
    assert json.loads((project.exports_dir / "snap.json").read_text(encoding="utf-8"))[
        "semantics"
    ]["vocab_size"] == 40

    # History is append-only: an existing run id is never overwritten.
    with pytest.raises(FileExistsError):
        project.record_run(entry.model_id, "run-a", config={"lr": 9.9})

    # A run can capture an explicit blueprint snapshot that is not the current file.
    old_blueprint = _small_llama(vocab_size=48)
    run2 = project.record_run(entry.model_id, "run-b", blueprint=old_blueprint, config={"lr": 0.2})
    snap2 = json.loads(run2.snapshot_path.read_text(encoding="utf-8"))
    assert snap2["global_config"]["vocab_size"] == 48
    assert json.loads(run.snapshot_path.read_text(encoding="utf-8"))["global_config"][
        "vocab_size"
    ] == 64

    # Removing a model keeps its immutable run history folders by model_id.
    project.remove_model(entry.model_id)
    assert (project.runs_dir / entry.model_id / "run-a" / "architecture.json").is_file()
    assert not (project.root / entry.path).exists()


def test_standalone_loom_has_no_project_and_still_saves(tmp_path: Path) -> None:
    state = AppState()
    state.blueprint = _small_llama()
    target = tmp_path / "standalone" / "solo.loom"
    state.save_loom(target)
    assert target.is_file()
    assert state.project_path == target
    assert state.project_root is None
    assert not (tmp_path / "project.json").exists()
    assert not (tmp_path / "standalone" / "project.json").exists()

    reloaded = AppState()
    reloaded.load_loom(target)
    assert reloaded.project_path == target
    assert reloaded.project_root is None
    assert reloaded.blueprint.global_config.vocab_size == 64


def test_gui_save_inside_project_updates_index_and_standalone_still_works(tmp_path: Path) -> None:
    """State-level check of the Save contract used by the GUI callbacks."""
    project = Project.create(tmp_path / "proj")
    entry = project.add_model("GUI 模型", _small_llama())
    model_path = project.resolve_path(entry.path)

    state = AppState()
    state.load_loom(model_path)
    assert state.project_root == project.root
    assert project.current_model_id == entry.model_id

    state.blueprint = _small_llama(vocab_size=40)
    state.save_loom()
    saved = json.loads(model_path.read_text(encoding="utf-8"))
    assert saved["global_config"]["vocab_size"] == 40
    reopened = Project.open(project.root)
    updated = reopened.get_model(entry.model_id)
    assert updated.updated_at != ""
    assert updated.model_id == entry.model_id

    # Save As outside the project detaches the editor; the project is never forced.
    outside = tmp_path / "outside.loom"
    state.save_loom(outside)
    assert state.project_root is None
    assert outside.is_file()
    assert not (outside.parent / "project.json").exists()


def _run_train(project: Project, model_py: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(project.exports_dir / "train.py"),
            "--model",
            str(model_py),
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--seq-len",
            "8",
            "--device",
            "cpu",
            *extra,
        ],
        cwd=project.root,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_shared_train_py_loads_two_model_files_by_path_and_records_runs(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    first = project.add_model("模型 A", _small_llama(vocab_size=64))
    second = project.add_model("Photon loop ffn mod", _small_llama(vocab_size=48))
    results = project.export_all()
    exports = {r.model_id: r for r in results}
    train_py = project.exports_dir / "train.py"
    assert train_py.is_file()
    # Only one trainer exists for all models.
    assert sorted(p.name for p in project.exports_dir.glob("*.py")) == sorted(
        ["模型 A.py", "Photon loop ffn mod.py", "train.py"]
    )

    help_run = subprocess.run(
        [sys.executable, str(train_py), "--help"],
        cwd=project.root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert help_run.returncode == 0, help_run.stdout + help_run.stderr
    assert "--model" in help_run.stdout and "--config" in help_run.stdout

    first_py = exports[first.model_id].python_path
    second_py = exports[second.model_id].python_path
    # Default config: matched by model name (same stem .json); explicit config for #2.
    first_run = _run_train(project, first_py, "--run-id", "first-run")
    assert first_run.returncode == 0, first_run.stdout + first_run.stderr
    assert f"model={first_py.resolve()}" in first_run.stdout
    assert "step 01" in first_run.stdout

    second_run = _run_train(
        project, second_py, "--config", str(exports[second.model_id].config_path),
        "--run-id", "second-run",
    )
    assert second_run.returncode == 0, second_run.stdout + second_run.stderr
    assert f"model={second_py.resolve()}" in second_run.stdout
    assert "step 01" in second_run.stdout

    # Each training run is isolated by model_id + run id, with its own snapshot.
    for entry, run_id in ((first, "first-run"), (second, "second-run")):
        run_dir = project.runs_dir / entry.model_id / run_id
        assert (run_dir / "architecture.json").is_file()
        assert (run_dir / "checkpoint.pt").is_file()
        payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        assert payload["model_id"] == entry.model_id
        assert payload["run_id"] == run_id
        assert payload["status"] == "completed"
        assert payload["config"]["model_id"] == entry.model_id
        assert payload["training"]["steps"] == 1
        assert payload["results"]["final_loss"] is not None
        # Snapshot equals the editable blueprint at run time.
        assert (run_dir / "architecture.json").read_text(encoding="utf-8") == (
            project.root / entry.path
        ).read_text(encoding="utf-8")

    # A config exported for one model is refused for another (compatibility check).
    mismatch = _run_train(
        project,
        second_py,
        "--config",
        str(exports[first.model_id].config_path),
        "--run-id",
        "bad-config",
    )
    assert mismatch.returncode != 0
    combined = mismatch.stdout + mismatch.stderr
    assert "incompatible config" in combined or "does not match" in combined
    assert not (project.runs_dir / second.model_id / "bad-config").exists()


def test_shared_train_config_defaults_by_name_and_supports_explicit(tmp_path: Path) -> None:
    """The generated train.py's config resolver picks foo.json next to foo.py."""
    project = Project.create(tmp_path / "proj")
    entry = project.add_model("模型 A", _small_llama())
    result = project.export_model(entry.model_id)

    config = json.loads(result.config_path.read_text(encoding="utf-8"))

    import importlib.util

    spec = importlib.util.spec_from_file_location("_flat_train", result.train_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    resolved = module.resolve_config_path(result.python_path, None)
    assert resolved == result.config_path
    explicit = result.config_path
    assert module.resolve_config_path(result.python_path, str(explicit)) == explicit

    # check_config_compatible compares the config semantics with the model's SEMANTICS.
    class _FakeModule:
        SEMANTICS = config["semantics"]

    module.check_config_compatible(_FakeModule, result.python_path, config, result.config_path)
    wrong = dict(config)
    wrong["model_file"] = "something-else.py"
    with pytest.raises(SystemExit):
        module.check_config_compatible(_FakeModule, result.python_path, wrong, result.config_path)
    wrong2 = dict(config)
    wrong2["semantics"] = dict(config["semantics"])
    wrong2["semantics"]["vocab_size"] = 123
    with pytest.raises(SystemExit):
        module.check_config_compatible(_FakeModule, result.python_path, wrong2, result.config_path)


# ---------------------------------------------------------------------------
# Real-viewport GUI test: the project panel lists models, renames, exports
# ---------------------------------------------------------------------------
@pytest.fixture()
def viewport_dpg(gui_available):
    """A real DearPyGui viewport so the project window renders real frames."""
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    import dearpygui.dearpygui as module

    try:
        module.create_context()
        module.create_viewport(title="WeaselLM Project panel", width=1280, height=860)
        module.setup_dearpygui()
        module.show_viewport()
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            module.destroy_context()
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui viewport: {exc}")
    try:
        module.set_global_font_scale(1.0)
        yield module
    finally:
        with contextlib.suppress(Exception):
            module.set_global_font_scale(1.0)
        with contextlib.suppress(Exception):
            module.destroy_context()


def _render(dpg, frames: int = 4) -> None:
    for _ in range(frames):
        dpg.render_dearpygui_frame()


def test_project_panel_real_viewport_list_rename_duplicate_export(
    viewport_dpg, tmp_path: Path, monkeypatch
) -> None:
    dpg = viewport_dpg
    monkeypatch.setenv(file_browser.STATE_ENV, str(tmp_path / "file_browser.json"))
    project = Project.create(tmp_path / "proj")
    first = project.add_model("模型 A", _small_llama())
    second = project.add_model("Photon 模型", _small_llama(vocab_size=48))

    state = AppState()
    state.project_root = project.root
    state.load_loom(project.resolve_path(first.path))
    tags = app_module.build_ui(state)
    dpg.set_primary_window("main_window", True)
    tags["project_show"]()
    _render(dpg, 5)

    assert dpg.is_item_shown("project_window")
    items = dpg.get_item_configuration("project_model_list")["items"]
    assert items == ["模型 A", "Photon 模型"]
    assert str(project.root) in str(dpg.get_value("project_path_text"))
    assert "模型 A" in str(dpg.get_value("project_model_detail"))

    # Rename through the real panel widgets: select the row, type a name, click.
    dpg.set_value("project_model_list", "Photon 模型")
    dpg.set_value("project_rename_input", "光子 新名")
    rename_cb = dpg.get_item_configuration("project_rename_btn")["callback"]
    dpg.run_callbacks([(rename_cb, "project_rename_btn", None, None)])
    _render(dpg, 3)
    items = dpg.get_item_configuration("project_model_list")["items"]
    assert "光子 新名" in items and "Photon 模型" not in items
    reopened = Project.open(project.root)
    assert {m.name for m in reopened.list_models()} == {"模型 A", "光子 新名"}
    assert reopened.get_model(second.model_id).name == "光子 新名"

    # Duplicate through the panel: the list grows and the source id is untouched.
    dpg.set_value("project_model_list", "模型 A")
    dup_cb = dpg.get_item_configuration("project_duplicate_btn")["callback"]
    dpg.run_callbacks([(dup_cb, "project_duplicate_btn", None, None)])
    _render(dpg, 3)
    items = dpg.get_item_configuration("project_model_list")["items"]
    assert len(items) == 3
    assert "模型 A copy" in items
    assert len({m.model_id for m in Project.open(project.root).list_models()}) == 3

    # Export current (the open editor model) via the panel button.
    dpg.set_value("project_model_list", "模型 A")
    export_cb = dpg.get_item_configuration("project_export_current_btn")["callback"]
    dpg.run_callbacks([(export_cb, "project_export_current_btn", None, None)])
    _render(dpg, 3)
    exports = project.exports_dir
    assert (exports / "模型 A.py").is_file()
    assert (exports / "模型 A.json").is_file()
    assert (exports / "train.py").is_file()
    assert "已导出当前模型" in state.last_log
    assert "模型 A" in str(dpg.get_value("project_model_detail"))

    # Export all via the panel button: flat files for every model, one train.py.
    all_cb = dpg.get_item_configuration("project_export_all_btn")["callback"]
    dpg.run_callbacks([(all_cb, "project_export_all_btn", None, None)])
    _render(dpg, 3)
    names = sorted(p.name for p in exports.iterdir())
    assert "模型 A.py" in names and "模型 A copy.py" in names and "光子 新名.py" in names
    assert names.count("train.py") == 1
    assert not any(p.is_dir() for p in exports.iterdir())
    assert "已导出全部 3 个模型" in state.last_log


# ---------------------------------------------------------------------------
# Default model/export names follow the .loom file stem
# ---------------------------------------------------------------------------
def _loom_text() -> str:
    return _small_llama().model_dump_json(indent=2, by_alias=True)


def test_default_model_and_export_names_use_the_loom_file_stem(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    sources = tmp_path / "sources"
    sources.mkdir()
    for filename in ("光子 模型.loom", "Photon loop ffn mod.loom"):
        (sources / filename).write_text(_loom_text(), encoding="utf-8")

    # Adding an existing .loom without an explicit name defaults to the file stem.
    first = project.add_model(source=sources / "光子 模型.loom")
    second = project.add_model(source=sources / "Photon loop ffn mod.loom")
    assert first.name == "光子 模型"
    assert second.name == "Photon loop ffn mod"
    assert first.path == "models/光子 模型.loom"
    assert second.path == "models/Photon loop ffn mod.loom"

    results = {r.model_id: r for r in project.export_all()}
    for entry, stem in ((first, "光子 模型"), (second, "Photon loop ffn mod")):
        result = results[entry.model_id]
        assert result.name == stem
        assert result.python_path == project.exports_dir / f"{stem}.py"
        assert result.config_path == project.exports_dir / f"{stem}.json"
        config = json.loads(result.config_path.read_text(encoding="utf-8"))
        assert config["model_file"] == f"{stem}.py"
        assert config["model_name"] == stem

    # A model that already has a project name keeps it (renamed models stay renamed).
    renamed = project.rename_model(first.model_id, "改名 模型")
    assert renamed.name == "改名 模型"
    result = project.export_model(renamed.model_id)
    assert result.name == "改名 模型"
    assert result.python_path.name == "改名 模型.py"
    assert not (project.exports_dir / "光子 模型.py").exists()


def test_registered_loom_and_index_entry_without_name_use_the_stem(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    for stem in ("中文 模型", "name with spaces"):
        source = tmp_path / f"{stem}.loom"
        source.write_text(_loom_text(), encoding="utf-8")
        target = project.models_dir / source.name
        shutil.copy(source, target)
        entry = project.register_model_file(target)
        assert entry.name == stem
        result = project.export_model(entry.model_id)
        assert result.name == stem
        assert result.python_path.name == f"{stem}.py"
        assert result.config_path.name == f"{stem}.json"

    # Hand-written / older project.json entries without a "name" fall back to the
    # loom file's stem when the project is reopened.
    unnamed = project.models_dir / "无 名 模型.loom"
    unnamed.write_text(_loom_text(), encoding="utf-8")
    index = json.loads(project.index_path.read_text(encoding="utf-8"))
    index["models"].append(
        {"model_id": "m_missing_name", "path": "models/无 名 模型.loom"}
    )
    project.index_path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    reopened = Project.open(project.root)
    entry = reopened.get_model("m_missing_name")
    assert entry.name == "无 名 模型"
    result = reopened.export_model(entry.model_id)
    assert result.name == "无 名 模型"
    assert result.python_path.name == "无 名 模型.py"
    assert result.config_path.name == "无 名 模型.json"


def test_saving_a_model_into_a_project_uses_the_stem_and_remembers_the_project(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv(file_browser.STATE_ENV, str(tmp_path / "file_browser.json"))
    project = Project.create(tmp_path / "proj")
    state = AppState()
    state.blueprint = _small_llama()
    target = project.models_dir / "光子 loop 模型.loom"
    state.save_loom(target)

    reopened = Project.open(project.root)
    entry = reopened.model_for_path(target)
    assert entry is not None
    assert entry.name == "光子 loop 模型"
    result = reopened.export_model(entry.model_id)
    assert result.name == "光子 loop 模型"
    assert result.python_path.name == "光子 loop 模型.py"
    assert browser_state.last_project_root() == project.root


def test_project_create_and_open_remember_the_last_environment(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv(file_browser.STATE_ENV, str(tmp_path / "file_browser.json"))
    first = Project.create(tmp_path / "first")
    assert browser_state.last_project_root() == first.root
    second = Project.create(tmp_path / "second")
    assert browser_state.last_project_root() == second.root
    reopened = Project.open(first.root)
    assert browser_state.last_project_root() == reopened.root
    payload = json.loads((tmp_path / "file_browser.json").read_text(encoding="utf-8"))
    assert payload["last_project_root"] == str(first.root)


# ---------------------------------------------------------------------------
# File-dialog defaults: current/last project environment
# ---------------------------------------------------------------------------
@pytest.fixture()
def dpg(tmp_path: Path, monkeypatch):
    """A headless DearPyGui context with an isolated remembered-state file."""
    import dearpygui.dearpygui as module

    try:
        module.create_context()
    except Exception as exc:  # noqa: BLE001 - no GL/X context
        pytest.skip(f"GUI test skipped: dearpygui cannot create a context: {exc}")
    monkeypatch.setenv(file_browser.STATE_ENV, str(tmp_path / "file_browser.json"))
    try:
        yield module
    finally:
        with contextlib.suppress(Exception):
            module.destroy_context()


def test_open_save_export_dialog_defaults_follow_the_current_project(dpg, tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    loom = project.models_dir / "Photon loop ffn mod.loom"
    loom.write_text(_loom_text(), encoding="utf-8")
    state = AppState()
    state.load_loom(loom)
    assert state.project_root == project.root

    tags = app_module.build_ui(state)
    open_dialog = tags["open_browser"]("open")
    assert open_dialog.current_dir == project.models_dir
    save_dialog = tags["open_browser"]("save")
    assert save_dialog.current_dir == project.models_dir
    assert save_dialog.default_name == "Photon loop ffn mod"
    export_dialog = tags["open_browser"]("export")
    assert export_dialog.current_dir == project.exports_dir

    # A browser navigation persists last_dir without erasing the project context.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert export_dialog.navigate(scratch) is True
    payload = json.loads((tmp_path / "file_browser.json").read_text(encoding="utf-8"))
    assert payload["last_project_root"] == str(project.root)
    assert payload["last_dir"] == str(scratch.resolve())


def test_dialog_defaults_remember_last_project_across_app_restart(dpg, tmp_path: Path) -> None:
    state_one = AppState()
    tags_one = app_module.build_ui(state_one)
    project = tags_one["project_new"](tmp_path / "proj")
    assert project is not None
    payload = json.loads((tmp_path / "file_browser.json").read_text(encoding="utf-8"))
    assert payload["last_project_root"] == str(project.root)

    # Simulate closing and reopening the studio: fresh state, no open project.
    dpg.destroy_context()
    dpg.create_context()
    state_two = AppState()
    assert state_two.project_root is None and state_two.project_path is None
    tags_two = app_module.build_ui(state_two)
    assert tags_two["open_browser"]("open").current_dir == project.models_dir
    assert tags_two["open_browser"]("save").current_dir == project.models_dir
    assert tags_two["open_browser"]("export").current_dir == project.exports_dir


def test_standalone_loom_dialog_falls_back_to_the_document_folder(dpg, tmp_path: Path) -> None:
    standalone = tmp_path / "solo" / "我的 模型.loom"
    standalone.parent.mkdir(parents=True)
    standalone.write_text(_loom_text(), encoding="utf-8")
    state = AppState()
    state.load_loom(standalone)
    assert state.project_root is None

    tags = app_module.build_ui(state)
    dialog = tags["open_browser"]("save")
    assert dialog.current_dir == standalone.parent.resolve()
    assert dialog.default_name == "我的 模型"


def test_project_export_current_defaults_to_the_loom_file_stem(dpg, tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    loom = project.models_dir / "导出 当前 模型.loom"
    loom.write_text(_loom_text(), encoding="utf-8")
    state = AppState()
    state.load_loom(loom)
    tags = app_module.build_ui(state)

    result = tags["project_export_current"]()
    assert result is not None
    assert result.name == "导出 当前 模型"
    assert (project.exports_dir / "导出 当前 模型.py").is_file()
    assert (project.exports_dir / "导出 当前 模型.json").is_file()


# ---------------------------------------------------------------------------
# Flat project exports: exact layout, cleanup, and the bundle cache
# ---------------------------------------------------------------------------
def test_project_export_is_flat_and_named_after_the_loom_stems(dpg, tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    linear_loom = project.models_dir / "linear.loom"
    photon_loom = project.models_dir / "光子 模型.loom"
    linear_loom.write_text(_loom_text(), encoding="utf-8")
    photon_bp = _small_llama(vocab_size=48)
    photon_loom.write_text(photon_bp.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
    project.register_model_file(linear_loom)
    project.register_model_file(photon_loom)

    state = AppState()
    state.load_loom(linear_loom)
    assert state.project_root == project.root
    tags = app_module.build_ui(state)

    # "Export current model" writes the open model flat, named after its .loom.
    result = tags["project_export_current"]()
    assert result is not None
    assert result.name == "linear"
    assert sorted(p.name for p in project.exports_dir.iterdir()) == [
        "linear.json",
        "linear.py",
        "train.py",
    ]

    # "Export all models" produces exactly the flat layout (no bundle folders).
    results = tags["project_export_all"]()
    assert [r.name for r in results] == ["linear", "光子 模型"]
    exports = project.exports_dir
    assert sorted(p.name for p in exports.iterdir()) == sorted(
        [
            "linear.py",
            "linear.json",
            "光子 模型.py",
            "光子 模型.json",
            "train.py",
        ]
    )
    assert not any(p.is_dir() for p in exports.iterdir())
    for legacy in ("full_model", "wind_tunnel", "architecture.json", "requirements.txt", "model.py"):
        assert not (exports / legacy).exists()

    linear_code = (exports / "linear.py").read_text(encoding="utf-8")
    photon_code = (exports / "光子 模型.py").read_text(encoding="utf-8")
    for code in (linear_code, photon_code):
        assert "class WeaselLMModel" in code
        assert "SEMANTICS" in code
        assert "PARAM_ROLES" in code
        assert "def FORWARD" in code

    linear_config = json.loads((exports / "linear.json").read_text(encoding="utf-8"))
    photon_config = json.loads((exports / "光子 模型.json").read_text(encoding="utf-8"))
    assert linear_config["model_file"] == "linear.py"
    assert linear_config["model_name"] == "linear"
    assert linear_config["source"] == "models/linear.loom"
    assert linear_config["semantics"]["vocab_size"] == 64
    assert photon_config["model_file"] == "光子 模型.py"
    assert photon_config["model_name"] == "光子 模型"
    assert photon_config["source"] == "models/光子 模型.loom"
    assert photon_config["semantics"]["vocab_size"] == 48

    # The shared trainer can be invoked by path with --help...
    help_run = subprocess.run(
        [
            sys.executable,
            str(exports / "train.py"),
            "--model",
            str(exports / "linear.py"),
            "--help",
        ],
        cwd=project.root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert help_run.returncode == 0, help_run.stdout + help_run.stderr
    assert "--model" in help_run.stdout
    # ...and a short training run works against the flat exported model.
    short = _run_train(project, exports / "linear.py", "--run-id", "flat-short")
    assert short.returncode == 0, short.stdout + short.stderr
    assert "step 01" in short.stdout
    assert (project.runs_dir / results[0].model_id / "flat-short" / "run.json").is_file()

    # Renaming and re-exporting moves the files and removes the old flat pair.
    reopened = Project.open(project.root)
    renamed = reopened.rename_model("linear", "Renamed Linear")
    reexported = reopened.export_model(renamed.model_id)
    assert reexported.python_path == exports / "Renamed Linear.py"
    assert not (exports / "linear.py").exists()
    assert not (exports / "linear.json").exists()
    renamed_config = json.loads((exports / "Renamed Linear.json").read_text(encoding="utf-8"))
    assert renamed_config["model_name"] == "Renamed Linear"
    assert renamed_config["model_file"] == "Renamed Linear.py"
    assert sorted(p.name for p in exports.iterdir()) == sorted(
        [
            "Renamed Linear.py",
            "Renamed Linear.json",
            "光子 模型.py",
            "光子 模型.json",
            "train.py",
        ]
    )


def test_project_export_cleans_old_bundle_leftovers_and_keeps_user_files(
    tmp_path: Path,
) -> None:
    project = Project.create(tmp_path / "proj")
    linear = project.add_model("linear", _small_llama(vocab_size=64))
    photon = project.add_model("光子 模型", _small_llama(vocab_size=48))
    project.export_all()
    exports = project.exports_dir
    flat_before = sorted(p.name for p in exports.iterdir())

    # Simulate a leftover old bundle written by the legacy export path.
    (exports / "full_model").mkdir()
    (exports / "full_model" / "model.py").write_text("# old bundle\n", encoding="utf-8")
    (exports / "full_model" / "config.json").write_text("{}", encoding="utf-8")
    (exports / "full_model" / "train_example.py").write_text("# old\n", encoding="utf-8")
    (exports / "wind_tunnel").mkdir()
    (exports / "wind_tunnel" / "bench.py").write_text("# old bench\n", encoding="utf-8")
    (exports / "architecture.json").write_text("{}", encoding="utf-8")
    (exports / "requirements.txt").write_text("torch>=2.2\n", encoding="utf-8")
    (exports / "model.py").write_text("# legacy duplicate model\n", encoding="utf-8")
    (exports / "my notes.txt").write_text("unrelated user file\n", encoding="utf-8")

    project.export_model(linear.model_id)

    assert not (exports / "full_model").exists()
    assert not (exports / "wind_tunnel").exists()
    for legacy in ("model.py", "architecture.json", "requirements.txt"):
        assert not (exports / legacy).exists()
    # Existing flat files of the other model and unrelated user files survive.
    assert (exports / "光子 模型.py").is_file()
    assert (exports / "光子 模型.json").is_file()
    assert (exports / "my notes.txt").read_text(encoding="utf-8") == "unrelated user file\n"
    assert sorted(p.name for p in exports.iterdir()) == sorted([*flat_before, "my notes.txt"])


def test_project_export_migrates_legacy_index_export_paths(tmp_path: Path) -> None:
    project = Project.create(tmp_path / "proj")
    entry = project.add_model("linear", _small_llama())
    # Old index entries pointed at the bundle paths inside exports/.
    index = json.loads(project.index_path.read_text(encoding="utf-8"))
    index["models"][0]["exports"] = {
        "python": "exports/full_model/model.py",
        "config": "exports/full_model/config.json",
    }
    project.index_path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (project.exports_dir / "full_model").mkdir(parents=True)
    (project.exports_dir / "full_model" / "model.py").write_text("# legacy\n", encoding="utf-8")

    reopened = Project.open(project.root)
    result = reopened.export_model(entry.model_id)
    assert result.python_path == reopened.exports_dir / "linear.py"
    assert result.config_path == reopened.exports_dir / "linear.json"
    assert not (reopened.exports_dir / "full_model").exists()
    saved = json.loads(reopened.index_path.read_text(encoding="utf-8"))
    assert saved["models"][0]["exports"] == {
        "python": "exports/linear.py",
        "config": "exports/linear.json",
    }


def test_project_gui_export_dialog_stays_flat_and_bundle_lives_in_cache(
    dpg, tmp_path: Path, monkeypatch
) -> None:
    project = Project.create(tmp_path / "proj")
    loom = project.models_dir / "linear.loom"
    loom.write_text(_loom_text(), encoding="utf-8")
    state = AppState()
    state.load_loom(loom)
    tags = app_module.build_ui(state)

    # The export browser still opens at <project>/exports...
    dialog = tags["open_browser"]("export")
    assert dialog.current_dir == project.exports_dir
    # ...and accepting that default writes the flat layout, never the old bundle.
    dialog.accept()
    exports = project.exports_dir
    assert sorted(p.name for p in exports.iterdir()) == ["linear.json", "linear.py", "train.py"]
    assert not (exports / "full_model").exists()
    assert not (exports / "wind_tunnel").exists()

    # The browser opens at <project>/exports and its folder listing contains the
    # flat files (directory mode shows folders, so inspect the raw entries).
    listing = tags["open_browser"]("export")
    assert listing.current_dir == project.exports_dir
    assert sorted(entry.name for entry in listing._entries) == [
        "linear.json",
        "linear.py",
        "train.py",
    ]
    assert listing.entries == []  # no legacy bundle directories to show

    # The Wind Tunnel target is still the hidden project cache, never exports/.
    assert tags["export_target"]() == project.bundle_dir
    assert project.exports_dir not in project.bundle_dir.parents
    # Actions -> Export Code is now the same flat project export as the top-right
    # button and 导出到…; it must no longer write the old bundle cache.
    tags["export_code"](False)
    assert sorted(p.name for p in exports.iterdir()) == ["linear.json", "linear.py", "train.py"]
    assert not (project.bundle_dir / "full_model").exists()
    # Actions -> 导出并校验 keeps using the hidden bundle cache and verifies it.
    class _VerifyProc:
        def __init__(self, cmd, **_kwargs):
            self.returncode = 0

        def communicate(self, timeout=None):
            return ("DRY-RUN OK: verified\n", None)

        def kill(self):  # pragma: no cover - only on timeout
            self.returncode = -9

    monkeypatch.setattr("weasellm.ui.state.subprocess.Popen", _VerifyProc)
    tags["export_code"](True)
    assert (project.bundle_dir / "full_model" / "model.py").is_file()
    assert (project.bundle_dir / "wind_tunnel" / "bench.py").is_file()
    assert state.last_dry_run_ok is True
    assert sorted(p.name for p in exports.iterdir()) == ["linear.json", "linear.py", "train.py"]
    assert not (exports / "full_model").exists()

    # Calling the state export directly with the exports folder is still flat.
    state.export_code_subprocess(exports)
    assert sorted(p.name for p in exports.iterdir()) == ["linear.json", "linear.py", "train.py"]
    assert not (exports / "full_model").exists()


# ---------------------------------------------------------------------------
# Top-right export == Export Code menu == 导出到… accepting the default folder
# ---------------------------------------------------------------------------
def _menu_item(dpg, label: str) -> str | int:
    for child in dpg.get_item_children("menu_actions", 1) or []:
        if str(dpg.get_item_configuration(child).get("label")) == label:
            return child
    raise AssertionError(f"menu item {label!r} not found")


def test_project_export_entry_points_share_flat_layout_log_and_state(
    dpg, tmp_path: Path
) -> None:
    """Top-right button, Actions -> Export Code and 导出到… (default folder) agree."""
    project = Project.create(tmp_path / "proj")
    loom = project.models_dir / "linear.loom"
    loom.write_text(_loom_text(), encoding="utf-8")
    state = AppState()
    state.load_loom(loom)
    tags = app_module.build_ui(state)

    results: dict[str, tuple[tuple[str, ...], str]] = {}
    for entry in ("top_right", "menu_export_code", "export_to"):
        # Clear previous flat output so every entry point must produce the whole set.
        for path in project.exports_dir.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

        if entry == "top_right":
            callback = dpg.get_item_configuration("btn_dry_run")["callback"]
            dpg.run_callbacks([(callback, "btn_dry_run", None, None)])
        elif entry == "menu_export_code":
            item = _menu_item(dpg, t("action.export_code"))
            callback = dpg.get_item_configuration(item)["callback"]
            dpg.run_callbacks([(callback, item, None, None)])
        else:
            tags["export_to"]()
            dialog = tags["file_browser"]()
            assert dialog.current_dir == project.exports_dir
            dialog.accept()

        names = sorted(p.name for p in project.exports_dir.iterdir())
        assert names == ["linear.json", "linear.py", "train.py"], (entry, names)
        assert not any(p.is_dir() for p in project.exports_dir.iterdir()), entry
        assert not (project.bundle_dir / "full_model").exists(), entry
        assert state.last_export_ok is True, entry
        assert state.export_dir == project.exports_dir, entry
        log = state.last_log
        assert log.splitlines()[0] == f"已导出到 {project.exports_dir}", (entry, log)
        assert log.splitlines()[1].startswith("导出完成 ("), (entry, log)
        assert str(dpg.get_value("log_text")) == log, entry
        # Timing is the only legitimate difference between runs.
        normalized = re.sub(r"\(\d+\.\d+ s\)", "(T s)", log)
        results[entry] = (tuple(names), normalized)

    assert results["top_right"] == results["menu_export_code"] == results["export_to"], results


def test_standalone_top_right_export_still_uses_the_bundle_target(
    dpg, tmp_path: Path
) -> None:
    """A standalone .loom keeps the old bundle export target (no flat project export)."""
    standalone = tmp_path / "solo" / "solo.loom"
    standalone.parent.mkdir()
    standalone.write_text(_loom_text(), encoding="utf-8")
    state = AppState()
    state.load_loom(standalone)
    assert state.project_root is None
    app_module.build_ui(state)

    target = tmp_path / "chosen_bundle"
    state.export_dir = target
    callback = dpg.get_item_configuration("btn_dry_run")["callback"]
    dpg.run_callbacks([(callback, "btn_dry_run", None, None)])

    assert (target / "full_model" / "model.py").is_file()
    assert (target / "wind_tunnel" / "bench.py").is_file()
    assert not (target / "solo.py").exists()
    assert not (target / "train.py").exists()
    assert state.export_dir == target
    assert state.last_export_ok is True
    assert "已导出到" in state.last_log


def test_project_wind_tunnel_keeps_routing_to_the_hidden_bundle(
    dpg, tmp_path: Path, monkeypatch
) -> None:
    """The Wind Tunnel button still targets <project>/.weasellm/export_bundle."""
    project = Project.create(tmp_path / "proj")
    loom = project.models_dir / "linear.loom"
    loom.write_text(_loom_text(), encoding="utf-8")
    state = AppState()
    state.load_loom(loom)
    tags = app_module.build_ui(state)

    assert tags["export_target"]() == project.bundle_dir
    assert project.exports_dir not in project.bundle_dir.parents

    started: list[Path] = []

    def fake_start(out_dir):
        started.append(Path(out_dir))

    class _Backend:
        wind_tunnel_available = True
        error = ""

    monkeypatch.setattr(state, "start_wind_tunnel_subprocess", fake_start)
    monkeypatch.setattr(app_module, "detect_compute_backend", lambda: _Backend())
    callback = dpg.get_item_configuration("btn_wind_tunnel")["callback"]
    dpg.run_callbacks([(callback, "btn_wind_tunnel", None, None)])

    assert started == [project.bundle_dir]
    assert started[0] != project.exports_dir
