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
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from weasellm.presets.llama import build_llama_preset
from weasellm.project import Project
from weasellm.ui import app as app_module
from weasellm.ui import file_browser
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
