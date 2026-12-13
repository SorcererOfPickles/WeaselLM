"""Project-package save/open coverage (headless, real widgets, real export).

A project package is one folder holding the editable project and the generated code::

    <name>/<name>.loom
    <name>/full_model/...
    <name>/wind_tunnel/...

The first Save defaults to this layout (the browser's footer checkbox); saving into an
existing project keeps the single-file ``.loom`` behaviour.  These tests drive the real
studio callbacks (``build_ui`` tags) exactly like the File menu does.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

from weasellm.ui import app as app_module
from weasellm.ui import file_browser
from weasellm.ui.file_browser import FileBrowserDialog
from weasellm.ui.state import AppState


@pytest.fixture()
def dpg(tmp_path, monkeypatch):
    """A DearPyGui context (named ``dpg`` so conftest's GUI skip hook applies)."""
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


@pytest.fixture()
def studio(dpg, tmp_path):
    """A fresh studio: ``(dpg, state, tags)`` with the llama preset loaded."""
    state = AppState()
    state.load_preset("llama")
    tags = app_module.build_ui(state)
    return dpg, state, tags


def _package_files(package: Path) -> list[str]:
    return sorted(
        str(path.relative_to(package)).replace("\\", "/")
        for path in package.rglob("*")
        if path.is_file()
    )


def _write_existing_package(state: AppState, package: Path, name: str = "我的模型") -> Path:
    """A package folder on disk (no export): the .loom plus its marker folders."""
    package.mkdir(parents=True)
    (package / "full_model").mkdir()
    (package / "wind_tunnel").mkdir()
    loom = package / f"{name}.loom"
    loom.write_text(state.blueprint.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
    return loom


def test_first_save_writes_a_package_with_the_fast_export(dpg, studio, tmp_path) -> None:
    dpg, state, tags = studio
    out = tmp_path / "projects"
    out.mkdir()

    tags["save_loom"]()
    dialog = tags["file_browser"]()
    assert isinstance(dialog, FileBrowserDialog)
    assert dialog.mode == "save" and dialog.is_open
    # The checkbox is rendered, on by default for a first save.
    assert dialog.package is True
    assert dpg.get_value(dialog.tags["package"]) is True
    assert dpg.get_item_configuration(dialog.tags["package"])["label"] in (
        "保存为工程包 (文件夹)",
        "Save as project package",
    )

    dialog.navigate(out)
    dpg.set_value(dialog.tags["name"], "我的模型")
    dialog.accept()

    package = (out / "我的模型").resolve()
    loom = package / "我的模型.loom"
    assert state.project_path == loom
    assert state.export_dir == package
    assert loom.is_file()
    assert (package / "full_model" / "model.py").is_file()
    assert (package / "full_model" / "config.json").is_file()
    assert (package / "wind_tunnel" / "bench.py").is_file()
    assert (package / "wind_tunnel" / "model_proxy.py").is_file()
    assert (package / "architecture.json").is_file()
    assert not (out / "我的模型.loom").exists(), "package save must not also write beside the folder"
    assert state.last_dry_run_ok is False, "a save uses the fast export (no --dry-run)"
    assert state.last_log.splitlines()[0] == f"已保存工程包: {package}"
    assert "已保存工程包" in str(dpg.get_value("log_text"))
    assert not dialog.is_open
    assert dialog.accepted_package is True

    files = _package_files(package)
    for expected in (
        "我的模型.loom",
        "architecture.json",
        "full_model/model.py",
        "wind_tunnel/bench.py",
    ):
        assert expected in files, files


def test_reopening_a_package_folder_restores_project_and_export_dir(dpg, studio, tmp_path) -> None:
    dpg, state, tags = studio
    package = (tmp_path / "我的模型").resolve()
    loom = _write_existing_package(state, package)
    assert state.project_path is None and state.export_dir is None

    # File -> Open, then pick the *folder*: it holds exactly one .loom.
    tags["open_loom"]()
    dialog = tags["file_browser"]()
    assert dialog.mode == "open"
    assert dialog.navigate(package) is True
    dialog.accept()

    assert state.project_path == loom.resolve()
    assert state.export_dir == package
    assert not dialog.is_open
    assert state.last_log.startswith("已打开工程: ")

    # A plain .loom outside a package clears the export override again.
    plain = tmp_path / "plain.loom"
    plain.write_text(loom.read_text(encoding="utf-8"), encoding="utf-8")
    state.load_loom(plain)
    assert state.export_dir is None


def test_checkbox_off_keeps_the_single_file_save(dpg, studio, tmp_path) -> None:
    dpg, state, tags = studio
    out = tmp_path / "projects"
    out.mkdir()

    # Existing project: Save As defaults to the single-file behaviour.
    state.save_loom(tmp_path / "original.loom")
    tags["save_loom_as"]()
    dialog = tags["file_browser"]()
    assert dialog.package is False
    assert dpg.get_value(dialog.tags["package"]) is False

    dialog.navigate(out)
    dpg.set_value(dialog.tags["name"], "single")
    dialog.accept()

    target = (out / "single.loom").resolve()
    assert target.is_file()
    assert state.project_path == target
    assert not (out / "single").exists()
    assert state.last_log == f"已保存: {target}"
    assert dialog.accepted_package is False


def test_package_name_collision_uses_the_suffix_logic(dpg, studio, tmp_path) -> None:
    dpg, state, tags = studio
    out = tmp_path / "projects"
    out.mkdir()
    # A *file* occupies the folder name: the package goes to "我的模型 (2)".
    (out / "我的模型").write_text("occupied", encoding="utf-8")

    tags["save_loom"]()
    dialog = tags["file_browser"]()
    dialog.navigate(out)
    dpg.set_value(dialog.tags["name"], "我的模型")
    dialog.accept()

    package = (out / "我的模型 (2)").resolve()
    assert (package / "我的模型.loom").is_file()
    assert state.project_path == package / "我的模型.loom"
    assert (out / "我的模型").read_text(encoding="utf-8") == "occupied"


def test_non_empty_package_folder_needs_the_inline_confirmation(dpg, studio, tmp_path) -> None:
    dpg, state, tags = studio
    out = tmp_path / "projects"
    out.mkdir()
    package = (out / "我的模型").resolve()
    package.mkdir()
    keeper = package / "keep.txt"
    keeper.write_text("keep me", encoding="utf-8")

    tags["save_loom"]()
    dialog = tags["file_browser"]()
    dialog.navigate(out)
    dpg.set_value(dialog.tags["name"], "我的模型")
    dialog.accept()

    loom = package / "我的模型.loom"
    assert dialog.overwrite_visible is True
    assert dpg.get_item_configuration(dialog.tags["overwrite_row"])["show"] is True
    assert dialog.pending_overwrite == loom
    assert not loom.exists(), "nothing may be written before the confirmation"
    assert not (package / "full_model").exists()

    dialog.cancel_overwrite()
    assert not loom.exists()
    assert dialog.is_open is True
    assert dpg.get_value(dialog.tags["name"]) == "我的模型"
    assert keeper.read_text(encoding="utf-8") == "keep me"

    # Accepting the confirmation writes into the existing package, keeping the rest.
    dialog.accept()
    assert dialog.overwrite_visible is True
    assert dialog.confirm_overwrite() is True
    assert loom.is_file()
    assert (package / "full_model" / "model.py").is_file()
    assert keeper.read_text(encoding="utf-8") == "keep me"
    assert state.project_path == loom
    assert state.export_dir == package


def test_overwrite_row_grows_the_footer_at_every_scale(dpg, studio) -> None:
    dpg, _state, tags = studio
    tags["save_loom"]()
    dialog = tags["file_browser"]()
    try:
        base = dialog.layout_rects(940, 660)
        dialog._ask_overwrite(Path("C:/tmp/模型.loom"))
        grown = dialog.layout_rects(940, 660)
        assert grown["bottom_h"] > base["bottom_h"]
        assert grown["middle_h"] < base["middle_h"]
        assert grown["overwrite_confirm_w"] > 0 and grown["overwrite_cancel_w"] > 0
        for scale in (1.0, 1.25, 1.5, 2.0):
            dpg.set_global_font_scale(scale)
            plan = dialog.relayout(940, 660)
            fx, fy, fw, fh = plan["footer_rect"]
            assert fy + fh <= 660
            assert plan["overwrite_prompt_w"] > 60
            assert plan["overwrite_confirm_w"] > 0
            dpg.configure_item(dialog.tags["overwrite_confirm"], width=plan["overwrite_confirm_w"])
        dpg.set_global_font_scale(1.0)
    finally:
        with contextlib.suppress(Exception):
            dialog.close()
