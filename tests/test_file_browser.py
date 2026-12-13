"""Headless regression tests for the in-app DearPyGui file browser.

The suite follows the repo's existing seam: a real ``dpg.create_context()`` but **no
viewport** and **no frame rendering**.  Widget callbacks are driven through
``dpg.run_callbacks`` exactly as DearPyGui would call them.  Real-rectangle checks
(which need a configured viewport) live in ``scripts/verify_file_browser_layout.py``.

The remembered-directory JSON is redirected per test via
``WEASELLM_FILE_BROWSER_STATE`` so no test touches ``~/.weasellm``.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import pytest

from weasellm.ui import file_browser
from weasellm.ui.file_browser import FileBrowserDialog, normalize_extension, resolve_path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def dpg():
    """Create/destroy a DearPyGui context (named for the conftest GUI skip hook)."""
    import dearpygui.dearpygui as module

    try:
        module.create_context()
    except Exception as exc:  # noqa: BLE001 - no GL/X context
        pytest.skip(f"GUI test skipped: dearpygui cannot create a context: {exc}")
    try:
        module.set_global_font_scale(1.0)
        yield module
    finally:
        try:
            module.set_global_font_scale(1.0)
        except Exception:  # noqa: BLE001
            pass
        module.destroy_context()


@pytest.fixture()
def make_dialog(dpg, tmp_path, monkeypatch):
    """Factory returning ``(dialog, accepted_paths)`` with isolated state."""
    state_file = tmp_path / "state" / "file_browser.json"
    monkeypatch.setenv(file_browser.STATE_ENV, str(state_file))
    created: list[FileBrowserDialog] = []

    def _make(
        mode: str = "save",
        *,
        start_dir: Path | None = None,
        default_name: str = "",
        extension: str = ".loom",
        title: str = "Test dialog",
        on_accept=None,
    ) -> tuple[FileBrowserDialog, list[Path]]:
        accepted: list[Path] = []
        dialog = FileBrowserDialog(
            mode=mode,
            title=title,
            start_dir=start_dir if start_dir is not None else tmp_path,
            default_name=default_name,
            extension=extension,
            on_accept=on_accept if on_accept is not None else accepted.append,
        )
        dialog.open()
        created.append(dialog)
        return dialog, accepted

    yield _make

    for dialog in created:
        try:
            dialog.close()
        except Exception:  # noqa: BLE001 - teardown must not mask a test failure
            pass


def _run(module, callback, item, value, user_data=None) -> None:
    module.run_callbacks([(callback, item, value, user_data)])


def _has(text: str, *needles: str) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def test_address_bar_navigates_to_an_absolute_path(dpg, make_dialog, tmp_path) -> None:
    nested = tmp_path / "alpha" / "beta"
    nested.mkdir(parents=True)
    dialog, _accepted = make_dialog(start_dir=tmp_path)

    assert dialog.current_dir == tmp_path.resolve()
    dpg.set_value(dialog.tags["address"], str(nested))
    _run(dpg, dialog._on_address_enter, dialog.tags["address"], str(nested))

    assert dialog.current_dir == nested.resolve()
    assert dialog.last_error == ""
    assert dpg.get_value(dialog.tags["address"]) == str(nested.resolve())


def test_path_navigation_reports_nonexistent_and_clears_on_success(dpg, make_dialog, tmp_path) -> None:
    dialog, _accepted = make_dialog(start_dir=tmp_path)
    before = dialog.current_dir

    assert dialog.navigate(tmp_path / "does-not-exist") is False
    assert dialog.current_dir == before
    assert _has(dialog.last_error, "不存在", "does not exist")

    assert dialog.navigate(tmp_path) is True
    assert dialog.last_error == ""


def test_permission_denied_is_a_user_visible_message(dpg, make_dialog, tmp_path, monkeypatch) -> None:
    denied = tmp_path / "locked"
    denied.mkdir()
    dialog, _accepted = make_dialog(start_dir=tmp_path)
    real_scandir = os.scandir

    def fake_scandir(path):  # noqa: ANN001
        if Path(path) == denied.resolve():
            raise PermissionError("denied for test")
        return real_scandir(path)

    monkeypatch.setattr(file_browser.os, "scandir", fake_scandir)
    assert dialog.navigate(denied) is False
    assert dialog.current_dir == tmp_path.resolve()
    assert _has(dialog.last_error, "权限", "permission")


def test_up_back_and_forward_history_stacks(dpg, make_dialog, tmp_path) -> None:
    a = tmp_path / "a"
    b = a / "b"
    b.mkdir(parents=True)
    dialog, _accepted = make_dialog(start_dir=tmp_path)

    assert dialog.navigate(a) is True
    assert dialog.navigate(b) is True

    assert dialog.go_up() is True
    assert dialog.current_dir == a.resolve()

    assert dialog.go_back() is True
    assert dialog.current_dir == b.resolve()

    assert dialog.go_back() is True
    assert dialog.current_dir == a.resolve()

    assert dialog.go_forward() is True
    assert dialog.current_dir == b.resolve()


def test_drive_enumeration_returns_every_root(dpg, make_dialog, tmp_path) -> None:
    roots = FileBrowserDialog.list_roots()
    assert roots

    if os.name == "nt":
        drive = Path(tmp_path).drive.upper()
        assert any(str(root).upper().startswith(drive) for root in roots)
    else:
        assert roots == [Path("/")]

    dialog, _accepted = make_dialog(start_dir=tmp_path)
    # Every root is reachable from the left nav (duplicates are not re-added).
    assert set(roots).issubset(set(dialog.nav_paths))


def test_last_directory_is_remembered_and_listed_first(dpg, make_dialog, tmp_path) -> None:
    recent = tmp_path / "recent place"
    recent.mkdir()
    first, _ = make_dialog(start_dir=tmp_path)
    assert first.navigate(recent) is True
    first.close()

    second, _ = make_dialog(start_dir=tmp_path)
    assert second.last_dir == recent.resolve()
    assert second.recent_dirs[0] == recent.resolve()
    assert second.nav_paths[0] == recent.resolve()


# ---------------------------------------------------------------------------
# Extension / accept
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("model", "model.loom"),
        ("模型", "模型.loom"),
        ("already.loom", "already.loom"),
        ("version.2", "version.2"),
        ("with space", "with space.loom"),
    ],
)
def test_save_auto_appends_the_extension(dpg, make_dialog, tmp_path, typed: str, expected: str) -> None:
    dialog, accepted = make_dialog(default_name=typed)
    _run(dpg, dialog._on_accept_click, dialog.tags["accept"], None)

    assert accepted == [(tmp_path / expected).resolve()]


def test_on_accept_receives_an_absolute_path(dpg, make_dialog, tmp_path) -> None:
    dialog, accepted = make_dialog(default_name="report")
    dpg.set_value(dialog.tags["name"], "sub/../report")
    _run(dpg, dialog._on_accept_click, dialog.tags["accept"], None)

    assert len(accepted) == 1
    assert accepted[0].is_absolute()
    assert accepted[0] == (tmp_path / "report.loom").resolve()


def test_overwrite_confirmation_blocks_then_delivers(dpg, make_dialog, tmp_path) -> None:
    existing = tmp_path / "existing.loom"
    existing.write_text("old", encoding="utf-8")
    dialog, accepted = make_dialog(default_name="existing")

    _run(dpg, dialog._on_accept_click, dialog.tags["accept"], None)

    assert accepted == []
    assert dialog.is_open is True
    assert dialog.pending_overwrite == existing.resolve()
    assert _has(dialog.last_error, "覆盖", "overwrite")
    assert dpg.does_item_exist(dialog._overwrite_window)

    assert dialog.confirm_overwrite() is True
    assert accepted == [existing.resolve()]
    assert dialog.is_open is False


def test_overwrite_confirmation_can_be_cancelled(dpg, make_dialog, tmp_path) -> None:
    existing = tmp_path / "keep.loom"
    existing.write_text("old", encoding="utf-8")
    dialog, accepted = make_dialog(default_name="keep")

    _run(dpg, dialog._on_accept_click, dialog.tags["accept"], None)
    assert dialog.pending_overwrite == existing.resolve()

    dialog.cancel_overwrite()
    assert accepted == []
    assert dialog.pending_overwrite is None
    assert dialog.is_open is True
    assert dialog.last_error == ""


def test_directory_mode_accepts_the_current_folder(dpg, make_dialog, tmp_path) -> None:
    dialog, accepted = make_dialog(mode="directory", start_dir=tmp_path)
    _run(dpg, dialog._on_accept_click, dialog.tags["accept"], None)
    assert accepted == [tmp_path.resolve()]


# ---------------------------------------------------------------------------
# Listing / Unicode / double click
# ---------------------------------------------------------------------------
def test_unicode_and_space_directories_list_and_activate(dpg, make_dialog, tmp_path) -> None:
    folder = tmp_path / "中文 目录"
    folder.mkdir()
    project = folder / "模型 文件.loom"
    project.write_text("{}", encoding="utf-8")
    dialog, accepted = make_dialog(mode="open", start_dir=tmp_path)

    assert "中文 目录" in dialog.entries
    assert dialog.navigate(folder) is True
    assert dialog.current_dir == folder.resolve()
    assert "模型 文件.loom" in dialog.entries

    assert dialog.activate_entry("模型 文件.loom") is True
    assert accepted == [project.resolve()]


def test_open_mode_double_click_accepts_an_existing_file(dpg, make_dialog, tmp_path) -> None:
    project = tmp_path / "model.loom"
    project.write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    dialog, accepted = make_dialog(mode="open", start_dir=tmp_path)

    assert "model.loom" in dialog.entries
    assert "notes.txt" not in dialog.entries  # open mode filters by extension

    _run(dpg, dialog._on_entry_double_click, dialog.tags["list"], None, str(project))
    assert accepted == [project.resolve()]


def test_open_mode_accepts_a_typed_file_and_adds_the_extension(dpg, make_dialog, tmp_path) -> None:
    project = tmp_path / "typed.loom"
    project.write_text("{}", encoding="utf-8")
    dialog, accepted = make_dialog(mode="open", start_dir=tmp_path, default_name="typed")
    _run(dpg, dialog._on_accept_click, dialog.tags["accept"], None)
    assert accepted == [project.resolve()]


def test_new_folder_is_created_and_entered(dpg, make_dialog, tmp_path) -> None:
    dialog, _accepted = make_dialog(start_dir=tmp_path)
    created = dialog.create_folder("新建 文件夹")
    assert created is not None
    assert created.is_dir()
    assert dialog.current_dir == created
    assert _has(dialog.status_message, "已新建", "created")


# ---------------------------------------------------------------------------
# Layout / responsiveness (headless: the same deterministic plan the widgets use)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("size", [(640, 440), (800, 520), (1000, 700), (1680, 1000)])
def test_layout_keeps_the_footer_inside_the_window(dpg, make_dialog, size) -> None:
    dialog, _accepted = make_dialog()
    width, height = size
    plan = dialog.relayout(width, height)

    fx, fy, fw, fh = plan["footer_rect"]
    assert fx >= 0 and fy >= 0
    assert fx + fw <= width
    assert fy + fh <= height
    assert plan["middle_h"] > 0
    assert plan["content_w"] > 0 and plan["content_h"] > 0

    # The real widgets accept the same size writes without raising.
    dpg.configure_item(dialog.window_tag, width=width, height=height)
    dpg.configure_item(dialog.tags["footer"], width=plan["content_w"], height=plan["bottom_h"])

    configured = dpg.get_item_configuration(dialog.window_tag)
    assert configured["min_size"][0] > 0
    assert configured["min_size"][1] > 0


def test_layout_at_every_simulated_dpi_keeps_the_footer_inside(dpg, make_dialog) -> None:
    dialog, _accepted = make_dialog()
    try:
        for scale in (1.0, 1.25, 1.5, 1.75, 2.0):
            dpg.set_global_font_scale(scale)
            width, height = 1600, 1000
            plan = dialog.relayout(width, height)
            fx, fy, fw, fh = plan["footer_rect"]
            assert fx + fw <= width
            assert fy + fh <= height
            assert plan["top_h"] + plan["middle_h"] + plan["bottom_h"] <= plan["content_h"]
            assert plan["nav_w"] < plan["content_w"]
            assert plan["list_w"] > 0
    finally:
        dpg.set_global_font_scale(1.0)


def test_tiny_windows_do_not_raise_or_put_the_footer_outside(dpg, make_dialog) -> None:
    dialog, _accepted = make_dialog()
    for width, height in ((320, 240), (200, 150), (1, 1)):
        plan = dialog.layout_rects(width, height)
        fx, fy, fw, fh = plan["footer_rect"]
        assert fx >= 0 and fy >= 0
        assert fx + fw <= max(1, width)
        assert fy + fh <= max(1, height)


# ---------------------------------------------------------------------------
# Real-viewport regression: the list rows must have a visible rectangle
# ---------------------------------------------------------------------------
@pytest.fixture()
def viewport_dpg(gui_available):
    """A real DearPyGui viewport (required by ``render_dearpygui_frame``).

    The plain ``dpg`` fixture deliberately has no viewport: most of this module
    drives widget callbacks head-lessly.  Rectangle geometry, however, only exists
    after a frame is rendered, so this fixture closes the loop with GL/DPI.  It
    skips (like the rest of the GUI tests) when no GL context is available.
    """
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    import dearpygui.dearpygui as module

    try:
        module.create_context()
        module.create_viewport(title="WeaselLM file-browser rows", width=1280, height=860)
        module.setup_dearpygui()
        module.show_viewport()
    except Exception as exc:  # noqa: BLE001 - no GL/X context after all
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


def _selectable_rows(module, listing) -> list[int | str]:
    """The list's row widgets (tooltips/double-click handlers are not rows)."""
    children = module.get_item_children(listing, 1) or []
    return [child for child in children if module.get_item_type(child).endswith("mvSelectable")]


def _render(module, frames: int = 3) -> None:
    for _ in range(frames):
        module.render_dearpygui_frame()


@pytest.mark.parametrize("mode", ["open", "save"])
def test_file_list_rows_have_a_visible_full_width_rect(
    viewport_dpg, mode, tmp_path, monkeypatch
) -> None:
    """Regression: ``add_selectable(width=-1)`` collapsed every row to a ~5 px sliver.

    Asserting ``rect_size > 0`` alone would not have caught it (the sliver was 5x16),
    so the rows must also cover most of the list's width and expose their labels.
    """
    dpg = viewport_dpg
    monkeypatch.setenv(file_browser.STATE_ENV, str(tmp_path / "state.json"))
    tree = tmp_path / "tree"
    tree.mkdir()
    folders = ["alpha", "beta", "中文 文件夹", "with space"]
    for name in folders:
        (tree / name).mkdir()
    for name in ("one.loom", "two.loom"):
        (tree / name).write_text("{}", encoding="utf-8")

    dialog = FileBrowserDialog(mode=mode, title="Rows", start_dir=tree, on_accept=lambda path: None)
    try:
        dialog.open()
        _render(dpg, 5)
        dialog.relayout()
        _render(dpg, 2)

        listing = dialog.tags["list"]
        rows = _selectable_rows(dpg, listing)
        assert len(rows) == len(folders) + 2, [dpg.get_item_label(row) for row in rows]
        list_width = dpg.get_item_rect_size(listing)[0]
        assert list_width > 0
        for row in rows:
            row_width, row_height = dpg.get_item_rect_size(row)
            assert row_width > 0 and row_height > 0, (row, row_width, row_height)
            assert row_width >= list_width * 0.6, (dpg.get_item_label(row), row_width, list_width)
            assert dpg.get_item_pos(row)[0] + row_width <= list_width + 2

        labels = "\n".join(str(dpg.get_item_label(row)) for row in rows)
        for name in [*folders, "one.loom", "two.loom"]:
            assert name in labels

        # A click selects the whole row (the value drives the selection highlight).
        dialog._on_entry_click(rows[0], None, dpg.get_item_user_data(rows[0]))
        _render(dpg, 2)
        assert dpg.get_value(rows[0]) is True
        assert dialog.selected_path is not None

        # Resize to the minimum and re-check: rows must re-flow, never overflow.
        dpg.set_item_width(dialog.window_tag, 760)
        dpg.set_item_height(dialog.window_tag, 520)
        _render(dpg, 4)
        dialog.relayout()
        _render(dpg, 2)
        resized_width = dpg.get_item_rect_size(listing)[0]
        resized_rows = _selectable_rows(dpg, listing)
        assert len(resized_rows) == len(rows)
        for row in resized_rows:
            row_width, row_height = dpg.get_item_rect_size(row)
            assert row_width > 0 and row_height > 0
            assert row_width >= resized_width * 0.6
            assert dpg.get_item_pos(row)[0] + row_width <= resized_width + 2

        # 100 / 150 / 200 % simulated font scale must keep every row visible.
        for scale in (1.0, 1.5, 2.0):
            dpg.set_global_font_scale(scale)
            _render(dpg, 3)
            dialog.relayout()
            _render(dpg, 2)
            scale_width = dpg.get_item_rect_size(listing)[0]
            scale_rows = _selectable_rows(dpg, listing)
            assert len(scale_rows) == len(rows)
            for row in scale_rows:
                row_width, row_height = dpg.get_item_rect_size(row)
                assert row_width > 0 and row_height > 0, (scale, row_width, row_height)
                assert row_width >= scale_width * 0.6, (scale, row_width, scale_width)
                assert dpg.get_item_pos(row)[0] + row_width <= scale_width + 2
    finally:
        with contextlib.suppress(Exception):
            dialog.close()
        with contextlib.suppress(Exception):
            _render(dpg, 2)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def test_extension_normalization() -> None:
    assert normalize_extension(".loom") == ".loom"
    assert normalize_extension("loom") == ".loom"
    assert normalize_extension("*.loom") == ".loom"
    assert normalize_extension("*.*") == ""
    assert normalize_extension("") == ""


def test_resolve_path_handles_relative_quoted_and_drive_forms(tmp_path) -> None:
    assert resolve_path("sub", tmp_path) == (tmp_path / "sub").resolve()
    assert resolve_path(f'"{tmp_path}"', Path.home()) == tmp_path.resolve()
    if os.name == "nt":
        assert str(resolve_path("C:", Path.home())).upper().startswith("C:")


def test_invalid_mode_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError):
        FileBrowserDialog(mode="bogus", title="x", start_dir=tmp_path, on_accept=lambda p: None)
