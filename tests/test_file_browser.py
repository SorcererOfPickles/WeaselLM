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
        package: bool = False,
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
            package=package,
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
    # The confirmation is an inline footer row, never a nested modal window: the
    # browser itself is the only modal window in the context.
    assert dialog.overwrite_visible is True
    assert dpg.get_item_configuration(dialog.tags["overwrite_row"])["show"] is True
    modal_windows = [
        item
        for item in dpg.get_all_items()
        if dpg.get_item_type(item) == "mvAppItemType::mvWindowAppItem"
        and dpg.get_item_configuration(item).get("modal")
    ]
    assert len(modal_windows) == 1, modal_windows
    assert dpg.get_item_configuration(modal_windows[0])["label"] == dialog.title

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
    assert dialog.overwrite_visible is False
    assert dpg.get_item_configuration(dialog.tags["overwrite_row"])["show"] is False
    assert dialog.is_open is True
    assert dialog.last_error == ""
    # Cancelling never touches the typed file name.
    assert dpg.get_value(dialog.tags["name"]) == "keep"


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


@pytest.mark.parametrize("mode", ["save", "open", "directory"])
def test_new_folder_button_creates_and_selects_in_every_mode(dpg, make_dialog, tmp_path, mode) -> None:
    dialog, _accepted = make_dialog(mode=mode, start_dir=tmp_path)
    before = dialog.current_dir
    button = dialog.tags["new_folder"]
    _run(dpg, dpg.get_item_configuration(button)["callback"], button, None)

    assert dialog._new_folder_visible is True
    assert dpg.get_item_configuration(dialog.tags["new_folder_row"])["show"] is True
    assert dpg.get_value(dialog.tags["new_folder_input"]) == dialog._new_folder_default_name()

    name = "新建 文件夹"
    dpg.set_value(dialog.tags["new_folder_input"], name)
    field = dialog.tags["new_folder_input"]
    _run(dpg, dpg.get_item_configuration(field)["callback"], field, name)

    created = tmp_path / name
    assert created.is_dir()
    # Creating never navigates: the folder is created *in* the current folder.
    assert dialog.current_dir == before
    assert name in dialog.entries
    assert dialog.selected_path == created.resolve()
    assert _has(dialog.status_message, "已新建", "created")
    assert dialog.last_error == ""
    assert dialog._new_folder_visible is False
    assert dpg.get_item_configuration(dialog.tags["new_folder_row"])["show"] is False


def test_new_folder_collision_gets_a_suffix(dpg, make_dialog, tmp_path) -> None:
    (tmp_path / "docs").mkdir()
    dialog, _accepted = make_dialog(start_dir=tmp_path)
    dialog._on_new_folder_click()

    dpg.set_value(dialog.tags["new_folder_input"], "docs")
    assert dialog.create_folder() == (tmp_path / "docs (2)").resolve()
    assert (tmp_path / "docs (2)").is_dir()
    assert list((tmp_path / "docs").iterdir()) == []  # the original is untouched

    dpg.set_value(dialog.tags["new_folder_input"], "docs")
    assert dialog.create_folder() == (tmp_path / "docs (3)").resolve()
    assert (tmp_path / "docs (3)").is_dir()
    assert dialog.selected_path == (tmp_path / "docs (3)").resolve()


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "a/b",
        "a\\b",
        "bad:name",
        "bad*name",
        "bad?name",
        'bad"name',
        "bad<name",
        "bad>name",
        "bad|name",
        "trailing.",
        "trailing ",
    ],
)
def test_invalid_folder_name_is_refused_and_keeps_the_field(
    dpg, make_dialog, tmp_path, bad: str
) -> None:
    dialog, _accepted = make_dialog(start_dir=tmp_path)
    dialog._on_new_folder_click()
    before = sorted(entry.name for entry in tmp_path.iterdir())

    dpg.set_value(dialog.tags["new_folder_input"], bad)
    assert dialog.create_folder() is None

    assert dialog.last_error, "an invalid name must explain itself in the footer"
    assert _has(dialog.last_error, "文件夹", "folder", "名字", "name")
    assert dialog._new_folder_visible is True, "the input stays open for a quick fix"
    assert sorted(entry.name for entry in tmp_path.iterdir()) == before


def test_new_folder_permission_error_is_a_message_not_a_traceback(
    dpg, make_dialog, tmp_path, monkeypatch
) -> None:
    dialog, _accepted = make_dialog(start_dir=tmp_path)
    dialog._on_new_folder_click()
    dpg.set_value(dialog.tags["new_folder_input"], "blocked")

    def denied(self, *args, **kwargs):  # noqa: ANN001, ARG001
        raise PermissionError("denied for test")

    monkeypatch.setattr(Path, "mkdir", denied)
    assert dialog.create_folder() is None
    assert _has(dialog.last_error, "denied for test", "无法新建", "could not")
    assert dialog._new_folder_visible is True
    assert not (tmp_path / "blocked").exists()


def test_escape_cancels_the_new_folder_prompt(dpg, make_dialog, tmp_path) -> None:
    dialog, _accepted = make_dialog(start_dir=tmp_path)
    dialog._on_new_folder_click()
    assert dialog._new_folder_visible is True

    registry = dialog._key_registry
    assert registry is not None
    handlers = [
        child
        for child in (dpg.get_item_children(registry, 1) or [])
        if dpg.get_item_type(child) == "mvAppItemType::mvKeyPressHandler"
    ]
    assert handlers
    handler = handlers[0]
    assert dpg.get_item_configuration(handler)["key"] == dpg.mvKey_Escape
    _run(dpg, dpg.get_item_configuration(handler)["callback"], handler, None)

    assert dialog._new_folder_visible is False
    assert dpg.get_item_configuration(dialog.tags["new_folder_row"])["show"] is False
    assert not (tmp_path / dialog._new_folder_default_name()).exists()
    assert _has(dialog.status_message, "取消", "cancel")


def test_new_folder_prompt_grows_the_top_bar_and_survives_resize(
    dpg, make_dialog
) -> None:
    dialog, _accepted = make_dialog()
    base = dialog.layout_rects(940, 660)
    dialog._on_new_folder_click()

    grown = dialog.layout_rects(940, 660)
    assert grown["top_h"] > base["top_h"]
    assert grown["middle_h"] < base["middle_h"]

    for width, height in ((760, 520), (1000, 700), (1280, 860), (1680, 1000)):
        plan = dialog.relayout(width, height)
        fx, fy, fw, fh = plan["footer_rect"]
        assert fx + fw <= width and fy + fh <= height
        assert plan["new_folder_input_w"] > 60
        assert plan["new_folder_create_w"] > 0 and plan["new_folder_cancel_w"] > 0
        # The real widgets take the recomputed widths without raising.
        dpg.configure_item(dialog.window_tag, width=width, height=height)
        dpg.configure_item(dialog.tags["top"], width=plan["content_w"], height=plan["top_h"])
        dpg.configure_item(dialog.tags["new_folder_input"], width=plan["new_folder_input_w"])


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
# Real-viewport regression: the new-folder prompt must actually be visible.
#
# The old implementation opened a second top-level *modal* window.  DearPyGui
# silently hides any window created while a modal window is already open, so the
# button looked dead in the real studio (the headless tests could not see it).
# ---------------------------------------------------------------------------
def test_new_folder_prompt_is_visible_in_a_real_viewport(viewport_dpg, tmp_path, monkeypatch) -> None:
    dpg = viewport_dpg
    monkeypatch.setenv(file_browser.STATE_ENV, str(tmp_path / "state.json"))
    tree = tmp_path / "tree"
    tree.mkdir()

    dialog = FileBrowserDialog(mode="save", title="New folder", start_dir=tree, on_accept=lambda path: None)
    try:
        dialog.open()
        _render(dpg, 5)
        dialog.relayout()
        _render(dpg, 2)

        button = dialog.tags["new_folder"]
        _run(dpg, dpg.get_item_configuration(button)["callback"], button, None)
        _render(dpg, 3)
        dialog.relayout()
        _render(dpg, 2)

        row = dialog.tags["new_folder_row"]
        field = dialog.tags["new_folder_input"]
        assert dpg.is_item_shown(row) is True
        assert dpg.get_item_configuration(row)["show"] is True
        assert dpg.get_item_rect_size(row)[0] > 0
        assert dpg.get_item_rect_size(field)[0] > 60
        assert dpg.get_value(field) == dialog._new_folder_default_name()

        # The inline prompt has to survive a live resize (it shares the top bar).
        dpg.set_item_width(dialog.window_tag, 760)
        dpg.set_item_height(dialog.window_tag, 520)
        _render(dpg, 4)
        dialog.relayout()
        _render(dpg, 2)
        assert dpg.is_item_shown(row) is True
        assert dpg.get_item_rect_size(field)[0] > 60
        assert dpg.get_item_rect_size(dialog.tags["top"])[1] >= dialog._new_folder_row_height(1.0)

        dpg.set_value(field, "视口 新建")
        _run(dpg, dpg.get_item_configuration(field)["callback"], field, "视口 新建")
        _render(dpg, 4)
        dialog.relayout()
        _render(dpg, 3)

        created = tree / "视口 新建"
        assert created.is_dir()
        assert "视口 新建" in dialog.entries
        assert dialog.selected_path == created.resolve()
        assert dpg.is_item_shown(row) is False
        labels = [str(dpg.get_item_label(row)) for row in _selectable_rows(dpg, dialog.tags["list"])]
        assert any("视口 新建" in label for label in labels), labels
    finally:
        with contextlib.suppress(Exception):
            dialog.close()
        with contextlib.suppress(Exception):
            _render(dpg, 2)


# ---------------------------------------------------------------------------
# Real-viewport regression: the overwrite confirmation must actually be visible.
#
# Same bug class as the new-folder prompt above: the old ``_ask_overwrite`` opened a
# nested ``dpg.window(modal=True)``, which DearPyGui silently hides while the browser's
# modal is open, so a real user never saw the confirmation.  It is now an inline footer
# row that grows the footer; these checks read the *real* widget rectangles and prove
# Enter writes / Esc-Cancel writes nothing and leaves the dialog open.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["save", "open"])
def test_overwrite_confirmation_is_visible_in_a_real_viewport(
    viewport_dpg, mode, tmp_path, monkeypatch
) -> None:
    dpg = viewport_dpg
    monkeypatch.setenv(file_browser.STATE_ENV, str(tmp_path / "state.json"))
    tree = tmp_path / "tree"
    tree.mkdir()
    existing = tree / "我的模型.loom"
    existing.write_text("old", encoding="utf-8")
    written: list[Path] = []

    def on_accept(path) -> None:
        written.append(Path(path))
        if mode == "save":
            Path(path).write_text("new", encoding="utf-8")

    dialog = FileBrowserDialog(
        mode=mode,
        title="Overwrite",
        start_dir=tree,
        default_name="我的模型",
        package=False,
        on_accept=on_accept,
    )
    try:
        dialog.open()
        _render(dpg, 5)
        dialog.relayout()
        _render(dpg, 2)
        base_footer_h = dpg.get_item_rect_size(dialog.tags["footer"])[1]

        def request_confirmation() -> None:
            if mode == "save":
                _run(
                    dpg,
                    dpg.get_item_configuration(dialog.tags["accept"])["callback"],
                    dialog.tags["accept"],
                    None,
                )
            else:
                # Open mode has no overwrite path; the row still has to render and
                # respond to Esc for the shared footer layout.
                dialog._ask_overwrite(existing)

        request_confirmation()
        _render(dpg, 3)
        dialog.relayout()
        _render(dpg, 2)

        row = dialog.tags["overwrite_row"]
        assert dialog.overwrite_visible is True
        assert dpg.is_item_shown(row) is True
        assert dpg.get_item_configuration(row)["show"] is True
        row_w, row_h = dpg.get_item_rect_size(row)
        assert row_w > 0 and row_h > 0, (row_w, row_h)
        assert dpg.get_item_rect_size(dialog.tags["overwrite_prompt"])[0] > 0
        assert dpg.get_item_rect_size(dialog.tags["overwrite_confirm"])[0] > 0
        assert dpg.get_item_rect_size(dialog.tags["overwrite_cancel"])[0] > 0
        prompt = str(dpg.get_value(dialog.tags["overwrite_prompt"]))
        assert prompt == dialog._overwrite_prompt_text()
        assert _has(prompt, "文件已存在", "already exists")
        footer_h = dpg.get_item_rect_size(dialog.tags["footer"])[1]
        assert footer_h >= base_footer_h + dialog._overwrite_row_height(1.0) - 2, (
            footer_h,
            base_footer_h,
        )

        # It survives a live resize (the footer owns the row).
        dpg.set_item_width(dialog.window_tag, 760)
        dpg.set_item_height(dialog.window_tag, 520)
        _render(dpg, 4)
        dialog.relayout()
        _render(dpg, 2)
        assert dpg.is_item_shown(row) is True
        resized_w, resized_h = dpg.get_item_rect_size(row)
        assert resized_w > 0 and resized_h > 0, (resized_w, resized_h)
        assert dpg.get_item_rect_size(dialog.tags["overwrite_confirm"])[0] > 0

        # Cancel writes nothing, changes nothing and keeps the dialog open.
        _run(
            dpg,
            dpg.get_item_configuration(dialog.tags["overwrite_cancel"])["callback"],
            dialog.tags["overwrite_cancel"],
            None,
        )
        _render(dpg, 3)
        dialog.relayout()
        _render(dpg, 2)
        assert dialog.is_open is True
        assert dialog.overwrite_visible is False
        assert dpg.is_item_shown(row) is False
        assert existing.read_text(encoding="utf-8") == "old"
        assert written == []
        assert dpg.get_value(dialog.tags["name"]) == "我的模型"
        assert dpg.get_item_rect_size(dialog.tags["footer"])[1] < footer_h

        # Enter (the real key handler) accepts: save mode writes the file.
        request_confirmation()
        _render(dpg, 3)
        dialog.relayout()
        _render(dpg, 2)
        handlers = [
            child
            for child in (dpg.get_item_children(dialog._key_registry, 1) or [])
            if dpg.get_item_type(child) == "mvAppItemType::mvKeyPressHandler"
        ]
        return_handler = next(
            child
            for child in handlers
            if dpg.get_item_configuration(child)["key"] == dpg.mvKey_Return
        )
        _run(dpg, dpg.get_item_configuration(return_handler)["callback"], return_handler, None)
        _render(dpg, 2)

        assert dialog.is_open is False
        assert written == [existing.resolve()]
        if mode == "save":
            assert existing.read_text(encoding="utf-8") == "new"
        else:
            assert existing.read_text(encoding="utf-8") == "old"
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
