"""Regression tests for the node-theme alias collision crash.

DearPyGui 2.3.1 keeps its alias table (checked by ``add_theme`` -> "Alias already
exists") and its item table (checked by ``does_item_exist``) separately.  An alias
whose item is gone therefore looks "absent" to ``does_item_exist`` yet still makes
``add_theme`` raise inside the ``with dpg.theme(...)`` context manager; the
context manager's ``finally`` then pops a container that was never pushed and the
enclosing ``with dpg.node_editor(...)`` dies with "[1009] No container to pop".

These tests use a real viewport (skipped when no GL context exists) so they cover
the same render path as the user's crash.
"""

from __future__ import annotations

import contextlib

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import canvas as canvas_module
from weasellm.ui import theme as theme_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState

VIEWPORT = (1680, 1000)


@pytest.fixture()
def gui_viewport(gui_available):
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    try:
        dpg.create_context()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui context: {exc}")
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(title="WeaselLM node theme alias", width=VIEWPORT[0], height=VIEWPORT[1])
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            dpg.destroy_context()
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui viewport: {exc}")
    try:
        _frames(tags, 8)
        yield state, tags
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


def _frames(tags, n: int = 1) -> None:
    zs = tags["zoom_state"]
    for _ in range(max(1, int(n))):
        if zs.get("refresh_all"):
            zs["refresh_all"] = False
            zs["dirty"] = False
            tags["refresh_all"]()
        elif zs.get("dirty"):
            zs["dirty"] = False
            tags["render_view"]()
        dpg.render_dearpygui_frame()


def _walk(parent):
    yield parent
    for child in dpg.get_item_children(parent, 1) or []:
        yield from _walk(child)


def _find_button(labels: tuple[str, ...], parent: str = "graph_tabs_bar"):
    for item in _walk(parent):
        try:
            if dpg.get_item_type(item) != "mvAppItemType::mvButton":
                continue
            label = str(dpg.get_item_configuration(item).get("label") or "")
        except Exception:  # noqa: BLE001 - widget vanished mid-walk
            continue
        if label in labels:
            return item
    return None


def _fire(item) -> None:
    cfg = dpg.get_item_configuration(item)
    dpg.run_callbacks([(cfg["callback"], item, None, cfg.get("user_data"))])


def _toggle_l0_edit(state) -> None:
    labels = ("总览视图", "Overview") if state.l0_edit_mode else ("编图模式", "Graph Edit")
    btn = _find_button(labels)
    assert btn is not None, f"L0 edit toggle button not found ({labels})"
    _fire(btn)


def _inject_dangling_alias(tag: str) -> None:
    """Leave ``tag`` in DearPyGui's alias table while its item is dead.

    DearPyGui erases the alias held in an item's ``config.alias`` when the item
    is destroyed.  Re-aliasing the item to a probe name first means the item's
    destructor drops the probe alias, leaving ``tag`` registered against a dead
    id - exactly the state that makes ``does_item_exist(tag)`` False while
    ``add_theme(tag=tag)`` raises "Alias already exists".
    """
    if dpg.does_alias_exist(tag):
        # Free the name even if a live (possibly bound) item currently owns it.
        dpg.remove_alias(tag)
    with dpg.window(tag="alias_probe_window"):
        dpg.add_button(label="alias probe", tag=tag)
    numeric_id = dpg.get_alias_id(tag)
    dpg.add_alias("theme_alias_probe", numeric_id)
    dpg.delete_item(numeric_id)
    with contextlib.suppress(Exception):
        dpg.delete_item("alias_probe_window")
    assert dpg.does_alias_exist(tag) is True
    assert dpg.does_item_exist(tag) is False
    assert dpg.get_alias_id(tag) == numeric_id


# ---------------------------------------------------------------------------
# (a) repeated L0-edit toggles survive a real render
# ---------------------------------------------------------------------------
def test_repeated_l0_edit_toggles_keep_the_node_editor_alive(gui_viewport) -> None:
    state, tags = gui_viewport
    assert state.l0_edit_mode is False
    for _ in range(6):
        _toggle_l0_edit(state)
        _frames(tags, 3)
    assert state.l0_edit_mode is False
    _toggle_l0_edit(state)
    _frames(tags, 3)
    assert state.l0_edit_mode is True
    editor = canvas_module._LIVE_EDITOR_ID
    assert editor is not None
    assert dpg.does_item_exist(editor) is True
    assert canvas_module._LIVE_NODE_TAGS, "the L0 graph rendered no nodes"
    # The canvas re-rendered cleanly several times without unbalancing the stack.
    _frames(tags, 3)
    assert dpg.does_item_exist(editor) is True


# ---------------------------------------------------------------------------
# (b) dangling theme alias is recovered instead of raising
# ---------------------------------------------------------------------------
def test_get_node_theme_recovers_a_dangling_alias(gui_viewport) -> None:
    _state, _tags = gui_viewport
    tag = "theme_node_amber_Linear"
    _inject_dangling_alias(tag)
    result = theme_module.get_node_theme("Linear")
    assert result == tag, f"expected the recovered base tag, got {result!r}"
    assert dpg.does_item_exist(result) is True
    assert dpg.get_item_type(result).endswith("mvTheme")
    assert dpg.does_alias_exist(tag) is True
    # A node can be themed with the recovered theme.
    with dpg.window(tag="theme_probe_window"):
        node = dpg.add_button(label="probe")
    try:
        assert canvas_module._safe_bind_theme(node, result) is True
    finally:
        with contextlib.suppress(Exception):
            dpg.delete_item("theme_probe_window")


def test_get_node_theme_falls_back_to_a_unique_tag_when_alias_is_stuck(
    gui_viewport, monkeypatch
) -> None:
    _state, _tags = gui_viewport
    tag = "theme_node_amber_Linear"
    _inject_dangling_alias(tag)

    def _broken_remove(_alias):
        raise RuntimeError("remove_alias unavailable")

    # The alias cannot be freed: creation on the base tag fails too, so the
    # getter must create (and cache) a unique tag instead of raising.
    monkeypatch.setattr(theme_module.dpg, "remove_alias", _broken_remove)
    result = theme_module.get_node_theme("Linear")
    assert result is not None
    assert result != tag
    assert str(result).startswith(tag)
    assert dpg.does_item_exist(result) is True
    assert dpg.get_item_type(result).endswith("mvTheme")
    assert theme_module.get_node_theme("Linear") == result


@pytest.mark.parametrize(
    "base_tag,getter",
    [
        ("theme_soft_grid_amber", lambda: theme_module.get_soft_grid_theme()),
        ("theme_accent_btn_amber", lambda: theme_module.get_accent_button_theme()),
        ("theme_node_link_main_amber", lambda: theme_module.get_node_link_theme("main")),
        ("theme_plot_series_amber_primary", lambda: theme_module.get_plot_series_theme(True)),
    ],
)
def test_every_theme_creator_survives_a_dangling_alias(gui_viewport, base_tag, getter) -> None:
    _state, _tags = gui_viewport
    _inject_dangling_alias(base_tag)
    result = getter()
    assert result == base_tag
    assert dpg.does_item_exist(result) is True
    assert dpg.get_item_type(result).endswith("mvTheme")


def test_apply_global_theme_survives_a_dangling_alias(gui_viewport) -> None:
    _state, _tags = gui_viewport
    tag = "weasellm_global_theme_amber"
    _inject_dangling_alias(tag)
    theme_module.apply_global_theme()
    assert dpg.does_item_exist(tag) is True
    assert dpg.get_item_type(tag).endswith("mvTheme")


# ---------------------------------------------------------------------------
# (c) a theme failure only degrades colours, it never aborts the render
# ---------------------------------------------------------------------------
def test_theme_factory_failure_does_not_abort_the_node_canvas(gui_viewport, monkeypatch) -> None:
    state, tags = gui_viewport

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated theme failure")

    monkeypatch.setattr(canvas_module, "get_node_theme", _boom)
    _toggle_l0_edit(state)
    _frames(tags, 3)
    assert state.l0_edit_mode is True
    editor = canvas_module._LIVE_EDITOR_ID
    assert editor is not None and dpg.does_item_exist(editor) is True
    assert canvas_module._LIVE_NODE_TAGS, "nodes must still render without their theme"


def test_safe_bind_theme_failure_does_not_abort_the_node_canvas(gui_viewport, monkeypatch) -> None:
    state, tags = gui_viewport
    _toggle_l0_edit(state)
    _frames(tags, 3)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated bind failure")

    monkeypatch.setattr(canvas_module, "_safe_bind_theme", _boom)
    # A full canvas rebuild must survive even an exploding bind helper.
    tags["refresh_all"]()
    _frames(tags, 3)
    editor = canvas_module._LIVE_EDITOR_ID
    assert editor is not None and dpg.does_item_exist(editor) is True
    assert canvas_module._LIVE_NODE_TAGS


def test_safe_bind_theme_reports_false_for_a_dangling_theme_alias(gui_viewport) -> None:
    _state, _tags = gui_viewport
    with dpg.window(tag="theme_probe_window"):
        node = dpg.add_button(label="probe")
    try:
        _inject_dangling_alias("theme_node_amber_Attention")
        # Binding an alias whose item is gone fails, but the guard swallows it.
        assert canvas_module._safe_bind_theme(node, "theme_node_amber_Attention") is False
        assert dpg.does_item_exist(node) is True
    finally:
        with contextlib.suppress(Exception):
            dpg.delete_item("theme_probe_window")
