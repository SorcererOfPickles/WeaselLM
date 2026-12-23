"""Tab palette dismissal + crash recovery regressions.

The palette is now a create-once/show-hide window.  These tests drive the real
DearPyGui handlers through the studio's normal seams: Esc/Tab key handlers, the
global left/right mouse-click handlers, the canvas context-menu handler, the preset
menu callback and real ``render_node_canvas``/``_refresh_all`` rebuilds.

Container-stack corruption is simulated by making the node-editor container push
fail (or the first ``add_node`` raise).  DPG's own ``with dpg.node_editor`` used to
yield anyway, so the first node died with ``Parent could not be deduced`` and the
following refreshes were broken; the renderer must recover, empty the stack and
show a visible error instead.
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import app as app_module
from weasellm.ui import canvas as canvas_module
from weasellm.ui.app import build_ui
from weasellm.ui.i18n import t
from weasellm.ui.state import AppState

POPUP = "tab_search_popup"
PALETTE_WINDOW = "tab_search_window"
CANVAS_MENU = "canvas_context_menu"


@pytest.fixture()
def ui_edit():
    """Real headless studio starting in L0 graph-edit mode."""
    dpg.create_context()
    try:
        state = AppState()
        state.l0_edit_mode = True
        state.recompute()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _walk(root):
    yield root
    for children in (dpg.get_item_children(root) or {}).values():
        for child in children or []:
            yield from _walk(child)


def _texts(root: str) -> list[str]:
    out: list[str] = []
    for item in _walk(root):
        try:
            if "Text" not in (dpg.get_item_type(item) or ""):
                continue
            out.append(str(dpg.get_value(item)))
        except Exception:  # noqa: BLE001 - item vanished
            continue
    return out


def _set_client(monkeypatch, *, width=1000.0, height=700.0) -> None:
    # OS window at (50,40) but DPG mouse/item coords are client-relative: the app must
    # use the client rect (origin 0,0), not get_viewport_pos().
    monkeypatch.setattr(dpg, "get_viewport_pos", lambda: [50.0, 40.0])
    monkeypatch.setattr(dpg, "get_viewport_client_width", lambda: float(width))
    monkeypatch.setattr(dpg, "get_viewport_client_height", lambda: float(height))
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [100.0, 100.0])


def _set_mouse(monkeypatch, x: float, y: float) -> None:
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [float(x), float(y)])


def _palette_open(tags) -> bool:
    return bool(tags["tab_search_open"]())


def _assert_palette_closed(tags) -> None:
    assert _palette_open(tags) is False
    assert not dpg.does_item_exist(POPUP), "tab_search_popup alias should be gone"
    assert dpg.does_item_exist(PALETTE_WINDOW), "palette window should persist hidden"
    assert dpg.get_item_configuration(PALETTE_WINDOW).get("show") is False


def _fire_key(monkeypatch, key: int):
    """Find and invoke the real global key-press handler for ``key``."""
    callbacks = []
    for item in dpg.get_all_items():
        try:
            if dpg.get_item_type(item) != "mvAppItemType::mvKeyPressHandler":
                continue
            cfg = dpg.get_item_configuration(item)
        except Exception:  # noqa: BLE001
            continue
        if cfg.get("key") == key and cfg.get("callback") is not None:
            callbacks.append(cfg["callback"])
    assert callbacks, f"no key handler registered for key {key!r}"
    dpg.run_callbacks([(callbacks[0], None, None, None)])
    return callbacks[0]


def _menu_item(label: str):
    for item in dpg.get_all_items():
        try:
            if dpg.get_item_type(item) != "mvAppItemType::mvMenuItem":
                continue
            if dpg.get_item_configuration(item).get("label") == label:
                return item
        except Exception:  # noqa: BLE001
            continue
    raise AssertionError(f"menu item {label!r} not found")


def _fire_menu_item(label: str) -> None:
    item = _menu_item(label)
    cfg = dpg.get_item_configuration(item)
    cb = cfg.get("callback")
    assert cb is not None
    dpg.run_callbacks([(cb, item, None, cfg.get("user_data"))])


def _canvas_handler_callback():
    handlers = dpg.get_item_children("canvas_ctx_handler_reg", 1) or []
    assert handlers, "canvas right-click handler missing"
    return dpg.get_item_configuration(handlers[0])["callback"]


def _graph_snapshot(state):
    return (
        [n.id for n in state.blueprint.graph.nodes],
        [e.id for e in state.blueprint.graph.edges],
        [tuple(n.position) for n in state.blueprint.graph.nodes],
        list(state.nav_stack),
        bool(state.l0_edit_mode),
        state.history.undo_depth,
    )


# ---------------------------------------------------------------------------
# A) palette dismissal
# ---------------------------------------------------------------------------
def test_esc_closes_palette_without_disturbing_graph_state(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    before = _graph_snapshot(state)

    tags["tab_search"]()
    assert _palette_open(tags)
    assert dpg.does_item_exist(POPUP)

    _fire_key(monkeypatch, dpg.mvKey_Escape)
    _assert_palette_closed(tags)
    assert _graph_snapshot(state) == before
    # Esc with no palette open is a no-op, not an error.
    assert tags["dismiss_tab_search"]() is False
    assert _graph_snapshot(state) == before


def test_left_click_outside_closes_palette_and_still_runs_normal_click(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    cleared = {"n": 0}
    monkeypatch.setattr(app_module, "clear_logical_selection", lambda: cleared.__setitem__("n", cleared["n"] + 1))

    tags["tab_search"]()
    assert _palette_open(tags)
    _set_mouse(monkeypatch, 700.0, 400.0)  # well outside the (100,100)-(400,520) palette
    tags["on_mouse_click"](None, None)

    _assert_palette_closed(tags)
    assert cleared["n"] >= 1, "the outside click must still run its normal handler work"


def test_left_click_inside_palette_keeps_it_open_and_does_not_touch_selection(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    cleared = {"n": 0}
    monkeypatch.setattr(app_module, "clear_logical_selection", lambda: cleared.__setitem__("n", cleared["n"] + 1))

    tags["tab_search"]()
    assert _palette_open(tags)
    pos = dpg.get_item_pos(POPUP)
    _set_mouse(monkeypatch, pos[0] + 40.0, pos[1] + 60.0)  # search box / row area
    tags["on_mouse_click"](None, None)

    assert _palette_open(tags)
    assert cleared["n"] == 0, "clicking inside the palette must not clear graph selection"


def test_right_click_outside_closes_and_click_still_opens_graph_menu(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    tags["tab_search"]()
    assert _palette_open(tags)

    _set_mouse(monkeypatch, 700.0, 400.0)
    tags["on_global_right_click"]()  # the new global right-click closer
    _assert_palette_closed(tags)

    # The canvas handler still does its normal job after the palette is dismissed.
    _canvas_handler_callback()()
    assert dpg.get_item_configuration(CANVAS_MENU).get("show") is True


def test_right_click_inside_palette_keeps_it_open_and_does_not_open_canvas_menu(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    tags["tab_search"]()
    pos = dpg.get_item_pos(POPUP)
    _set_mouse(monkeypatch, pos[0] + 30.0, pos[1] + 30.0)

    tags["on_global_right_click"]()
    assert _palette_open(tags)
    _canvas_handler_callback()()
    assert _palette_open(tags), "right-click inside the palette must not close it"
    assert dpg.get_item_configuration(CANVAS_MENU).get("show") is False, (
        "right-click inside the palette must not open the graph context menu underneath"
    )


def test_tab_toggles_closed_when_cursor_unchanged_or_over_palette(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    _set_mouse(monkeypatch, 100.0, 100.0)
    tags["refresh_all"]()

    tags["tab_search"]()
    assert _palette_open(tags)
    assert tuple(dpg.get_item_pos(POPUP)) == (100, 100)

    # Same cursor position -> Tab is the intuitive cancel gesture.
    tags["tab_search"]()
    _assert_palette_closed(tags)

    # Cursor moved but still over the palette -> Tab also closes.
    _set_mouse(monkeypatch, 100.0, 100.0)
    tags["tab_search"]()
    assert _palette_open(tags)
    _set_mouse(monkeypatch, 150.0, 150.0)  # inside the (100,100)-(400,520) palette
    tags["tab_search"]()
    _assert_palette_closed(tags)

    # Cursor moved outside -> Tab repositions the palette at the new cursor spot.
    _set_mouse(monkeypatch, 100.0, 100.0)
    tags["tab_search"]()
    assert _palette_open(tags)
    _set_mouse(monkeypatch, 600.0, 400.0)
    tags["tab_search"]()
    assert _palette_open(tags)
    expected = app_module._clamp_popup_position((600, 400), (0, 0), (1000, 700), (300, 420))
    assert tuple(dpg.get_item_pos(POPUP)) == expected
    # And another Tab at that unchanged spot closes it.
    tags["tab_search"]()
    _assert_palette_closed(tags)


def test_tab_with_focused_search_input_toggles_closed_at_same_cursor(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    _set_mouse(monkeypatch, 100.0, 100.0)
    tags["refresh_all"]()
    tags["tab_search"]()
    assert _palette_open(tags)

    # Emulate the real focused search field: Tab must NOT be swallowed by the generic
    # text-editing guard; it closes the palette when the cursor hasn't moved.
    monkeypatch.setattr(dpg, "get_focused_item", lambda: "tab_search_input")
    assert tags["text_editing"]() is True
    tags["tab_search"]()
    _assert_palette_closed(tags)
    assert tags["text_editing"]() is False, "hidden palette input must not keep text-editing true"
    assert dpg.top_container_stack() is None


def test_tab_palette_is_created_once_and_hidden_not_deleted(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    created: list[str] = []
    deleted: list[object] = []
    real_add_window = dpg.add_window
    real_delete = dpg.delete_item

    def counting_add_window(*args, **kwargs):
        if kwargs.get("tag") == PALETTE_WINDOW:
            created.append(PALETTE_WINDOW)
        return real_add_window(*args, **kwargs)

    def recording_delete(item, *args, **kwargs):
        if item in (PALETTE_WINDOW, POPUP):
            deleted.append(item)
        return real_delete(item, *args, **kwargs)

    monkeypatch.setattr(dpg, "add_window", counting_add_window)
    monkeypatch.setattr(dpg, "delete_item", recording_delete)

    tags["tab_search"]()
    first_id = dpg.get_alias_id(PALETTE_WINDOW)
    for _ in range(3):
        tags["dismiss_tab_search"]()
        assert dpg.get_alias_id(PALETTE_WINDOW) == first_id
        tags["tab_search"]()
        assert dpg.get_alias_id(PALETTE_WINDOW) == first_id

    assert created == [PALETTE_WINDOW], "palette window must be created once"
    assert deleted == [], "open/close must hide, never delete, the palette window"
    tags["dismiss_tab_search"]()
    _assert_palette_closed(tags)


def test_palette_header_and_hint_document_close_gestures(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    tags["tab_search"]()
    hint = str(dpg.get_value("tab_search_hint"))
    header = str(dpg.get_value("tab_search_header"))
    assert "Esc" in hint
    assert "close" in hint.lower() or "关闭" in hint
    assert "click outside" in hint.lower() or "外部" in hint
    assert "Tab" in hint
    assert "NEW NODE" in header or "新建节点" in header


def test_refresh_and_view_switch_close_palette_before_rebuild(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    _set_mouse(monkeypatch, 200.0, 200.0)
    tags["refresh_all"]()

    tags["tab_search"]()
    assert _palette_open(tags)
    tags["render_view"]()  # canvas rebuild path
    _assert_palette_closed(tags)
    assert canvas_module.get_canvas_editor_id() is not None

    tags["tab_search"]()
    assert _palette_open(tags)
    tags["refresh_all"]()
    _assert_palette_closed(tags)

    tags["tab_search"]()
    assert _palette_open(tags)
    tags["toggle_l0_edit"]()  # L0 edit -> overview
    _assert_palette_closed(tags)
    assert tags["view_kind"]() == "diagram"

    # Back to graph edit; a preset switch (real menu callback) closes before rebuild.
    tags["toggle_l0_edit"]()
    assert tags["view_kind"]() == "graph"
    _set_mouse(monkeypatch, 200.0, 200.0)
    tags["tab_search"]()
    assert _palette_open(tags)
    _fire_menu_item(t("preset.looped"))
    _assert_palette_closed(tags)
    assert canvas_module.get_canvas_editor_id() is not None
    assert dpg.top_container_stack() is None


def test_preset_blank_with_palette_focused_does_not_crash_and_cleans_up(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    _set_mouse(monkeypatch, 200.0, 200.0)
    tags["refresh_all"]()

    tags["tab_search"]()
    assert _palette_open(tags)
    # Emulate the real focused search field (headless DPG does not retain focus).
    monkeypatch.setattr(dpg, "get_focused_item", lambda: "tab_search_input")
    assert tags["text_editing"]() is True

    _fire_menu_item(t("preset.blank"))

    assert len(state.blueprint.graph.nodes) == 0
    assert state.blueprint.meta.name == "Blank Model"
    assert state.l0_edit_mode is True
    assert tags["view_kind"]() == "graph"
    _assert_palette_closed(tags)
    assert canvas_module.get_canvas_editor_id() is not None
    assert dpg.top_container_stack() is None
    assert "Canvas render failed" not in str(state.last_log)
    assert "画布渲染失败" not in str(state.last_log)

    # Clean afterwards: Tab reopens a fresh query, Esc closes it again.
    monkeypatch.setattr(dpg, "get_focused_item", lambda: 0)
    tags["tab_search"]()
    assert _palette_open(tags)
    assert dpg.get_value("tab_search_input") == ""
    _fire_key(monkeypatch, dpg.mvKey_Escape)
    _assert_palette_closed(tags)
    assert dpg.top_container_stack() is None


# ---------------------------------------------------------------------------
# B) container-stack crash recovery
# ---------------------------------------------------------------------------
def test_failed_editor_container_push_falls_back_and_recovers(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    editor = canvas_module.get_canvas_editor_id()
    assert editor is not None
    editor_type = dpg.get_item_type(editor)
    real_push = dpg.push_container_stack

    def failing_push(item, **kwargs):
        try:
            if str(dpg.get_item_type(item)) == str(editor_type):
                return False  # simulate DPG's silent failed container push
        except Exception:  # noqa: BLE001
            pass
        return real_push(item, **kwargs)

    tags["tab_search"]()
    assert _palette_open(tags)
    monkeypatch.setattr(dpg, "push_container_stack", failing_push)

    tags["refresh_all"]()  # must not raise

    assert dpg.top_container_stack() is None, "container stack must be reset after a failed push"
    _assert_palette_closed(tags)
    assert canvas_module.get_canvas_editor_id() is None
    fallback = "\n".join(_texts("canvas_container"))
    assert "Canvas render failed" in fallback or "画布渲染失败" in fallback
    assert "container push failed" in fallback
    assert "Canvas render failed" in str(state.last_log) or "画布渲染失败" in str(state.last_log)
    assert dpg.does_item_exist(CANVAS_MENU) is False

    # The studio recovers on the next normal render; no stale stack or canvas remains.
    monkeypatch.setattr(dpg, "push_container_stack", real_push)
    tags["refresh_all"]()
    assert dpg.top_container_stack() is None
    assert canvas_module.get_canvas_editor_id() is not None
    assert canvas_module._LIVE_NODE_TAGS, "recovered canvas rendered no nodes"
    assert str(state.last_log) in ("Canvas recovered", "画布已恢复")
    assert "Canvas render failed" not in "\n".join(_texts("canvas_container"))


def test_failed_child_add_inside_editor_is_contained_and_stack_reset(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    real_node = dpg.node
    from contextlib import contextmanager

    @contextmanager
    def exploding_node(*args, **kwargs):
        # Mimic DPG's context-manager failure exactly: the failed add never pushes,
        # then ``finally: pop_container_stack()`` pops the enclosing node editor, and
        # the exception leaves the stack corrupt for the next add.
        try:
            dpg.pop_container_stack()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError("simulated add_node failure")
        yield  # pragma: no cover

    monkeypatch.setattr(dpg, "node", exploding_node)
    tags["refresh_all"]()  # must not raise / must not leave [1009] for later

    assert dpg.top_container_stack() is None
    assert canvas_module.get_canvas_editor_id() is None
    fallback = "\n".join(_texts("canvas_container"))
    assert "Canvas render failed" in fallback or "画布渲染失败" in fallback

    monkeypatch.setattr(dpg, "node", real_node)
    tags["refresh_all"]()
    assert dpg.top_container_stack() is None
    assert canvas_module.get_canvas_editor_id() is not None
    assert canvas_module._LIVE_NODE_TAGS
    assert str(state.last_log) in ("Canvas recovered", "画布已恢复")


def test_stale_pushed_container_stack_is_reset_before_rendering(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    # Simulate a stale stack entry left by an earlier failed ``with`` somewhere.
    dpg.push_container_stack("canvas_container")
    assert dpg.top_container_stack() is not None

    tags["refresh_all"]()

    assert dpg.top_container_stack() is None
    assert canvas_module.get_canvas_editor_id() is not None
    assert canvas_module._LIVE_NODE_TAGS
    assert "Canvas render failed" not in str(state.last_log)


def test_failed_context_menu_build_keeps_container_stack_balanced(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_client(monkeypatch)
    tags["refresh_all"]()
    real_add_menu = dpg.add_menu

    def exploding_add_menu(*args, **kwargs):
        raise RuntimeError("simulated menu-build failure")

    # The graph context menu's nested "Add Node" menu goes through dpg.add_menu; the
    # app's own bars are built at startup, so this poisons only the canvas menu build.
    monkeypatch.setattr(dpg, "add_menu", exploding_add_menu)
    tags["refresh_all"]()  # menu degrades, canvas + stack stay healthy
    assert dpg.top_container_stack() is None
    assert canvas_module.get_canvas_editor_id() is not None
    assert canvas_module._LIVE_NODE_TAGS

    monkeypatch.setattr(dpg, "add_menu", real_add_menu)
    tags["refresh_all"]()
    assert dpg.does_item_exist(CANVAS_MENU)
    assert dpg.top_container_stack() is None
