"""Regression tests for canvas input routing (wheel zoom, double-click dive, pan, fit).

The bug these pin down: ``_mouse_over_canvas`` only asked whether the
``canvas_container`` *child window* was hovered.  DearPyGui reports that parent as "not
hovered" while the cursor is over a child of it (the node editor, a node, or the L0/L2
drawlist), so wheel zoom and the global double-click handler were disabled precisely
where the user pointed them.  The drawlist (diagram) and node-editor views are both
covered here, together with the original isolation intent: the wheel over the right
panels, the floating system log and the file browser must never zoom the graph.

Most tests drive the real registered callbacks with a simulated viewport-local mouse
position and hover state; tests that need real widget rectangles (dialog/log geometry,
node hit testing) use a real DearPyGui viewport and skip when no GL context exists.
"""

from __future__ import annotations

import contextlib

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import canvas as canvas_module
from weasellm.ui import diagram as diagram_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState

VIEWPORT = (1680, 1000)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def ui():
    """Headless studio (no viewport): enough for the guard + callback plumbing."""
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


@pytest.fixture()
def viewport_ui(gui_available):
    """A real viewport + the real studio (needed for widget rectangles)."""
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    try:
        dpg.create_context()
    except Exception as exc:  # noqa: BLE001 - no GL/X context after all
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui context: {exc}")
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(title="WeaselLM canvas input", width=VIEWPORT[0], height=VIEWPORT[1])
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


def _mouse_at(monkeypatch, xy) -> None:
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: tuple(map(float, xy)))


def _node_rect(node_id: str) -> tuple[float, float, float, float]:
    node_tag = canvas_module._LIVE_NODE_TAGS[node_id][0]
    state = dpg.get_item_state(node_tag)
    rmin, rsize = state["rect_min"], state["rect_size"]
    return float(rmin[0]), float(rmin[1]), float(rsize[0]), float(rsize[1])


def _node_center(node_id: str) -> tuple[float, float]:
    x, y, w, h = _node_rect(node_id)
    return x + w / 2.0, y + h / 2.0


def _hit_rect(key: str) -> tuple[float, float, float, float, str | None]:
    return next(
        rect for rect in diagram_module.get_last_diagram_hit_rects() if rect[4] == key
    )


# ---------------------------------------------------------------------------
# Wheel zoom: canvas children count as the canvas, panels/log/dialog do not
# ---------------------------------------------------------------------------
def test_wheel_zooms_the_l0_drawlist_even_when_only_the_drawlist_is_hovered(
    ui, monkeypatch
) -> None:
    state, tags = ui
    tags["refresh_all"]()
    drawlist_tag = diagram_module.get_last_drawlist_tag()
    assert drawlist_tag is not None

    # DearPyGui's real answer in this situation: parent false, drawlist true.
    monkeypatch.setattr(
        dpg, "is_item_hovered", lambda item: str(item) == str(drawlist_tag)
    )
    _mouse_at(monkeypatch, (400.0, 300.0))
    assert tags["mouse_over_canvas"]() is True

    before = state.graph_zoom
    tags["on_mouse_wheel"](None, 1.0)
    assert state.graph_zoom > before, (before, state.graph_zoom)


def test_wheel_zooms_the_node_editor_even_when_only_the_editor_is_hovered(
    ui, monkeypatch
) -> None:
    state, tags = ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    editor_tag = canvas_module.get_canvas_editor_id()
    assert editor_tag is not None

    monkeypatch.setattr(
        dpg, "is_item_hovered", lambda item: str(item) == str(editor_tag)
    )
    _mouse_at(monkeypatch, (400.0, 300.0))
    assert tags["mouse_over_canvas"]() is True

    before = state.graph_zoom
    tags["on_mouse_wheel"](None, 1.0)
    assert state.graph_zoom > before, (before, state.graph_zoom)


def test_wheel_zooms_the_l2_legacy_drawlist(ui, monkeypatch) -> None:
    state, tags = ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    state.dive_into("L2", "attn")
    tags["refresh_all"]()
    drawlist_tag = diagram_module.get_last_drawlist_tag()
    assert drawlist_tag is not None

    monkeypatch.setattr(
        dpg, "is_item_hovered", lambda item: str(item) == str(drawlist_tag)
    )
    _mouse_at(monkeypatch, (360.0, 260.0))
    before = state.graph_zoom
    tags["on_mouse_wheel"](None, 1.0)
    assert state.graph_zoom > before


def test_wheel_over_the_right_panel_does_not_zoom(ui, monkeypatch) -> None:
    state, tags = ui
    tags["refresh_all"]()
    # A realistic right-panel column: 1680 px viewport, 419 px panel.
    original_rect_size = dpg.get_item_rect_size
    monkeypatch.setattr(dpg, "get_viewport_client_width", lambda: 1680.0)
    monkeypatch.setattr(
        dpg,
        "get_item_rect_size",
        lambda tag: (419.0, 918.0) if str(tag) == "right_panel" else original_rect_size(tag),
    )
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: False)
    _mouse_at(monkeypatch, (1500.0, 500.0))
    assert tags["mouse_over_canvas"]() is False

    before = state.graph_zoom
    tags["on_mouse_wheel"](None, 1.0)
    assert state.graph_zoom == before


# ---------------------------------------------------------------------------
# Double-click dive: every level, more than one container
# ---------------------------------------------------------------------------
def test_double_click_repeat_layers_dives_l0_to_l1(viewport_ui, monkeypatch) -> None:
    state, tags = viewport_ui
    state.load_preset("llama")
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    _frames(tags, 3)

    mouse = _node_center("layers")
    _mouse_at(monkeypatch, mouse)
    editor_tag = canvas_module.get_canvas_editor_id()
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: str(item) == str(editor_tag))

    # First click: select (in the real UI the node editor selects the node itself).
    tags["on_mouse_click"](None, 0)
    assert state.nav_stack == [("L0", "模型总览")]
    canvas_module.set_logical_selection(["layers"], "root")
    # Second click on the same already-selected node dives into llama_block.
    tags["on_mouse_click"](None, 0)

    assert state.nav_stack[-1] == ("L1", "llama_block"), state.nav_stack
    assert state.active_graph == "llama_block"


@pytest.mark.parametrize("target", ["attn", "ffn"])
def test_double_click_each_l1_container_dives_to_l2(
    viewport_ui, monkeypatch, target
) -> None:
    state, tags = viewport_ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    _frames(tags, 3)

    mouse = _node_center(target)
    _mouse_at(monkeypatch, mouse)
    editor_tag = canvas_module.get_canvas_editor_id()
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: str(item) == str(editor_tag))

    tags["on_mouse_click"](None, 0)
    canvas_module.set_logical_selection([target], "llama_block")
    tags["on_mouse_click"](None, 0)

    assert state.nav_stack[-1] == ("L2", target), state.nav_stack
    assert state.active_graph == f"L2:{target}"


def test_double_click_l2_card_dives_to_l3_through_the_bound_handler(
    viewport_ui, monkeypatch
) -> None:
    state, tags = viewport_ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    state.dive_into("L2", "attn")
    tags["refresh_all"]()
    _frames(tags, 3)

    card_key = next(
        key
        for *_, key in diagram_module.get_last_diagram_hit_rects()
        if key and key.startswith("L2:attn:card:")
    )
    handler = diagram_module.get_last_diagram_click_handler()
    assert handler is not None

    hit = _hit_rect(card_key)
    x1, y1, x2, y2, _ = hit
    drawlist_tag = diagram_module.get_last_drawlist_tag()
    rmin = dpg.get_item_rect_min(drawlist_tag)
    _mouse_at(
        monkeypatch,
        (float(rmin[0]) + (x1 + x2) / 2.0, float(rmin[1]) + (y1 + y2) / 2.0),
    )

    dpg.run_callbacks([(handler, drawlist_tag, 0, None)])  # first click selects
    assert state.diagram_selected == card_key
    assert state.nav_stack[-1] == ("L2", "attn")

    tags["refresh_all"]()
    _frames(tags, 2)
    # The rebuild rebinds a fresh handler; route the second click through it too.
    handler = diagram_module.get_last_diagram_click_handler()
    assert handler is not None
    drawlist_tag = diagram_module.get_last_drawlist_tag()
    rmin = dpg.get_item_rect_min(drawlist_tag)
    x1, y1, x2, y2, _ = _hit_rect(card_key)
    _mouse_at(
        monkeypatch,
        (float(rmin[0]) + (x1 + x2) / 2.0, float(rmin[1]) + (y1 + y2) / 2.0),
    )
    dpg.run_callbacks([(handler, drawlist_tag, 0, None)])

    assert state.nav_stack[-1][0] == "L3", state.nav_stack
    assert state.active_graph.startswith("L3:")


def test_u_key_goes_back_up(viewport_ui, monkeypatch) -> None:
    state, tags = viewport_ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    _frames(tags, 3)
    assert state.active_graph == "llama_block"

    # Find the *registered* U key handler and dispatch it like DearPyGui does.
    u_handler = None
    for item in dpg.get_all_items():
        if dpg.get_item_type(item) != "mvAppItemType::mvKeyPressHandler":
            continue
        cfg = dpg.get_item_configuration(item)
        if cfg.get("key") == dpg.mvKey_U:
            u_handler = cfg.get("callback")
            break
    assert u_handler is not None, "U is not bound to a key handler"
    dpg.run_callbacks([(u_handler, None, None, None)])
    _frames(tags, 1)

    assert state.nav_stack == [("L0", "模型总览")], state.nav_stack
    assert state.active_graph == "diagram"


# ---------------------------------------------------------------------------
# Pan / Fit keep working through the same guard
# ---------------------------------------------------------------------------
def test_alt_middle_drag_pans_the_node_editor(ui, monkeypatch) -> None:
    state, tags = ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    editor_tag = canvas_module.get_canvas_editor_id()
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: str(item) == str(editor_tag))
    monkeypatch.setattr(dpg, "is_key_down", lambda key: True)  # Alt is down
    _mouse_at(monkeypatch, (400.0, 300.0))

    before = (state.graph_zoom, state.pan_x, state.pan_y)
    tags["zoom_state"]["pan_drag"] = (0.0, 0.0)
    tags["on_middle_drag"](None, [1, 24.0, -16.0])
    assert (state.pan_x, state.pan_y) != (before[1], before[2])
    assert state.graph_zoom == before[0]


def test_fit_all_hotkey_still_runs_over_the_canvas(viewport_ui, monkeypatch) -> None:
    state, tags = viewport_ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    _frames(tags, 3)
    editor_tag = canvas_module.get_canvas_editor_id()
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: str(item) == str(editor_tag))
    _mouse_at(monkeypatch, (400.0, 300.0))

    state.graph_zoom = 3.0  # deliberately off-screen
    tags["viewport_hotkey"]("fit")
    _frames(tags, 1)
    assert state.graph_zoom != 3.0


# ---------------------------------------------------------------------------
# Isolation: the floating log and the file browser keep the wheel for themselves
# ---------------------------------------------------------------------------
def test_wheel_over_the_system_log_does_not_zoom(viewport_ui, monkeypatch) -> None:
    state, tags = viewport_ui
    # Show the log window exactly like the Log button does.
    assert dpg.does_item_exist("btn_log")
    dpg.run_callbacks(
        [(dpg.get_item_configuration("btn_log").get("callback"), "btn_log", None, None)]
    )
    _frames(tags, 2)
    assert dpg.get_item_configuration("log_window").get("show") is True

    log_state = dpg.get_item_state("log_window")
    rmin = log_state["pos"]
    size = log_state["rect_size"]
    _mouse_at(monkeypatch, (rmin[0] + size[0] / 2.0, rmin[1] + size[1] / 2.0))
    # A top-level window over a child widget: its own hover flag can be false.
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: False)
    assert tags["mouse_over_canvas"]() is False

    before = state.graph_zoom
    tags["on_mouse_wheel"](None, 1.0)
    assert state.graph_zoom == before


def test_wheel_over_the_file_browser_does_not_zoom(viewport_ui, monkeypatch) -> None:
    state, tags = viewport_ui
    browser = tags["open_browser"]("save")
    _frames(tags, 4)
    browser_tag = browser.window_tag
    assert dpg.does_item_exist(browser_tag)

    browser_state = dpg.get_item_state(browser_tag)
    rmin = browser_state["pos"]
    size = browser_state["rect_size"]
    _mouse_at(monkeypatch, (rmin[0] + size[0] / 2.0, rmin[1] + size[1] / 2.0))
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: False)
    assert tags["mouse_over_canvas"]() is False

    before = state.graph_zoom
    tags["on_mouse_wheel"](None, 1.0)
    assert state.graph_zoom == before
