"""UI interaction bugfix regressions (Tab palette, context menus, link deletion).

Driven through the real studio (``build_ui``) and real DearPyGui items/handlers in a
headless context, matching the existing UI test seams.  No test calls
``render_dearpygui_frame`` (no configured viewport in headless CI).
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import app as app_module
from weasellm.ui import canvas as canvas_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState

BLOCK = "llama_block"
POPUP = "tab_search_popup"
CANVAS_HR = "canvas_ctx_handler_reg"
DIAGRAM_HR = "diagram_ctx_handler_reg"
CANVAS_MENU = "canvas_context_menu"
DIAGRAM_MENU = "diagram_context_menu"
DELETE_LINK_ITEM = "canvas_ctx_delete_link"


@pytest.fixture()
def ui_edit(monkeypatch):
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


def _fire(item, app_data=None) -> None:
    cfg = dpg.get_item_configuration(item)
    callback = cfg.get("callback")
    assert callback is not None, f"item {item!r} has no callback"
    dpg.run_callbacks([(callback, item, app_data, cfg.get("user_data"))])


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


def _toggle_to_overview(state: AppState) -> None:
    """Click the real L0 edit toggle (currently labelled 'Overview')."""
    btn = _find_button(("总览视图", "Overview"))
    assert btn is not None, "L0 edit toggle button not found"
    _fire(btn)
    assert state.l0_edit_mode is False


def _set_viewport(monkeypatch, *, origin=(50.0, 40.0), size=(1000.0, 700.0), mouse=(950.0, 680.0)) -> None:
    monkeypatch.setattr(dpg, "get_viewport_pos", lambda: [float(origin[0]), float(origin[1])])
    monkeypatch.setattr(dpg, "get_viewport_client_width", lambda: float(size[0]))
    monkeypatch.setattr(dpg, "get_viewport_client_height", lambda: float(size[1]))
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [float(mouse[0]), float(mouse[1])])


def _handler_callbacks(reg_tag: str) -> list:
    out = []
    for item in dpg.get_item_children(reg_tag, 1) or []:
        cfg = dpg.get_item_configuration(item)
        cb = cfg.get("callback")
        if cb is not None:
            out.append(cb)
    return out


def _fire_handler(reg_tag: str) -> None:
    callbacks = _handler_callbacks(reg_tag)
    assert callbacks, f"no handler registered under {reg_tag}"
    callbacks[0]()


def _link_for_edge(edge_id: str):
    for link_id, mapped in canvas_module._LIVE_LINK_TO_EDGE.items():
        if mapped == edge_id:
            return link_id
    raise AssertionError(f"no live node-link for edge {edge_id!r}")


def _text_values(root: str) -> list[str]:
    values: list[str] = []
    for item in _walk(root):
        try:
            if "Text" not in (dpg.get_item_type(item) or ""):
                continue
            values.append(str(dpg.get_value(item)))
        except Exception:  # noqa: BLE001 - text item vanished
            continue
    return values


def _assert_inside_viewport(pos, origin, size, popup=(app_module.TAB_SEARCH_WIDTH, app_module.TAB_SEARCH_HEIGHT)) -> None:
    margin = app_module.POPUP_VIEWPORT_MARGIN
    x, y = float(pos[0]), float(pos[1])
    ox, oy = float(origin[0]), float(origin[1])
    w, h = float(size[0]), float(size[1])
    assert x >= ox + margin - 0.5, (pos, origin, size)
    assert y >= oy + margin - 0.5, (pos, origin, size)
    assert x + popup[0] <= ox + w - margin + 0.5, (pos, origin, size)
    assert y + popup[1] <= oy + h - margin + 0.5, (pos, origin, size)


# ---------------------------------------------------------------------------
# Bug 1: Tab palette clamps inside the viewport and Tab repositions it while
#        its own search input is focused
# ---------------------------------------------------------------------------
def test_clamp_popup_position_flips_above_and_clamps_inside_viewport() -> None:
    clamp = app_module._clamp_popup_position
    popup = (300.0, 420.0)
    # Fits under/right of the cursor: untouched.
    assert clamp((100, 100), (0, 0), (1680, 1000), popup) == (100, 100)
    # Near the bottom: flips above the cursor instead of overflowing.
    assert clamp((600, 900), (0, 0), (1680, 1000), popup) == (600, 480)
    # Near the right edge: flips left of the cursor.
    assert clamp((1600, 200), (0, 0), (1680, 1000), popup) == (1300, 200)
    # Bottom-right corner: flips both, still fully visible.
    pos = clamp((1670, 990), (0, 0), (1680, 1000), popup)
    assert pos == (1370, 570)
    _assert_inside_viewport(pos, (0, 0), (1680, 1000))
    # The helper also accepts a non-zero origin (the app itself passes (0, 0):
    # DPG mouse/window positions are client-relative, not OS-screen coordinates).
    pos = clamp((980, 680), (100, 50), (1000, 700), popup)
    assert pos == (680, 260)
    _assert_inside_viewport(pos, (100, 50), (1000, 700))
    # Viewport smaller than popup + margins: stays pinned to the top-left inner corner.
    tiny = clamp((30, 30), (0, 0), (310, 430), popup)
    assert tiny == (8, 8)
    assert tiny[0] >= 0 and tiny[1] >= 0


def test_tab_palette_clamps_and_repositions_on_tab_while_search_is_focused(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    client_origin, size = (0.0, 0.0), (1000.0, 700.0)
    _set_viewport(monkeypatch, origin=(50.0, 40.0), size=size, mouse=(950.0, 680.0))
    # DPG mouse/window positions are client-relative, so the client rect origin is 0,0
    # even though the OS window sits at (50,40).
    assert app_module._viewport_client_rect() == (0.0, 0.0, 1000.0, 700.0)

    tags["tab_search"]()
    assert dpg.does_item_exist(POPUP)
    pos = tuple(dpg.get_item_pos(POPUP))
    # Raw mouse was (950,680): x flipped left, y flipped above; fully inside the client.
    assert pos == (650, 260), pos
    _assert_inside_viewport(pos, client_origin, size)

    # Headless DPG does not persist focus across the callback; emulate the real
    # focused search field so the second Tab really goes through the palette guard.
    monkeypatch.setattr(dpg, "get_focused_item", lambda: "tab_search_input")
    assert tags["text_editing"]() is True, "palette input should count as text editing"
    # Simulate a stray tab landing in the old query before the next Tab press.
    dpg.set_value("tab_search_input", "\t")

    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [300.0, 700.0])
    tags["tab_search"]()  # must reposition at the new cursor position, not early-return

    assert dpg.does_item_exist(POPUP)
    pos2 = tuple(dpg.get_item_pos(POPUP))
    # Client height is 700: y=700 would overflow -> flips above (280), clamps to 272.
    expected = app_module._clamp_popup_position((300, 700), client_origin, size, (300, 420))
    assert expected == (300, 272)
    assert pos2 == expected, (pos2, expected)
    assert pos2[0] >= client_origin[0] + 8 and pos2[0] + 300 <= client_origin[0] + 1000 - 8
    assert pos2[1] >= client_origin[1] + 8 and pos2[1] + 420 <= client_origin[1] + 700 - 8
    # The reused query is clean: no stray tab character survives.
    assert dpg.get_value("tab_search_input") == ""
    assert dpg.get_item_children("tab_search_list", 1), "palette rows were not rebuilt"


def test_tab_palette_strips_stray_tab_from_typed_query(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_viewport(monkeypatch)
    tags["tab_search"]()
    assert dpg.does_item_exist(POPUP)
    dpg.set_value("tab_search_input", "R\tMSNorm")
    dpg.get_item_configuration("tab_search_input")["callback"]()
    assert dpg.get_value("tab_search_input") == "RMSNorm"
    labels = {
        str(dpg.get_item_configuration(item).get("label") or "")
        for item in _walk("tab_search_list")
        if dpg.get_item_type(item) == "mvAppItemType::mvButton"
    }
    assert "RMSNorm" in labels


def test_tab_palette_still_keeps_keyboard_for_other_text_inputs(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_viewport(monkeypatch)
    dpg.add_input_text(tag="probe_tab_input", parent="main_window")
    monkeypatch.setattr(dpg, "get_focused_item", lambda: "probe_tab_input")
    assert tags["text_editing"]() is True
    tags["tab_search"]()
    assert not dpg.does_item_exist(POPUP), "Tab must not open the palette while another field is focused"


# ---------------------------------------------------------------------------
# Bug 2: palette closes when the active view leaves editable graph mode
# ---------------------------------------------------------------------------
def test_tab_palette_closes_when_toggle_button_switches_to_overview(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_viewport(monkeypatch)
    tags["tab_search"]()
    assert dpg.does_item_exist(POPUP)

    _toggle_to_overview(state)
    assert tags["view_kind"]() == "diagram"
    assert not dpg.does_item_exist(POPUP), "palette floated over the L0 overview"
    # The overview's context menu is the only one live after the switch.
    assert dpg.does_item_exist(DIAGRAM_HR) and dpg.does_item_exist(DIAGRAM_MENU)
    assert not dpg.does_item_exist(CANVAS_HR) and not dpg.does_item_exist(CANVAS_MENU)
    assert len(dpg.get_item_children(DIAGRAM_HR, 1) or []) == 1


def test_tab_palette_closes_when_diving_from_graph_to_module_view(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    _set_viewport(monkeypatch)
    state.dive_into("L1", BLOCK)
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"
    tags["tab_search"]()
    assert dpg.does_item_exist(POPUP)

    state.dive_into("L2", "attn")
    tags["refresh_all"]()
    assert tags["view_kind"]() == "module"
    assert not dpg.does_item_exist(POPUP), "palette stayed open in the L2 module view"
    assert dpg.does_item_exist(DIAGRAM_HR) and dpg.does_item_exist(DIAGRAM_MENU)
    assert not dpg.does_item_exist(CANVAS_HR) and not dpg.does_item_exist(CANVAS_MENU)


# ---------------------------------------------------------------------------
# Bug 3: exactly one right-click context menu per view kind, guarded handlers
# ---------------------------------------------------------------------------
def test_graph_views_only_expose_canvas_context_menu(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [220.0, 180.0])

    def _assert_graph_surface() -> None:
        assert tags["view_kind"]() == "graph"
        assert dpg.does_item_exist(CANVAS_HR), "canvas context handler missing in graph view"
        assert dpg.does_item_exist(CANVAS_MENU), "canvas context menu missing in graph view"
        assert not dpg.does_item_exist(DIAGRAM_HR), "stale diagram handler in graph view"
        assert not dpg.does_item_exist(DIAGRAM_MENU), "stale diagram menu in graph view"
        assert len(dpg.get_item_children(CANVAS_HR, 1) or []) == 1
        _fire_handler(CANVAS_HR)
        assert dpg.get_item_configuration(CANVAS_MENU).get("show") is True
        assert not dpg.does_item_exist(DIAGRAM_MENU)

    # L0 graph edit
    tags["refresh_all"]()
    _assert_graph_surface()
    # L1 subgraph graph
    state.dive_into("L1", BLOCK)
    tags["refresh_all"]()
    _assert_graph_surface()
    # L3 preview graph
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    tags["refresh_all"]()
    _assert_graph_surface()


def test_overview_and_module_views_only_expose_diagram_context_menu(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [220.0, 180.0])

    def _assert_diagram_surface(expected_kind: str) -> None:
        assert tags["view_kind"]() == expected_kind
        assert dpg.does_item_exist(DIAGRAM_HR), f"diagram handler missing in {expected_kind}"
        assert dpg.does_item_exist(DIAGRAM_MENU), f"diagram menu missing in {expected_kind}"
        assert not dpg.does_item_exist(CANVAS_HR), f"stale canvas handler in {expected_kind}"
        assert not dpg.does_item_exist(CANVAS_MENU), f"stale canvas menu in {expected_kind}"
        assert len(dpg.get_item_children(DIAGRAM_HR, 1) or []) == 1
        _fire_handler(DIAGRAM_HR)
        assert dpg.get_item_configuration(DIAGRAM_MENU).get("show") is True
        assert not dpg.does_item_exist(CANVAS_MENU)

    # L0 overview
    _toggle_to_overview(state)
    tags["refresh_all"]()
    _assert_diagram_surface("diagram")

    # L2 module view: back to edit, graph L1, then L2.
    tags["toggle_l0_edit"]()
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"
    state.dive_into("L1", BLOCK)
    tags["refresh_all"]()
    state.dive_into("L2", "attn")
    tags["refresh_all"]()
    _assert_diagram_surface("module")


def test_stale_context_menu_handlers_are_guarded_and_do_not_duplicate(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [220.0, 180.0])
    tags["refresh_all"]()
    stale_canvas = _handler_callbacks(CANVAS_HR)
    assert len(stale_canvas) == 1

    # Switch to overview: the old canvas handler is removed and its captured
    # callback must not open anything if it were somehow fired.
    _toggle_to_overview(state)
    tags["refresh_all"]()
    assert not dpg.does_item_exist(CANVAS_HR)
    assert not dpg.does_item_exist(CANVAS_MENU)
    stale_canvas[0]()
    assert not dpg.does_item_exist(CANVAS_MENU)
    assert not dpg.does_item_exist(DIAGRAM_MENU) or \
        dpg.get_item_configuration(DIAGRAM_MENU).get("show") is False

    stale_diagram = _handler_callbacks(DIAGRAM_HR)
    assert len(stale_diagram) == 1

    # Back to graph edit: diagram handler is gone and its stale callback is guarded.
    tags["toggle_l0_edit"]()
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"
    assert not dpg.does_item_exist(DIAGRAM_HR)
    assert not dpg.does_item_exist(DIAGRAM_MENU)
    stale_diagram[0]()
    assert not dpg.does_item_exist(DIAGRAM_MENU)
    assert dpg.get_item_configuration(CANVAS_MENU).get("show") is False

    # Repeated switching must never pile up handler registrations.
    for _ in range(4):
        tags["toggle_l0_edit"]()
        tags["refresh_all"]()
        if tags["view_kind"]() == "diagram":
            assert len(dpg.get_item_children(DIAGRAM_HR, 1) or []) == 1
            assert not dpg.does_item_exist(CANVAS_HR)
        else:
            assert len(dpg.get_item_children(CANVAS_HR, 1) or []) == 1
            assert not dpg.does_item_exist(DIAGRAM_HR)
            assert not dpg.does_item_exist(DIAGRAM_MENU)


# ---------------------------------------------------------------------------
# Bug 4: selected links can be deleted via Delete / context menu / Ctrl+Click
# ---------------------------------------------------------------------------
def test_selected_link_dpg_shapes_map_to_blueprint_edges(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    edge_id, link_id = next(iter(canvas_module._LIVE_LINK_TO_EDGE.items()))[::-1]
    for raw in ([link_id], [[link_id]], [str(link_id)]):
        monkeypatch.setattr(dpg, "get_selected_links", lambda editor, raw=raw: raw)
        assert canvas_module.get_selected_link_edge_ids() == [edge_id]


def test_delete_key_deletes_only_a_selected_link_without_node_refusal(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"
    edge_id = next(iter(canvas_module._LIVE_LINK_TAGS))
    link_id = _link_for_edge(edge_id)
    nodes_before = {n.id for n in state.blueprint.graph.nodes}
    edges_before = {e.id for e in state.blueprint.graph.edges}
    depth_before = tags["history_depth"]()

    monkeypatch.setattr(dpg, "get_selected_links", lambda editor: [[link_id]])
    monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: [])

    assert tags["hotkey"]("delete") is True
    edges_after = {e.id for e in state.blueprint.graph.edges}
    assert edge_id not in edges_after
    assert edges_after == edges_before - {edge_id}
    assert {n.id for n in state.blueprint.graph.nodes} == nodes_before
    assert tags["history_depth"]() == depth_before + 1
    log = str(dpg.get_value("log_text"))
    assert "没有选中节点" not in log and "Nothing is selected" not in log, log
    assert "连线" in log or "Unlinked" in log or "link" in log, log

    # A refresh rebuilds the canvas cleanly (no exception / stale link), even though
    # removing an arbitrary graph edge may legitimately leave graph-lint diagnostics.
    tags["refresh_all"]()
    assert dpg.does_item_exist("canvas_container")
    assert edge_id not in canvas_module._LIVE_LINK_TAGS
    assert edge_id not in canvas_module._LIVE_LINK_TO_EDGE.values()


def test_delete_key_handles_selected_nodes_and_links_together(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    tags["refresh_all"]()
    edge_id, link_id = next(iter(canvas_module._LIVE_LINK_TO_EDGE.items()))[::-1]
    # Pick a node that is not an endpoint of the selected edge, so removing the
    # link cannot be attributed to node deletion.
    edge = next(e for e in state.blueprint.graph.edges if e.id == edge_id)
    endpoints = {edge.source.split(":")[0], edge.target.split(":")[0]}
    node_id = next(n.id for n in state.blueprint.graph.nodes if n.id not in endpoints)
    monkeypatch.setattr(dpg, "get_selected_links", lambda editor: [link_id])
    monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: [node_id])

    tags["delete_selected"]()
    remaining_nodes = {n.id for n in state.blueprint.graph.nodes}
    remaining_edges = {e.id for e in state.blueprint.graph.edges}
    assert node_id not in remaining_nodes
    assert edge_id not in remaining_edges
    assert remaining_nodes, "unexpectedly deleted every node"
    tags["refresh_all"]()
    assert dpg.does_item_exist("canvas_container")
    assert edge_id not in canvas_module._LIVE_LINK_TO_EDGE.values()


def test_ctrl_click_delink_callback_still_deletes_the_edge(ui_edit) -> None:
    state, tags = ui_edit
    tags["refresh_all"]()
    editor = canvas_module.get_canvas_editor_id()
    assert editor is not None
    delink = dpg.get_item_configuration(editor).get("delink_callback")
    assert delink is not None, "node editor lost its Ctrl+Click delink callback"
    edge_id, link_id = next(iter(canvas_module._LIVE_LINK_TO_EDGE.items()))[::-1]
    delink(editor, link_id)
    assert edge_id not in {e.id for e in state.blueprint.graph.edges}
    assert link_id not in canvas_module._LIVE_LINK_TO_EDGE
    assert str(edge_id) not in canvas_module._LIVE_LINK_TAGS
    log = str(dpg.get_value("log_text"))
    assert "Unlinked edge" in log or "连线" in log, log
    tags["refresh_all"]()
    assert dpg.does_item_exist("canvas_container")
    assert edge_id not in canvas_module._LIVE_LINK_TAGS


def test_right_click_on_link_menu_item_is_enabled_and_deletes_edge(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    tags["refresh_all"]()
    origin = canvas_module.get_canvas_origin()
    placement = canvas_module.get_canvas_placement()
    assert origin is not None and placement is not None
    segments = canvas_module.wire_segments(state.blueprint, "root")
    edge_id, _src, _dst, start, end = segments[0]
    mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    cx, cy = placement.place(mid)
    cursor = (origin[0] + cx, origin[1] + cy)
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [cursor[0], cursor[1]])
    monkeypatch.setattr(dpg, "get_selected_links", lambda editor: [])
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: False)
    nodes_before = {n.id for n in state.blueprint.graph.nodes}

    _fire_handler(CANVAS_HR)
    assert dpg.get_item_configuration(CANVAS_MENU).get("show") is True
    item_cfg = dpg.get_item_configuration(DELETE_LINK_ITEM)
    label = str(item_cfg.get("label") or "")
    assert "删除连线" in label or "Delete link" in label, label
    assert item_cfg.get("enabled") is True, "link under cursor did not enable Delete link"
    assert canvas_module._LIVE_CTX_LINK_EDGE == edge_id

    _fire(DELETE_LINK_ITEM)
    assert edge_id not in {e.id for e in state.blueprint.graph.edges}
    assert {n.id for n in state.blueprint.graph.nodes} == nodes_before
    assert dpg.get_item_configuration(CANVAS_MENU).get("show") is False
    log = str(dpg.get_value("log_text"))
    assert "Unlinked edge" in log or "连线" in log, log
    tags["refresh_all"]()
    assert edge_id not in canvas_module._LIVE_LINK_TAGS


def test_right_click_link_item_is_enabled_from_selected_link_and_disabled_without_target(ui_edit, monkeypatch) -> None:
    state, tags = ui_edit
    tags["refresh_all"]()
    edge_id, link_id = next(iter(canvas_module._LIVE_LINK_TO_EDGE.items()))[::-1]
    # Cursor nowhere near a wire; the selected link alone enables the item.
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [220.0, 180.0])
    monkeypatch.setattr(canvas_module, "edges_near_point", lambda *args, **kwargs: [])
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: False)
    monkeypatch.setattr(dpg, "get_selected_links", lambda editor: [[link_id]])
    _fire_handler(CANVAS_HR)
    assert dpg.get_item_configuration(DELETE_LINK_ITEM).get("enabled") is True
    assert canvas_module._LIVE_CTX_LINK_EDGE == edge_id

    # Nothing hovered / selected / near: the menu opens but Delete link is disabled.
    monkeypatch.setattr(dpg, "get_selected_links", lambda editor: [])
    _fire_handler(CANVAS_HR)
    assert dpg.get_item_configuration(DELETE_LINK_ITEM).get("enabled") is False
    assert canvas_module._LIVE_CTX_LINK_EDGE is None
    edges_before = {e.id for e in state.blueprint.graph.edges}
    _fire(DELETE_LINK_ITEM)  # disabled item callback must be a safe no-op
    assert {e.id for e in state.blueprint.graph.edges} == edges_before


def test_canvas_hint_bar_mentions_link_deletion(ui_edit) -> None:
    state, tags = ui_edit
    tags["refresh_all"]()
    texts = "\n".join(_text_values("canvas_container"))
    assert "Ctrl+Click" in texts
    assert "连线" in texts or "link" in texts.lower()
    assert "Delete" in texts or "Del" in texts


# ---------------------------------------------------------------------------
# Bug 5: loop-back arrowhead points INTO the Repeat (DPG head-at-p1 convention)
# ---------------------------------------------------------------------------
def test_loop_feedback_arrow_head_is_at_the_repeat_edge() -> None:
    from weasellm.ui import diagram

    geom = diagram._loop_feedback_arrow_geometry(
        (390.0, 300.0, 150.0, 58.0), (210.0, 70.0, 360.0, 90.0), 854.0, 1.0
    )
    head, tail = geom["arrow"]
    # DPG draw_arrow(p1, p2) draws the arrowhead at p1: the head must sit on the
    # start node's right edge (left of the channel tail) so Loop -> Repeat points in.
    assert head == pytest.approx((210.0 + 360.0 + 2.0, 70.0 + 45.0))
    assert tail == pytest.approx((geom["channel_x"], 70.0 + 45.0))
    assert head[0] < tail[0]
    # Segments still start at the Loop's right point and end at the Repeat's centre row.
    seg1, seg2 = geom["segments"]
    assert seg1[0] == pytest.approx((390.0 + 150.0, 300.0 + 29.0))
    assert seg2[1] == pytest.approx((geom["channel_x"], 70.0 + 45.0))
