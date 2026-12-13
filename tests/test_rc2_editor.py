"""RC2 Phase C - node editing experience.

These tests drive the real studio (``build_ui(state)``) through the same seam the
repository already uses: real DearPyGui widgets / callbacks dispatched with
``dpg.run_callbacks``, and the node-selection seam
(``monkeypatch.setattr(app_module, "get_selected_node_ids", ...)``) because
DearPyGui 2.3.1 has no ``set_selected_nodes``.

Covered contracts:

1. creation at the cursor, grid snapped (off-canvas -> canvas centre);
2. copy / paste / duplicate / select-all / delete, independent parameters by
   default and an *explicit* shared-weight paste;
3. insert on a wire, validated by the real shape inference (success + refusals);
4. view quirks: F/A idempotent, Fit All includes every node, auto-layout only on
   request, zero overlap for the four official presets;
5. undo/redo across L0 / L1 / L3, one history entry per user action, positions
   restored, level switches keep history;
6. refused operations produce an actionable log message, never a traceback.

No test calls ``render_dearpygui_frame``: there is no configured viewport here and
DearPyGui aborts the process in that case.
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.schema import NodeDef
from weasellm.ui import app as app_module
from weasellm.ui import canvas as canvas_module
from weasellm.ui.app import build_ui
from weasellm.ui.i18n import t
from weasellm.ui.state import AppState
from weasellm.ui.viewport import CanvasPlacement, node_rects

BUTTON = "mvAppItemType::mvButton"
MENU_ITEM = "mvAppItemType::mvMenuItem"

GRID = canvas_module.NODE_GRID
BLOCK = "llama_block"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def ui():
    """A real (headless) studio UI plus its state."""
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


def _cfg(item) -> dict:
    try:
        return dpg.get_item_configuration(item) or {}
    except Exception:  # noqa: BLE001 - item gone mid-walk
        return {}


def _kind(item) -> str:
    try:
        return dpg.get_item_type(item) or ""
    except Exception:  # noqa: BLE001
        return ""


def _walk(root):
    yield root
    for kids in (dpg.get_item_children(root) or {}).values():
        for kid in kids or []:
            yield from _walk(kid)


def _find(parent, label: str, kinds: tuple[str, ...] | None = None):
    for item in _walk(parent):
        if item == parent:
            continue
        if kinds is not None and _kind(item) not in kinds:
            continue
        if str(_cfg(item).get("label") or "") == label:
            return item
    return None


def _fire(item, app_data=None) -> None:
    cfg = _cfg(item)
    cb = cfg.get("callback")
    assert cb is not None, f"item {item!r} has no callback"
    dpg.run_callbacks([(cb, item, app_data, cfg.get("user_data"))])


def _go_l1(state: AppState, tags: dict) -> None:
    state.dive_into("L1", BLOCK)
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"


def _go_l3_preview(state: AppState, tags: dict) -> None:
    _go_l1(state, tags)
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"
    assert tags["preview_identity"]() is not None


def _nodes(state: AppState, key: str = BLOCK) -> list[NodeDef]:
    if key == "root":
        return list(state.blueprint.graph.nodes)
    if key.startswith("L3:"):
        graph = state.active_l3_graph()
        return list(graph.nodes) if graph is not None else []
    return list(state.blueprint.subgraphs[key].nodes)


def _edges(state: AppState, key: str = BLOCK):
    if key == "root":
        return list(state.blueprint.graph.edges)
    if key.startswith("L3:"):
        graph = state.active_l3_graph()
        return list(graph.edges) if graph is not None else []
    return list(state.blueprint.subgraphs[key].edges)


def _by_id(state: AppState, node_id: str, key: str = BLOCK) -> NodeDef:
    return next(n for n in _nodes(state, key) if n.id == node_id)


def _expected_creation(anchor: tuple[float, float], node_type: str) -> tuple[float, float]:
    offset_x, offset_y = canvas_module.creation_offset(node_type)
    return canvas_module.snap_to_grid((anchor[0] - offset_x, anchor[1] - offset_y))


def _cursor_at(monkeypatch, x: float, y: float) -> None:
    """Make every canvas/clipboard path see the cursor at a window-space point."""
    monkeypatch.setattr(
        dpg, "get_mouse_pos", lambda local=False: [float(x), float(y)]  # noqa: ARG005
    )


def _cursor_on_canvas(monkeypatch, tags: dict, canvas_x: float = 420.0, canvas_y: float = 300.0):
    """Put the cursor at a visible canvas point; return the graph point under it."""
    origin = canvas_module.get_canvas_origin()
    assert origin is not None
    _cursor_at(monkeypatch, origin[0] + canvas_x, origin[1] + canvas_y)
    placement = canvas_module.get_canvas_placement()
    assert placement is not None
    return placement.unplace((canvas_x, canvas_y))


def _move_node_widget(state: AppState, node_id: str, graph_point: tuple[float, float], key: str = BLOCK) -> None:
    """Drag a node widget so its centre lands on ``graph_point`` (graph space)."""
    tag = canvas_module._LIVE_NODE_TAGS[node_id][0]
    placement = canvas_module.get_canvas_placement()
    assert placement is not None
    rect = canvas_module.node_graph_rects(state.view_blueprint(), key)[node_id]
    canvas_x, canvas_y = placement.place(
        (graph_point[0] - rect.w / 2.0, graph_point[1] - rect.h / 2.0)
    )
    dpg.set_item_pos(tag, [float(canvas_x), float(canvas_y)])


def _wire_midpoint(state: AppState, key: str, source: str, target: str) -> tuple[float, float]:
    for _edge_id, src, dst, start, end in canvas_module.wire_segments(state.view_blueprint(), key):
        if src == source and dst == target:
            return ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    raise AssertionError(f"no wire {source} -> {target} in {key}")


def _log_has(*needles: str) -> bool:
    text = str(dpg.get_value("log_text"))
    return all(needle in text for needle in needles)


def _selection(monkeypatch, node_ids: list[str]) -> None:
    monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: list(node_ids))


def _keys(monkeypatch, *, ctrl: bool = False, shift: bool = False) -> None:
    pressed: set[int] = set()
    if ctrl:
        pressed |= {dpg.mvKey_LControl, dpg.mvKey_RControl}
    if shift:
        pressed |= {dpg.mvKey_LShift, dpg.mvKey_RShift}
    monkeypatch.setattr(app_module.dpg, "is_key_down", lambda key: key in pressed)


# ---------------------------------------------------------------------------
# 1. Create at the mouse position
# ---------------------------------------------------------------------------
def test_new_node_is_created_at_the_cursor_and_snapped_to_the_grid(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    before = {n.id for n in _nodes(state)}

    anchor = _cursor_on_canvas(monkeypatch, tags, 420.0, 300.0)
    item = _find("add_node_menu", "SwiGLU", kinds=(MENU_ITEM,))
    assert item is not None
    _fire(item)
    tags["refresh_all"]()

    added = [n for n in _nodes(state) if n.id not in before]
    assert len(added) == 1
    node = added[0]
    assert node.type == "SwiGLU"
    expected = _expected_creation(anchor, "SwiGLU")
    assert node.position == expected, (node.position, expected, anchor)
    # On the grid, and the node body is centred on the click (not in a corner).
    assert node.position[0] % GRID == 0 and node.position[1] % GRID == 0
    offset_x, offset_y = canvas_module.creation_offset("SwiGLU")
    centre = (node.position[0] + offset_x, node.position[1] + offset_y)
    assert abs(centre[0] - anchor[0]) <= GRID and abs(centre[1] - anchor[1]) <= GRID

    # A second add at a different cursor point lands somewhere else (not a fixed default).
    anchor2 = _cursor_on_canvas(monkeypatch, tags, 700.0, 120.0)
    _fire(_find("add_node_menu", "RMSNorm", kinds=(MENU_ITEM,)))
    tags["refresh_all"]()
    added2 = [n for n in _nodes(state) if n.id not in before and n.id != node.id]
    assert added2 and added2[0].position == _expected_creation(anchor2, "RMSNorm")
    assert added2[0].position != node.position


def test_new_node_off_canvas_uses_the_canvas_centre(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    # Calibrate the canvas origin so the (0, 0) cursor is far outside it.
    monkeypatch.setattr(canvas_module, "get_canvas_origin", lambda: (900.0, 700.0))
    _cursor_at(monkeypatch, 0.0, 0.0)
    centre = canvas_module.canvas_center_graph_position()
    assert centre is not None

    before = {n.id for n in _nodes(state)}
    _fire(_find("add_node_menu", "SwiGLU", kinds=(MENU_ITEM,)))
    tags["refresh_all"]()
    added = [n for n in _nodes(state) if n.id not in before]
    assert len(added) == 1
    assert added[0].position == _expected_creation(centre, "SwiGLU")


def test_tab_palette_places_the_node_at_the_anchor_it_was_opened_at(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    anchor = _cursor_on_canvas(monkeypatch, tags, 260.0, 180.0)
    tags["tab_search"]()
    assert dpg.does_item_exist("tab_search_popup")
    # Move the cursor away (it sits over the palette row when the user clicks).
    _cursor_at(monkeypatch, 900.0, 40.0)
    row = _find("tab_search_list", "Attention", kinds=(BUTTON,))
    assert row is not None
    before = {n.id for n in _nodes(state)}
    _fire(row)
    tags["refresh_all"]()
    added = [n for n in _nodes(state) if n.id not in before]
    assert len(added) == 1
    assert added[0].type == "Attention"
    assert added[0].position == _expected_creation(anchor, "Attention")


def test_right_click_anchor_is_used_by_the_context_menu_add_node(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    # Geek wording keeps the context menu labels equal to the node type names.
    state.plain_mode = False
    tags["refresh_all"]()
    origin = canvas_module.get_canvas_origin()
    assert origin is not None
    placement = canvas_module.get_canvas_placement()
    assert placement is not None
    _cursor_at(monkeypatch, origin[0] + 540.0, origin[1] + 200.0)
    anchor = placement.unplace((540.0, 200.0))

    # Open the right-click menu exactly like the canvas handler does ...
    click_handler = next(
        item
        for item in _walk("canvas_ctx_handler_reg")
        if str(_kind(item)).endswith("mvMouseClickHandler")
    )
    _fire(click_handler)
    assert _cfg("canvas_context_menu").get("show") is True
    # ... move the cursor over the menu row the user finally clicks ...
    _cursor_at(monkeypatch, 40.0, 40.0)
    add_menu = next(
        item
        for item in _walk("canvas_context_menu")
        if str(_kind(item)).endswith("mvMenu")
    )
    before = {n.id for n in _nodes(state)}
    _fire(_find(add_menu, "RMSNorm", kinds=(MENU_ITEM,)))
    tags["refresh_all"]()
    added = [n for n in _nodes(state) if n.id not in before]
    assert len(added) == 1
    assert added[0].position == _expected_creation(anchor, "RMSNorm")


def test_creation_helpers_snap_and_fall_back_to_the_centre(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    assert canvas_module.snap_to_grid((13.0, 29.0)) == (20.0, 20.0)
    # Nearest grid line, not "round towards zero": -9 is closer to 0 than to -20.
    assert canvas_module.snap_to_grid((-9.0, 31.0)) == (0.0, 40.0)
    assert canvas_module.snap_to_grid((-31.0, 9.0)) == (-40.0, 0.0)
    assert canvas_module.snap_scalar(float("nan")) == 0.0
    # Cursor off the canvas (origin calibrated far away) -> the visible canvas centre.
    monkeypatch.setattr(canvas_module, "get_canvas_origin", lambda: (900.0, 700.0))
    _cursor_at(monkeypatch, 0.0, 0.0)
    assert canvas_module.cursor_graph_position() is None
    centre = canvas_module.canvas_center_graph_position()
    assert centre is not None
    assert canvas_module.creation_position(None, "RMSNorm") == _expected_creation(centre, "RMSNorm")
    # An explicit anchor always wins.
    anchor = (1000.0, -400.0)
    assert canvas_module.creation_position(anchor, "RMSNorm") == _expected_creation(anchor, "RMSNorm")


# ---------------------------------------------------------------------------
# 2. Copy / paste / duplicate / multi-select
# ---------------------------------------------------------------------------
def test_copy_paste_gives_independent_parameters_by_default(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    attn = _by_id(state, "attn")
    attn.params["weight_binding"] = {"mode": "repeat_shared"}
    state.recompute()

    _selection(monkeypatch, ["attn"])
    depth = tags["history_depth"]()
    assert tags["copy_selection"]() is True
    assert _log_has("已复制", "参数独立")

    _cursor_on_canvas(monkeypatch, tags, 500.0, 420.0)
    assert tags["paste"]() is True
    pasted = [n for n in _nodes(state) if n.id.startswith("attention_") and n.id != "attn"]
    assert len(pasted) == 1
    copy = pasted[0]
    assert copy.type == "Attention"
    # Independent: the source's explicit binding must NOT be copied silently.
    assert "weight_binding" not in copy.params
    assert copy.params["n_heads"] == attn.params["n_heads"]
    # Mutating the copy never changes the original.
    copy.params["n_heads"] = 3
    assert attn.params["n_heads"] != 3
    assert tags["history_depth"]() == depth + 1  # exactly one entry for the paste
    assert _log_has("已粘贴", "参数独立")
    # The copy action itself never pushed history.
    assert depth == tags["history_depth"]() - 1


def test_explicit_shared_weight_paste_binds_to_the_source(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    _selection(monkeypatch, ["attn"])
    assert tags["copy_selection"]() is True
    _cursor_on_canvas(monkeypatch, tags, 520.0, 440.0)
    assert tags["paste_shared"]() is True
    pasted = [n for n in _nodes(state) if n.id.startswith("attention_") and n.id != "attn"]
    assert len(pasted) == 1
    binding = pasted[0].params.get("weight_binding")
    assert isinstance(binding, dict)
    assert binding.get("mode") == "explicit"
    assert binding.get("bind_to") == "attn"
    binding_errors = [
        d.message
        for d in (state.inf_full.diagnostics if state.inf_full else [])
        if d.level == "error" and "weight_binding" in d.message
    ]
    assert binding_errors == [], binding_errors
    assert _log_has("共享权重")


def test_duplicate_offsets_but_keeps_independent_parameters(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    original = _by_id(state, "ffn")
    before_ids = {n.id for n in _nodes(state)}
    _selection(monkeypatch, ["ffn"])
    depth = tags["history_depth"]()
    assert tags["duplicate"]() is True
    dups = [n for n in _nodes(state) if n.id not in before_ids]
    assert len(dups) == 1
    dup = dups[0]
    assert dup.type == original.type
    assert dup.position[0] > original.position[0]
    assert dup.position[1] > original.position[1]
    assert dup.params == original.params
    assert dup.params is not original.params
    assert tags["history_depth"]() == depth + 1
    # Ctrl+D leaves the copy/paste clipboard alone (duplicate is not a copy).
    assert tags["copy_selection"]() is True  # selection is still "ffn"
    _cursor_on_canvas(monkeypatch, tags, 300.0, 260.0)
    pasted = tags["paste"]()
    assert pasted is True


def test_select_all_then_delete_and_undo_restores_positions(ui) -> None:
    state, tags = ui
    _go_l1(state, tags)
    before = {n.id: tuple(n.position) for n in _nodes(state)}
    assert len(before) == 6
    depth = tags["history_depth"]()

    assert tags["select_all"]() is True
    assert sorted(tags["selection"]()) == sorted(before)
    assert _log_has("已全选")

    tags["delete_selected"]()
    assert _nodes(state) == []
    assert tags["history_depth"]() == depth + 1  # one entry for the delete

    tags["undo"]()
    assert {n.id: tuple(n.position) for n in _nodes(state)} == before
    tags["redo"]()
    assert _nodes(state) == []


def test_keyboard_map_is_modifier_gated_and_respects_text_focus(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    _selection(monkeypatch, ["attn"])
    count_before = len(_nodes(state))

    # No Ctrl -> no node hotkey (plain C must stay a no-op, not a hidden shortcut).
    _keys(monkeypatch)
    assert tags["hotkey"]("copy") is False

    # While the Tab palette's text field has focus, the keys belong to the text field.
    tags["tab_search"]()
    monkeypatch.setattr(app_module.dpg, "get_focused_item", lambda: "tab_search_input")
    assert tags["hotkey"]("copy") is False
    assert tags["hotkey"]("delete") is False
    assert len(_nodes(state)) == count_before
    dpg.delete_item("tab_search_popup")
    monkeypatch.setattr(app_module.dpg, "get_focused_item", lambda: 0)

    # Ctrl+D duplicates exactly once; Ctrl+A selects the whole graph.
    _keys(monkeypatch, ctrl=True)
    assert tags["hotkey"]("duplicate") is True
    assert len(_nodes(state)) == count_before + 1
    assert tags["hotkey"]("select_all") is True
    assert sorted(tags["selection"]()) == sorted(n.id for n in _nodes(state))
    # Ctrl+Shift+V is the explicit shared-weight paste (never the default).
    assert tags["copy_selection"]() is True
    _cursor_on_canvas(monkeypatch, tags, 360.0, 240.0)
    _keys(monkeypatch, ctrl=True, shift=True)
    assert tags["hotkey"]("paste") is True


# ---------------------------------------------------------------------------
# 3. Insert on a wire
# ---------------------------------------------------------------------------
def _drop_node_on_wire(
    state: AppState,
    tags: dict,
    node_id: str,
    source: str,
    target: str,
    key: str = BLOCK,
) -> bool:
    midpoint = _wire_midpoint(state, key, source, target)
    _move_node_widget(state, node_id, midpoint, key)
    return bool(tags["drop_on_wire"]())


def test_insert_on_wire_rewires_producer_node_consumer(ui) -> None:
    state, tags = ui
    _go_l1(state, tags)
    depth = tags["history_depth"]()

    node_id = tags["add_node"]("RMSNorm")
    tags["refresh_all"]()
    assert node_id is not None
    assert tags["history_depth"]() == depth + 1  # one entry for the create

    assert _drop_node_on_wire(state, tags, node_id, "norm1:out", "attn:x") is True
    tags["refresh_all"]()
    wires = {(e.source, e.target) for e in _edges(state)}
    assert ("norm1:out", f"{node_id}:x") in wires
    assert (f"{node_id}:out", "attn:x") in wires
    assert ("norm1:out", "attn:x") not in wires
    assert tags["history_depth"]() == depth + 2  # one entry for the insert
    assert _log_has("已插入", "norm1:out", "attn:x")
    # The rewritten block still passes the real shape/ledger inference.
    errors = [d.message for d in state.inf_full.diagnostics if d.level == "error"]
    assert errors == [], errors

    # One undo entry for the insert: the original wire comes back, the node remains
    # (it was added by the previous action) but is no longer wired in.
    tags["undo"]()
    tags["refresh_all"]()
    wires = {(e.source, e.target) for e in _edges(state)}
    assert ("norm1:out", "attn:x") in wires
    assert not any(node_id in src or node_id in dst for src, dst in wires)
    assert any(n.id == node_id for n in _nodes(state))

    # A second undo removes the node itself: one action per history entry.
    tags["undo"]()
    tags["refresh_all"]()
    assert [n for n in _nodes(state) if n.id == node_id] == []


def test_incompatible_insert_on_wire_is_refused_with_a_message(ui) -> None:
    state, tags = ui
    _go_l1(state, tags)
    node_id = tags["add_node"]("Chunk")
    tags["refresh_all"]()
    edges_before = {(e.id, e.source, e.target) for e in _edges(state)}
    depth = tags["history_depth"]()

    # Chunk scales the sequence dimension; the Add consumer expects [B, S, d].
    assert _drop_node_on_wire(state, tags, node_id, "attn:out", "res1:b") is True
    assert {(e.id, e.source, e.target) for e in _edges(state)} == edges_before
    assert tags["history_depth"]() == depth  # a refusal never writes history
    assert _log_has("已拒绝", node_id, "shape mismatch")
    # The node itself still exists at the drop point, just not wired.
    assert any(n.id == node_id for n in _nodes(state))
    assert "Traceback" not in str(dpg.get_value("log_text"))


def test_insert_refuses_a_node_without_ports(ui) -> None:
    state, tags = ui
    _go_l3_preview(state, tags)
    key = state.active_graph
    node_id = tags["add_node"]("LearnableParam")
    tags["refresh_all"]()
    assert node_id is not None
    assert any(n.id == node_id for n in _nodes(state, key))

    # Pure planner: an output-only node can never sit on a wire.
    wire = next(
        e for e in _edges(state, key) if e.source == "q_proj:out" and e.target == "sdpa:q"
    )
    plan, reason = app_module.plan_wire_insertion(state.view_blueprint(), key, node_id, wire.id)
    assert plan is None
    assert reason is not None and "没有输入或输出端口" in reason

    # And the real drop gesture refuses with the same message (no rewiring).
    edges_before = {(e.id, e.source, e.target) for e in _edges(state, key)}
    assert _drop_node_on_wire(state, tags, node_id, "q_proj:out", "sdpa:q", key=key) is True
    assert {(e.id, e.source, e.target) for e in _edges(state, key)} == edges_before
    assert _log_has("已拒绝", "没有输入或输出端口")


def test_ambiguous_insert_is_refused_instead_of_guessing(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    node_id = tags["add_node"]("RMSNorm")
    tags["refresh_all"]()
    edges_before = {(e.id, e.source, e.target) for e in _edges(state)}
    depth = tags["history_depth"]()
    monkeypatch.setattr(
        app_module,
        "edges_near_point",
        lambda *args, **kwargs: [(1.0, "sg_e2"), (2.0, "sg_e6")],
    )
    assert tags["insert_on_wire"](node_id, (300.0, 120.0)) is True
    assert {(e.id, e.source, e.target) for e in _edges(state)} == edges_before
    assert tags["history_depth"]() == depth
    assert _log_has("已拒绝", "条连线")


# ---------------------------------------------------------------------------
# 4. View quirks
# ---------------------------------------------------------------------------
def _assert_all_nodes_visible(state: AppState, tags: dict, key: str) -> None:
    view_w, view_h = tags["zoom_state"]["view_size"]
    placement = CanvasPlacement(
        state.viewport(),
        canvas_module.get_canvas_content_bounds(state.view_blueprint(), key),
    )
    outside = []
    for node_id, rect in canvas_module.node_graph_rects(state.view_blueprint(), key).items():
        x0, y0 = placement.place((rect.x, rect.y))
        x1, y1 = placement.place((rect.right, rect.bottom))
        if x0 < -2.0 or y0 < -2.0 or x1 > view_w + 2.0 or y1 > view_h + 2.0:
            outside.append((node_id, round(x0), round(y0), round(x1), round(y1)))
    assert outside == [], outside


def test_fit_all_includes_every_node_including_the_derived_l3_preview(ui) -> None:
    state, tags = ui
    _go_l3_preview(state, tags)
    assert len(_nodes(state, state.active_graph)) == 5
    tags["fit_all"]()
    _assert_all_nodes_visible(state, tags, state.active_graph)

    camera = (state.graph_zoom, state.pan_x, state.pan_y)
    for _ in range(10):
        tags["fit_all"]()
        tags["render_view"]()
        assert (state.graph_zoom, state.pan_x, state.pan_y) == camera  # idempotent


def test_fit_all_includes_a_far_away_node_even_below_the_interactive_floor(ui) -> None:
    state, tags = ui
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    state.add_node("RMSNorm", (3000.0, 2000.0))
    tags["refresh_all"]()
    tags["fit_all"]()
    tags["render_view"]()
    _assert_all_nodes_visible(state, tags, "root")
    assert state.graph_zoom < app_module.NODE_EDITOR_MIN_ZOOM  # genuinely fitted, not clamped
    camera = (state.graph_zoom, state.pan_x, state.pan_y)
    for _ in range(5):
        tags["fit_all"]()
        tags["render_view"]()
        assert (state.graph_zoom, state.pan_x, state.pan_y) == camera
    # A wheel-out from that fitted camera must never *increase* the zoom.
    tags["apply_zoom"](state.graph_zoom / 1.1, (200.0, 200.0))
    assert state.graph_zoom <= camera[0] + 1e-12


def test_frame_and_fit_are_idempotent_after_an_edit_and_a_level_switch(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    node_id = tags["add_node"]("RMSNorm")
    tags["refresh_all"]()
    assert node_id is not None
    _selection(monkeypatch, ["attn"])

    tags["viewport_command"]("frame")
    framed = (state.graph_zoom, state.pan_x, state.pan_y)
    for _ in range(10):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert (state.graph_zoom, state.pan_x, state.pan_y) == framed

    tags["viewport_command"]("fit")
    fitted = (state.graph_zoom, state.pan_x, state.pan_y)
    for _ in range(10):
        tags["viewport_command"]("fit")
        tags["render_view"]()
        assert (state.graph_zoom, state.pan_x, state.pan_y) == fitted

    # Same guarantee on the L3 canvas (derived preview).
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    tags["refresh_all"]()
    tags["fit_all"]()
    fitted_l3 = (state.graph_zoom, state.pan_x, state.pan_y)
    for _ in range(10):
        tags["fit_all"]()
        tags["render_view"]()
        assert (state.graph_zoom, state.pan_x, state.pan_y) == fitted_l3


def test_auto_layout_only_runs_when_the_user_asks(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    calls: list[str] = []

    def spy(orientation: str = "horizontal") -> None:
        calls.append(orientation)

    monkeypatch.setattr(state, "auto_layout_active_graph", spy)

    node_id = tags["add_node"]("RMSNorm")
    tags["refresh_all"]()
    assert node_id is not None
    _selection(monkeypatch, [node_id])
    tags["copy_selection"]()
    tags["paste"]()
    tags["duplicate"]()
    tags["delete_selected"]()
    tags["undo"]()
    tags["redo"]()
    tags["fit_all"]()
    tags["frame_selected"]()
    tags["render_view"]()
    assert calls == [], calls

    _fire(_find("menu_edit", t("edit.autolayout"), kinds=(MENU_ITEM,)))
    assert calls == ["horizontal"], calls


def test_auto_layout_has_zero_node_overlap_for_the_four_official_presets() -> None:
    presets = ("llama", "looped", "selectively_tied", "photon_mod_loop")
    for preset in presets:
        state = AppState()
        state.load_preset(preset)
        state.active_graph = "root"
        for orientation in ("horizontal", "vertical"):
            state.auto_layout_active_graph(orientation)
            rects = node_rects(state.blueprint, "root")
            ids = list(rects)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = rects[ids[i]], rects[ids[j]]
                    overlap_x = min(a.right, b.right) - max(a.x, b.x)
                    overlap_y = min(a.bottom, b.bottom) - max(a.y, b.y)
                    assert not (
                        overlap_x > 0.0 and overlap_y > 0.0
                    ), f"{preset}/{orientation}: {ids[i]} overlaps {ids[j]}"


# ---------------------------------------------------------------------------
# 5. Undo / redo across levels
# ---------------------------------------------------------------------------
def _positions(state: AppState, key: str = BLOCK) -> dict[str, tuple[float, float]]:
    return {n.id: tuple(n.position) for n in _nodes(state, key)}


def test_one_history_entry_per_action_in_l1_and_undo_restores_positions(ui) -> None:
    state, tags = ui
    _go_l1(state, tags)
    base_depth = tags["history_depth"]()

    node_id = tags["add_node"]("RMSNorm")
    assert node_id is not None
    assert tags["history_depth"]() == base_depth + 1
    tags["refresh_all"]()

    # Drag the new node (a widget move, persisted by the position sync).
    moved_to = (520.0, 360.0)
    offset_x, offset_y = canvas_module.creation_offset("RMSNorm")
    _move_node_widget(state, node_id, moved_to)
    tags["refresh_all"]()
    moved = tuple(_by_id(state, node_id).position)
    assert abs(moved[0] - (moved_to[0] - offset_x)) < 8.0
    assert abs(moved[1] - (moved_to[1] - offset_y)) < 8.0

    # Delete pushes one entry; undo restores the node *at its dragged position*.
    before_delete = _positions(state)
    before_delete_depth = tags["history_depth"]()
    tags["delete_selected"]()
    assert tags["history_depth"]() == before_delete_depth + 1
    tags["undo"]()
    assert _positions(state) == before_delete
    tags["redo"]()
    assert node_id not in _positions(state)


def test_undo_survives_switching_levels(ui) -> None:
    state, tags = ui
    _go_l1(state, tags)
    depth = tags["history_depth"]()
    node_id = tags["add_node"]("RMSNorm")
    assert tags["history_depth"]() == depth + 1

    # Dive to L3 (derived preview) and back; history is untouched by navigation.
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    tags["refresh_all"]()
    assert tags["history_depth"]() == depth + 1
    assert state.dive_up() is True
    assert state.dive_up() is True
    tags["refresh_all"]()

    tags["undo"]()
    assert node_id is not None and node_id not in _positions(state)


def test_undo_redo_in_a_materialised_l3_graph(ui) -> None:
    state, tags = ui
    _go_l3_preview(state, tags)
    depth = tags["history_depth"]()
    key = state.materialize_active_l3()
    assert key is not None
    tags["refresh_all"]()
    assert tags["history_depth"]() == depth + 1  # materialise = one action

    node_id = tags["add_node"]("Linear")
    tags["refresh_all"]()
    assert node_id is not None
    assert tags["history_depth"]() == depth + 2
    graph = state.blueprint.l3_graphs[key]
    assert any(n.id == node_id for n in graph.nodes)

    tags["undo"]()
    assert node_id not in [n.id for n in state.blueprint.l3_graphs[key].nodes]
    tags["redo"]()
    assert node_id in [n.id for n in state.blueprint.l3_graphs[key].nodes]

    # Leave the level: the snapshot still restores the persisted L3 graph.
    state.dive_up()
    tags["refresh_all"]()
    tags["undo"]()
    assert node_id not in [n.id for n in state.blueprint.l3_graphs[key].nodes]


def test_derived_l3_preview_edits_have_their_own_history(ui) -> None:
    state, tags = ui
    _go_l3_preview(state, tags)
    project_depth = tags["history_depth"]()

    node_id = tags["add_node"]("Linear")
    tags["refresh_all"]()
    assert node_id is not None
    assert node_id in {n.id for n in _nodes(state, state.active_graph)}
    # A preview edit is not a persisted project edit ...
    assert tags["history_depth"]() == project_depth
    # ... it lives in the preview history (exactly one entry).
    assert tags["preview_depth"]() == 1

    tags["undo"]()
    tags["refresh_all"]()
    assert node_id not in {n.id for n in _nodes(state, state.active_graph)}
    assert tags["history_depth"]() == project_depth
    tags["redo"]()
    tags["refresh_all"]()
    assert node_id in {n.id for n in _nodes(state, state.active_graph)}

    # Switching levels keeps that history: undo after coming back still works.
    state.dive_up()
    tags["refresh_all"]()
    state.dive_into("L3", "attn")
    tags["refresh_all"]()
    tags["undo"]()
    tags["refresh_all"]()
    assert node_id not in {n.id for n in _nodes(state, state.active_graph)}
    assert tags["history_depth"]() == project_depth


# ---------------------------------------------------------------------------
# 6. Refusals are messages, never tracebacks
# ---------------------------------------------------------------------------
def test_refused_operations_log_actionable_messages(ui) -> None:
    state, tags = ui
    _go_l1(state, tags)
    # Nothing selected.
    tags["copy_selection"]()
    assert _log_has("已拒绝", "没有选中节点")
    tags["delete_selected"]()
    assert _log_has("已拒绝", "没有选中节点")
    # Empty clipboard.
    tags["paste"]()
    assert _log_has("已拒绝", "剪贴板为空")
    # No history to undo.
    tags["undo"]()
    assert _log_has("已拒绝", "没有可撤销")
    # L0 overview has no node canvas.
    state.jump_to_crumb(0)
    state.l0_edit_mode = False
    state.active_graph = "diagram"
    tags["refresh_all"]()
    tags["add_node"]("RMSNorm")
    assert _log_has("已拒绝", "总览")
    assert "Traceback" not in str(dpg.get_value("log_text"))


def test_pasting_a_node_type_from_another_level_is_refused(ui, monkeypatch) -> None:
    state, tags = ui
    _go_l1(state, tags)
    _selection(monkeypatch, ["attn"])
    assert tags["copy_selection"]() is True
    # Back to the L0 macro graph: an Attention node is not allowed there.
    state.jump_to_crumb(0)
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    count = len(_nodes(state, "root"))
    depth = tags["history_depth"]()
    tags["paste"]()
    assert len(_nodes(state, "root")) == count
    assert tags["history_depth"]() == depth
    assert _log_has("已拒绝", "当前层级不能放置")
