"""Regression tests for breadcrumb jumps, missing graph keys and drag persistence.

The user log showed a breadcrumb click crashing in::

    File "weasellm/ui/app.py", line 2182, in _render_active_view
        sync_node_positions(state.blueprint)
    File "weasellm/ui/canvas.py", line 650, in sync_node_positions
        graph_obj = _graph_obj(blueprint, graph_key)
    File "weasellm/ui/canvas.py", line 268, in _graph_obj
        if graph_key.startswith("L3:"):
    AttributeError: 'NoneType' object has no attribute 'startswith'

``_render_active_view`` used the ambient ``_LIVE_GRAPH_KEY`` (a canvas that could
already have been cleared by the L0/L2 diagram teardown, or a stale key from the graph
being left) against ``state.blueprint`` instead of the graph key it actually rendered.
A breadcrumb jump also changed navigation before the old canvas was persisted, so the
drag could be written into / looked up in the wrong graph.

The tests cover both ends of the fix:

* the graph lookup / sync / render helpers tolerate ``None`` and unknown keys;
* the real viewport breadcrumb buttons (registered callbacks) and click handlers land on
  the expected level without raising, for derived and custom L3 graphs;
* node positions still persist after a drag followed by a breadcrumb jump.
"""

from __future__ import annotations

import contextlib

import dearpygui.dearpygui as dpg
import pytest

from weasellm.presets import build_llama_preset
from weasellm.ui import canvas as canvas_module
from weasellm.ui import diagram as diagram_module
from weasellm.ui import viewport as viewport_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState

VIEWPORT = (1680, 1000)
BUTTON = "mvAppItemType::mvButton"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def gui_viewport(gui_available):
    """A real DearPyGui viewport with the real studio, torn down after the test."""
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    try:
        dpg.create_context()
    except Exception as exc:  # noqa: BLE001 - no GL/X context after all
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui context: {exc}")
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(title="WeaselLM breadcrumb jumps", width=VIEWPORT[0], height=VIEWPORT[1])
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


def _frames(tags: dict, n: int = 1) -> None:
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


def _walk(root):
    yield root
    for kids in (dpg.get_item_children(root) or {}).values():
        for kid in kids or []:
            yield from _walk(kid)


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


def _find_label(parent, labels: tuple[str, ...], kinds: tuple[str, ...] = (BUTTON,)):
    for item in _walk(parent):
        if item == parent:
            continue
        if kinds is not None and _kind(item) not in kinds:
            continue
        if str(_cfg(item).get("label") or "") in labels:
            return item
    return None


def _fire(item, app_data=None) -> None:
    cfg = _cfg(item)
    cb = cfg.get("callback")
    assert cb is not None, f"item {item!r} has no callback"
    dpg.run_callbacks([(cb, item, app_data, cfg.get("user_data"))])


def _crumbs() -> list[tuple[int, object, object]]:
    """``(idx, button, callback)`` for every real breadcrumb button on screen."""
    out: list[tuple[int, object, object]] = []
    if not dpg.does_item_exist("graph_tabs_bar"):
        return out
    for child in dpg.get_item_children("graph_tabs_bar", 1) or []:
        cfg = _cfg(child)
        ud = cfg.get("user_data")
        cb = cfg.get("callback")
        if isinstance(ud, int) and not isinstance(ud, bool) and cb is not None:
            out.append((ud, child, cb))
    return sorted(out, key=lambda row: row[0])


def _click_crumb(idx: int, tags: dict) -> None:
    rows = _crumbs()
    match = next((row for row in rows if row[0] == idx), None)
    assert match is not None, f"no breadcrumb button with idx={idx}; have {[r[0] for r in rows]}"
    _, item, cb = match
    # The real registered callback, dispatched the way DearPyGui does (lambda s, a, u).
    dpg.run_callbacks([(cb, item, None, idx)])
    _frames(tags, 3)


def _dive_l0_to_l1_via_click_handler(state: AppState, tags: dict) -> None:
    """Double-click a layer/repeat box through the bound diagram click router."""
    rects = diagram_module.get_last_diagram_hit_rects()
    target = next(
        (r for r in rects if r[4] and str(r[4]).startswith("L0:")),
        None,
    )
    assert target is not None, f"no L0 dive hit rects; rects={rects}"
    cx = (float(target[0]) + float(target[2])) / 2.0
    cy = (float(target[1]) + float(target[3])) / 2.0
    diagram_module.handle_diagram_click(cx, cy)  # first click selects only
    assert state.nav_stack[-1][0] == "L0"
    diagram_module.handle_diagram_click(cx, cy)  # second click dives
    _frames(tags, 3)
    assert state.nav_stack[-1][0] == "L1", state.nav_stack


def _dive_l1_to_l2_via_button(state: AppState, tags: dict, node_id: str = "attn") -> None:
    state.l0_edit_mode = False
    node_tag = canvas_module._LIVE_NODE_TAGS.get(node_id)
    assert node_tag is not None, f"L1 canvas has no node {node_id!r}"
    btn = _find_label(node_tag[0], ("查看内部 →", "Level 2 →"))
    if btn is None:
        btn = _find_label("canvas_container", ("查看内部 →", "Level 2 →"))
    assert btn is not None, "L1 node has no L2 dive button"
    _fire(btn)
    _frames(tags, 3)
    assert state.nav_stack[-1] == ("L2", node_id), state.nav_stack


def _dive_l2_to_l3_via_button(state: AppState, tags: dict) -> None:
    btn = _find_label(
        "canvas_container",
        (
            "查看底层算子图",
            "钻入 Level 3 张量代数图 (L3 VOP / TensorWrangle)",
        ),
    )
    assert btn is not None, "L2 panel has no L3 dive button"
    _fire(btn)
    _frames(tags, 3)
    assert state.nav_stack[-1][0] == "L3", state.nav_stack


def _goto_l3_derived(state: AppState, tags: dict) -> None:
    if state.nav_stack[-1][0] != "L0":
        _click_crumb(0, tags)
    _dive_l0_to_l1_via_click_handler(state, tags)
    _dive_l1_to_l2_via_button(state, tags)
    _dive_l2_to_l3_via_button(state, tags)
    assert state.nav_stack[-1][0] == "L3"
    assert state.active_graph.startswith("L3:")


# ---------------------------------------------------------------------------
# 1. Missing / unknown / None graph keys never raise
# ---------------------------------------------------------------------------
def test_graph_helpers_tolerate_none_and_unknown_keys() -> None:
    bp = build_llama_preset()
    assert canvas_module._graph_obj(bp, None) is None
    assert canvas_module._graph_obj(bp, "") is None
    assert canvas_module._graph_obj(bp, "no_such_graph") is None
    assert canvas_module._graph_obj(bp, "L3:no_such_graph") is None
    assert canvas_module._graph_obj(bp, 123) is None  # type: ignore[arg-type]
    assert canvas_module._graph_obj(None, "root") is None  # type: ignore[arg-type]
    # A real graph still resolves.
    assert canvas_module._graph_obj(bp, "root") is bp.graph
    assert canvas_module._graph_obj(bp, "llama_block") is bp.subgraphs["llama_block"]

    for key in (None, "", "no_such_graph", "L3:no_such_graph"):
        nodes, edges = canvas_module._graph_nodes(bp, key)
        assert nodes == [] and edges == []
        assert canvas_module.graph_nodes_and_edges(bp, key) == ([], [])
        in_pos, out_pos = canvas_module.graph_port_positions(bp, key, {})
        assert len(in_pos) == 2 and len(out_pos) == 2
        assert viewport_module.node_rects(bp, key) == {}
        assert viewport_module.graph_content_bounds(bp, key) is None


def test_render_node_canvas_tolerates_none_and_unknown_keys(gui_available) -> None:
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    dpg.create_context()
    try:
        with dpg.window(tag="host_window"):
            with dpg.child_window(tag="canvas_container"):
                pass
        state = AppState()
        canvas_module.clear_live_canvas()
        # None / empty: a complete no-op, not an AttributeError.
        canvas_module.render_node_canvas("canvas_container", state.blueprint, None)  # type: ignore[arg-type]
        canvas_module.render_node_canvas("canvas_container", state.blueprint, "")  # type: ignore[arg-type]
        assert canvas_module._LIVE_GRAPH_KEY is None
        # Unknown / stale keys resolve to nothing and do not raise either.
        canvas_module.render_node_canvas("canvas_container", state.blueprint, "ghost_graph")
        canvas_module.render_node_canvas("canvas_container", state.blueprint, "L3:ghost_graph")
        canvas_module.sync_node_positions(state.blueprint, "ghost_graph")
        canvas_module.sync_node_positions(state.blueprint, None)
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


# ---------------------------------------------------------------------------
# 2. Real viewport breadcrumb jumps (L0 <-> L1 <-> L2 <-> L3)
# ---------------------------------------------------------------------------
def test_real_viewport_breadcrumb_jumps_never_raise_and_land_on_right_level(
    gui_viewport,
) -> None:
    state, tags = gui_viewport

    # L0 overview -> L1 via the real diagram click handler.
    _dive_l0_to_l1_via_click_handler(state, tags)
    assert state.nav_stack[-1] == ("L1", "llama_block")
    assert state.active_graph == "llama_block"
    assert tags["view_kind"]() == "graph"

    # L1 -> L2 -> L3 (derived) via the real node/module buttons.
    _dive_l1_to_l2_via_button(state, tags)
    assert state.nav_stack[-1] == ("L2", "attn")
    assert state.active_graph == "L2:attn"
    assert tags["view_kind"]() == "module"

    _dive_l2_to_l3_via_button(state, tags)
    l3_key = state.nav_stack[-1][1]
    assert l3_key == "llama_block.attn"
    assert state.active_graph == f"L3:{l3_key}"
    assert l3_key not in state.blueprint.l3_graphs  # derived, read-only preview

    # Direct jump from L3 straight to the L0 overview.
    _click_crumb(0, tags)
    assert state.nav_stack[-1][0] == "L0"
    assert state.active_graph == "diagram"
    assert tags["view_kind"]() == "diagram"

    # L3 -> L1 direct jump.
    _goto_l3_derived(state, tags)
    _click_crumb(1, tags)
    assert state.nav_stack[-1] == ("L1", "llama_block")
    assert state.active_graph == "llama_block"
    assert tags["view_kind"]() == "graph"

    # L3 -> L2, then L2 -> L1, then L1 -> L0.
    _goto_l3_derived(state, tags)
    _click_crumb(2, tags)
    assert state.nav_stack[-1] == ("L2", "attn")
    assert state.active_graph == "L2:attn"
    assert tags["view_kind"]() == "module"
    _click_crumb(1, tags)
    assert state.nav_stack[-1] == ("L1", "llama_block")
    assert state.active_graph == "llama_block"
    _click_crumb(0, tags)
    assert state.nav_stack[-1][0] == "L0"
    assert state.active_graph == "diagram"

    # Custom (materialised) L3: convert through the real button, then jump each crumb.
    _goto_l3_derived(state, tags)
    convert = _find_label("graph_tabs_bar", ("转换为可编辑子图", "Convert to Editable"))
    assert convert is not None, "L3 convert button missing"
    _fire(convert)
    _frames(tags, 3)
    custom_key = state.nav_stack[-1][1]
    assert custom_key in state.blueprint.l3_graphs

    _click_crumb(0, tags)  # L3 custom -> L0
    assert state.nav_stack[-1][0] == "L0"
    assert state.active_graph == "diagram"

    # Re-enter the custom L3 through the same click handlers (no derivation now).
    _dive_l0_to_l1_via_click_handler(state, tags)
    _dive_l1_to_l2_via_button(state, tags)
    _dive_l2_to_l3_via_button(state, tags)
    assert state.nav_stack[-1][1] == custom_key
    assert state.active_graph == f"L3:{custom_key}"
    _click_crumb(1, tags)  # L3 custom -> L1
    assert state.nav_stack[-1] == ("L1", "llama_block")
    assert state.active_graph == "llama_block"
    _click_crumb(0, tags)
    assert state.nav_stack[-1][0] == "L0"


def test_real_viewport_stale_and_none_live_keys_are_tolerated(gui_viewport, monkeypatch) -> None:
    state, tags = gui_viewport
    _dive_l0_to_l1_via_click_handler(state, tags)
    node = next(n for n in state.blueprint.subgraphs["llama_block"].nodes if n.id == "attn")
    before = tuple(node.position)

    # A stale / unknown live graph key: sync is a no-op, never an AttributeError, and
    # never writes another graph's nodes.
    monkeypatch.setattr(canvas_module, "_LIVE_GRAPH_KEY", "ghost_graph")
    canvas_module.sync_node_positions(state.blueprint)
    canvas_module.sync_node_positions(state.blueprint, "ghost_graph")
    canvas_module.sync_node_positions(state.blueprint, None)
    assert tuple(node.position) == before

    # None live key (the state after clear_live_canvas) is safe for every caller shape.
    monkeypatch.setattr(canvas_module, "_LIVE_GRAPH_KEY", None)
    canvas_module.sync_node_positions(state.blueprint)
    canvas_module.sync_node_positions(state.blueprint, None)
    assert tuple(node.position) == before


# ---------------------------------------------------------------------------
# 3. Node positions survive a drag followed by a breadcrumb jump
# ---------------------------------------------------------------------------
def test_drag_position_persists_across_breadcrumb_jump(gui_viewport) -> None:
    state, tags = gui_viewport
    _dive_l0_to_l1_via_click_handler(state, tags)

    subgraph = state.blueprint.subgraphs["llama_block"]
    node = next(n for n in subgraph.nodes if n.id == "attn")
    old_pos = tuple(node.position)

    # Simulate the drag the way the UI sees it: the live node widget moved away from
    # the position it was drawn at.
    tag = canvas_module._LIVE_NODE_TAGS["attn"][0]
    x, y = dpg.get_item_pos(tag)
    dpg.set_item_pos(tag, [float(x) + 140.0, float(y) + 80.0])

    # Jump to L0 through the real breadcrumb callback (the crashing path).
    _click_crumb(0, tags)
    assert state.nav_stack[-1][0] == "L0"
    moved = tuple(node.position)
    assert moved != old_pos, "drag was not persisted before the breadcrumb jump"

    # The stored coordinate is the graph coordinate, and it survives re-entering L1.
    layout = canvas_module.graph_layout_positions(state.blueprint, "llama_block")
    assert layout["attn"] == (float(moved[0]), float(moved[1]))
    _dive_l0_to_l1_via_click_handler(state, tags)
    assert tuple(node.position) == moved
    assert canvas_module.graph_layout_positions(state.blueprint, "llama_block")["attn"] == layout["attn"]
