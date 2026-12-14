"""Regression tests for the four UI defect fixes (zoom floor / draggable ports /
readable auto layout / modal hotkey isolation).

Most of these drive the real studio callbacks head-lessly; rectangle-sensitive
checks use the same placement math the canvas uses, and the real-viewport evidence
script (``scripts/verify_ui_fixes.py``) exercises the same paths on a real window.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import dearpygui.dearpygui as dpg
import pytest

from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, GraphDef, NodeDef
from weasellm.ui import app as app_module
from weasellm.ui import canvas as canvas_module
from weasellm.ui.app import build_ui
from weasellm.ui.layout import LAYOUT_GAP_Y, layered_layout
from weasellm.ui.state import AppState
from weasellm.ui.viewport import (
    DIAGRAM_MIN_ZOOM,
    NODE_EDITOR_MIN_ZOOM,
    CanvasPlacement,
    node_rects,
)

VIEWPORT = (1680, 1000)
PRESETS = ("llama", "looped", "selectively_tied", "photon_mod_loop")


def _frames(tags: dict, n: int = 1) -> None:
    for _ in range(max(1, int(n))):
        zs = tags["zoom_state"]
        if zs.get("refresh_all"):
            zs["refresh_all"] = False
            zs["dirty"] = False
            tags["refresh_all"]()
        tags["render_view"]()


@pytest.fixture()
def ui(tmp_path, monkeypatch):
    """Headless real studio (no viewport)."""
    monkeypatch.setenv("WEASELLM_FILE_BROWSER_STATE", str(tmp_path / "file_browser.json"))
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


@pytest.fixture()
def viewport_ui(gui_available, tmp_path, monkeypatch):
    """Real DearPyGui viewport + the real studio (skips only without GL)."""
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    monkeypatch.setenv("WEASELLM_FILE_BROWSER_STATE", str(tmp_path / "file_browser.json"))
    try:
        dpg.create_context()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui context: {exc}")
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(title="WeaselLM UI fixes", width=VIEWPORT[0], height=VIEWPORT[1])
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            dpg.destroy_context()
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui viewport: {exc}")
    try:
        _frames(tags, 6)
        yield state, tags
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


def _chain_blueprint(n: int = 13) -> ArchBlueprint:
    """A hand-built linear chain of ``n`` Linear nodes (13 = long PHOTON-like chain)."""
    nodes = [
        NodeDef(
            id=f"n{i:02d}",
            type="Linear",
            params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False},
            position=(float(i * 60), 100.0),
        )
        for i in range(n)
    ]
    edges = [EdgeDef(id=f"e{i}", **{"from": f"n{i:02d}:out", "to": f"n{i + 1:02d}:x"}) for i in range(n - 1)]
    edges.insert(0, EdgeDef(id="e_in", **{"from": "in:ids", "to": "n00:x"}))
    edges.append(EdgeDef(id="e_out", **{"from": f"n{n - 1:02d}:out", "to": "out:logits"}))
    return ArchBlueprint(
        meta=ArchMeta(name="13-node chain"),
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _node_visible(state: AppState, tags: dict, key: str) -> bool:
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
    return not outside


# ---------------------------------------------------------------------------
# 1. Diagram zoom floor + Fit All on a 13-node chain
# ---------------------------------------------------------------------------
def test_l0_diagram_wheel_reaches_the_ten_percent_floor(ui) -> None:
    state, tags = ui
    assert tags["view_kind"]() == "diagram"
    assert DIAGRAM_MIN_ZOOM == pytest.approx(0.10)
    assert DIAGRAM_MIN_ZOOM < NODE_EDITOR_MIN_ZOOM

    for _ in range(200):
        tags["apply_zoom"](state.graph_zoom / 1.1, (300.0, 200.0))
        assert state.graph_zoom >= DIAGRAM_MIN_ZOOM - 1e-12
    assert state.graph_zoom == pytest.approx(DIAGRAM_MIN_ZOOM, abs=1e-12)

    # Deliberately asking for an even smaller camera never goes below the floor.
    tags["apply_zoom"](0.001, (300.0, 200.0))
    assert state.graph_zoom == pytest.approx(DIAGRAM_MIN_ZOOM, abs=1e-12)


def test_fit_all_frames_a_13_node_chain_readably(viewport_ui) -> None:
    state, tags = viewport_ui
    state.blueprint = _chain_blueprint(13)
    state.recompute()
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    _frames(tags, 3)
    assert len(state.blueprint.graph.nodes) == 13

    state.auto_layout_active_graph("horizontal")
    tags["refresh_all"]()
    _frames(tags, 3)
    tags["fit_all"]()
    _frames(tags, 3)

    # The fit is genuinely within the camera range and every node is on-screen.
    assert state.graph_zoom >= 0.30, state.graph_zoom
    assert state.graph_zoom > DIAGRAM_MIN_ZOOM
    assert _node_visible(state, tags, "root")
    # And the diagram view's wheel floor is low enough for a 13-column chain too.
    for _ in range(200):
        tags["apply_zoom"](state.graph_zoom / 1.1, (300.0, 200.0))
    assert state.graph_zoom >= DIAGRAM_MIN_ZOOM - 1e-12


# ---------------------------------------------------------------------------
# 2. Terminal port nodes stay draggable and persist across pan/zoom/fit/reload
# ---------------------------------------------------------------------------
def test_terminal_port_nodes_are_draggable_and_persist_across_reload(ui, tmp_path: Path) -> None:
    state, tags = ui
    state.load_preset("photon_mod_loop")
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    _frames(tags, 2)
    assert tags["view_kind"]() == "graph"

    placement = canvas_module.get_canvas_placement()
    assert placement is not None
    in_tag = canvas_module._LIVE_PORT_TAGS["__in__"]
    out_tag = canvas_module._LIVE_PORT_TAGS["__out__"]
    assert in_tag is not None and out_tag is not None

    # Drag both terminal nodes to new graph positions (what the mouse drag does).
    new_in = (70.0, 340.0)
    new_out = (2900.0, 520.0)
    for tag, graph_pos in ((in_tag, new_in), (out_tag, new_out)):
        sx, sy = placement.place(graph_pos)
        dpg.set_item_pos(tag, [float(sx), float(sy)])

    # A camera command calls _sync_positions_now() first; that persists the drag.
    tags["fit_all"]()
    tags["refresh_all"]()
    _frames(tags, 2)
    stored = state.blueprint.graph.port_positions
    assert "__in__" in stored and "__out__" in stored, stored
    # Widget positions round to whole pixels, so allow one canvas pixel at the
    # (fitted) camera zoom.
    pixel_tol = 1.5 / max(0.05, float(placement.viewport.zoom))
    assert stored["__in__"] == pytest.approx(new_in, abs=pixel_tol)
    assert stored["__out__"] == pytest.approx(new_out, abs=pixel_tol)

    # Pan / zoom / fit must not move the stored positions or snap them back.
    saved = dict(stored)
    tags["pan_by"](90.0, -40.0)
    tags["apply_zoom"](0.85, (300.0, 200.0))
    tags["fit_all"]()
    tags["refresh_all"]()
    _frames(tags, 2)
    assert state.blueprint.graph.port_positions == saved

    # Reload the project: the positions come from the stored blueprint, and the
    # wires still start/end at the drawn port rectangles.
    loom = tmp_path / "ports.loom"
    state.save_loom(loom)
    state.load_loom(loom)
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    _frames(tags, 3)
    assert state.blueprint.graph.port_positions["__in__"] == pytest.approx(stored["__in__"], abs=1e-9)
    assert state.blueprint.graph.port_positions["__out__"] == pytest.approx(stored["__out__"], abs=1e-9)

    in_pos, out_pos = canvas_module.graph_port_positions(
        state.blueprint, "root", canvas_module.graph_layout_positions(state.blueprint, "root")
    )
    assert in_pos == pytest.approx(stored["__in__"], abs=1e-9)
    assert out_pos == pytest.approx(stored["__out__"], abs=1e-9)

    segments = canvas_module.wire_segments(state.blueprint, "root")
    seg_by_endpoints = {(src, dst): (start, end) for _eid, src, dst, start, end in segments}
    assert ("in:ids", "embed:ids") in seg_by_endpoints
    assert ("lm_head:out", "out:logits") in seg_by_endpoints
    in_size = canvas_module._live_size("root", "__in__") or canvas_module._PORT_SIZES["__in__"]
    out_size = canvas_module._live_size("root", "__out__") or canvas_module._PORT_SIZES["__out__"]
    start, _end = seg_by_endpoints[("in:ids", "embed:ids")]
    assert start == pytest.approx((in_pos[0] + in_size[0], in_pos[1] + in_size[1] / 2.0), abs=1e-6)
    _start, end = seg_by_endpoints[("lm_head:out", "out:logits")]
    assert end == pytest.approx((out_pos[0], out_pos[1] + out_size[1] / 2.0), abs=1e-6)

    # The live widgets were re-drawn at the stored placement positions.
    live_placement = canvas_module.get_canvas_placement()
    assert live_placement is not None
    for key, tag in (("__in__", canvas_module._LIVE_PORT_TAGS["__in__"]), ("__out__", canvas_module._LIVE_PORT_TAGS["__out__"])):
        pos = state.blueprint.graph.port_positions[key]
        sx, sy = live_placement.place(pos)
        widget_pos = dpg.get_item_pos(tag)
        assert widget_pos[0] == pytest.approx(sx, abs=2.0)
        assert widget_pos[1] == pytest.approx(sy, abs=2.0)


# ---------------------------------------------------------------------------
# 3. Auto layout: no overlap, real gaps, deterministic 13-node snapshot
# ---------------------------------------------------------------------------
def _layout_rects(state: AppState) -> dict[str, object]:
    return node_rects(state.blueprint, "root")


def test_auto_layout_zero_overlap_and_minimum_gaps() -> None:
    for preset in PRESETS:
        state = AppState()
        state.load_preset(preset)
        state.active_graph = "root"
        for orientation in ("horizontal", "vertical"):
            state.auto_layout_active_graph(orientation=orientation)
            rects = _layout_rects(state)
            ids = list(rects)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = rects[ids[i]], rects[ids[j]]
                    overlap_x = min(a.right, b.right) - max(a.x, b.x)
                    overlap_y = min(a.bottom, b.bottom) - max(a.y, b.y)
                    assert not (overlap_x > 0.0 and overlap_y > 0.0), (
                        f"{preset}/{orientation}: {ids[i]} overlaps {ids[j]}"
                    )
                    gap = max(
                        max(a.x - b.right, b.x - a.right),
                        max(a.y - b.bottom, b.y - a.bottom),
                    )
                    assert gap >= LAYOUT_GAP_Y - 1e-6, (
                        f"{preset}/{orientation}: gap {gap} too small between {ids[i]} and {ids[j]}"
                    )


def test_auto_layout_13_node_chain_snapshot_and_no_overlap() -> None:
    state = AppState()
    state.blueprint = _chain_blueprint(13)
    state.recompute()
    state.active_graph = "root"
    state.auto_layout_active_graph(orientation="horizontal")
    positions = {node.id: tuple(node.position) for node in state.blueprint.graph.nodes}
    assert len(positions) == 13
    # Snapshot of the deterministic 13-node chain layout (wraps into two snake lines).
    expected = {
        "n00": (300.0, 60.0),
        "n01": (600.0, 60.0),
        "n02": (900.0, 60.0),
        "n03": (1200.0, 60.0),
        "n04": (1500.0, 60.0),
        "n05": (1800.0, 60.0),
        "n06": (2100.0, 60.0),
        "n07": (1800.0, 246.0),
        "n08": (1500.0, 246.0),
        "n09": (1200.0, 246.0),
        "n10": (900.0, 246.0),
        "n11": (600.0, 246.0),
        "n12": (300.0, 246.0),
    }
    assert positions == expected
    rects = node_rects(state.blueprint, "root")
    ids = list(rects)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = rects[ids[i]], rects[ids[j]]
            assert not (
                min(a.right, b.right) - max(a.x, b.x) > 0.0
                and min(a.bottom, b.bottom) - max(a.y, b.y) > 0.0
            ), f"{ids[i]} overlaps {ids[j]}"
    # Snapshot and repeat-layout determinism.
    again = layered_layout(state.blueprint.graph.nodes, state.blueprint.graph.edges, orientation="horizontal")
    assert {k: tuple(v) for k, v in again.positions.items()} == positions


# ---------------------------------------------------------------------------
# 4. Modal file browser blocks global hotkeys and canvas input
# ---------------------------------------------------------------------------
def test_open_save_dialog_blocks_global_hotkeys_and_esc_closes_it(ui, monkeypatch) -> None:
    state, tags = ui
    state.load_preset("photon_mod_loop")
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    _frames(tags, 2)
    positions_before = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    zoom_before = state.graph_zoom

    # Make sure F/A would have found the canvas if the modal guard were absent.
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [400.0, 350.0])
    monkeypatch.setattr(dpg, "is_item_hovered", lambda item: True)
    monkeypatch.setattr(dpg, "is_key_down", lambda key: False)

    dialog = tags["open_browser"]("save")
    assert dialog is not None and dialog.is_open

    handlers = {
        dpg.get_item_configuration(item)["key"]: dpg.get_item_configuration(item)["callback"]
        for item in dpg.get_all_items()
        if dpg.get_item_type(item) == "mvAppItemType::mvKeyPressHandler"
    }
    for key in (dpg.mvKey_Tab, dpg.mvKey_F, dpg.mvKey_A, dpg.mvKey_L):
        assert key in handlers
        dpg.run_callbacks([(handlers[key], None, None, None)])

    assert dialog.is_open is True, "global hotkeys must not close the dialog"
    assert not dpg.does_item_exist("tab_search_popup"), "TAB must not open the palette"
    assert state.graph_zoom == zoom_before, "F/A must not zoom the canvas"
    assert {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == positions_before
    # Wheel / drag are inert while the modal dialog is open.
    tags["on_mouse_wheel"](None, 1.0)
    assert state.graph_zoom == zoom_before
    pan_before = (state.pan_x, state.pan_y)
    tags["zoom_state"]["pan_drag"] = (0.0, 0.0)
    monkeypatch.setattr(dpg, "is_key_down", lambda key: True)
    tags["on_middle_drag"](None, [1, 30.0, 20.0])
    assert (state.pan_x, state.pan_y) == pan_before
    monkeypatch.setattr(dpg, "is_key_down", lambda key: False)

    # The dialog's own Esc handler cancels/closes it (no studio shortcut runs).
    registry = dialog._key_registry
    assert registry is not None
    esc = [
        child
        for child in (dpg.get_item_children(registry, 1) or [])
        if dpg.get_item_type(child) == "mvAppItemType::mvKeyPressHandler"
        and dpg.get_item_configuration(child)["key"] == dpg.mvKey_Escape
    ]
    assert esc
    callback = dpg.get_item_configuration(esc[0])["callback"]
    dpg.run_callbacks([(callback, esc[0], None, None)])
    assert dialog.is_open is False
