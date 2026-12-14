#!/usr/bin/env python
"""Real-viewport verification of the four UI defect fixes.

Builds the real DearPyGui studio in a real 1680x1000 viewport (never calls
render_dearpygui_frame without one) and checks:

1. the L0 drawlist wheel floor and Fit All of a 13-node chain;
2. dragging the terminal input/output port nodes, pan/zoom/fit and reload;
3. auto layout overlap counts and minimum gaps across the four presets;
4. global hotkey / canvas-input isolation while the modal save dialog is open.

Usage: ``python scripts/verify_ui_fixes.py`` (exit 0 when every check passes).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("WEASELLM_VIEWPORT", "1680x1000")

import dearpygui.dearpygui as dpg  # noqa: E402

from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, GraphDef, NodeDef  # noqa: E402
from weasellm.ui import app as app_module  # noqa: E402
from weasellm.ui import canvas as canvas_module  # noqa: E402
from weasellm.ui.app import build_ui  # noqa: E402
from weasellm.ui.layout import LAYOUT_GAP_Y  # noqa: E402
from weasellm.ui.state import AppState  # noqa: E402
from weasellm.ui.viewport import CanvasPlacement, node_rects  # noqa: E402

VIEWPORT = (1680, 1000)
PRESETS = ("llama", "looped", "selectively_tied", "photon_mod_loop")


def _chain_blueprint(n: int = 13) -> ArchBlueprint:
    nodes = [
        NodeDef(
            id=f"n{i:02d}",
            type="Linear",
            params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False},
            position=(float(i * 60), 100.0),
        )
        for i in range(n)
    ]
    edges = [
        EdgeDef(id=f"e{i}", **{"from": f"n{i:02d}:out", "to": f"n{i + 1:02d}:x"})
        for i in range(n - 1)
    ]
    edges.insert(0, EdgeDef(id="e_in", **{"from": "in:ids", "to": "n00:x"}))
    edges.append(EdgeDef(id="e_out", **{"from": f"n{n - 1:02d}:out", "to": "out:logits"}))
    return ArchBlueprint(
        meta=ArchMeta(name="13-node chain"),
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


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


def _outside_nodes(state: AppState, tags: dict) -> list[str]:
    view_w, view_h = tags["zoom_state"]["view_size"]
    placement = CanvasPlacement(
        state.viewport(),
        canvas_module.get_canvas_content_bounds(state.view_blueprint(), "root"),
    )
    outside = []
    for node_id, rect in canvas_module.node_graph_rects(state.view_blueprint(), "root").items():
        x0, y0 = placement.place((rect.x, rect.y))
        x1, y1 = placement.place((rect.right, rect.bottom))
        if x0 < -2.0 or y0 < -2.0 or x1 > view_w + 2.0 or y1 > view_h + 2.0:
            outside.append(node_id)
    return outside


def _overlap_and_gap(state: AppState, live: bool = False) -> tuple[int, float]:
    rects = node_rects(state.blueprint, "root")
    if live:
        merged = {}
        for nid, rect in rects.items():
            size = canvas_module._live_size("root", nid)
            w = max(rect.w, float(size[0])) if size else rect.w
            h = max(rect.h, float(size[1])) if size else rect.h
            from weasellm.ui.viewport import Rect

            merged[nid] = Rect(rect.x, rect.y, w, h)
        rects = merged
    ids = list(rects)
    overlaps = 0
    min_gap = float("inf")
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = rects[ids[i]], rects[ids[j]]
            if min(a.right, b.right) - max(a.x, b.x) > 0.0 and min(a.bottom, b.bottom) - max(a.y, b.y) > 0.0:
                overlaps += 1
            gap = max(max(a.x - b.right, b.x - a.right), max(a.y - b.bottom, b.y - a.bottom))
            min_gap = min(min_gap, gap)
    return overlaps, round(min_gap, 2)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="weasellm-ui-fixes-"))
    os.environ["WEASELLM_FILE_BROWSER_STATE"] = str(tmp / "file_browser.json")
    report: dict = {"viewport": list(VIEWPORT)}
    ok = True

    dpg.create_context()
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(title="WeaselLM UI fixes (real viewport)", width=VIEWPORT[0], height=VIEWPORT[1])
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
        _frames(tags, 8)

        # -- 1. Diagram zoom floor + Fit All of a 13-node chain ------------
        state.load_preset("photon_mod_loop")
        tags["refresh_all"]()
        _frames(tags, 3)
        for _ in range(200):
            tags["apply_zoom"](state.graph_zoom / 1.1, (400.0, 300.0))
        floor = round(float(state.graph_zoom), 6)
        tags["apply_zoom"](0.001, (400.0, 300.0))
        report["1_diagram_floor"] = {
            "after_200_wheel_out": floor,
            "after_tiny_request": round(float(state.graph_zoom), 6),
            "expected": app_module.DIAGRAM_MIN_ZOOM,
        }
        ok &= abs(floor - app_module.DIAGRAM_MIN_ZOOM) < 1e-9
        ok &= abs(float(state.graph_zoom) - app_module.DIAGRAM_MIN_ZOOM) < 1e-9

        state.blueprint = _chain_blueprint(13)
        state.recompute()
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        _frames(tags, 4)
        state.auto_layout_active_graph("horizontal")
        tags["refresh_all"]()
        _frames(tags, 4)
        tags["fit_all"]()
        _frames(tags, 4)
        outside = _outside_nodes(state, tags)
        report["1_chain_fit"] = {
            "nodes": len(state.blueprint.graph.nodes),
            "fit_zoom": round(float(state.graph_zoom), 4),
            "outside_nodes": outside,
        }
        ok &= not outside and float(state.graph_zoom) >= 0.30

        # -- 2. Draggable terminal port nodes through reload ---------------
        state.load_preset("photon_mod_loop")
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        _frames(tags, 4)
        placement = canvas_module.get_canvas_placement()
        assert placement is not None
        in_tag = canvas_module._LIVE_PORT_TAGS["__in__"]
        out_tag = canvas_module._LIVE_PORT_TAGS["__out__"]
        new_in = (70.0, 340.0)
        new_out = (2900.0, 520.0)
        for tag, graph_pos in ((in_tag, new_in), (out_tag, new_out)):
            sx, sy = placement.place(graph_pos)
            dpg.set_item_pos(tag, [float(sx), float(sy)])
        tags["fit_all"]()
        tags["refresh_all"]()
        _frames(tags, 4)
        stored = dict(state.blueprint.graph.port_positions)
        saved = dict(stored)
        tags["pan_by"](90.0, -40.0)
        tags["apply_zoom"](0.85, (300.0, 200.0))
        tags["fit_all"]()
        tags["refresh_all"]()
        _frames(tags, 4)
        after_camera = dict(state.blueprint.graph.port_positions)

        loom = tmp / "ports.loom"
        state.save_loom(loom)
        state.load_loom(loom)
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        _frames(tags, 5)
        reloaded = dict(state.blueprint.graph.port_positions)
        in_pos, out_pos = canvas_module.graph_port_positions(
            state.blueprint, "root", canvas_module.graph_layout_positions(state.blueprint, "root")
        )
        segments = {
            (src, dst): (start, end)
            for _eid, src, dst, start, end in canvas_module.wire_segments(state.blueprint, "root")
        }
        in_size = canvas_module._live_size("root", "__in__") or canvas_module._PORT_SIZES["__in__"]
        out_size = canvas_module._live_size("root", "__out__") or canvas_module._PORT_SIZES["__out__"]
        in_start = segments[("in:ids", "embed:ids")][0]
        out_end = segments[("lm_head:out", "out:logits")][1]
        expected_in_start = (in_pos[0] + in_size[0], in_pos[1] + in_size[1] / 2.0)
        expected_out_end = (out_pos[0], out_pos[1] + out_size[1] / 2.0)
        edges_connect = (
            abs(in_start[0] - expected_in_start[0]) < 1e-6
            and abs(in_start[1] - expected_in_start[1]) < 1e-6
            and abs(out_end[0] - expected_out_end[0]) < 1e-6
            and abs(out_end[1] - expected_out_end[1]) < 1e-6
        )
        report["2_ports"] = {
            "stored_after_drag": {k: [round(v, 1) for v in val] for k, val in stored.items()},
            "unchanged_by_pan_zoom_fit": after_camera == saved,
            "reloaded": {k: [round(v, 1) for v in val] for k, val in reloaded.items()},
            "reload_preserved": reloaded == saved,
            "edges_connect": edges_connect,
        }
        ok &= bool(stored) and after_camera == saved and reloaded == saved and edges_connect

        # -- 3. Auto layout overlap / gaps across presets -------------------
        layout_report: dict = {}
        for preset in PRESETS:
            state.load_preset(preset)
            state.active_graph = "root"
            for orientation in ("horizontal", "vertical"):
                state.auto_layout_active_graph(orientation)
                overlaps, gap = _overlap_and_gap(state)
                # Also measure with the real widget sizes from a live canvas.
                state.l0_edit_mode = True
                tags["refresh_all"]()
                _frames(tags, 4)
                live_overlaps, live_gap = _overlap_and_gap(state, live=True)
                layout_report[f"{preset}/{orientation}"] = {
                    "overlaps": overlaps,
                    "min_gap": gap,
                    "live_overlaps": live_overlaps,
                    "live_min_gap": live_gap,
                }
                ok &= overlaps == 0 and live_overlaps == 0 and gap >= LAYOUT_GAP_Y - 1e-6
        report["3_layout"] = layout_report

        # -- 4. Modal file browser blocks global hotkeys --------------------
        state.load_preset("photon_mod_loop")
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        _frames(tags, 4)
        positions_before = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
        zoom_before = float(state.graph_zoom)
        dialog = tags["open_browser"]("save")
        _frames(tags, 2)
        handlers = {
            dpg.get_item_configuration(item)["key"]: (item, dpg.get_item_configuration(item)["callback"])
            for item in dpg.get_all_items()
            if dpg.get_item_type(item) == "mvAppItemType::mvKeyPressHandler"
        }
        for key in (dpg.mvKey_Tab, dpg.mvKey_F, dpg.mvKey_A, dpg.mvKey_L):
            item, cb = handlers[key]
            dpg.run_callbacks([(cb, item, None, None)])
        _frames(tags, 2)
        still_open = bool(dialog.is_open)
        no_palette = not dpg.does_item_exist("tab_search_popup")
        no_zoom = float(state.graph_zoom) == zoom_before
        no_layout = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == positions_before
        registry = dialog._key_registry
        esc = [
            child
            for child in (dpg.get_item_children(registry, 1) or [])
            if dpg.get_item_type(child) == "mvAppItemType::mvKeyPressHandler"
            and dpg.get_item_configuration(child)["key"] == dpg.mvKey_Escape
        ]
        dpg.run_callbacks([(dpg.get_item_configuration(esc[0])["callback"], esc[0], None, None)])
        _frames(tags, 2)
        report["4_modal"] = {
            "dialog_open_after_tab_f_a_l": still_open,
            "palette_opened": not no_palette,
            "zoom_changed": not no_zoom,
            "layout_changed": not no_layout,
            "dialog_closed_by_esc": not bool(dialog.is_open),
        }
        ok &= still_open and no_palette and no_zoom and no_layout and not bool(dialog.is_open)
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()

    report["ok"] = bool(ok)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
