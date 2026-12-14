#!/usr/bin/env python
"""Real-viewport evidence for Auto Layout V2.

Builds the real studio in a 1680x1000 DearPyGui viewport and reports, per preset
and mode: overlaps (estimated and live widget rects), minimum gaps, canvas area,
crossing counts, determinism, semantic strategy/features, UI mode switching,
one-step undo/redo, semantic zoom levels, edge styles and export invariance.

Usage: ``python scripts/verify_layout_v2.py`` (exit 0 when every check passes).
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

from weasellm.main import export_blueprint  # noqa: E402
from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, GraphDef, NodeDef  # noqa: E402
from weasellm.ui import canvas as canvas_module  # noqa: E402
from weasellm.ui.app import build_ui  # noqa: E402
from weasellm.ui.layout import (  # noqa: E402
    COMPACT_GAP_Y,
    LAYOUT_MODES,
    classify_edges,
    edge_crossings,
    layered_layout,
)
from weasellm.ui.state import AppState  # noqa: E402
from weasellm.ui.viewport import Rect, Viewport, node_rects  # noqa: E402

VIEWPORT = (1680, 1000)
PRESETS = ("llama", "looped", "moe", "photon", "photon_mod_loop")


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


def _overlap_gap(state: AppState, live: bool = False) -> tuple[int, float]:
    rects = node_rects(state.blueprint, "root")
    if live:
        merged = {}
        for nid, rect in rects.items():
            tag_entry = canvas_module._LIVE_NODE_TAGS.get(nid)
            size = None
            if tag_entry is not None:
                with contextlib.suppress(Exception):
                    measured = dpg.get_item_rect_size(tag_entry[0])
                    if measured and measured[0] > 4 and measured[1] > 4:
                        size = measured
            if size is None:
                size = canvas_module._live_size("root", nid)
            w = max(rect.w, float(size[0])) if size else rect.w
            h = max(rect.h, float(size[1])) if size else rect.h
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


def _multibranch() -> ArchBlueprint:
    ids = ["src", "left", "right", "left2", "right2", "merge", "tail"]
    nodes = [
        NodeDef(
            id=nid,
            type="Linear",
            params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False},
        )
        for nid in ids
    ]
    pairs = [
        ("src", "left"),
        ("src", "right"),
        ("left", "left2"),
        ("right", "right2"),
        ("left2", "merge"),
        ("right2", "merge"),
        ("src", "tail"),
        ("merge", "tail"),
    ]
    edges = [
        EdgeDef(id=f"m{i}", **{"from": f"{a}:out", "to": f"{b}:x"}) for i, (a, b) in enumerate(pairs)
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="multi-branch"),
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _strip_layout(payload):
    if isinstance(payload, dict):
        return {
            key: _strip_layout(value)
            for key, value in payload.items()
            if key not in {"position", "port_positions", "layout_mode"}
        }
    if isinstance(payload, list):
        return [_strip_layout(value) for value in payload]
    return payload


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="weasellm-layout-v2-"))
    os.environ["WEASELLM_FILE_BROWSER_STATE"] = str(tmp / "fb.json")
    report: dict = {"viewport": list(VIEWPORT)}
    ok = True

    dpg.create_context()
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(title="WeaselLM Auto Layout V2 (real viewport)", width=VIEWPORT[0], height=VIEWPORT[1])
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
        _frames(tags, 8)

        # -- layouts: overlap / gap / area / determinism --------------------
        layouts: dict = {}
        for preset in PRESETS:
            state.load_preset(preset)
            state.active_graph = "root"
            for mode in LAYOUT_MODES:
                state.auto_layout_active_graph(mode)
                first = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
                result = layered_layout(
                    state.blueprint.graph.nodes,
                    state.blueprint.graph.edges,
                    mode=mode,
                )
                second = layered_layout(
                    list(reversed(state.blueprint.graph.nodes)),
                    list(reversed(state.blueprint.graph.edges)),
                    mode=mode,
                )
                deterministic = (
                    {k: tuple(v) for k, v in result.positions.items()}
                    == {k: tuple(v) for k, v in second.positions.items()}
                )
                # Real widget rectangles after layout + Fit All.
                state.l0_edit_mode = True
                tags["refresh_all"]()
                _frames(tags, 3)
                tags["fit_all"]()
                _frames(tags, 3)
                tags["refresh_all"]()
                _frames(tags, 3)
                overlaps, gap = _overlap_gap(state, live=False)
                live_overlaps, live_gap = _overlap_gap(state, live=True)
                layouts[f"{preset}/{mode}"] = {
                    "overlaps": overlaps,
                    "min_gap": gap,
                    "live_overlaps": live_overlaps,
                    "live_min_gap": live_gap,
                    "area": round(result.width * result.height),
                    "width": round(result.width, 1),
                    "height": round(result.height, 1),
                    "lines": result.lines,
                    "crossings": result.crossings,
                    "strategy": result.strategy,
                    "features": list(result.features),
                    "deterministic": deterministic,
                }
                ok &= (
                    overlaps == 0
                    and live_overlaps == 0
                    and gap >= COMPACT_GAP_Y - 1e-6
                    and deterministic
                    and state.blueprint.graph.layout_mode == mode
                )
        report["layouts"] = layouts

        # -- crossings: V2 vs naive order on a bipartite crossing fixture ---
        ids = ["a", "b", "c", "x", "y", "z"]
        fixture_nodes = [
            NodeDef(id=nid, type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model"})
            for nid in ids
        ]
        fixture_edges = [
            EdgeDef(id=f"c{i}", **{"from": f"{a}:out", "to": f"{b}:x"})
            for i, (a, b) in enumerate([("a", "z"), ("b", "y"), ("c", "x")])
        ]
        result = layered_layout(fixture_nodes, fixture_edges, mode="horizontal")
        naive = edge_crossings([sorted(layer) for layer in result.layers], fixture_edges)
        # Multi-branch hand-built DAG: layering, parallel branches and a skip edge.
        bp = _multibranch()
        branch_result = layered_layout(bp.graph.nodes, bp.graph.edges, mode="horizontal")
        kinds = classify_edges(bp.graph.nodes, bp.graph.edges)
        report["crossings"] = {
            "naive": naive,
            "v2": result.crossings,
            "multibranch_layers": [list(layer) for layer in branch_result.layers],
            "multibranch_residual_edges": [eid for eid, kind in kinds.items() if kind == "residual"],
        }
        ok &= result.crossings < naive

        # -- semantic strategy / features ----------------------------------
        state.load_preset("photon_mod_loop")
        state.active_graph = "root"
        semantic = layered_layout(state.blueprint.graph.nodes, state.blueprint.graph.edges, mode="semantic")
        report["semantic"] = {
            "strategy": semantic.strategy,
            "features": list(semantic.features),
            "arms": len(semantic.layers),
        }
        ok &= semantic.strategy == "semantic-u" and "chunk_unchunk" in semantic.features
        fallback = layered_layout(*_preset_graph(state, "llama"), mode="semantic")
        report["semantic"]["fallback_llama"] = fallback.strategy
        ok &= fallback.strategy == "layered"

        # -- UI shortcuts, one-step undo/redo, mode switching --------------
        state.load_preset("photon_mod_loop")
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        _frames(tags, 3)
        original = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
        depth = state.history.undo_depth()
        g_handler = next(
            i
            for i in dpg.get_all_items()
            if dpg.get_item_type(i) == "mvAppItemType::mvKeyPressHandler"
            and dpg.get_item_configuration(i).get("key") == dpg.mvKey_G
        )
        # Fire the registered G shortcut through DearPyGui's callback dispatch.
        dpg.run_callbacks(
            [(dpg.get_item_configuration(g_handler)["callback"], g_handler, None, None)]
        )
        _frames(tags, 3)
        after_layout = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
        undo_steps = state.history.undo_depth() - depth
        tags["undo"]()
        _frames(tags, 2)
        after_undo = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
        tags["redo"]()
        _frames(tags, 2)
        after_redo = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
        report["undo_redo"] = {
            "shortcut_layout_mode": state.blueprint.graph.layout_mode,
            "undo_steps_for_layout": undo_steps,
            "changed": after_layout != original,
            "undo_restores_original": after_undo == original,
            "redo_restores_layout": after_redo == after_layout,
        }
        ok &= undo_steps == 1 and after_layout != original and after_undo == original and after_redo == after_layout

        # -- semantic zoom: detail levels and actual node texts -------------
        state.load_preset("llama")
        state.dive_into("L1", "llama_block")
        tags["refresh_all"]()
        _frames(tags, 3)

        def node_texts(local_state: AppState, zoom: float) -> list[str]:
            local_state.set_viewport(Viewport(zoom, 0.0, 0.0))
            tags["render_view"]()
            entry = canvas_module._LIVE_NODE_TAGS["attn"][0]
            out: list[str] = []

            def walk(item) -> None:
                try:
                    children = dpg.get_item_children(item, 1) or []
                except Exception:  # noqa: BLE001
                    return
                for child in children:
                    with contextlib.suppress(Exception):
                        value = dpg.get_value(child)
                        if isinstance(value, str):
                            out.append(value)
                    walk(child)

            walk(entry)
            return out

        full = node_texts(state, 1.0)
        compact = node_texts(state, 0.7)
        minimal = node_texts(state, 0.4)
        report["semantic_zoom"] = {
            "level_1.0": canvas_module.semantic_detail_level(1.0),
            "level_0.7": canvas_module.semantic_detail_level(0.7),
            "level_0.4": canvas_module.semantic_detail_level(0.4),
            "description_full": "关联上下文信息" in full,
            "description_compact": "关联上下文信息" in compact,
            "badge_compact": "HEADS 16/4" in compact,
            "badge_minimal": "HEADS 16/4" in minimal,
            "ports_minimal": ("输入" in minimal and "输出" in minimal),
        }
        ok &= (
            "关联上下文信息" in full
            and "关联上下文信息" not in compact
            and "HEADS 16/4" in compact
            and "HEADS 16/4" not in minimal
            and "输入" in minimal
        )

        # -- edge styles: main vs residual ---------------------------------
        state.load_preset("photon_mod_loop")
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        _frames(tags, 3)
        kinds = classify_edges(state.blueprint.graph.nodes, state.blueprint.graph.edges)
        themes: dict[str, object] = {}
        for eid, kind in kinds.items():
            lid = canvas_module._LIVE_LINK_TAGS.get(eid)
            if lid is None:
                continue
            with contextlib.suppress(Exception):
                themes[eid] = dpg.get_item_theme(lid)
        main_themes = {themes[eid] for eid, kind in kinds.items() if kind == "main" and eid in themes}
        residual_themes = {themes[eid] for eid, kind in kinds.items() if kind == "residual" and eid in themes}
        report["edge_styles"] = {
            "main_edges": sum(1 for kind in kinds.values() if kind == "main"),
            "residual_edges": sum(1 for kind in kinds.values() if kind == "residual"),
            "distinct_styles": bool(main_themes) and bool(residual_themes) and main_themes.isdisjoint(residual_themes),
        }
        ok &= bool(main_themes) and bool(residual_themes) and main_themes.isdisjoint(residual_themes)

        # -- export invariance ---------------------------------------------
        state.load_preset("photon_mod_loop")
        state.active_graph = "root"
        before = state.blueprint.model_copy(deep=True)
        before_dir = tmp / "before"
        export_blueprint(before, before_dir)
        state.auto_layout_active_graph("semantic")
        state.recompute()
        after_dir = tmp / "after"
        export_blueprint(state.blueprint, after_dir)
        before_code = {
            p.relative_to(before_dir).as_posix(): p.read_bytes()
            for p in before_dir.rglob("*")
            if p.is_file() and p.name != "architecture.json"
        }
        after_code = {
            p.relative_to(after_dir).as_posix(): p.read_bytes()
            for p in after_dir.rglob("*")
            if p.is_file() and p.name != "architecture.json"
        }
        metadata_equal = _strip_layout(before.model_dump(mode="json", by_alias=True)) == _strip_layout(
            state.blueprint.model_dump(mode="json", by_alias=True)
        )
        report["export_invariance"] = {
            "layout_metadata_only": metadata_equal,
            "code_files_identical": before_code == after_code,
            "code_files": len(before_code),
        }
        ok &= metadata_equal and before_code == after_code
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()

    report["ok"] = bool(ok)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0 if ok else 1


def _preset_graph(state: AppState, preset: str):
    state.load_preset(preset)
    state.active_graph = "root"
    return state.blueprint.graph.nodes, state.blueprint.graph.edges


if __name__ == "__main__":
    raise SystemExit(main())
