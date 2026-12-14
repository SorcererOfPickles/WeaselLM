"""Auto Layout V2 tests: layered/semantic/compact modes, determinism, undo, modes,
per-level layout storage, semantic zoom, edge styles and export invariance.
"""

from __future__ import annotations

import contextlib
import copy
import json
from pathlib import Path

import dearpygui.dearpygui as dpg
import pytest

from weasellm.main import export_blueprint
from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, GraphDef, NodeDef
from weasellm.ui import app as app_module
from weasellm.ui import canvas as canvas_module
from weasellm.ui.app import build_ui
from weasellm.ui.layout import (
    COMPACT_GAP_Y,
    LAYOUT_MODES,
    classify_edges,
    edge_crossings,
    layered_layout,
)
from weasellm.ui.state import AppState
from weasellm.ui.viewport import Viewport, node_rects

PRESETS = ("llama", "looped", "moe", "photon", "photon_mod_loop")


@pytest.fixture()
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("WEASELLM_FILE_BROWSER_STATE", str(tmp_path / "fb.json"))
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


def _frames(tags: dict, n: int = 1) -> None:
    for _ in range(max(1, int(n))):
        zs = tags["zoom_state"]
        if zs.get("refresh_all"):
            zs["refresh_all"] = False
            zs["dirty"] = False
            tags["refresh_all"]()
        elif zs.get("dirty"):
            zs["dirty"] = False
            tags["render_view"]()


def _assert_no_overlap(rects: dict, label: str = "") -> None:
    ids = list(rects)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = rects[ids[i]], rects[ids[j]]
            ox = min(a.right, b.right) - max(a.x, b.x)
            oy = min(a.bottom, b.bottom) - max(a.y, b.y)
            assert not (ox > 0.0 and oy > 0.0), f"{label}: {ids[i]} overlaps {ids[j]}"
            gap = max(max(a.x - b.right, b.x - a.right), max(a.y - b.bottom, b.y - a.bottom))
            assert gap >= COMPACT_GAP_Y - 1e-6, f"{label}: gap {gap} too small ({ids[i]}, {ids[j]})"


def _all_texts(root) -> list[str]:
    out: list[str] = []

    def walk(item) -> None:
        try:
            children = dpg.get_item_children(item, 1) or []
        except Exception:  # noqa: BLE001
            return
        for child in children:
            try:
                value = dpg.get_value(child)
            except Exception:  # noqa: BLE001
                value = None
            if isinstance(value, str):
                out.append(value)
            walk(child)

    walk(root)
    return out


def _key_handlers() -> dict[int, tuple[object, object]]:
    return {
        dpg.get_item_configuration(item)["key"]: (item, dpg.get_item_configuration(item)["callback"])
        for item in dpg.get_all_items()
        if dpg.get_item_type(item) == "mvAppItemType::mvKeyPressHandler"
    }


def _multibranch_blueprint() -> ArchBlueprint:
    """Two parallel branches that merge, plus a cross-layer skip edge."""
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
        ("src", "tail"),  # cross-layer residual skip over the whole branch block
        ("merge", "tail"),
    ]
    edges = [
        EdgeDef(id=f"m{i}", **{"from": f"{a}:out", "to": f"{b}:x"}) for i, (a, b) in enumerate(pairs)
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="multi-branch"),
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


# ---------------------------------------------------------------------------
# Layout engine acceptance across architectures / modes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("mode", LAYOUT_MODES)
def test_v2_zero_overlap_for_archetypes_and_modes(preset: str, mode: str) -> None:
    state = AppState()
    state.load_preset(preset)
    state.active_graph = "root"
    state.auto_layout_active_graph(mode)
    assert state.blueprint.graph.layout_mode == mode
    rects = node_rects(state.blueprint, "root")
    assert len(rects) == len(state.blueprint.graph.nodes)
    _assert_no_overlap(rects, f"{preset}/{mode}")


def test_v2_multibranch_layering_parallel_branches_and_skip() -> None:
    bp = _multibranch_blueprint()
    for mode in LAYOUT_MODES:
        result = layered_layout(bp.graph.nodes, bp.graph.edges, mode=mode)
        assert set(result.positions) == {n.id for n in bp.graph.nodes}
        assert all(
            all(abs(value) != float("inf") for value in pos) for pos in result.positions.values()
        )
    result = layered_layout(bp.graph.nodes, bp.graph.edges, mode="horizontal")
    layer_of = {
        nid: index for index, layer in enumerate(result.layers) for nid in layer
    }
    # Parallel branches share the same layer; the merge follows both, the tail last.
    assert layer_of["left"] == layer_of["right"]
    assert layer_of["left2"] != layer_of["left"]
    assert layer_of["merge"] > max(layer_of["left2"], layer_of["right2"])
    assert layer_of["tail"] == max(layer_of.values())
    rects = node_rects(bp, "root", node_positions=result.positions)
    _assert_no_overlap(rects, "multibranch/horizontal")
    # Cross-layer residual edge is classified differently from the main flow.
    kinds = classify_edges(bp.graph.nodes, bp.graph.edges)
    assert kinds["m6"] == "residual"
    assert kinds["m0"] == "main"


def test_v2_reduces_crossings_against_naive_order() -> None:
    ids = ["a", "b", "c", "x", "y", "z"]
    nodes = [
        NodeDef(id=nid, type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model"})
        for nid in ids
    ]
    pairs = [("a", "z"), ("b", "y"), ("c", "x")]
    edges = [EdgeDef(id=f"e{i}", **{"from": f"{s}:out", "to": f"{t}:x"}) for i, (s, t) in enumerate(pairs)]
    result = layered_layout(nodes, edges, mode="horizontal")
    naive_layers = [sorted(layer) for layer in result.layers]
    naive = edge_crossings(naive_layers, edges)
    assert naive > 0, "the fixture must have crossings in naive order"
    assert result.crossings < naive, (result.crossings, naive)
    assert result.crossings == 0


def test_v2_semantic_mode_recognises_photon_and_falls_back_otherwise() -> None:
    for preset in ("photon", "photon_mod_loop"):
        state = AppState()
        state.load_preset(preset)
        result = layered_layout(state.blueprint.graph.nodes, state.blueprint.graph.edges, mode="semantic")
        assert result.strategy == "semantic-u", (preset, result.strategy, result.features)
        assert set(result.features) >= {
            "chunk_unchunk",
            "multi_level_compression",
            "lateral_skips",
            "repeat",
        }
        assert result.layers
        split = (len(result.layers) - 1) // 2
        left_ids = [nid for layer in result.layers[: split + 1] for nid in layer]
        right_ids = [nid for layer in result.layers[split + 1 :] for nid in layer]
        assert left_ids and right_ids
        left_x = [result.positions[nid][0] for nid in left_ids]
        right_x = [result.positions[nid][0] for nid in right_ids]
        assert max(left_x) < min(right_x), "U-shape arms must not interleave"
        # Left arm flows down, right arm flows back up.
        assert result.positions[left_ids[0]][1] < result.positions[left_ids[-1]][1]
        assert result.positions[right_ids[-1]][1] < result.positions[right_ids[0]][1]
    for preset in ("llama", "looped", "moe"):
        state = AppState()
        state.load_preset(preset)
        result = layered_layout(state.blueprint.graph.nodes, state.blueprint.graph.edges, mode="semantic")
        assert result.strategy == "layered"
        assert "chunk_unchunk" not in result.features


def test_v2_semantic_detection_uses_types_not_names() -> None:
    state = AppState()
    state.load_preset("photon")
    bp = state.blueprint
    id_map = {node.id: f"v{i}" for i, node in enumerate(bp.graph.nodes)}
    renamed_nodes = [
        NodeDef(
            id=id_map[node.id],
            type=node.type,
            params=dict(node.params),
            position=node.position,
        )
        for node in reversed(bp.graph.nodes)
    ]
    renamed_edges = [
        EdgeDef(
            id=f"r{i}",
            **{
                "from": ":".join([id_map.get(edge.source.split(":")[0], edge.source.split(":")[0]), edge.source.split(":", 1)[1]]),
                "to": ":".join([id_map.get(edge.target.split(":")[0], edge.target.split(":")[0]), edge.target.split(":", 1)[1]]),
            },
        )
        for i, edge in enumerate(reversed(bp.graph.edges))
    ]
    result = layered_layout(renamed_nodes, renamed_edges, mode="semantic")
    assert result.strategy == "semantic-u"
    assert set(result.features) >= {"chunk_unchunk", "multi_level_compression", "lateral_skips"}


def test_v2_creation_order_independence_and_repeat_determinism() -> None:
    state = AppState()
    state.load_preset("photon_mod_loop")
    state.active_graph = "root"
    state.auto_layout_active_graph("semantic")
    first = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    state.auto_layout_active_graph("semantic")
    assert {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == first
    # Reverse node/edge document order: the topology-driven layout must not change.
    state.blueprint.graph.nodes.reverse()
    state.blueprint.graph.edges.reverse()
    state.auto_layout_active_graph("semantic")
    assert {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == first


def test_v2_one_step_undo_redo_restores_positions_and_mode() -> None:
    state = AppState()
    state.load_preset("photon_mod_loop")
    state.active_graph = "root"
    original = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    original_mode = state.blueprint.graph.layout_mode
    original_ports = dict(state.blueprint.graph.port_positions)
    depth = state.history.undo_depth()
    state.auto_layout_active_graph("semantic")
    laid_out = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    assert laid_out != original
    assert state.history.undo_depth() == depth + 1, "layout must be exactly ONE undo step"
    assert state.blueprint.graph.layout_mode == "semantic"
    assert state.undo() is True
    assert {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == original
    assert state.blueprint.graph.layout_mode == original_mode
    assert state.blueprint.graph.port_positions == original_ports
    assert state.redo() is True
    assert {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == laid_out
    assert state.blueprint.graph.layout_mode == "semantic"


def test_v2_mode_switching_and_selected_only_layout() -> None:
    state = AppState()
    state.load_preset("photon_mod_loop")
    state.active_graph = "root"
    snapshots = {}
    for mode in LAYOUT_MODES:
        state.blueprint.graph.layout_mode = "horizontal"
        state.auto_layout_active_graph(mode)
        assert state.blueprint.graph.layout_mode == mode
        snapshots[mode] = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    assert snapshots["semantic"] != snapshots["horizontal"]
    assert snapshots["vertical"] != snapshots["horizontal"]
    assert snapshots["compact"] != snapshots["horizontal"]

    # Selected-only layout: unselected nodes keep their positions exactly.
    state.auto_layout_active_graph("horizontal")
    before = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    selected = ["embed", "chunk1"]
    state.auto_layout_active_graph("vertical", selected_ids=selected)
    after = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    for nid in before:
        if nid in selected:
            assert after[nid] != before[nid] or nid == "embed"  # at least one moved
        else:
            assert after[nid] == before[nid]


def test_v2_layout_storage_is_independent_per_level() -> None:
    state = AppState()
    state.load_preset("photon_mod_loop")
    root_before = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    state.auto_layout_active_graph("horizontal")
    root_h = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    assert root_h != root_before

    # L1 block subgraph gets its own layout mode/positions; the root is untouched.
    state.dive_into("L1", "llama_block")
    state.auto_layout_active_graph("vertical")
    block = state.blueprint.subgraphs["llama_block"]
    assert block.layout_mode == "vertical"
    assert {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == root_h
    block_v = {n.id: tuple(n.position) for n in block.nodes}

    # L3 derived preview gets its own layout; neither root nor L1 changes.
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    state.auto_layout_active_graph("semantic")
    assert state.active_l3_graph() is not None
    assert state.active_l3_graph().layout_mode == "semantic"
    assert state.blueprint.l3_graphs == {}
    assert {n.id: tuple(n.position) for n in state.blueprint.graph.nodes} == root_h
    assert {n.id: tuple(n.position) for n in state.blueprint.subgraphs["llama_block"].nodes} == block_v
    # Going back to L1 shows its own stored layout, untouched by L3.
    state.dive_into("L1", "llama_block")
    assert state.blueprint.subgraphs["llama_block"].layout_mode == "vertical"
    assert {n.id: tuple(n.position) for n in state.blueprint.subgraphs["llama_block"].nodes} == block_v


# ---------------------------------------------------------------------------
# Layout metadata only / export invariance
# ---------------------------------------------------------------------------
def _strip_layout_metadata(payload):
    if isinstance(payload, dict):
        return {
            key: _strip_layout_metadata(value)
            for key, value in payload.items()
            if key not in {"position", "port_positions", "layout_mode"}
        }
    if isinstance(payload, list):
        return [_strip_layout_metadata(value) for value in payload]
    return payload


def test_v2_layout_changes_metadata_only_and_export_is_identical(tmp_path: Path) -> None:
    state = AppState()
    state.load_preset("photon_mod_loop")
    state.active_graph = "root"
    before = state.blueprint.model_copy(deep=True)
    before_dir = tmp_path / "before"
    export_blueprint(before, before_dir)

    state.auto_layout_active_graph("semantic")
    state.recompute()
    after = state.blueprint
    after_dir = tmp_path / "after"
    export_blueprint(after, after_dir)

    assert _strip_layout_metadata(before.model_dump(mode="json", by_alias=True)) == _strip_layout_metadata(
        after.model_dump(mode="json", by_alias=True)
    ), "layout may only change position/port_positions/layout_mode metadata"
    before_files = {
        p.relative_to(before_dir).as_posix(): p.read_bytes()
        for p in before_dir.rglob("*")
        if p.is_file() and p.name != "architecture.json"
    }
    after_files = {
        p.relative_to(after_dir).as_posix(): p.read_bytes()
        for p in after_dir.rglob("*")
        if p.is_file() and p.name != "architecture.json"
    }
    assert before_files.keys() == after_files.keys()
    for rel, data in before_files.items():
        assert after_files[rel] == data, f"exported code changed after layout: {rel}"


# ---------------------------------------------------------------------------
# UI: modes, menu entries, shortcuts, fit-after, semantic zoom, edge styles
# ---------------------------------------------------------------------------
def test_v2_menu_shortcuts_and_fit_after(ui, monkeypatch) -> None:
    state, tags = ui
    state.load_preset("photon_mod_loop")
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    _frames(tags, 2)
    assert tags["view_kind"]() == "graph"

    # Menu entries for every mode + the two options exist.
    labels = {
        dpg.get_item_configuration(item).get("label")
        for item in dpg.get_all_items()
        if dpg.get_item_type(item) == "mvAppItemType::mvMenuItem"
    }
    from weasellm.ui.i18n import t

    for key in (
        "edit.autolayout",
        "edit.autolayout_vertical",
        "edit.autolayout_semantic",
        "edit.autolayout_compact",
        "edit.autolayout_fit",
        "edit.autolayout_selected",
    ):
        assert t(key) in labels, (key, t(key))
    assert dpg.does_item_exist("layout_fit_after")
    assert dpg.does_item_exist("layout_selected_only")

    handlers = _key_handlers()
    assert dpg.mvKey_L in handlers and dpg.mvKey_G in handlers

    # L (no shift) -> horizontal; Shift+L -> vertical; G -> semantic.
    monkeypatch.setattr(dpg, "is_key_down", lambda key: False)
    item, cb = handlers[dpg.mvKey_L]
    dpg.run_callbacks([(cb, item, None, None)])
    assert state.blueprint.subgraphs["llama_block"].layout_mode == "horizontal"
    monkeypatch.setattr(dpg, "is_key_down", lambda key: key in (dpg.mvKey_LShift, dpg.mvKey_RShift))
    dpg.run_callbacks([(cb, item, None, None)])
    assert state.blueprint.subgraphs["llama_block"].layout_mode == "vertical"
    monkeypatch.setattr(dpg, "is_key_down", lambda key: False)
    item_g, cb_g = handlers[dpg.mvKey_G]
    dpg.run_callbacks([(cb_g, item_g, None, None)])
    assert state.blueprint.subgraphs["llama_block"].layout_mode == "semantic"

    # Fit-to-view option: layout then fit the canvas (Inspector width stays out).
    tags["layout_options"]["fit_after"] = True
    state.set_viewport(Viewport(3.0, 0.0, 0.0))
    tags["auto_layout"]("vertical")
    _frames(tags, 2)
    assert state.graph_zoom != 3.0
    assert state.blueprint.subgraphs["llama_block"].layout_mode == "vertical"
    tags["layout_options"]["fit_after"] = False


def test_v2_selected_only_option_via_ui(ui, monkeypatch) -> None:
    state, tags = ui
    state.load_preset("photon_mod_loop")
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    _frames(tags, 2)
    before = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: ["embed"])
    tags["layout_options"]["selected_only"] = True
    tags["auto_layout"]("vertical")
    after = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    for nid in before:
        if nid != "embed":
            assert after[nid] == before[nid], f"unselected node {nid} moved"
    tags["layout_options"]["selected_only"] = False


def test_v2_semantic_zoom_progressively_hides_secondary_details(ui) -> None:
    state, tags = ui
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    _frames(tags, 2)
    assert tags["view_kind"]() == "graph"
    assert canvas_module.semantic_detail_level(1.0) == "full"
    assert canvas_module.semantic_detail_level(0.7) == "compact"
    assert canvas_module.semantic_detail_level(0.4) == "minimal"

    def texts_at(zoom: float) -> list[str]:
        state.set_viewport(Viewport(zoom, 0.0, 0.0))
        tags["render_view"]()
        attn_tag = canvas_module._LIVE_NODE_TAGS["attn"][0]
        return _all_texts(attn_tag)

    full = texts_at(1.0)
    assert "关联上下文信息" in full and "HEADS 16/4" in full
    compact = texts_at(0.7)
    assert "关联上下文信息" not in compact, "description should hide below 85%"
    assert "HEADS 16/4" in compact, "tech badges stay one step longer"
    assert "输入" in compact and "输出" in compact, "ports stay visible"
    minimal = texts_at(0.4)
    assert "HEADS 16/4" not in minimal, "tech badges hide at minimal zoom"
    assert "输入" in minimal and "输出" in minimal, "ports stay visible at minimal zoom"


def test_v2_main_flow_and_residual_edges_have_different_styles(ui) -> None:
    state, tags = ui
    state.load_preset("photon_mod_loop")
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    _frames(tags, 2)
    kinds = classify_edges(state.blueprint.graph.nodes, state.blueprint.graph.edges)
    assert "residual" in kinds.values() and "main" in kinds.values()
    link_tags = canvas_module._LIVE_LINK_TAGS
    themes: dict[str, object] = {}
    for edge_id, kind in kinds.items():
        link_id = link_tags.get(edge_id)
        assert link_id is not None, edge_id
        try:
            themes[edge_id] = dpg.get_item_theme(link_id)
        except Exception:  # noqa: BLE001
            themes[edge_id] = None
    residual_themes = {themes[eid] for eid, kind in kinds.items() if kind == "residual"}
    main_themes = {themes[eid] for eid, kind in kinds.items() if kind == "main"}
    assert residual_themes and main_themes
    assert residual_themes.isdisjoint(main_themes), (residual_themes, main_themes)
