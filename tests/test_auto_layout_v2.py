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
from weasellm.ui import layout as layout_module
from weasellm.ui.app import build_ui
from weasellm.ui.layout import (
    COMPACT_GAP_Y,
    LAYOUT_GAP_Y,
    LAYOUT_MODES,
    SEMANTIC_LANES,
    classify_edges,
    edge_crossings,
    layered_layout,
    node_footprint,
    segment_crossings,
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


def _semantic_positions(bp: ArchBlueprint) -> dict[str, tuple[float, float]]:
    """Positions of the pre-lane (V2.1) semantic layout, for before/after evidence."""
    node_ids = [str(n.id) for n in bp.graph.nodes]
    wanted = set(node_ids)
    node_types = {str(n.id): str(getattr(n, "type", "")) for n in bp.graph.nodes}
    edge_pairs: list[tuple[str, str]] = []
    for edge in bp.graph.edges:
        src, dst = layout_module._edge_endpoints(edge)
        if src != dst and src in wanted and dst in wanted:
            if layout_module._is_loop_feedback_edge(edge, node_types):
                continue
            edge_pairs.append((src, dst))
    preds, succs, rank = layout_module._topology(node_ids, edge_pairs)
    layers: dict[int, list[str]] = {}
    for nid in node_ids:
        layers.setdefault(rank[nid], []).append(nid)
    order, _ = layout_module._order_layers(layers, preds, succs, edge_pairs, rank)
    ordered_layers = [order[r] for r in sorted(order)]
    footprints = {
        str(n.id): layout_module.node_footprint(n) for n in bp.graph.nodes
    }
    features = layout_module._semantic_features(
        node_types, edge_pairs, rank, preds, succs
    )
    if layout_module._semantic_detected(features):
        positions, _lines, _w, _h = layout_module._semantic_u_pack(
            ordered_layers, footprints
        )
    else:
        positions, _lines, _w, _h = layout_module._snake_pack(
            ordered_layers, footprints, orientation="horizontal"
        )
    return positions


def _visual_crossings(
    bp: ArchBlueprint, positions: dict[str, tuple[float, float]]
) -> int:
    rects = node_rects(bp, "root", node_positions=positions)
    sizes = {nid: (rect.w, rect.h) for nid, rect in rects.items()}
    return segment_crossings(positions, sizes, bp.graph.edges)


def _edge_midpoint(bp: ArchBlueprint, positions, edge) -> tuple[float, float]:
    rects = node_rects(bp, "root", node_positions=positions)
    src, dst = layout_module._edge_endpoints(edge)
    start = (rects[src].right, rects[src].cy)
    end = (rects[dst].x, rects[dst].cy)
    return ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)


def _barycenter_fixture() -> ArchBlueprint:
    """PHOTON-like lane graph with two same-rank encoder branches.

    ``p1`` has a lateral skip to the bottleneck Add (row 2), while ``p2`` skips
    to the head norm (row 0), so the barycentre order of the pair is p2, p1 and
    differs from their id order.
    """
    specs = [
        ("embed", "TokenEmbedding"),
        ("chunk1", "Chunk"),
        ("p1", "Linear"),
        ("p2", "Linear"),
        ("chunk2", "Chunk"),
        ("enc2", "Repeat"),
        ("unchunk2", "Unchunk"),
        ("lat1_fuse", "Add"),
        ("unchunk1", "Unchunk"),
        ("final_norm", "RMSNorm"),
        ("lm_head", "Linear"),
    ]
    nodes = [NodeDef(id=nid, type=ntype, params={}) for nid, ntype in specs]
    pairs = [
        ("embed", "chunk1"),
        ("chunk1", "p1"),
        ("chunk1", "p2"),
        ("p1", "chunk2"),
        ("p2", "chunk2"),
        ("chunk2", "enc2"),
        ("enc2", "unchunk2"),
        ("unchunk2", "lat1_fuse"),
        ("p1", "lat1_fuse"),
        ("lat1_fuse", "unchunk1"),
        ("unchunk1", "final_norm"),
        ("p2", "final_norm"),
        ("final_norm", "lm_head"),
    ]
    edges = [
        EdgeDef(id=f"b{i}", **{"from": f"{a}:out", "to": f"{b}:x"})
        for i, (a, b) in enumerate(pairs)
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="lane-barycenter"),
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
            "semantic_lanes",
        }
        assert result.layers
        # The four semantic lanes replace the old rank-split arms: encoder and
        # decoder are still the two U arms, the bottleneck lane turns the flow,
        # and the head lane is the fixed tail at the far right.
        assert len(result.lanes) == len(SEMANTIC_LANES) == 4
        lane_of = dict(result.lane_of)
        assert set(lane_of) == {n.id for n in state.blueprint.graph.nodes}
        encoder, bottleneck, decoder, head = result.lanes
        assert all(lane_of[nid] == "encoder" for nid in encoder)
        assert all(lane_of[nid] == "bottleneck" for nid in bottleneck)
        assert all(lane_of[nid] == "decoder" for nid in decoder)
        assert all(lane_of[nid] == "head" for nid in head)
        rects = node_rects(state.blueprint, "root", node_positions=result.positions)
        assert max(rects[nid].right for nid in encoder) < min(rects[nid].x for nid in bottleneck)
        assert max(rects[nid].right for nid in bottleneck) < min(rects[nid].x for nid in decoder)
        assert max(rects[nid].right for nid in decoder) < min(rects[nid].x for nid in head)
        # Left arm flows down, right arm flows back up (flow order = rank order).
        encoder_flow = [nid for layer in result.layers for nid in layer if lane_of[nid] == "encoder"]
        decoder_flow = [nid for layer in result.layers for nid in layer if lane_of[nid] == "decoder"]
        assert rects[encoder_flow[0]].cy < rects[encoder_flow[-1]].cy
        assert rects[decoder_flow[-1]].cy < rects[decoder_flow[0]].cy
    for preset in ("llama", "looped", "moe", "selectively_tied"):
        state = AppState()
        state.load_preset(preset)
        result = layered_layout(state.blueprint.graph.nodes, state.blueprint.graph.edges, mode="semantic")
        assert result.strategy == "layered"
        assert "chunk_unchunk" not in result.features
        assert result.lanes == () and result.lane_of == ()


def test_v2_semantic_lane_rule1_separates_encoder_bottleneck_decoder_head() -> None:
    expected = {
        "embed": "encoder",
        "chunk1": "encoder",
        "enc1": "encoder",
        "chunk2": "encoder",
        "enc2": "encoder",
        "lat1_fuse": "bottleneck",
        "unchunk2": "decoder",
        "unchunk1": "decoder",
        "unchunk1_norm": "decoder",
        "tok_fuse": "decoder",
        "local_dec": "decoder",
        "final_norm": "head",
        "lm_head": "head",
    }
    for preset in ("photon", "photon_mod_loop"):
        state = AppState()
        state.load_preset(preset)
        result = layered_layout(
            state.blueprint.graph.nodes, state.blueprint.graph.edges, mode="semantic"
        )
        assert result.strategy == "semantic-u"
        assert "semantic_lanes" in result.features
        assert dict(result.lane_of) == expected, (preset, result.lane_of)
        assert len(result.lanes) == 4
        rects = node_rects(state.blueprint, "root", node_positions=result.positions)
        _assert_no_overlap(rects, f"{preset}/semantic-lanes")
        # Lanes are separate columns: no lane's nodes reach into the next lane.
        for left, right in zip(SEMANTIC_LANES, SEMANTIC_LANES[1:]):
            left_ids, right_ids = result.lanes[SEMANTIC_LANES.index(left)], result.lanes[
                SEMANTIC_LANES.index(right)
            ]
            assert max(rects[nid].right for nid in left_ids) < min(
                rects[nid].x for nid in right_ids
            ), (preset, left, right)
        assert result.segment_crossings == 0


def test_v2_semantic_lane_rule2_chunk_unchunk_are_mirrored() -> None:
    for preset in ("photon", "photon_mod_loop"):
        state = AppState()
        state.load_preset(preset)
        result = layered_layout(
            state.blueprint.graph.nodes, state.blueprint.graph.edges, mode="semantic"
        )
        lane_of = dict(result.lane_of)
        rects = node_rects(state.blueprint, "root", node_positions=result.positions)
        axes: list[float] = []
        for chunk, unchunk in (("chunk1", "unchunk1"), ("chunk2", "unchunk2")):
            assert lane_of[chunk] == "encoder" and lane_of[unchunk] == "decoder"
            # Matched pairs share the flow row and mirror across the bottleneck axis.
            assert abs(rects[chunk].cy - rects[unchunk].cy) < 1e-6, (chunk, unchunk)
            assert rects[chunk].cx < rects[unchunk].cx
            axes.append((rects[chunk].cx + rects[unchunk].cx) / 2.0)
        assert abs(axes[0] - axes[1]) < 1e-6
        # The mirror axis is the bottleneck lane's centre line.
        assert abs(axes[0] - rects["lat1_fuse"].cx) < 1e-6


def test_v2_semantic_lane_rule3_adds_hug_their_merge() -> None:
    for preset in ("photon", "photon_mod_loop"):
        state = AppState()
        state.load_preset(preset)
        bp = state.blueprint
        result = layered_layout(bp.graph.nodes, bp.graph.edges, mode="semantic")
        lane_of = dict(result.lane_of)
        lane_index = {name: idx for idx, name in enumerate(SEMANTIC_LANES)}
        row_pitch = max(node_footprint(n)[1] for n in bp.graph.nodes) + LAYOUT_GAP_Y
        rects = node_rects(bp, "root", node_positions=result.positions)
        adds = [n for n in bp.graph.nodes if n.type == "Add"]
        assert {"lat1_fuse", "tok_fuse"} <= {n.id for n in adds}
        for node in adds:
            add_lane = lane_of[node.id]
            assert add_lane in ("bottleneck", "decoder")
            preds = [
                layout_module._edge_endpoints(edge)[0]
                for edge in bp.graph.edges
                if layout_module._edge_endpoints(edge)[1] == node.id
            ]
            assert preds
            pred_lanes = [lane_index[lane_of[pred]] for pred in preds]
            assert min(pred_lanes) <= lane_index[add_lane] <= max(pred_lanes)
            # Hug: within one row pitch of every branch it joins, and next to at
            # least one joined branch (same or neighbouring lane).
            assert all(
                abs(rects[node.id].cy - rects[pred].cy) <= row_pitch + 1e-6
                for pred in preds
            )
            assert any(
                abs(lane_index[add_lane] - lane_index[lane_of[pred]]) <= 1
                for pred in preds
            )


def test_v2_semantic_lane_rule4_skips_route_on_the_outer_side() -> None:
    for preset in ("photon", "photon_mod_loop"):
        state = AppState()
        state.load_preset(preset)
        bp = state.blueprint
        result = layered_layout(bp.graph.nodes, bp.graph.edges, mode="semantic")
        rects = node_rects(bp, "root", node_positions=result.positions)
        node_ids = [str(n.id) for n in bp.graph.nodes]
        edge_pairs = [
            layout_module._edge_endpoints(edge) for edge in bp.graph.edges
        ]
        _preds, _succs, rank = layout_module._topology(node_ids, edge_pairs)
        kinds = classify_edges(bp.graph.nodes, bp.graph.edges)
        residuals = [
            edge for edge in bp.graph.edges if kinds.get(str(edge.id)) == "residual"
        ]
        assert residuals, (preset, kinds)
        for edge in residuals:
            src, dst = layout_module._edge_endpoints(edge)
            lo, hi = sorted((rank[src], rank[dst]))
            inner = [
                nid for nid in rects if lo < rank.get(nid, -1) < hi
            ]
            assert inner
            x0 = min(rects[nid].x for nid in inner)
            y0 = min(rects[nid].y for nid in inner)
            x1 = max(rects[nid].right for nid in inner)
            y1 = max(rects[nid].bottom for nid in inner)
            mid_x, mid_y = _edge_midpoint(bp, result.positions, edge)
            assert not (x0 <= mid_x <= x1 and y0 <= mid_y <= y1), (
                preset,
                edge.id,
                (mid_x, mid_y),
                (x0, y0, x1, y1),
            )
        assert result.segment_crossings == 0


def test_v2_semantic_lane_rule5_head_chain_is_linear_tail() -> None:
    for preset in ("photon", "photon_mod_loop"):
        state = AppState()
        state.load_preset(preset)
        bp = state.blueprint
        result = layered_layout(bp.graph.nodes, bp.graph.edges, mode="semantic")
        lane_of = dict(result.lane_of)
        head = result.lanes[SEMANTIC_LANES.index("head")]
        assert set(head) == {"final_norm", "lm_head"}
        assert all(lane_of[nid] == "head" for nid in head)
        rects = node_rects(bp, "root", node_positions=result.positions)
        others = [nid for nid in rects if nid not in head]
        assert min(rects[nid].x for nid in head) > max(
            rects[nid].right for nid in others
        ), "head lane must be the tail lane"
        assert abs(rects["final_norm"].cx - rects["lm_head"].cx) < 1e-6
        pairs = {
            layout_module._edge_endpoints(edge) for edge in bp.graph.edges
        }
        assert ("final_norm", "lm_head") in pairs
        row_pitch = max(node_footprint(n)[1] for n in bp.graph.nodes) + LAYOUT_GAP_Y
        assert rects["final_norm"].cy > rects["lm_head"].cy
        assert abs(
            (rects["final_norm"].cy - rects["lm_head"].cy) - row_pitch
        ) < 1e-6
        # The head chain is the fixed terminal chain: every head rank is after
        # every non-head rank in the DAG.
        rank = {
            nid: idx for idx, layer in enumerate(result.layers) for nid in layer
        }
        assert min(rank[nid] for nid in head) > max(
            rank[nid] for nid in others
        )


def test_v2_semantic_lane_rule6_orders_same_rank_nodes_by_barycenter() -> None:
    bp = _barycenter_fixture()
    result = layered_layout(bp.graph.nodes, bp.graph.edges, mode="semantic")
    assert result.strategy == "semantic-u"
    assert "semantic_lanes" in result.features
    lane_of = dict(result.lane_of)
    assert lane_of["p1"] == lane_of["p2"] == "encoder"
    layer_of = {
        nid: idx for idx, layer in enumerate(result.layers) for nid in layer
    }
    assert layer_of["p1"] == layer_of["p2"]
    # p2 connects towards the higher (smaller y) head lane, so it precedes p1.
    assert result.positions["p2"][1] < result.positions["p1"][1]
    rects = node_rects(bp, "root", node_positions=result.positions)
    _assert_no_overlap(rects, "lane-barycenter")


def test_v2_semantic_lanes_reduce_real_segment_crossings() -> None:
    before_counts: dict[str, int] = {}
    after_counts: dict[str, int] = {}
    for preset in (
        "llama",
        "looped",
        "moe",
        "photon",
        "photon_mod_loop",
        "selectively_tied",
    ):
        state = AppState()
        state.load_preset(preset)
        state.active_graph = "root"
        bp = state.blueprint
        before_positions = _semantic_positions(bp)
        result = layered_layout(bp.graph.nodes, bp.graph.edges, mode="semantic")
        before = _visual_crossings(bp, before_positions)
        after = _visual_crossings(bp, result.positions)
        before_counts[preset] = before
        after_counts[preset] = after
        assert result.segment_crossings == after, (preset, result.segment_crossings, after)
        assert after <= before, (preset, before, after)
        assert after == 0, (preset, before, after)
    assert before_counts == {
        "llama": 0,
        "looped": 0,
        "moe": 0,
        "photon": 2,
        "photon_mod_loop": 2,
        "selectively_tied": 0,
    }
    assert after_counts == {
        "llama": 0,
        "looped": 0,
        "moe": 0,
        "photon": 0,
        "photon_mod_loop": 0,
        "selectively_tied": 0,
    }


def test_v2_semantic_lanes_are_deterministic_and_name_independent() -> None:
    state = AppState()
    state.load_preset("photon")
    state.active_graph = "root"
    bp = state.blueprint
    first = layered_layout(bp.graph.nodes, bp.graph.edges, mode="semantic")
    again = layered_layout(bp.graph.nodes, bp.graph.edges, mode="semantic")
    reversed_result = layered_layout(
        list(reversed(bp.graph.nodes)), list(reversed(bp.graph.edges)), mode="semantic"
    )
    assert first.positions == again.positions == reversed_result.positions
    assert first.lanes == again.lanes == reversed_result.lanes
    assert first.lane_of == again.lane_of == reversed_result.lane_of

    id_map = {node.id: f"n{i}" for i, node in enumerate(bp.graph.nodes)}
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
            id=f"e{i}",
            **{
                "from": ":".join(
                    [
                        id_map.get(edge.source.split(":")[0], edge.source.split(":")[0]),
                        edge.source.split(":", 1)[1],
                    ]
                ),
                "to": ":".join(
                    [
                        id_map.get(edge.target.split(":")[0], edge.target.split(":")[0]),
                        edge.target.split(":", 1)[1],
                    ]
                ),
            },
        )
        for i, edge in enumerate(reversed(bp.graph.edges))
    ]
    renamed = layered_layout(renamed_nodes, renamed_edges, mode="semantic")
    assert len(renamed.lanes) == 4
    assert {
        id_map.get(nid, nid): lane for nid, lane in first.lane_of
    } == dict(renamed.lane_of)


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
