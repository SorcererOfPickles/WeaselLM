"""Deterministic, topology-driven Auto Layout V2 for the WeaselLM node canvases.

This module is DearPyGui-free and operates on the plain schema objects, so the
layout can be unit-tested without a window.  It is *layout metadata only*: it
computes graph-space node positions and never touches topology, parameters,
weight bindings or execution semantics.  No preset-specific coordinates are
hard-coded; every decision comes from the DAG topology and node *types* (never
node names or creation order).

The engine is a compact Sugiyama-style layered layout:

1. layers come from the DAG data dependency (longest-path rank);
2. nodes inside a layer are ordered by barycentre sweeps to reduce edge crossings;
3. spacing is derived from each node's real footprint (what the canvas actually
   draws, including Repeat containers and the label strip), with explicit margins;
4. when a long chain would overflow the comfortable canvas width the layers snake
   / wrap onto multiple lines instead of producing one unreadable horizontal line.

Modes:

``horizontal``
    Left-to-right layered flow (wraps long chains into snake lines).
``vertical``
    Top-to-bottom layered flow (wraps long chains into snake columns).
``semantic``
    Topology/type driven semantic layout.  A graph with matched Chunk/Unchunk
    pairs (multi-level sequence compression) and/or lateral skip edges gets a
    symmetric U-shape layout: compression stages run down the left arm, expansion
    stages climb the right arm, and the cross-layer residual skips bridge the two
    arms.  Unrecognised structures fall back to the generic layered layout.
``compact``
    The layered horizontal layout with tighter gaps (the forward extension slot;
    it is a fully working dense variant rather than a placeholder).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from weasellm.ui.viewport import (
    CONTAINER_MARGIN,
    DEFAULT_NODE_H,
    DEFAULT_NODE_W,
    LABEL_STRIP_H,
    REPEAT_NODE_H,
    REPEAT_NODE_W,
    ROUTING_CHANNEL_W,
)

#: Space between columns/rows of the layered layout (graph units).
LAYOUT_GAP_X = 64.0
LAYOUT_GAP_Y = 44.0
#: Compact mode still respects every footprint, just with tighter gaps.
COMPACT_GAP_X = 42.0
COMPACT_GAP_Y = 28.0
#: Outer margin around the layout, and the extra left/top origin that keeps the
#: synthetic input port node visible beside the first layer.
LAYOUT_MARGIN_X = 300.0
LAYOUT_MARGIN_Y = 60.0
#: Extra footprint padding on every side so labels and expanded ports are readable.
LAYOUT_NODE_PAD_X = 24.0
LAYOUT_NODE_PAD_Y = 12.0
#: Minimum canonical node height: real widgets measured 98 px tall in the studio,
#: so a node box is at least this tall before label/padding are added.
LAYOUT_MIN_NODE_H = 100.0
#: A layout wider (horizontal) or taller (vertical) than this wraps/snake-fits.
LAYOUT_MAX_SPAN = 2200.0
#: Horizontal distance between the two arms of a semantic U-shape.
SEMANTIC_ARM_GAP = 180.0

ORIENTATIONS = ("horizontal", "vertical")
LAYOUT_MODES = ("horizontal", "vertical", "semantic", "compact")


@dataclass(frozen=True)
class LayoutResult:
    """Result of one layout pass (positions are graph-space top-left corners)."""

    positions: dict[str, tuple[float, float]]
    layers: tuple[tuple[str, ...], ...]
    lines: int
    width: float
    height: float
    mode: str = "horizontal"
    strategy: str = "layered"
    crossings: int = 0
    features: tuple[str, ...] = ()


def node_footprint(node, measured: Sequence[float] | None = None) -> tuple[float, float]:
    """Graph-space footprint the canvas needs for ``node`` (labels/ports included).

    ``measured`` is the live widget size captured from a real canvas when available;
    the canonical box is never allowed to shrink below the real node bounding box.
    """
    node_type = str(getattr(node, "type", ""))
    if node_type == "Repeat":
        base_w, base_h = REPEAT_NODE_W, REPEAT_NODE_H
        # Repeat containers draw a loop-back arrow and a lateral bypass channel.
        base_w += 2.0 * CONTAINER_MARGIN + ROUTING_CHANNEL_W
        base_h += 2.0 * CONTAINER_MARGIN
    else:
        node_id = str(getattr(node, "id", ""))
        base_w = DEFAULT_NODE_W + min(60.0, max(0.0, (len(node_id) - 8) * 4.0))
        base_h = DEFAULT_NODE_H
    base_h = max(base_h, LAYOUT_MIN_NODE_H)
    if measured is not None:
        try:
            base_w = max(base_w, float(measured[0]))
            base_h = max(base_h, float(measured[1]))
        except (TypeError, ValueError, IndexError):
            pass
    return (base_w + 2.0 * LAYOUT_NODE_PAD_X, base_h + LABEL_STRIP_H + 2.0 * LAYOUT_NODE_PAD_Y)


def _edge_endpoints(edge) -> tuple[str, str]:
    if isinstance(edge, (tuple, list)) and len(edge) >= 2:
        source, target = str(edge[0]), str(edge[1])
    else:
        source = str(getattr(edge, "source", ""))
        target = str(getattr(edge, "target", ""))
    return source.split(":", 1)[0], target.split(":", 1)[0]


def _topology(
    node_ids: Sequence[str],
    edges: Iterable,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, int]]:
    """Return ``(preds, succs, ranks)`` for the subgraph induced by ``node_ids``."""
    wanted = set(node_ids)
    preds: dict[str, set[str]] = {nid: set() for nid in node_ids}
    succs: dict[str, set[str]] = {nid: set() for nid in node_ids}
    for edge in edges:
        src, dst = _edge_endpoints(edge)
        if src == dst or src not in wanted or dst not in wanted:
            continue
        succs[src].add(dst)
        preds[dst].add(src)
    pred_lists = {nid: sorted(preds[nid]) for nid in node_ids}
    succ_lists = {nid: sorted(succs[nid]) for nid in node_ids}

    # Kahn longest-path layering.  Sources are processed in a fixed key order so
    # the result does not depend on the order of ``nodes`` in the document.
    in_degree = {nid: len(pred_lists[nid]) for nid in node_ids}
    rank = {nid: 0 for nid in node_ids}
    ready = [nid for nid in node_ids if in_degree[nid] == 0]
    heapq.heapify(ready)
    visited: set[str] = set()
    while ready:
        u = heapq.heappop(ready)
        visited.add(u)
        for v in succ_lists[u]:
            if rank[v] < rank[u] + 1:
                rank[v] = rank[u] + 1
            in_degree[v] -= 1
            if in_degree[v] == 0:
                heapq.heappush(ready, v)

    # A cyclic subgraph (e.g. a hand-built loop) still gets a stable layering:
    # peel one cycle at a time after the acyclic part, using only topology.
    remaining = sorted(set(node_ids) - visited)
    while remaining:
        start = remaining[0]
        rank[start] = max(rank.values(), default=0) + 1
        stack = [start]
        while stack:
            u = stack.pop()
            if u not in remaining:
                continue
            remaining.remove(u)
            visited.add(u)
            for v in succ_lists[u]:
                if v in remaining:
                    rank[v] = max(rank[v], rank[u] + 1)
                    stack.append(v)
        for nid in remaining:
            if not pred_lists[nid]:
                rank[nid] = max(rank.values(), default=0) + 1
    return pred_lists, succ_lists, rank


def _crossings(order: Mapping[int, list[str]], edges: Sequence[tuple[str, str]], rank: Mapping[str, int]) -> int:
    """Number of edge crossings for the given within-layer order."""
    position = {
        (layer, nid): idx
        for layer, layer_nodes in order.items()
        for idx, nid in enumerate(layer_nodes)
    }
    spans = []
    for src, dst in edges:
        if src not in rank or dst not in rank or src == dst:
            continue
        a = (rank[src], position.get((rank[src], src), 0))
        b = (rank[dst], position.get((rank[dst], dst), 0))
        if a[0] == b[0]:
            continue
        if a[0] > b[0]:
            a, b = b, a
        spans.append((a, b))
    count = 0
    for i in range(len(spans)):
        a1, b1 = spans[i]
        for j in range(i + 1, len(spans)):
            a2, b2 = spans[j]
            if a1 == a2 or b1 == b2:
                continue
            # Edges cross when their source order and target order disagree
            # (lexicographic layer+within-layer position).  This also counts
            # crossings between edges leaving the same layer.
            if (a1 < a2) != (b1 < b2):
                count += 1
    return count


def edge_crossings(layers: Sequence[Sequence[str]], edges: Iterable) -> int:
    """Public crossing metric for a concrete layered node ordering.

    ``layers`` is the ordered layer -> node-id sequence, ``edges`` may be
    ``EdgeDef`` objects or plain ``(source, target)`` endpoint pairs.  Useful for
    tests/evidence comparing a layout against a naive order and for monitoring.
    """
    ordered = {idx: [str(nid) for nid in layer] for idx, layer in enumerate(layers)}
    rank = {nid: idx for idx, layer in ordered.items() for nid in layer}
    pairs: list[tuple[str, str]] = []
    for edge in edges:
        src, dst = _edge_endpoints(edge)
        if src in rank and dst in rank and src != dst:
            pairs.append((src, dst))
    return _crossings(ordered, pairs, rank)


def _order_layers(
    layers: Mapping[int, list[str]],
    preds: Mapping[str, list[str]],
    succs: Mapping[str, list[str]],
    edges: Sequence[tuple[str, str]],
    rank: Mapping[str, int],
) -> tuple[dict[int, list[str]], int]:
    """Barycentre sweeps + keep the best ordering (stable, topology-driven)."""
    order: dict[int, list[str]] = {r: sorted(nodes) for r, nodes in layers.items()}
    layer_keys = sorted(order)
    best = {r: list(nodes) for r, nodes in order.items()}
    best_cost = _crossings(best, edges, rank)
    for _sweep in range(8):
        for pos_in_keys, r in enumerate(layer_keys[1:], start=1):
            prev = {nid: idx for idx, nid in enumerate(order[layer_keys[pos_in_keys - 1]])}
            def _down_key(nid: str) -> tuple[float, str]:
                ps = [prev[p] for p in preds[nid] if p in prev]
                return (sum(ps) / len(ps) if ps else float("inf"), nid)
            order[r] = sorted(order[r], key=_down_key)
        for pos_in_keys in range(len(layer_keys) - 2, -1, -1):
            r = layer_keys[pos_in_keys]
            nxt = {nid: idx for idx, nid in enumerate(order[layer_keys[pos_in_keys + 1]])}
            def _up_key(nid: str) -> tuple[float, str]:
                ns = [nxt[n] for n in succs[nid] if n in nxt]
                return (sum(ns) / len(ns) if ns else float("inf"), nid)
            order[r] = sorted(order[r], key=_up_key)
        cost = _crossings(order, edges, rank)
        if cost < best_cost:
            best_cost = cost
            best = {r: list(nodes) for r, nodes in order.items()}
    return best, best_cost


def _snake_pack(
    ordered_layers: list[list[str]],
    footprints: Mapping[str, tuple[float, float]],
    *,
    orientation: str,
    gap_x: float = LAYOUT_GAP_X,
    gap_y: float = LAYOUT_GAP_Y,
    max_span: float = LAYOUT_MAX_SPAN,
) -> tuple[dict[str, tuple[float, float]], int, float, float]:
    """Place layers along the main axis, wrapping/snaking long chains."""
    horizontal = orientation != "vertical"
    gap_along = gap_x
    gap_across = gap_y

    def along_size(nid: str) -> float:
        w, h = footprints[nid]
        return w if horizontal else h

    def across_size(nid: str) -> float:
        w, h = footprints[nid]
        return h if horizontal else w

    block_along: list[float] = []
    block_across: list[float] = []
    for layer in ordered_layers:
        block_along.append(max((along_size(nid) for nid in layer), default=1.0))
        block_across.append(
            sum(across_size(nid) for nid in layer) + gap_across * max(0, len(layer) - 1)
        )

    lines: list[list[int]] = []
    current: list[int] = []
    used = 0.0
    for idx, size in enumerate(block_along):
        addition = size if not current else gap_along + size
        if current and used + addition > max_span:
            lines.append(current)
            current = [idx]
            used = size
        else:
            current.append(idx)
            used += addition
    if current:
        lines.append(current)

    positions: dict[str, tuple[float, float]] = {}
    across_cursor = 0.0
    max_along = 0.0
    for line_index, line in enumerate(lines):
        total_along = sum(block_along[i] for i in line) + gap_along * max(0, len(line) - 1)
        line_across = max(block_across[i] for i in line)
        reversed_line = line_index % 2 == 1
        along_cursor = 0.0
        for idx in line:
            b_along = block_along[idx]
            offset = total_along - along_cursor - b_along if reversed_line else along_cursor
            stack_across = block_across[idx]
            cursor = (line_across - stack_across) / 2.0
            for nid in ordered_layers[idx]:
                a_size = across_size(nid)
                n_along = along_size(nid)
                pos_along = offset + (b_along - n_along) / 2.0
                pos_across = across_cursor + cursor
                cursor += a_size + gap_across
                if horizontal:
                    positions[nid] = (
                        LAYOUT_MARGIN_X + pos_along,
                        LAYOUT_MARGIN_Y + pos_across,
                    )
                else:
                    positions[nid] = (
                        LAYOUT_MARGIN_X + pos_across,
                        LAYOUT_MARGIN_Y + pos_along,
                    )
            along_cursor += b_along + gap_along
        max_along = max(max_along, total_along)
        across_cursor += line_across + (gap_across if line_index < len(lines) - 1 else 0.0)
    if horizontal:
        width = LAYOUT_MARGIN_X + max_along
        height = LAYOUT_MARGIN_Y + across_cursor
    else:
        width = LAYOUT_MARGIN_X + across_cursor
        height = LAYOUT_MARGIN_Y + max_along
    return positions, len(lines), width, height


def _semantic_features(
    node_types: Mapping[str, str],
    edge_pairs: Sequence[tuple[str, str]],
    rank: Mapping[str, int],
    preds: Mapping[str, list[str]],
    succs: Mapping[str, list[str]],
) -> tuple[str, ...]:
    """Detect the structural semantics Semantic mode can act on (never by name)."""
    chunks = sorted(nid for nid, ntype in node_types.items() if ntype == "Chunk")
    unchunks = sorted(nid for nid, ntype in node_types.items() if ntype == "Unchunk")
    repeats = sorted(nid for nid, ntype in node_types.items() if ntype == "Repeat")
    features: list[str] = []

    def reachable(starts: Sequence[str], adjacency: Mapping[str, list[str]]) -> set[str]:
        seen: set[str] = set()
        stack = list(starts)
        while stack:
            node = stack.pop()
            for nxt in adjacency.get(node, []):
                if nxt not in seen and nxt not in starts:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    matched = False
    if chunks and unchunks:
        # Every Unchunk must be reachable from a Chunk, and every Chunk must be an
        # ancestor of an Unchunk (a genuinely matched compression/expansion pair).
        reachable_from_chunks = reachable(chunks, succs)
        reverse_succs: dict[str, list[str]] = {nid: [] for nid in succs}
        for src, dst in edge_pairs:
            if src in reverse_succs and dst in reverse_succs:
                reverse_succs[dst].append(src)
        ancestors_of_unchunks = reachable(unchunks, reverse_succs)
        matched = set(unchunks) <= reachable_from_chunks and set(chunks) <= ancestors_of_unchunks
    if matched:
        features.append("chunk_unchunk")

    # Compression depth along dependency paths: Chunk +1, Unchunk -1.
    level: dict[str, int] = {}
    for nid in sorted(node_types, key=lambda item: (rank.get(item, 0), item)):
        base = max((level.get(p, 0) for p in preds.get(nid, [])), default=0)
        ntype = node_types[nid]
        delta = 1 if ntype == "Chunk" else (-1 if ntype == "Unchunk" else 0)
        level[nid] = max(0, base + delta)
    if max(level.values(), default=0) >= 2:
        features.append("multi_level_compression")
    if any(abs(rank.get(dst, 0) - rank.get(src, 0)) > 1 for src, dst in edge_pairs):
        features.append("lateral_skips")
    if repeats:
        features.append("repeat")
    return tuple(features)


def _semantic_detected(features: Sequence[str]) -> bool:
    """True when the graph is a recognisable PHOTON-like compressed structure."""
    return "chunk_unchunk" in features and (
        "multi_level_compression" in features or "lateral_skips" in features
    )


def _semantic_u_pack(
    ordered_layers: list[list[str]],
    footprints: Mapping[str, tuple[float, float]],
    *,
    gap_x: float = LAYOUT_GAP_X,
    gap_y: float = LAYOUT_GAP_Y,
    arm_gap: float = SEMANTIC_ARM_GAP,
) -> tuple[dict[str, tuple[float, float]], int, float, float]:
    """Symmetric U-shape: left arm down, right arm up, residual skips across."""
    if not ordered_layers:
        return {}, 0, 0.0, 0.0

    def block_metrics(layer: Sequence[str]) -> tuple[float, float]:
        widths = [footprints[nid][0] for nid in layer]
        heights = [footprints[nid][1] for nid in layer]
        width = sum(widths) + gap_x * max(0, len(layer) - 1)
        return width, max(heights, default=0.0)

    blocks = [block_metrics(layer) for layer in ordered_layers]
    split = (len(ordered_layers) - 1) // 2
    left_idx = list(range(0, split + 1))
    right_idx = list(range(split + 1, len(ordered_layers)))

    def arm_metrics(indices: Sequence[int]) -> tuple[float, float]:
        width = max((blocks[i][0] for i in indices), default=0.0)
        height = sum(blocks[i][1] for i in indices) + gap_y * max(0, len(indices) - 1)
        return width, height

    left_w, left_h = arm_metrics(left_idx)
    right_w, right_h = arm_metrics(right_idx)
    total_h = max(left_h, right_h)
    top = LAYOUT_MARGIN_Y
    x_left = LAYOUT_MARGIN_X
    x_right = x_left + left_w + arm_gap

    positions: dict[str, tuple[float, float]] = {}
    # Left arm: flow order top -> bottom, vertically centred in the U height.
    cursor = top + (total_h - left_h) / 2.0
    for i in left_idx:
        layer = ordered_layers[i]
        block_w, block_h = blocks[i]
        x = x_left + (left_w - block_w) / 2.0
        for nid in layer:
            w, h = footprints[nid]
            positions[nid] = (x, cursor + (block_h - h) / 2.0)
            x += w + gap_x
        cursor += block_h + gap_y
    # Right arm: flow order bottom -> top (the last layer ends at the top-right).
    cursor = top + (total_h - right_h) / 2.0 + right_h
    for i in right_idx:
        layer = ordered_layers[i]
        block_w, block_h = blocks[i]
        cursor -= block_h
        x = x_right + (right_w - block_w) / 2.0
        for nid in layer:
            w, h = footprints[nid]
            positions[nid] = (x, cursor + (block_h - h) / 2.0)
            x += w + gap_x
        cursor -= gap_y

    return positions, 1, x_right + right_w, top + total_h


def layered_layout(
    nodes: Sequence,
    edges: Iterable,
    *,
    orientation: str = "horizontal",
    mode: str | None = None,
    selected_ids: Iterable[str] | None = None,
    node_sizes: Mapping[str, Sequence[float]] | None = None,
) -> LayoutResult:
    """Compute a readable Auto Layout V2 layout for ``nodes`` / ``edges``.

    ``nodes`` are schema ``NodeDef``-like objects (``id``, ``type``).  ``selected_ids``
    restricts the layout to a subset; edges to/from unselected nodes are ignored and
    the selected nodes are laid out as their own induced DAG.
    """
    requested = str(mode if mode is not None else orientation).strip().lower()
    if requested in ("vertical", "v", "top", "top_to_bottom"):
        effective = "vertical"
    elif requested == "semantic":
        effective = "semantic"
    elif requested == "compact":
        effective = "compact"
    else:
        effective = "horizontal"

    selected = None if selected_ids is None else {str(nid) for nid in selected_ids}
    node_list = [n for n in nodes if selected is None or str(n.id) in selected]
    node_ids = [str(n.id) for n in node_list]
    if not node_ids:
        return LayoutResult({}, (), 0, 0.0, 0.0, mode=effective, strategy="empty")
    wanted = set(node_ids)
    node_types = {str(n.id): str(getattr(n, "type", "")) for n in node_list}
    sizes = node_sizes or {}
    footprints = {
        str(n.id): node_footprint(n, measured=sizes.get(str(n.id)))
        for n in node_list
    }
    edge_pairs: list[tuple[str, str]] = []
    for edge in edges:
        src, dst = _edge_endpoints(edge)
        if src == dst or src not in wanted or dst not in wanted:
            continue
        edge_pairs.append((src, dst))
    preds, succs, rank = _topology(node_ids, edge_pairs)
    layers: dict[int, list[str]] = {}
    for nid in node_ids:
        layers.setdefault(rank[nid], []).append(nid)
    order, crossings = _order_layers(layers, preds, succs, edge_pairs, rank)
    ordered_layers = [order[r] for r in sorted(order)]

    features: tuple[str, ...] = ()
    if effective == "semantic":
        features = _semantic_features(node_types, edge_pairs, rank, preds, succs)
        if _semantic_detected(features):
            strategy = "semantic-u"
            positions, lines_count, width, height = _semantic_u_pack(ordered_layers, footprints)
        else:
            strategy = "layered"
            positions, lines_count, width, height = _snake_pack(
                ordered_layers, footprints, orientation="horizontal"
            )
    elif effective == "compact":
        strategy = "compact"
        positions, lines_count, width, height = _snake_pack(
            ordered_layers,
            footprints,
            orientation="horizontal",
            gap_x=COMPACT_GAP_X,
            gap_y=COMPACT_GAP_Y,
        )
    else:
        strategy = "layered"
        positions, lines_count, width, height = _snake_pack(
            ordered_layers, footprints, orientation=effective
        )
    return LayoutResult(
        positions=positions,
        layers=tuple(tuple(layer) for layer in ordered_layers),
        lines=lines_count,
        width=width,
        height=height,
        mode=effective,
        strategy=strategy,
        crossings=crossings,
        features=features,
    )


def classify_edges(nodes: Sequence, edges: Iterable) -> dict[str, str]:
    """Classify every edge as the main data flow or a cross-layer residual.

    A residual is a long edge that skips one or more layers in the DAG layering
    (or a repeated/cross-layer skip); adjacent layer-to-layer edges are the main
    flow.  Edges touching the synthetic ``in``/``out`` terminal ports count as main
    flow.  The canvas uses this to draw the two styles differently.
    """
    node_ids = [str(n.id) for n in nodes]
    wanted = set(node_ids)
    edge_list = list(edges)
    _preds, _succs, rank = _topology(node_ids, edge_list)
    kinds: dict[str, str] = {}
    for index, edge in enumerate(edge_list):
        src, dst = _edge_endpoints(edge)
        edge_id = str(getattr(edge, "id", f"edge_{index}"))
        if src in wanted and dst in wanted and src != dst:
            span = abs(rank.get(dst, 0) - rank.get(src, 0))
            kinds[edge_id] = "residual" if span > 1 else "main"
        else:
            kinds[edge_id] = "main"
    return kinds


__all__ = [
    "COMPACT_GAP_X",
    "COMPACT_GAP_Y",
    "LAYOUT_GAP_X",
    "LAYOUT_GAP_Y",
    "LAYOUT_MARGIN_X",
    "LAYOUT_MARGIN_Y",
    "LAYOUT_MAX_SPAN",
    "LAYOUT_MIN_NODE_H",
    "LAYOUT_MODES",
    "ORIENTATIONS",
    "SEMANTIC_ARM_GAP",
    "LayoutResult",
    "classify_edges",
    "edge_crossings",
    "layered_layout",
    "node_footprint",
]
