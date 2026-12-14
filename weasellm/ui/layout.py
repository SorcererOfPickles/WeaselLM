"""Deterministic, topology-driven auto-layout for the WeaselLM node canvases.

This module is DearPyGui-free and operates on the plain schema objects, so the
layout can be unit-tested without a window.  It is *layout metadata only*: it
computes graph-space node positions and never touches topology, parameters,
weight bindings or execution semantics.

The engine is a compact Sugiyama-style layered layout:

1. layers come from the DAG data dependency (longest-path rank), never from node
   names, node types or creation order;
2. nodes inside a layer are ordered by barycentre sweeps to reduce edge crossings;
3. spacing is derived from each node's real footprint (what the canvas actually
   draws, including Repeat containers and the label strip), with explicit margins;
4. when a long chain would overflow the comfortable canvas width the layers snake
   / wrap onto multiple lines instead of producing one unreadable horizontal line.
"""

from __future__ import annotations

import heapq
import math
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
#: Outer margin around the layout, and the extra left/top origin that keeps the
#: synthetic input port node visible beside the first layer.
LAYOUT_MARGIN_X = 300.0
LAYOUT_MARGIN_Y = 60.0
#: Extra footprint padding on every side so labels and expanded ports are readable.
LAYOUT_NODE_PAD_X = 24.0
LAYOUT_NODE_PAD_Y = 12.0
#: A layout wider (horizontal) or taller (vertical) than this wraps/snake-fits.
LAYOUT_MAX_SPAN = 2200.0

ORIENTATIONS = ("horizontal", "vertical")


@dataclass(frozen=True)
class LayoutResult:
    """Result of one layout pass (positions are graph-space top-left corners)."""

    positions: dict[str, tuple[float, float]]
    layers: tuple[tuple[str, ...], ...]
    lines: int
    width: float
    height: float


def node_footprint(node) -> tuple[float, float]:
    """Graph-space footprint the canvas needs for ``node`` (labels/ports included)."""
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
        # Any node only reachable backwards from the peeled cycle still needs a rank.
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
            if a1[0] < a2[0] and b1[0] < b2[0]:
                if (a1[1] - a2[1]) * (b1[1] - b2[1]) < 0:
                    count += 1
            elif a2[0] < a1[0] and b2[0] < b1[0]:
                if (a2[1] - a1[1]) * (b2[1] - b1[1]) < 0:
                    count += 1
    return count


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
    for sweep in range(8):
        # Downward sweep: order each layer by its predecessors' current position.
        for r in layer_keys[1:]:
            prev = {nid: idx for idx, nid in enumerate(order[layer_keys[layer_keys.index(r) - 1]])}
            def _down_key(nid: str) -> tuple[float, str]:
                ps = [prev[p] for p in preds[nid] if p in prev]
                return (sum(ps) / len(ps) if ps else float("inf"), nid)
            order[r] = sorted(order[r], key=_down_key)
        # Upward sweep: order each layer by its successors' current position.
        for r in reversed(layer_keys[:-1]):
            nxt = {nid: idx for idx, nid in enumerate(order[layer_keys[layer_keys.index(r) + 1]])}
            def _up_key(nid: str) -> tuple[float, str]:
                ns = [nxt[n] for n in succs[nid] if n in nxt]
                return (sum(ns) / len(ns) if ns else float("inf"), nid)
            order[r] = sorted(order[r], key=_up_key)
        cost = _crossings(order, edges, rank)
        if cost < best_cost:
            best_cost = cost
            best = {r: list(nodes) for r, nodes in order.items()}
        if sweep and cost >= best_cost:
            # Keep sweeping a little: barycentre may need a nudge out of a plateau.
            pass
    return best, best_cost


def _snake_pack(
    ordered_layers: list[list[str]],
    footprints: Mapping[str, tuple[float, float]],
    *,
    orientation: str,
) -> tuple[dict[str, tuple[float, float]], int, float, float]:
    """Place layers along the main axis, wrapping/snaking long chains."""
    horizontal = orientation != "vertical"
    gap_along = LAYOUT_GAP_X
    gap_across = LAYOUT_GAP_Y

    def along_size(nid: str) -> float:
        w, h = footprints[nid]
        return w if horizontal else h

    def across_size(nid: str) -> float:
        w, h = footprints[nid]
        return h if horizontal else w

    # Footprint of one layer block (a column horizontally, a row vertically).
    block_along: list[float] = []
    block_across: list[float] = []
    block_gaps: list[float] = []
    for layer in ordered_layers:
        block_along.append(max((along_size(nid) for nid in layer), default=1.0))
        block_across.append(
            sum(across_size(nid) for nid in layer) + gap_across * max(0, len(layer) - 1)
        )
        block_gaps.append(gap_across)

    # Group layers into lines that fit the comfortable span.
    lines: list[list[int]] = []
    current: list[int] = []
    used = 0.0
    for idx, size in enumerate(block_along):
        addition = size if not current else gap_along + size
        if current and used + addition > LAYOUT_MAX_SPAN:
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
        # Snake: odd lines run right-to-left (horizontal) / bottom-to-top (vertical).
        reversed_line = line_index % 2 == 1
        along_cursor = 0.0
        for idx in line:
            b_along = block_along[idx]
            offset = along_cursor
            if reversed_line:
                offset = total_along - along_cursor - b_along
            block_origin = offset
            # Centre this layer's stack inside the line's across extent.
            stack_across = block_across[idx]
            cursor = (line_across - stack_across) / 2.0
            for nid in ordered_layers[idx]:
                a_size = across_size(nid)
                n_along = along_size(nid)
                pos_along = block_origin + (b_along - n_along) / 2.0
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


def layered_layout(
    nodes: Sequence,
    edges: Iterable,
    *,
    orientation: str = "horizontal",
    selected_ids: Iterable[str] | None = None,
) -> LayoutResult:
    """Compute a readable layered layout for ``nodes`` / ``edges``.

    ``nodes`` are schema ``NodeDef``-like objects (``id``, ``type``).  ``selected_ids``
    restricts the layout to a subset; edges to/from unselected nodes are ignored and
    the selected nodes are laid out as their own induced DAG.
    """
    orientation = "vertical" if str(orientation).lower().startswith("v") else "horizontal"
    selected = None if selected_ids is None else {str(nid) for nid in selected_ids}
    node_list = [n for n in nodes if selected is None or str(n.id) in selected]
    node_ids = [str(n.id) for n in node_list]
    if not node_ids:
        return LayoutResult({}, (), 0, 0.0, 0.0)
    footprints = {str(n.id): node_footprint(n) for n in node_list}
    edge_pairs: list[tuple[str, str]] = []
    for edge in edges:
        src, dst = _edge_endpoints(edge)
        if src == dst or src not in set(node_ids) or dst not in set(node_ids):
            continue
        edge_pairs.append((src, dst))
    preds, succs, rank = _topology(node_ids, edge_pairs)
    layers: dict[int, list[str]] = {}
    for nid in node_ids:
        layers.setdefault(rank[nid], []).append(nid)
    order, _cost = _order_layers(layers, preds, succs, edge_pairs, rank)
    ordered_layers = [order[r] for r in sorted(order)]
    positions, lines_count, width, height = _snake_pack(
        ordered_layers, footprints, orientation=orientation
    )
    return LayoutResult(
        positions=positions,
        layers=tuple(tuple(layer) for layer in ordered_layers),
        lines=lines_count,
        width=width,
        height=height,
    )


__all__ = [
    "LAYOUT_GAP_X",
    "LAYOUT_GAP_Y",
    "LAYOUT_MARGIN_X",
    "LAYOUT_MARGIN_Y",
    "LAYOUT_MAX_SPAN",
    "ORIENTATIONS",
    "LayoutResult",
    "layered_layout",
    "node_footprint",
]
