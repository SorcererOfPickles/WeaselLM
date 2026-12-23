"""Interactive DearPyGui node_editor canvas with Plain/Geek mode, soft grid, and left-to-right flow.

Zoom/pan is applied in *viewport space* (``screen = padding + (graph + pan) * zoom``):
node positions stored in the blueprint are never scaled, and the camera never resizes
the host container - the node editor fills its layout slot and only the node positions
move, so a Frame Selected / Fit All can never shrink the workspace around it.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Callable

import dearpygui.dearpygui as dpg

from weasellm.compiler.loop_semantics import node_loop_spec
from weasellm.registry.capabilities import DEFAULT_MOD_ROUTING_MODE
from weasellm.registry.nodes import NODE_REGISTRY, resolve_node_ports
from weasellm.schema import ArchBlueprint, NodeType, SymbolicDim, TensorShape
from weasellm.ui.i18n import is_en, t
from weasellm.ui.state import AppState

_LOGGER = logging.getLogger("weasellm")


def _log_ctx_menu_failure(exc: BaseException) -> None:
    """Report a failed context-menu rebuild without taking the studio down.

    DearPyGui raises ``Alias already exists`` when a window tag survives a rebuild; the
    exception used to escape from ``contextlib.__enter__`` and abort the app.  A canvas
    without a right-click menu is degraded, not broken, so this only records the reason.
    """
    try:
        from weasellm.ui.logbus import log_event  # type: ignore
    except Exception:  # noqa: BLE001 - no logger in this build
        return
    try:
        log_event("warning", f"canvas context menu unavailable: {exc}")
    except Exception:  # noqa: BLE001
        pass
from weasellm.ui.layout import classify_edges
from weasellm.ui.theme import (
    get_accent_button_theme,
    get_active_theme,
    get_node_link_theme,
    get_node_theme,
    get_soft_grid_theme,
    get_tokens,
)
from weasellm.ui.viewport import (
    Bounds,
    CanvasPlacement,
    DEFAULT_NODE_H,
    DEFAULT_NODE_W,
    REPEAT_NODE_H,
    REPEAT_NODE_W,
    Rect,
    Viewport,
    bounds_from_rects,
    graph_content_bounds,
    node_rects,
    selection_bounds,
)

_LIVE_EDITOR_ID: int | str | None = None
_LIVE_NODE_TAGS: dict[str, tuple[int | str, float]] = {}
_LIVE_TAG_TO_NODE_ID: dict[int | str, str] = {}
_LIVE_GRAPH_KEY: str | None = None
_LIVE_PORT_TAGS: dict[str, int | str] = {}
#: edge id -> live node-link item (for the main-flow / residual edge-style check).
_LIVE_LINK_TAGS: dict[str, int | str] = {}
#: live node-link item -> blueprint edge id (Delete key / context-menu link deletion).
_LIVE_LINK_TO_EDGE: dict[int | str, str] = {}
_LIVE_NODE_SIZES: dict[tuple[str, str], tuple[float, float]] = {}
#: Semantic zoom thresholds: below FULL the plain descriptions disappear, below
#: MINIMAL the tech badges / tensor shapes / secondary buttons disappear too.  The
#: node titles and ports always stay visible.
SEMANTIC_FULL_DETAIL_ZOOM = 0.85
SEMANTIC_MINIMAL_DETAIL_ZOOM = 0.55
_LIVE_PLACEMENT: CanvasPlacement | None = None
_LIVE_CANVAS_SIZE: tuple[float, float] = (0.0, 0.0)
_LIVE_VIEW_SIZE: tuple[float, float] = (0.0, 0.0)
_LIVE_DIVE_TARGETS: dict[str, str] = {}
_LIVE_JUMP: Callable[[str], None] | None = None
#: widget position we drew each node at, and the placement used at that moment.
#: A node counts as dragged only when its widget moved away from this baseline.
_LIVE_DRAWN_POS: dict[str, tuple[float, float]] = {}
#: Memoised default positions of the synthetic terminal nodes, per live graph object
#: (so adding nodes does not push the default output node around, while a new project
#: / preset / undo never inherits the previous document's default).  User drags are
#: persisted in the blueprint's ``port_positions`` and always win over this cache.
_LIVE_PORT_POS: dict[tuple[int, str, str], tuple[float, float]] = {}
_LIVE_DRAWN_PLACEMENT: CanvasPlacement | None = None
#: Node ids whose widget moved since the previous ``sync_node_positions`` call.
#: ``take_last_dragged_node_ids`` consumes it (the mouse-release handler uses it to
#: detect "this node was just dropped" without guessing from the blueprint).
_LIVE_LAST_DRAGGED: set[str] = set()
#: Graph-space point of the last right-click (the context menu anchors node
#: creation there instead of under the menu item the user finally clicks).
_LIVE_CTX_GRAPH_ANCHOR: tuple[float, float] | None = None
#: Edge targeted by the right-click "Delete Link" item (hovered / selected / under cursor).
_LIVE_CTX_LINK_EDGE: str | None = None
#: "Select all" fallback: DearPyGui 2.3.1 has no ``set_selected_nodes``, so Ctrl+A
#: keeps a logical selection that every consumer (copy / delete / inspector) reads
#: through :func:`get_selected_node_ids`.
_LIVE_LOGICAL_SELECTION: list[str] = []
_LIVE_LOGICAL_SELECTION_GRAPH: str | None = None

#: A second click on the same already-selected node within this window dives in.
DIVE_DOUBLE_CLICK_WINDOW = 0.45
_CLICK_STATE: dict[str, object] = {"node_id": None, "time": 0.0}

_PORT_SIZES = {"__in__": (196.0, 116.0), "__out__": (168.0, 96.0)}

#: Creation snaps to this grid (graph units).  20 keeps every shipped preset's
#: hand-authored coordinates (multiples of 20/40) valid.
NODE_GRID = 20.0
#: A node dropped with its centre within this graph-space distance of a wire is
#: considered "dropped on the wire" (the node editor draws links as curves, so the
#: straight producer→consumer segment is only an approximation of the drawn link).
WIRE_DROP_RADIUS = 56.0


def semantic_detail_level(zoom: float) -> str:
    """Semantic-zoom detail level for the node canvas at ``zoom``.

    ``full``    >= 85%: title + description + tech badges + tensor shapes + actions.
    ``compact`` >= 55%: title + tech badges + tensor shapes + actions (no description).
    ``minimal`` <  55%: title + ports only (secondary params/descriptions hidden).
    """
    try:
        value = float(zoom)
    except (TypeError, ValueError):
        value = 1.0
    if value >= SEMANTIC_FULL_DETAIL_ZOOM:
        return "full"
    if value >= SEMANTIC_MINIMAL_DETAIL_ZOOM:
        return "compact"
    return "minimal"


def _item_alive(tag) -> bool:
    """``dpg.does_item_exist`` that also tolerates a destroyed context."""
    if tag is None:
        return False
    try:
        return bool(dpg.does_item_exist(tag))
    except Exception:  # noqa: BLE001 - item registry not ready / context destroyed
        return False


def _safe_bind_theme(item_tag, theme) -> bool:
    """Bind a theme only when the target still exists.

    DearPyGui raises ``[1005] Item not found`` for a stale id, and a breadcrumb jump
    rebuilds the node canvas while the previous node tags may still be referenced, so
    every theme bind is guarded instead of aborting the whole UI refresh.
    """
    if theme is None or not _item_alive(item_tag):
        return False
    try:
        dpg.bind_item_theme(item_tag, theme)
    except Exception:  # noqa: BLE001 - item vanished between the check and the bind
        return False
    return True


def _safe_apply_theme(item_tag, factory, *args, **kwargs) -> bool:
    """Resolve a theme with ``factory`` and bind it; never raise.

    ``factory`` used to be evaluated as an argument to ``_safe_bind_theme``, so an
    exception from theme creation itself escaped before the guard ran - and out of
    the node editor's ``with`` block, corrupting the container stack.  Both halves
    are guarded here: a bad theme degrades colours, it never aborts the render.
    """
    try:
        theme = factory(*args, **kwargs)
    except Exception:  # noqa: BLE001 - cosmetics must never break a render
        return False
    if theme is None:
        return False
    try:
        return _safe_bind_theme(item_tag, theme)
    except Exception:  # noqa: BLE001 - even the guarded bind must not escape
        return False


def _safe_delete(tag) -> None:
    if not _item_alive(tag):
        return
    try:
        dpg.delete_item(tag)
    except Exception:  # noqa: BLE001 - already gone
        pass


def _alias_taken(tag) -> bool:
    """True when DearPyGui's alias table still owns ``tag``."""
    try:
        return bool(dpg.does_alias_exist(tag))
    except Exception:  # noqa: BLE001 - old DearPyGui without does_alias_exist
        return False


def free_dangling_ui_tag(tag) -> bool:
    """Free ``tag`` when its alias outlived its item; True when usable.

    DearPyGui 2.3.1 checks the alias table when adding a widget but resolves
    ``does_item_exist`` through the item table.  An alias whose item is already
    gone therefore passes ``does_item_exist`` yet makes the next ``add_*`` raise
    "Alias already exists" inside a ``with`` block - and the context manager's
    ``finally`` then pops a container that was never pushed.  Reuse the alias id
    when it resolves, otherwise drop the alias, so the caller can safely create
    the widget.  Returns False when a live item still owns the tag.
    """
    if _item_alive(tag):
        return False
    if not _alias_taken(tag):
        return True
    alias_id = 0
    try:
        alias_id = dpg.get_alias_id(tag)
    except Exception:  # noqa: BLE001
        alias_id = 0
    if alias_id:
        try:
            dpg.delete_item(alias_id)
        except Exception:  # noqa: BLE001 - already gone
            pass
    try:
        dpg.remove_alias(tag)
    except Exception:  # noqa: BLE001 - alias already gone
        pass
    return not _alias_taken(tag)


def _safe_configure(tag, **kwargs) -> bool:
    if not _item_alive(tag):
        return False
    try:
        dpg.configure_item(tag, **kwargs)
    except Exception:  # noqa: BLE001 - item vanished mid-rebuild
        return False
    return True


def _safe_delete_children(parent_tag) -> None:
    """Clear the previous canvas drawing without touching a destroyed parent."""
    if not _item_alive(parent_tag):
        return
    try:
        dpg.delete_item(parent_tag, children_only=True)
    except Exception:  # noqa: BLE001 - parent disappeared mid-rebuild
        pass


def _graph_nodes(blueprint: ArchBlueprint, graph_key: str | None):
    """``(nodes, edges)`` of ``graph_key``; missing / ``None`` / unknown keys are empty."""
    graph = _graph_obj(blueprint, graph_key)
    if graph is None:
        return [], []
    return graph.nodes, graph.edges


def _graph_obj(blueprint: ArchBlueprint, graph_key: str | None):
    """The :class:`GraphDef` / :class:`SubgraphDef` holding ``graph_key`` (or ``None``).

    A missing, stale, empty or non-string key is not an error: the UI may hold a graph
    key from a canvas that was just torn down (a breadcrumb jump rebuilds the view), so
    every unknown key resolves to ``None`` instead of raising ``AttributeError``.
    """
    if blueprint is None or not isinstance(graph_key, str) or not graph_key:
        return None
    if graph_key == "root":
        return getattr(blueprint, "graph", None)
    try:
        if graph_key.startswith("L3:"):
            graphs = getattr(blueprint, "l3_graphs", None) or {}
            return graphs.get(graph_key[3:])
        subgraphs = getattr(blueprint, "subgraphs", None) or {}
        return subgraphs.get(graph_key)
    except (AttributeError, TypeError, KeyError):
        return None


def graph_nodes_and_edges(blueprint: ArchBlueprint, graph_key: str | None):
    """Public ``(nodes, edges)`` of one graph (empty lists for a missing graph).

    The returned lists are the live blueprint lists: mutating them edits the graph.
    """
    return _graph_nodes(blueprint, graph_key)


# ---------------------------------------------------------------------------
# Node creation positions (cursor -> graph space, grid snapped)
# ---------------------------------------------------------------------------
def snap_scalar(value: float, grid: float = NODE_GRID) -> float:
    """Snap one graph coordinate to ``grid`` (total: bad input falls back to 0)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number or number in (float("inf"), float("-inf")):
        return 0.0
    step = float(grid) if grid and float(grid) > 0.0 else NODE_GRID
    return round(number / step) * step


def snap_to_grid(pos: tuple[float, float], grid: float = NODE_GRID) -> tuple[float, float]:
    """Snap a graph-space point to the creation grid."""
    return (snap_scalar(pos[0], grid), snap_scalar(pos[1], grid))


def cursor_canvas_point(mouse: tuple[float, float] | None = None) -> tuple[float, float] | None:
    """Cursor position in canvas-local pixels, or ``None`` when it is off the canvas.

    ``screen = origin + canvas`` where ``origin`` is the calibrated window position of
    the node editor's top-left corner (see :func:`get_canvas_origin`).  A point outside
    the visible canvas is rejected so callers can fall back to the canvas centre.
    """
    if _LIVE_PLACEMENT is None:
        return None
    origin = get_canvas_origin()
    if origin is None:
        return None
    point = mouse if mouse is not None else dpg.get_mouse_pos(local=False)
    if not point:
        return None
    try:
        x = float(point[0]) - float(origin[0])
        y = float(point[1]) - float(origin[1])
    except (TypeError, ValueError, IndexError):
        return None
    view_w, view_h = _LIVE_VIEW_SIZE
    if view_w <= 0.0 or view_h <= 0.0:
        return None
    if not (-6.0 <= x <= view_w + 64.0 and -6.0 <= y <= view_h + 64.0):
        return None
    return x, y


def cursor_graph_position(mouse: tuple[float, float] | None = None) -> tuple[float, float] | None:
    """Cursor position in graph space, or ``None`` when the cursor is off the canvas."""
    point = cursor_canvas_point(mouse)
    if point is None or _LIVE_PLACEMENT is None:
        return None
    return _LIVE_PLACEMENT.unplace(point)


def canvas_center_graph_position() -> tuple[float, float] | None:
    """Graph-space point at the centre of the visible canvas."""
    if _LIVE_PLACEMENT is None:
        return None
    view_w, view_h = _LIVE_VIEW_SIZE
    if view_w <= 0.0 or view_h <= 0.0:
        return None
    return _LIVE_PLACEMENT.unplace((view_w / 2.0, view_h / 2.0))


def creation_offset(node_type: NodeType | str | None = None) -> tuple[float, float]:
    """Half node size: new nodes are centred under the cursor, not corner-anchored."""
    if str(node_type) in ("Repeat", "Loop"):
        return (REPEAT_NODE_W / 2.0, REPEAT_NODE_H / 2.0)
    return (DEFAULT_NODE_W / 2.0, DEFAULT_NODE_H / 2.0)


def creation_position(
    anchor: tuple[float, float] | None = None,
    node_type: NodeType | str | None = None,
) -> tuple[float, float]:
    """Graph-space top-left for a new node, centred on ``anchor`` / the cursor.

    ``anchor`` is a graph-space point captured before the menu opened (Tab palette /
    right-click menu).  When it is omitted the live cursor is used; when the cursor is
    off the canvas the node is placed at the canvas centre.  The result is always
    snapped to :data:`NODE_GRID`.
    """
    point = anchor
    if point is None:
        point = cursor_graph_position()
    if point is None:
        point = canvas_center_graph_position()
    if point is None:
        point = (320.0, 240.0)
    offset_x, offset_y = creation_offset(node_type)
    return snap_to_grid((float(point[0]) - offset_x, float(point[1]) - offset_y))


# ---------------------------------------------------------------------------
# Wire geometry (graph space) for insert-on-wire
# ---------------------------------------------------------------------------
def node_graph_rects(blueprint: ArchBlueprint, graph_key: str) -> dict[str, Rect]:
    """Graph-space rectangle of every node in ``graph_key`` (measured size when known)."""
    positions = graph_layout_positions(blueprint, graph_key)
    sizes = {
        nid: _live_size(graph_key, nid)
        for nid in positions
        if _live_size(graph_key, nid) is not None
    }
    return node_rects(
        blueprint,
        graph_key,
        node_sizes={k: v for k, v in sizes.items() if v is not None},
        node_positions=positions,
    )


def _endpoint_point(
    endpoint: str,
    rects: dict[str, Rect],
    graph_key: str,
    ports: dict[str, tuple[float, float]],
    source: bool,
) -> tuple[float, float] | None:
    """Approximate graph-space point where a link meets its node (right/left edge).

    The node editor draws a link between the port rows, not the node's vertical
    centre; the straight-line approximation is good enough for a drop test whose
    radius is a whole port row (~56 graph units).
    """
    node_id, _, _port = str(endpoint).partition(":")
    if node_id == "in":
        size = _live_size(graph_key, "__in__") or _PORT_SIZES["__in__"]
        pos = ports.get("in", (12.0, 185.0))
        rect = Rect(float(pos[0]), float(pos[1]), float(size[0]), float(size[1]))
    elif node_id == "out":
        size = _live_size(graph_key, "__out__") or _PORT_SIZES["__out__"]
        pos = ports.get("out", (700.0, 185.0))
        rect = Rect(float(pos[0]), float(pos[1]), float(size[0]), float(size[1]))
    else:
        rect = rects.get(node_id)
        if rect is None:
            return None
    return (rect.right, rect.cy) if source else (rect.x, rect.cy)


def wire_segments(
    blueprint: ArchBlueprint,
    graph_key: str,
    exclude_node_ids: list[str] | tuple[str, ...] | set[str] = (),
) -> list[tuple[str, str, str, tuple[float, float], tuple[float, float]]]:
    """Straight graph-space segment approximating every drawn link.

    Returns ``(edge_id, source_endpoint, target_endpoint, (x1, y1), (x2, y2))``.
    Edges touching an excluded node are skipped (a node already wired to the graph
    is never a candidate for "insert on wire").
    """
    nodes, edges = _graph_nodes(blueprint, graph_key)
    if not nodes or not edges:
        return []
    excluded = {str(nid) for nid in exclude_node_ids}
    positions = graph_layout_positions(blueprint, graph_key)
    rects = node_graph_rects(blueprint, graph_key)
    in_pos, out_pos = graph_port_positions(blueprint, graph_key, positions)
    ports = {"in": in_pos, "out": out_pos}
    segments: list[tuple[str, str, str, tuple[float, float], tuple[float, float]]] = []
    for edge in edges:
        src_id = str(edge.source).split(":", 1)[0]
        dst_id = str(edge.target).split(":", 1)[0]
        if src_id in excluded or dst_id in excluded:
            continue
        start = _endpoint_point(edge.source, rects, graph_key, ports, source=True)
        end = _endpoint_point(edge.target, rects, graph_key, ports, source=False)
        if start is None or end is None:
            continue
        segments.append((edge.id, edge.source, edge.target, start, end))
    return segments


def _point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    """Shortest distance from ``point`` to the segment ``start``–``end``."""
    px, py = float(point[0]), float(point[1])
    ax, ay = float(start[0]), float(start[1])
    bx, by = float(end[0]), float(end[1])
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-9:
        return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return ((px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2) ** 0.5


def edges_near_point(
    blueprint: ArchBlueprint,
    graph_key: str,
    point: tuple[float, float],
    radius: float = WIRE_DROP_RADIUS,
    exclude_node_ids: list[str] | tuple[str, ...] | set[str] = (),
) -> list[tuple[float, str]]:
    """Links whose straight segment passes within ``radius`` of ``point``.

    Sorted nearest-first as ``(distance, edge_id)``; an empty list means "not on a wire".
    """
    hits: list[tuple[float, str]] = []
    for edge_id, _source, _target, start, end in wire_segments(
        blueprint, graph_key, exclude_node_ids=exclude_node_ids
    ):
        distance = _point_segment_distance(point, start, end)
        if distance <= float(radius):
            hits.append((distance, edge_id))
    hits.sort(key=lambda item: item[0])
    return hits


def take_last_dragged_node_ids() -> list[str]:
    """Node ids whose widget moved during the last position sync (consumes the set)."""
    ids = [nid for nid in _LIVE_LAST_DRAGGED if nid in _LIVE_NODE_TAGS]
    _LIVE_LAST_DRAGGED.clear()
    return ids


# ---------------------------------------------------------------------------
# Logical selection (Ctrl+A fallback: DearPyGui 2.3.1 has no selection setter)
# ---------------------------------------------------------------------------
def set_logical_selection(node_ids: list[str], graph_key: str | None = None) -> None:
    """Remember "these nodes are selected" for consumers of the selection.

    The native node-editor selection is cleared first so the fallback is not shadowed
    by a previously clicked node (``get_selected_node_ids`` prefers native ids).
    """
    global _LIVE_LOGICAL_SELECTION, _LIVE_LOGICAL_SELECTION_GRAPH
    clear_native_selection()
    _LIVE_LOGICAL_SELECTION = [str(nid) for nid in node_ids]
    _LIVE_LOGICAL_SELECTION_GRAPH = graph_key if graph_key is not None else _LIVE_GRAPH_KEY


def clear_native_selection() -> None:
    """Clear the node editor's native selection (2.3.1 exposes only the clear call)."""
    if _LIVE_EDITOR_ID is None or not dpg.does_item_exist(_LIVE_EDITOR_ID):
        return
    try:
        dpg.clear_selected_nodes(_LIVE_EDITOR_ID)
    except Exception:  # noqa: BLE001 - id recycled / older build without the call
        pass


def clear_logical_selection() -> None:
    global _LIVE_LOGICAL_SELECTION, _LIVE_LOGICAL_SELECTION_GRAPH
    _LIVE_LOGICAL_SELECTION = []
    _LIVE_LOGICAL_SELECTION_GRAPH = None


def get_logical_selection() -> list[str]:
    if _LIVE_LOGICAL_SELECTION and _LIVE_LOGICAL_SELECTION_GRAPH == _LIVE_GRAPH_KEY:
        return list(_LIVE_LOGICAL_SELECTION)
    return []


def _live_size(graph_key: str, key: str) -> tuple[float, float] | None:
    return _LIVE_NODE_SIZES.get((graph_key, key))


def _capture_live_sizes() -> None:
    """Remember real widget sizes (in graph units) before the canvas is rebuilt.

    Sizes are only trusted when the node sat fully inside the canvas: DearPyGui
    reports clipped rects for items that were scrolled out of view, and a clipped
    width would make Fit All compute a canvas that is too small.

    The viewport only scales *positions* - the node widgets themselves keep their
    pixel size at every zoom - so the measured pixel size is already expressed in
    graph units.  Dividing it by the zoom (as an earlier revision did) made the
    selection bounds depend on the current camera, which fed a different zoom back
    into the next Frame Selected / Fit All.
    """
    if _LIVE_GRAPH_KEY is None:
        return
    canvas_w, canvas_h = _LIVE_CANVAS_SIZE
    view_w, view_h = _LIVE_VIEW_SIZE

    def _visible_size(tag: int | str) -> tuple[float, float] | None:
        """Widget size in graph units, but only when it was fully visible on screen."""
        if not dpg.does_item_exist(tag):
            return None
        try:
            pos = dpg.get_item_pos(tag)
        except Exception:  # noqa: BLE001 - layout not ready yet
            return None
        try:
            size = dpg.get_item_rect_size(tag)
        except Exception:  # noqa: BLE001 - id recycled by another widget type
            return None
        if not pos or not size or size[0] <= 4 or size[1] <= 4:
            return None
        # ``pos``/``size`` are both canvas pixels here: never mix them with graph units.
        x0, y0 = float(pos[0]), float(pos[1])
        width, height = float(size[0]), float(size[1])
        if x0 < 0.0 or y0 < 0.0:
            return None
        x1, y1 = x0 + width, y0 + height
        # DearPyGui reports clipped rects for nodes outside the scrolled view; a clipped
        # width would make Fit All compute a canvas that is too small, so reject it.
        if view_w > 0 and view_h > 0 and (x1 > view_w or y1 > view_h):
            return None
        if canvas_w > 0 and canvas_h > 0 and (x1 > canvas_w or y1 > canvas_h):
            return None
        return width, height

    for nid, (tag, _zoom) in list(_LIVE_NODE_TAGS.items()):
        size = _visible_size(tag)
        if size is not None:
            _LIVE_NODE_SIZES[(_LIVE_GRAPH_KEY, nid)] = size
    for key, tag in list(_LIVE_PORT_TAGS.items()):
        size = _visible_size(tag)
        if size is not None:
            _LIVE_NODE_SIZES[(_LIVE_GRAPH_KEY, key)] = size


_UNSET_GRAPH_KEY = object()


def sync_node_positions(
    blueprint: ArchBlueprint,
    graph_key: str | None | object = _UNSET_GRAPH_KEY,
) -> None:
    """Persist dragged node positions back into the blueprint (inverse viewport transform).

    Only a node the *user actually moved* is written back.  The canvas rounds its
    placement to whole pixels, so re-deriving every position on every rebuild would
    drift the author's graph coordinates a little on each zoom / fit / resize (the
    camera must never mutate graph space).

    ``graph_key`` names the graph the live widgets were drawn from.  Keeping it
    explicit (instead of reading the ambient module global later) means a breadcrumb
    jump cannot sync the old canvas into the newly selected graph, and a ``None`` /
    unknown key is a harmless no-op.  When omitted, the live canvas key is used.

    Nodes that moved are recorded in ``_LIVE_LAST_DRAGGED`` so the mouse-release
    handler can tell "the user just dropped node X" from an ordinary click.
    """
    _LIVE_LAST_DRAGGED.clear()
    live_key = _LIVE_GRAPH_KEY
    key = live_key if graph_key is _UNSET_GRAPH_KEY else graph_key
    if not isinstance(key, str) or not key or live_key is None or key != live_key:
        # No live graph, an explicit ``None`` key, or a caller asking about a different
        # graph than the one whose widgets are on screen: never write anywhere.
        return
    if not (_LIVE_NODE_TAGS or _LIVE_PORT_TAGS) or _LIVE_PLACEMENT is None:
        return
    graph_obj = _graph_obj(blueprint, key)
    if graph_obj is None:
        # Stale/unknown key: tolerate it instead of failing to resolve the target.
        return
    nodes = graph_obj.nodes
    node_map = {n.id: n for n in nodes}
    for nid, (tag, _zoom) in list(_LIVE_NODE_TAGS.items()):
        node = node_map.get(nid)
        if node is None or not dpg.does_item_exist(tag):
            continue
        try:
            pos = dpg.get_item_pos(tag)
        except Exception:  # noqa: BLE001 - id recycled by another widget type
            continue
        if not pos:
            continue
        # Compare against the spot *we* drew the node at, not against a recomputed
        # expectation: the expectation moves whenever the camera or the graph content
        # changes, which made panning / adding a node look like a drag and rewrote the
        # author's coordinates (nodes snapped back, output nodes jumped).
        baseline = _LIVE_DRAWN_POS.get(nid)
        if baseline is None:
            _LIVE_DRAWN_POS[nid] = (float(pos[0]), float(pos[1]))
            continue
        if abs(float(pos[0]) - baseline[0]) <= 0.75 and abs(float(pos[1]) - baseline[1]) <= 0.75:
            continue  # untouched since we drew it: keep the exact graph coordinates
        placement = _LIVE_DRAWN_PLACEMENT or _LIVE_PLACEMENT
        graph_x, graph_y = placement.unplace(pos)
        node.position = (round(graph_x, 1), round(graph_y, 1))
        _LIVE_DRAWN_POS[nid] = (float(pos[0]), float(pos[1]))
        _LIVE_LAST_DRAGGED.add(nid)

    # The synthetic terminal nodes (``__in__`` / ``__out__``) are draggable too.  Their
    # positions are layout metadata stored in the graph's ``port_positions`` so a drag
    # survives pan/zoom/fit/reload; edges keep attaching to the live node attributes.
    stored_ports = getattr(graph_obj, "port_positions", None)
    for port_key, tag in list(_LIVE_PORT_TAGS.items()):
        if not dpg.does_item_exist(tag):
            continue
        try:
            pos = dpg.get_item_pos(tag)
        except Exception:  # noqa: BLE001 - id recycled by another widget type
            continue
        if not pos:
            continue
        baseline_key = f"{port_key}:{key}"
        baseline = _LIVE_DRAWN_POS.get(baseline_key)
        if baseline is None:
            _LIVE_DRAWN_POS[baseline_key] = (float(pos[0]), float(pos[1]))
            continue
        if abs(float(pos[0]) - baseline[0]) <= 0.75 and abs(float(pos[1]) - baseline[1]) <= 0.75:
            continue  # untouched since we drew it: keep the exact graph coordinates
        placement = _LIVE_DRAWN_PLACEMENT or _LIVE_PLACEMENT
        graph_x, graph_y = placement.unplace(pos)
        dragged_pos = (round(graph_x, 1), round(graph_y, 1))
        if isinstance(stored_ports, dict):
            stored_ports[port_key] = dragged_pos
        _LIVE_DRAWN_POS[baseline_key] = (float(pos[0]), float(pos[1]))


def get_selected_node_ids() -> list[str]:
    """Node_ids currently selected in the active dpg.node_editor.

    When DearPyGui reports no native selection but Ctrl+A installed a *logical*
    selection (2.3.1 has no ``set_selected_nodes``), that selection is returned so
    copy / delete / the inspector all act on what the user selected.
    """
    native: list[str] = []
    if _LIVE_EDITOR_ID is not None and dpg.does_item_exist(_LIVE_EDITOR_ID):
        try:
            selected = dpg.get_selected_nodes(_LIVE_EDITOR_ID) or []
        except Exception:  # noqa: BLE001 - the id was recycled by another widget type
            selected = []
        native = [_LIVE_TAG_TO_NODE_ID[t] for t in selected if t in _LIVE_TAG_TO_NODE_ID]
    if native:
        return native
    return get_logical_selection()


def get_live_graph_key() -> str | None:
    """The graph key the live node canvas was drawn from (``None`` off a node canvas).

    Callers persist drags before changing navigation state: after a breadcrumb jump
    ``state.active_graph`` already names the *target* while the widget tags still
    belong to the canvas on screen.
    """
    return _LIVE_GRAPH_KEY


def clear_live_canvas() -> None:
    """Forget the node canvas that was replaced by a diagram view (L0 overview / L2).

    DearPyGui recycles item ids, so keeping a stale editor id around makes
    ``get_selected_nodes`` fail with ``[1002] Incompatible type`` after the canvas is
    torn down.  Node sizes are kept (``_LIVE_NODE_SIZES``) so Fit All stays accurate.
    """
    global _LIVE_EDITOR_ID, _LIVE_GRAPH_KEY, _LIVE_PLACEMENT, _LIVE_CANVAS_SIZE, _LIVE_VIEW_SIZE
    _LIVE_EDITOR_ID = None
    _LIVE_GRAPH_KEY = None
    _LIVE_PLACEMENT = None
    _LIVE_CANVAS_SIZE = (0.0, 0.0)
    _LIVE_VIEW_SIZE = (0.0, 0.0)
    _LIVE_NODE_TAGS.clear()
    _LIVE_DRAWN_POS.clear()
    _LIVE_TAG_TO_NODE_ID.clear()
    _LIVE_PORT_TAGS.clear()
    _LIVE_LINK_TAGS.clear()
    _LIVE_LINK_TO_EDGE.clear()
    _LIVE_DIVE_TARGETS.clear()
    _LIVE_LAST_DRAGGED.clear()
    clear_logical_selection()


def get_canvas_viewport() -> Viewport:
    """The viewport (zoom/pan) used for the last rendered node canvas."""
    return _LIVE_PLACEMENT.viewport if _LIVE_PLACEMENT is not None else Viewport()


def get_canvas_size() -> tuple[float, float]:
    return _LIVE_CANVAS_SIZE


def get_canvas_placement() -> CanvasPlacement | None:
    """Placement (viewport + content bounds) of the last rendered node canvas."""
    return _LIVE_PLACEMENT


def get_canvas_origin() -> tuple[float, float] | None:
    """Window-space origin of the node editor (the canvas-local ``(0, 0)``).

    DearPyGui 2.3 does not expose ``rect_min`` for child windows, and a node editor
    reports ``(0, 0)`` for its own state, so the origin is calibrated from a live
    node: ``origin = node.rect_min - node.pos``.
    """
    for _nid, (tag, _zoom) in list(_LIVE_NODE_TAGS.items()):
        if not dpg.does_item_exist(tag):
            continue
        try:
            state = dpg.get_item_state(tag)
            pos = dpg.get_item_pos(tag)
        except Exception:  # noqa: BLE001 - layout not ready yet
            continue
        rmin = state.get("rect_min") if isinstance(state, dict) else None
        if not rmin or not pos:
            continue
        return float(rmin[0]) - float(pos[0]), float(rmin[1]) - float(pos[1])
    return None


def _pseudo_rects(graph_key: str, in_pos, out_pos) -> list[Rect]:
    inside = _live_size(graph_key, "__in__") or _PORT_SIZES["__in__"]
    outside = _live_size(graph_key, "__out__") or _PORT_SIZES["__out__"]
    return [
        Rect(float(in_pos[0]), float(in_pos[1]), float(inside[0]), float(inside[1])),
        Rect(float(out_pos[0]), float(out_pos[1]), float(outside[0]), float(outside[1])),
    ]


def _canvas_geometry(
    blueprint: ArchBlueprint,
    graph_key: str,
    positions: dict[str, tuple[float, float]],
    in_pos: tuple[float, float],
    out_pos: tuple[float, float],
) -> tuple[dict[str, tuple[float, float]], Bounds]:
    sizes = {
        nid: _live_size(graph_key, nid)
        for nid in positions
        if _live_size(graph_key, nid) is not None
    }
    extras = _pseudo_rects(graph_key, in_pos, out_pos)
    bounds = graph_content_bounds(
        blueprint,
        graph_key,
        node_sizes={k: v for k, v in sizes.items() if v is not None},
        node_positions=positions,
        extra_rects=extras,
    )
    if bounds is None:
        bounds = bounds_from_rects(extras) or Bounds(0.0, 0.0, 640.0, 420.0)
    return {k: v for k, v in sizes.items() if v is not None}, bounds


def graph_layout_positions(blueprint: ArchBlueprint, graph_key: str) -> dict[str, tuple[float, float]]:
    """Graph-space position used to render each node.

    Always the author's stored ``node.position``.  This used to fall back to a computed
    tidy row whenever the graph had five nodes or fewer, which silently discarded every
    drag the user made in a small graph (the "nodes spring back" report).
    """
    nodes, _edges = _graph_nodes(blueprint, graph_key)
    positions: dict[str, tuple[float, float]] = {}
    for node in nodes:
        positions[node.id] = (float(node.position[0]), float(node.position[1]))
    return positions


def graph_port_positions(
    blueprint: ArchBlueprint,
    graph_key: str,
    positions: dict[str, tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Graph-space positions of the synthetic input/output port nodes.

    A user drag is persisted in the graph's ``port_positions`` and always wins.  With
    no drag the input sits at the left margin and the output is placed once per graph
    to the right of the content: deriving the output from the current node count /
    max x on every frame made it jump right every time a node was added.
    """
    is_l3 = isinstance(graph_key, str) and graph_key.startswith("L3:")
    in_y = 200.0 if is_l3 else 185.0
    graph_obj = _graph_obj(blueprint, graph_key)
    stored = getattr(graph_obj, "port_positions", None) if graph_obj is not None else None
    if not isinstance(stored, dict):
        stored = {}

    def _stored(key: str) -> tuple[float, float] | None:
        raw = stored.get(key)
        if raw is None:
            return None
        try:
            return (float(raw[0]), float(raw[1]))
        except (TypeError, ValueError, IndexError):
            return None

    in_pos = _stored("__in__")
    if in_pos is None:
        in_pos = (12.0, in_y)
    out_pos = _stored("__out__")
    if out_pos is not None:
        return in_pos, out_pos
    cache_key = (id(graph_obj), graph_key, "out")
    cached = _LIVE_PORT_POS.get(cache_key)
    if cached is not None:
        return in_pos, cached
    max_x = max((p[0] for p in positions.values()), default=550.0)
    out_x = int(max_x + (150 if is_l3 else 125))
    out_pos = (float(out_x), in_y)
    _LIVE_PORT_POS[cache_key] = out_pos
    return in_pos, out_pos


def get_canvas_content_bounds(blueprint: ArchBlueprint, graph_key: str) -> Bounds | None:
    """Full graph bounds (nodes + Repeat containers + lateral channels + labels)."""
    positions = graph_layout_positions(blueprint, graph_key)
    in_pos, out_pos = graph_port_positions(blueprint, graph_key, positions)
    _sizes, bounds = _canvas_geometry(blueprint, graph_key, positions, in_pos, out_pos)
    return bounds


def get_canvas_selection_bounds(
    blueprint: ArchBlueprint,
    graph_key: str,
    node_ids: list[str],
) -> Bounds | None:
    """Bounds of the selected nodes, including their containers and caption strips."""
    if not node_ids:
        return None
    positions = graph_layout_positions(blueprint, graph_key)
    sizes = {
        nid: _live_size(graph_key, nid)
        for nid in positions
        if _live_size(graph_key, nid) is not None
    }
    return selection_bounds(
        blueprint,
        graph_key,
        node_ids,
        node_sizes={k: v for k, v in sizes.items() if v is not None},
        node_positions=positions,
    )


_PLAIN_PORT_NAMES: dict[str, str] = {
    "x": "输入",
    "a": "主路",
    "b": "支路",
    "out": "输出",
    "state": "循环状态",
    "q": "查询",
    "k": "键",
    "v": "值",
    "u": "输入序列",
    "decay": "衰减门",
    "state_out": "状态输出",
}

_PLAIN_NAMES: dict[str, str] = {
    "TokenEmbedding": "查字典",
    "RMSNorm": "数值稳压器",
    "Attention": "注意力机制",
    "SwiGLU": "知识加工厂",
    "MoE": "多专家会诊",
    "Linear": "线性投影",
    "Add": "残差汇合",
    "Repeat": "大脑思考层",
    "Loop": "循环",
    "Chunk": "片段压缩",
    "Unchunk": "片段还原",
    "Split": "张量切分",
    "Concat": "张量拼接",
    "Reshape": "维度重塑",
    "Permute": "维度转置",
    "MathOp": "数学运算",
    "Activation": "激活函数",
    "Norm": "归一化",
    "LearnableParam": "可学习参数",
    "SDPA_Core": "核心注意力计算",
    "Scan_Core": "Scan 扫描核",
    "TensorWrangle": "自定义算子 #1",
}

_PLAIN_DESCS: dict[str, str] = {
    "TokenEmbedding": "文字转数字向量",
    "RMSNorm": "稳定数值分布",
    "Attention": "关联上下文信息",
    "SwiGLU": "非线性特征加工",
    "MoE": "按需唤醒专家",
    "Linear": "线性特征投影",
    "Add": "合并新旧信息",
    "Repeat": "反复堆叠思考层",
    "Loop": "循环控制器",
    "Chunk": "长句打包压缩",
    "Unchunk": "压缩结果还原",
}

_L3_ROLE_NAMES: dict[str, str] = {
    "q_proj": "查询投影",
    "k_proj": "键投影",
    "v_proj": "值投影",
    "o_proj": "输出投影",
    "gate_proj": "Gate 投影",
    "up_proj": "Up 投影",
    "down_proj": "Down 投影",
}


def _format_shape(shape: TensorShape | None) -> str:
    if not shape:
        return ""
    parts = [d.format_expr() if isinstance(d, SymbolicDim) else str(d) for d in shape]
    return "[" + ", ".join(parts) + "]"


def _plain_port(port: str, plain_mode: bool) -> str:
    if not plain_mode:
        return port
    return _PLAIN_PORT_NAMES.get(port, port)


def _reset_container_stack() -> None:
    """Make DearPyGui's container stack empty, tolerating a destroyed context.

    DPG's ``with dpg.*`` context managers blindly call ``pop_container_stack()`` in
    their ``finally`` even when the matching add failed and nothing was pushed (or when
    the item is not a container).  That silently pops an *enclosing* container and the
    next ``add_node`` then fails with "Parent could not be deduced".  Every canvas
    render is a top-level operation, so resetting the stack before/after it is safe and
    turns a corrupted stack into a clean, recoverable state.
    """
    try:
        dpg.empty_container_stack()
        return
    except Exception:  # noqa: BLE001 - older DPG / context destroyed
        pass
    try:
        for _ in range(64):
            dpg.pop_container_stack()
    except Exception:  # noqa: BLE001 - stack is empty now
        pass


@contextmanager
def _safe_node_editor(*, parent: int | str, **kwargs):
    """Add + push a node editor with explicit verification and stack cleanup.

    Replaces DPG's ``with dpg.node_editor(...)`` context manager: the native manager
    ignores a failed ``push_container_stack`` and still yields, so the first ``with
    dpg.node(...)`` failed with ``[1011] Parent could not be deduced`` and its own
    ``finally`` then raised ``[1009] No container to pop``.  Here the push is checked;
    a failure raises a clear error before any child is added, and the outer
    ``render_node_canvas`` wrapper turns that into a visible fallback message.
    """
    _reset_container_stack()
    editor_id = None
    try:
        editor_id = dpg.add_node_editor(parent=parent, **kwargs)
    except Exception as exc:  # noqa: BLE001 - alias collision / invalid parent
        _reset_container_stack()
        raise RuntimeError(f"node editor creation failed: {exc}") from exc
    pushed = False
    try:
        pushed = bool(editor_id) and bool(dpg.is_item_container(editor_id))
        if pushed:
            pushed = bool(dpg.push_container_stack(editor_id))
    except Exception:  # noqa: BLE001 - broken item registry
        pushed = False
    if not pushed:
        _reset_container_stack()
        raise RuntimeError(
            f"node editor container push failed (editor={editor_id!r}); canvas not rendered"
        )
    try:
        yield editor_id
    finally:
        # Children normally balance their own push/pop; resetting here guarantees a
        # failed child ``with`` block (which may have popped our editor) cannot leak a
        # corrupt stack into the next render.
        _reset_container_stack()


def _render_canvas_failure(parent_tag: int | str, exc: BaseException, state: AppState | None = None) -> None:
    """Recover from a failed canvas render: reset the stack and show a clear message."""
    _reset_container_stack()
    message = f"Canvas render failed; recovered safely: {exc}"
    try:
        _LOGGER.error("Canvas render failed; container stack reset: %s", exc)
    except Exception:  # noqa: BLE001 - logging must not mask the recovery
        pass
    if state is not None:
        try:
            state.last_log = message if is_en() else f"画布渲染失败，已安全恢复：{exc}"
        except Exception:  # noqa: BLE001
            pass
    try:
        clear_live_canvas()
    except Exception:  # noqa: BLE001
        pass
    # A failed render must not leave the previous graph right-click menu/handler up.
    for stale_tag in ("canvas_context_menu", "canvas_ctx_handler_reg"):
        try:
            if dpg.does_item_exist(stale_tag):
                dpg.delete_item(stale_tag)
        except Exception:  # noqa: BLE001
            pass
        try:
            free_dangling_ui_tag(stale_tag)
        except Exception:  # noqa: BLE001
            pass
    try:
        _safe_delete_children(parent_tag)
    except Exception:  # noqa: BLE001
        pass
    try:
        if _item_alive(parent_tag):
            dpg.add_text(
                message if is_en() else f"画布渲染失败，已安全恢复：{exc}",
                parent=parent_tag,
                color=(240, 120, 90, 255),
                wrap=760,
            )
    except Exception:  # noqa: BLE001 - fallback itself must never raise
        pass
    _reset_container_stack()


def render_node_canvas(
    parent_tag: int | str,
    blueprint: ArchBlueprint,
    graph_key: str = "root",
    state: AppState | None = None,
    on_graph_change: Callable[[], None] | None = None,
    on_jump_subgraph: Callable[[str], None] | None = None,
    zoom: float = 1.0,
    pan: tuple[float, float] = (0.0, 0.0),
    view_size: tuple[float, float] | None = None,
    on_add_node: Callable[[NodeType, tuple[float, float] | None], None] | None = None,
    allowed_node_types: list[str] | None = None,
    on_delete_selected: Callable[[], None] | None = None,
    on_copy: Callable[[], None] | None = None,
    on_paste: Callable[[], None] | None = None,
    on_paste_shared: Callable[[], None] | None = None,
    on_duplicate: Callable[[], None] | None = None,
    on_select_all: Callable[[], None] | None = None,
    on_undo: Callable[[], None] | None = None,
    on_redo: Callable[[], None] | None = None,
    on_fit_all: Callable[[], None] | None = None,
    on_frame_selected: Callable[[], None] | None = None,
    on_reset_view: Callable[[], None] | None = None,
) -> None:
    """Public canvas entry point: render, and recover cleanly from any DPG failure.

    A failed container push / failed child add used to corrupt DPG's container stack
    and surface later as ``Parent could not be deduced`` in an unrelated refresh.  The
    implementation is wrapped so the stack is always reset and the canvas shows a
    visible error instead of crashing the studio.
    """
    try:
        _render_node_canvas_impl(
            parent_tag,
            blueprint,
            graph_key,
            state=state,
            on_graph_change=on_graph_change,
            on_jump_subgraph=on_jump_subgraph,
            zoom=zoom,
            pan=pan,
            view_size=view_size,
            on_add_node=on_add_node,
            allowed_node_types=allowed_node_types,
            on_delete_selected=on_delete_selected,
            on_copy=on_copy,
            on_paste=on_paste,
            on_paste_shared=on_paste_shared,
            on_duplicate=on_duplicate,
            on_select_all=on_select_all,
            on_undo=on_undo,
            on_redo=on_redo,
            on_fit_all=on_fit_all,
            on_frame_selected=on_frame_selected,
            on_reset_view=on_reset_view,
        )
    except Exception as exc:  # noqa: BLE001 - never let a DPG container failure escape
        _render_canvas_failure(parent_tag, exc, state)
        return
    if state is not None:
        try:
            previous = str(getattr(state, "last_log", ""))
            if previous.startswith("Canvas render failed") or previous.startswith("画布渲染失败"):
                state.last_log = "Canvas recovered" if is_en() else "画布已恢复"
        except Exception:  # noqa: BLE001 - stale state object
            pass


def _render_node_canvas_impl(
    parent_tag: int | str,
    blueprint: ArchBlueprint,
    graph_key: str = "root",
    state: AppState | None = None,
    on_graph_change: Callable[[], None] | None = None,
    on_jump_subgraph: Callable[[str], None] | None = None,
    zoom: float = 1.0,
    pan: tuple[float, float] = (0.0, 0.0),
    view_size: tuple[float, float] | None = None,
    on_add_node: Callable[[NodeType, tuple[float, float] | None], None] | None = None,
    allowed_node_types: list[str] | None = None,
    on_delete_selected: Callable[[], None] | None = None,
    on_copy: Callable[[], None] | None = None,
    on_paste: Callable[[], None] | None = None,
    on_paste_shared: Callable[[], None] | None = None,
    on_duplicate: Callable[[], None] | None = None,
    on_select_all: Callable[[], None] | None = None,
    on_undo: Callable[[], None] | None = None,
    on_redo: Callable[[], None] | None = None,
    on_fit_all: Callable[[], None] | None = None,
    on_frame_selected: Callable[[], None] | None = None,
    on_reset_view: Callable[[], None] | None = None,
) -> None:
    """Populate a dpg.node_editor with left-to-right flow, soft grid, and Plain/Geek mode.

    ``on_add_node`` receives ``(node_type, anchor)`` where ``anchor`` is the
    graph-space point the user clicked when the menu was opened (``None`` when the
    request did not come from the canvas, e.g. the menu-bar Add Node entry).
    """
    if not isinstance(graph_key, str) or not graph_key:
        # Missing / None graph key: render nothing rather than binding the node editor
        # to a graph that cannot be looked up (a breadcrumb jump may arrive here).
        return
    global _LIVE_EDITOR_ID, _LIVE_GRAPH_KEY, _LIVE_PLACEMENT, _LIVE_CANVAS_SIZE, _LIVE_VIEW_SIZE, _LIVE_JUMP
    global _LIVE_CTX_GRAPH_ANCHOR, _LIVE_CTX_LINK_EDGE
    previous_graph_key = _LIVE_GRAPH_KEY
    sync_node_positions(blueprint, previous_graph_key)
    _capture_live_sizes()
    _LIVE_NODE_TAGS.clear()
    _LIVE_TAG_TO_NODE_ID.clear()
    _LIVE_PORT_TAGS.clear()
    _LIVE_LINK_TAGS.clear()
    _LIVE_LINK_TO_EDGE.clear()
    _LIVE_CTX_LINK_EDGE = None
    _LIVE_DIVE_TARGETS.clear()
    _LIVE_EDITOR_ID = None
    _LIVE_GRAPH_KEY = graph_key
    if previous_graph_key != graph_key:
        # "Select all" must never leak into another graph / level.
        clear_logical_selection()
    _LIVE_JUMP = on_jump_subgraph

    _safe_delete_children(parent_tag)
    plain_mode = state.plain_mode if state is not None else True

    nodes, edges = _graph_nodes(blueprint, graph_key)
    if graph_key == "root":
        in_ports = blueprint.graph.inputs
        out_ports = blueprint.graph.outputs
    else:
        if graph_key.startswith("L3:"):
            sg = blueprint.l3_graphs.get(graph_key[3:])
        else:
            sg = blueprint.subgraphs.get(graph_key)
        if sg is None:
            # Stale navigation state (e.g. a blank project after a preset was open).
            # Render nothing rather than raising KeyError on the first frame.
            return
        in_ports = sg.inputs
        out_ports = sg.outputs

    edge_shapes = state.inf_full.edge_shapes if (state is not None and state.inf_full is not None) else {}
    out_shape_by_port: dict[str, str] = {}
    for e in edges:
        if e.id in edge_shapes and e.source not in out_shape_by_port:
            out_shape_by_port[e.source] = _format_shape(edge_shapes[e.id])

    attr_tags: dict[str, int | str] = {}
    tag_to_port: dict[int | str, str] = {}
    link_to_edge_id: dict[int | str, str] = {}

    def _on_link(sender: int | str, app_data: tuple[int | str, int | str]) -> None:
        src_tag, dst_tag = app_data
        src_port = tag_to_port.get(src_tag)
        dst_port = tag_to_port.get(dst_tag)
        if state is not None and src_port and dst_port:
            eid = state.add_edge(src_port, dst_port)
            if eid is None:
                # B4: the input port already has a producer; state.add_edge rejected
                # the link (last_log explains why) and no link must be drawn.
                if on_graph_change is not None:
                    on_graph_change()
                return
            lid = dpg.add_node_link(src_tag, dst_tag, parent=sender)
            link_to_edge_id[lid] = eid
            _LIVE_LINK_TAGS[str(eid)] = lid
            _LIVE_LINK_TO_EDGE[lid] = eid
            _safe_apply_theme(lid, get_node_link_theme, "main")
            if on_graph_change is not None:
                on_graph_change()

    def _on_delink(sender: int | str, app_data: int | str) -> None:
        eid = link_to_edge_id.pop(app_data, None)
        _LIVE_LINK_TO_EDGE.pop(app_data, None)
        if eid is not None:
            _LIVE_LINK_TAGS.pop(str(eid), None)
        _safe_delete(app_data)
        if state is not None and eid is not None:
            state.delete_edge(eid)
            if on_graph_change is not None:
                on_graph_change()

    tok = get_tokens()
    is_amber = get_active_theme() == "amber"

    # ---- viewport placement (graph space -> canvas space) -------------------
    positions = graph_layout_positions(blueprint, graph_key)
    in_pos, out_pos = graph_port_positions(blueprint, graph_key, positions)
    _sizes, content_bounds = _canvas_geometry(blueprint, graph_key, positions, in_pos, out_pos)
    viewport = Viewport(zoom, pan[0], pan[1])
    placement = CanvasPlacement(viewport, content_bounds)
    _LIVE_PLACEMENT = placement
    if view_size is None:
        view_size = (880.0, 620.0)
    view_w, view_h = float(view_size[0]), float(view_size[1])
    _LIVE_VIEW_SIZE = (view_w, view_h)
    # The canvas *is* the visible viewport: the host keeps filling its layout slot and
    # the camera only moves nodes inside it.  Sizing the container from the zoomed
    # graph (the old ``canvas_size`` write) pushed the brand bar / breadcrumb out of
    # the left panel and fed the shrunken viewport back into the next camera command.
    _LIVE_CANVAS_SIZE = (view_w, view_h)
    _safe_configure(parent_tag, width=-1, height=-1)

    # Semantic zoom: at low zoom the secondary descriptions / tech badges / tensor
    # shapes / dive buttons progressively disappear so the flow stays readable.
    detail_level = semantic_detail_level(viewport.zoom)
    show_desc = detail_level == "full"
    show_badges = detail_level != "minimal"
    show_shapes = detail_level != "minimal"
    show_actions = detail_level != "minimal"
    edge_kinds = classify_edges(nodes, edges)

    def _screen(pos: tuple[float, float]) -> list[int]:
        sx, sy = placement.place(pos)
        return [int(round(sx)), int(round(sy))]

    if graph_key != "root":
        hint = (
            "拖拽端口连线 · 把节点拖到连线上可插入 · Ctrl+Click 连线删除 / 点击连线后 Delete · 滚轮 缩放 · Ctrl+C/V 复制粘贴 · Delete 删除 · F 聚焦 · A 适配 · 双击已选节点钻入 · U 返回"
            if not is_en()
            else "Drag ports to link · drop a node on a wire to insert · Ctrl+Click a link or select it + Del to unlink · wheel zoom · Ctrl+C/V copy/paste · Del delete · F frame · A fit · double-click a selected node to dive · U up"
        )
    else:
        hint = (
            "滚轮 缩放 (以鼠标为中心) · 把节点拖到连线上可插入 · Ctrl+Click 连线删除 / 点击连线后 Delete · Ctrl+C/V 复制粘贴 · Delete 删除 · F 聚焦选中 · A 适配全图 · Home 重置视图"
            if not is_en()
            else "Wheel zooms at the cursor · drop a node on a wire to insert · Ctrl+Click a link or select it + Del to unlink · Ctrl+C/V copy/paste · Del delete · F frame · A fit all · Home reset"
        )
    dpg.add_text(hint, parent=parent_tag, color=tok["text_secondary"])

    # The built-in minimap overlays the bottom-right of the canvas and covers
    # real node ports on these compact graphs, so it is intentionally omitted.
    with _safe_node_editor(
        parent=parent_tag,
        minimap=False,
        width=-1,
        height=-1,
        callback=_on_link,
        delink_callback=_on_delink,
    ) as editor_id:
        _safe_apply_theme(editor_id, get_soft_grid_theme)

        if plain_mode:
            if graph_key == "root":
                in_label = "输入文本"
            elif graph_key.startswith("L3:"):
                in_label = "模块输入"
            else:
                in_label = "本层输入"
        else:
            in_label = "输入 (INPUT)"
        with dpg.node(label=in_label, pos=_screen(in_pos)) as in_tag:
            _LIVE_DRAWN_POS[f"__in__:{graph_key}"] = tuple(_screen(in_pos))
            _LIVE_DRAWN_PLACEMENT = _LIVE_PLACEMENT
            _LIVE_PORT_TAGS["__in__"] = in_tag
            for p in in_ports:
                shp = "" if (plain_mode or not show_shapes) else out_shape_by_port.get(f"in:{p}", "")
                p_disp = _plain_port(p, plain_mode)
                txt = '示例: "天空是"' if (plain_mode and graph_key == "root") else (f"{p_disp}  {shp}" if shp else p_disp)
                with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output) as aid:
                    dpg.add_text(txt)
                    attr_tags[f"in:{p}"] = aid
                    tag_to_port[aid] = f"in:{p}"

        n_layers_val = blueprint.global_config.n_layers
        for idx, node in enumerate(nodes):
            in_p, out_p = resolve_node_ports(node, blueprint.subgraphs)
            nx, ny = positions[node.id]

            plain = _PLAIN_NAMES.get(node.type, node.type) if not is_en() else node.type
            if node.type == "Loop":
                # Compact controller label: just LOOP ×N (the Repeat body carries the
                # layer count; the loop-back edge carries the state feedback).
                raw_times = node.params.get("times", 2)
                times = 2 if isinstance(raw_times, str) else max(1, int(raw_times or 2))
                label = f"LOOP ×{times}"
            elif node.type == "Repeat":
                spec = node_loop_spec(node.type, node.params, blueprint)
                if spec.is_loop:
                    if is_en():
                        label = f"{plain} (Loop: {spec.body_layers} blocks × {spec.times} passes)"
                    elif plain_mode:
                        label = f"{plain} (↻ {spec.times} 遍 × {spec.body_layers} 层)"
                    else:
                        label = f"{plain} (Loop x{spec.times} passes × {spec.body_layers} blocks)"
                else:
                    if is_en():
                        label = f"{plain} (x{spec.times} layers)"
                    elif plain_mode:
                        label = f"{plain} (× {spec.times} 层)"
                    else:
                        label = f"{plain} (Repeat x{spec.times} [展开堆叠])"
            else:
                if graph_key.startswith("L3:"):
                    if plain_mode and not is_en():
                        if node.id in _L3_ROLE_NAMES:
                            label = _L3_ROLE_NAMES[node.id]
                        elif node.type == "TensorWrangle":
                            label = "自定义算子 #1"
                        else:
                            label = plain
                    else:
                        label = f"{plain} ({node.id}: {node.type})" if not is_en() else f"{node.id} ({node.type})"
                else:
                    label = plain if (plain_mode or is_en()) else f"{plain} ({node.type})"

            if is_amber:
                label = f"[{idx + 1:02d}] {label}"

            wb = node.params.get("weight_binding")
            is_shared_weight = isinstance(wb, dict) and wb.get("mode", "unique") != "unique"

            with dpg.node(label=label, pos=_screen((nx, ny))) as nid_tag:
                _LIVE_DRAWN_POS[node.id] = tuple(_screen((nx, ny)))
                _LIVE_DRAWN_PLACEMENT = _LIVE_PLACEMENT
                _LIVE_NODE_TAGS[node.id] = (nid_tag, viewport.zoom)
                _LIVE_TAG_TO_NODE_ID[nid_tag] = node.id
                _safe_apply_theme(
                    nid_tag, get_node_theme, node.type, shared_weight=is_shared_weight
                )

                # Dive-in target: a Repeat opens its subgraph, a module opens L2/L3.
                # DearPyGui item click handlers are unreliable on node items, so the
                # second click is detected by the global canvas click handler instead.
                if on_jump_subgraph is not None:
                    if node.type == "Repeat":
                        sg_target = str(node.params.get("subgraph", ""))
                        if sg_target in blueprint.subgraphs:
                            _LIVE_DIVE_TARGETS[node.id] = sg_target
                    elif node.type in ("Attention", "MoE", "SwiGLU") and not graph_key.startswith("L3:"):
                        _LIVE_DIVE_TARGETS[node.id] = node.id

                if plain_mode and show_desc:
                    desc = _PLAIN_DESCS.get(node.type, "")
                    if node.type == "Loop":
                        desc = "循环控制器（state 回注循环体）"
                    elif node.type == "Repeat":
                        spec = node_loop_spec(node.type, node.params, blueprint)
                        desc = (
                            "循环体在每一遍复用（权重共享按组件设置）"
                            if spec.is_loop
                            else "静态展开堆叠（非循环）"
                        )
                    if desc:
                        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
                            dpg.add_text(desc, color=tok["text_secondary"])

                # Concise real technical summaries (data-driven from node.params & global_config)
                tech_badges: list[tuple[str, tuple[int, int, int, int]]] = []
                if node.type == "Attention":
                    raw_h = node.params.get("n_heads", blueprint.global_config.n_heads)
                    raw_kv = node.params.get("n_kv_heads", blueprint.global_config.n_kv_heads)
                    h_val = blueprint.global_config.n_heads if raw_h == "$n_heads" else raw_h
                    kv_val = blueprint.global_config.n_kv_heads if raw_kv == "$n_kv_heads" else raw_kv
                    tech_badges.append((f"HEADS {h_val}/{kv_val}", tok["accent"]))
                    if str(node.params.get("mechanism", "sdpa")) == "linear":
                        tech_badges.append(("LINEAR ATTN", (248, 182, 116, 255)))
                elif node.type == "SDPA_Core" and str(node.params.get("mechanism", "sdpa")) == "linear":
                    # The L3 view shows the atomic core: make the linear mechanism visible
                    # instead of rendering an indistinguishable "SDPA_Core" box.
                    tech_badges.append(("LINEAR ATTN", (248, 182, 116, 255)))
                if is_shared_weight and isinstance(wb, dict):
                    wb_mode = str(wb.get("mode", "unique"))
                    tech_badges.append((f"SHARED ({wb_mode})", (164, 181, 121, 255)))
                if float(node.params.get("mod_capacity", 1.0)) < 1.0:
                    cap_val = float(node.params.get("mod_capacity", 1.0))
                    tech_badges.append((f"MoD TARGET {cap_val:.2f}", tok["accent"]))
                    # The routing mode decides whether training is causal at all: label
                    # it on the node instead of leaving it to the inspector.
                    mod_mode = str(node.params.get("routing_mode", DEFAULT_MOD_ROUTING_MODE))
                    if mod_mode == DEFAULT_MOD_ROUTING_MODE:
                        tech_badges.append(("MoD CAUSAL", (164, 181, 121, 255)))
                    else:
                        tech_badges.append((f"MoD {mod_mode.upper()} (LEAK)", (255, 100, 100, 255)))
                if show_badges:
                    for b_txt, b_col in tech_badges:
                        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
                            dpg.add_text(b_txt, color=b_col)

                for p in in_p:
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input) as aid:
                        dpg.add_text(_plain_port(p, plain_mode))
                        attr_tags[f"{node.id}:{p}"] = aid
                        tag_to_port[aid] = f"{node.id}:{p}"
                for p in out_p:
                    shp = "" if (plain_mode or not show_shapes) else out_shape_by_port.get(f"{node.id}:{p}", "")
                    p_disp = _plain_port(p, plain_mode)
                    txt = p_disp + (f"  {shp}" if shp else "")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output) as aid:
                        dpg.add_text(txt, color=tok["accent"] if shp else tok["text_primary"])
                        attr_tags[f"{node.id}:{p}"] = aid
                        tag_to_port[aid] = f"{node.id}:{p}"

                if on_jump_subgraph is not None and show_actions and not graph_key.startswith("L3:"):
                    if node.type in ("Attention", "MoE", "SwiGLU"):
                        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
                            btn_dive = dpg.add_button(
                                label="查看内部 →" if plain_mode else "Level 2 →",
                                user_data=node.id,
                                callback=lambda s, a, u: on_jump_subgraph(u),
                            )
                            _safe_apply_theme(btn_dive, get_accent_button_theme)
                            with dpg.tooltip(btn_dive):
                                dpg.add_text(
                                    "双击已选中的节点也可进入内部"
                                    if plain_mode
                                    else "Double-click an already selected node to dive inside"
                                )

        if plain_mode:
            if graph_key == "root":
                out_label = "预测输出"
            elif graph_key.startswith("L3:"):
                out_label = "模块输出"
            else:
                out_label = "本层输出"
        else:
            out_label = "输出 (OUTPUT)"
        with dpg.node(label=out_label, pos=_screen(out_pos)) as out_tag:
            _LIVE_DRAWN_POS[f"__out__:{graph_key}"] = tuple(_screen(out_pos))
            _LIVE_DRAWN_PLACEMENT = _LIVE_PLACEMENT
            _LIVE_PORT_TAGS["__out__"] = out_tag
            for p in out_ports:
                txt = (
                    '预测输出（示例文本，非真实生成）: "蓝色的"'
                    if (plain_mode and graph_key == "root")
                    else _plain_port(p, plain_mode)
                )
                with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input) as aid:
                    dpg.add_text(txt)
                    attr_tags[f"out:{p}"] = aid
                    tag_to_port[aid] = f"out:{p}"

        # Re-assert every position: the node editor caches its own layout, and a rebuild
        # after a pan/zoom used to restore stale coordinates (nodes "snapping back").
        for _nid, (_tag, _z) in list(_LIVE_NODE_TAGS.items()):
            _gp = positions.get(_nid)
            if _gp is not None and _item_alive(_tag):
                _sp = _screen(_gp)
                try:
                    dpg.set_item_pos(_tag, [float(_sp[0]), float(_sp[1])])
                    _LIVE_DRAWN_POS[_nid] = (float(_sp[0]), float(_sp[1]))
                except Exception:  # noqa: BLE001
                    pass
        for _port_key, _tag in list(_LIVE_PORT_TAGS.items()):
            _target = in_pos if _port_key == "__in__" else out_pos
            if _item_alive(_tag):
                _sp = _screen(_target)
                try:
                    dpg.set_item_pos(_tag, [float(_sp[0]), float(_sp[1])])
                    _LIVE_DRAWN_POS[f"{_port_key}:{graph_key}"] = (float(_sp[0]), float(_sp[1]))
                except Exception:  # noqa: BLE001
                    pass

        for edge in edges:
            src_id = attr_tags.get(edge.source)
            dst_id = attr_tags.get(edge.target)
            if src_id is not None and dst_id is not None:
                lid = dpg.add_node_link(src_id, dst_id, parent=editor_id)
                link_to_edge_id[lid] = edge.id
                _LIVE_LINK_TAGS[str(edge.id)] = lid
                kind = edge_kinds.get(str(edge.id), "main")
                _safe_apply_theme(lid, get_node_link_theme, kind)
                _LIVE_LINK_TO_EDGE[lid] = edge.id

    _LIVE_EDITOR_ID = editor_id

    # Right-click context menu on the canvas container (node_editor itself rejects mvClickedHandler)
    ctx_tag = "canvas_context_menu"
    is_l3 = graph_key.startswith("L3:")
    # One allow-list for every level, supplied by app.py (`_node_types_for_level`), so the
    # right-click menu can no longer offer nodes that this level cannot create -- including
    # `MoD`, which is a wrapper modifier rather than an emittable node type and made
    # NodeDef validation raise.
    if allowed_node_types is not None:
        addable = [nt for nt in allowed_node_types if nt in NODE_REGISTRY]
    else:  # legacy callers: fall back to the registry categories
        addable = [
            nt for nt, spec in NODE_REGISTRY.items()
            if (is_l3 and (spec.category.startswith("L3_") or nt == "Linear"))
            or (not is_l3 and not spec.category.startswith("L3_") and nt != "MoD")
        ]

    def _ctx_anchor() -> tuple[float, float] | None:
        """Where the right-click happened (captured when the menu opened)."""
        return _LIVE_CTX_GRAPH_ANCHOR

    def _add_here(node_type: NodeType) -> None:
        dpg.configure_item(ctx_tag, show=False)
        if on_add_node is not None:
            on_add_node(node_type, _ctx_anchor())

    def _delete_link_by_id(edge_id: str) -> bool:
        """Remove one live link + its blueprint edge (right-click menu path)."""
        global _LIVE_CTX_LINK_EDGE
        lid = _LIVE_LINK_TAGS.pop(str(edge_id), None)
        if lid is not None:
            _LIVE_LINK_TO_EDGE.pop(lid, None)
            _safe_delete(lid)
        for mapped_lid, mapped_edge in list(link_to_edge_id.items()):
            if mapped_edge == edge_id:
                link_to_edge_id.pop(mapped_lid, None)
        if _LIVE_CTX_LINK_EDGE == edge_id:
            _LIVE_CTX_LINK_EDGE = None
        if state is None:
            return False
        state.delete_edge(edge_id)
        if on_graph_change is not None:
            on_graph_change()
        return True

    def _ctx_delete_link() -> None:
        global _LIVE_CTX_LINK_EDGE
        _safe_configure(ctx_tag, show=False)
        edge_id = _LIVE_CTX_LINK_EDGE
        _LIVE_CTX_LINK_EDGE = None
        if edge_id is not None:
            _delete_link_by_id(edge_id)

    # The popup is rebuilt on every render pass.  ``dpg.window`` is a context manager,
    # so nothing is created by the call itself: ``add_window`` runs inside ``__enter__``
    # and its wrapper pops the container stack in a ``finally``.  If the tag is still
    # taken (an old popup survived a level switch, DPG id reuse, a crashed frame), that
    # ``add_window`` raises "Alias already exists" and the ``finally`` pops a container
    # that was never pushed: the ``[1009] No container to pop`` escapes ``__enter__``,
    # *after* which every later ``add_*`` call has lost its parent.  Freeing the tag
    # before entering the block is therefore mandatory; a tag that cannot be freed
    # aborts only the menu (which the caller catches), never the canvas.
    def _populate_ctx_menu(parent: str) -> None:
        """Add every menu entry with an explicit parent (no DPG ``with`` containers)."""
        if on_add_node is not None:
            add_menu_tag = dpg.add_menu(
                label="添加节点" if plain_mode else "Add Node", parent=parent
            )
            if not addable:
                dpg.add_menu_item(
                    label="本层无可用节点" if plain_mode else "no node available here",
                    parent=add_menu_tag,
                    enabled=False,
                )
            for nt in addable:
                lbl = _PLAIN_NAMES.get(nt, nt) if plain_mode else nt
                dpg.add_menu_item(
                    label=lbl,
                    parent=add_menu_tag,
                    user_data=nt,
                    callback=lambda s, a, u: _add_here(u),
                )
        if on_delete_selected is not None:
            dpg.add_menu_item(
                label="删除选中节点 (Delete)" if plain_mode else "Delete Selected (Del)",
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_delete_selected()),
            )
        # Link deletion: enabled when `_open_ctx` found a link under the cursor or
        # selected.  The callback targets that snapshotted edge (the mouse is over the
        # menu by the time it is clicked, so hover state must not be re-read then).
        dpg.add_menu_item(
            tag="canvas_ctx_delete_link",
            label=(
                "删除连线 (Delete / Ctrl+Click)" if plain_mode
                else "Delete link (Del / Ctrl+Click)"
            ),
            parent=parent,
            enabled=False,
            callback=lambda: _ctx_delete_link(),
        )
        if any(cb is not None for cb in (on_copy, on_paste, on_paste_shared, on_duplicate, on_select_all)):
            dpg.add_separator(parent=parent)
        if on_copy is not None:
            dpg.add_menu_item(
                label=t("edit.copy_nodes"),
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_copy()),
            )
        if on_paste is not None:
            dpg.add_menu_item(
                label=t("edit.paste_nodes"),
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_paste()),
            )
        if on_paste_shared is not None:
            dpg.add_menu_item(
                label=t("edit.paste_shared"),
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_paste_shared()),
            )
        if on_duplicate is not None:
            dpg.add_menu_item(
                label=t("edit.duplicate_nodes"),
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_duplicate()),
            )
        if on_select_all is not None:
            dpg.add_menu_item(
                label=t("edit.select_all"),
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_select_all()),
            )
        dpg.add_separator(parent=parent)
        if on_fit_all is not None:
            dpg.add_menu_item(
                label="适配全图 (Fit All)" if plain_mode else "Fit All",
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_fit_all()),
            )
        if on_frame_selected is not None:
            dpg.add_menu_item(
                label="聚焦选中 (Frame Selected)" if plain_mode else "Frame Selected",
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_frame_selected()),
            )
        if on_reset_view is not None:
            dpg.add_menu_item(
                label="重置视图 (Reset View)" if plain_mode else "Reset View",
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_reset_view()),
            )
        if on_undo is not None or on_redo is not None:
            dpg.add_separator(parent=parent)
        if on_undo is not None:
            dpg.add_menu_item(
                label="撤销" if plain_mode else "Undo",
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_undo()),
            )
        if on_redo is not None:
            dpg.add_menu_item(
                label="重做" if plain_mode else "Redo",
                parent=parent,
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_redo()),
            )

    def _build_ctx_menu() -> None:
        """(Re)create the right-click popup with explicit ``parent=`` adds.

        No DPG ``with`` block is used here: a failed add inside one would silently pop
        the enclosing container (the old ``[1009] No container to pop`` failure).  A tag
        that survived the previous frame is deleted first; if it cannot be freed, the
        menu is skipped rather than risking an alias collision.
        """
        if _item_alive(ctx_tag):
            try:
                dpg.delete_item(ctx_tag)
            except Exception:  # noqa: BLE001 - a stale menu must never break the canvas
                pass
        # An alias whose item is already gone passes does_item_exist but still
        # makes add_window raise "Alias already exists".
        free_dangling_ui_tag(ctx_tag)
        if _item_alive(ctx_tag) or _alias_taken(ctx_tag):
            raise RuntimeError(
                f"stale context-menu tag {ctx_tag!r} could not be deleted; "
                "skipping the menu instead of corrupting the container stack"
            )
        _reset_container_stack()
        dpg.add_window(
            tag=ctx_tag, popup=True, show=False, no_title_bar=True,
            no_resize=True, autosize=False, width=260,
        )
        _populate_ctx_menu(ctx_tag)

    try:
        _build_ctx_menu()
    except Exception as exc:  # noqa: BLE001 - degraded but alive beats a crash
        _reset_container_stack()
        _log_ctx_menu_failure(exc)

    from weasellm.ui.theme import get_compact_panel_theme

    _safe_apply_theme(ctx_tag, get_compact_panel_theme)

    def _open_ctx() -> None:
        global _LIVE_CTX_GRAPH_ANCHOR, _LIVE_CTX_LINK_EDGE
        # Guard against a stale registry firing after the canvas was replaced by a
        # diagram view (L0 overview / L2): `clear_live_canvas` sets the editor to None.
        if get_canvas_editor_id() is None:
            return
        # Right-click inside the floating Tab palette belongs to the palette (it must
        # not open the graph menu underneath it).
        if _cursor_over_tab_palette():
            return
        pos = dpg.get_mouse_pos(local=False)
        # Remember the graph-space right-click point: by the time a menu item is
        # clicked the cursor sits over the popup, not over the original spot.
        _LIVE_CTX_GRAPH_ANCHOR = cursor_graph_position()
        target_edge = _hovered_link_edge_id()
        if target_edge is None and _LIVE_CTX_GRAPH_ANCHOR is not None:
            # DPG's link hover state is not reliable on every backend; the drawn wire
            # is also approximated by the same segment geometry used for drop-on-wire.
            hits = edges_near_point(
                blueprint, graph_key, _LIVE_CTX_GRAPH_ANCHOR, radius=WIRE_DROP_RADIUS
            )
            if hits:
                target_edge = hits[0][1]
        if target_edge is None:
            selected = get_selected_link_edge_ids()
            if selected:
                target_edge = selected[0]
        _LIVE_CTX_LINK_EDGE = target_edge
        try:
            if dpg.does_item_exist("canvas_ctx_delete_link"):
                dpg.configure_item(
                    "canvas_ctx_delete_link", enabled=target_edge is not None
                )
        except Exception:  # noqa: BLE001 - menu may be mid-rebuild
            pass
        if pos and pos[0] < 920 and _item_alive(ctx_tag):
            _safe_configure(ctx_tag, show=True, pos=[int(pos[0]), int(pos[1])])

    ctx_hr = "canvas_ctx_handler_reg"
    _safe_delete(ctx_hr)
    free_dangling_ui_tag(ctx_hr)
    if not _alias_taken(ctx_hr):
        try:
            # Explicit parent (not ``with dpg.handler_registry``) so an add failure
            # cannot pop an enclosing container off DPG's container stack.
            dpg.add_handler_registry(tag=ctx_hr)
            dpg.add_mouse_click_handler(
                button=dpg.mvMouseButton_Right,
                callback=lambda: _open_ctx(),
                parent=ctx_hr,
            )
        except Exception:  # noqa: BLE001 - a missing right-click handler is degraded, not fatal
            _reset_container_stack()
            _safe_delete(ctx_hr)


def get_canvas_editor_id() -> int | str | None:
    """Tag of the live node editor, or ``None`` when the canvas is a drawlist view.

    Exposed for ``app._mouse_over_canvas``: a child window's ``is_item_hovered`` state
    does not become true when a *child* (the node editor, a node, a drawlist) is under
    the cursor, so the hover guard must inspect the widgets that actually receive input.
    """
    return _LIVE_EDITOR_ID


def _edge_id_for_link(link_id) -> str | None:
    """Map a live DPG node-link id (int or str) back to its blueprint edge id."""
    try:
        direct = _LIVE_LINK_TO_EDGE.get(link_id)
    except TypeError:  # unhashable surprise from a DPG version
        direct = None
    if direct is not None:
        return direct
    for candidate in (str(link_id),):
        found = _LIVE_LINK_TO_EDGE.get(candidate)
        if found is not None:
            return found
    try:
        found = _LIVE_LINK_TO_EDGE.get(int(link_id))
        if found is not None:
            return found
    except (TypeError, ValueError):
        pass
    # Fallback for tests/older callers that only populated `_LIVE_LINK_TAGS`.
    for edge_id, live_link in list(_LIVE_LINK_TAGS.items()):
        if live_link == link_id or str(live_link) == str(link_id):
            return edge_id
    return None


def get_selected_link_edge_ids() -> list[str]:
    """Blueprint edge ids for the node-editor links currently selected (Delete key).

    DPG 2.3.1 exposes ``get_selected_links(editor)`` but no setter; its return value has
    varied between a flat list and a list of one-element lists, so both shapes are
    accepted.  Links that were not created by the live canvas are ignored.
    """
    editor = _LIVE_EDITOR_ID
    if editor is None:
        return []
    try:
        raw = dpg.get_selected_links(editor) or []
    except Exception:  # noqa: BLE001 - stale editor id after a view switch
        return []
    link_ids: list[object] = []
    for entry in raw:
        if isinstance(entry, (list, tuple)):
            link_ids.extend(entry)
        else:
            link_ids.append(entry)
    out: list[str] = []
    for link_id in link_ids:
        edge_id = _edge_id_for_link(link_id)
        if edge_id is not None and edge_id not in out:
            out.append(edge_id)
    return out


def _cursor_over_tab_palette() -> bool:
    """True when the floating Tab palette is open and the cursor is inside its rect."""
    try:
        if not dpg.does_item_exist("tab_search_popup"):
            return False
        cfg = dpg.get_item_configuration("tab_search_popup")
        if not cfg.get("show"):
            return False
        pos = dpg.get_item_pos("tab_search_popup")
        mouse = dpg.get_mouse_pos(local=False)
        if not pos or not mouse:
            return False
        width = float(cfg.get("width") or 300.0)
        height = float(cfg.get("height") or 420.0)
        return (
            float(pos[0]) <= float(mouse[0]) <= float(pos[0]) + width
            and float(pos[1]) <= float(mouse[1]) <= float(pos[1]) + height
        )
    except Exception:  # noqa: BLE001 - stale/absent palette never blocks the menu
        return False


def _hovered_link_edge_id() -> str | None:
    """Edge id of the live link under the cursor, if DPG reports hover reliably."""
    for link_id, edge_id in list(_LIVE_LINK_TO_EDGE.items()):
        try:
            if dpg.does_item_exist(link_id) and dpg.is_item_hovered(link_id):
                return edge_id
        except Exception:  # noqa: BLE001 - stale link item
            continue
    return None


def hit_test_node(window_pos: tuple[float, float]) -> str | None:
    """Node id under a window-space point, using the live node rectangles."""
    x, y = float(window_pos[0]), float(window_pos[1])
    for node_id, (tag, _zoom) in list(_LIVE_NODE_TAGS.items()):
        if not dpg.does_item_exist(tag):
            continue
        try:
            state = dpg.get_item_state(tag)
        except Exception:  # noqa: BLE001 - layout not ready yet
            continue
        rmin = state.get("rect_min") if isinstance(state, dict) else None
        rsize = state.get("rect_size") if isinstance(state, dict) else None
        if not rmin or not rsize:
            continue
        if rmin[0] <= x <= rmin[0] + rsize[0] and rmin[1] <= y <= rmin[1] + rsize[1]:
            return node_id
    return None


def handle_canvas_click(window_pos: tuple[float, float]) -> bool:
    """Dive in only on a *second* click on an already-selected node.

    The first click is a plain selection (the node editor paints the ``#FFD166``
    L3-active outline); a second click on that same selected node opens its
    subgraph/module.  Returns ``True`` when a dive was triggered.
    """
    if _LIVE_JUMP is None:
        return False
    node_id = hit_test_node(window_pos)
    if node_id is None:
        _CLICK_STATE["node_id"] = None
        _CLICK_STATE["time"] = 0.0
        return False
    now = time.monotonic()
    previous = _CLICK_STATE.get("node_id")
    elapsed = now - float(_CLICK_STATE.get("time", 0.0))
    _CLICK_STATE["node_id"] = node_id
    _CLICK_STATE["time"] = now
    if previous != node_id or elapsed > DIVE_DOUBLE_CLICK_WINDOW:
        return False  # first click: select + highlight only
    if node_id not in set(get_selected_node_ids()):
        return False  # not the currently selected node
    target = _LIVE_DIVE_TARGETS.get(node_id)
    if target is None:
        return False
    _CLICK_STATE["node_id"] = None  # consume so a triple click cannot dive twice
    _LIVE_JUMP(target)
    return True


def reset_click_state() -> None:
    """Forget the last node click (called when the graph/level changes)."""
    _CLICK_STATE["node_id"] = None
    _CLICK_STATE["time"] = 0.0


def capture_live_sizes() -> None:
    """Record the widget sizes of the canvas that is about to be rebuilt.

    ``render_node_canvas`` captures them itself, but the L3 host tears the whole
    canvas container down *before* rebuilding (it recreates ``l3_editor_wrap``), so it
    has to capture first: otherwise the L3 node rectangles stay unmeasured and Frame
    Selected centres an estimate instead of the real nodes.
    """
    _capture_live_sizes()


__all__ = [
    "NODE_GRID",
    "SEMANTIC_FULL_DETAIL_ZOOM",
    "SEMANTIC_MINIMAL_DETAIL_ZOOM",
    "WIRE_DROP_RADIUS",
    "semantic_detail_level",
    "render_node_canvas",
    "sync_node_positions",
    "capture_live_sizes",
    "get_selected_node_ids",
    "set_logical_selection",
    "clear_logical_selection",
    "clear_native_selection",
    "get_logical_selection",
    "get_canvas_viewport",
    "get_canvas_size",
    "get_canvas_placement",
    "get_canvas_origin",
    "get_canvas_editor_id",
    "get_selected_link_edge_ids",
    "get_canvas_content_bounds",
    "get_canvas_selection_bounds",
    "graph_layout_positions",
    "graph_port_positions",
    "graph_nodes_and_edges",
    "get_live_graph_key",
    "node_graph_rects",
    "wire_segments",
    "edges_near_point",
    "take_last_dragged_node_ids",
    "cursor_canvas_point",
    "cursor_graph_position",
    "canvas_center_graph_position",
    "creation_offset",
    "creation_position",
    "snap_scalar",
    "snap_to_grid",
    "hit_test_node",
    "handle_canvas_click",
    "reset_click_state",
    "clear_live_canvas",
]
