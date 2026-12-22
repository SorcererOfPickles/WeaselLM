"""Graph / viewport / window space decomposition for the WeaselLM canvas.

Three coordinate spaces are kept strictly separate:

``graph space``
    The author's node coordinates stored in ``ArchBlueprint`` (``NodeDef.position``).
    Zooming and panning never write back into it; only an explicit node drag does.
``viewport space``
    Canvas-local pixels: ``screen = padding + (graph + pan) * zoom``.  ``pan`` is
    expressed in graph units so the same offset survives any zoom level, which is
    what makes "zoom around the mouse" exact.
``window space``
    Viewport-space pixels plus whatever the hosting child window scrolls by.

Everything in this module is DearPyGui-free on purpose so the viewport maths can be
unit-tested head-, window- and GPU-lessly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

#: Interactive (wheel / +/- buttons) zoom limits.
#:
#: ``MIN_ZOOM`` is the library-wide fallback used by :func:`clamp_zoom` / the raw
#: :class:`Viewport`; the UI applies the stricter view-specific floors below so a
#: drawing can never collapse into a tiny sliver while the generic maths stays
#: backwards-compatible for callers that rely on the old range.
MIN_ZOOM = 0.1
MAX_ZOOM = 2.0
ZOOM_STEP = 1.1
CANVAS_PADDING = 24.0

#: Interactive floors per view.  The drawlist diagram view (L0 overview / L2 module)
#: shares the library's absolute 10 % floor so a long chain (13 columns at 1:1) can be
#: wheel-zoomed out to fit on any monitor.  The node editor keeps a saner 35 % floor
#: for ordinary editing; Fit All may still go down to ``MIN_ZOOM`` for a huge graph.
NODE_EDITOR_MIN_ZOOM = 0.35
DIAGRAM_MIN_ZOOM = 0.10

#: Interactive ceiling for the node editor: identical to the absolute-camera ceiling so
#: a wheel zoom and Frame Selected agree on the hard ``[0.35, 4.0]`` range.
NODE_EDITOR_MAX_ZOOM = 4.0

#: Absolute-camera limits for Frame Selected / Fit All / Reset View.
#:
#: Those commands must produce a camera that depends only on the graph-space bounds
#: and the viewport size.  Their clamp is deliberately wide so a tiny selection may be
#: framed at 400%, while a huge graph (e.g. a 13-node chain) is fit down to the
#: library's absolute 10% floor instead of being clipped or shrunk to a collapsing
#: sliver.  When the fit would need less than the floor the camera stays at the floor
#: *and centres* the bounds, so the view is not left as a huge empty canvas.
CAMERA_MIN_ZOOM = 0.10
CAMERA_MAX_ZOOM = 4.0
#: A :class:`Viewport` stores the union of both ranges so an absolute camera survives
#: construction while the wheel keeps its conservative limits.
VIEW_MIN_ZOOM = min(MIN_ZOOM, CAMERA_MIN_ZOOM)
VIEW_MAX_ZOOM = max(MAX_ZOOM, CAMERA_MAX_ZOOM)

#: How much of the drawing must stay inside the visible canvas after a pan/zoom.
#:
#: A camera that moves the whole graph off-screen looks exactly like the "the drawing
#: disappeared" bug, so the interactive pan/zoom keeps at least this many pixels of the
#: content box on screen (a pure function of the graph bounds and the viewport size, so
#: clamping an absolute camera twice is still bit-identical).
PAN_KEEP_VISIBLE = 80.0

# Labels, Repeat containers and cross-layer/parameter channels all live outside the
# plain node rectangle; Fit All has to include them or the drawing gets cropped.
LABEL_STRIP_H = 18.0
CONTAINER_MARGIN = 12.0
ROUTING_CHANNEL_W = 42.0
DEFAULT_NODE_W = 188.0
DEFAULT_NODE_H = 92.0
REPEAT_NODE_W = 232.0
REPEAT_NODE_H = 118.0

#: Edges whose source/target are further apart than this reserve a lateral channel.
SKIP_EDGE_MIN_GAP = 1
#: Target node types that are fed by cross-layer residuals in the macro graphs.
SKIP_TARGET_TYPES = ("Add", "MTP")


def clamp_zoom(zoom: float, min_zoom: float = MIN_ZOOM, max_zoom: float = MAX_ZOOM) -> float:
    """Clamp a zoom factor into the supported range (never returns a bad value)."""
    try:
        value = float(zoom)
    except (TypeError, ValueError):
        return 1.0
    if value != value or value <= 0.0:  # NaN / non-positive
        return 1.0
    return max(min_zoom, min(max_zoom, value))


def _finite(value) -> bool:
    """True for a real, finite number (``None``/NaN/inf are rejected)."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def clamp_camera_zoom(
    zoom: float,
    min_zoom: float = CAMERA_MIN_ZOOM,
    max_zoom: float = CAMERA_MAX_ZOOM,
) -> float:
    """Clamp an *absolute camera* zoom into ``[CAMERA_MIN_ZOOM, CAMERA_MAX_ZOOM]``.

    Uses the same NaN/non-positive fallback as :func:`clamp_zoom` so a broken camera
    input can never poison the pan maths.
    """
    try:
        value = float(zoom)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 0.0:
        return 1.0
    try:
        low = float(min_zoom)
        high = float(max_zoom)
    except (TypeError, ValueError):
        low, high = CAMERA_MIN_ZOOM, CAMERA_MAX_ZOOM
    if not math.isfinite(low) or low <= 0.0:
        low = CAMERA_MIN_ZOOM
    if not math.isfinite(high) or high <= 0.0:
        high = CAMERA_MAX_ZOOM
    if high < low:
        low, high = high, low
    return max(low, min(high, value))


def clamp_viewport_zoom(zoom: float) -> float:
    """Clamp a stored viewport zoom into the union of the interactive/camera ranges."""
    try:
        value = float(zoom)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(value) or value <= 0.0:
        return 1.0
    return max(VIEW_MIN_ZOOM, min(VIEW_MAX_ZOOM, value))


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle in graph space (``w``/``h`` are non-negative)."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if self.w < 0.0 or self.h < 0.0:
            raise ValueError("Rect width/height must be non-negative")

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    def union(self, other: "Rect") -> "Rect":
        x0 = min(self.x, other.x)
        y0 = min(self.y, other.y)
        x1 = max(self.right, other.right)
        y1 = max(self.bottom, other.bottom)
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def expand(self, dx: float, dy: float | None = None) -> "Rect":
        dy = dx if dy is None else dy
        return Rect(self.x - dx, self.y - dy, self.w + 2.0 * dx, self.h + 2.0 * dy)

    def translated(self, dx: float, dy: float) -> "Rect":
        return Rect(self.x + dx, self.y + dy, self.w, self.h)

    def contains_point(self, point: Sequence[float]) -> bool:
        return self.x <= point[0] <= self.right and self.y <= point[1] <= self.bottom


@dataclass(frozen=True)
class Bounds:
    """Inclusive graph-space bounding box."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def width(self) -> float:
        return max(0.0, self.max_x - self.min_x)

    @property
    def height(self) -> float:
        return max(0.0, self.max_y - self.min_y)

    @property
    def cx(self) -> float:
        return (self.min_x + self.max_x) / 2.0

    @property
    def cy(self) -> float:
        return (self.min_y + self.max_y) / 2.0

    @property
    def rect(self) -> Rect:
        return Rect(self.min_x, self.min_y, self.width, self.height)

    def union(self, other: "Bounds | Rect") -> "Bounds":
        if isinstance(other, Rect):
            other = Bounds(other.x, other.y, other.right, other.bottom)
        return Bounds(
            min(self.min_x, other.min_x),
            min(self.min_y, other.min_y),
            max(self.max_x, other.max_x),
            max(self.max_y, other.max_y),
        )

    def expanded(self, dx: float, dy: float | None = None) -> "Bounds":
        dy = dx if dy is None else dy
        return Bounds(self.min_x - dx, self.min_y - dy, self.max_x + dx, self.max_y + dy)

    def contains_rect(self, rect: Rect, eps: float = 1e-6) -> bool:
        return (
            rect.x >= self.min_x - eps
            and rect.y >= self.min_y - eps
            and rect.right <= self.max_x + eps
            and rect.bottom <= self.max_y + eps
        )


def bounds_from_rects(rects: Iterable[Rect]) -> Bounds | None:
    """Union of rectangles, or ``None`` when nothing was supplied."""
    bounds: Bounds | None = None
    for rect in rects:
        piece = Bounds(rect.x, rect.y, rect.right, rect.bottom)
        bounds = piece if bounds is None else bounds.union(piece)
    return bounds


@dataclass(frozen=True)
class Viewport:
    """Pure pan/zoom state: ``screen = (graph + pan) * zoom`` (plus canvas padding)."""

    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "zoom", clamp_viewport_zoom(self.zoom))
        object.__setattr__(self, "pan_x", float(self.pan_x))
        object.__setattr__(self, "pan_y", float(self.pan_y))

    # -- space conversion -------------------------------------------------
    def graph_to_screen(self, pos: Sequence[float]) -> tuple[float, float]:
        return ((self.pan_x + float(pos[0])) * self.zoom, (self.pan_y + float(pos[1])) * self.zoom)

    def screen_to_graph(self, point: Sequence[float]) -> tuple[float, float]:
        return (float(point[0]) / self.zoom - self.pan_x, float(point[1]) / self.zoom - self.pan_y)

    # -- mutations (return new frozen instances) --------------------------
    def with_zoom(self, zoom: float) -> "Viewport":
        return Viewport(zoom, self.pan_x, self.pan_y)

    def zoomed_at(self, anchor: Sequence[float], new_zoom: float) -> "Viewport":
        """Change zoom while keeping the graph point under ``anchor`` fixed on screen.

        The clamp is the *stored* viewport range (the union of the interactive and the
        absolute-camera limits): callers that own a stricter per-view range (the node
        editor's 35%..400% wheel range, the diagram's 10% wheel floor) pass an already
        clamped value.
        """
        zoom = clamp_viewport_zoom(new_zoom)
        gx, gy = self.screen_to_graph(anchor)
        return Viewport(zoom, float(anchor[0]) / zoom - gx, float(anchor[1]) / zoom - gy)

    def zoom_by(self, factor: float, anchor: Sequence[float]) -> "Viewport":
        return self.zoomed_at(anchor, self.zoom * float(factor))

    def panned_by(self, dx: float, dy: float) -> "Viewport":
        """Pan by a *screen-space* drag delta (content follows the cursor)."""
        return Viewport(self.zoom, self.pan_x + float(dx) / self.zoom, self.pan_y + float(dy) / self.zoom)

    def panned_to(self, pan_x: float, pan_y: float) -> "Viewport":
        return Viewport(self.zoom, pan_x, pan_y)

    def centered_on(self, graph_point: Sequence[float], view_w: float, view_h: float, padding: float = CANVAS_PADDING) -> "Viewport":
        pan_x = (float(view_w) / 2.0 - padding) / self.zoom - float(graph_point[0])
        pan_y = (float(view_h) / 2.0 - padding) / self.zoom - float(graph_point[1])
        return Viewport(self.zoom, pan_x, pan_y)

    def fit(
        self,
        bounds: Bounds,
        view_w: float,
        view_h: float,
        padding: float = CANVAS_PADDING,
        min_zoom: float = MIN_ZOOM,
        max_zoom: float = MAX_ZOOM,
    ) -> "Viewport":
        """Zoom+pan so ``bounds`` is centred and fully visible in a ``view_w`` x ``view_h`` area."""
        width = max(bounds.width, 1.0)
        height = max(bounds.height, 1.0)
        avail_w = max(1.0, float(view_w) - 2.0 * padding)
        avail_h = max(1.0, float(view_h) - 2.0 * padding)
        zoom = clamp_zoom(min(avail_w / width, avail_h / height), min_zoom, max_zoom)
        pan_x = (float(view_w) / 2.0) / zoom - padding / zoom - bounds.cx
        pan_y = (float(view_h) / 2.0) / zoom - padding / zoom - bounds.cy
        return Viewport(zoom, pan_x, pan_y)


def camera_for_bounds(
    bounds: "Bounds | None",
    view_w: float,
    view_h: float,
    padding: float = CANVAS_PADDING,
    min_zoom: float = CAMERA_MIN_ZOOM,
    max_zoom: float = CAMERA_MAX_ZOOM,
) -> Viewport:
    """Absolute camera that frames ``bounds`` inside a ``view_w`` x ``view_h`` area.

    This is the only camera entry point used by Frame Selected / Fit All / Reset
    View.  It reads **nothing** but the graph-space bounds and the viewport size:
    the current zoom/pan and any rendered drawlist are deliberately ignored, so

    * calling it twice with the same arguments returns a bit-identical camera
      (``F``/``A`` can be pressed any number of times without drift), and
    * a re-rendered canvas (``_refit_drawlist`` shifting ``origin_x``/``origin_y``)
      can never feed a shrinking zoom back into the next command.

    ``None`` selection, non-finite/zero-size bounds and an unmeasured viewport all
    degrade to the neutral 1:1 camera instead of producing a NaN pan.
    """
    if bounds is None or not (
        _finite(bounds.min_x) and _finite(bounds.min_y) and _finite(bounds.max_x) and _finite(bounds.max_y)
    ):
        return Viewport()  # empty selection / broken geometry
    if not _finite(view_w) or not _finite(view_h):
        return Viewport()  # window not measured yet
    width_v = float(view_w)
    height_v = float(view_h)
    if width_v < 2.0 or height_v < 2.0:
        return Viewport()

    pad = float(padding) if _finite(padding) else CANVAS_PADDING
    pad = max(0.0, pad)
    if pad * 2.0 >= min(width_v, height_v):
        # A padding larger than the window would invert the available area.
        pad = max(0.0, min(width_v, height_v) / 4.0)

    # Zero-width/height bounds (a single node collapsed to a point) are still framed.
    width = max(bounds.width, 1.0)
    height = max(bounds.height, 1.0)
    avail_w = max(1.0, width_v - 2.0 * pad)
    avail_h = max(1.0, height_v - 2.0 * pad)
    zoom = clamp_camera_zoom(min(avail_w / width, avail_h / height), min_zoom, max_zoom)
    if not math.isfinite(zoom) or zoom <= 0.0:
        return Viewport()

    pan_x = (width_v / 2.0) / zoom - pad / zoom - bounds.cx
    pan_y = (height_v / 2.0) / zoom - pad / zoom - bounds.cy
    if not math.isfinite(pan_x) or not math.isfinite(pan_y):
        return Viewport()
    return Viewport(zoom, pan_x, pan_y)


def clamp_pan_to_bounds(
    viewport: Viewport,
    bounds: "Bounds | Rect | None",
    view_w: float,
    view_h: float,
    padding: float = CANVAS_PADDING,
    keep_px: float = PAN_KEEP_VISIBLE,
) -> Viewport:
    """Clamp ``viewport.pan`` so at least ``keep_px`` of ``bounds`` stays visible.

    Only pan is clamped (the zoom is left alone): the constraint is applied to the
    same ``screen = padding + (graph + pan) * zoom`` transform the canvas uses, so a
    drawing can never be moved entirely off-screen.  The allowed interval is derived
    from the graph-space bounds and the viewport size only, which keeps the operation
    idempotent - clamping an already clamped camera returns it bit-identically.
    """
    if bounds is None:
        return viewport
    if isinstance(bounds, Rect):
        min_x, min_y, max_x, max_y = bounds.x, bounds.y, bounds.right, bounds.bottom
    else:
        min_x, min_y, max_x, max_y = bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y
    if not all(_finite(value) for value in (min_x, min_y, max_x, max_y, view_w, view_h)):
        return viewport
    width_v = float(view_w)
    height_v = float(view_h)
    zoom = float(viewport.zoom)
    if width_v < 2.0 or height_v < 2.0 or not math.isfinite(zoom) or zoom <= 0.0:
        return viewport
    pad = float(padding) if _finite(padding) else CANVAS_PADDING
    pad = max(0.0, pad)
    # At most half the padded viewport may be reserved on either side, otherwise the
    # two constraints below would cross and there would be no valid pan at all.
    limit = max(0.0, min(width_v, height_v) / 2.0 - pad)
    keep = float(keep_px) if _finite(keep_px) else PAN_KEEP_VISIBLE
    keep = min(max(1.0, keep), limit)
    if keep <= 0.0:
        return viewport

    low_x = (keep - pad) / zoom - max_x
    high_x = (width_v - keep - pad) / zoom - min_x
    low_y = (keep - pad) / zoom - max_y
    high_y = (height_v - keep - pad) / zoom - min_y
    pan_x = min(max(float(viewport.pan_x), low_x), high_x)
    pan_y = min(max(float(viewport.pan_y), low_y), high_y)
    if pan_x == viewport.pan_x and pan_y == viewport.pan_y:
        return viewport  # already inside: keep the very same object/value
    return Viewport(zoom, pan_x, pan_y)


@dataclass(frozen=True)
class CanvasPlacement:
    """Maps graph space onto the node-editor canvas for one rendered graph.

    ``canvas = padding + (graph + pan) * zoom``.  The node editor fills its layout
    slot and the placement only moves nodes inside it: a zoomed-in drawing extends
    past the right/bottom edge and is brought back with the pan (never by resizing
    the surrounding panels, which was the viewport bug).  Panning is free: content
    pushed out of view can be panned back (nothing is ever destroyed).
    """

    viewport: Viewport
    content: Bounds
    padding: float = CANVAS_PADDING

    @property
    def translate(self) -> tuple[float, float]:
        """Kept for callers that reason about the canvas origin (always fixed)."""
        return 0.0, 0.0

    @property
    def origin(self) -> tuple[float, float]:
        """Canvas-space position of graph point ``(0, 0)`` at ``pan == 0``."""
        return self.padding, self.padding

    def place(self, pos: Sequence[float]) -> tuple[float, float]:
        z = self.viewport.zoom
        return (
            self.padding + (float(pos[0]) + self.viewport.pan_x) * z,
            self.padding + (float(pos[1]) + self.viewport.pan_y) * z,
        )

    def unplace(self, point: Sequence[float]) -> tuple[float, float]:
        z = self.viewport.zoom
        return (
            (float(point[0]) - self.padding) / z - self.viewport.pan_x,
            (float(point[1]) - self.padding) / z - self.viewport.pan_y,
        )

    def zoom_at_canvas_point(self, canvas_anchor: Sequence[float], new_zoom: float) -> "CanvasPlacement":
        """Zoom while keeping the graph point under a *canvas-space* cursor fixed."""
        viewport_anchor = (float(canvas_anchor[0]) - self.padding, float(canvas_anchor[1]) - self.padding)
        return CanvasPlacement(self.viewport.zoomed_at(viewport_anchor, new_zoom), self.content, self.padding)

    def canvas_size(self, view_w: float, view_h: float) -> tuple[float, float]:
        z = self.viewport.zoom
        right = self.padding + (self.content.max_x + self.viewport.pan_x) * z + self.padding
        bottom = self.padding + (self.content.max_y + self.viewport.pan_y) * z + self.padding
        return (max(float(view_w), right), max(float(view_h), bottom))


# ---------------------------------------------------------------------------
# Graph content geometry (nodes, Repeat containers, lateral channels, labels)
# ---------------------------------------------------------------------------
def _graph_nodes(blueprint, graph_key: str | None):
    if blueprint is None or not isinstance(graph_key, str) or not graph_key:
        return [], []
    if graph_key == "root":
        return blueprint.graph.nodes, blueprint.graph.edges
    try:
        if graph_key.startswith("L3:"):
            sg = blueprint.l3_graphs.get(graph_key[3:])
        else:
            sg = blueprint.subgraphs.get(graph_key)
    except (AttributeError, TypeError, KeyError):
        return [], []
    if sg is None:
        return [], []
    return sg.nodes, sg.edges


def estimate_node_size(node) -> tuple[float, float]:
    """Fallback node size in graph units, used before DearPyGui reports a real rect."""
    node_type = str(getattr(node, "type", ""))
    if node_type in ("Repeat", "Loop"):
        return REPEAT_NODE_W, REPEAT_NODE_H
    label = str(getattr(node, "id", ""))
    width = DEFAULT_NODE_W + min(60.0, max(0.0, (len(label) - 8) * 4.0))
    return width, DEFAULT_NODE_H


def node_rects(
    blueprint,
    graph_key: str = "root",
    node_sizes: Mapping[str, Sequence[float]] | None = None,
    node_positions: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Rect]:
    """Graph-space rectangle per node of ``graph_key``."""
    nodes, _edges = _graph_nodes(blueprint, graph_key)
    sizes = node_sizes or {}
    positions = node_positions or {}
    rects: dict[str, Rect] = {}
    for node in nodes:
        size = sizes.get(node.id) or estimate_node_size(node)
        width = max(1.0, float(size[0]))
        height = max(1.0, float(size[1]))
        pos = positions.get(node.id) or getattr(node, "position", (0.0, 0.0))
        rects[node.id] = Rect(float(pos[0]), float(pos[1]), width, height)
    return rects


def repeat_container_rect(rect: Rect) -> Rect:
    """Repeat containers reserve room for the loop-back arrow and the bypass channel."""
    pad = CONTAINER_MARGIN
    return Rect(rect.x - pad, rect.y - pad, rect.w + 2.0 * pad + ROUTING_CHANNEL_W, rect.h + 2.0 * pad)


def label_rect(rect: Rect) -> Rect:
    """Caption/annotation band that sits above a node title."""
    width = max(rect.w, 120.0)
    return Rect(rect.x - 2.0, rect.y - LABEL_STRIP_H, width, LABEL_STRIP_H)


def lateral_channel_rects(
    blueprint,
    graph_key: str,
    rects: Mapping[str, Rect],
    edges: Sequence | None = None,
) -> list[Rect]:
    """Reserved channels for cross-layer residual / parameter-binding wires."""
    if edges is None:
        _nodes, edges = _graph_nodes(blueprint, graph_key)
    order = {nid: idx for idx, nid in enumerate(rects.keys())}
    node_types = {}
    for node in _graph_nodes(blueprint, graph_key)[0]:
        node_types[node.id] = str(getattr(node, "type", ""))
    channels: list[Rect] = []
    seen: set[tuple[str, str]] = set()
    for edge in edges or []:
        src_id = str(edge.source).split(":", 1)[0]
        dst_id = str(edge.target).split(":", 1)[0]
        if src_id not in rects or dst_id not in rects or src_id == dst_id:
            continue
        gap = abs(order.get(dst_id, 0) - order.get(src_id, 0))
        if gap <= SKIP_EDGE_MIN_GAP and node_types.get(dst_id, "") not in SKIP_TARGET_TYPES:
            continue
        key = (src_id, dst_id)
        if key in seen:
            continue
        seen.add(key)
        src = rects[src_id]
        dst = rects[dst_id]
        top = min(src.cy, dst.cy)
        height = max(24.0, abs(src.cy - dst.cy))
        x = max(src.right, dst.right) + 6.0
        channels.append(Rect(x, top, ROUTING_CHANNEL_W, height))
    return channels


def graph_content_rects(
    blueprint,
    graph_key: str = "root",
    node_sizes: Mapping[str, Sequence[float]] | None = None,
    node_positions: Mapping[str, Sequence[float]] | None = None,
    extra_rects: Iterable[Rect] = (),
) -> list[Rect]:
    """Every rectangle Fit All must cover: nodes, labels, containers and channels."""
    rects = node_rects(blueprint, graph_key, node_sizes=node_sizes, node_positions=node_positions)
    content: list[Rect] = []
    for node in _graph_nodes(blueprint, graph_key)[0]:
        rect = rects[node.id]
        content.append(rect)
        content.append(label_rect(rect))
        if str(getattr(node, "type", "")) in ("Repeat", "Loop"):
            content.append(repeat_container_rect(rect))
    content.extend(lateral_channel_rects(blueprint, graph_key, rects))
    content.extend(extra_rects)
    return content


def graph_content_bounds(
    blueprint,
    graph_key: str = "root",
    node_sizes: Mapping[str, Sequence[float]] | None = None,
    node_positions: Mapping[str, Sequence[float]] | None = None,
    extra_rects: Iterable[Rect] = (),
) -> Bounds | None:
    return bounds_from_rects(
        graph_content_rects(
            blueprint,
            graph_key,
            node_sizes=node_sizes,
            node_positions=node_positions,
            extra_rects=extra_rects,
        )
    )


def selection_bounds(
    blueprint,
    graph_key: str,
    node_ids: Iterable[str],
    node_sizes: Mapping[str, Sequence[float]] | None = None,
    node_positions: Mapping[str, Sequence[float]] | None = None,
) -> Bounds | None:
    """Bounding box of just the selected nodes (containers included), or ``None``."""
    wanted = set(node_ids)
    rects = node_rects(blueprint, graph_key, node_sizes=node_sizes, node_positions=node_positions)
    content: list[Rect] = []
    for node in _graph_nodes(blueprint, graph_key)[0]:
        if node.id not in wanted or node.id not in rects:
            continue
        rect = rects[node.id]
        content.append(rect)
        content.append(label_rect(rect))
        if str(getattr(node, "type", "")) in ("Repeat", "Loop"):
            content.append(repeat_container_rect(rect))
    return bounds_from_rects(content)


# ---------------------------------------------------------------------------
# Wheel dispatch (Maya-style: the wheel always zooms over the canvas)
# ---------------------------------------------------------------------------
def wheel_should_zoom(*, ctrl_down: bool, wheel_zoom_mode: bool, over_canvas: bool) -> bool:
    """The wheel zooms whenever the cursor is over the canvas.

    Maya-style unified viewport keys: a plain wheel zooms at the cursor and
    ``Ctrl+Wheel`` is kept as an alias (``ctrl_down``/``wheel_zoom_mode`` are accepted
    for backward compatibility but no longer gate the zoom).  Outside the canvas the
    wheel is left alone so panels keep scrolling normally.
    """
    return bool(over_canvas)


def handle_wheel(
    viewport: Viewport,
    *,
    delta: float,
    ctrl_down: bool,
    wheel_zoom_mode: bool,
    over_canvas: bool,
    anchor: Sequence[float],
) -> Viewport:
    """Return the viewport after a wheel event (unchanged when the cursor is elsewhere)."""
    if not wheel_should_zoom(ctrl_down=ctrl_down, wheel_zoom_mode=wheel_zoom_mode, over_canvas=over_canvas):
        return viewport
    factor = ZOOM_STEP if float(delta) > 0 else 1.0 / ZOOM_STEP
    return viewport.zoom_by(factor, anchor)
