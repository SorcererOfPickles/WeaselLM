"""Single-tower centered vertical architecture diagram with expandable layer cross-section.

Drawlists are sized from the *measured* content box of what was actually drawn (see
:class:`_DrawListMeasurer`), so a wide expanded-loop layout is never cropped on the
left and a tall module diagram is never cropped at the bottom.  Every DearPyGui item
mutation goes through a ``does_item_exist`` + ``try/except`` guard because clicking a
breadcrumb rebuilds the diagram while old drawlist ids may still be referenced.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Iterable

import dearpygui.dearpygui as dpg

from weasellm.compiler.loop_semantics import node_loop_spec, repeat_spec
from weasellm.compiler.weight_binding import WeightBindingPlan, resolve_weight_bindings
from weasellm.registry.capabilities import (
    ATTN_MODE_LABELS_ZH,
    MASK_TYPE_LABELS_ZH,
    MECHANISM_LABELS_ZH,
    ROPE_MODE_LABELS_ZH,
    apply_linear_mechanism_constraints,
    hidden_values,
    selectable_values,
)
from weasellm.registry.nodes import derive_model_semantics
from weasellm.schema import GlobalConfig, NodeDef, SymbolicDim, TensorShape
from weasellm.ui.i18n import is_en, t
from weasellm.ui.state import AppState
from weasellm.ui.theme import (
    get_accent_button_theme,
    get_active_theme,
    get_tokens,
)
from weasellm.ui.viewport import Bounds, Rect, bounds_from_rects

#: Content bounds of the last drawn tower (zoom=1 units) so the app can Fit All it.
_LAST_DIAGRAM_BOUNDS: Bounds | None = None
#: Content bounds of the last drawn L2 module diagram (zoom=1 units).
_LAST_MODULE_BOUNDS: Bounds | None = None
#: Canvas/origin/content box of the most recent diagram draw (inspection + tests).
_LAST_DRAWLIST_GEOMETRY: "DrawListGeometry | None" = None
#: Tag of the drawlist that is actually on screen (the last pass of a refit rebuild).
_LAST_DRAWLIST_TAG: int | str | None = None
#: The click callback bound to the on-screen drawlist (used by tests / input guards).
_LAST_CLICK_CALLBACK: Callable[..., None] | None = None

#: Padding kept around a drawlist's measured content box (px).
DRAWLIST_PADDING = 12.0

#: Container size used when DearPyGui cannot report the host child window yet.
DRAWLIST_FALLBACK_CONTAINER_W = 1100.0
DRAWLIST_FALLBACK_CONTAINER_H = 620.0

#: #FFD166: the same "active" outline the node editor paints for selected nodes.
SELECTED_BORDER: tuple[int, int, int, int] = (255, 209, 102, 255)

#: Monotonic counter for globally unique DearPyGui tags (drawlists, handler registries).
_TAG_SEQ = itertools.count(1)


def _head_node_ids(blueprint) -> frozenset[str]:
    """Output-projection node ids, resolved through canonical roles (never names).

    The renderer draws an extra wire / tensor pill after the output head.  Asking the
    semantics layer keeps that behaviour for a renamed head (``lm_head`` -> ``zz2``);
    a blueprint the semantics layer cannot resolve falls back to the structural
    ``Linear`` test used below.
    """
    try:
        return frozenset(derive_model_semantics(blueprint).head)
    except Exception:  # noqa: BLE001 - unresolved/partial blueprint: stay renderable
        return frozenset()


def _embedding_node_id(blueprint) -> str:
    """Node id of the output embedding, resolved through canonical roles (never names)."""
    try:
        semantics = derive_model_semantics(blueprint)
        if semantics.embedding:
            return semantics.embedding[0]
    except Exception:  # noqa: BLE001 - unresolved/partial blueprint: stay renderable
        pass
    return next((node.id for node in blueprint.graph.nodes if node.type == "TokenEmbedding"), "")


def _unique_tag(prefix: str) -> str:
    """A fresh, globally unique tag (duplicate/stale ids are a real DearPyGui crash)."""
    return f"{prefix}_{next(_TAG_SEQ)}"


def _new_drawlist_tag(prefix: str) -> str:
    """Allocate a drawlist tag and remember it as the one that is on screen."""
    global _LAST_DRAWLIST_TAG
    tag = _unique_tag(prefix)
    _LAST_DRAWLIST_TAG = tag
    return tag


def get_last_drawlist_tag() -> int | str | None:
    """Tag of the drawlist currently on screen, or ``None`` before the first draw.

    ``app._mouse_over_canvas`` needs it because the hosting child window does not
    report "hovered" while the cursor is over its drawlist child.
    """
    return _LAST_DRAWLIST_TAG


def get_last_diagram_click_handler() -> Callable[..., None] | None:
    """The click callback bound to the on-screen drawlist (``None`` before the first draw).

    Tests route a click through *the same handler DearPyGui invokes* instead of calling
    :func:`handle_diagram_click` directly, so a broken handler binding is caught.
    """
    return _LAST_CLICK_CALLBACK


def _item_alive(tag) -> bool:
    """``dpg.does_item_exist`` that also tolerates a destroyed context."""
    if tag is None:
        return False
    try:
        return bool(dpg.does_item_exist(tag))
    except Exception:  # noqa: BLE001 - item registry not ready / context destroyed
        return False


def _safe_delete(tag) -> None:
    """Delete an item only when it still exists (never raises)."""
    if not _item_alive(tag):
        return
    try:
        dpg.delete_item(tag)
    except Exception:  # noqa: BLE001 - already gone
        pass


def _safe_bind_theme(item_tag, theme) -> bool:
    """Bind a theme only when the target still exists (stale ids raise in DPG)."""
    if theme is None or not _item_alive(item_tag):
        return False
    try:
        dpg.bind_item_theme(item_tag, theme)
    except Exception:  # noqa: BLE001 - item vanished between the check and the bind
        return False
    return True


def _clear_children(parent_tag) -> None:
    """Drop the previous drawing without ever touching a destroyed parent."""
    if not _item_alive(parent_tag):
        return
    try:
        dpg.delete_item(parent_tag, children_only=True)
    except Exception:  # noqa: BLE001 - parent disappeared mid-rebuild
        pass


def _safe_bind_click(drawlist_tag, callback, *, user_data=None, prefix: str = "diagram_click_handler") -> str | None:
    """Create a uniquely tagged item-handler registry and bind it defensively.

    DearPyGui raises ``[1005] Item not found`` when a drawlist is rebuilt while an old
    id is still referenced (clicking a breadcrumb rebuilds the diagram), so the target
    is re-checked before and after registry creation and every failure is swallowed
    instead of taking the whole UI refresh down.
    """
    if not _item_alive(drawlist_tag):
        return None
    handler_tag = _unique_tag(prefix)
    try:
        with dpg.item_handler_registry(tag=handler_tag):
            dpg.add_item_clicked_handler(callback=callback, user_data=user_data)
    except Exception:  # noqa: BLE001 - registry creation failed
        _safe_delete(handler_tag)
        return None
    if not _item_alive(drawlist_tag):
        _safe_delete(handler_tag)
        return None
    try:
        dpg.bind_item_handler_registry(drawlist_tag, handler_tag)
    except Exception:  # noqa: BLE001 - the drawlist disappeared mid-rebuild
        _safe_delete(handler_tag)
        return None
    return handler_tag


@dataclass(frozen=True)
class DrawListGeometry:
    """Canvas size, drawing origin and measured content box of one diagram draw."""

    kind: str
    canvas_w: float
    canvas_h: float
    origin_x: float
    origin_y: float
    content_min_x: float
    content_min_y: float
    content_max_x: float
    content_max_y: float
    #: Size of the hosting scroll container; the canvas is at least this wide so the
    #: L0 overview fills the viewport instead of hugging its content on the left.
    container_w: float = 0.0
    container_h: float = 0.0

    @property
    def content_width(self) -> float:
        return max(0.0, self.content_max_x - self.content_min_x)

    @property
    def content_height(self) -> float:
        return max(0.0, self.content_max_y - self.content_min_y)

    @property
    def content_center_x(self) -> float:
        """X of the drawn content's centre in drawlist coordinates."""
        return (self.content_min_x + self.content_max_x) / 2.0 + self.origin_x

    def content_is_visible(self) -> bool:
        """True when every drawn primitive sits inside the drawlist after the shift."""
        return (
            self.content_min_x + self.origin_x >= -0.5
            and self.content_min_y + self.origin_y >= -0.5
            and self.content_max_x + self.origin_x <= self.canvas_w + 0.5
            and self.content_max_y + self.origin_y <= self.canvas_h + 0.5
        )


@dataclass(frozen=True)
class _DiagramClickTarget:
    """Hit boxes and callbacks of the most recently drawn diagram (click routing).

    ``hit_rects`` entries are ``(x1, y1, x2, y2, selection_key, payload)`` in
    drawlist-local coordinates.  ``selection_key`` is ``None`` for immediate actions
    (the MTP / MoD toggle chips), which keep their single-click behaviour.
    """

    kind: str
    state: AppState
    hit_rects: tuple[tuple[float, float, float, float, str | None, object], ...]
    dive: Callable[[object], None] | None
    selection_changed: Callable[[], None] | None


#: Click routing context of the most recent drawlist draw (used by the click handler
#: and by tests / screenshot scripts through :func:`handle_diagram_click`).
_LAST_CLICK_TARGET: _DiagramClickTarget | None = None


def get_last_drawlist_geometry() -> DrawListGeometry | None:
    """Geometry of the most recent diagram draw (used by tests and screenshots)."""
    return _LAST_DRAWLIST_GEOMETRY


def get_last_module_bounds() -> Bounds | None:
    """Content bounds of the most recently rendered L2 module diagram."""
    return _LAST_MODULE_BOUNDS


def get_last_diagram_hit_rects() -> tuple[tuple[float, float, float, float, str | None], ...]:
    """Hit boxes ``(x1, y1, x2, y2, selection_key)`` of the current diagram.

    Exposed for tests and screenshot scripts so a click can be routed exactly the way
    DearPyGui routes a real one (see :func:`handle_diagram_click`).
    """
    target = _LAST_CLICK_TARGET
    if target is None:
        return ()
    return tuple((x1, y1, x2, y2, key) for x1, y1, x2, y2, key, _payload in target.hit_rects)


def handle_diagram_click(local_x: float, local_y: float) -> bool:
    """Route one click in drawlist-local coordinates; returns True when it dived.

    Dive-in needs a *double* click everywhere: the first click on a box only selects
    it (``state.diagram_selected`` + ``#FFD166`` highlight) and a second click on that
    same box dives.  Clicking empty space clears the selection.  Toggle chips keep
    their single-click behaviour because they are switches, not navigation targets.
    """
    target = _LAST_CLICK_TARGET
    if target is None:
        return False
    x, y = float(local_x), float(local_y)
    hit: tuple[str | None, object] | None = None
    for x1, y1, x2, y2, key, payload in target.hit_rects:
        if x1 <= x <= x2 and y1 <= y <= y2:
            hit = (key, payload)
            break
    if hit is None:
        # Empty space: deselect (never raises when there is nothing selected).
        if target.state.diagram_selected is not None:
            target.state.diagram_selected = None
            if target.selection_changed is not None:
                target.selection_changed()
        return False
    key, payload = hit
    if key is None:
        # Immediate action (toggle chip): a single activation, as before.
        if target.dive is not None:
            target.dive(payload)
            return True
        return False
    if target.state.diagram_selected == key:
        # Second click on the already selected box: dive in.
        target.state.diagram_selected = None
        if target.dive is not None:
            target.dive(payload)
            return True
        if target.selection_changed is not None:
            target.selection_changed()
        return False
    # First click: select + highlight only (no navigation).
    target.state.diagram_selected = key
    if target.selection_changed is not None:
        target.selection_changed()
    return False


def _register_click_target(
    kind: str,
    state: AppState,
    hit_rects: Iterable[tuple[float, float, float, float, str | None, object]],
    dive: Callable[[object], None] | None,
    selection_changed: Callable[[], None] | None,
) -> None:
    """Publish the hit boxes of the pass that is actually on screen."""
    global _LAST_CLICK_TARGET
    _LAST_CLICK_TARGET = _DiagramClickTarget(
        kind=kind,
        state=state,
        hit_rects=tuple(hit_rects),
        dive=dive,
        selection_changed=selection_changed,
    )


def _bind_diagram_click(drawlist_tag, prefix: str) -> None:
    """Bind a click handler that forwards drawlist-local coordinates to the router."""

    def _on_click(sender: int | str, app_data: int) -> None:
        try:
            if not _item_alive(drawlist_tag):
                return  # rebuilt (e.g. breadcrumb jump) since this handler was bound
            mpos = dpg.get_mouse_pos(local=False)
            rmin = dpg.get_item_rect_min(drawlist_tag)
        except Exception:  # noqa: BLE001 - layout not ready / item destroyed
            return
        if not mpos or not rmin:
            return
        handle_diagram_click(float(mpos[0]) - float(rmin[0]), float(mpos[1]) - float(rmin[1]))

    if _safe_bind_click(drawlist_tag, _on_click, prefix=prefix) is not None:
        global _LAST_CLICK_CALLBACK
        _LAST_CLICK_CALLBACK = _on_click


def _container_size(parent_tag) -> tuple[float, float]:
    """Best-effort size of the scrolling host, never raising and never zero.

    A drawlist must at least fill the visible panel: a child window that is 1200 px
    wide must get a 1200 px canvas even when its drawing only needs 400 px.  Layout
    is not ready on the very first frame, so a sensible fallback is returned instead.
    """
    for tag in (parent_tag, "canvas_container"):
        if tag is None:
            continue
        try:
            size = dpg.get_item_rect_size(tag)
            width = float(size[0])
            height = float(size[1])
        except Exception:  # noqa: BLE001 - item gone / layout not ready
            continue
        if width > 1.0 and height > 1.0:
            return width, height
    return DRAWLIST_FALLBACK_CONTAINER_W, DRAWLIST_FALLBACK_CONTAINER_H


def _selected_border(tok: dict) -> tuple[int, int, int, int]:
    """The ``#FFD166`` active outline shared with the node editor."""
    return tok.get("border_l3_active", SELECTED_BORDER)


def _brighten(fill: tuple[int, int, int, int] | None, amount: int = 26) -> tuple[int, int, int, int]:
    """Slightly brighter version of a box fill, used for the selected state."""
    try:
        r, g, b = int(fill[0]), int(fill[1]), int(fill[2])
        a = int(fill[3]) if len(fill) > 3 else 255
    except (TypeError, ValueError, IndexError):
        return fill if fill is not None else (0, 0, 0, 0)
    return (min(255, r + amount), min(255, g + amount), min(255, b + amount), a)


class _DrawListMeasurer:
    """Tracks the real bounding box of everything drawn into the active drawlist.

    Every ``_draw_*`` helper below records the geometry it is about to emit before
    handing it to DearPyGui, so a diagram can measure its true content box and then
    re-render once into a canvas that covers it (plus padding).  ``origin`` shifts all
    emitted coordinates, which is what lets content that was drawn at negative x/y
    (an expanded loop wider than the canvas, a left-side memory bridge, ...) be moved
    fully inside the new canvas instead of being clipped.
    """

    def __init__(self) -> None:
        self.origin: tuple[float, float] = (0.0, 0.0)
        self.plan: tuple[float, float, float, float] | None = None
        self.retrying = False
        self.min_x = 0.0
        self.min_y = 0.0
        self.max_x = 0.0
        self.max_y = 0.0
        self.count = 0

    def reset(self, origin: tuple[float, float] = (0.0, 0.0)) -> None:
        self.origin = (float(origin[0]), float(origin[1]))
        self.min_x = math.inf
        self.min_y = math.inf
        self.max_x = -math.inf
        self.max_y = -math.inf
        self.count = 0

    @property
    def empty(self) -> bool:
        return self.count == 0

    def add_point(self, x: float, y: float) -> None:
        self.add_box(x, y, x, y)

    def add_box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        x0, x1 = (x0, x1) if x0 <= x1 else (x1, x0)
        y0, y1 = (y0, y1) if y0 <= y1 else (y1, y0)
        self.min_x = min(self.min_x, float(x0))
        self.min_y = min(self.min_y, float(y0))
        self.max_x = max(self.max_x, float(x1))
        self.max_y = max(self.max_y, float(y1))
        self.count += 1


_DRAW = _DrawListMeasurer()
_DRAW.reset()


def _shift(point):
    """Apply the current drawing origin to a ``(x, y)`` point."""
    if point is None or len(point) < 2:
        return point
    return (float(point[0]) + _DRAW.origin[0], float(point[1]) + _DRAW.origin[1])


def _text_extent(text: str, size: float) -> tuple[float, float]:
    """Approximate rendered text box: CJK glyphs are ~1 em wide, Latin ~0.58 em."""
    lines = str(text).split("\n")
    wide = max(
        (sum(1.0 if ord(ch) > 127 else 0.58 for ch in line) for line in lines),
        default=0.0,
    )
    return wide * float(size), float(size) * 1.25 * max(1, len(lines))


def _draw_rectangle(pmin, pmax, *args, **kwargs) -> None:
    _DRAW.add_box(pmin[0], pmin[1], pmax[0], pmax[1])
    dpg.draw_rectangle(_shift(pmin), _shift(pmax), *args, **kwargs)


def _draw_text(pos, text, *args, **kwargs) -> None:
    try:
        size = float(kwargs.get("size", 13))
    except (TypeError, ValueError):
        size = 13.0
    width, height = _text_extent(text, size)
    _DRAW.add_box(pos[0], pos[1], pos[0] + width, pos[1] + height)
    dpg.draw_text(_shift(pos), text, *args, **kwargs)


def _draw_line(p1, p2, *args, **kwargs) -> None:
    _DRAW.add_box(p1[0], p1[1], p2[0], p2[1])
    dpg.draw_line(_shift(p1), _shift(p2), *args, **kwargs)


def _draw_arrow(p1, p2, *args, **kwargs) -> None:
    _DRAW.add_box(p1[0], p1[1], p2[0], p2[1])
    dpg.draw_arrow(_shift(p1), _shift(p2), *args, **kwargs)


def _draw_polygon(points: Iterable, *args, **kwargs) -> None:
    pts = list(points)
    for point in pts:
        _DRAW.add_point(point[0], point[1])
    dpg.draw_polygon([_shift(point) for point in pts], *args, **kwargs)


def _drawlist_plan(layout_w: float, layout_h: float) -> tuple[float, float, float, float]:
    """``(canvas_w, canvas_h, origin_x, origin_y)`` for the drawlist being built.

    The first pass uses the layout size with a zero origin; the optional re-render
    pass receives the measured content box from :func:`_refit_drawlist`.
    """
    if _DRAW.plan is not None:
        return _DRAW.plan
    return float(layout_w), float(layout_h), 0.0, 0.0


def _record_drawlist_geometry(
    kind: str,
    canvas_w: float,
    canvas_h: float,
    origin: tuple[float, float],
    *,
    container_w: float = 0.0,
    container_h: float = 0.0,
) -> None:
    """Publish the geometry of the pass that is actually on screen."""
    global _LAST_DRAWLIST_GEOMETRY
    if _DRAW.empty:
        return
    _LAST_DRAWLIST_GEOMETRY = DrawListGeometry(
        kind=kind,
        canvas_w=float(canvas_w),
        canvas_h=float(canvas_h),
        origin_x=float(origin[0]),
        origin_y=float(origin[1]),
        content_min_x=float(_DRAW.min_x),
        content_min_y=float(_DRAW.min_y),
        content_max_x=float(_DRAW.max_x),
        content_max_y=float(_DRAW.max_y),
        container_w=float(container_w),
        container_h=float(container_h),
    )


def _refit_drawlist(
    rerender: Callable[[], None],
    *,
    layout_w: float,
    layout_h: float,
    kind: str = "diagram",
    container_w: float | None = None,
    container_h: float | None = None,
    min_height: float | None = None,
) -> None:
    """Re-render once into a canvas that fills the host and centres the drawing.

    The canvas is always at least as wide/tall as the scroll container so the L0
    overview fills the viewport instead of hugging its content on the left, and the
    measured content is centred horizontally inside it (``origin_x``).  When the
    content genuinely exceeds the window the canvas grows with it, which keeps the
    horizontal scrollbar working instead of cropping the drawing.  A drawing emitted
    at negative coordinates (an expanded loop, a memory bridge, a long CJK caption)
    is moved inside the padded area by the same origin shift.

    ``min_height`` lets an inline drawer (the L2 module flow cards, which sit above
    the parameter widgets in a scrolling page) keep a compact height instead of
    stretching to the whole panel height.
    """
    if _DRAW.empty:
        return
    view_w = (
        float(container_w)
        if container_w is not None and float(container_w) > 1.0
        else DRAWLIST_FALLBACK_CONTAINER_W
    )
    view_h = (
        float(container_h)
        if container_h is not None and float(container_h) > 1.0
        else DRAWLIST_FALLBACK_CONTAINER_H
    )
    height_floor = float(min_height) if min_height is not None and float(min_height) > 1.0 else view_h
    plan = _DRAW.plan
    if plan is not None:
        # This pass already used a sizing plan (it is the re-render): record and stop.
        _record_drawlist_geometry(
            kind, plan[0], plan[1], (plan[2], plan[3]), container_w=view_w, container_h=view_h
        )
        if _DRAW.retrying:
            _DRAW.retrying = False
            _DRAW.plan = None
        return

    pad = DRAWLIST_PADDING
    content_w = max(0.0, _DRAW.max_x - _DRAW.min_x)
    content_h = max(0.0, _DRAW.max_y - _DRAW.min_y)
    # Fill the viewport; grow beyond it only when the drawing legitimately needs it.
    canvas_w = float(max(math.ceil(content_w + 2 * pad), math.ceil(view_w)))
    canvas_h = float(max(math.ceil(content_h + 2 * pad), math.ceil(height_floor)))
    # Centre the content horizontally in the padded area; a drawing wider than the
    # canvas simply starts at the padding and the container scrollbar takes over.
    origin_x = pad + max(0.0, (canvas_w - 2 * pad - content_w) / 2.0) - _DRAW.min_x
    # Centre vertically too when the drawing is shorter than the canvas (the L0 fit
    # camera frames the layout model, so a width-limited fit leaves spare height;
    # without this the drawing would hug the top edge and look off-centre).
    origin_y = pad + max(0.0, (canvas_h - 2 * pad - content_h) / 2.0) - _DRAW.min_y
    plan = (canvas_w, canvas_h, origin_x, origin_y)
    _DRAW.plan = plan
    _DRAW.retrying = True
    try:
        rerender()
    finally:
        _DRAW.retrying = False
        _DRAW.plan = None
    _record_drawlist_geometry(
        kind, plan[0], plan[1], (plan[2], plan[3]), container_w=view_w, container_h=view_h
    )


#: Exact technical wording for FFN-only MoD (never "skips the whole block").
MOD_COMMENT_ZH = (
    "MoD：部分 token 跳过 FFN 计算，Attention 保持完整执行；"
    "整体 FLOPs 降幅取决于 FFN 占比与实际激活率。"
)
MOD_COMMENT_EN = (
    "MoD: some tokens skip the FFN only - attention still runs in full; "
    "the overall FLOPs saving depends on the FFN share and the measured activation rate."
)


def get_last_diagram_bounds() -> Bounds | None:
    """Layout bounds of the most recently rendered L0 tower (used by Fit All)."""
    return _LAST_DIAGRAM_BOUNDS

_AMBER_HEX = (245, 184, 46, 255)   # #F5B82E
_SAGE_HEX = (164, 181, 121, 255)   # #A4B579
_AMBER_FILL = (46, 38, 20, 255)
_SAGE_FILL = (32, 38, 24, 255)
_CONTAINER_FILL = (18, 21, 14, 255)
_PILL_FILL = (20, 23, 15, 240)

#: Labels are presentation strings from the registry module; the callbacks below still
#: write the bare values (``_*_FROM_ZH`` maps a label back to a registry value).
_ATTN_MODE_TO_ZH = ATTN_MODE_LABELS_ZH
_ATTN_MODE_FROM_ZH = {v: k for k, v in _ATTN_MODE_TO_ZH.items()}

_MASK_TYPE_TO_ZH = MASK_TYPE_LABELS_ZH
_MASK_TYPE_FROM_ZH = {v: k for k, v in _MASK_TYPE_TO_ZH.items()}

_MECHANISM_TO_ZH = MECHANISM_LABELS_ZH
_MECHANISM_FROM_ZH = {v: k for k, v in _MECHANISM_TO_ZH.items()}


def _mechanism_choices() -> list[str]:
    """Attention mechanisms the editor may offer (capability registry decides)."""
    return list(selectable_values("Attention", "mechanism")) or ["sdpa"]


def _mask_type_choices() -> list[str]:
    """Mask values the editor may offer: the capability registry decides, not this file.

    The legacy linear mask used to be listed here although no codegen implementation
    existed; selecting it silently produced a non-causal full attention.  It is now
    excluded (``NOT_IMPLEMENTED``) and the reason is rendered under the picker.
    """
    choices = [v for v in selectable_values("Attention", "mask_type") if v in _MASK_TYPE_TO_ZH]
    return choices or ["causal"]


def _mask_type_hidden_note() -> str:
    rows = hidden_values("Attention", "mask_type")
    if not rows:
        return ""
    return "；".join(
        f"{row.value} 不可选（{row.status.value}）：{row.reason}" for row in rows
    )

# The L2 editor has historically displayed ``self`` as the token ``standard``; keep that
# presentation key while the stored value stays the registry's ``self``/``none``.
_ROPE_MODE_TO_ZH = {
    "standard": ROPE_MODE_LABELS_ZH["self"],
    "none": ROPE_MODE_LABELS_ZH["none"],
}
_ROPE_MODE_FROM_ZH = {v: k for k, v in _ROPE_MODE_TO_ZH.items()}


def _render_explainer_card(parent_tag: int | str, title: str, lines: list[str]) -> None:
    tok = get_tokens()
    dpg.add_spacer(height=10, parent=parent_tag)
    with dpg.child_window(parent=parent_tag, height=130, border=True):
        dpg.add_text(title, color=tok["accent"])
        dpg.add_spacer(height=4)
        for line in lines:
            dpg.add_text(line, wrap=840, color=tok["text_secondary"])


def _draw_centered_box(
    x: int,
    y: int,
    w: int,
    h: int,
    text: str,
    fill: tuple[int, int, int, int],
    border: tuple[int, int, int, int],
    font_size: int,
    thickness: int = 1,
) -> None:
    tok = get_tokens()
    rnd = 0 if get_active_theme() == "amber" else 5
    txt_col = tok["text_primary"] if get_active_theme() == "amber" else (245, 248, 255, 255)
    _draw_rectangle((x, y), (x + w, y + h), fill=fill, color=border, rounding=rnd, thickness=thickness)
    tx = x + max(8, (w - len(text) * int(font_size * 0.55)) // 2)
    ty = y + max(2, (h - font_size) // 2 - 1)
    _draw_text((tx, ty), text, size=font_size, color=txt_col)


def _parent_extent(parent_tag: int | str, fallback: tuple[int, int] = (878, 500)) -> tuple[int, int]:
    """Best-effort size of the host child window (0 on the very first frame)."""
    try:
        w, h = dpg.get_item_rect_size(parent_tag)
    except Exception:  # noqa: BLE001 - layout not ready yet
        w = h = 0
    if not w or w < 400:
        w = fallback[0]
    if not h or h < 260:
        h = fallback[1]
    return int(w), int(h)


def _draw_dashed_line(
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int, int],
    thickness: float = 1.5,
    dash: float = 6.0,
    gap: float = 4.0,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        _draw_line(
            (x1 + ux * pos, y1 + uy * pos),
            (x1 + ux * end, y1 + uy * end),
            color=color,
            thickness=thickness,
        )
        pos += dash + gap


def _draw_dashed_rect(
    x: int,
    y: int,
    w: int,
    h: int,
    fill: tuple[int, int, int, int],
    border: tuple[int, int, int, int],
    thickness: float = 1.5,
    dash: float = 7.0,
    gap: float = 4.0,
) -> None:
    _draw_rectangle((x, y), (x + w, y + h), fill=fill, color=(0, 0, 0, 0), rounding=0, thickness=0)
    _draw_dashed_line((x, y), (x + w, y), border, thickness=thickness, dash=dash, gap=gap)
    _draw_dashed_line((x + w, y), (x + w, y + h), border, thickness=thickness, dash=dash, gap=gap)
    _draw_dashed_line((x + w, y + h), (x, y + h), border, thickness=thickness, dash=dash, gap=gap)
    _draw_dashed_line((x, y + h), (x, y), border, thickness=thickness, dash=dash, gap=gap)


def _draw_trapezoid(
    x: int,
    y: int,
    w: int,
    h: int,
    direction: str,
    fill: tuple[int, int, int, int],
    border: tuple[int, int, int, int],
    text: str,
    font_size: int,
    top_w: int | None = None,
    bot_w: int | None = None,
) -> None:
    tok = get_tokens()
    txt_col = tok["text_primary"] if get_active_theme() == "amber" else (245, 248, 255, 255)
    cx = x + w // 2
    if top_w is not None and bot_w is not None:
        pts = [
            (cx - top_w // 2, y),
            (cx + top_w // 2, y),
            (cx + bot_w // 2, y + h),
            (cx - bot_w // 2, y + h),
            (cx - top_w // 2, y),
        ]
    else:
        inset = max(12, int(w * 0.11))
        if direction == "down":
            pts = [(x, y), (x + w, y), (x + w - inset, y + h), (x + inset, y + h), (x, y)]
        else:
            pts = [(x + inset, y), (x + w - inset, y), (x + w, y + h), (x, y + h), (x + inset, y)]
    _draw_polygon(pts, fill=fill, color=border, thickness=1.5)
    tx = cx - (len(text) * int(font_size * 0.55)) // 2
    ty = y + max(2, (h - font_size) // 2 - 1)
    _draw_text((tx, ty), text, size=font_size, color=txt_col)


def _draw_diamond(
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    fill: tuple[int, int, int, int],
    border: tuple[int, int, int, int],
    text: str,
    font_size: int,
) -> None:
    tok = get_tokens()
    txt_col = tok["text_primary"] if get_active_theme() == "amber" else (245, 248, 255, 255)
    pts = [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy), (cx, cy - ry)]
    _draw_polygon(pts, fill=fill, color=border, thickness=1.5)
    tx = cx - (len(text) * int(font_size * 0.55)) // 2
    ty = cy - font_size // 2 - 1
    _draw_text((tx, ty), text, size=font_size, color=txt_col)


def _format_wire_shape(shape: TensorShape | None, gc: GlobalConfig) -> str:
    if not shape:
        return ""
    parts: list[str] = []
    for dim in shape:
        if isinstance(dim, SymbolicDim):
            raw = dim.format_expr()
        else:
            raw = str(dim)
        s = raw.replace(" ", "").replace("//", "/")
        if s == "d_model" or s == str(gc.d_model):
            s = "D"
        elif s == "vocab_size" or s == str(gc.vocab_size):
            s = "V"
        elif s == str(gc.max_seq_len):
            s = "S"
        elif gc.max_seq_len > 0 and s.isdigit():
            val = int(s)
            if val > 0 and gc.max_seq_len % val == 0 and (gc.max_seq_len // val) in (2, 4, 8, 16, 32, 64):
                s = f"S/{gc.max_seq_len // val}"
        parts.append(s)
    return "[" + ", ".join(parts) + "]"


def _draw_shape_pill(
    x: int,
    y: int,
    text: str,
    font_size: int,
) -> None:
    if not text:
        return
    tok = get_tokens()
    pw = max(54, int(len(text) * font_size * 0.58) + 12)
    ph = font_size + 6
    _draw_rectangle(
        (x, y - ph // 2),
        (x + pw, y + ph // 2),
        fill=_PILL_FILL if get_active_theme() == "amber" else (30, 38, 54, 230),
        color=tok["border"],
        rounding=0 if get_active_theme() == "amber" else 4,
        thickness=1,
    )
    _draw_text((x + 6, y - font_size // 2 - 1), text, size=font_size, color=tok["text_secondary"])


def _needs_topological_flow(state: AppState, wb_plan: WeightBindingPlan) -> bool:
    """Data-driven check: use topological flow when root graph has structural/routing/sharing features."""
    bp = state.blueprint
    expand_loops = bool(getattr(state, "expand_loops", False))
    for n in bp.graph.nodes:
        if n.type in ("Chunk", "Unchunk"):
            return True
        if n.type in ("Repeat", "Loop"):
            if expand_loops:
                return True
            if node_loop_spec(n.type, n.params, bp).is_loop:
                return True
            if float(n.params.get("mod_capacity", 1.0)) < 1.0:
                return True
            sg_id = str(n.params.get("subgraph", ""))
            sg = bp.subgraphs.get(sg_id)
            if sg is not None:
                for sub_n in sg.nodes:
                    bt = wb_plan.get(sg_id, sub_n.id)
                    if bt is not None and bt.mode in ("repeat_shared", "group_shared", "explicit"):
                        return True
    return False


def _seq_width_scale(seq_div: int) -> float:
    """Hourglass width scale for sequence compression: S=1.0x, S/4=0.74x, S/16=0.52x."""
    if seq_div <= 1:
        return 1.0
    if seq_div <= 4:
        return 0.74
    if seq_div <= 16:
        return 0.52
    return 0.42


# ---------------------------------------------------------------------------
# Layout model -> absolute camera bounds (never derived from the drawlist)
# ---------------------------------------------------------------------------
def _display_layers(n_layers: int, selected: int) -> list[int | None]:
    """Layer rows the L0 tower draws (max 8 compact rows plus an ellipsis row)."""
    if n_layers <= 8:
        return list(range(1, n_layers + 1))
    head = [1, 2, 3]
    tail = [n_layers - 1, n_layers]
    mid = [selected] if selected not in head and selected not in tail else []
    return [*head, None, *mid, *tail]


def _repeat_times(node: NodeDef, blueprint) -> int:
    gc = blueprint.global_config
    raw_t = node.params.get("times", gc.n_layers)
    return max(1, gc.n_layers if raw_t == "$n_layers" else int(raw_t))


def _container_spec(node: NodeDef, blueprint):
    return node_loop_spec(node.type, node.params, blueprint)


def _loop_diamond_label(node: NodeDef, blueprint) -> str:
    """Compact Loop-controller label: just ``LOOP ×N`` (no body/passes/sharing text)."""
    times = max(1, int(node_loop_spec("Loop", node.params, blueprint).times))
    return f"LOOP ×{times}"


def _loop_diamond_size(node: NodeDef, blueprint, zoom: float) -> tuple[int, int, str]:
    """(width, height, label) of the compact Loop diamond at ``zoom``.

    Shared by the renderer, the design-space rects and the layout-height model so
    hit-testing, camera bounds and drawing all agree.
    """
    label = _loop_diamond_label(node, blueprint)
    font = max(10, int(13 * zoom))
    w = max(int(150 * zoom), int(len(label) * font * 0.62 + 30 * zoom))
    h = int(58 * zoom)
    return w, h, label


def _loop_feedback_arrow_geometry(
    loop_rect: tuple[float, float, float, float],
    start_rect: tuple[float, float, float, float],
    layout_w: float,
    zoom: float,
) -> dict[str, object]:
    """Orthogonal loop-back geometry from the Loop diamond to the region start node.

    Returns ``segments`` (two orthogonal line segments), ``arrow`` and the channel x
    coordinate.  DearPyGui's ``draw_arrow(p1, p2)`` draws the **arrowhead at p1**, so
    ``arrow`` is ``(head_at_start_edge, tail_at_channel)``: the loop-back points from
    the Loop into the start node's right edge (matching the vertical-flow arrows, which
    also put their downward head at p1).  The channel stays inside the layout width so
    the arrow is not clipped by the drawlist.
    """
    lx, ly, lw, lh = loop_rect
    sx, sy, sw, sh = start_rect
    loop_cy = ly + lh / 2.0
    start_cy = sy + sh / 2.0
    loop_right = lx + lw
    start_right = sx + sw
    margin = 24.0 * zoom
    wanted = max(loop_right, start_right) + margin
    limit = float(layout_w) - 12.0 * zoom
    if limit > max(loop_right, start_right) + 6.0 * zoom:
        channel = min(wanted, limit)
    else:
        channel = wanted
    segments = [
        ((loop_right, loop_cy), (channel, loop_cy)),
        ((channel, loop_cy), (channel, start_cy)),
    ]
    # DPG draw_arrow places the head at p1: point it INTO the start node (leftward).
    arrow = ((start_right + 2.0 * zoom, start_cy), (channel, start_cy))
    return {
        "segments": segments,
        "arrow": arrow,
        "channel_x": channel,
        "loop_point": (loop_right, loop_cy),
        "start_point": (start_right, start_cy),
    }


def _measured_rate_text(state: AppState) -> str:
    """ACTUAL MoD rate for tooltips/chips: measured value, or ``N/A`` if never run."""
    rate = getattr(state, "mod_actual_rate", None)
    return f"{int(round(float(rate) * 100))}%" if rate is not None else "N/A"


def _expanded_pass_list(times: int) -> list[int | None]:
    if times <= 4:
        return list(range(1, times + 1))
    return [1, 2, 3, None, times]


def _repeat_container_height(node: NodeDef, blueprint, expand_loops: bool, zoom: float) -> int:
    """Height of a Repeat container (or compact Loop diamond) at ``zoom``."""
    if node.type == "Loop":
        # The Loop controller is always drawn as a compact diamond "LOOP ×N"; the
        # body Repeat owns any expanded pass rows.
        return int(_loop_diamond_size(node, blueprint, zoom)[1])
    if expand_loops:
        spec = _container_spec(node, blueprint)
        times = spec.times
        passes = _expanded_pass_list(times)
        row_h = int(28 * zoom)
        row_gap = int(12 * zoom)
        ellip_h = int(16 * zoom)
        h = int(30 * zoom)  # header
        for p in passes:
            h += (ellip_h if p is None else row_h) + row_gap
        h += int(24 * zoom)  # footer summary
        return max(int(96 * zoom), h)
    has_mod = float(node.params.get("mod_capacity", 1.0)) < 1.0
    sg = blueprint.subgraphs.get(str(node.params.get("subgraph", "")))
    has_attn = sg is not None and any(sn.type == "Attention" for sn in sg.nodes)
    has_ffn = sg is not None and any(sn.type in ("SwiGLU", "MoE") for sn in sg.nodes)
    h = int(28 * zoom)  # header
    stages = int(has_attn) + int(has_mod) + int(has_ffn)
    if has_attn:
        h += int(24 * zoom)
    if has_mod:
        h += int(32 * zoom)
    if has_ffn:
        h += int(24 * zoom)
    if stages > 1:
        h += (stages - 1) * int(14 * zoom)
    return max(int(68 * zoom), h + int(14 * zoom))


def tower_design_height(state: AppState) -> float:
    """Natural content height of the stacked L0 tower at 1:1 (graph units)."""
    gc = state.blueprint.global_config
    n_layers = max(1, gc.n_layers)
    selected = max(1, min(n_layers, state.selected_layer))
    display = _display_layers(n_layers, selected)
    rows = sum(1 for item in display if item is not None)
    gaps = sum(1 for item in display if item is None)
    # Exactly the stack-up of ``render_2d_diagram`` with ``zoom == 1``:
    # title offset + input/embedding + layer rows + final norm/head + prediction
    # box + the MTP / MoD toggle chips.  It does NOT include the container-height
    # floor, because the camera must describe the drawing, not the window.
    height = 40.0 + (30.0 + 9.0) * 2
    height += rows * (26.0 + 7.0) + gaps * 24.0
    height += 9.0  # arrow into the final norm
    height += (30.0 + 9.0) * 2
    height += 30.0  # prediction box
    height += 14.0 + 30.0  # bottom toggle chips
    return max(1.0, height)


def topology_design_height(state: AppState, zoom: float = 1.0) -> float:
    """Natural content height of the expanded L0 flow at the given ``zoom``.

    Divided by ``zoom`` the value is zoom-independent, so the camera never inherits
    the current zoom (that feedback is what used to collapse the drawing).
    """
    bp = state.blueprint
    expand_loops = bool(getattr(state, "expand_loops", False))
    node_map = {n.id: n for n in bp.graph.nodes}
    dag = getattr(state, "dag_full", None) or getattr(state, "dag", None)
    if dag is not None and dag.root_order:
        ordered = [node_map[nid] for nid in dag.root_order if nid in node_map]
    else:
        ordered = list(bp.graph.nodes)
    # Inactive MTP heads are drawn as a bottom toggle chip, not in the main chain.
    flow_nodes = [
        n for n in ordered if not (n.type == "MTP" and float(n.params.get("weight", 0.0)) <= 0.0)
    ]
    z = float(zoom) if math.isfinite(float(zoom)) and float(zoom) > 0.0 else 1.0
    total = 42.0 * z
    for node in flow_nodes:
        if node.type in ("Repeat", "Loop"):
            total += _repeat_container_height(node, bp, expand_loops, z) + 22.0 * z
        elif node.type in ("Chunk", "Unchunk"):
            total += 32.0 * z + 22.0 * z
        elif node.type == "Add":
            total += 24.0 * z + 22.0 * z
        else:
            total += 28.0 * z + 22.0 * z
    total += 84.0 * z  # output pill + bottom chips + padding
    return max(1.0, total / z)


def diagram_parent_size(parent_tag="canvas_container", fallback: tuple[int, int] = (878, 500)) -> tuple[float, float]:
    """Host size used by the L0 layout model (shared by renderer and camera)."""
    return _parent_extent(parent_tag, fallback)


def _diagram_layout_width(parent_w: float = 0.0) -> float:
    """Width of the 1:1 L0 layout model for a host width (camera-independent)."""
    try:
        width_in = float(parent_w)
    except (TypeError, ValueError):
        width_in = 0.0
    if not math.isfinite(width_in) or width_in <= 0.0:
        width_in = 878.0
    return min(854.0, max(700.0, width_in - 20.0))


def diagram_design_bounds(
    state: AppState,
    parent_w: float = 0.0,
    parent_h: float = 0.0,
) -> Bounds:
    """1:1 layout-model box of the current L0 drawing (camera-independent).

    Frame Selected / Fit All frame *this* box.  It is computed from the blueprint and
    the host size only - never from the rendered drawlist, the canvas size or the
    current zoom - so a re-render (``_refit_drawlist`` shifting ``origin_x``) cannot
    change the result of a repeated command.
    """
    layout_w = _diagram_layout_width(parent_w)
    wb_plan = resolve_weight_bindings(state.blueprint)
    if _needs_topological_flow(state, wb_plan):
        height = topology_design_height(state, 1.0)
    else:
        height = tower_design_height(state)
    return Bounds(0.0, 0.0, max(1.0, layout_w), max(1.0, height))


# ---------------------------------------------------------------------------
# Design-space boxes of the selectable L0 elements (Frame Selected)
# ---------------------------------------------------------------------------
def _tower_design_layer_rects(state: AppState, layout_w: float) -> dict[str, Rect]:
    """Design-space (zoom == 1) rectangles of the L0 tower layer rows.

    Replays the exact stack-up of :func:`render_2d_diagram` at 1:1 - title offset,
    input + embedding boxes, then one row per displayed layer.  These are layout-model
    coordinates, so they are the same for every camera.
    """
    gc = state.blueprint.global_config
    n_layers = max(1, gc.n_layers)
    selected = max(1, min(n_layers, state.selected_layer))
    rects: dict[str, Rect] = {}
    cx = layout_w / 2.0
    box_w = 340.0
    box_h = 30.0
    gap = 9.0
    layer_h = 26.0
    layer_gap = 7.0
    y = 40.0 + (box_h + gap) * 2.0  # title offset + input + embedding
    for item in _display_layers(n_layers, selected):
        if item is None:
            y += 24.0  # "... N layers ..." ellipsis row
            continue
        rects[f"L0:layer:{item}"] = Rect(cx - box_w / 2.0, y, box_w, layer_h)
        y += layer_h + layer_gap
    return rects


def _topology_design_rects(state: AppState, layout_w: float) -> dict[str, Rect]:
    """Design-space (zoom == 1) rectangles of the L0 topological-flow boxes.

    Only the Repeat containers are selectable there.  The vertical cursor mirrors the
    layout loop of :func:`_render_topological_flow` at 1:1 (node row heights, Repeat
    container heights and the arrow gap after each stage).
    """
    bp = state.blueprint
    expand_loops = bool(getattr(state, "expand_loops", False))
    node_map = {n.id: n for n in bp.graph.nodes}
    dag = getattr(state, "dag_full", None) or getattr(state, "dag", None)
    if dag is not None and dag.root_order:
        ordered = [node_map[nid] for nid in dag.root_order if nid in node_map]
    else:
        ordered = list(bp.graph.nodes)
    # Inactive MTP heads are drawn as a bottom toggle chip, not in the main chain.
    flow_nodes = [
        n for n in ordered if not (n.type == "MTP" and float(n.params.get("weight", 0.0)) <= 0.0)
    ]
    head_ids = _head_node_ids(bp)
    cx = layout_w / 2.0
    box_w = 340.0
    box_h = 28.0
    trap_h = 32.0
    arrow_gap = 22.0
    y = 40.0
    seq_div = 1
    rects: dict[str, Rect] = {}
    for idx, node in enumerate(flow_nodes):
        scale = _seq_width_scale(seq_div)
        if node.type == "Chunk":
            seq_div *= max(1, int(node.params.get("chunk_size", 4)))
            y += trap_h
        elif node.type == "Unchunk":
            seq_div = max(1, seq_div // max(1, int(node.params.get("chunk_size", 4))))
            y += trap_h
        elif node.type == "Loop":
            width, height, _label = _loop_diamond_size(node, bp, 1.0)
            rects[f"L0:loop:{node.id}"] = Rect(cx - width / 2.0, y, float(width), float(height))
            y += float(height)
        elif node.type == "Repeat":
            height = float(_repeat_container_height(node, bp, expand_loops, 1.0))
            mod_cap = float(node.params.get("mod_capacity", 1.0))
            if expand_loops:
                if mod_cap < 1.0:
                    width = max(620.0, float(int(400 * 1.68)))
                else:
                    width = max(540.0, float(int(400 * 1.48)))
            else:
                width = max(208.0, float(int(400 * scale)))
            rects[f"L0:repeat:{node.id}"] = Rect(cx - width / 2.0, y, width, height)
            y += height
        elif node.type == "Add":
            y += 24.0
        else:
            y += box_h
        # Outgoing wire + tensor-shape pill: every stage but the last reserves a gap;
        # the last node also gets one when it is the output head (resolved by role).
        if idx < len(flow_nodes) - 1 or node.id in head_ids or node.type == "Linear":
            y += arrow_gap
    return rects


def diagram_selection_design_bounds(
    state: AppState,
    selection_key: str | None,
    parent_w: float = 0.0,
    parent_h: float = 0.0,
) -> Bounds | None:
    """Design-space box of one selected L0 box, or ``None`` when nothing matches.

    ``selection_key`` is ``state.diagram_selected`` (``L0:layer:<n>`` in the stacked
    tower or ``L0:repeat:<node id>`` in the topological flow).  The box comes from the
    same 1:1 layout model as :func:`diagram_design_bounds`; it is never measured from
    the rendered drawlist nor divided by the current zoom, so Frame Selected is
    absolute and idempotent.
    """
    key = str(selection_key or "")
    if not key:
        return None
    layout_w = _diagram_layout_width(parent_w)
    wb_plan = resolve_weight_bindings(state.blueprint)
    if _needs_topological_flow(state, wb_plan):
        rects = _topology_design_rects(state, layout_w)
    else:
        rects = _tower_design_layer_rects(state, layout_w)
    rect = rects.get(key)
    if rect is None:
        return None
    return bounds_from_rects([rect])


def _node_out_shapes(state: AppState) -> dict[str, str]:
    """Map root node_id -> compact outgoing tensor shape string from state.inf_full.edge_shapes."""
    if state.inf_full is None or not state.inf_full.edge_shapes:
        return {}
    gc = state.blueprint.global_config
    out: dict[str, str] = {}
    for e in state.blueprint.graph.edges:
        if e.id in state.inf_full.edge_shapes:
            src_node = e.source.split(":", 1)[0]
            if src_node not in out:
                out[src_node] = _format_wire_shape(state.inf_full.edge_shapes[e.id], gc)
    return out


def _render_topological_flow(
    parent_tag: int | str,
    state: AppState,
    wb_plan: WeightBindingPlan,
    zoom: float,
    on_select_layer: Callable[[int], None] | None,
    on_selection_changed: Callable[[], None] | None = None,
) -> None:
    """Render data-driven L0 topological flow walking state.dag_full.root_order."""
    global _LAST_DIAGRAM_BOUNDS
    _clear_children(parent_tag)  # idempotent: also used by the sizing re-render pass
    bp = state.blueprint
    dag = getattr(state, "dag_full", None) or getattr(state, "dag", None)
    loop_regions = getattr(dag, "loop_regions", {}) or {}
    node_map = {n.id: n for n in bp.graph.nodes}
    if dag is not None and dag.root_order:
        ordered_nodes = [node_map[nid] for nid in dag.root_order if nid in node_map]
    else:
        ordered_nodes = list(bp.graph.nodes)

    # Exclude inactive MTP nodes from main vertical chain (shown as bottom toggle chip)
    flow_nodes = [
        n for n in ordered_nodes
        if not (n.type == "MTP" and float(n.params.get("weight", 0.0)) <= 0.0)
    ]
    head_ids = _head_node_ids(bp)

    out_shapes = _node_out_shapes(state)
    parent_w, parent_h = _parent_extent(parent_tag)
    container_w, container_h = _container_size(parent_tag)
    fs = max(10, int(13 * zoom))
    fs_sm = max(9, int(11 * zoom))
    # ``layout_w``/``layout_h`` drive the layout maths; the drawlist itself is sized
    # from the measured content box (see _refit_drawlist).
    layout_w = min(854, max(700, parent_w - 20))
    cx = layout_w // 2
    box_w = int(340 * zoom)
    rep_w = int(400 * zoom)
    box_h = int(28 * zoom)
    trap_h = int(32 * zoom)
    arrow_gap = int(22 * zoom)
    inner_arrow_gap = int(14 * zoom)
    expand_loops = bool(getattr(state, "expand_loops", False))
    en = is_en()

    def _repeat_height(n: NodeDef) -> int:
        """Height of this Repeat container (shared with the camera layout model)."""
        return _repeat_container_height(n, bp, expand_loops, zoom)

    total_h = int(42 * zoom)
    for n in flow_nodes:
        if n.type in ("Repeat", "Loop"):
            total_h += _repeat_height(n) + arrow_gap
        elif n.type in ("Chunk", "Unchunk"):
            total_h += trap_h + arrow_gap
        elif n.type == "Add":
            total_h += int(24 * zoom) + arrow_gap
        else:
            total_h += box_h + arrow_gap
    total_h += int(84 * zoom)  # [B, S, V] output pill + bottom chips + padding
    layout_h = max(int(360 * zoom), parent_h - 24, total_h)

    tok = get_tokens()
    is_amber = get_active_theme() == "amber"
    bg_canvas = tok["bg_canvas"]
    border_subtle = tok["border"]
    card_rounding = tok["card_rounding"]
    text_primary = tok["text_primary"]
    text_secondary = tok["text_secondary"]
    arrow_color = tok["arrow_color"]
    accent_color = _AMBER_HEX if is_amber else tok["accent"]
    sage_color = _SAGE_HEX if is_amber else (120, 210, 155, 255)
    success_color = tok["success"]

    clickable_rects: list[tuple[int, int, int, int, str | None, object]] = []

    # Sizing pass 1 uses this layout canvas; if the measured drawing exceeds it the
    # diagram is re-rendered once with a larger canvas and a shifted origin.
    canvas_w, canvas_h, origin_x, origin_y = _drawlist_plan(layout_w, layout_h)
    _DRAW.reset((origin_x, origin_y))
    drawlist_tag = _new_drawlist_tag("l0_topology_drawlist")

    with dpg.drawlist(tag=drawlist_tag, width=canvas_w, height=canvas_h, parent=parent_tag):
        # The backdrop is canvas, not content: it is neither shifted nor measured.
        dpg.draw_rectangle((0, 0), (canvas_w, canvas_h), fill=bg_canvas, color=border_subtle, rounding=card_rounding, thickness=1)
        title = (
            f"{bp.meta.name}  |  L0 Topology ({len(flow_nodes)} stages · double-click Repeat to dive)"
            if en
            else f"{bp.meta.name}  |  L0 拓扑流 ({len(flow_nodes)} 阶段 · 双击 Repeat 钻入)"
        )
        _draw_text((int(18 * zoom), int(12 * zoom)), title, size=max(11, int(15 * zoom)), color=text_primary)

        y = int(40 * zoom)
        seq_div = 1
        # Cumulative 1-based layer index of each Repeat, so a container click dives into
        # *its own* subgraph.  RC2 fix: every Repeat used to carry payload 1, so in a
        # multi-Repeat architecture (PHOTON / YOCO / Huginn) clicking enc2 or local_dec
        # always opened the first block.
        layer_cursor = 0
        node_anchors: dict[str, tuple[int, int]] = {}
        #: Drawn design-space boxes by node id; the Loop feedback arrow reads the
        #: body-start box (Repeat container or direct node) from here.
        node_boxes: dict[str, tuple[int, int, int, int]] = {}
        #: First visual layer index owned by each Repeat container (Loop double-click
        #: dives into its body's subgraph via this layer mapping).
        node_layer_start: dict[str, int] = {}
        node_index: dict[str, int] = {n.id: i for i, n in enumerate(flow_nodes)}
        for idx, n in enumerate(flow_nodes):
            scale = _seq_width_scale(seq_div)
            if n.type == "Chunk":
                k = max(1, int(n.params.get("chunk_size", 4)))
                next_div = seq_div * k
                top_w = max(int(140 * zoom), int(box_w * _seq_width_scale(seq_div)))
                bot_w = max(int(140 * zoom), int(box_w * _seq_width_scale(next_div)))
                src_s = "S" if seq_div == 1 else f"S/{seq_div}"
                dst_s = f"S/{next_div}"
                lbl = f"CHUNK x{k}  |  {src_s} -> {dst_s}" if en else f"分块压缩 x{k}  |  {src_s} -> {dst_s}"
                _draw_trapezoid(
                    cx - max(top_w, bot_w) // 2,
                    y,
                    max(top_w, bot_w),
                    trap_h,
                    "down",
                    (34, 42, 24, 255) if is_amber else (48, 128, 148, 225),
                    sage_color,
                    lbl,
                    fs,
                    top_w=top_w,
                    bot_w=bot_w,
                )
                node_anchors[n.id] = (cx + max(top_w, bot_w) // 2, y + trap_h // 2)
                node_boxes[n.id] = (cx - max(top_w, bot_w) // 2, y, max(top_w, bot_w), trap_h)
                seq_div = next_div
                y += trap_h
            elif n.type == "Unchunk":
                k = max(1, int(n.params.get("chunk_size", 4)))
                next_div = max(1, seq_div // k)
                top_w = max(int(140 * zoom), int(box_w * _seq_width_scale(seq_div)))
                bot_w = max(int(140 * zoom), int(box_w * _seq_width_scale(next_div)))
                src_s = f"S/{seq_div}" if seq_div > 1 else "S"
                dst_s = "S" if next_div == 1 else f"S/{next_div}"
                lbl = f"UNCHUNK x{k}  |  {src_s} -> {dst_s}" if en else f"还原展开 x{k}  |  {src_s} -> {dst_s}"
                _draw_trapezoid(
                    cx - max(top_w, bot_w) // 2,
                    y,
                    max(top_w, bot_w),
                    trap_h,
                    "up",
                    (34, 42, 24, 255) if is_amber else (48, 128, 148, 225),
                    sage_color,
                    lbl,
                    fs,
                    top_w=top_w,
                    bot_w=bot_w,
                )
                node_anchors[n.id] = (cx + max(top_w, bot_w) // 2, y + trap_h // 2)
                node_boxes[n.id] = (cx - max(top_w, bot_w) // 2, y, max(top_w, bot_w), trap_h)
                seq_div = next_div
                y += trap_h
            elif n.type == "Loop":
                # Compact controller: a small diamond labelled "LOOP ×N" with a clean
                # orthogonal loop-back arrow from the diamond to the region start node.
                lw, lh, loop_label = _loop_diamond_size(n, bp, zoom)
                rx = cx - lw // 2
                loop_key = f"L0:loop:{n.id}"
                loop_selected = state.diagram_selected == loop_key
                loop_fill = (52, 42, 24, 235) if is_amber else (36, 46, 68, 235)
                loop_border = _selected_border(tok) if loop_selected else accent_color
                if loop_selected:
                    loop_fill = _brighten(loop_fill)
                _draw_diamond(cx, y + lh // 2, lw // 2, lh // 2, loop_fill, loop_border, loop_label, fs)
                node_anchors[n.id] = (rx + lw, y + lh // 2)
                node_boxes[n.id] = (rx, y, lw, lh)
                region = loop_regions.get(n.id)
                loop_payload = 1
                if region is not None:
                    loop_payload = node_layer_start.get(region.start_id, 1)
                clickable_rects.append((rx, y, rx + lw, y + lh, loop_key, loop_payload))
                if region is not None and region.start_id in node_boxes:
                    geom = _loop_feedback_arrow_geometry(
                        (rx, y, lw, lh), node_boxes[region.start_id], layout_w, zoom
                    )
                    loop_col = sage_color if any(
                        bool(n.params.get(key, True))
                        for key in ("share_attention", "share_ffn", "share_norm")
                    ) else accent_color
                    for p1, p2 in geom["segments"]:
                        _draw_line(p1, p2, color=loop_col, thickness=2)
                    arrow_p1, arrow_p2 = geom["arrow"]
                    _draw_arrow(arrow_p1, arrow_p2, color=loop_col, thickness=2, size=6)
                y += lh
            elif n.type == "Repeat":
                rh = _repeat_height(n)
                spec = node_loop_spec(n.type, n.params, bp)
                times = spec.times
                body_blocks = spec.body_layers if spec.is_loop else 1
                # Legacy Repeat-as-loop container; a non-loop Repeat with selective
                # cross-layer sharing draws the pass-group connector only when
                # ``ffn_shared`` (share_w False for the static stack).
                share_w = spec.is_loop
                repeat_first_layer = layer_cursor + 1
                layer_cursor += max(1, int(body_blocks if spec.is_loop else times))
                node_layer_start[n.id] = repeat_first_layer
                mod_cap = float(n.params.get("mod_capacity", 1.0))
                sg_id = str(n.params.get("subgraph", ""))
                sg = bp.subgraphs.get(sg_id)
                components = [(sg_id, sn) for sn in sg.nodes] if sg is not None else []

                def _is_component_shared(scope_id, sn) -> bool:
                    bt = wb_plan.get(scope_id, sn.id)
                    return bt is not None and bt.mode != "unique"

                attn_node = next(
                    (sn for _sc, sn in components if sn.type in ("Attention", "MLA", "SDPA_Core")), None
                )
                ffn_node = next(
                    (sn for _sc, sn in components if sn.type in ("SwiGLU", "MoE")), None
                )
                attn_shared = any(
                    sn.type in ("Attention", "MLA", "SDPA_Core") and _is_component_shared(sc, sn)
                    for sc, sn in components
                )
                ffn_shared = any(
                    sn.type in ("SwiGLU", "MoE") and _is_component_shared(sc, sn)
                    for sc, sn in components
                )
                norm_nodes = [sn for _sc, sn in components if sn.type in ("RMSNorm", "Norm")]
                norm_shared = bool(norm_nodes) and all(
                    _is_component_shared(sc, sn)
                    for sc, sn in components
                    if sn.type in ("RMSNorm", "Norm")
                )
                any_shared = attn_shared or ffn_shared or norm_shared
                all_components_shared = any_shared and not any(
                    sn.type in ("Attention", "MLA", "SDPA_Core", "SwiGLU", "MoE", "RMSNorm", "Norm")
                    and not _is_component_shared(sc, sn)
                    for sc, sn in components
                )

                if expand_loops:
                    if mod_cap < 1.0:
                        cur_rep_w = max(int(620 * zoom), int(rep_w * 1.68))
                    else:
                        cur_rep_w = max(int(540 * zoom), int(rep_w * 1.48))
                else:
                    cur_rep_w = max(int(208 * zoom), int(rep_w * scale))
                rx = cx - cur_rep_w // 2

                cont_border = sage_color if any_shared else accent_color
                rep_key = f"L0:repeat:{n.id}"
                rep_selected = state.diagram_selected == rep_key
                if rep_selected:
                    cont_border = _selected_border(tok)
                cont_fill = _CONTAINER_FILL if is_amber else (28, 34, 48, 220)
                if rep_selected:
                    cont_fill = _brighten(cont_fill)
                _draw_dashed_rect(
                    rx,
                    y,
                    cur_rep_w,
                    rh,
                    cont_fill,
                    cont_border,
                    thickness=2.0 if rep_selected else 1.5,
                )
                if spec.is_loop:
                    # Legacy Repeat-as-loop container (old blueprints only; the new
                    # Loop node is drawn as a compact diamond, never as this box).
                    shared_parts = []
                    if attn_shared:
                        shared_parts.append("ATTN")
                    if ffn_shared:
                        shared_parts.append("FFN")
                    if norm_shared:
                        shared_parts.append("NORM")
                    if shared_parts:
                        if en:
                            tie_suffix = "  ·  SHARED ACROSS PASSES: " + "+".join(shared_parts)
                        else:
                            tie_suffix = "  ·  跨遍共享: " + "+".join(shared_parts)
                    else:
                        tie_suffix = "  ·  UNSHARED ACROSS PASSES" if en else "  ·  跨遍不共享"
                    hdr = f"LOOP x{times} PASSES × {body_blocks} BLOCKS  [{n.id}]{tie_suffix}"
                else:
                    if ffn_shared or attn_shared or norm_shared:
                        tie_suffix = "  ·  SELECTIVE-TIE" if en else "  ·  选择性权重共享"
                    else:
                        tie_suffix = ""
                    hdr = f"STACK x{times}  [{n.id}]{tie_suffix}"
                _draw_text((rx + int(10 * zoom), y + int(6 * zoom)), hdr, size=fs_sm, color=cont_border)

                if expand_loops:
                    # Capacity (target) is a schedule parameter; the ACTUAL rate comes
                    # from a wind-tunnel run and stays "N/A" until one has measured it.
                    if mod_cap < 1.0:
                        rate_note = (
                            f"MoD TARGET {int(round(mod_cap * 100))}% · ACTUAL {_measured_rate_text(state)}"
                            if en
                            else f"MoD 目标 {int(round(mod_cap * 100))}% · 实测 {_measured_rate_text(state)}"
                        )
                        _draw_text(
                            (rx + cur_rep_w - int(196 * zoom), y + int(7 * zoom)),
                            rate_note,
                            size=max(8, fs_sm - 2),
                            color=accent_color,
                        )

                if expand_loops:
                    # Expanded PASS 01..0N execution instances
                    passes = _expanded_pass_list(times)
                    scope = n.id.upper()
                    has_mod = mod_cap < 1.0
                    iy = y + int(28 * zoom)
                    row_h = int(26 * zoom)
                    row_gap = int(12 * zoom)
                    pass_lbl_w = int(64 * zoom)
                    bus_margin = int(34 * zoom)
                    avail_w = cur_rep_w - pass_lbl_w - bus_margin - int(22 * zoom)
                    attn_x = rx + pass_lbl_w + int(8 * zoom)
                    if has_mod:
                        mod_w = int(76 * zoom)
                        arrow_gap = int(12 * zoom)
                        rem_w = avail_w - mod_w - 2 * arrow_gap
                        attn_w = int(rem_w * 0.52)
                        ffn_w = rem_w - attn_w
                        mod_x = attn_x + attn_w + arrow_gap
                        ffn_x = mod_x + mod_w + arrow_gap
                    else:
                        mod_w = 0
                        mod_x = 0
                        attn_w = int(avail_w * 0.50)
                        ffn_w = avail_w - attn_w - int(14 * zoom)
                        ffn_x = attn_x + attn_w + int(14 * zoom)
                    bus_x = rx + cur_rep_w - int(18 * zoom)
                    ffn_bus_ys: list[int] = []
                    prev_pass_bot: int | None = None

                    for p in passes:
                        if p is None:
                            _draw_text(
                                (cx - int(14 * zoom), iy + int(1 * zoom)),
                                "•  •  •",
                                size=fs_sm,
                                color=text_secondary,
                            )
                            prev_pass_bot = None
                            iy += int(16 * zoom) + row_gap
                            continue
                        # Cross-pass arrow from previous pass FFN down & left into this pass ATTENTION
                        if prev_pass_bot is not None:
                            mid_gap_y = (prev_pass_bot + iy) // 2
                            ffn_cx = ffn_x + ffn_w // 2
                            attn_cx = attn_x + attn_w // 2
                            _draw_line((ffn_cx, prev_pass_bot), (ffn_cx, mid_gap_y), color=accent_color, thickness=1.6)
                            _draw_line((ffn_cx, mid_gap_y), (attn_cx, mid_gap_y), color=accent_color, thickness=1.6)
                            _draw_arrow((attn_cx, iy - 1), (attn_cx, mid_gap_y), color=accent_color, thickness=1.6, size=4)
                        _draw_text(
                            (rx + int(10 * zoom), iy + int(6 * zoom)),
                            f"PASS {p:02d}",
                            size=fs_sm,
                            color=text_secondary,
                        )
                        a_col = sage_color if attn_shared else accent_color
                        a_fill = _SAGE_FILL if attn_shared else _AMBER_FILL
                        a_id = f"{scope}.ATTN_01" if attn_shared else f"{scope}.ATTN_{p:02d}"
                        _draw_centered_box(attn_x, iy, attn_w, row_h, f"ATTENTION ({a_id})", a_fill, a_col, fs_sm)
                        if has_mod:
                            # Arrow ATTN -> MoD badge -> FFN
                            _draw_arrow(
                                (mod_x - 2, iy + row_h // 2),
                                (attn_x + attn_w + 2, iy + row_h // 2),
                                color=arrow_color,
                                thickness=1.5,
                                size=4,
                            )
                            _draw_centered_box(
                                mod_x,
                                iy + int(2 * zoom),
                                mod_w,
                                row_h - int(4 * zoom),
                                f"MoD {int(round(mod_cap * 100))}%",
                                (48, 32, 18, 255),
                                accent_color,
                                max(9, fs_sm - 1),
                            )
                            _draw_arrow(
                                (ffn_x - 2, iy + row_h // 2),
                                (mod_x + mod_w + 2, iy + row_h // 2),
                                color=arrow_color,
                                thickness=1.5,
                                size=4,
                            )
                        else:
                            # Arrow from ATTN to FFN
                            _draw_arrow(
                                (ffn_x - 2, iy + row_h // 2),
                                (attn_x + attn_w + 2, iy + row_h // 2),
                                color=arrow_color,
                                thickness=1.5,
                                size=4,
                            )
                        f_col = sage_color if ffn_shared else accent_color
                        f_fill = _SAGE_FILL if ffn_shared else _AMBER_FILL
                        f_name = "MoE" if (ffn_node is not None and ffn_node.type == "MoE") else "FFN"
                        f_id = f"{scope}.{f_name}_01" if ffn_shared else f"{scope}.{f_name}_{p:02d}"
                        _draw_centered_box(ffn_x, iy, ffn_w, row_h, f"{f_name} ({f_id})", f_fill, f_col, fs_sm)
                        if has_mod:
                            # Real MoD bypass: the skipped tokens route ATTN -> Add point,
                            # around the FFN box, instead of being implied by a badge.
                            add_x = min(ffn_x + ffn_w + int(4 * zoom), bus_x - int(10 * zoom))
                            by_y = iy + row_h + int(5 * zoom)
                            _draw_dashed_line(
                                (attn_x + attn_w - 2, iy + row_h - 2),
                                (attn_x + attn_w - 2, by_y),
                                accent_color,
                                thickness=1.2,
                                dash=4.0,
                                gap=3.0,
                            )
                            _draw_dashed_line(
                                (attn_x + attn_w - 2, by_y),
                                (add_x, by_y),
                                accent_color,
                                thickness=1.2,
                                dash=4.0,
                                gap=3.0,
                            )
                            _draw_dashed_line(
                                (add_x, by_y),
                                (add_x, iy + row_h - int(1 * zoom)),
                                accent_color,
                                thickness=1.2,
                                dash=4.0,
                                gap=3.0,
                            )
                            # Residual "add" bar that both paths feed into.
                            _draw_line(
                                (add_x, iy + int(row_h * 0.22)),
                                (add_x, iy + int(row_h * 0.86)),
                                color=accent_color,
                                thickness=2.4,
                            )
                            _draw_line(
                                (add_x - int(4 * zoom), iy + row_h // 2),
                                (add_x + int(4 * zoom), iy + row_h // 2),
                                color=accent_color,
                                thickness=2.4,
                            )
                            if passes and p == passes[0]:
                                _draw_text(
                                    (attn_x + attn_w + int(2 * zoom), by_y - int(11 * zoom)),
                                    "BYPASS" if en else "旁路",
                                    size=max(8, fs_sm - 3),
                                    color=accent_color,
                                )
                        if ffn_shared:
                            mid_y = iy + row_h // 2
                            ffn_bus_ys.append(mid_y)
                            _draw_dashed_line((ffn_x + ffn_w, mid_y), (bus_x, mid_y), sage_color, thickness=1.3, dash=4.0, gap=3.0)
                        prev_pass_bot = iy + row_h
                        iy += row_h + row_gap

                    if ffn_shared and len(ffn_bus_ys) >= 2:
                        _draw_dashed_line((bus_x, ffn_bus_ys[0]), (bus_x, ffn_bus_ys[-1]), sage_color, thickness=1.8, dash=5.0, gap=3.0)

                    attn_groups = 1 if attn_shared else times
                    ffn_groups = 1 if ffn_shared else times
                    a_s = "S" if attn_groups != 1 else ""
                    f_s = "S" if ffn_groups != 1 else ""
                    footer = (
                        f"{attn_groups} ATTENTION GROUP{a_s} / {ffn_groups} FFN GROUP{f_s}"
                        if en
                        else f"{attn_groups} ATTENTION GROUP{a_s} / {ffn_groups} FFN GROUP{f_s}  (共 {times} 轮)"
                    )
                    _draw_text((rx + int(10 * zoom), y + rh - int(19 * zoom)), footer, size=fs_sm, color=sage_color if (attn_shared or ffn_shared) else accent_color)
                else:
                    # Folded Repeat container with internal downward arrows
                    iy = y + int(24 * zoom)
                    inner_w = max(int(144 * zoom), min(int(210 * zoom), cur_rep_w - int(44 * zoom)))
                    inner_x = cx - inner_w // 2
                    inner_h = int(24 * zoom)

                    if attn_node is not None:
                        a_col = sage_color if attn_shared else accent_color
                        a_fill = _SAGE_FILL if attn_shared else _AMBER_FILL
                        a_tag = ("SHARED" if attn_shared else "UNIQUE") if en else ("共享" if attn_shared else "独立")
                        _draw_centered_box(inner_x, iy, inner_w, inner_h, f"ATTENTION [{a_tag}]", a_fill, a_col, fs_sm)
                        iy += inner_h
                        if mod_cap < 1.0 or ffn_node is not None:
                            _draw_arrow((cx, iy + inner_arrow_gap - 2), (cx, iy + 2), color=arrow_color, thickness=1.6, size=4)
                            iy += inner_arrow_gap

                    if mod_cap < 1.0:
                        d_ry = int(15 * zoom)
                        d_cy = iy + d_ry
                        d_rx = max(int(68 * zoom), min(int(86 * zoom), cur_rep_w // 2 - int(22 * zoom)))
                        _draw_diamond(cx, d_cy, d_rx, d_ry, (48, 32, 18, 255), accent_color, f"MoD TARGET {int(round(mod_cap * 100))}%", fs_sm)
                        _draw_text(
                            (rx + int(10 * zoom), y + rh - int(15 * zoom)),
                            f"TARGET {int(round(mod_cap * 100))}% · ACTUAL {_measured_rate_text(state)}" if en else f"目标 {int(round(mod_cap * 100))}% · 实测 {_measured_rate_text(state)}",
                            size=max(8, fs_sm - 3),
                            color=accent_color,
                        )
                        # Dashed BYPASS line on right inside container
                        bx_line = rx + cur_rep_w - int(18 * zoom)
                        bypass_bot = min(y + rh - int(8 * zoom), d_cy + d_ry + inner_arrow_gap + inner_h // 2)
                        _draw_dashed_line((cx + d_rx, d_cy), (bx_line, d_cy), accent_color, thickness=1.2)
                        _draw_dashed_line((bx_line, d_cy), (bx_line, bypass_bot), accent_color, thickness=1.2)
                        _draw_dashed_line((bx_line, bypass_bot), (cx + inner_w // 2, bypass_bot), accent_color, thickness=1.2)
                        _draw_text(
                            (bx_line - int(34 * zoom), d_cy - int(14 * zoom)),
                            "BYPASS" if en else "旁路",
                            size=max(8, fs_sm - 2),
                            color=accent_color,
                        )
                        iy = d_cy + d_ry
                        if ffn_node is not None:
                            _draw_arrow((cx, iy + inner_arrow_gap - 2), (cx, iy + 2), color=arrow_color, thickness=1.6, size=4)
                            iy += inner_arrow_gap

                    if ffn_node is not None:
                        f_col = sage_color if ffn_shared else accent_color
                        f_fill = _SAGE_FILL if ffn_shared else _AMBER_FILL
                        f_name = "MoE" if ffn_node.type == "MoE" else "FFN"
                        f_tag = ("SHARED" if ffn_shared else "UNIQUE") if en else ("共享" if ffn_shared else "独立")
                        _draw_centered_box(inner_x, iy, inner_w, inner_h, f"{f_name} [{f_tag}]", f_fill, f_col, fs_sm)
                        if ffn_shared and not share_w and (inner_x - rx) >= int(68 * zoom):
                            pg_w = int(66 * zoom)
                            pg_x = rx + int(6 * zoom)
                            _draw_dashed_rect(pg_x, iy + 2, pg_w, inner_h - 4, (24, 30, 18, 255), sage_color, thickness=1.0, dash=4.0, gap=3.0)
                            _draw_text((pg_x + 4, iy + int(5 * zoom)), "PARAM GRP", size=max(8, fs_sm - 2), color=sage_color)
                            _draw_dashed_line((pg_x + pg_w, iy + inner_h // 2), (inner_x, iy + inner_h // 2), sage_color, thickness=1.0, dash=3.0, gap=2.0)

                    # Right-side NEXT PASS loop-back arrow for a Loop node
                    if spec.is_loop and spec.all_shared_across_passes:
                        lx = rx + cur_rep_w + int(24 * zoom)
                        y_top = y + int(14 * zoom)
                        y_bot = y + rh - int(14 * zoom)
                        _draw_line((rx + cur_rep_w, y_bot), (lx, y_bot), color=sage_color, thickness=2)
                        _draw_line((lx, y_bot), (lx, y_top), color=sage_color, thickness=2)
                        _draw_arrow((rx + cur_rep_w + 2, y_top), (lx, y_top), color=sage_color, thickness=2, size=6)
                        loop_lbl = (
                            f"NEXT PASS\nx{times} × {body_blocks}"
                            if en
                            else f"循环复用\n{times} 遍 × {body_blocks} 层"
                        )
                        _draw_text((lx + int(8 * zoom), (y_top + y_bot) // 2 - int(8 * zoom)), loop_lbl, size=fs_sm, color=sage_color)

                node_anchors[n.id] = (rx + cur_rep_w, y + rh // 2)
                node_boxes[n.id] = (rx, y, cur_rep_w, rh)
                clickable_rects.append((rx, y, rx + cur_rep_w, y + rh, rep_key, repeat_first_layer))
                y += rh
            elif n.type == "Add":
                ah = int(24 * zoom)
                aw = max(int(130 * zoom), int(200 * zoom * scale))
                _draw_centered_box(
                    cx - aw // 2,
                    y,
                    aw,
                    ah,
                    f"+ FUSE ({n.id})" if en else f"+ 残差融合 ({n.id})",
                    (28, 30, 18, 255) if is_amber else (58, 66, 86, 220),
                    border_subtle,
                    fs_sm,
                )
                node_anchors[n.id] = (cx + aw // 2, y + ah // 2)
                node_boxes[n.id] = (cx - aw // 2, y, aw, ah)
                y += ah
            else:
                cur_bw = max(int(168 * zoom), int(box_w * scale))
                lbl = f"[{idx:02d}] {n.type} ({n.id})"
                fill_c = (26, 29, 18, 255) if is_amber else (56, 98, 148, 225)
                bord_c = accent_color if n.type == "Linear" and idx == len(flow_nodes) - 1 else border_subtle
                _draw_centered_box(cx - cur_bw // 2, y, cur_bw, box_h, lbl, fill_c, bord_c, fs)
                node_anchors[n.id] = (cx + cur_bw // 2, y + box_h // 2)
                node_boxes[n.id] = (cx - cur_bw // 2, y, cur_bw, box_h)
                y += box_h

            # Outgoing wire + tensor shape pill
            if idx < len(flow_nodes) - 1:
                _draw_arrow((cx, y + arrow_gap - 2), (cx, y + 2), color=arrow_color, thickness=2, size=5)
                shp = out_shapes.get(n.id, "")
                if shp:
                    _draw_shape_pill(cx + int(12 * zoom), y + arrow_gap // 2, shp, max(9, fs_sm - 1))
                y += arrow_gap
            elif n.id in head_ids or n.type == "Linear":
                _draw_arrow((cx, y + arrow_gap - 2), (cx, y + 2), color=arrow_color, thickness=2, size=5)
                shp = out_shapes.get(n.id, "[B, S, V]") or "[B, S, V]"
                _draw_shape_pill(cx + int(12 * zoom), y + arrow_gap // 2, shp, max(9, fs_sm - 1))
                y += arrow_gap

        # Right-side lateral skip-connection arcs for non-adjacent edges into Add nodes
        skip_idx = 0
        for e in bp.graph.edges:
            src_id = e.source.split(":", 1)[0]
            dst_id = e.target.split(":", 1)[0]
            if (
                src_id in node_anchors
                and dst_id in node_anchors
                and dst_id in node_map
                and node_map[dst_id].type == "Add"
                and node_index.get(dst_id, -1) - node_index.get(src_id, -1) > 1
            ):
                src_rx, src_my = node_anchors[src_id]
                dst_rx, dst_my = node_anchors[dst_id]
                arc_x = min(layout_w - int(18 * zoom), max(src_rx, dst_rx) + int((34 + skip_idx * 26) * zoom))
                _draw_line((src_rx, src_my), (arc_x, src_my), color=accent_color, thickness=1.8)
                _draw_line((arc_x, src_my), (arc_x, dst_my), color=accent_color, thickness=1.8)
                _draw_arrow((dst_rx + 2, dst_my), (arc_x, dst_my), color=accent_color, thickness=1.8, size=5)
                lbl_skip = "LATERAL SKIP" if en else "LATERAL SKIP"
                _draw_text(
                    (arc_x + int(6 * zoom) if arc_x + int(82 * zoom) < layout_w else arc_x - int(76 * zoom), (src_my + dst_my) // 2 - int(6 * zoom)),
                    lbl_skip,
                    size=max(8, fs_sm - 2),
                    color=accent_color,
                )
                skip_idx += 1

        # Bottom toggles: MTP head + MoD capacity
        mtp_node = next((n for n in bp.graph.nodes if n.type == "MTP"), None)
        rep_node = next(
            (n for n in bp.graph.nodes if n.type in ("Repeat", "Loop")), None
        )
        ty = y + int(16 * zoom)
        chip_w = int(238 * zoom)
        chip_h = int(28 * zoom)
        chips: list[tuple[str, bool, int]] = []
        if mtp_node is not None:
            on = float(mtp_node.params.get("weight", 0.0)) > 0
            n_extra = int(mtp_node.params.get("num_extra_heads", 2))
            on_off = ("开" if on else "关") if not is_en() else ("ON" if on else "OFF")
            lbl_mtp = f"MTP multi-token x{n_extra}  [{on_off}]" if is_en() else f"MTP 多词元预测 ×{n_extra}  [{on_off}]"
            chips.append((lbl_mtp, on, -10))
        if rep_node is not None:
            cap = float(rep_node.params.get("mod_capacity", 1.0))
            on = cap < 1.0
            on_off = ("开" if on else "关") if not is_en() else ("ON" if on else "OFF")
            lbl_mod = (
                f"MoD TARGET {int(cap * 100)}% / ACTUAL {_measured_rate_text(state)}  [{on_off}]"
                if is_en()
                else f"MoD 目标 {int(cap * 100)}% / 实测 {_measured_rate_text(state)}  [{on_off}]"
            )
            chips.append((lbl_mod, on, -11))
        if chips:
            chip_gap = int(16 * zoom)
            group_w = len(chips) * chip_w + (len(chips) - 1) * chip_gap
            bx = cx - group_w // 2
            for lbl, on, handler_id in chips:
                c_fill = (42, 48, 28, 255) if (is_amber and on) else ((24, 27, 17, 255) if is_amber else ((52, 118, 86, 240) if on else (58, 66, 84, 235)))
                c_bord = success_color if (is_amber and on) else (border_subtle if is_amber else ((130, 220, 172, 255) if on else (126, 142, 168, 255)))
                _draw_centered_box(bx, ty, chip_w, chip_h, lbl, c_fill, c_bord, fs_sm)
                clickable_rects.append((bx, ty, bx + chip_w, ty + chip_h, None, handler_id))
                bx += chip_w + chip_gap

    #: Drawlist-local hit boxes, shifted by the same origin as the drawing itself.
    hit_rects = [
        (x1 + origin_x, y1 + origin_y, x2 + origin_x, y2 + origin_y, key, payload)
        for x1, y1, x2, y2, key, payload in clickable_rects
    ]
    _register_click_target("L0-topology", state, hit_rects, on_select_layer, on_selection_changed)

    # Layout-model box of the drawing at 1:1 (NOT the rendered canvas): a canvas that
    # filled the window, divided by the current zoom, made every Fit All shrink the view.
    _LAST_DIAGRAM_BOUNDS = Bounds(0.0, 0.0, float(layout_w), topology_design_height(state, zoom))

    # A click only selects; a second click on the same box dives (see
    # handle_diagram_click).  Toggle chips keep their single-click behaviour.
    _bind_diagram_click(drawlist_tag, prefix="l0_topology_click")

    # A drawing wider/taller than its canvas (expanded loops, skip arcs) is re-rendered
    # once into a canvas that covers the measured content box, so nothing is cropped.
    _refit_drawlist(
        lambda: _render_topological_flow(
            parent_tag, state, wb_plan, zoom, on_select_layer, on_selection_changed
        ),
        layout_w=layout_w,
        layout_h=layout_h,
        kind="L0-topology",
        container_w=container_w,
        container_h=container_h,
    )


def render_2d_diagram(
    parent_tag: int | str,
    state: AppState,
    zoom: float = 1.0,
    on_select_layer: Callable[[int], None] | None = None,
    on_selection_changed: Callable[[], None] | None = None,
) -> None:
    """Render a centered single-tower vertical diagram with one expanded layer cross-section."""
    global _LAST_DIAGRAM_BOUNDS
    _clear_children(parent_tag)

    wb_plan = resolve_weight_bindings(state.blueprint)
    if _needs_topological_flow(state, wb_plan):
        _render_topological_flow(
            parent_tag, state, wb_plan, zoom, on_select_layer, on_selection_changed
        )
        return

    out_shapes = _node_out_shapes(state)
    embedding_id = _embedding_node_id(state.blueprint)

    gc = state.blueprint.global_config
    n_layers = max(1, gc.n_layers)
    selected = max(1, min(n_layers, state.selected_layer))
    is_looped = any(
        n.type in ("Repeat", "Loop")
        and node_loop_spec(n.type, n.params, state.blueprint).is_loop
        for n in state.blueprint.graph.nodes
    )
    plain = state.plain_mode

    parent_w, parent_h = _parent_extent(parent_tag)
    container_w, container_h = _container_size(parent_tag)
    fs = max(10, int(14 * zoom))
    fs_sm = max(9, int(12 * zoom))
    # Layout maths use ``layout_w``; the drawlist is sized to the measured content.
    layout_w = min(854, max(700, parent_w - 20))
    cx = layout_w // 2
    box_w = int(340 * zoom)
    box_h = int(30 * zoom)
    gap = int(9 * zoom)
    layer_gap = int(7 * zoom)

    # Determine which layer indices to display (max 8 compact + 1 ellipsis row).
    # Shared with ``tower_design_height`` so the camera and the drawing agree.
    display_layers: list[int | None] = _display_layers(n_layers, selected)

    # YOCO detection: upper-half repeat takes a second "kv" input shared with the lower half.
    yoco_split = 0
    for n in state.blueprint.graph.nodes:
        sg = state.blueprint.subgraphs.get(str(n.params.get("subgraph", "")))
        if n.type in ("Repeat", "Loop") and sg is not None and len(sg.inputs) >= 2 and "kv" in sg.inputs:
            lower = [
                m
                for m in state.blueprint.graph.nodes
                if m.type in ("Repeat", "Loop") and m.params.get("subgraph") == "llama_block"
            ]
            if lower:
                yoco_split = int(lower[0].params.get("times", 8))

    # Compute total height (exact, so the canvas never forces a scrollbar)
    y = int(40 * zoom)
    layer_rows = sum(1 for item in display_layers if item is not None)
    gap_rows = sum(1 for item in display_layers if item is None)
    content_bottom = (
        y
        + 2 * (box_h + gap)
        + layer_rows * (int(26 * zoom) + layer_gap)
        + gap_rows * int(24 * zoom)
        + 2 * (box_h + gap)
        + box_h
        + int(14 * zoom)
        + int(30 * zoom)
    )
    layout_h = max(int(300 * zoom), parent_h - 30, content_bottom + int(16 * zoom))
    clickable_rects: list[tuple[int, int, int, int, str | None, object]] = []

    tok = get_tokens()
    is_amber = get_active_theme() == "amber"
    bg_canvas = tok["bg_canvas"]
    border_subtle = tok["border"]
    card_rounding = tok["card_rounding"]
    text_primary = tok["text_primary"]
    text_secondary = tok["text_secondary"]
    arrow_color = tok["arrow_color"]
    accent_color = tok["accent"]
    success_color = tok["success"]
    error_color = tok["error"]

    canvas_w, canvas_h, origin_x, origin_y = _drawlist_plan(layout_w, layout_h)
    _DRAW.reset((origin_x, origin_y))
    drawlist_tag = _new_drawlist_tag("l0_tower_drawlist")

    with dpg.drawlist(tag=drawlist_tag, width=canvas_w, height=canvas_h, parent=parent_tag):
        # The backdrop is canvas, not content: it is neither shifted nor measured.
        dpg.draw_rectangle((0, 0), (canvas_w, canvas_h), fill=bg_canvas, color=border_subtle, rounding=card_rounding, thickness=1)

        if plain:
            if is_en():
                arch_name = t("arch.yoco") if yoco_split else (t("arch.looped") if is_looped else t("arch.standard"))
                title = t("arch.title", name=arch_name, n=n_layers)
            else:
                if yoco_split:
                    arch_name = t("arch.yoco")
                elif is_looped:
                    arch_name = t("arch.looped")
                else:
                    arch_name = t("arch.standard")
                title = f"{arch_name}  |  共 {n_layers} 层 · 点击选中，再次点击钻入；底部开关可切换"
        else:
            if yoco_split:
                arch_name = "YOCO Architecture"
            elif is_looped:
                arch_name = "Looped Architecture"
            else:
                arch_name = "Llama Architecture"
            title = f"{arch_name}  |  n_layers = {n_layers} layers (click to select, click again to dive)"
        _draw_text((int(20 * zoom), int(12 * zoom)), title, size=max(11, int(16 * zoom)), color=text_primary)

        # 1. Top: Input Text
        in_lbl = '输入文本：“天空是”' if not is_en() else 'Input text: "the sky is"'
        if is_amber:
            in_lbl = f"[00] {in_lbl}"
        in_fill, in_bord = ((24, 27, 17, 255), border_subtle) if is_amber else ((52, 98, 152, 235), (112, 172, 232, 255))
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, in_lbl, in_fill, in_bord, fs)
        _draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=arrow_color, thickness=2, size=5)
        y += box_h + gap

        # 2. Preprocess: Tokenizer & Embedding
        emb_lbl = "分词与词向量" if not is_en() else "Tokenizer & Embedding"
        if is_amber:
            emb_lbl = f"[01] {emb_lbl}"
        emb_fill, emb_bord = ((32, 34, 20, 255), border_subtle) if is_amber else ((66, 134, 202, 235), (132, 192, 248, 255))
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, emb_lbl, emb_fill, emb_bord, fs)
        _draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=arrow_color, thickness=2, size=5)
        emb_shp = out_shapes.get(embedding_id, "") if embedding_id else ""
        if emb_shp:
            _draw_shape_pill(cx + int(12 * zoom), y + box_h + gap // 2, emb_shp, max(9, fs_sm - 1))
        y += box_h + gap

        stack_top_y = y

        # 3. Core Stack (Layer 1 .. Layer N)
        layer_y: dict[int, tuple[int, int]] = {}
        for item in display_layers:
            if item is None:
                _draw_text(
                    (cx - int(52 * zoom), y + int(3 * zoom)),
                    f"... {n_layers} layers ..." if is_en() else f"... 共 {n_layers} 层 ...",
                    size=max(11, fs_sm),
                    color=text_secondary if is_amber else (196, 208, 224, 255),
                )
                y += int(24 * zoom)
                continue

            if False:  # Level 0 is clean single-tower; click any layer to dive into Level 1
                pass
            else:
                # Compact layer bar. YOCO: lower half self-attention, upper half cross-attention.
                is_cross = bool(yoco_split) and item > yoco_split
                if is_amber:
                    if is_looped:
                        fill_c, bord_c = (42, 30, 20, 255), success_color
                    elif is_cross:
                        fill_c, bord_c = (32, 36, 24, 255), accent_color
                    else:
                        fill_c, bord_c = (24, 27, 17, 255), border_subtle
                else:
                    if is_looped:
                        fill_c, bord_c = (175, 65, 85, 200), (230, 120, 140, 230)
                    elif is_cross:
                        fill_c, bord_c = (58, 108, 150, 225), (124, 190, 235, 245)
                    else:
                        fill_c, bord_c = (65, 125, 90, 200), (115, 185, 145, 230)
                if is_en():
                    if is_looped:
                        lbl = f"Layer {item} (shared weights, double-click to dive)"
                    elif is_cross:
                        lbl = f"Layer {item} (cross-attn, reused KV)"
                    else:
                        lbl = f"Layer {item} (double-click to dive)"
                elif is_looped and plain:
                    lbl = f"第 {item} 层（共享同一组参数 · 双击钻入）"
                elif plain and is_cross:
                    lbl = f"第 {item} 层（交叉注意力 · 复用 KV）"
                elif plain:
                    lbl = f"第 {item} 层（双击钻入）"
                else:
                    lbl = f"Layer {item} (Dive Inside)"
                if is_amber:
                    lbl = f"[{item:02d}] {lbl}"
                bx = cx - box_w // 2
                bh = int(26 * zoom)
                layer_key = f"L0:layer:{item}"
                layer_selected = state.diagram_selected == layer_key
                if layer_selected:
                    # Same #FFD166 active outline as the node editor: first click
                    # selects, the second click on the same layer dives.
                    fill_c = _brighten(fill_c)
                    bord_c = _selected_border(tok)
                _draw_centered_box(
                    bx,
                    y,
                    box_w,
                    bh,
                    lbl,
                    fill_c,
                    bord_c,
                    fs_sm,
                    thickness=2 if layer_selected else 1,
                )
                clickable_rects.append((bx, y, bx + box_w, y + bh, layer_key, item))
                layer_y[item] = (y, bh)
                y += bh + layer_gap

        stack_bot_y = y - int(6 * zoom)

        # YOCO KV bus: one cache produced at the split layer, read by every upper layer.
        if yoco_split:
            rx = cx + box_w // 2 + int(26 * zoom)
            bus_color = accent_color if is_amber else (124, 190, 235, 235)
            split_y = layer_y.get(yoco_split, (stack_bot_y, int(26 * zoom)))[0] + int(13 * zoom)
            _draw_line((cx + box_w // 2, split_y), (rx, split_y), color=bus_color, thickness=3)
            upper_ys = [
                layer_y[i][0] + layer_y[i][1] // 2
                for i in display_layers
                if isinstance(i, int) and i > yoco_split and i in layer_y
            ]
            top_y = min(upper_ys) if upper_ys else split_y
            _draw_line((rx, split_y), (rx, top_y), color=bus_color, thickness=3)
            for uy in upper_ys:
                _draw_line((rx, uy), (cx + box_w // 2 + 2, uy), color=bus_color, thickness=2)
                _draw_arrow((cx + box_w // 2 + 2, uy), (rx, uy), color=bus_color, thickness=2, size=5)
            _draw_text(
                (rx + int(10 * zoom), (split_y + top_y) // 2 - int(22 * zoom)),
                "KV 共享总线\n（只缓存一次）" if plain else "Shared KV cache",
                size=fs_sm,
                color=bus_color,
            )
            # Half-stack captions sit close to the tower and are vertically centered
            # on the rows they describe, so the bracket reads as a group marker.
            if upper_ys:
                bracket_x = cx - box_w // 2 - int(16 * zoom)
                label_x = bracket_x - int(76 * zoom)

                def _half_caption(items: list[int], caption: str, color: tuple[int, int, int, int]) -> None:
                    if not items:
                        return
                    top = layer_y[items[0]][0] + int(2 * zoom)
                    bottom = layer_y[items[-1]][0] + layer_y[items[-1]][1] - int(2 * zoom)
                    center = (top + bottom) // 2
                    _draw_line((bracket_x, top), (bracket_x, bottom), color=color, thickness=2)
                    _draw_line((bracket_x, center), (bracket_x - int(7 * zoom), center), color=color, thickness=2)
                    _draw_text(
                        (label_x, center - int(15 * zoom)),
                        caption,
                        size=max(11, fs_sm),
                        color=color,
                    )

                layer_items = [i for i in display_layers if isinstance(i, int)]
                _half_caption(
                    [i for i in layer_items if i > yoco_split],
                    f"上半 {n_layers - yoco_split} 层\n交叉注意力" if plain else "upper half\ncross-attention",
                    bus_color,
                )
                _half_caption(
                    [i for i in layer_items if i <= yoco_split],
                    f"下半 {yoco_split} 层\n自注意力" if plain else "lower half\nself-attention",
                    success_color if is_amber else (150, 205, 168, 255),
                )

        # Draw Cross-Layer Bridges on the left of the tower
        bridge_col = accent_color if is_amber else (110, 210, 230, 230)
        for b_idx, (src_l, dst_l) in enumerate(state.bridges):
            lx = cx - box_w // 2 - int((28 + b_idx * 22) * zoom)
            y_src = stack_top_y + int(20 * zoom)
            y_dst = stack_bot_y - int(15 * zoom)
            _draw_line((cx - box_w // 2, y_src), (lx, y_src), color=bridge_col, thickness=2)
            _draw_line((lx, y_src), (lx, y_dst), color=bridge_col, thickness=2)
            _draw_arrow((cx - box_w // 2, y_dst), (lx, y_dst), color=bridge_col, thickness=2, size=6)
            _draw_text((max(8, lx - int(72 * zoom)), (y_src + y_dst) // 2), f"记忆捷径\nL{src_l}->L{dst_l}", size=fs_sm, color=bridge_col)

        # Looped dashed loop-back arrow on the right of the stack
        if is_looped:
            loop_col = success_color if is_amber else (230, 120, 140, 230)
            rx = cx + box_w // 2 + int(30 * zoom)
            _draw_line((rx - int(25 * zoom), stack_bot_y - int(10 * zoom)), (rx + int(25 * zoom), stack_bot_y - int(10 * zoom)), color=loop_col, thickness=2)
            _draw_line((rx + int(25 * zoom), stack_bot_y - int(10 * zoom)), (rx + int(25 * zoom), stack_top_y + int(10 * zoom)), color=loop_col, thickness=2)
            _draw_arrow((rx - int(25 * zoom), stack_top_y + int(10 * zoom)), (rx + int(25 * zoom), stack_top_y + int(10 * zoom)), color=loop_col, thickness=2, size=6)
            _draw_text((rx + int(32 * zoom), (stack_top_y + stack_bot_y) // 2 - int(10 * zoom)), f"权重共享循环\nx{n_layers} 次", size=fs_sm, color=loop_col)

        _draw_arrow((cx, y + gap - 2), (cx, y + 2), color=arrow_color, thickness=2, size=5)
        rep_id = next(
            (n.id for n in state.blueprint.graph.nodes if n.type in ("Repeat", "Loop")), ""
        )
        rep_shp = out_shapes.get(rep_id, "")
        if rep_shp:
            _draw_shape_pill(cx + int(12 * zoom), y + gap // 2, rep_shp, max(9, fs_sm - 1))
        y += gap

        # 4. Bottom: Final RMSNorm -> LM Head -> Output
        norm_lbl = "最终归一化" if not is_en() else "Final RMSNorm"
        head_lbl = "下词投票机" if not is_en() else "LM Head"
        pred_lbl = '预测输出：“蓝色的”' if not is_en() else 'Prediction: "blue"'
        if is_amber:
            norm_lbl = f"[N1] {norm_lbl}"
            head_lbl = f"[N2] {head_lbl}"
            pred_lbl = f"[OUT] {pred_lbl}"
        norm_fill, norm_bord = ((28, 32, 20, 255), border_subtle) if is_amber else ((72, 158, 148, 235), (130, 212, 202, 255))
        head_fill, head_bord = ((32, 34, 20, 255), border_subtle) if is_amber else ((66, 134, 202, 235), (132, 192, 248, 255))
        pred_fill, pred_bord = ((48, 40, 22, 255), accent_color) if is_amber else ((212, 126, 56, 240), (248, 182, 116, 255))

        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, norm_lbl, norm_fill, norm_bord, fs)
        _draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=arrow_color, thickness=2, size=5)
        y += box_h + gap

        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, head_lbl, head_fill, head_bord, fs)
        _draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=arrow_color, thickness=2, size=5)
        y += box_h + gap

        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, pred_lbl, pred_fill, pred_bord, fs)

        # Bottom toggles: MTP head + MoD capacity (the visible set is centered as a group)
        mtp_node = next((n for n in state.blueprint.graph.nodes if n.type == "MTP"), None)
        rep_node = next(
            (n for n in state.blueprint.graph.nodes if n.type in ("Repeat", "Loop")), None
        )
        ty = y + box_h + int(14 * zoom)
        chip_w = int(238 * zoom)
        chip_h = int(30 * zoom)
        chips: list[tuple[str, bool, int]] = []
        if mtp_node is not None:
            on = float(mtp_node.params.get("weight", 0.0)) > 0
            n_extra = int(mtp_node.params.get("num_extra_heads", 2))
            on_off = ("开" if on else "关") if not is_en() else ("ON" if on else "OFF")
            lbl_mtp = f"MTP multi-token x{n_extra}  [{on_off}]" if is_en() else f"MTP 多词元预测 ×{n_extra}  [{on_off}]"
            chips.append((lbl_mtp, on, -10))
        if rep_node is not None:
            cap = float(rep_node.params.get("mod_capacity", 1.0))
            on = cap < 1.0
            on_off = ("开" if on else "关") if not is_en() else ("ON" if on else "OFF")
            lbl_mod = (
                f"MoD TARGET {int(cap * 100)}% / ACTUAL {_measured_rate_text(state)}  [{on_off}]"
                if is_en()
                else f"MoD 目标 {int(cap * 100)}% / 实测 {_measured_rate_text(state)}  [{on_off}]"
            )
            chips.append((lbl_mod, on, -11))
        if chips:
            chip_gap = int(16 * zoom)
            group_w = len(chips) * chip_w + (len(chips) - 1) * chip_gap
            bx = cx - group_w // 2
            for lbl, on, handler_id in chips:
                if is_amber:
                    c_fill = (42, 48, 28, 255) if on else (24, 27, 17, 255)
                    c_bord = success_color if on else border_subtle
                else:
                    c_fill = (52, 118, 86, 240) if on else (58, 66, 84, 235)
                    c_bord = (130, 220, 172, 255) if on else (126, 142, 168, 255)
                _draw_centered_box(bx, ty, chip_w, chip_h, lbl, c_fill, c_bord, fs_sm)
                clickable_rects.append((bx, ty, bx + chip_w, ty + chip_h, None, handler_id))
                bx += chip_w + chip_gap

    hit_rects = [
        (x1 + origin_x, y1 + origin_y, x2 + origin_x, y2 + origin_y, key, payload)
        for x1, y1, x2, y2, key, payload in clickable_rects
    ]
    _register_click_target("L0-tower", state, hit_rects, on_select_layer, on_selection_changed)

    # Layout-model box of the drawing at 1:1 (NOT the rendered canvas): a canvas that
    # filled the window, divided by the current zoom, made every Fit All shrink the view.
    _LAST_DIAGRAM_BOUNDS = Bounds(0.0, 0.0, float(layout_w), tower_design_height(state))

    # First click selects (highlight), a second click on the same layer dives.
    _bind_diagram_click(drawlist_tag, prefix="l0_tower_click")

    # Re-render once into a canvas that fills the host and centres the content (the
    # left-hand memory bridges / YOCO captions can extend past x=0 on a narrow window).
    _refit_drawlist(
        lambda: render_2d_diagram(
            parent_tag,
            state,
            zoom=zoom,
            on_select_layer=on_select_layer,
            on_selection_changed=on_selection_changed,
        ),
        layout_w=layout_w,
        layout_h=layout_h,
        kind="L0-tower",
        container_w=container_w,
        container_h=container_h,
    )


def render_module_internals(
    parent_tag: int | str,
    state: AppState,
    module_id: str,
    on_change: Callable[[], None],
    on_dive_l3: Callable[[str], None] | None = None,
    on_selection_changed: Callable[[], None] | None = None,
) -> None:
    """Level 2 view: internal configurable pipeline for Attention or MoE."""
    global _LAST_MODULE_BOUNDS
    _clear_children(parent_tag)
    container_w, container_h = _container_size(parent_tag)
    sg_id = state.nav_stack[-2][1] if len(state.nav_stack) >= 2 else "llama_block"
    sg = state.blueprint.subgraphs.get(sg_id)
    node = next((n for n in sg.nodes if n.id == module_id), None) if sg else None

    tok = get_tokens()
    is_amber = get_active_theme() == "amber"
    bg_canvas = tok["bg_canvas"]
    border_subtle = tok["border"]
    card_rounding = tok["card_rounding"]
    text_primary = tok["text_primary"]
    text_secondary = tok["text_secondary"]
    arrow_color = tok["arrow_color"]
    accent_color = tok["accent"]
    success_color = tok["success"]

    plain = state.plain_mode
    mod_title = {"attn": "注意力模块", "ffn": "前馈网络"}.get(module_id, module_id) if plain else module_id
    dpg.add_text(f"模块内部结构：{mod_title}" if plain else f"Level 2 模块内部：{module_id}", parent=parent_tag, color=accent_color)
    if on_dive_l3 is not None:
        dive_btn = dpg.add_button(
            label="查看底层算子图" if plain else "钻入 Level 3 张量代数图 (L3 VOP / TensorWrangle)",
            parent=parent_tag,
            user_data=module_id,
            callback=lambda s, a, u: on_dive_l3(u),
        )
        _safe_bind_theme(dive_btn, get_accent_button_theme())
    dpg.add_separator(parent=parent_tag)

    if node is None:
        dpg.add_text("未找到模块", parent=parent_tag)
        return

    if node.type == "Attention":
        mask_type = str(node.params.get("mask_type", "causal"))
        mechanism = str(node.params.get("mechanism", "sdpa"))
        raw_rope = str(node.params.get("rope_mode", "self"))
        rope_display = "standard" if raw_rope in ("self", "standard") else "none"
        qk_norm = bool(node.params.get("qk_norm", False))
        attn_mode = str(node.params.get("attn_mode", "self"))

        # B6: head counts are part of this panel, read-only (they are edited at L1
        # with proper int widgets).  A symbolic "$n_heads" resolves to GlobalConfig.
        def _effective_heads(raw: object, fallback: int) -> int:
            if isinstance(raw, str) and raw.startswith("$"):
                return max(1, int(fallback))
            try:
                return max(1, int(raw))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return max(1, int(fallback))

        gc = state.blueprint.global_config
        heads_eff = _effective_heads(node.params.get("n_heads", gc.n_heads), gc.n_heads)
        kv_heads_eff = _effective_heads(node.params.get("n_kv_heads", gc.n_kv_heads), gc.n_kv_heads)

        # Visual horizontal ImDrawList flowchart for Level 2 (horizontally centered)
        parent_w, _ = _parent_extent(parent_tag)
        layout_w = min(854, max(600, parent_w - 16))
        layout_h = 145
        drawlist_tag = _new_drawlist_tag("l2_attn_drawlist")

        def _draw_attn_flow() -> None:
            global _LAST_MODULE_BOUNDS
            _safe_delete(drawlist_tag)
            canvas_w, canvas_h, origin_x, origin_y = _drawlist_plan(layout_w, layout_h)
            _DRAW.reset((origin_x, origin_y))
            with dpg.drawlist(tag=drawlist_tag, width=canvas_w, height=canvas_h, parent=parent_tag):
                # The backdrop is canvas, not content: it is neither shifted nor measured.
                dpg.draw_rectangle((0, 0), (canvas_w, canvas_h), fill=bg_canvas, color=border_subtle, rounding=card_rounding, thickness=1)
                hint_txt = (
                    "提示：点击卡片选中，再次点击选中卡片可查看底层算子图"
                    if plain
                    else "Hint: click to select, click the selected card again to dive into Level 3"
                )
                _draw_text((16, 12), hint_txt, size=13, color=text_secondary if is_amber else (198, 210, 226, 255))

                mask_lbl = _MASK_TYPE_TO_ZH.get(mask_type, mask_type) if plain else mask_type
                rope_lbl = _ROPE_MODE_TO_ZH.get(rope_display, rope_display) if plain else rope_display
                mechanism_lbl = _MECHANISM_TO_ZH.get(mechanism, mechanism) if plain else mechanism
                core_lbl = f"{mechanism_lbl} / {mask_lbl}" if mechanism != "sdpa" else mask_lbl
                if is_amber:
                    cards = [
                        ("[01]\n" + ("输入" if plain else "输入 x"), (24, 27, 17, 255), border_subtle, 72),
                        ("[02]\nQKV 投影", (32, 34, 20, 255), border_subtle, 96),
                        (
                            "[03]\n" + ("QK 稳压" if (plain and qk_norm) else ("QK 稳压(略)" if plain else ("QK-Norm" if qk_norm else "QK-Norm(略)"))),
                            (30, 36, 22, 255) if qk_norm else (18, 20, 13, 220),
                            success_color if qk_norm else border_subtle,
                            96,
                        ),
                        (
                            f"[04] 位置编码\n({rope_lbl})" if plain else f"[04] RoPE\n({rope_display})",
                            (30, 36, 22, 255) if rope_display != "none" else (18, 20, 13, 220),
                            success_color if rope_display != "none" else border_subtle,
                            110,
                        ),
                        (f"[05] 核心注意力\n({core_lbl})" if plain else f"[05] SDPA\n({mechanism}:{mask_type})", (46, 38, 20, 255), accent_color, 132),
                        ("[06]\n" + ("输出投影" if plain else "Output 投影"), (32, 34, 20, 255), border_subtle, 98),
                        ("[07]\n输出", (46, 38, 20, 255), accent_color, 66),
                    ]
                else:
                    cards = [
                        ("输入" if plain else "输入 x", (66, 134, 202, 230), (132, 192, 248, 255), 72),
                        ("QKV 投影", (66, 134, 202, 230), (132, 192, 248, 255), 96),
                        (
                            "QK 稳压" if (plain and qk_norm) else ("QK 稳压\n(已跳过)" if plain else ("QK-Norm" if qk_norm else "QK-Norm\n(已跳过)")),
                            (72, 158, 148, 235) if qk_norm else (58, 66, 82, 130),
                            (136, 218, 208, 255) if qk_norm else (112, 122, 140, 160),
                            96,
                        ),
                        (
                            f"位置编码\n({rope_lbl})" if plain else f"RoPE\n({rope_display})",
                            (118, 156, 108, 235) if rope_display != "none" else (58, 66, 82, 130),
                            (174, 214, 158, 255) if rope_display != "none" else (112, 122, 140, 160),
                            110,
                        ),
                        (f"核心注意力\n({core_lbl})" if plain else f"SDPA 核心块\n({mechanism}:{mask_type})", (212, 126, 56, 240), (248, 182, 116, 255), 132),
                        ("输出投影" if plain else "Output 投影", (66, 134, 202, 230), (132, 192, 248, 255), 98),
                        ("输出", (212, 126, 56, 230), (248, 182, 116, 255), 66),
                    ]
                cgap = 24
                total_cards_w = sum(c[3] for c in cards) + cgap * (len(cards) - 1)
                cx_card = max(14, (layout_w - total_cards_w) // 2)
                cy_card = 50
                ch_card = 68
                hit_rects: list[tuple[float, float, float, float, str | None, object]] = []
                for c_idx, (c_lbl, c_fill, c_bord, cw) in enumerate(cards):
                    card_key = f"L2:{module_id}:card:{c_idx}"
                    card_selected = state.diagram_selected == card_key
                    draw_fill = _brighten(c_fill) if card_selected else c_fill
                    draw_bord = _selected_border(tok) if card_selected else c_bord
                    _draw_rectangle(
                        (cx_card, cy_card),
                        (cx_card + cw, cy_card + ch_card),
                        fill=draw_fill,
                        color=draw_bord,
                        rounding=card_rounding,
                        thickness=2 if card_selected else 1,
                    )
                    lines = c_lbl.split("\n")
                    for li, ln in enumerate(lines):
                        ty = cy_card + (24 if len(lines) == 1 else 14 + li * 20)
                        _draw_text((cx_card + 10, ty), ln, size=13, color=text_primary)
                    hit_rects.append(
                        (
                            cx_card + origin_x,
                            cy_card + origin_y,
                            cx_card + cw + origin_x,
                            cy_card + ch_card + origin_y,
                            card_key,
                            module_id,
                        )
                    )
                    if c_idx < len(cards) - 1:
                        _draw_arrow((cx_card + cw + cgap - 4, cy_card + ch_card // 2), (cx_card + cw + 2, cy_card + ch_card // 2), color=arrow_color, thickness=2, size=5)
                    cx_card += cw + cgap
                _register_click_target(
                    "L2-attention", state, hit_rects, on_dive_l3, on_selection_changed
                )
            _LAST_MODULE_BOUNDS = Bounds(0.0, 0.0, float(canvas_w), float(canvas_h))

        _draw_attn_flow()
        _refit_drawlist(
            _draw_attn_flow,
            layout_w=layout_w,
            layout_h=layout_h,
            kind="L2-attention",
            container_w=container_w,
            container_h=container_h,
            min_height=layout_h,
        )

        # First click selects the card (#FFD166), a second click on the same card dives.
        _bind_diagram_click(drawlist_tag, prefix="l2_attn_click")

        dpg.add_separator(parent=parent_tag)

        def _set_p(key: str, val: str | bool) -> None:
            if key == "attn_mode":
                state.set_attention_mode(module_id, str(val))
                on_change()
                return
            state.history.push(state.blueprint)
            node.params[key] = val
            state.recompute()
            on_change()

        def _set_mechanism(val: str) -> None:
            state.history.push(state.blueprint)
            node.params["mechanism"] = str(val)
            if str(val) == "linear":
                # The linear scan implements the causal prefix only; normalise the other
                # parameters instead of letting the GUI build a combination the compiler
                # and the exported runtime would refuse.  The change is reported in the
                # log and shown by the linear-mode note under the pickers.
                fixes = apply_linear_mechanism_constraints(node.type, node.params)
                if fixes:
                    changes = ", ".join(
                        f"{parameter}: {previous!r} -> {required!r}"
                        for parameter, previous, required in fixes
                    )
                    state.last_log = (
                        "mechanism='linear' 只实现因果前缀扫描；已自动调整 "
                        f"{changes}（依赖参数已改为受支持值）。"
                    )
            state.recompute()
            on_change()

        _mech_choices = [m for m in _mechanism_choices() if m in _MECHANISM_TO_ZH]
        if plain:
            dpg.add_combo(
                label="注意力机制",
                items=[_MECHANISM_TO_ZH[m] for m in _mech_choices],
                default_value=_MECHANISM_TO_ZH.get(mechanism, _MECHANISM_TO_ZH["sdpa"]),
                parent=parent_tag,
                callback=lambda s, a: _set_mechanism(_MECHANISM_FROM_ZH.get(a, "sdpa")),
            )
        else:
            dpg.add_combo(
                label="注意力机制 (mechanism)",
                items=_mech_choices,
                default_value=mechanism if mechanism in _mech_choices else "sdpa",
                parent=parent_tag,
                callback=lambda s, a: _set_mechanism(str(a)),
            )

        if plain:
            _mask_choices = _mask_type_choices()
            dpg.add_combo(
                label="注意力类型",
                items=list(_ATTN_MODE_TO_ZH.values()),
                default_value=_ATTN_MODE_TO_ZH.get(attn_mode, "自注意力"),
                parent=parent_tag,
                callback=lambda s, a: _set_p("attn_mode", _ATTN_MODE_FROM_ZH.get(a, "self")),
            )
            if mechanism == "linear":
                dpg.add_text(
                    "注意力模式 (mask_type): causal — 线性机制只实现因果前缀扫描；"
                    "不兼容的 attn_mode/attn_softcap 会自动改为 self/0 并在日志中显示更改",
                    parent=parent_tag,
                    color=(210, 150, 120),
                    wrap=460,
                )
            else:
                _mask_combo = dpg.add_combo(
                    label="注意力模式",
                    items=[_MASK_TYPE_TO_ZH[v] for v in _mask_choices],
                    default_value=_MASK_TYPE_TO_ZH.get(mask_type, "全局因果"),
                    parent=parent_tag,
                    callback=lambda s, a: _set_p("mask_type", _MASK_TYPE_FROM_ZH.get(a, "causal")),
                )
                if _mask_type_hidden_note():
                    with dpg.tooltip(_mask_combo):
                        dpg.add_text(_mask_type_hidden_note(), wrap=460)
            dpg.add_combo(
                label="位置编码",
                items=list(_ROPE_MODE_TO_ZH.values()),
                default_value=_ROPE_MODE_TO_ZH.get(rope_display, "标准旋转编码"),
                parent=parent_tag,
                callback=lambda s, a: _set_p("rope_mode", "self" if _ROPE_MODE_FROM_ZH.get(a, "standard") == "standard" else "none"),
            )
            dpg.add_checkbox(
                label="启用 QK 数值稳压",
                default_value=qk_norm,
                parent=parent_tag,
                callback=lambda s, a: _set_p("qk_norm", bool(a)),
            )
            dpg.add_checkbox(
                label="启用值残差（V_l = V_l + λ·V_1，ResFormer）",
                default_value=bool(node.params.get("value_residual", False)),
                parent=parent_tag,
                callback=lambda s, a: _set_p("value_residual", bool(a)),
            )
            dpg.add_input_float(
                label="分数软截断 cap（0=关闭）",
                default_value=float(node.params.get("attn_softcap", 0.0)),
                step=5.0,
                min_value=0.0,
                max_value=100.0,
                min_clamped=True,
                max_clamped=True,
                parent=parent_tag,
                callback=lambda s, a: _set_p("attn_softcap", round(float(a), 2)),
            )
        else:
            dpg.add_combo(
                label="注意力类型 (attn_mode)",
                items=["self", "cross"],
                default_value=attn_mode,
                parent=parent_tag,
                callback=lambda s, a: _set_p("attn_mode", a),
            )
            if mechanism == "linear":
                dpg.add_text(
                    "注意力模式 (mask_type): causal — 线性机制只实现因果前缀扫描；"
                    "不兼容的 attn_mode/attn_softcap 会自动改为 self/0 并在日志中显示更改",
                    parent=parent_tag,
                    color=(210, 150, 120),
                    wrap=460,
                )
            else:
                _mask_combo = dpg.add_combo(
                    label="注意力模式 (mask_type)",
                    items=_mask_type_choices(),
                    default_value=mask_type,
                    parent=parent_tag,
                    callback=lambda s, a: _set_p("mask_type", a),
                )
                if _mask_type_hidden_note():
                    with dpg.tooltip(_mask_combo):
                        dpg.add_text(_mask_type_hidden_note(), wrap=460)
            dpg.add_combo(
                label="RoPE 位置编码 (rope_mode)",
                items=["standard", "none"],
                default_value=rope_display,
                parent=parent_tag,
                callback=lambda s, a: _set_p("rope_mode", "self" if a == "standard" else "none"),
            )
            dpg.add_checkbox(
                label="启用 QK-Norm",
                default_value=qk_norm,
                parent=parent_tag,
                callback=lambda s, a: _set_p("qk_norm", bool(a)),
            )
            dpg.add_checkbox(
                label="启用值残差 (ResFormer: V_l = V_l + λ·V_1)",
                default_value=bool(node.params.get("value_residual", False)),
                parent=parent_tag,
                callback=lambda s, a: _set_p("value_residual", bool(a)),
            )
            dpg.add_input_float(
                label="注意力分数软截断 cap（0=关闭，Gemma-2 常用 30/50）",
                default_value=float(node.params.get("attn_softcap", 0.0)),
                step=5.0,
                min_value=0.0,
                max_value=100.0,
                min_clamped=True,
                max_clamped=True,
                parent=parent_tag,
                callback=lambda s, a: _set_p("attn_softcap", round(float(a), 2)),
            )

        dpg.add_text(
            (
                f"注意力头数 n_heads = {heads_eff}    |    KV 分组头数 n_kv_heads = {kv_heads_eff}（L1 可编辑，此处只读）"
                if not is_en()
                else f"n_heads = {heads_eff}    |    n_kv_heads = {kv_heads_eff} (edit at L1; read-only here)"
            ),
            parent=parent_tag,
            color=text_secondary,
        )

        _render_explainer_card(
            parent_tag,
            "工作原理科普：注意力模块如何“读懂上下文”？",
            [
                "• 注意力模块会让句子里的每个词去“回头看”前面的词，找出最相关的信息并加权汇总，从而理解代词指代与前后文逻辑。",
                "• 切换到「局部滑窗」可大幅降低超长文本的显存占用；开启「QK 数值稳压」则能让深层网络训练更平稳、不易梯度爆炸。",
                "• 「双向注意力」是非因果实验选项：它会让 token 看到未来，只适合编码器/前缀模块，导出时会给出警告。",
            ],
        )
    elif node.type == "SwiGLU":
        mult = float(node.params.get("mult", 2.6667))
        parent_w, _ = _parent_extent(parent_tag)
        layout_w = min(854, max(600, parent_w - 16))
        layout_h = 190
        drawlist_tag = _new_drawlist_tag("l2_ffn_drawlist")

        def _draw_ffn_flow() -> None:
            global _LAST_MODULE_BOUNDS
            _safe_delete(drawlist_tag)
            canvas_w, canvas_h, origin_x, origin_y = _drawlist_plan(layout_w, layout_h)
            _DRAW.reset((origin_x, origin_y))
            ox = (layout_w - 810) // 2 - 16
            with dpg.drawlist(tag=drawlist_tag, width=canvas_w, height=canvas_h, parent=parent_tag):
                dpg.draw_rectangle((0, 0), (canvas_w, canvas_h), fill=bg_canvas, color=border_subtle, rounding=card_rounding, thickness=1)
                ffn_hint = "双路门控加工流（提示：点击选中，再次点击选中卡片可查看底层算子图）" if plain else "SwiGLU dual-gate flow (click to select, click the selected box again to dive into Level 3)"
                _draw_text((16, 12), ffn_hint, size=13, color=text_secondary if is_amber else (198, 210, 226, 255))

                if is_amber:
                    f_in, b_in = (24, 27, 17, 255), border_subtle
                    f_proj, b_proj = (32, 34, 20, 255), border_subtle
                    f_act, b_act = (30, 36, 22, 255), success_color
                    f_mul, b_mul = (42, 34, 20, 255), accent_color
                    f_out, b_out = (46, 38, 20, 255), accent_color
                else:
                    f_in, b_in = (66, 134, 202, 230), (132, 192, 248, 255)
                    f_proj, b_proj = (66, 134, 202, 230), (132, 192, 248, 255)
                    f_act, b_act = (118, 156, 108, 235), (174, 214, 158, 255)
                    f_mul, b_mul = (158, 92, 188, 235), (214, 154, 238, 255)
                    f_out, b_out = (212, 126, 56, 230), (248, 182, 116, 255)

                # The seven pipeline boxes are individually selectable (first click
                # selects + highlights, a second click on that box dives to Level 3).
                ffn_boxes = [
                    ("in", 16 + ox, 86, 76, 48, "输入" if plain else "输入 x", f_in, b_in),
                    ("gate", 130 + ox, 42, 110, 46, "门控投影" if plain else "Gate 投影", f_proj, b_proj),
                    ("act", 276 + ox, 42, 110, 46, "平滑激活" if plain else "SiLU 激活", f_act, b_act),
                    ("up", 196 + ox, 128, 120, 46, "升维投影" if plain else "Up 投影", f_proj, b_proj),
                    ("mul", 432 + ox, 86, 126, 48, "门控相乘" if plain else "逐元素相乘 Mul", f_mul, b_mul),
                    ("down", 596 + ox, 86, 116, 48, "降维投影" if plain else "Down 投影", f_proj, b_proj),
                    ("out", 750 + ox, 86, 76, 48, "输出", f_out, b_out),
                ]
                hit_rects: list[tuple[float, float, float, float, str | None, object]] = []
                for box_id, bx, by, bw, bh, b_lbl, b_fill, b_bord in ffn_boxes:
                    card_key = f"L2:{module_id}:box:{box_id}"
                    card_selected = state.diagram_selected == card_key
                    _draw_centered_box(
                        bx,
                        by,
                        bw,
                        bh,
                        b_lbl,
                        _brighten(b_fill) if card_selected else b_fill,
                        _selected_border(tok) if card_selected else b_bord,
                        13,
                        thickness=2 if card_selected else 1,
                    )
                    hit_rects.append(
                        (
                            bx + origin_x,
                            by + origin_y,
                            bx + bw + origin_x,
                            by + bh + origin_y,
                            card_key,
                            module_id,
                        )
                    )
                _register_click_target("L2-ffn", state, hit_rects, on_dive_l3, on_selection_changed)

                # Arrows
                _draw_arrow((128 + ox, 65), (94 + ox, 102), color=arrow_color, thickness=2, size=5)
                _draw_arrow((194 + ox, 151), (94 + ox, 118), color=arrow_color, thickness=2, size=5)
                _draw_arrow((274 + ox, 65), (242 + ox, 65), color=arrow_color, thickness=2, size=5)
                _draw_arrow((430 + ox, 102), (388 + ox, 65), color=arrow_color, thickness=2, size=5)
                _draw_arrow((430 + ox, 118), (318 + ox, 151), color=arrow_color, thickness=2, size=5)
                _draw_arrow((594 + ox, 110), (560 + ox, 110), color=arrow_color, thickness=2, size=5)
                _draw_arrow((748 + ox, 110), (714 + ox, 110), color=arrow_color, thickness=2, size=5)
            _LAST_MODULE_BOUNDS = Bounds(0.0, 0.0, float(canvas_w), float(canvas_h))

        _draw_ffn_flow()
        _refit_drawlist(
            _draw_ffn_flow,
            layout_w=layout_w,
            layout_h=layout_h,
            kind="L2-ffn",
            container_w=container_w,
            container_h=container_h,
            min_height=layout_h,
        )

        # First click selects a box, a second click on the same box dives to Level 3.
        _bind_diagram_click(drawlist_tag, prefix="l2_ffn_click")

        dpg.add_separator(parent=parent_tag)

        def _set_mult(val: float) -> None:
            state.history.push(state.blueprint)
            node.params["mult"] = max(0.5, round(float(val), 4))
            state.recompute()
            on_change()

        dpg.add_input_float(
            label="隐藏层倍率" if plain else "隐藏层倍率 (mult)",
            default_value=mult,
            step=0.25,
            min_value=0.5,
            max_value=8.0,
            min_clamped=True,
            max_clamped=True,
            width=200,
            parent=parent_tag,
            callback=lambda s, a: _set_mult(a),
        )

        _render_explainer_card(
            parent_tag,
            "工作原理科普：前馈网络如何“加工与存储知识”？",
            [
                "• 前馈网络像一座双路门控加工厂：一路负责把特征放大展开，另一路充当“智能阀门”决定放行哪些有用信号，最后再压缩回原始维度。",
                "• 调大「隐藏层倍率」会增加知识容量与表达能力，但参数量和计算量也会同步上升；调小则更轻快省显存。",
            ],
        )
    elif node.type == "MoE":
        num_experts = int(node.params.get("num_experts", 8))
        top_k = int(node.params.get("top_k", 2))
        mult = float(node.params.get("mult", 2.6667))
        shared_exp = bool(node.params.get("shared_expert", False))

        parent_w, _ = _parent_extent(parent_tag)
        layout_w = min(854, max(600, parent_w - 16))
        layout_h = 165
        drawlist_tag = _new_drawlist_tag("l2_moe_drawlist")

        def _draw_moe_flow() -> None:
            global _LAST_MODULE_BOUNDS
            _safe_delete(drawlist_tag)
            canvas_w, canvas_h, origin_x, origin_y = _drawlist_plan(layout_w, layout_h)
            _DRAW.reset((origin_x, origin_y))
            with dpg.drawlist(tag=drawlist_tag, width=canvas_w, height=canvas_h, parent=parent_tag):
                dpg.draw_rectangle((0, 0), (canvas_w, canvas_h), fill=bg_canvas, color=border_subtle, rounding=card_rounding, thickness=1)
                _draw_text((16, 12), "提示：多专家路由分工流（点击选中，再次点击选中卡片可查看底层算子图）", size=13, color=text_secondary if is_amber else (198, 210, 226, 255))

                if is_amber:
                    cards = [
                        ("[01]\n输入", (24, 27, 17, 255), border_subtle, 74),
                        (f"[02] 路由器\n(选 {top_k}/{num_experts})", (46, 32, 20, 255), accent_color, 116),
                        (f"[03] 专家池\n(共 {num_experts} 位)", (34, 34, 22, 255), border_subtle, 124),
                        (
                            "共享专家\n(Sigmoid 门控)" if (shared_exp and bool(node.params.get("shared_expert_gate", True))) else ("共享专家\n(直接相加)" if shared_exp else "共享专家\n(未启用)"),
                            (30, 38, 22, 255) if shared_exp else (18, 20, 13, 220),
                            success_color if shared_exp else border_subtle,
                            118,
                        ),
                        ("[05]\n加权汇合", (32, 34, 20, 255), border_subtle, 96),
                        ("[06]\n输出", (46, 38, 20, 255), accent_color, 74),
                    ]
                else:
                    cards = [
                        ("输入", (55, 115, 175, 220), (120, 175, 235, 255), 74),
                        (f"路由器\n(选 {top_k}/{num_experts})", (176, 68, 88, 230), (235, 130, 150, 255), 116),
                        (f"专家池\n(共 {num_experts} 位)", (145, 75, 165, 235), (205, 140, 225, 255), 124),
                        (
                            "共享专家\n(Sigmoid 门控)" if (shared_exp and bool(node.params.get("shared_expert_gate", True))) else ("共享专家\n(直接相加)" if shared_exp else "共享专家\n(未启用)"),
                            (66, 146, 86, 230) if shared_exp else (55, 60, 70, 110),
                            (125, 210, 145, 255) if shared_exp else (110, 115, 125, 140),
                            118,
                        ),
                        ("加权汇合", (102, 108, 124, 230), (165, 175, 195, 255), 96),
                        ("输出", (185, 105, 45, 220), (240, 170, 100, 255), 74),
                    ]
                total_cw = sum(c[3] for c in cards) + 28 * (len(cards) - 1)
                cx_c = max(14, (layout_w - total_cw) // 2)
                hit_rects: list[tuple[float, float, float, float, str | None, object]] = []
                for c_idx, (c_lbl, c_fill, c_bord, cw) in enumerate(cards):
                    card_key = f"L2:{module_id}:card:{c_idx}"
                    card_selected = state.diagram_selected == card_key
                    _draw_rectangle(
                        (cx_c, 54),
                        (cx_c + cw, 122),
                        fill=_brighten(c_fill) if card_selected else c_fill,
                        color=_selected_border(tok) if card_selected else c_bord,
                        rounding=card_rounding,
                        thickness=2 if card_selected else 1,
                    )
                    lines = c_lbl.split("\n")
                    for li, ln in enumerate(lines):
                        ty = 76 if len(lines) == 1 else 66 + li * 20
                        _draw_text((cx_c + 12, ty), ln, size=13, color=text_primary if is_amber else (245, 248, 255, 255))
                    hit_rects.append(
                        (cx_c + origin_x, 54 + origin_y, cx_c + cw + origin_x, 122 + origin_y, card_key, module_id)
                    )
                    if c_idx < len(cards) - 1:
                        _draw_arrow((cx_c + cw + 24, 88), (cx_c + cw + 2, 88), color=arrow_color, thickness=2, size=5)
                    cx_c += cw + 28
                _register_click_target("L2-moe", state, hit_rects, on_dive_l3, on_selection_changed)
            _LAST_MODULE_BOUNDS = Bounds(0.0, 0.0, float(canvas_w), float(canvas_h))

        _draw_moe_flow()
        _refit_drawlist(
            _draw_moe_flow,
            layout_w=layout_w,
            layout_h=layout_h,
            kind="L2-moe",
            container_w=container_w,
            container_h=container_h,
            min_height=layout_h,
        )

        # First click selects a card, a second click on the same card dives to Level 3.
        _bind_diagram_click(drawlist_tag, prefix="l2_moe_click")

        dpg.add_separator(parent=parent_tag)

        def _set_moe(key: str, val) -> None:
            state.history.push(state.blueprint)
            node.params[key] = val
            state.recompute()
            on_change()

        dpg.add_input_int(label="专家总数" if plain else "num_experts", default_value=num_experts, min_value=2, max_value=64, min_clamped=True, max_clamped=True, parent=parent_tag, callback=lambda s, a: _set_moe("num_experts", max(2, int(a))))
        dpg.add_input_int(label="每次激活专家数" if plain else "top_k", default_value=top_k, min_value=1, max_value=16, min_clamped=True, max_clamped=True, parent=parent_tag, callback=lambda s, a: _set_moe("top_k", max(1, min(int(a), int(node.params.get("num_experts", 8))))))
        dpg.add_input_float(label="专家容量倍率" if plain else "mult", default_value=mult, step=0.25, min_value=0.5, max_value=8.0, min_clamped=True, max_clamped=True, parent=parent_tag, callback=lambda s, a: _set_moe("mult", round(float(a), 4)))
        dpg.add_checkbox(label="启用共享专家（Qwen2-MoE / DeepSeekMoE 风格）" if plain else "shared_expert", default_value=shared_exp, parent=parent_tag, callback=lambda s, a: _set_moe("shared_expert", bool(a)))
        dpg.add_checkbox(label="共享专家门控 Sigmoid（Qwen2-MoE 有 / DeepSeekMoE 无）" if plain else "shared_expert_gate", default_value=bool(node.params.get("shared_expert_gate", True)), parent=parent_tag, callback=lambda s, a: _set_moe("shared_expert_gate", bool(a)))
    else:
        dpg.add_text(f"模块类型: {node.type}，当前参数: {node.params}", parent=parent_tag)
