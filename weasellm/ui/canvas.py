"""Interactive DearPyGui node_editor canvas with Plain/Geek mode, soft grid, and left-to-right flow.

Zoom/pan is applied in *viewport space* (``screen = padding + (graph + pan) * zoom``):
node positions stored in the blueprint are never scaled, and the camera never resizes
the host container - the node editor fills its layout slot and only the node positions
move, so a Frame Selected / Fit All can never shrink the workspace around it.
"""

from __future__ import annotations

import time
from typing import Callable

import dearpygui.dearpygui as dpg

from weasellm.registry.nodes import NODE_REGISTRY, resolve_node_ports
from weasellm.schema import ArchBlueprint, NodeType, SymbolicDim, TensorShape
from weasellm.ui.i18n import is_en
from weasellm.ui.state import AppState
from weasellm.ui.theme import (
    get_accent_button_theme,
    get_active_theme,
    get_node_theme,
    get_soft_grid_theme,
    get_tokens,
)
from weasellm.ui.viewport import (
    Bounds,
    CanvasPlacement,
    Rect,
    Viewport,
    bounds_from_rects,
    graph_content_bounds,
    selection_bounds,
)

_LIVE_EDITOR_ID: int | str | None = None
_LIVE_NODE_TAGS: dict[str, tuple[int | str, float]] = {}
_LIVE_TAG_TO_NODE_ID: dict[int | str, str] = {}
_LIVE_GRAPH_KEY: str | None = None
_LIVE_PORT_TAGS: dict[str, int | str] = {}
_LIVE_NODE_SIZES: dict[tuple[str, str], tuple[float, float]] = {}
_LIVE_PLACEMENT: CanvasPlacement | None = None
_LIVE_CANVAS_SIZE: tuple[float, float] = (0.0, 0.0)
_LIVE_VIEW_SIZE: tuple[float, float] = (0.0, 0.0)
_LIVE_DIVE_TARGETS: dict[str, str] = {}
_LIVE_JUMP: Callable[[str], None] | None = None
#: widget position we drew each node at, and the placement used at that moment.
#: A node counts as dragged only when its widget moved away from this baseline.
_LIVE_DRAWN_POS: dict[str, tuple[float, float]] = {}
#: pinned position of the synthetic terminal node, per graph (so adding nodes does
#: not push it around).
_LIVE_PORT_POS: dict[tuple[str, str], tuple[float, float]] = {}
_LIVE_DRAWN_PLACEMENT: CanvasPlacement | None = None

#: A second click on the same already-selected node within this window dives in.
DIVE_DOUBLE_CLICK_WINDOW = 0.45
_CLICK_STATE: dict[str, object] = {"node_id": None, "time": 0.0}

_PORT_SIZES = {"__in__": (196.0, 116.0), "__out__": (168.0, 96.0)}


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


def _safe_delete(tag) -> None:
    if not _item_alive(tag):
        return
    try:
        dpg.delete_item(tag)
    except Exception:  # noqa: BLE001 - already gone
        pass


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


def _graph_nodes(blueprint: ArchBlueprint, graph_key: str):
    if graph_key == "root":
        return blueprint.graph.nodes, blueprint.graph.edges
    try:
        if graph_key.startswith("L3:"):
            sg = blueprint.l3_graphs[graph_key[3:]]
        else:
            sg = blueprint.subgraphs[graph_key]
    except KeyError:
        return [], []
    return sg.nodes, sg.edges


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


def sync_node_positions(blueprint: ArchBlueprint) -> None:
    """Persist dragged node positions back into the blueprint (inverse viewport transform).

    Only a node the *user actually moved* is written back.  The canvas rounds its
    placement to whole pixels, so re-deriving every position on every rebuild would
    drift the author's graph coordinates a little on each zoom / fit / resize (the
    camera must never mutate graph space).
    """
    if _LIVE_GRAPH_KEY is None or not _LIVE_NODE_TAGS or _LIVE_PLACEMENT is None:
        return
    nodes, _edges = _graph_nodes(blueprint, _LIVE_GRAPH_KEY)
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


def get_selected_node_ids() -> list[str]:
    """Return node_ids currently selected in the active dpg.node_editor."""
    if _LIVE_EDITOR_ID is None or not dpg.does_item_exist(_LIVE_EDITOR_ID):
        return []
    try:
        selected = dpg.get_selected_nodes(_LIVE_EDITOR_ID) or []
    except Exception:  # noqa: BLE001 - the id was recycled by another widget type
        return []
    return [_LIVE_TAG_TO_NODE_ID[t] for t in selected if t in _LIVE_TAG_TO_NODE_ID]


def clear_live_canvas() -> None:
    """Forget the node canvas that was replaced by a diagram view (L0 overview / L2).

    DearPyGui recycles item ids, so keeping a stale editor id around makes
    ``get_selected_nodes`` fail with ``[1002] Incompatible type`` after the canvas is
    torn down.  Node sizes are kept (``_LIVE_NODE_SIZES``) so Fit All stays accurate.
    """
    global _LIVE_EDITOR_ID, _LIVE_GRAPH_KEY, _LIVE_PLACEMENT, _LIVE_CANVAS_SIZE
    _LIVE_EDITOR_ID = None
    _LIVE_GRAPH_KEY = None
    _LIVE_PLACEMENT = None
    _LIVE_CANVAS_SIZE = (0.0, 0.0)
    _LIVE_NODE_TAGS.clear()
    _LIVE_DRAWN_POS.clear()
    _LIVE_TAG_TO_NODE_ID.clear()
    _LIVE_PORT_TAGS.clear()
    _LIVE_DIVE_TARGETS.clear()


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
    """Graph-space positions of the synthetic input/output port nodes."""
    in_y = 200.0 if graph_key.startswith("L3:") else 185.0
    in_pos = (12.0, in_y)
    # The terminal node is placed once per graph and then pinned: deriving it from the
    # current node count / max x made it jump right every time a node was added.
    cached = _LIVE_PORT_POS.get((graph_key, "out"))
    if cached is not None:
        return in_pos, cached
    max_x = max((p[0] for p in positions.values()), default=550.0)
    out_x = int(max_x + (150 if graph_key.startswith("L3:") else 125))
    out_pos = (float(out_x), in_y)
    _LIVE_PORT_POS[(graph_key, "out")] = out_pos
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
    on_add_node: Callable[[NodeType], None] | None = None,
    allowed_node_types: list[str] | None = None,
    on_delete_selected: Callable[[], None] | None = None,
    on_undo: Callable[[], None] | None = None,
    on_redo: Callable[[], None] | None = None,
    on_fit_all: Callable[[], None] | None = None,
    on_frame_selected: Callable[[], None] | None = None,
    on_reset_view: Callable[[], None] | None = None,
) -> None:
    """Populate a dpg.node_editor with left-to-right flow, soft grid, and Plain/Geek mode."""
    global _LIVE_EDITOR_ID, _LIVE_GRAPH_KEY, _LIVE_PLACEMENT, _LIVE_CANVAS_SIZE, _LIVE_VIEW_SIZE, _LIVE_JUMP
    sync_node_positions(blueprint)
    _capture_live_sizes()
    _LIVE_NODE_TAGS.clear()
    _LIVE_TAG_TO_NODE_ID.clear()
    _LIVE_PORT_TAGS.clear()
    _LIVE_DIVE_TARGETS.clear()
    _LIVE_EDITOR_ID = None
    _LIVE_GRAPH_KEY = graph_key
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
            if on_graph_change is not None:
                on_graph_change()

    def _on_delink(sender: int | str, app_data: int | str) -> None:
        eid = link_to_edge_id.pop(app_data, None)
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

    def _screen(pos: tuple[float, float]) -> list[int]:
        sx, sy = placement.place(pos)
        return [int(round(sx)), int(round(sy))]

    if graph_key != "root":
        hint = (
            "拖拽端口连线 · 滚轮 缩放 · Alt+中键 平移 · F 聚焦选中 · A 适配全图 · Home 重置视图 · 双击已选节点钻入 · U 返回上一级"
            if not is_en()
            else "Drag ports to link · Wheel zoom · Alt+Middle pan · F frame · A fit all · Home reset · Double-click a selected node to dive · U to go up"
        )
    else:
        hint = (
            "滚轮 缩放 (以鼠标为中心) · Alt+中键 平移 · F 聚焦选中 · A 适配全图 · Home 重置视图"
            if not is_en()
            else "Wheel zooms at the cursor · Alt+Middle pan · F frame selected · A fit all · Home reset view"
        )
    dpg.add_text(hint, parent=parent_tag, color=tok["text_secondary"])

    # The built-in minimap overlays the bottom-right of the canvas and covers
    # real node ports on these compact graphs, so it is intentionally omitted.
    with dpg.node_editor(
        parent=parent_tag,
        minimap=False,
        width=-1,
        height=-1,
        callback=_on_link,
        delink_callback=_on_delink,
    ) as editor_id:
        _safe_bind_theme(editor_id, get_soft_grid_theme())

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
                shp = "" if plain_mode else out_shape_by_port.get(f"in:{p}", "")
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
            if node.type == "Repeat":
                raw_t = node.params.get("times", n_layers_val)
                t_val = n_layers_val if raw_t == "$n_layers" else raw_t
                shared = bool(node.params.get("share_weights", False))
                if is_en():
                    label = f"{plain} (shared x{t_val})" if shared else f"{plain} (x{t_val} layers)"
                elif plain_mode:
                    label = f"{plain} (↻ 循环 {t_val} 次)" if shared else f"{plain} (× {t_val} 层)"
                else:
                    mode = "共享循环" if shared else "展开堆叠"
                    label = f"{plain} (Repeat x{t_val} [{mode}])"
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
                _safe_bind_theme(nid_tag, get_node_theme(node.type, shared_weight=is_shared_weight))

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

                if plain_mode:
                    desc = _PLAIN_DESCS.get(node.type, "")
                    if node.type == "Repeat":
                        desc = "共享同一组参数反复思考" if node.params.get("share_weights", False) else "双击可查看内部结构"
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
                if is_shared_weight and isinstance(wb, dict):
                    wb_mode = str(wb.get("mode", "unique"))
                    tech_badges.append((f"SHARED ({wb_mode})", (164, 181, 121, 255)))
                if float(node.params.get("mod_capacity", 1.0)) < 1.0:
                    cap_val = float(node.params.get("mod_capacity", 1.0))
                    tech_badges.append((f"MoD TARGET {cap_val:.2f}", tok["accent"]))
                for b_txt, b_col in tech_badges:
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
                        dpg.add_text(b_txt, color=b_col)

                for p in in_p:
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input) as aid:
                        dpg.add_text(_plain_port(p, plain_mode))
                        attr_tags[f"{node.id}:{p}"] = aid
                        tag_to_port[aid] = f"{node.id}:{p}"
                for p in out_p:
                    shp = "" if plain_mode else out_shape_by_port.get(f"{node.id}:{p}", "")
                    p_disp = _plain_port(p, plain_mode)
                    txt = p_disp + (f"  {shp}" if shp else "")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output) as aid:
                        dpg.add_text(txt, color=tok["accent"] if shp else tok["text_primary"])
                        attr_tags[f"{node.id}:{p}"] = aid
                        tag_to_port[aid] = f"{node.id}:{p}"

                if on_jump_subgraph is not None and not graph_key.startswith("L3:"):
                    if node.type in ("Attention", "MoE", "SwiGLU"):
                        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
                            btn_dive = dpg.add_button(
                                label="查看内部 →" if plain_mode else "Level 2 →",
                                user_data=node.id,
                                callback=lambda s, a, u: on_jump_subgraph(u),
                            )
                            _safe_bind_theme(btn_dive, get_accent_button_theme())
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

    _LIVE_EDITOR_ID = editor_id

    # Right-click context menu on the canvas container (node_editor itself rejects mvClickedHandler)
    ctx_tag = "canvas_context_menu"
    _safe_delete(ctx_tag)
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
    # Explicit width: with `autosize=True` the popup animated from wide to narrow on its
    # first frames, which looked like a glitch.
    with dpg.window(tag=ctx_tag, popup=True, show=False, no_title_bar=True, no_resize=True, autosize=False, width=260):
        if on_add_node is not None:
            with dpg.menu(label="添加节点" if plain_mode else "Add Node"):
                if not addable:
                    dpg.add_menu_item(label="本层无可用节点" if plain_mode else "no node available here", enabled=False)
                for nt in addable:
                    lbl = _PLAIN_NAMES.get(nt, nt) if plain_mode else nt
                    dpg.add_menu_item(
                        label=lbl,
                        user_data=nt,
                        callback=lambda s, a, u: (dpg.configure_item(ctx_tag, show=False), on_add_node(u)),
                    )
        if on_delete_selected is not None:
            dpg.add_menu_item(
                label="删除选中节点 (Delete)" if plain_mode else "Delete Selected (Del)",
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_delete_selected()),
            )
        dpg.add_separator()
        if on_fit_all is not None:
            dpg.add_menu_item(
                label="适配全图 (Fit All)" if plain_mode else "Fit All",
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_fit_all()),
            )
        if on_frame_selected is not None:
            dpg.add_menu_item(
                label="聚焦选中 (Frame Selected)" if plain_mode else "Frame Selected",
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_frame_selected()),
            )
        if on_reset_view is not None:
            dpg.add_menu_item(
                label="重置视图 (Reset View)" if plain_mode else "Reset View",
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_reset_view()),
            )
        if on_undo is not None or on_redo is not None:
            dpg.add_separator()
        if on_undo is not None:
            dpg.add_menu_item(
                label="撤销" if plain_mode else "Undo",
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_undo()),
            )
        if on_redo is not None:
            dpg.add_menu_item(
                label="重做" if plain_mode else "Redo",
                callback=lambda: (dpg.configure_item(ctx_tag, show=False), on_redo()),
            )

    try:
        from weasellm.ui.theme import get_compact_panel_theme

        if _item_alive(ctx_tag):
            dpg.bind_item_theme(ctx_tag, get_compact_panel_theme())
    except Exception:  # noqa: BLE001 - cosmetics must never break a frame
        pass

    def _open_ctx() -> None:
        pos = dpg.get_mouse_pos(local=False)
        if pos and pos[0] < 920 and _item_alive(ctx_tag):
            _safe_configure(ctx_tag, show=True, pos=[int(pos[0]), int(pos[1])])

    ctx_hr = "canvas_ctx_handler_reg"
    _safe_delete(ctx_hr)
    with dpg.handler_registry(tag=ctx_hr):
        dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Right, callback=lambda: _open_ctx())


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
    "render_node_canvas",
    "sync_node_positions",
    "capture_live_sizes",
    "get_selected_node_ids",
    "get_canvas_viewport",
    "get_canvas_size",
    "get_canvas_placement",
    "get_canvas_origin",
    "get_canvas_content_bounds",
    "get_canvas_selection_bounds",
    "graph_layout_positions",
    "graph_port_positions",
    "hit_test_node",
    "handle_canvas_click",
    "reset_click_state",
    "clear_live_canvas",
]
