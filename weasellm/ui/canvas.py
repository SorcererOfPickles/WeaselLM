"""Interactive DearPyGui node_editor canvas with Plain/Geek mode, soft grid, and left-to-right flow."""

from __future__ import annotations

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

_LIVE_EDITOR_ID: int | str | None = None
_LIVE_NODE_TAGS: dict[str, tuple[int | str, float]] = {}
_LIVE_TAG_TO_NODE_ID: dict[int | str, str] = {}
_LIVE_GRAPH_KEY: str | None = None


def sync_node_positions(blueprint: ArchBlueprint) -> None:
    """Persist dragged node positions back into blueprint before re-rendering/zooming."""
    if _LIVE_GRAPH_KEY is None or not _LIVE_NODE_TAGS:
        return
    if _LIVE_GRAPH_KEY == "root":
        nodes = blueprint.graph.nodes
    elif _LIVE_GRAPH_KEY.startswith("L3:"):
        sg = blueprint.l3_graphs.get(_LIVE_GRAPH_KEY[3:])
        nodes = sg.nodes if sg else []
    else:
        sg = blueprint.subgraphs.get(_LIVE_GRAPH_KEY)
        nodes = sg.nodes if sg else []
    node_map = {n.id: n for n in nodes}
    for nid, (tag, z) in list(_LIVE_NODE_TAGS.items()):
        if nid in node_map and dpg.does_item_exist(tag):
            pos = dpg.get_item_pos(tag)
            if pos and z > 0:
                node_map[nid].position = (round(pos[0] / z, 1), round(pos[1] / z, 1))


def get_selected_node_ids() -> list[str]:
    """Return node_ids currently selected in the active dpg.node_editor."""
    if _LIVE_EDITOR_ID is None or not dpg.does_item_exist(_LIVE_EDITOR_ID):
        return []
    selected = dpg.get_selected_nodes(_LIVE_EDITOR_ID) or []
    return [_LIVE_TAG_TO_NODE_ID[t] for t in selected if t in _LIVE_TAG_TO_NODE_ID]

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
    on_add_node: Callable[[NodeType], None] | None = None,
    on_delete_selected: Callable[[], None] | None = None,
    on_undo: Callable[[], None] | None = None,
    on_redo: Callable[[], None] | None = None,
) -> None:
    """Populate a dpg.node_editor with left-to-right flow, soft grid, and Plain/Geek mode."""
    global _LIVE_EDITOR_ID, _LIVE_GRAPH_KEY
    sync_node_positions(blueprint)
    _LIVE_NODE_TAGS.clear()
    _LIVE_TAG_TO_NODE_ID.clear()
    _LIVE_EDITOR_ID = None
    _LIVE_GRAPH_KEY = graph_key

    dpg.delete_item(parent_tag, children_only=True)
    plain_mode = state.plain_mode if state is not None else True

    if graph_key == "root":
        nodes = blueprint.graph.nodes
        edges = blueprint.graph.edges
        in_ports = blueprint.graph.inputs
        out_ports = blueprint.graph.outputs
    elif graph_key.startswith("L3:"):
        sg = blueprint.l3_graphs[graph_key[3:]]
        nodes = sg.nodes
        edges = sg.edges
        in_ports = sg.inputs
        out_ports = sg.outputs
    else:
        sg = blueprint.subgraphs[graph_key]
        nodes = sg.nodes
        edges = sg.edges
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
            lid = dpg.add_node_link(src_tag, dst_tag, parent=sender)
            link_to_edge_id[lid] = eid
            if on_graph_change is not None:
                on_graph_change()

    def _on_delink(sender: int | str, app_data: int | str) -> None:
        eid = link_to_edge_id.pop(app_data, None)
        dpg.delete_item(app_data)
        if state is not None and eid is not None:
            state.delete_edge(eid)
            if on_graph_change is not None:
                on_graph_change()

    tok = get_tokens()
    is_amber = get_active_theme() == "amber"

    if graph_key != "root":
        dpg.add_text(
            "拖拽端口连线 · 滚轮缩放 · 右键打开菜单 · 按 U 返回上一级",
            parent=parent_tag,
            color=tok["text_secondary"],
        )

    # The built-in minimap overlays the bottom-right of the canvas and covers
    # real node ports on these compact graphs, so it is intentionally omitted.
    with dpg.node_editor(
        parent=parent_tag,
        minimap=False,
        callback=_on_link,
        delink_callback=_on_delink,
    ) as editor_id:
        dpg.bind_item_theme(editor_id, get_soft_grid_theme())

        if plain_mode:
            if graph_key == "root":
                in_label = "输入文本"
            elif graph_key.startswith("L3:"):
                in_label = "模块输入"
            else:
                in_label = "本层输入"
        else:
            in_label = "输入 (INPUT)"
        in_x = 12
        in_y = 200 if graph_key.startswith("L3:") else 185
        with dpg.node(label=in_label, pos=[int(in_x * zoom), int(in_y * zoom)]):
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
            # Clean left-to-right layout for root, or 2D for subgraphs/photon
            if graph_key == "root" and len(nodes) <= 5:
                nx, ny = 200 + idx * 210, 180
            else:
                nx, ny = node.position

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

            with dpg.node(label=label, pos=[int(nx * zoom), int(ny * zoom)]) as nid_tag:
                _LIVE_NODE_TAGS[node.id] = (nid_tag, zoom)
                _LIVE_TAG_TO_NODE_ID[nid_tag] = node.id
                dpg.bind_item_theme(nid_tag, get_node_theme(node.type, shared_weight=is_shared_weight))
                if on_jump_subgraph is not None:
                    if node.type == "Repeat":
                        sg_target = str(node.params.get("subgraph", ""))
                        if sg_target in blueprint.subgraphs:
                            with dpg.item_handler_registry() as ihr:
                                dpg.add_item_double_clicked_handler(user_data=sg_target, callback=lambda s, a, u: on_jump_subgraph(u))
                            dpg.bind_item_handler_registry(nid_tag, ihr)
                    elif node.type in ("Attention", "MoE", "SwiGLU") and not graph_key.startswith("L3:"):
                        with dpg.item_handler_registry() as ihr:
                            dpg.add_item_double_clicked_handler(user_data=node.id, callback=lambda s, a, u: on_jump_subgraph(u))
                        dpg.bind_item_handler_registry(nid_tag, ihr)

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
                    tech_badges.append((f"MoD CAP {cap_val:.2f}", tok["accent"]))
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
                            dpg.bind_item_theme(btn_dive, get_accent_button_theme())
                            with dpg.tooltip(btn_dive):
                                dpg.add_text("点击或双击节点进入内部" if plain_mode else "Click or double-click to Dive Inside")

        max_x = max((n.position[0] for n in nodes), default=550.0)
        if graph_key == "root" and len(nodes) <= 5:
            out_x = 200 + len(nodes) * 210
        elif graph_key.startswith("L3:"):
            out_x = int(max_x + 150)
        else:
            out_x = int(max_x + 125)
        if plain_mode:
            if graph_key == "root":
                out_label = "预测输出"
            elif graph_key.startswith("L3:"):
                out_label = "模块输出"
            else:
                out_label = "本层输出"
        else:
            out_label = "输出 (OUTPUT)"
        out_y = 200 if graph_key.startswith("L3:") else 185
        with dpg.node(label=out_label, pos=[int(out_x * zoom), int(out_y * zoom)]):
            for p in out_ports:
                txt = '预测: "蓝色的"' if (plain_mode and graph_key == "root") else _plain_port(p, plain_mode)
                with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input) as aid:
                    dpg.add_text(txt)
                    attr_tags[f"out:{p}"] = aid
                    tag_to_port[aid] = f"out:{p}"

        for edge in edges:
            src_id = attr_tags.get(edge.source)
            dst_id = attr_tags.get(edge.target)
            if src_id is not None and dst_id is not None:
                lid = dpg.add_node_link(src_id, dst_id, parent=editor_id)
                link_to_edge_id[lid] = edge.id

    _LIVE_EDITOR_ID = editor_id

    # Right-click context menu on the canvas container (node_editor itself rejects mvClickedHandler)
    ctx_tag = "canvas_context_menu"
    if dpg.does_item_exist(ctx_tag):
        dpg.delete_item(ctx_tag)
    is_l3 = graph_key.startswith("L3:")
    with dpg.window(tag=ctx_tag, popup=True, show=False, no_title_bar=True, autosize=True):
        if on_add_node is not None:
            with dpg.menu(label="添加节点" if plain_mode else "Add Node"):
                for nt, spec in NODE_REGISTRY.items():
                    is_l3_only = spec.category.startswith("L3_")
                    if (is_l3 and (is_l3_only or nt == "Linear")) or (not is_l3 and not is_l3_only):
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

    def _open_ctx() -> None:
        pos = dpg.get_mouse_pos(local=False)
        if pos and pos[0] < 920 and dpg.does_item_exist(ctx_tag):
            dpg.configure_item(ctx_tag, show=True, pos=[int(pos[0]), int(pos[1])])

    ctx_hr = "canvas_ctx_handler_reg"
    if dpg.does_item_exist(ctx_hr):
        dpg.delete_item(ctx_hr)
    with dpg.handler_registry(tag=ctx_hr):
        dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Right, callback=lambda: _open_ctx())
