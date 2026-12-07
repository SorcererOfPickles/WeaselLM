"""Interactive DearPyGui node_editor canvas with Plain/Geek mode, soft grid, and left-to-right flow."""

from __future__ import annotations

from typing import Callable

import dearpygui.dearpygui as dpg

from archloom.registry.nodes import resolve_node_ports
from archloom.schema import ArchBlueprint, SymbolicDim, TensorShape
from archloom.ui.state import AppState

_NODE_COLORS: dict[str, tuple[int, int, int]] = {
    "TokenEmbedding": (55, 115, 175),
    "Linear": (55, 115, 175),
    "RMSNorm": (80, 140, 130),
    "Attention": (185, 105, 45),
    "SwiGLU": (70, 145, 75),
    "MoE": (145, 75, 165),
    "Repeat": (175, 65, 85),
    "Add": (110, 110, 125),
    "Chunk": (45, 155, 165),
    "Unchunk": (45, 155, 165),
    "Split": (90, 130, 175),
    "Concat": (90, 130, 175),
    "Reshape": (90, 130, 175),
    "Permute": (90, 130, 175),
    "MathOp": (110, 135, 95),
    "Activation": (110, 135, 95),
    "Norm": (80, 140, 130),
    "LearnableParam": (160, 125, 60),
    "SDPA_Core": (205, 95, 40),
    "Scan_Core": (205, 95, 40),
    "TensorWrangle": (155, 70, 185),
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
    "SDPA_Core": "SDPA 核心块",
    "Scan_Core": "Scan 扫描核",
    "TensorWrangle": "Wrangle",
}

_PLAIN_DESCS: dict[str, str] = {
    "TokenEmbedding": "把文字变成数字向量",
    "RMSNorm": "防止数值过大或过小",
    "Attention": "让词与上下文建立联系",
    "SwiGLU": "对信息做非线性加工",
    "MoE": "只唤醒最相关的几个专家",
    "Linear": "线性变换 / 特征投影",
    "Add": "把新旧两条信息合在一起",
    "Repeat": "反复堆叠思考层",
    "Chunk": "把长句子打包压缩",
    "Unchunk": "把压缩结果展开还原",
}

_L3_ROLE_NAMES: dict[str, str] = {
    "q_proj": "Q 投影",
    "k_proj": "K 投影",
    "v_proj": "V 投影",
    "o_proj": "Output 投影",
    "gate_proj": "Gate 投影",
    "up_proj": "Up 投影",
    "down_proj": "Down 投影",
}


def _format_shape(shape: TensorShape | None) -> str:
    if not shape:
        return ""
    parts = [d.format_expr() if isinstance(d, SymbolicDim) else str(d) for d in shape]
    return "[" + ", ".join(parts) + "]"


def _get_node_theme(node_type: str) -> int | str:
    tag = f"theme_node_{node_type}"
    if dpg.does_item_exist(tag):
        return tag
    r, g, b = _NODE_COLORS.get(node_type, (90, 90, 105))
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (r, g, b, 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (min(255, r + 25), min(255, g + 25), min(255, b + 25), 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_TitleBarSelected, (min(255, r + 40), min(255, g + 40), min(255, b + 40), 255), category=dpg.mvThemeCat_Nodes)
    return tag


def _get_soft_grid_theme() -> int | str:
    tag = "theme_soft_grid"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvNodeCol_GridBackground, (30, 33, 40, 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_GridLine, (42, 46, 56, 70), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_Link, (130, 175, 220, 200), category=dpg.mvThemeCat_Nodes)
    return tag


def render_node_canvas(
    parent_tag: int | str,
    blueprint: ArchBlueprint,
    graph_key: str = "root",
    state: AppState | None = None,
    on_graph_change: Callable[[], None] | None = None,
    on_jump_subgraph: Callable[[str], None] | None = None,
    zoom: float = 1.0,
) -> None:
    """Populate a dpg.node_editor with left-to-right flow, soft grid, and Plain/Geek mode."""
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

    if graph_key != "root":
        dpg.add_text("拖拽端口连线 · 滚轮缩放 · 按 U 返回上一级", parent=parent_tag, color=(150, 160, 175))

    with dpg.node_editor(
        parent=parent_tag,
        minimap=True,
        minimap_location=dpg.mvNodeMiniMap_Location_BottomRight,
        callback=_on_link,
        delink_callback=_on_delink,
    ) as editor_id:
        dpg.bind_item_theme(editor_id, _get_soft_grid_theme())

        if plain_mode:
            if graph_key == "root":
                in_label = "输入文本"
            elif graph_key.startswith("L3:"):
                in_label = "模块输入"
            else:
                in_label = "本层输入"
        else:
            in_label = "输入 (INPUT)"
        in_x = 15 if graph_key.startswith("L3:") else 20
        in_y = 200 if graph_key.startswith("L3:") else 220
        with dpg.node(label=in_label, pos=[int(in_x * zoom), int(in_y * zoom)]):
            for p in in_ports:
                shp = "" if plain_mode else out_shape_by_port.get(f"in:{p}", "")
                txt = '示例: "天空是"' if (plain_mode and graph_key == "root") else (f"{p}  {shp}" if shp else p)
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

            plain = _PLAIN_NAMES.get(node.type, node.type)
            if node.type == "Repeat":
                raw_t = node.params.get("times", n_layers_val)
                t_val = n_layers_val if raw_t == "$n_layers" else raw_t
                shared = bool(node.params.get("share_weights", False))
                if plain_mode:
                    label = f"{plain} (↻ 循环 {t_val} 次)" if shared else f"{plain} (× {t_val} 层)"
                else:
                    mode = "共享循环" if shared else "展开堆叠"
                    label = f"{plain} (Repeat x{t_val} [{mode}])"
            else:
                if graph_key.startswith("L3:"):
                    if plain_mode:
                        if node.id in _L3_ROLE_NAMES:
                            label = _L3_ROLE_NAMES[node.id]
                        elif node.type == "TensorWrangle":
                            label = f"Wrangle ({node.id})"
                        else:
                            label = plain
                    else:
                        label = f"{plain} ({node.id}: {node.type})"
                else:
                    label = plain if plain_mode else f"{plain} ({node.type})"

            with dpg.node(label=label, pos=[int(nx * zoom), int(ny * zoom)]) as nid_tag:
                dpg.bind_item_theme(nid_tag, _get_node_theme(node.type))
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
                            dpg.add_text(desc, color=(170, 175, 185))

                for p in in_p:
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Input) as aid:
                        dpg.add_text("输入" if plain_mode and len(in_p) == 1 else p)
                        attr_tags[f"{node.id}:{p}"] = aid
                        tag_to_port[aid] = f"{node.id}:{p}"
                for p in out_p:
                    shp = "" if plain_mode else out_shape_by_port.get(f"{node.id}:{p}", "")
                    txt = ("输出" if plain_mode and len(out_p) == 1 else p) + (f"  {shp}" if shp else "")
                    with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Output) as aid:
                        dpg.add_text(txt, color=(170, 225, 255) if shp else (220, 220, 220))
                        attr_tags[f"{node.id}:{p}"] = aid
                        tag_to_port[aid] = f"{node.id}:{p}"

                if on_jump_subgraph is not None and not graph_key.startswith("L3:"):
                    if node.type in ("Attention", "MoE", "SwiGLU"):
                        with dpg.node_attribute(attribute_type=dpg.mvNode_Attr_Static):
                            dpg.add_button(
                                label="钻入模块内部 (Level 2) ->",
                                user_data=node.id,
                                callback=lambda s, a, u: on_jump_subgraph(u),
                            )

        max_x = max((n.position[0] for n in nodes), default=550.0)
        if graph_key == "root" and len(nodes) <= 5:
            out_x = 200 + len(nodes) * 210
        elif graph_key.startswith("L3:"):
            out_x = int(max_x + 155)
        else:
            out_x = int(max_x + 165)
        if plain_mode:
            if graph_key == "root":
                out_label = "预测输出"
            elif graph_key.startswith("L3:"):
                out_label = "模块输出"
            else:
                out_label = "本层输出"
        else:
            out_label = "输出 (OUTPUT)"
        out_y = 200 if graph_key.startswith("L3:") else 220
        with dpg.node(label=out_label, pos=[int(out_x * zoom), int(out_y * zoom)]):
            for p in out_ports:
                txt = '预测: "蓝色的"' if (plain_mode and graph_key == "root") else p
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
