"""Single-tower centered vertical architecture diagram with expandable layer cross-section."""

from __future__ import annotations

from typing import Callable

import dearpygui.dearpygui as dpg

from archloom.ui.state import AppState


def _draw_centered_box(
    x: int,
    y: int,
    w: int,
    h: int,
    text: str,
    fill: tuple[int, int, int, int],
    border: tuple[int, int, int, int],
    font_size: int,
) -> None:
    dpg.draw_rectangle((x, y), (x + w, y + h), fill=fill, color=border, rounding=5)
    tx = x + max(8, (w - len(text) * int(font_size * 0.55)) // 2)
    ty = y + max(2, (h - font_size) // 2 - 1)
    dpg.draw_text((tx, ty), text, size=font_size, color=(245, 248, 255, 255))


def render_2d_diagram(
    parent_tag: int | str,
    state: AppState,
    zoom: float = 1.0,
    on_select_layer: Callable[[int], None] | None = None,
) -> None:
    """Render a centered single-tower vertical diagram with one expanded layer cross-section."""
    dpg.delete_item(parent_tag, children_only=True)

    gc = state.blueprint.global_config
    n_layers = max(1, gc.n_layers)
    selected = max(1, min(n_layers, state.selected_layer))
    is_looped = any(
        n.type == "Repeat" and bool(n.params.get("share_weights", False))
        for n in state.blueprint.graph.nodes
    )
    plain = state.plain_mode

    fs = max(10, int(14 * zoom))
    fs_sm = max(9, int(12 * zoom))
    canvas_w = int(880 * zoom)
    cx = canvas_w // 2
    box_w = int(340 * zoom)
    box_h = int(30 * zoom)
    exp_w = int(760 * zoom)
    exp_h = int(78 * zoom)
    gap = int(10 * zoom)

    # Determine which layer indices to display (max 8 compact + 1 expanded)
    if n_layers <= 8:
        display_layers: list[int | None] = list(range(1, n_layers + 1))
    else:
        head = [1, 2, 3]
        tail = [n_layers - 1, n_layers]
        mid = [selected] if selected not in head and selected not in tail else []
        display_layers = [*head, None, *mid, *tail]

    # Compute total height
    y = int(48 * zoom)
    total_h = y + (box_h + gap) * 5 + len(display_layers) * (box_h + int(6 * zoom)) + exp_h + int(60 * zoom)
    clickable_rects: list[tuple[int, int, int, int, int]] = []

    with dpg.drawlist(width=canvas_w, height=max(int(620 * zoom), total_h), parent=parent_tag) as dl_id:
        dpg.draw_rectangle((0, 0), (canvas_w, max(int(620 * zoom), total_h)), fill=(30, 33, 40, 255), color=(45, 50, 60, 255))

        title = (
            f"{'循环共享架构 (Looped)' if is_looped else '标准堆叠架构 (Llama)'}  |  "
            f"{'共' if plain else 'n_layers ='} {n_layers} {'层 (点击任意层可剖开查看)' if plain else 'layers (click to inspect)'}"
        )
        dpg.draw_text((int(20 * zoom), int(12 * zoom)), title, size=max(11, int(16 * zoom)), color=(220, 230, 245, 255))

        # 1. Top: Input Text
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, '输入文本: "天空是"' if plain else "Input: token_ids [B, S]", (45, 85, 130, 230), (100, 155, 215, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=(150, 175, 205, 220), thickness=2, size=5)
        y += box_h + gap

        # 2. Preprocess: Tokenizer & Embedding
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, "分词与词向量 (Tokenizer & Embedding)" if plain else "TokenEmbedding", (55, 115, 175, 230), (120, 175, 235, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=(150, 175, 205, 220), thickness=2, size=5)
        y += box_h + gap

        stack_top_y = y

        # 3. Core Stack (Layer 1 .. Layer N)
        for item in display_layers:
            if item is None:
                dpg.draw_text((cx - int(45 * zoom), y + int(4 * zoom)), f"... 共 {n_layers} 层 ...", size=fs_sm, color=(170, 180, 195, 255))
                y += int(24 * zoom)
                continue

            if False:  # Level 0 is clean single-tower; click any layer to dive into Level 1
                pass
            else:
                # Compact layer bar
                fill_c = (175, 65, 85, 200) if is_looped else (65, 125, 90, 200)
                bord_c = (230, 120, 140, 230) if is_looped else (115, 185, 145, 230)
                lbl = f"第 {item} 层 (共享同一组参数 - 点击钻入)" if (is_looped and plain) else (f"第 {item} 层 (点击钻入)" if plain else f"Layer {item} (Dive Inside)")
                bx = cx - box_w // 2
                bh = int(26 * zoom)
                _draw_centered_box(bx, y, box_w, bh, lbl, fill_c, bord_c, fs_sm)
                clickable_rects.append((bx, y, bx + box_w, y + bh, item))
                y += bh + int(8 * zoom)

        stack_bot_y = y - int(6 * zoom)

        # Draw Cross-Layer Bridges on the left of the tower
        for b_idx, (src_l, dst_l) in enumerate(state.bridges):
            lx = cx - box_w // 2 - int((28 + b_idx * 22) * zoom)
            y_src = stack_top_y + int(20 * zoom)
            y_dst = stack_bot_y - int(15 * zoom)
            dpg.draw_line((cx - box_w // 2, y_src), (lx, y_src), color=(110, 210, 230, 230), thickness=2)
            dpg.draw_line((lx, y_src), (lx, y_dst), color=(110, 210, 230, 230), thickness=2)
            dpg.draw_arrow((cx - box_w // 2, y_dst), (lx, y_dst), color=(110, 210, 230, 230), thickness=2, size=6)
            dpg.draw_text((max(8, lx - int(72 * zoom)), (y_src + y_dst) // 2), f"记忆捷径\nL{src_l}->L{dst_l}", size=fs_sm, color=(130, 225, 245, 255))

        # Looped dashed loop-back arrow on the right of the stack
        if is_looped:
            rx = cx + box_w // 2 + int(30 * zoom)
            dpg.draw_line((rx - int(25 * zoom), stack_bot_y - int(10 * zoom)), (rx + int(25 * zoom), stack_bot_y - int(10 * zoom)), color=(230, 120, 140, 230), thickness=2)
            dpg.draw_line((rx + int(25 * zoom), stack_bot_y - int(10 * zoom)), (rx + int(25 * zoom), stack_top_y + int(10 * zoom)), color=(230, 120, 140, 230), thickness=2)
            dpg.draw_arrow((rx - int(25 * zoom), stack_top_y + int(10 * zoom)), (rx + int(25 * zoom), stack_top_y + int(10 * zoom)), color=(230, 120, 140, 230), thickness=2, size=6)
            dpg.draw_text((rx + int(32 * zoom), (stack_top_y + stack_bot_y) // 2 - int(10 * zoom)), f"权重共享循环\nx{n_layers} 次", size=fs_sm, color=(240, 160, 175, 255))

        dpg.draw_arrow((cx, y + gap - 2), (cx, y + 2), color=(150, 175, 205, 220), thickness=2, size=5)
        y += gap

        # 4. Bottom: Final RMSNorm -> LM Head -> Output
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, "最终归一化 (RMSNorm)" if plain else "Final RMSNorm", (80, 140, 130, 230), (130, 195, 185, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=(150, 175, 205, 220), thickness=2, size=5)
        y += box_h + gap

        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, "下词投票机 (LM Head)" if plain else "LM Head (Linear)", (55, 115, 175, 230), (120, 175, 235, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=(150, 175, 205, 220), thickness=2, size=5)
        y += box_h + gap

        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, '预测输出: "蓝色的"' if plain else "Output: logits [B, S, V]", (185, 105, 45, 235), (240, 170, 100, 255), fs)

    if on_select_layer is not None:
        def _on_click(sender: int | str, app_data: int) -> None:
            mpos = dpg.get_mouse_pos(local=False)
            rmin = dpg.get_item_rect_min(dl_id)
            if not mpos or not rmin:
                return
            mx, my = mpos[0] - rmin[0], mpos[1] - rmin[1]
            for x1, y1, x2, y2, l_idx in clickable_rects:
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    on_select_layer(l_idx)
                    break

        with dpg.item_handler_registry() as ihr:
            dpg.add_item_clicked_handler(callback=_on_click)
        dpg.bind_item_handler_registry(dl_id, ihr)


def render_module_internals(
    parent_tag: int | str,
    state: AppState,
    module_id: str,
    on_change: Callable[[], None],
    on_dive_l3: Callable[[str], None] | None = None,
) -> None:
    """Level 2 view: internal configurable pipeline for Attention or MoE."""
    dpg.delete_item(parent_tag, children_only=True)
    sg_id = state.nav_stack[-2][1] if len(state.nav_stack) >= 2 else "llama_block"
    sg = state.blueprint.subgraphs.get(sg_id)
    node = next((n for n in sg.nodes if n.id == module_id), None) if sg else None

    dpg.add_text(f"Level 2 模块内部: {module_id}", parent=parent_tag, color=(130, 200, 255))
    if on_dive_l3 is not None:
        dpg.add_button(
            label="钻入 Level 3 张量代数图 (Dive into L3 VOP / TensorWrangle)",
            parent=parent_tag,
            user_data=module_id,
            callback=lambda s, a, u: on_dive_l3(u),
        )
    dpg.add_separator(parent=parent_tag)

    if node is None:
        dpg.add_text("未找到模块", parent=parent_tag)
        return

    if node.type == "Attention":
        mask_type = str(node.params.get("mask_type", "causal"))
        raw_rope = str(node.params.get("rope_mode", "self"))
        rope_display = "standard" if raw_rope in ("self", "standard") else "none"
        qk_norm = bool(node.params.get("qk_norm", False))
        attn_mode = str(node.params.get("attn_mode", "self"))

        # Visual horizontal ImDrawList flowchart for Level 2
        w_dl = 880
        h_dl = 170
        with dpg.drawlist(width=w_dl, height=h_dl, parent=parent_tag) as l2_dl:
            dpg.draw_rectangle((0, 0), (w_dl, h_dl), fill=(30, 33, 40, 255), color=(50, 56, 68, 255), rounding=4)
            dpg.draw_text((14, 10), "点击任意卡片可钻入 Level 3 张量代数图", size=13, color=(165, 180, 200, 255))

            cards = [
                ("输入 x", (55, 115, 175, 220), (120, 175, 235, 255), 76),
                ("QKV 投影", (55, 115, 175, 220), (120, 175, 235, 255), 96),
                (
                    "QK-Norm" if qk_norm else "QK-Norm\n(已跳过)",
                    (80, 145, 135, 235) if qk_norm else (55, 60, 70, 110),
                    (140, 215, 200, 255) if qk_norm else (110, 115, 125, 140),
                    96,
                ),
                (
                    f"RoPE\n({rope_display})",
                    (110, 135, 95, 230) if rope_display != "none" else (55, 60, 70, 110),
                    (165, 205, 145, 255) if rope_display != "none" else (110, 115, 125, 140),
                    96,
                ),
                (f"SDPA 核心块\n({mask_type})", (195, 100, 45, 240), (245, 165, 95, 255), 140),
                ("Output 投影", (55, 115, 175, 220), (120, 175, 235, 255), 104),
                ("输出", (185, 105, 45, 220), (240, 170, 100, 255), 68),
            ]
            cx_card = 16
            cy_card = 56
            ch_card = 66
            cgap = 26
            for c_idx, (c_lbl, c_fill, c_bord, cw) in enumerate(cards):
                dpg.draw_rectangle((cx_card, cy_card), (cx_card + cw, cy_card + ch_card), fill=c_fill, color=c_bord, rounding=5)
                lines = c_lbl.split("\n")
                for li, ln in enumerate(lines):
                    ty = cy_card + (22 if len(lines) == 1 else 14 + li * 20)
                    dpg.draw_text((cx_card + 10, ty), ln, size=13, color=(245, 248, 255, 255))
                if c_idx < len(cards) - 1:
                    dpg.draw_arrow((cx_card + cw + cgap - 4, cy_card + ch_card // 2), (cx_card + cw + 2, cy_card + ch_card // 2), color=(165, 185, 205, 220), thickness=2, size=5)
                cx_card += cw + cgap

        if on_dive_l3 is not None:
            with dpg.item_handler_registry() as ihr_l2:
                dpg.add_item_clicked_handler(user_data=module_id, callback=lambda s, a, u: on_dive_l3(u))
            dpg.bind_item_handler_registry(l2_dl, ihr_l2)

        dpg.add_separator(parent=parent_tag)

        def _set_p(key: str, val: str | bool) -> None:
            state.history.push(state.blueprint)
            node.params[key] = val
            state.recompute()
            on_change()

        dpg.add_combo(
            label="注意力类型 (attn_mode)",
            items=["self", "cross"],
            default_value=attn_mode,
            parent=parent_tag,
            callback=lambda s, a: _set_p("attn_mode", a),
        )
        dpg.add_combo(
            label="注意力模式 (mask_type)",
            items=["causal", "sliding_window", "linear_attn"],
            default_value=mask_type,
            parent=parent_tag,
            callback=lambda s, a: _set_p("mask_type", a),
        )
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
    elif node.type == "SwiGLU":
        mult = float(node.params.get("mult", 2.6667))
        w_dl = 880
        h_dl = 210
        with dpg.drawlist(width=w_dl, height=h_dl, parent=parent_tag) as l2_ffn_dl:
            dpg.draw_rectangle((0, 0), (w_dl, h_dl), fill=(30, 33, 40, 255), color=(50, 56, 68, 255), rounding=4)
            dpg.draw_text((14, 10), "SwiGLU 双路门控流 (点击任意卡片钻入 Level 3 张量代数图)", size=13, color=(165, 180, 200, 255))

            # Input x
            _draw_centered_box(16, 86, 76, 48, "输入 x", (55, 115, 175, 220), (120, 175, 235, 255), 13)
            # Branch 1 (top): Gate Proj -> SiLU
            _draw_centered_box(130, 42, 110, 46, "Gate 投影", (55, 115, 175, 220), (120, 175, 235, 255), 13)
            _draw_centered_box(276, 42, 110, 46, "SiLU 激活", (110, 135, 95, 230), (165, 205, 145, 255), 13)
            # Branch 2 (bottom): Up Proj
            _draw_centered_box(196, 128, 120, 46, "Up 投影", (55, 115, 175, 220), (120, 175, 235, 255), 13)
            # Merge: Mul -> Down Proj -> Output
            _draw_centered_box(432, 86, 126, 48, "逐元素相乘 Mul", (145, 75, 165, 230), (205, 140, 225, 255), 13)
            _draw_centered_box(596, 86, 116, 48, "Down 投影", (55, 115, 175, 220), (120, 175, 235, 255), 13)
            _draw_centered_box(750, 86, 76, 48, "输出", (185, 105, 45, 220), (240, 170, 100, 255), 13)

            # Arrows
            dpg.draw_arrow((128, 65), (94, 102), color=(165, 185, 205, 220), thickness=2, size=5)
            dpg.draw_arrow((194, 151), (94, 118), color=(165, 185, 205, 220), thickness=2, size=5)
            dpg.draw_arrow((274, 65), (242, 65), color=(165, 185, 205, 220), thickness=2, size=5)
            dpg.draw_arrow((430, 102), (388, 65), color=(165, 185, 205, 220), thickness=2, size=5)
            dpg.draw_arrow((430, 118), (318, 151), color=(165, 185, 205, 220), thickness=2, size=5)
            dpg.draw_arrow((594, 110), (560, 110), color=(165, 185, 205, 220), thickness=2, size=5)
            dpg.draw_arrow((748, 110), (714, 110), color=(165, 185, 205, 220), thickness=2, size=5)

        if on_dive_l3 is not None:
            with dpg.item_handler_registry() as ihr_ffn:
                dpg.add_item_clicked_handler(user_data=module_id, callback=lambda s, a, u: on_dive_l3(u))
            dpg.bind_item_handler_registry(l2_ffn_dl, ihr_ffn)

        dpg.add_separator(parent=parent_tag)

        def _set_mult(val: float) -> None:
            state.history.push(state.blueprint)
            node.params["mult"] = max(0.5, round(float(val), 4))
            state.recompute()
            on_change()

        dpg.add_input_float(
            label="隐藏层倍率 (mult)",
            default_value=mult,
            step=0.25,
            min_value=0.5,
            max_value=8.0,
            min_clamped=True,
            max_clamped=True,
            parent=parent_tag,
            callback=lambda s, a: _set_mult(a),
        )
    elif node.type == "MoE":
        dpg.add_text("数据流: Top-K Router  ->  专家路由分发  ->  SwiGLU 专家池  ->  加权汇合 + aux_loss", parent=parent_tag, color=(200, 220, 240))
    else:
        dpg.add_text(f"模块类型: {node.type}，当前参数: {node.params}", parent=parent_tag)
