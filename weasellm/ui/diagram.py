"""Single-tower centered vertical architecture diagram with expandable layer cross-section."""

from __future__ import annotations

from typing import Callable

import dearpygui.dearpygui as dpg

from weasellm.ui.i18n import is_en, t
from weasellm.ui.state import AppState
from weasellm.ui.theme import (
    ARROW_COLOR,
    BG_CANVAS,
    BG_CARD,
    BORDER_SUBTLE,
    CARD_ROUNDING,
    TEXT_ACCENT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    get_accent_button_theme,
)

_ATTN_MODE_TO_ZH = {"self": "自注意力", "cross": "交叉注意力"}
_ATTN_MODE_FROM_ZH = {v: k for k, v in _ATTN_MODE_TO_ZH.items()}

_MASK_TYPE_TO_ZH = {
    "causal": "全局因果",
    "sliding_window": "局部滑窗",
    "linear_attn": "线性注意力",
}
_MASK_TYPE_FROM_ZH = {v: k for k, v in _MASK_TYPE_TO_ZH.items()}

_ROPE_MODE_TO_ZH = {"standard": "标准旋转编码", "none": "关闭位置编码"}
_ROPE_MODE_FROM_ZH = {v: k for k, v in _ROPE_MODE_TO_ZH.items()}


def _render_explainer_card(parent_tag: int | str, title: str, lines: list[str]) -> None:
    dpg.add_spacer(height=10, parent=parent_tag)
    with dpg.child_window(parent=parent_tag, height=130, border=True):
        dpg.add_text(title, color=TEXT_ACCENT)
        dpg.add_spacer(height=4)
        for line in lines:
            dpg.add_text(line, wrap=840, color=TEXT_MUTED)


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

    parent_w, parent_h = _parent_extent(parent_tag)
    fs = max(10, int(14 * zoom))
    fs_sm = max(9, int(12 * zoom))
    canvas_w = min(854, max(700, parent_w - 20))
    cx = canvas_w // 2
    box_w = int(340 * zoom)
    box_h = int(30 * zoom)
    gap = int(9 * zoom)
    layer_gap = int(7 * zoom)

    # Determine which layer indices to display (max 8 compact + 1 expanded)
    if n_layers <= 8:
        display_layers: list[int | None] = list(range(1, n_layers + 1))
    else:
        head = [1, 2, 3]
        tail = [n_layers - 1, n_layers]
        mid = [selected] if selected not in head and selected not in tail else []
        display_layers = [*head, None, *mid, *tail]

    # YOCO detection: upper-half repeat takes a second "kv" input shared with the lower half.
    yoco_split = 0
    for n in state.blueprint.graph.nodes:
        sg = state.blueprint.subgraphs.get(str(n.params.get("subgraph", "")))
        if n.type == "Repeat" and sg is not None and len(sg.inputs) >= 2 and "kv" in sg.inputs:
            lower = [
                m
                for m in state.blueprint.graph.nodes
                if m.type == "Repeat" and m.params.get("subgraph") == "llama_block"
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
    canvas_h = max(int(300 * zoom), parent_h - 30, content_bottom + int(16 * zoom))
    clickable_rects: list[tuple[int, int, int, int, int]] = []

    with dpg.drawlist(width=canvas_w, height=canvas_h, parent=parent_tag) as dl_id:
        dpg.draw_rectangle((0, 0), (canvas_w, canvas_h), fill=BG_CANVAS, color=BORDER_SUBTLE, rounding=CARD_ROUNDING)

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
                title = f"{arch_name}  |  共 {n_layers} 层 · 点击任意层可钻入，底部开关可切换"
        else:
            if yoco_split:
                arch_name = "YOCO Architecture"
            elif is_looped:
                arch_name = "Looped Architecture"
            else:
                arch_name = "Llama Architecture"
            title = f"{arch_name}  |  n_layers = {n_layers} layers (click to inspect)"
        dpg.draw_text((int(20 * zoom), int(12 * zoom)), title, size=max(11, int(16 * zoom)), color=TEXT_PRIMARY)

        # 1. Top: Input Text
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, '输入文本：“天空是”' if not is_en() else 'Input text: "the sky is"', (52, 98, 152, 235), (112, 172, 232, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=ARROW_COLOR, thickness=2, size=5)
        y += box_h + gap

        # 2. Preprocess: Tokenizer & Embedding
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, "分词与词向量" if not is_en() else "Tokenizer & Embedding", (66, 134, 202, 235), (132, 192, 248, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=ARROW_COLOR, thickness=2, size=5)
        y += box_h + gap

        stack_top_y = y

        # 3. Core Stack (Layer 1 .. Layer N)
        layer_y: dict[int, tuple[int, int]] = {}
        for item in display_layers:
            if item is None:
                dpg.draw_text(
                    (cx - int(52 * zoom), y + int(3 * zoom)),
                    f"... {n_layers} layers ..." if is_en() else f"... 共 {n_layers} 层 ...",
                    size=max(11, fs_sm),
                    color=(196, 208, 224, 255),
                )
                y += int(24 * zoom)
                continue

            if False:  # Level 0 is clean single-tower; click any layer to dive into Level 1
                pass
            else:
                # Compact layer bar. YOCO: lower half self-attention, upper half cross-attention.
                is_cross = bool(yoco_split) and item > yoco_split
                if is_looped:
                    fill_c, bord_c = (175, 65, 85, 200), (230, 120, 140, 230)
                elif is_cross:
                    fill_c, bord_c = (58, 108, 150, 225), (124, 190, 235, 245)
                else:
                    fill_c, bord_c = (65, 125, 90, 200), (115, 185, 145, 230)
                if is_en():
                    if is_looped:
                        lbl = f"Layer {item} (shared weights, click to dive)"
                    elif is_cross:
                        lbl = f"Layer {item} (cross-attn, reused KV)"
                    else:
                        lbl = f"Layer {item} (click to dive)"
                elif is_looped and plain:
                    lbl = f"第 {item} 层（共享同一组参数 · 点击钻入）"
                elif plain and is_cross:
                    lbl = f"第 {item} 层（交叉注意力 · 复用 KV）"
                elif plain:
                    lbl = f"第 {item} 层（点击钻入）"
                else:
                    lbl = f"Layer {item} (Dive Inside)"
                bx = cx - box_w // 2
                bh = int(26 * zoom)
                _draw_centered_box(bx, y, box_w, bh, lbl, fill_c, bord_c, fs_sm)
                clickable_rects.append((bx, y, bx + box_w, y + bh, item))
                layer_y[item] = (y, bh)
                y += bh + layer_gap

        stack_bot_y = y - int(6 * zoom)

        # YOCO KV bus: one cache produced at the split layer, read by every upper layer.
        if yoco_split:
            rx = cx + box_w // 2 + int(26 * zoom)
            bus_color = (124, 190, 235, 235)
            split_y = layer_y.get(yoco_split, (stack_bot_y, int(26 * zoom)))[0] + int(13 * zoom)
            dpg.draw_line((cx + box_w // 2, split_y), (rx, split_y), color=bus_color, thickness=3)
            upper_ys = [
                layer_y[i][0] + layer_y[i][1] // 2
                for i in display_layers
                if isinstance(i, int) and i > yoco_split and i in layer_y
            ]
            top_y = min(upper_ys) if upper_ys else split_y
            dpg.draw_line((rx, split_y), (rx, top_y), color=bus_color, thickness=3)
            for uy in upper_ys:
                dpg.draw_line((rx, uy), (cx + box_w // 2 + 2, uy), color=bus_color, thickness=2)
                dpg.draw_arrow((cx + box_w // 2 + 2, uy), (rx, uy), color=bus_color, thickness=2, size=5)
            dpg.draw_text(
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
                    dpg.draw_line((bracket_x, top), (bracket_x, bottom), color=color, thickness=2)
                    dpg.draw_line((bracket_x, center), (bracket_x - int(7 * zoom), center), color=color, thickness=2)
                    dpg.draw_text(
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
                    (150, 205, 168, 255),
                )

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
        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, "最终归一化" if not is_en() else "Final RMSNorm", (72, 158, 148, 235), (130, 212, 202, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=ARROW_COLOR, thickness=2, size=5)
        y += box_h + gap

        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, "下词投票机" if not is_en() else "LM Head", (66, 134, 202, 235), (132, 192, 248, 255), fs)
        dpg.draw_arrow((cx, y + box_h + gap - 2), (cx, y + box_h + 2), color=ARROW_COLOR, thickness=2, size=5)
        y += box_h + gap

        _draw_centered_box(cx - box_w // 2, y, box_w, box_h, '预测输出：“蓝色的”' if not is_en() else 'Prediction: "blue"', (212, 126, 56, 240), (248, 182, 116, 255), fs)

        # Bottom toggles: MTP head + MoD capacity (the visible set is centered as a group)
        mtp_node = next((n for n in state.blueprint.graph.nodes if n.type == "MTP"), None)
        rep_node = next((n for n in state.blueprint.graph.nodes if n.type == "Repeat"), None)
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
            lbl_mod = f"MoD capacity {int(cap * 100)}%  [{on_off}]" if is_en() else f"MoD 深度混合容量 {int(cap * 100)}%  [{on_off}]"
            chips.append((lbl_mod, on, -11))
        if chips:
            chip_gap = int(16 * zoom)
            group_w = len(chips) * chip_w + (len(chips) - 1) * chip_gap
            bx = cx - group_w // 2
            for lbl, on, handler_id in chips:
                _draw_centered_box(
                    bx,
                    ty,
                    chip_w,
                    chip_h,
                    lbl,
                    (52, 118, 86, 240) if on else (58, 66, 84, 235),
                    (130, 220, 172, 255) if on else (126, 142, 168, 255),
                    fs_sm,
                )
                clickable_rects.append((bx, ty, bx + chip_w, ty + chip_h, handler_id))
                bx += chip_w + chip_gap

    if on_select_layer is not None:
        def _on_click(sender: int | str, app_data: int) -> None:
            try:
                mpos = dpg.get_mouse_pos(local=False)
                rmin = dpg.get_item_rect_min(dl_id)
            except Exception:
                return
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

    plain = state.plain_mode
    mod_title = {"attn": "注意力模块", "ffn": "前馈网络"}.get(module_id, module_id) if plain else module_id
    dpg.add_text(f"模块内部结构：{mod_title}" if plain else f"Level 2 模块内部：{module_id}", parent=parent_tag, color=TEXT_ACCENT)
    if on_dive_l3 is not None:
        dive_btn = dpg.add_button(
            label="查看底层算子图" if plain else "钻入 Level 3 张量代数图 (L3 VOP / TensorWrangle)",
            parent=parent_tag,
            user_data=module_id,
            callback=lambda s, a, u: on_dive_l3(u),
        )
        dpg.bind_item_theme(dive_btn, get_accent_button_theme())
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

        # Visual horizontal ImDrawList flowchart for Level 2 (horizontally centered)
        parent_w, _ = _parent_extent(parent_tag)
        w_dl = min(854, max(600, parent_w - 16))
        h_dl = 145
        with dpg.drawlist(width=w_dl, height=h_dl, parent=parent_tag) as l2_dl:
            dpg.draw_rectangle((0, 0), (w_dl, h_dl), fill=BG_CANVAS, color=BORDER_SUBTLE, rounding=CARD_ROUNDING)
            hint_txt = "提示：点击任意卡片可查看底层算子图" if plain else "提示：点击任意卡片可钻入 Level 3 张量代数图"
            dpg.draw_text((16, 12), hint_txt, size=13, color=(198, 210, 226, 255))

            mask_lbl = _MASK_TYPE_TO_ZH.get(mask_type, mask_type) if plain else mask_type
            rope_lbl = _ROPE_MODE_TO_ZH.get(rope_display, rope_display) if plain else rope_display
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
                (f"核心注意力\n({mask_lbl})" if plain else f"SDPA 核心块\n({mask_type})", (212, 126, 56, 240), (248, 182, 116, 255), 132),
                ("输出投影" if plain else "Output 投影", (66, 134, 202, 230), (132, 192, 248, 255), 98),
                ("输出", (212, 126, 56, 230), (248, 182, 116, 255), 66),
            ]
            cgap = 24
            total_cards_w = sum(c[3] for c in cards) + cgap * (len(cards) - 1)
            cx_card = max(14, (w_dl - total_cards_w) // 2)
            cy_card = 50
            ch_card = 68
            for c_idx, (c_lbl, c_fill, c_bord, cw) in enumerate(cards):
                dpg.draw_rectangle((cx_card, cy_card), (cx_card + cw, cy_card + ch_card), fill=c_fill, color=c_bord, rounding=CARD_ROUNDING)
                lines = c_lbl.split("\n")
                for li, ln in enumerate(lines):
                    ty = cy_card + (24 if len(lines) == 1 else 14 + li * 20)
                    dpg.draw_text((cx_card + 10, ty), ln, size=13, color=TEXT_PRIMARY)
                if c_idx < len(cards) - 1:
                    dpg.draw_arrow((cx_card + cw + cgap - 4, cy_card + ch_card // 2), (cx_card + cw + 2, cy_card + ch_card // 2), color=ARROW_COLOR, thickness=2, size=5)
                cx_card += cw + cgap

        if on_dive_l3 is not None:
            with dpg.item_handler_registry() as ihr_l2:
                dpg.add_item_clicked_handler(user_data=module_id, callback=lambda s, a, u: on_dive_l3(u))
            dpg.bind_item_handler_registry(l2_dl, ihr_l2)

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

        if plain:
            dpg.add_combo(
                label="注意力类型",
                items=list(_ATTN_MODE_TO_ZH.values()),
                default_value=_ATTN_MODE_TO_ZH.get(attn_mode, "自注意力"),
                parent=parent_tag,
                callback=lambda s, a: _set_p("attn_mode", _ATTN_MODE_FROM_ZH.get(a, "self")),
            )
            dpg.add_combo(
                label="注意力模式",
                items=list(_MASK_TYPE_TO_ZH.values()),
                default_value=_MASK_TYPE_TO_ZH.get(mask_type, "全局因果"),
                parent=parent_tag,
                callback=lambda s, a: _set_p("mask_type", _MASK_TYPE_FROM_ZH.get(a, "causal")),
            )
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

        _render_explainer_card(
            parent_tag,
            "工作原理科普：注意力模块如何“读懂上下文”？",
            [
                "• 注意力模块会让句子里的每个词去“回头看”前面的词，找出最相关的信息并加权汇总，从而理解代词指代与前后文逻辑。",
                "• 切换到「局部滑窗」或「线性注意力」可大幅降低超长文本的显存占用；开启「QK 数值稳压」则能让深层网络训练更平稳、不易梯度爆炸。",
            ],
        )
    elif node.type == "SwiGLU":
        mult = float(node.params.get("mult", 2.6667))
        parent_w, _ = _parent_extent(parent_tag)
        w_dl = min(854, max(600, parent_w - 16))
        h_dl = 190
        ox = (w_dl - 810) // 2 - 16
        with dpg.drawlist(width=w_dl, height=h_dl, parent=parent_tag) as l2_ffn_dl:
            dpg.draw_rectangle((0, 0), (w_dl, h_dl), fill=BG_CANVAS, color=BORDER_SUBTLE, rounding=CARD_ROUNDING)
            ffn_hint = "双路门控加工流（提示：点击任意卡片可查看底层算子图）" if plain else "SwiGLU 双路门控流（提示：点击任意卡片可钻入 Level 3）"
            dpg.draw_text((16, 12), ffn_hint, size=13, color=(198, 210, 226, 255))

            # Input x
            _draw_centered_box(16 + ox, 86, 76, 48, "输入" if plain else "输入 x", (66, 134, 202, 230), (132, 192, 248, 255), 13)
            # Branch 1 (top): Gate Proj -> SiLU
            _draw_centered_box(130 + ox, 42, 110, 46, "门控投影" if plain else "Gate 投影", (66, 134, 202, 230), (132, 192, 248, 255), 13)
            _draw_centered_box(276 + ox, 42, 110, 46, "平滑激活" if plain else "SiLU 激活", (118, 156, 108, 235), (174, 214, 158, 255), 13)
            # Branch 2 (bottom): Up Proj
            _draw_centered_box(196 + ox, 128, 120, 46, "升维投影" if plain else "Up 投影", (66, 134, 202, 230), (132, 192, 248, 255), 13)
            # Merge: Mul -> Down Proj -> Output
            _draw_centered_box(432 + ox, 86, 126, 48, "门控相乘" if plain else "逐元素相乘 Mul", (158, 92, 188, 235), (214, 154, 238, 255), 13)
            _draw_centered_box(596 + ox, 86, 116, 48, "降维投影" if plain else "Down 投影", (66, 134, 202, 230), (132, 192, 248, 255), 13)
            _draw_centered_box(750 + ox, 86, 76, 48, "输出", (212, 126, 56, 230), (248, 182, 116, 255), 13)

            # Arrows
            dpg.draw_arrow((128 + ox, 65), (94 + ox, 102), color=ARROW_COLOR, thickness=2, size=5)
            dpg.draw_arrow((194 + ox, 151), (94 + ox, 118), color=ARROW_COLOR, thickness=2, size=5)
            dpg.draw_arrow((274 + ox, 65), (242 + ox, 65), color=ARROW_COLOR, thickness=2, size=5)
            dpg.draw_arrow((430 + ox, 102), (388 + ox, 65), color=ARROW_COLOR, thickness=2, size=5)
            dpg.draw_arrow((430 + ox, 118), (318 + ox, 151), color=ARROW_COLOR, thickness=2, size=5)
            dpg.draw_arrow((594 + ox, 110), (560 + ox, 110), color=ARROW_COLOR, thickness=2, size=5)
            dpg.draw_arrow((748 + ox, 110), (714 + ox, 110), color=ARROW_COLOR, thickness=2, size=5)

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
        w_dl = min(854, max(600, parent_w - 16))
        h_dl = 165
        with dpg.drawlist(width=w_dl, height=h_dl, parent=parent_tag) as l2_moe_dl:
            dpg.draw_rectangle((0, 0), (w_dl, h_dl), fill=BG_CANVAS, color=BORDER_SUBTLE, rounding=CARD_ROUNDING)
            dpg.draw_text((16, 12), "提示：多专家路由分工流（点击任意卡片可查看底层算子图）", size=13, color=(198, 210, 226, 255))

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
            cx_c = max(14, (w_dl - total_cw) // 2)
            for c_idx, (c_lbl, c_fill, c_bord, cw) in enumerate(cards):
                dpg.draw_rectangle((cx_c, 54), (cx_c + cw, 122), fill=c_fill, color=c_bord, rounding=6)
                lines = c_lbl.split("\n")
                for li, ln in enumerate(lines):
                    ty = 76 if len(lines) == 1 else 66 + li * 20
                    dpg.draw_text((cx_c + 12, ty), ln, size=13, color=(245, 248, 255, 255))
                if c_idx < len(cards) - 1:
                    dpg.draw_arrow((cx_c + cw + 24, 88), (cx_c + cw + 2, 88), color=(165, 185, 205, 220), thickness=2, size=5)
                cx_c += cw + 28

        if on_dive_l3 is not None:
            with dpg.item_handler_registry() as ihr_moe:
                dpg.add_item_clicked_handler(user_data=module_id, callback=lambda s, a, u: on_dive_l3(u))
            dpg.bind_item_handler_registry(l2_moe_dl, ihr_moe)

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
