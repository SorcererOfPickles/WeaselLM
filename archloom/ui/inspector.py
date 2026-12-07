"""GlobalConfig inspector panel."""

from __future__ import annotations

from typing import Callable

import dearpygui.dearpygui as dpg

from archloom.ui.state import AppState

_PLAIN_BLUEPRINT_NAMES: dict[str, str] = {
    "Llama-Style Baseline": "标准堆叠模型",
    "Looped Transformer": "循环共享模型",
    "MoE (8x2 Experts)": "多专家分工模型",
}


def render_inspector_panel(
    parent_tag: int | str,
    state: AppState,
    on_change: Callable[[], None],
) -> None:
    dpg.delete_item(parent_tag, children_only=True)
    gc = state.blueprint.global_config
    ps = gc.proxy_scale

    raw_name = state.blueprint.meta.name
    bp_name = _PLAIN_BLUEPRINT_NAMES.get(raw_name, raw_name) if state.plain_mode else raw_name
    dpg.add_text(f"当前蓝图: {bp_name}", parent=parent_tag, color=(180, 220, 255))
    dpg.add_separator(parent=parent_tag)
    dpg.add_text("模型核心旋钮" if state.plain_mode else "Global Config ($vars)", parent=parent_tag)

    def _update_int(field: str, val: int) -> None:
        setattr(gc, field, max(1, int(val)))
        state.recompute()
        on_change()

    def _add_int_with_tip(label: str, field: str, val: int, step: int, tip: str) -> None:
        item = dpg.add_input_int(
            label=label,
            default_value=val,
            step=step,
            user_data=field,
            parent=parent_tag,
            callback=lambda s, a, f: _update_int(f, a),
        )
        with dpg.tooltip(item):
            dpg.add_text(tip)

    if state.plain_mode:
        _add_int_with_tip("大脑宽度", "d_model", gc.d_model, 64, "每个 Token 的向量维度（模型宽度）")
        _add_int_with_tip("注意力头数", "n_heads", gc.n_heads, 1, "同时关注上下文的不同视角数量")
        _add_int_with_tip("KV 分组头数", "n_kv_heads", gc.n_kv_heads, 1, "省显存用的分组头数（需整除注意力头数）")
        _add_int_with_tip("思考层数", "n_layers", gc.n_layers, 1, "主干网络重复堆叠的层数")
        _add_int_with_tip("词汇量", "vocab_size", gc.vocab_size, 1000, "模型认识的词表大小")
    else:
        _add_int_with_tip("d_model", "d_model", gc.d_model, 64, "每个 Token 的向量维度（模型宽度）")
        _add_int_with_tip("n_heads", "n_heads", gc.n_heads, 1, "注意力头数（必须能整除 d_model）")
        _add_int_with_tip("n_kv_heads", "n_kv_heads", gc.n_kv_heads, 1, "KV 分组头数（GQA 省显存用，需整除 n_heads）")
        _add_int_with_tip("n_layers", "n_layers", gc.n_layers, 1, "主干网络重复堆叠的层数")
        _add_int_with_tip("vocab_size", "vocab_size", gc.vocab_size, 1000, "词表大小（决定嵌入层与输出头参数量）")
    if not state.plain_mode:
        dpg.add_separator(parent=parent_tag)
        dpg.add_text(f"Proxy: vocab={ps.vocab_size}, d={ps.d_model}, ratio={ps.layer_ratio}", parent=parent_tag)
