"""Split parameter, FLOPs, and linter diagnostics panel."""

from __future__ import annotations

import dearpygui.dearpygui as dpg

from weasellm.formatting import format_params
from weasellm.ui.i18n import is_en
from weasellm.ui.state import AppState
from weasellm.ui.tutorial import compute_theoretical_delta


def render_ledger_panel(parent_tag: int | str, state: AppState) -> None:
    dpg.delete_item(parent_tag, children_only=True)
    if state.inf_full is None or state.inf_proxy is None or state.baseline is None:
        return

    lf = state.inf_full.ledger
    lp = state.inf_proxy.ledger
    b = state.baseline

    if is_en():
        dpg.add_text("Model Health Report", parent=parent_tag, color=(130, 200, 255))
        dpg.add_text(f"  Total params:  {format_params(lf.total_params)} ({lf.total_params:,})", parent=parent_tag)
        dpg.add_text(f"  Model size:    {lf.weights_fp16_mb:.1f} MB (FP16)", parent=parent_tag)
        if lf.weights_fp16_mb < 1024:
            hint = "Runs on any laptop / consumer GPU"
        elif lf.weights_fp16_mb < 8192:
            hint = "Fits a mainstream desktop GPU (e.g. RTX 4070)"
        else:
            hint = "Needs a large-memory workstation"
        dpg.add_text(f"  Requirement:   {hint}", parent=parent_tag, color=(150, 230, 150))

        deltas = compute_theoretical_delta(state)
        if deltas:
            dpg.add_separator(parent=parent_tag)
            with dpg.group(horizontal=True, parent=parent_tag):
                dpg.add_text("Capability & cost delta:", color=(125, 195, 255))
                dpg.add_button(
                    label="Pin as baseline",
                    callback=lambda: (state.pin_current_as_baseline(), render_ledger_panel(parent_tag, state)),
                )
            for txt, col in deltas:
                dpg.add_text(f"  {txt}", parent=parent_tag, wrap=355, color=col)

        is_moe = any(n.type == "MoE" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        is_looped = any(n.type == "Repeat" and bool(n.params.get("share_weights", False)) for n in state.blueprint.graph.nodes)
        is_sw = any(n.type == "Attention" and n.params.get("mask_type") == "sliding_window" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        dpg.add_separator(parent=parent_tag)
        dpg.add_text("Notes:", parent=parent_tag, color=(255, 215, 130))
        if is_moe:
            dpg.add_text("• MoE enabled: large total capacity, only top-k experts run per token.", parent=parent_tag, wrap=330, color=(180, 235, 180))
        if is_looped:
            dpg.add_text("• Weight-shared loop: near one block of parameters.", parent=parent_tag, wrap=330, color=(180, 235, 180))
        if is_sw:
            dpg.add_text("• Sliding window: big long-context savings, keep at least one global layer.", parent=parent_tag, wrap=330, color=(255, 220, 130))
        if not (is_moe or is_looped or is_sw):
            dpg.add_text("• Standard dense stack: balanced baseline for ablations.", parent=parent_tag, wrap=330, color=(180, 210, 240))
    elif state.plain_mode:
        dpg.add_text("模型体检报告", parent=parent_tag, color=(130, 200, 255))
        dpg.add_text(f"  总参数量:   {format_params(lf.total_params)} ({lf.total_params:,})", parent=parent_tag)
        dpg.add_text(f"  模型体积:   {lf.weights_fp16_mb:.1f} MB", parent=parent_tag)
        if lf.weights_fp16_mb < 1024:
            hint = "普通笔记本 / 消费级显卡轻松可跑"
        elif lf.weights_fp16_mb < 8192:
            hint = "主流桌面显卡 (如 4070) 可跑"
        else:
            hint = "需要大显存工作站"
        dpg.add_text(f"  硬件门槛:   {hint}", parent=parent_tag, color=(150, 230, 150))

        deltas = compute_theoretical_delta(state)
        if deltas:
            dpg.add_separator(parent=parent_tag)
            with dpg.group(horizontal=True, parent=parent_tag):
                dpg.add_text("理论能力与代价变化:", color=(125, 195, 255))
                dpg.add_button(
                    label="锁定当前为基准",
                    callback=lambda: (state.pin_current_as_baseline(), render_ledger_panel(parent_tag, state)),
                )
            for txt, col in deltas:
                dpg.add_text(f"  {txt}", parent=parent_tag, wrap=355, color=col)

        # Plain-language architecture commentary
        is_moe = any(n.type == "MoE" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        is_looped = any(n.type == "Repeat" and bool(n.params.get("share_weights", False)) for n in state.blueprint.graph.nodes)
        is_sw = any(n.type == "Attention" and n.params.get("mask_type") == "sliding_window" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        dpg.add_separator(parent=parent_tag)
        dpg.add_text("架构点评:", parent=parent_tag, color=(255, 215, 130))
        if is_moe:
            dpg.add_text("• 已启用多专家分工：总参数大但每次只激活部分专家，推理更快。", parent=parent_tag, wrap=330, color=(180, 235, 180))
        if is_looped:
            dpg.add_text("• 已启用权重共享循环：参数量极省，适合探索深度推理。", parent=parent_tag, wrap=330, color=(180, 235, 180))
        if is_sw:
            dpg.add_text("• 已启用局部滑窗：大幅节省长文显存，建议保留至少一层全局注意力。", parent=parent_tag, wrap=330, color=(255, 220, 130))
        if not (is_moe or is_looped or is_sw):
            dpg.add_text("• 标准全连接堆叠：结构均衡，适合作为消融实验的基准线。", parent=parent_tag, wrap=330, color=(180, 210, 240))
    else:
        dpg.add_text("Full Model Ledger", parent=parent_tag, color=(130, 200, 255))
        dpg.add_text(f"  Total Params:       {lf.total_params:,}", parent=parent_tag)
        dpg.add_text(f"  Body Params:        {lf.body_params:,}", parent=parent_tag)
        dpg.add_text(f"  Active Body Params: {lf.active_body_params:,}", parent=parent_tag)
        dpg.add_text(f"  Embed+Head Params:  {lf.embed_head_params:,}", parent=parent_tag)
        dpg.add_text(f"  FP16 / Q4 Weights:  {lf.weights_fp16_mb:.1f} MB / {lf.weights_q4_mb:.1f} MB", parent=parent_tag)
        dpg.add_text(f"  KV Cache (32K/128K):{lf.kv_cache_32k_gb:.2f} GB / {lf.kv_cache_128k_gb:.2f} GB", parent=parent_tag)

        dpg.add_separator(parent=parent_tag)
        dpg.add_text("Wind-Tunnel Proxy & Baseline", parent=parent_tag, color=(130, 255, 180))
        dpg.add_text(f"  Proxy Body Params:  {lp.body_params:,}", parent=parent_tag)
        dpg.add_text(f"  Baseline Match:     d={b.d_model}, L={b.n_layers}, Body={b.body_params:,}", parent=parent_tag)

    dpg.add_separator(parent=parent_tag)
    diags = state.inf_full.diagnostics
    diag_title = f"Lint ({len(diags)})" if is_en() else (f"静态体检 ({len(diags)})" if state.plain_mode else f"Linter Diagnostics ({len(diags)})")
    dpg.add_text(diag_title, parent=parent_tag, color=(255, 200, 100))
    if not diags:
        ok_msg = "  OK, no structural issues." if is_en() else ("  一切正常，无结构问题" if state.plain_mode else "  No errors or warnings.")
        dpg.add_text(ok_msg, parent=parent_tag, color=(150, 230, 150))
    for diag in diags:
        col = (255, 100, 100) if diag.level == "error" else (255, 210, 100)
        if state.plain_mode and "L3 自定义图已接管模块" in diag.message:
            dpg.add_text("  提示：已启用自定义底层算子，导出时将使用该自定义结构", parent=parent_tag, wrap=360, color=col)
        else:
            dpg.add_text(f"  [{diag.level.upper()}] {diag.message}", parent=parent_tag, wrap=360, color=col)
