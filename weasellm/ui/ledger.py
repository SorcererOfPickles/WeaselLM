"""Split parameter, FLOPs, and linter diagnostics panel."""

from __future__ import annotations

import dearpygui.dearpygui as dpg

from weasellm.compiler.loop_regions import analyze_loops
from weasellm.compiler.loop_semantics import node_loop_spec
from weasellm.compiler.weight_binding import BINDABLE_NODE_TYPES, resolve_weight_bindings
from weasellm.formatting import format_params
from weasellm.ui.diagram import MOD_COMMENT_EN, MOD_COMMENT_ZH
from weasellm.ui.i18n import is_en
from weasellm.ui.state import AppState
from weasellm.ui.theme import draw_inverted_header, get_active_theme, get_tokens
from weasellm.ui.tutorial import compute_theoretical_delta


def _measured_activation_rate(state: AppState) -> float | None:
    """Measured MoD activation rate; only available after a real wind-tunnel run."""
    return getattr(state, "mod_actual_rate", None)


#: Row-4 telemetry chip grid inside the resource telemetry drawlist: 3 columns x 2 rows.
#: Row 1 = MoD TARGET / ACTUAL / LOOP; row 2 = TIE / two reserved (empty) cells.
#: The cell widths are sized to the longest labels, with a 4 px text pad and 4 px gaps.
TELEMETRY_DRAWLIST_WIDTH = 380
TELEMETRY_DRAWLIST_HEIGHT = 176
TELEMETRY_CHIP_COLUMNS: tuple[tuple[int, int], ...] = (
    (8, 150),
    (154, 252),
    (256, 372),
)
TELEMETRY_CHIP_ROWS: tuple[tuple[int, int], ...] = (
    (106, 124),
    (128, 146),
)
TELEMETRY_CHIP_TEXT_PAD = 4
TELEMETRY_CHIP_TEXT_OFFSET_Y = 2
#: (key, row index, column index, text size; ``None`` = reserved empty placeholder)
TELEMETRY_CHIP_CELLS: tuple[tuple[str, int, int, int | None], ...] = (
    ("mod_target", 0, 0, 12),
    ("actual", 0, 1, 12),
    ("loop", 0, 2, 11),
    ("tie", 1, 0, 12),
    ("reserved_1", 1, 1, None),
    ("reserved_2", 1, 2, None),
)


def telemetry_chip_rects() -> list[dict[str, int | str | None]]:
    """Pure geometry for the telemetry chip grid (shared by the renderer and tests)."""
    cells: list[dict[str, int | str | None]] = []
    for key, row, col, text_size in TELEMETRY_CHIP_CELLS:
        x0, x1 = TELEMETRY_CHIP_COLUMNS[col]
        y0, y1 = TELEMETRY_CHIP_ROWS[row]
        cells.append(
            {
                "key": key,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "text_x": x0 + TELEMETRY_CHIP_TEXT_PAD if text_size is not None else None,
                "text_y": y0 + TELEMETRY_CHIP_TEXT_OFFSET_Y if text_size is not None else None,
                "text_size": text_size,
            }
        )
    return cells


def _all_graphs(blueprint: object) -> list[object]:
    graphs = [getattr(blueprint, "graph", None)]
    graphs.extend(getattr(blueprint, "subgraphs", {}).values())
    return [graph for graph in graphs if graph is not None]


def _resolved_repeat_times(node: object, blueprint: object) -> int:
    raw = getattr(node, "params", {}).get("times", 1)
    if isinstance(raw, str) and raw.startswith("$"):
        raw = getattr(getattr(blueprint, "global_config", None), raw[1:], 1)
    try:
        times = int(raw)
    except (TypeError, ValueError):
        return 1
    return max(1, times)


def _has_weight_shared_loop(blueprint: object) -> bool:
    """True when any graph owns a Loop node (or a legacy loop-mode Repeat)."""
    return any(
        getattr(node, "type", None) in ("Repeat", "Loop")
        and node_loop_spec(
            getattr(node, "type", "Repeat"), getattr(node, "params", {}), blueprint
        ).is_loop
        for graph in _all_graphs(blueprint)
        for node in getattr(graph, "nodes", [])
    )


def _loop_components_shared(blueprint: object, node: object) -> tuple[bool, bool]:
    """(any_shared, any_unique) over the bindable components of a loop body."""
    params = getattr(node, "params", {})
    plan = resolve_weight_bindings(blueprint)
    if getattr(node, "type", "Repeat") == "Loop":
        # The Loop node is a controller: inspect the components of its body region
        # (Repeat subgraph components or direct region nodes).
        analysis = analyze_loops(blueprint)
        region = analysis.regions.get(getattr(node, "id", ""))
        if region is None:
            return False, False
        node_map = {n.id: n for n in getattr(blueprint, "graph").nodes}
        shared = unique = False
        for bid in region.body_order:
            bn = node_map.get(bid)
            if bn is None:
                continue
            if bn.type == "Repeat":
                sg_id = str(bn.params.get("subgraph", ""))
                sg = getattr(blueprint, "subgraphs", {}).get(sg_id)
                members = [sn for sn in (sg.nodes if sg is not None else []) if sn.type in BINDABLE_NODE_TYPES]
                pairs = [(sg_id, sn) for sn in members]
            elif bn.type in BINDABLE_NODE_TYPES:
                pairs = [(None, bn)]
            else:
                pairs = []
            for scope_id, sn in pairs:
                bt = plan.get(scope_id, sn.id)
                if bt is not None and bt.mode != "unique":
                    shared = True
                else:
                    unique = True
        return shared, unique
    spec = node_loop_spec(getattr(node, "type", "Repeat"), params, blueprint)
    if spec.is_loop and spec.legacy_all_shared:
        return True, False
    sg = getattr(blueprint, "subgraphs", {}).get(str(params.get("subgraph", "")))
    if sg is None:
        return False, False
    shared = unique = False
    for sn in sg.nodes:
        if sn.type not in BINDABLE_NODE_TYPES:
            continue
        bt = plan.get(str(params.get("subgraph", "")), sn.id)
        if bt is not None and bt.mode != "unique":
            shared = True
        else:
            unique = True
    return shared, unique


def loop_chip_status(blueprint: object) -> tuple[str, bool]:
    """Telemetry label/active flag for genuine repeated execution.

    Only a Loop node with more than one pass actually re-executes its body.
    Layers that merely share FFN weights in a static stack (``mode="stack"`` with
    ``repeat_shared`` bindings, e.g. ``selectively_tied`` / ``photon_mod_loop``) are
    not loops, so they show ``LOOP: N/A``.
    """
    passes = 0
    for graph in _all_graphs(blueprint):
        for node in getattr(graph, "nodes", []):
            if getattr(node, "type", None) not in ("Repeat", "Loop"):
                continue
            spec = node_loop_spec(
                getattr(node, "type", "Repeat"), getattr(node, "params", {}), blueprint
            )
            if spec.is_loop and spec.times > 1:
                passes += spec.times
    if passes:
        return f"LOOP: FULL ×{passes}", True
    return "LOOP: N/A", False


def tie_chip_status(blueprint: object) -> tuple[str, bool]:
    """Telemetry label/active flag for weight sharing/tying (independent of loops)."""
    has_loop_shared = False
    for graph in _all_graphs(blueprint):
        for node in getattr(graph, "nodes", []):
            if getattr(node, "type", None) not in ("Repeat", "Loop"):
                continue
            spec = node_loop_spec(
                getattr(node, "type", "Repeat"), getattr(node, "params", {}), blueprint
            )
            if not spec.is_loop:
                continue
            shared, unique = _loop_components_shared(blueprint, node)
            if shared and not unique:
                return "TIE: FULL-TIED", True
            if shared:
                has_loop_shared = True
    plan = resolve_weight_bindings(blueprint)
    if has_loop_shared or any(
        bt.mode in ("repeat_shared", "group_shared") for bt in plan.bindings.values()
    ):
        return "TIE: SELECTIVE", True
    return "TIE: N/A", False


def depth_summary_line(ledger: object, *, looped: bool) -> str:
    """One-line depth semantics, pure and testable.

    Loop models spell the execution depth out as **passes** (the Repeat's execution
    count, ``times`` / runtime ``num_loops``) so it cannot be read as the physical
    layer count.  Non-loop models keep the historical ``stage(s)`` wording.
    """
    physical = int(getattr(ledger, "physical_depth", 0))
    execution = int(getattr(ledger, "execution_depth", 0))
    if looped:
        unit = "pass" if execution == 1 else "passes"
        execution_txt = f"{execution} {unit}"
    else:
        execution_txt = f"{execution} stage(s)"
    total_params = int(getattr(ledger, "total_params", 0))
    flops = int(getattr(ledger, "flops_per_token", 0))
    return (
        f"DEPTH physical={physical} block(s) | execution={execution_txt} | "
        f"unique params={total_params:,} | execution FLOPs/token={flops:,}"
    )


def static_coverage_lines(ledger: object) -> list[str]:
    """Human-readable list of non-exact static measurements (pure, testable).

    Nothing is ever rendered as a silent ``0``: modules whose parameters or FLOPs
    cannot be measured statically are shown as ``Unknown`` and modules measured with
    a documented fallback are shown as ``≈`` (estimated).
    """
    param_stat = getattr(ledger, "param_stat", None)
    flops_stat = getattr(ledger, "flops_stat", None)
    lines: list[str] = []
    if param_stat is not None and not param_stat.is_exact:
        lines.append(f"params: {param_stat.format()} — {param_stat.detail}")
    if flops_stat is not None and not flops_stat.is_exact:
        lines.append(f"FLOPs/token: {flops_stat.format()} — {flops_stat.detail}")
    for ms in getattr(ledger, "module_stats", []):
        if ms.field == "expert_level":
            continue  # informational only, not part of the totals
        lines.append(f"{ms.module} [{ms.field}] {ms.stat.format()}" + (f" — {ms.stat.detail}" if ms.stat.detail else ""))
    return lines


def _render_amber_telemetry(parent_tag: int | str, state: AppState, show_header: bool = True) -> None:
    """Render Soyuz/BRT-inspired Scientific Telemetry Instrument Panel in amber mode."""
    assert state.inf_full is not None
    lf = state.inf_full.ledger
    tok = get_tokens()

    if show_header:
        draw_inverted_header(
            parent_tag,
            "[02]",
            "RESOURCE TELEMETRY" if is_en() else "资源遥测",
            "STATIC EST.",
        )

    dl = dpg.add_drawlist(width=TELEMETRY_DRAWLIST_WIDTH, height=TELEMETRY_DRAWLIST_HEIGHT, parent=parent_tag)
    dpg.draw_rectangle(
        (0, 0),
        (TELEMETRY_DRAWLIST_WIDTH, TELEMETRY_DRAWLIST_HEIGHT),
        color=tok["border_structural"],
        fill=(12, 13, 10, 255),
        parent=dl,
    )

    # Row 1: Primary parameter readout + FP16 MiB readout (both size=24)
    dpg.draw_text(
        (8, 5),
        format_params(lf.total_params),
        color=tok["text_primary"],
        size=24,
        parent=dl,
    )
    dpg.draw_text(
        (160, 5),
        f"{lf.weights_fp16_mb:.1f} MiB",
        color=tok["accent"],
        size=24,
        parent=dl,
    )
    dpg.draw_text(
        (160, 28),
        f"Q4: {lf.weights_q4_mb:.0f} MiB  |  KV 128K: {lf.kv_cache_128k_gb:.2f} GB",
        color=tok["text_secondary"],
        size=12,
        parent=dl,
    )

    # Row 2: Segmented VRAM Budget Bar (12 discrete cells, 8 GB budget)
    dpg.draw_text((8, 46), "FP16 WT / 8GB", color=tok["text_secondary"], size=12, parent=dl)
    vram_gb = lf.weights_fp16_mb / 1024.0
    over_budget = vram_gb > 8.0
    lit_cells = min(12, max(1, int(round((vram_gb / 8.0) * 12)))) if vram_gb > 0 else 0
    cell_lit_col = tok["error"] if over_budget else tok["accent"]
    for i in range(12):
        cx = 96 + i * 22
        is_lit = i < lit_cells
        dpg.draw_rectangle(
            (cx, 45),
            (cx + 18, 60),
            color=cell_lit_col if is_lit else tok["border_structural"],
            fill=cell_lit_col if is_lit else (22, 23, 17, 255),
            parent=dl,
        )

    # Row 3: Parameter Composition Bar (Body % vs Embed+Head %)
    dpg.draw_text((8, 72), "BODY/EMB", color=tok["text_secondary"], size=13, parent=dl)
    total_p = max(1, lf.total_params)
    body_ratio = max(0.0, min(1.0, lf.body_params / total_p))
    bar_x0, bar_w = 96, 260
    body_w = int(round(bar_w * body_ratio))
    if body_w > 0:
        dpg.draw_rectangle(
            (bar_x0, 72),
            (bar_x0 + body_w, 86),
            color=tok["accent"],
            fill=tok["accent"],
            parent=dl,
        )
    if body_w < bar_w:
        dpg.draw_rectangle(
            (bar_x0 + body_w, 72),
            (bar_x0 + bar_w, 86),
            color=(152, 128, 71, 255),
            fill=(152, 128, 71, 255),
            parent=dl,
        )
    dpg.draw_text(
        (bar_x0, 89),
        f"BODY {body_ratio * 100:.0f}%  |  EMB+HEAD {(1.0 - body_ratio) * 100:.0f}%",
        color=tok["text_secondary"],
        size=12,
        parent=dl,
    )

    # Row 4: Real MoD / Loop / Tie Status Cells (N/A if inactive).  Loop (repeated
    # execution) and weight tying are shown as two separate chips.
    mod_val: float | None = None
    for n in state.blueprint.graph.nodes:
        if n.type in ("Repeat", "Loop"):
            cap = float(n.params.get("mod_capacity", 1.0))
            if cap < 1.0:
                mod_val = cap if mod_val is None else min(mod_val, cap)

    mod_active = mod_val is not None
    # Two distinct numbers: the capacity we *schedule* (target) and what the model
    # actually routed (measured). The latter is N/A until a wind-tunnel run reports it.
    measured = _measured_activation_rate(state)
    mod_txt = f"MoD TARGET {int(round(mod_val * 100))}%" if mod_active else "MoD TARGET N/A"
    act_txt = f"ACTUAL {int(round(measured * 100))}%" if measured is not None else "ACTUAL N/A"
    loop_txt, loop_active = loop_chip_status(state.blueprint)
    tie_txt, tie_active = tie_chip_status(state.blueprint)
    chip_labels = {
        "mod_target": mod_txt,
        "actual": act_txt,
        "loop": loop_txt,
        "tie": tie_txt,
    }
    chip_tones = {
        "mod_target": "accent" if mod_active else "inactive",
        "actual": "success" if measured is not None else "inactive",
        "loop": "success" if loop_active else "inactive",
        "tie": "success" if tie_active else "inactive",
    }
    chip_fills = {
        "accent": (28, 26, 16, 255),
        "success": (24, 28, 18, 255),
        "inactive": (16, 17, 13, 255),
    }
    for rect in telemetry_chip_rects():
        key = str(rect["key"])
        if key not in chip_labels:
            # Reserved placeholder for a future indicator: dim outline, no text.
            dpg.draw_rectangle(
                (rect["x0"], rect["y0"]),
                (rect["x1"], rect["y1"]),
                color=tok["border_structural"],
                fill=(14, 15, 11, 255),
                parent=dl,
            )
            continue
        tone = chip_tones[key]
        border = tok["accent"] if tone == "accent" else tok["success"] if tone == "success" else tok["border_structural"]
        text_col = tok["accent"] if tone == "accent" else tok["success"] if tone == "success" else tok["text_secondary"]
        dpg.draw_rectangle(
            (rect["x0"], rect["y0"]),
            (rect["x1"], rect["y1"]),
            color=border,
            fill=chip_fills[tone],
            parent=dl,
        )
        dpg.draw_text(
            (rect["text_x"], rect["text_y"]),
            chip_labels[key],
            color=text_col,
            size=rect["text_size"],
            parent=dl,
        )

    # Row 5: Graph validation status line (below the 2-row chip grid)
    err_count = len(state.inf_full.errors) if state.inf_full and hasattr(state.inf_full, "errors") else 0
    val_col = tok["success"] if err_count == 0 else tok["error"]
    val_left = "GRAPH VALIDATED" if err_count == 0 else "GRAPH ERROR"
    val_right = f"ERR {err_count:02d}"
    dpg.draw_line((8, 151), (372, 151), color=tok["border_structural"], thickness=1, parent=dl)
    dpg.draw_text((8, 154), val_left, color=val_col, size=13, parent=dl)
    dpg.draw_text((322, 154), val_right, color=val_col, size=13, parent=dl)


def render_ledger_panel(parent_tag: int | str, state: AppState, show_header: bool = True) -> None:
    dpg.delete_item(parent_tag, children_only=True)
    if state.inf_full is None or state.inf_proxy is None or state.baseline is None:
        return

    lf = state.inf_full.ledger
    lp = state.inf_proxy.ledger
    b = state.baseline
    looped_model = _has_weight_shared_loop(state.blueprint)

    # Capacity (target) is a schedule knob; only a wind-tunnel run measures the real rate.
    mod_cap: float | None = None
    for node in state.blueprint.graph.nodes:
        if node.type in ("Repeat", "Loop"):
            cap = float(node.params.get("mod_capacity", 1.0))
            if cap < 1.0:
                mod_cap = cap if mod_cap is None else min(mod_cap, cap)
    measured_rate = _measured_activation_rate(state)

    if get_active_theme() == "amber":
        _render_amber_telemetry(parent_tag, state, show_header=show_header)
        if mod_cap is not None:
            dpg.add_text(
                MOD_COMMENT_EN if is_en() else MOD_COMMENT_ZH,
                parent=parent_tag,
                wrap=355,
                color=get_tokens()["accent"],
            )
            dpg.add_text(
                (
                    f"  TARGET RATE = {int(round(mod_cap * 100))}% (capacity)  |  "
                    f"ACTUAL RATE = {f'{int(round(measured_rate * 100))}%' if measured_rate is not None else 'N/A (not measured)'}"
                ),
                parent=parent_tag,
                wrap=355,
                color=get_tokens()["text_secondary"],
            )
        deltas = compute_theoretical_delta(state)
        if deltas:
            with dpg.group(horizontal=True, parent=parent_tag):
                dpg.add_text(
                    "Capability & cost delta:" if is_en() else "理论能力与代价变化:",
                    color=get_tokens()["accent"],
                )
                dpg.add_button(
                    label="Pin baseline" if is_en() else "锁定基准",
                    callback=lambda: (state.pin_current_as_baseline(), render_ledger_panel(parent_tag, state, show_header=show_header)),
                )
            for txt, col in deltas:
                dpg.add_text(f"  {txt}", parent=parent_tag, wrap=355, color=col)
    elif is_en():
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
                    callback=lambda: (state.pin_current_as_baseline(), render_ledger_panel(parent_tag, state, show_header=show_header)),
                )
            for txt, col in deltas:
                dpg.add_text(f"  {txt}", parent=parent_tag, wrap=355, color=col)

        is_moe = any(n.type == "MoE" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        is_looped = _has_weight_shared_loop(state.blueprint)
        is_sw = any(n.type == "Attention" and n.params.get("mask_type") == "sliding_window" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        dpg.add_separator(parent=parent_tag)
        dpg.add_text("Notes:", parent=parent_tag, color=(255, 215, 130))
        if mod_cap is not None:
            dpg.add_text(f"• {MOD_COMMENT_EN}", parent=parent_tag, wrap=330, color=(180, 235, 180))
            dpg.add_text(
                f"  TARGET RATE {int(round(mod_cap * 100))}% (capacity) / "
                f"ACTUAL RATE {f'{int(round(measured_rate * 100))}%' if measured_rate is not None else 'N/A'}",
                parent=parent_tag,
                wrap=330,
                color=(255, 220, 130),
            )
        if is_moe:
            dpg.add_text("• MoE enabled: large total capacity, only top-k experts run per token.", parent=parent_tag, wrap=330, color=(180, 235, 180))
        if is_looped:
            dpg.add_text(
                f"• Loop controller: {lf.physical_depth} distinct body stage(s) executed for "
                f"{lf.execution_depth} stage execution(s) per forward "
                f"(execution depth = body stages × Loop.times; runtime num_loops overrides "
                f"the pass count); shared components are counted once, per-component "
                f"weight_binding on the body decides cross-pass sharing.",
                parent=parent_tag,
                wrap=330,
                color=(180, 235, 180),
            )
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
                    callback=lambda: (state.pin_current_as_baseline(), render_ledger_panel(parent_tag, state, show_header=show_header)),
                )
            for txt, col in deltas:
                dpg.add_text(f"  {txt}", parent=parent_tag, wrap=355, color=col)

        # Plain-language architecture commentary
        is_moe = any(n.type == "MoE" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        is_looped = _has_weight_shared_loop(state.blueprint)
        is_sw = any(n.type == "Attention" and n.params.get("mask_type") == "sliding_window" for sg in state.blueprint.subgraphs.values() for n in sg.nodes)
        dpg.add_separator(parent=parent_tag)
        dpg.add_text("架构点评:", parent=parent_tag, color=(255, 215, 130))
        if mod_cap is not None:
            dpg.add_text(f"• {MOD_COMMENT_ZH}", parent=parent_tag, wrap=330, color=(180, 235, 180))
            dpg.add_text(
                f"  目标激活率 {int(round(mod_cap * 100))}%（容量）/ "
                f"实测激活率 {f'{int(round(measured_rate * 100))}%' if measured_rate is not None else 'N/A（未实测）'}",
                parent=parent_tag,
                wrap=330,
                color=(255, 220, 130),
            )
        if is_moe:
            dpg.add_text("• 已启用多专家分工：总参数大但每次只激活部分专家，推理更快。", parent=parent_tag, wrap=330, color=(180, 235, 180))
        if is_looped:
            dpg.add_text(
                f"• 已启用 Loop 控制器：循环体 {lf.physical_depth} 个物理阶段，每次前向执行 "
                f"{lf.execution_depth} 次（执行深度 = 循环体阶段 × Loop.times，"
                f"运行时可用 num_loops 覆盖遍数）；循环体组件由自己的 weight_binding "
                f"决定是否跨遍共享，共享组件只计一次。",
                parent=parent_tag,
                wrap=330,
                color=(180, 235, 180),
            )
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
    # Depth semantics, stated once for every model: physical blocks vs executed stages,
    # the deduplicated parameter count, and the FLOPs that scale with execution depth.
    dpg.add_text(
        depth_summary_line(lf, looped=looped_model),
        parent=parent_tag,
        wrap=380,
        color=get_tokens()["text_secondary"],
    )
    if mod_cap is not None:
        # Target capacity is a schedule knob; each layer's measured rate is the compute.
        dpg.add_text(
            (
                "MoD per-layer activation (target capacity vs measured rate):"
                if is_en()
                else "MoD 逐层激活（目标容量 vs 实测激活率）:"
            ),
            parent=parent_tag,
            color=get_tokens()["accent"],
        )
        details = list(getattr(state, "mod_layer_details", []) or [])
        rates = list(getattr(state, "mod_layer_rates", []) or [])
        if details:
            for index, row in enumerate(details):
                target = row.get("target_capacity")
                actual = row.get("actual_rate")
                target_txt = f"{float(target):.1%}" if isinstance(target, (int, float)) else "N/A"
                actual_txt = f"{float(actual):.4%}" if isinstance(actual, (int, float)) else "N/A"
                flops = row.get("actual_flops_per_token")
                flops_txt = f" | FLOPs/token {int(flops):,}" if isinstance(flops, (int, float)) else ""
                dpg.add_text(
                    f"  {row.get('name', f'layer {index + 1}')}: target {target_txt} / measured {actual_txt}{flops_txt}",
                    parent=parent_tag,
                    wrap=380,
                    color=get_tokens()["text_secondary"],
                )
        elif rates:
            dpg.add_text(
                "  " + ", ".join(f"{rate:.4%}" for rate in rates),
                parent=parent_tag,
                wrap=380,
                color=get_tokens()["text_secondary"],
            )
        else:
            dpg.add_text(
                (
                    "  N/A (run the Wind Tunnel to measure each layer)"
                    if is_en()
                    else "  N/A（运行风洞后逐层实测）"
                ),
                parent=parent_tag,
                wrap=380,
                color=get_tokens()["text_secondary"],
            )
        dpg.add_text(
            (
                "  Caveat: target capacity is NOT the compute ratio; with causal_threshold "
                "per-layer rates vary (measured 3.125%-98.4375%, mean 49.02% in review). "
                "Actual MoD FLOPs = dense x measured rate."
                if is_en()
                else "  注意：目标容量不等于实际计算比例；causal_threshold 下各层激活率差异很大"
                "（评审实测 3.125%-98.4375%，均值 49.02%）。实际 MoD FLOPs = dense × 实测激活率。"
            ),
            parent=parent_tag,
            wrap=380,
            color=get_tokens()["accent"],
        )

    dpg.add_separator(parent=parent_tag)
    coverage = static_coverage_lines(lf)
    if coverage:
        dpg.add_text(
            "Static coverage (never a silent 0):" if is_en() else "静态覆盖（未知量不伪报为 0）:",
            parent=parent_tag,
            color=(255, 200, 100),
        )
        for line in coverage:
            dpg.add_text(f"  {line}", parent=parent_tag, wrap=360, color=(255, 210, 100))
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
