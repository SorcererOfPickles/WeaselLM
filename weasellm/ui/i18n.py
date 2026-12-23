"""Minimal i18n table. Chinese is the default; English is opt-in via the Language menu."""

from __future__ import annotations

_LANG = {"code": "zh"}

_TABLE: dict[str, tuple[str, str]] = {
    # menu bar
    "menu.file": ("文件", "File"),
    "menu.presets": ("预设", "Presets"),
    "menu.edit": ("编辑", "Edit"),
    "menu.actions": ("操作", "Actions"),
    "menu.help": ("帮助", "Help"),
    "menu.language": ("语言", "Language"),
    "menu.add_node": ("添加节点", "Add Node"),
    "menu.project": ("工程", "Project"),
    # project (lightweight multi-model project)
    "project.new": ("新建工程…", "New Project…"),
    "project.open": ("打开工程…", "Open Project…"),
    "project.models": ("模型列表", "Model List"),
    "project.add_current": ("添加当前模型到工程", "Add Current Model"),
    "project.open_selected": ("打开选中模型", "Open Selected Model"),
    "project.rename": ("重命名模型…", "Rename Model…"),
    "project.duplicate": ("复制模型", "Duplicate Model"),
    "project.export_current": ("导出当前模型", "Export Current Model"),
    "project.export_all": ("导出全部模型", "Export All Models"),
    # file menu
    "file.new": ("新建空白模型", "New Blank Model"),
    "file.open": ("打开工程 (.loom)…  [Ctrl+O]", "Open Project (.loom)…  [Ctrl+O]"),
    "file.save_as": ("另存为 (.loom)…  [Ctrl+Shift+S]", "Save As (.loom)…  [Ctrl+Shift+S]"),
    "file.save": ("保存工程 (.loom) [Ctrl+S]", "Save Project (.loom) [Ctrl+S]"),
    "file.export_png": ("导出当前画布图片 (PNG)", "Export Canvas as PNG"),
    # presets
    "preset.llama": ("Llama（标准堆叠）", "Llama (standard stack)"),
    "preset.looped": ("Looped（16 层 × 2 遍）", "Looped (16 layers × 2 passes)"),
    "preset.moe": ("MoE（多专家分工）", "MoE (mixture of experts)"),
    "preset.yoco": ("YOCO（跨层 KV 共享）", "YOCO (shared KV)"),
    "preset.selectively_tied": ("Selectively Tied（选择性权重共享，非循环）", "Selectively Tied (FFN shared, not a loop)"),
    "preset.photon_mod_loop": (
        "PHOTON MoD（分层 + MoD + FFN 选择性共享）",
        "PHOTON MoD (layered + MoD + selective FFN sharing)",
    ),
    "preset.blank": ("从零新建空白模型", "Start from blank"),
    # edit
    "edit.undo": ("撤销 (Ctrl+Z)", "Undo (Ctrl+Z)"),
    "edit.redo": ("重做 (Ctrl+Y)", "Redo (Ctrl+Y)"),
    "edit.autolayout": ("整理排版 · 横向 (L)", "Auto Layout: Horizontal (L)"),
    "edit.autolayout_vertical": ("整理排版 · 纵向 (Shift+L)", "Auto Layout: Vertical (Shift+L)"),
    "edit.autolayout_semantic": ("整理排版 · 语义 U 形 (G)", "Auto Layout: Semantic (G)"),
    "edit.autolayout_compact": ("整理排版 · 紧凑", "Auto Layout: Compact"),
    "edit.autolayout_fit": ("排版后适配视图 (Fit)", "Fit to View after layout"),
    "edit.autolayout_selected": ("仅整理选中节点", "Layout Selected Nodes Only"),
    "edit.copy_json": ("复制架构蓝图 (JSON)", "Copy Blueprint (JSON)"),
    "edit.new_block": ("新建模块子图", "New Block Subgraph"),
    # node editing (RC2)
    "edit.copy_nodes": ("复制节点 (Ctrl+C)", "Copy Nodes (Ctrl+C)"),
    "edit.paste_nodes": ("粘贴节点 (Ctrl+V)", "Paste Nodes (Ctrl+V)"),
    "edit.paste_shared": ("共享粘贴 (Ctrl+Shift+V)", "Paste + Share Weights (Ctrl+Shift+V)"),
    "edit.duplicate_nodes": ("原地复制 (Ctrl+D)", "Duplicate (Ctrl+D)"),
    "edit.select_all": ("全选当前图 (Ctrl+A)", "Select All in Graph (Ctrl+A)"),
    # actions
    "action.dry_run": ("导出并校验 (--dry-run)", "Export & Verify (--dry-run)"),
    "action.wind_tunnel": ("启动风洞测试", "Start Wind Tunnel"),
    "action.wind_tunnel_stop": ("中断风洞测试", "Stop Wind Tunnel"),
    "action.export_code": ("导出代码", "Export Code"),
    "export.verify": ("导出后校验 (--dry-run)", "Verify after export (--dry-run)"),
    # help
    "help.diag_zip": ("导出报错诊断包 (.zip)", "Export Diagnostic Bundle (.zip)"),
    # panels
    "panel.log": ("运行日志", "Run Log"),
    "panel.plot": ("风洞误差曲线（横轴：训练步数）", "Wind-Tunnel Loss (x: step)"),
    "panel.series_proxy": ("当前模型", "Current model"),
    "panel.series_base": ("基准模型", "Baseline"),
    "panel.inspector": ("模型核心旋钮", "Model Knobs"),
    "panel.ledger": ("模型体检报告", "Model Health Report"),
    # mode / tutorial chrome
    "mode.beginner": ("新手模式", "Beginner"),
    "mode.hardcore": ("硬核模式", "Hardcore"),
    "tutorial.title": ("新手教程", "Tutorial"),
    "tutorial.hide": ("隐藏教程", "Hide Tutorial"),
    "tutorial.prev": ("< 上一关", "< Prev"),
    "tutorial.next": ("下一关 >", "Next >"),
    "tutorial.progress": ("教程 {cur}/{total}", "Tutorial {cur}/{total}"),
    "tutorial.done": ("✓ 已完成", "✓ Done"),
    "tutorial.step": ("操作：", "Do: "),
    "tutorial.why": ("原理：", "Why: "),
    "tutorial.impact": ("影响：", "Impact: "),
    "tutorial.hidden": ("显示教程", "Show Tutorial"),
    # breadcrumb / canvas
    "crumb.overview": ("模型总览", "Overview"),
    "crumb.block": ("标准思考层", "Transformer Block"),
    "crumb.attn": ("注意力模块", "Attention"),
    "crumb.ffn": ("前馈网络", "Feed-Forward"),
    "crumb.tensor": ("底层算子图", "Tensor Graph"),
    "crumb.back": ("返回此层级", "Go back to this level"),
    # diagram
    "arch.standard": ("标准堆叠架构", "Standard Stack"),
    "arch.looped": ("16 层 × 2 遍循环架构", "Looped (16 layers × 2 passes)"),
    "arch.yoco": ("YOCO 跨层 KV 共享架构", "YOCO (shared KV)"),
    "arch.title": ("{name}  |  共 {n} 层（点击任意层可钻入查看）", "{name}  |  {n} layers (click a layer to dive in)"),
    # loop parameter labels / hints (display-only: stored keys stay mode/body_layers/times/...).
    # Both languages are always present so the distinction is visible in either UI mode.
    "param.Repeat.mode.label": ("循环模式 / Loop mode", "Loop mode / 循环模式"),
    "param.Repeat.mode.hint": (
        "旧版字段：loop 语义迁移为 Repeat 循环体 + Loop 控制器 + 反馈接线；"
        "stack = 静态展开堆叠（非循环）：按 times 展开独立层。新项目不再写 mode。 / "
        "Legacy field: loop semantics migrate to Repeat(body) + Loop(controller) + feedback "
        "wiring; stack = static expanded stack (not a loop): times independent layers. New "
        "projects do not write mode.",
        "Legacy field: loop semantics migrate to Repeat(body) + Loop(controller) + feedback "
        "wiring; stack = static expanded stack (not a loop): times independent layers. New "
        "projects do not write mode. / "
        "旧版字段：loop 语义迁移为 Repeat 循环体 + Loop 控制器 + 反馈接线；"
        "stack = 静态展开堆叠（非循环）：按 times 展开独立层。新项目不再写 mode。",
    ),
    "param.Repeat.body_layers.label": ("循环体层数（旧版） / Body layers (legacy)", "Body layers (legacy) / 循环体层数（旧版）"),
    "param.Repeat.body_layers.hint": (
        "旧版字段：迁移为 Repeat 循环体的 times（独立层数）与 Loop 控制器的执行遍数；"
        "新结构没有 Loop.body_layers。 / "
        "Legacy field: migrates to the Repeat body's times (independent layers) plus the Loop "
        "controller's pass count; the new structure has no Loop.body_layers.",
        "Legacy field: migrates to the Repeat body's times (independent layers) plus the Loop "
        "controller's pass count; the new structure has no Loop.body_layers. / "
        "旧版字段：迁移为 Repeat 循环体的 times（独立层数）与 Loop 控制器的执行遍数；"
        "新结构没有 Loop.body_layers。",
    ),
    "param.Repeat.times.label": ("执行遍数 / Execution passes", "Execution passes / 执行遍数"),
    "param.Repeat.times.hint": (
        "Loop 控制器的执行遍数：整个循环体区域顺序执行多少遍；不等于物理层数。"
        "静态 Repeat 堆叠中 times 是展开的独立层数。值写 $n_layers 时跟随全局 n_layers，"
        "运行时 num_loops 可覆盖执行遍数（若有组件不跨遍共享，则受 times 上限约束）。 / "
        "How many passes execute the loop body region; this is NOT the physical layer count. "
        "On a static Repeat stack, times is the number of expanded independent layers. "
        "$n_layers follows the global n_layers and runtime num_loops overrides the passes "
        "(capped by times when a component is not shared across passes).",
        "How many passes execute the loop body region; this is NOT the physical layer count. "
        "On a static Repeat stack, times is the number of expanded independent layers. "
        "$n_layers follows the global n_layers and runtime num_loops overrides the passes "
        "(capped by times when a component is not shared across passes). / "
        "Loop 控制器的执行遍数：整个循环体区域顺序执行多少遍；不等于物理层数。"
        "静态 Repeat 堆叠中 times 是展开的独立层数。值写 $n_layers 时跟随全局 n_layers，"
        "运行时 num_loops 可覆盖执行遍数（若有组件不跨遍共享，则受 times 上限约束）。",
    ),
    # legacy (migrated) keys: kept readable for un-migrated in-memory blueprints.
    "param.Repeat.inner_layers.label": (
        "每遍层数（旧版） / Layers per pass (legacy)",
        "Layers per pass (legacy) / 每遍层数（旧版）",
    ),
    "param.Repeat.inner_layers.hint": (
        "旧版字段，已迁移为 Repeat 循环体 + Loop 控制器 + 反馈接线与组件级 weight_binding。 / "
        "Legacy field, migrated to Repeat(body) + Loop(controller) + feedback wiring with "
        "per-component weight_binding.",
        "Legacy field, migrated to Repeat(body) + Loop(controller) + feedback wiring with "
        "per-component weight_binding. / "
        "旧版字段，已迁移为 Repeat 循环体 + Loop 控制器 + 反馈接线与组件级 weight_binding。",
    ),
    "param.Repeat.share_weights.label": (
        "权重共享（旧版） / Share weights (legacy)",
        "Share weights (legacy) / 权重共享（旧版）",
    ),
    "param.Repeat.share_weights.hint": (
        "旧版字段，已迁移为 Repeat 循环体 + Loop 控制器；share_weights=True 时循环体组件设为 "
        "repeat_shared（跨遍共享），不再由 Loop 节点整体控制。 / "
        "Legacy field, migrated to Repeat(body) + Loop(controller); share_weights=True sets the "
        "body components repeat_shared across passes; no longer a whole-loop boolean.",
        "Legacy field, migrated to Repeat(body) + Loop(controller); share_weights=True sets the "
        "body components repeat_shared across passes; no longer a whole-loop boolean. / "
        "旧版字段，已迁移为 Repeat 循环体 + Loop 控制器；share_weights=True 时循环体组件设为 "
        "repeat_shared（跨遍共享），不再由 Loop 节点整体控制。",
    ),
    "loop.sharing.title": (
        "权重共享（跨循环遍复用） / Weight Sharing (reuse across passes)",
        "Weight Sharing (reuse across passes) / 权重共享（跨循环遍复用）",
    ),
    "loop.sharing.hint": (
        "勾选 = Loop 在所有循环遍之间复用该组件的同一组参数（share_attention / share_ffn / "
        "share_norm = True，默认开启）；不勾选 = 每一遍拥有独立参数（False，按遍复制）。"
        "修改直接写到 Loop 节点自己的参数；循环体 Repeat 的各层始终相互独立，"
        "不使用 body 节点的 weight_binding（那是非循环 Repeat 的跨层共享机制）。 / "
        "Checked = the Loop reuses one parameter set for that component across all passes "
        "(share_attention / share_ffn / share_norm = True, the default); unchecked = per-pass "
        "copies (False). Changes are written to the Loop node's own params; the Repeat body "
        "layers stay independent and body weight_binding (the non-loop Repeat cross-layer "
        "mechanism) is not used.",
        "Checked = the Loop reuses one parameter set for that component across all passes "
        "(share_attention / share_ffn / share_norm = True, the default); unchecked = per-pass "
        "copies (False). Changes are written to the Loop node's own params; the Repeat body "
        "layers stay independent and body weight_binding (the non-loop Repeat cross-layer "
        "mechanism) is not used. / "
        "勾选 = Loop 在所有循环遍之间复用该组件的同一组参数（share_attention / share_ffn / "
        "share_norm = True，默认开启）；不勾选 = 每一遍拥有独立参数（False，按遍复制）。"
        "修改直接写到 Loop 节点自己的参数；循环体 Repeat 的各层始终相互独立，"
        "不使用 body 节点的 weight_binding（那是非循环 Repeat 的跨层共享机制）。",
    ),
    "loop.sharing.no_region": (
        "循环体尚未接线：Loop 需要 Loop:state → 循环体入口的反馈边、该入口的外部初始边，"
        "以及循环体末端 → Loop:x。请按此接线后再设置跨遍共享。 / "
        "No loop region detected: Loop needs a Loop:state -> body-entry feedback edge, an "
        "external initial edge into that same entry, and the body end feeding Loop:x.",
        "No loop region detected: Loop needs a Loop:state -> body-entry feedback edge, an "
        "external initial edge into that same entry, and the body end feeding Loop:x. / "
        "循环体尚未接线：Loop 需要 Loop:state → 循环体入口的反馈边、该入口的外部初始边，"
        "以及循环体末端 → Loop:x。请按此接线后再设置跨遍共享。",
    ),
    "loop.sharing.region_note": (
        "循环体可为单个 Repeat 或多节点区域。单一 Repeat 循环体支持逐组件取消共享"
        "（未勾选组按遍复制）；多节点区域只支持全部共享，取消勾选会让导出给出明确诊断。"
        "循环体 Repeat 各层相互独立；若循环体内组件带有 weight_binding，会被明确拒绝"
        "（旧版蓝图会先迁移到 Loop 开关并移除 body binding）。 / "
        "The body may be one Repeat or a multi-node region. A single-Repeat body supports "
        "per-component unsharing (unchecked groups get per-pass copies); multi-node bodies "
        "support all-shared only and unchecking a present group is refused with a named "
        "diagnostic. Repeat body layers are independent; explicit body weight_binding inside "
        "a Loop is rejected (legacy blueprints migrate to Loop switches and lose the body "
        "binding first).",
        "The body may be one Repeat or a multi-node region. A single-Repeat body supports "
        "per-component unsharing (unchecked groups get per-pass copies); multi-node bodies "
        "support all-shared only and unchecking a present group is refused with a named "
        "diagnostic. Repeat body layers are independent; explicit body weight_binding inside "
        "a Loop is rejected (legacy blueprints migrate to Loop switches and lose the body "
        "binding first). / "
        "循环体可为单个 Repeat 或多节点区域。单一 Repeat 循环体支持逐组件取消共享"
        "（未勾选组按遍复制）；多节点区域只支持全部共享，取消勾选会让导出给出明确诊断。"
        "循环体 Repeat 各层相互独立；若循环体内组件带有 weight_binding，会被明确拒绝"
        "（旧版蓝图会先迁移到 Loop 开关并移除 body binding）。",
    ),
    "loop.sharing.attention": ("Attention / 注意力", "Attention / 注意力"),
    "loop.sharing.ffn": ("FFN / 前馈", "FFN / 前馈"),
    "loop.sharing.norm": ("Norm / 归一化", "Norm / 归一化"),
    "loop.sharing.summary": (
        "循环体：{blocks} 个独立层 × {passes} 遍（执行深度 {execution}）；跨遍共享组件：{shared}",
        "Loop body: {blocks} independent layers × {passes} passes (execution depth {execution}); "
        "shared across passes: {shared}",
    ),
    "loop.sharing.stack_note": (
        "当前是静态展开堆叠（非循环）：weight_binding 表示跨层共享（repeat_shared）。 / "
        "This is a static expanded stack (not a loop): weight_binding means cross-layer "
        "sharing (repeat_shared).",
        "This is a static expanded stack (not a loop): weight_binding means cross-layer "
        "sharing (repeat_shared). / "
        "当前是静态展开堆叠（非循环）：weight_binding 表示跨层共享（repeat_shared）。",
    ),
    # Loop-owned across-pass sharing switches (rendered by the dedicated Weight
    # Sharing checkboxes; these labels/hints cover tooltips and direct display).
    "param.Loop.share_attention.label": (
        "跨遍共享 Attention / Share Attention across passes",
        "Share Attention across passes / 跨遍共享 Attention",
    ),
    "param.Loop.share_attention.hint": (
        "勾选 = 所有循环遍复用同一组 Attention 权重（默认）；不勾选 = 每一遍独立 Attention 参数"
        "（仅单一 Repeat 循环体，按遍复制）。 / "
        "Checked = every pass reuses the same Attention weights (default); unchecked = each pass "
        "owns Attention parameters (single-Repeat body only, per-pass copies).",
        "Checked = every pass reuses the same Attention weights (default); unchecked = each pass "
        "owns Attention parameters (single-Repeat body only, per-pass copies). / "
        "勾选 = 所有循环遍复用同一组 Attention 权重（默认）；不勾选 = 每一遍独立 Attention 参数"
        "（仅单一 Repeat 循环体，按遍复制）。",
    ),
    "param.Loop.share_ffn.label": (
        "跨遍共享 FFN / Share FFN across passes",
        "Share FFN across passes / 跨遍共享 FFN",
    ),
    "param.Loop.share_ffn.hint": (
        "勾选 = 所有循环遍复用同一组 FFN（SwiGLU/MoE）权重（默认）；不勾选 = 每一遍独立 FFN 参数"
        "（仅单一 Repeat 循环体，按遍复制）。 / "
        "Checked = every pass reuses the same FFN (SwiGLU/MoE) weights (default); unchecked = "
        "each pass owns FFN parameters (single-Repeat body only, per-pass copies).",
        "Checked = every pass reuses the same FFN (SwiGLU/MoE) weights (default); unchecked = "
        "each pass owns FFN parameters (single-Repeat body only, per-pass copies). / "
        "勾选 = 所有循环遍复用同一组 FFN（SwiGLU/MoE）权重（默认）；不勾选 = 每一遍独立 FFN 参数"
        "（仅单一 Repeat 循环体，按遍复制）。",
    ),
    "param.Loop.share_norm.label": (
        "跨遍共享 Norm / Share Norm across passes",
        "Share Norm across passes / 跨遍共享 Norm",
    ),
    "param.Loop.share_norm.hint": (
        "勾选 = 所有循环遍复用同一组 Norm 权重（默认）；不勾选 = 每一遍独立 Norm 参数"
        "（仅单一 Repeat 循环体，按遍复制）。 / "
        "Checked = every pass reuses the same Norm weights (default); unchecked = each pass "
        "owns Norm parameters (single-Repeat body only, per-pass copies).",
        "Checked = every pass reuses the same Norm weights (default); unchecked = each pass "
        "owns Norm parameters (single-Repeat body only, per-pass copies). / "
        "勾选 = 所有循环遍复用同一组 Norm 权重（默认）；不勾选 = 每一遍独立 Norm 参数"
        "（仅单一 Repeat 循环体，按遍复制）。",
    ),
    "param.Repeat.loop_norm.label": ("循环归一化 / Loop norm", "Loop norm / 循环归一化"),
    "param.Repeat.loop_norm.hint": (
        "每遍结束时在重新注入前追加一个 RMSNorm（Loop 控制器自身拥有该参数）。 / "
        "Adds an RMSNorm after each pass before the feedback value is re-injected (owned by "
        "the Loop controller).",
        "Adds an RMSNorm after each pass before the feedback value is re-injected (owned by "
        "the Loop controller). / "
        "每遍结束时在重新注入前追加一个 RMSNorm（Loop 控制器自身拥有该参数）。",
    ),
    "param.Repeat.dynamic_t.label": ("动态遍数 / Dynamic passes", "Dynamic passes / 动态遍数"),
    "param.Repeat.dynamic_t.hint": (
        "训练时按泊松分布采样执行遍数（均值 t_mean，范围 t_min..t_max）；评估/推理仍用 times，"
        "运行时可用 num_loops 覆盖执行遍数。 / "
        "Samples the execution pass count from a Poisson distribution in training (mean t_mean, "
        "clamped to t_min..t_max); eval/inference uses times, and runtime num_loops overrides "
        "the execution passes.",
        "Samples the execution pass count from a Poisson distribution in training (mean t_mean, "
        "clamped to t_min..t_max); eval/inference uses times, and runtime num_loops overrides "
        "the execution passes. / "
        "训练时按泊松分布采样执行遍数（均值 t_mean，范围 t_min..t_max）；评估/推理仍用 times，"
        "运行时可用 num_loops 覆盖执行遍数。",
    ),
    "param.Repeat.bptt_steps.label": ("截断反传遍数 / BPTT passes", "BPTT passes / 截断反传遍数"),
    "param.Repeat.bptt_steps.hint": (
        "只在最后 N 遍反传梯度，前面的遍不计算梯度（0 = 全部反传）。 / "
        "Backpropagates only through the last N passes; earlier passes run without gradients "
        "(0 = full BPTT).",
        "Backpropagates only through the last N passes; earlier passes run without gradients "
        "(0 = full BPTT). / "
        "只在最后 N 遍反传梯度，前面的遍不计算梯度（0 = 全部反传）。",
    ),
    "param.Repeat.t_mean.label": ("动态遍数均值 / Mean passes", "Mean passes / 动态遍数均值"),
    "param.Repeat.t_mean.hint": (
        "dynamic_t=True 时，训练阶段泊松采样的平均执行遍数。 / "
        "Mean execution pass count of the Poisson sampler when dynamic_t=True.",
        "Mean execution pass count of the Poisson sampler when dynamic_t=True. / "
        "dynamic_t=True 时，训练阶段泊松采样的平均执行遍数。",
    ),
    "param.Repeat.t_min.label": ("最少遍数 / Min passes", "Min passes / 最少遍数"),
    "param.Repeat.t_min.hint": (
        "动态遍数的下限（至少执行这么多遍）。 / "
        "Lower bound for the dynamic execution pass count.",
        "Lower bound for the dynamic execution pass count. / "
        "动态遍数的下限（至少执行这么多遍）。",
    ),
    "param.Repeat.t_max.label": ("最多遍数 / Max passes", "Max passes / 最多遍数"),
    "param.Repeat.t_max.hint": (
        "动态遍数的上限（最多执行这么多遍）。 / "
        "Upper bound for the dynamic execution pass count.",
        "Upper bound for the dynamic execution pass count. / "
        "动态遍数的上限（最多执行这么多遍）。",
    ),
}

# The dedicated Loop node uses the same parameter labels as a legacy loop-mode
# Repeat (display-only aliases; the stored keys never change).
for _key, _value in list(_TABLE.items()):
    if _key.startswith("param.Repeat."):
        _TABLE.setdefault(_key.replace("param.Repeat.", "param.Loop."), _value)

#: Loop-related parameters whose Inspector label/hint is localized.  This table is
#: **display-only**: the stored parameter keys (``mode``, ``body_layers``, ``times``, ...)
#: and their values in a blueprint/export are never renamed.
LOOP_PARAMETERS: dict[str, tuple[str, ...]] = {
    "Repeat": (
        "mode",
        "body_layers",
        "times",
        "inner_layers",
        "share_weights",
        "loop_norm",
        "dynamic_t",
        "bptt_steps",
        "t_mean",
        "t_min",
        "t_max",
    ),
    "Loop": (
        "times",
        "loop_norm",
        "dynamic_t",
        "bptt_steps",
        "t_mean",
        "t_min",
        "t_max",
        "share_attention",
        "share_ffn",
        "share_norm",
    ),
}


def set_lang(code: str) -> None:
    _LANG["code"] = "en" if str(code).lower().startswith("en") else "zh"


def get_lang() -> str:
    return _LANG["code"]


def is_en() -> bool:
    return _LANG["code"] == "en"


def t(key: str, **fmt: object) -> str:
    pair = _TABLE.get(key)
    if pair is None:
        return key
    text = pair[1] if is_en() else pair[0]
    return text.format(**fmt) if fmt else text
