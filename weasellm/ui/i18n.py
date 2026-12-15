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
    "preset.looped": ("Looped（权重共享循环）", "Looped (shared weights)"),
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
    "arch.looped": ("循环共享架构", "Looped (shared weights)"),
    "arch.yoco": ("YOCO 跨层 KV 共享架构", "YOCO (shared KV)"),
    "arch.title": ("{name}  |  共 {n} 层（点击任意层可钻入查看）", "{name}  |  {n} layers (click a layer to dive in)"),
    # loop parameter labels / hints (display-only: stored keys stay times/inner_layers/...).
    # Both languages are always present so the distinction is visible in either UI mode.
    "param.Repeat.times.label": ("执行遍数 / Execution passes", "Execution passes / 执行遍数"),
    "param.Repeat.times.hint": (
        "同一套权重（或每遍一层）顺序执行多少次；不等于物理层数。"
        "值写 $n_layers 时跟随全局 n_layers，运行时 num_loops 可覆盖执行遍数。 / "
        "How many times the same weights (or one layer per pass) execute in sequence; "
        "this is NOT the physical layer count. $n_layers follows the global n_layers and "
        "the runtime num_loops overrides the execution passes.",
        "How many times the same weights (or one layer per pass) execute in sequence; "
        "this is NOT the physical layer count. $n_layers follows the global n_layers and "
        "the runtime num_loops overrides the execution passes. / "
        "同一套权重（或每遍一层）顺序执行多少次；不等于物理层数。"
        "值写 $n_layers 时跟随全局 n_layers，运行时 num_loops 可覆盖执行遍数。",
    ),
    "param.Repeat.inner_layers.label": ("每遍层数 / Layers per pass", "Layers per pass / 每遍层数"),
    "param.Repeat.inner_layers.hint": (
        "仅在 share_weights=True（权重共享）时生效：每一遍依次执行 inner_layers 个不同的层。 / "
        "Only effective when share_weights=True (shared weights): each pass runs "
        "inner_layers distinct layers in sequence.",
        "Only effective when share_weights=True (shared weights): each pass runs "
        "inner_layers distinct layers in sequence. / "
        "仅在 share_weights=True（权重共享）时生效：每一遍依次执行 inner_layers 个不同的层。",
    ),
    "param.Repeat.share_weights.label": ("权重共享 / Share weights", "Share weights / 权重共享"),
    "param.Repeat.share_weights.hint": (
        "True = 所有遍共用同一套权重（完全绑定，物理深度不变）；False = 每遍各自拥有独立权重"
        "（按 times 展开，物理深度随遍数增加）。 / "
        "True = every pass shares one set of weights (fully tied, physical depth unchanged); "
        "False = each pass gets its own weights (expanded by times, so physical depth grows).",
        "True = every pass shares one set of weights (fully tied, physical depth unchanged); "
        "False = each pass gets its own weights (expanded by times, so physical depth grows). / "
        "True = 所有遍共用同一套权重（完全绑定，物理深度不变）；False = 每遍各自拥有独立权重"
        "（按 times 展开，物理深度随遍数增加）。",
    ),
    "param.Repeat.loop_norm.label": ("循环归一化 / Loop norm", "Loop norm / 循环归一化"),
    "param.Repeat.loop_norm.hint": (
        "每遍结束时追加一个 RMSNorm；未显式设置时默认在 inner_layers > 1 或 dynamic_t=True 时开启。 / "
        "Adds an RMSNorm at the end of each pass; defaults on when inner_layers > 1 or dynamic_t=True.",
        "Adds an RMSNorm at the end of each pass; defaults on when inner_layers > 1 or dynamic_t=True. / "
        "每遍结束时追加一个 RMSNorm；未显式设置时默认在 inner_layers > 1 或 dynamic_t=True 时开启。",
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

#: Loop-related parameters whose Inspector label/hint is localized.  This table is
#: **display-only**: the stored parameter keys (``times``, ``inner_layers``, ...) and
#: their values in a blueprint/export are never renamed.
LOOP_PARAMETERS: dict[str, tuple[str, ...]] = {
    "Repeat": (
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
