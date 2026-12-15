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
    "preset.selectively_tied": ("Selectively Tied（选择性权重共享）", "Selectively Tied (FFN shared)"),
    "preset.photon_mod_loop": ("PHOTON MoD Loop（分层+MoD+循环FFN）", "PHOTON MoD Loop"),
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
