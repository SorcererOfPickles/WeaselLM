"""Progressive interactive tutorial (Levels 0-5) with theoretical capability impact."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import dearpygui.dearpygui as dpg

from archloom.ui.state import AppState
from archloom.ui.theme import TEXT_ACCENT, TEXT_MUTED, TEXT_PRIMARY, TEXT_SUCCESS, TEXT_WARN


@dataclass(frozen=True)
class TutorialStep:
    level: int
    title: str
    goal: str
    action_hint: str
    theory_impact: str
    preset: str
    target_nav: tuple[str, ...]  # e.g. ("L0",), ("L1", "llama_block"), ("L2", "attn")


TUTORIAL_STEPS: tuple[TutorialStep, ...] = (
    TutorialStep(
        level=0,
        title="第 0 关：认识界面与一键风洞",
        goal="熟悉单塔总览、右侧体检报告，并点击右上角绿色【启动风洞测试】看误差曲线。",
        action_hint="操作：观察中间单塔结构，点击右上角绿色「启动风洞测试」按钮。",
        theory_impact="理论变化：基线状态（标准 Llama 16 层），作为后续所有魔改的对照基准。",
        preset="llama",
        target_nav=("L0",),
    ),
    TutorialStep(
        level=1,
        title="第 1 关：调节模型核心旋钮",
        goal="在右侧「模型核心旋钮」中尝试增大「大脑宽度」或「思考层数」，观察体检报告变化。",
        action_hint="操作：将右侧「思考层数」从 16 调到 24，或把「KV 分组头数」从 4 调到 2。",
        theory_impact="理论变化：层数↑ → 深度推理与知识容量↑，但体积与延迟同步↑；KV 分组头数↓ → 长文显存直接减半。",
        preset="llama",
        target_nav=("L0",),
    ),
    TutorialStep(
        level=2,
        title="第 2 关：钻入注意力模块改装",
        goal="点击单塔任意层进入 L1，再点注意力卡片的「查看内部」进 L2，切换局部滑窗与 QK-Norm。",
        action_hint="操作：在 L2 将注意力模式切为「局部滑窗」，并勾选「启用 QK 数值稳压」。",
        theory_impact="理论变化：局部滑窗 → 超长文显存占用大幅↓、速度↑，但远距离全局记忆略有折损；QK-Norm → 深层训练更稳。",
        preset="llama",
        target_nav=("L2", "attn"),
    ),
    TutorialStep(
        level=3,
        title="第 3 关：Qwen 风格残差路由 MoE",
        goal="切换到多专家模型，钻入 L2 多专家模块，调整专家数并勾选「启用共享专家（Qwen 风格残差路由）」。",
        action_hint="操作：在 L2 多专家面板勾选「启用共享专家」，观察总参数与激活参数的分离。",
        theory_impact="理论变化：总知识容量↑↑（全专家库），但每次推理只唤醒 Top-K 专家 → 推理速度近似小模型；共享专家稳住通用基础能力。",
        preset="moe",
        target_nav=("L2", "ffn"),
    ),
    TutorialStep(
        level=4,
        title="第 4 关：DeepSeek 风格 MLA 低秩压缩",
        goal="钻入注意力模块的 L3 底层算子图，选中「键投影 / 值投影」调低维度，或串联低秩压缩投影。",
        action_hint="操作：在 L3 点击「键投影」节点，在右侧选中节点参数里将 out_dim 改小（如 256）。",
        theory_impact="理论变化：KV 缓存显存断崖式↓（可省 50%–80%），长上下文吞吐量↑↑，几乎不损失常规推理精度。",
        preset="llama",
        target_nav=("L3", "attn"),
    ),
    TutorialStep(
        level=5,
        title="第 5 关：差分注意力 / 混合扫描魔改",
        goal="在 L3 右键添加「Scan 扫描核」或修改底部「自定义算子 (Wrangle)」公式，点「导出代码」验证。",
        action_hint="操作：在 L3 底部修改前向公式（如引入可学习系数），点击右上角「导出代码」跑零显存校验。",
        theory_impact="理论变化：差分注意力 → 抑制无关上下文噪声、长文检索更准；Scan 线性核 → 恒定显存支持无限长度流式推理。",
        preset="llama",
        target_nav=("L3", "attn"),
    ),
)


def compute_theoretical_delta(state: AppState) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Compare current blueprint against default Llama-16L baseline and return plain-language deltas."""
    if state.inf_full is None:
        return []
    lf = state.inf_full.ledger
    base_total = 208_978_944
    base_kv = 2.00  # GB at 128K

    lines: list[tuple[str, tuple[int, int, int, int]]] = []
    ratio_p = lf.total_params / base_total
    if ratio_p > 1.05:
        lines.append((f"• 知识容量: ↑ +{int((ratio_p - 1) * 100)}% (参数规模增大)", TEXT_SUCCESS))
    elif ratio_p < 0.95:
        lines.append((f"• 轻量省显存: ↓ -{int((1 - ratio_p) * 100)}% (参数更紧凑)", TEXT_ACCENT))
    else:
        lines.append(("• 知识容量: ≈ 与标准基准持平", TEXT_MUTED))

    if lf.active_body_params < lf.body_params:
        save_pct = int((1 - lf.active_body_params / max(1, lf.body_params)) * 100)
        lines.append((f"• 推理加速 (MoE): ↑ 每次仅激活 {100 - save_pct}% 主体参数", TEXT_SUCCESS))

    kv_ratio = lf.kv_cache_128k_gb / max(0.01, base_kv)
    if kv_ratio < 0.85:
        lines.append((f"• 长文显存 (128K): ↓ 节省 {int((1 - kv_ratio) * 100)}% KV 显存", TEXT_SUCCESS))
    elif kv_ratio > 1.15:
        lines.append((f"• 长文显存 (128K): ↑ 增加 {int((kv_ratio - 1) * 100)}% KV 显存", TEXT_WARN))

    is_looped = any(n.type == "Repeat" and bool(n.params.get("share_weights", False)) for n in state.blueprint.graph.nodes)
    if is_looped:
        lines.append(("• 权重循环 (Looped): 参数极省，以算力换深度推理", TEXT_ACCENT))

    if state.blueprint.l3_graphs:
        lines.append(("• 底层魔改生效: 已接入 L3 自定义算子结构", TEXT_ACCENT))

    return lines


def render_tutorial_banner(
    parent_tag: int | str,
    state: AppState,
    on_select_step: Callable[[int], None],
    on_close: Callable[[], None],
) -> None:
    """Render the interactive 0-5 level tutorial guide bar at the top of the left canvas."""
    dpg.delete_item(parent_tag, children_only=True)
    idx = max(0, min(len(TUTORIAL_STEPS) - 1, state.tutorial_step))
    step = TUTORIAL_STEPS[idx]

    with dpg.group(horizontal=True, parent=parent_tag):
        dpg.add_text("新手学院:", color=TEXT_ACCENT)
        for s in TUTORIAL_STEPS:
            lbl = f"[{s.level}]" if s.level == idx else f" {s.level} "
            dpg.add_button(label=lbl, user_data=s.level, callback=lambda _s, _a, u: on_select_step(u))
        dpg.add_spacer(width=12)
        if idx > 0:
            dpg.add_button(label="上一关", callback=lambda: on_select_step(idx - 1))
        if idx < len(TUTORIAL_STEPS) - 1:
            dpg.add_button(label="下一关 ->", callback=lambda: on_select_step(idx + 1))
        dpg.add_spacer(width=12)
        dpg.add_button(label="隐藏教程", callback=lambda: on_close())

    dpg.add_text(f"{step.title}  —  {step.goal}", parent=parent_tag, color=TEXT_PRIMARY, wrap=880)
    dpg.add_text(step.action_hint, parent=parent_tag, color=TEXT_WARN, wrap=880)
    dpg.add_text(step.theory_impact, parent=parent_tag, color=TEXT_SUCCESS, wrap=880)
