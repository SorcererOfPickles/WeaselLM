"""Progressive interactive tutorial (Levels 0.1-0.3 & 1-5) with action detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import dearpygui.dearpygui as dpg

from archloom.ui.state import AppState
from archloom.ui.theme import TEXT_ACCENT, TEXT_MUTED, TEXT_PRIMARY, TEXT_SUCCESS, TEXT_WARN


@dataclass(frozen=True)
class TutorialStep:
    code: str
    title: str
    goal: str
    action_hint: str
    theory_impact: str
    preset: str
    target_nav: tuple[str, ...]
    check_done: Callable[[AppState], bool] | None = None


def _is_l1_or_deeper(s: AppState) -> bool:
    return len(s.nav_stack) >= 2


def _has_wt_or_curve(s: AppState) -> bool:
    return len(s.proxy_steps) > 0 or s.bench_proc is not None


def _has_l2_attn_mod(s: AppState) -> bool:
    for sg in s.blueprint.subgraphs.values():
        for n in sg.nodes:
            if n.type == "Attention" and (bool(n.params.get("qk_norm", False)) or n.params.get("mask_type") != "causal"):
                return True
    return False


def _has_shared_moe(s: AppState) -> bool:
    for sg in s.blueprint.subgraphs.values():
        for n in sg.nodes:
            if n.type == "MoE" and bool(n.params.get("shared_expert", False)):
                return True
    return False


TUTORIAL_STEPS: tuple[TutorialStep, ...] = (
    TutorialStep(
        code="0.1",
        title="第 0.1 关：画布缩放与拖拽",
        goal="熟悉界面布局：主画布支持滚轮缩放与右键菜单，右侧分隔线可拖拽调宽。",
        action_hint="操作：点击顶部 + / - 或在画布内滚动滚轮，拖拽中间分隔线调整右侧面板宽度。",
        theory_impact="提示：此阶段不改变模型结构，仅熟悉操作手感。",
        preset="llama",
        target_nav=("L0",),
    ),
    TutorialStep(
        code="0.2",
        title="第 0.2 关：层间钻入与返回",
        goal="学会像 Houdini 一样逐层钻入模型内部，并随时退回上层。",
        action_hint="操作：点击单塔中的任意「第 X 层」钻入 L1，按键盘 U 或 Backspace 返回上一级。",
        theory_impact="提示：L0 看全局、L1 看单层拓扑、L2 看模块开关、L3 看底层算子。",
        preset="llama",
        target_nav=("L0",),
        check_done=_is_l1_or_deeper,
    ),
    TutorialStep(
        code="0.3",
        title="第 0.3 关：一键极速风洞",
        goal="在右上角点击绿色【启动风洞测试】，约 10 秒内即可看到当前模型与基准的误差曲线。",
        action_hint="操作：点击右上角绿色「启动风洞测试」按钮（运行中可随时点红色按钮中断）。",
        theory_impact="理论变化：建立基准对照线（标准 Llama 16 层），后续所有魔改都与它比。",
        preset="llama",
        target_nav=("L0",),
        check_done=_has_wt_or_curve,
    ),
    TutorialStep(
        code="1",
        title="第 1 关：调节核心旋钮",
        goal="在右侧「模型核心旋钮」尝试调整「思考层数」或「KV 分组头数」，观察体检报告与理论变化。",
        action_hint="操作：将右侧「思考层数」调到 24，或把「KV 分组头数」从 4 调到 2。",
        theory_impact="理论变化：层数↑ → 容量与深度↑；KV 分组头数↓ → 长文 KV 显存直接减半。",
        preset="llama",
        target_nav=("L0",),
    ),
    TutorialStep(
        code="2",
        title="第 2 关：注意力模块改装",
        goal="在 L2 注意力模块切换「局部滑窗」并勾选「启用 QK-Norm」。",
        action_hint="操作：把注意力模式改为 sliding_window，并勾选下方的「启用 QK-Norm」。",
        theory_impact="理论变化：局部滑窗 → 超长文显存大幅↓；QK-Norm → 深层训练更稳、不易梯度爆炸。",
        preset="llama",
        target_nav=("L2", "attn"),
        check_done=_has_l2_attn_mod,
    ),
    TutorialStep(
        code="3",
        title="第 3 关：Qwen 风格残差路由 MoE",
        goal="在 L2 多专家模块勾选「启用共享专家（Qwen 风格残差路由）」，体验总参数与激活参数分离。",
        action_hint="操作：勾选「启用共享专家」，观察右侧「推理加速 (MoE)」提示。",
        theory_impact="理论变化：总知识容量↑↑，但每次推理只唤醒部分专家 → 兼顾大模型容量与小模型速度。",
        preset="moe",
        target_nav=("L2", "ffn"),
        check_done=_has_shared_moe,
    ),
    TutorialStep(
        code="4",
        title="第 4 关：DeepSeek 风格 MLA 低秩压缩",
        goal="在 L3 底层算子图，为 KV 串联「降维 Linear (out_dim=256) -> 升维 Linear (out_dim=1024)」低秩压缩链。",
        action_hint="操作：在 L3 右键添加 Linear 节点，先降维压缩再升维还原后连入核心注意力（保证维度对齐）。",
        theory_impact="理论变化：MLA 低秩潜空间压缩 → KV 缓存显存断崖式↓，且保持多头注意力维度完整对齐。",
        preset="llama",
        target_nav=("L3", "attn"),
    ),
    TutorialStep(
        code="5",
        title="第 5 关：差分注意力 / 混合扫描魔改",
        goal="在 L3 右键添加「Scan 扫描核」或修改底部「自定义算子」公式，点右上角「导出代码」跑通校验。",
        action_hint="操作：修改底部前向公式（如 self.lam * x），点击右上角「导出代码」运行零显存校验。",
        theory_impact="理论变化：差分注意力 → 抑制无关噪声；Scan 线性核 → 恒定显存支持超长流式推理。",
        preset="llama",
        target_nav=("L3", "attn"),
    ),
)


def compute_theoretical_delta(state: AppState) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Compare current blueprint against pinned baseline (default Llama-16L) and return plain-language deltas."""
    if state.inf_full is None:
        return []
    lf = state.inf_full.ledger
    base_total = max(1, state.baseline_params)
    base_kv = max(0.01, state.baseline_kv_gb)

    lines: list[tuple[str, tuple[int, int, int, int]]] = []
    ratio_p = lf.total_params / base_total
    if ratio_p > 1.05:
        lines.append((f"• 知识容量: ↑ +{int((ratio_p - 1) * 100)}% (相比锁定基准)", TEXT_SUCCESS))
    elif ratio_p < 0.95:
        lines.append((f"• 轻量省显存: ↓ -{int((1 - ratio_p) * 100)}% (相比锁定基准)", TEXT_ACCENT))
    else:
        lines.append(("• 知识容量: ≈ 与当前锁定基准持平", TEXT_MUTED))

    if lf.active_body_params < lf.body_params:
        save_pct = int((1 - lf.active_body_params / max(1, lf.body_params)) * 100)
        lines.append((f"• 推理加速 (MoE): ↑ 每次仅激活 {100 - save_pct}% 主体参数", TEXT_SUCCESS))

    kv_ratio = lf.kv_cache_128k_gb / base_kv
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
    """Render the interactive tutorial guide bar with action-detection badge."""
    dpg.delete_item(parent_tag, children_only=True)
    idx = max(0, min(len(TUTORIAL_STEPS) - 1, state.tutorial_step))
    step = TUTORIAL_STEPS[idx]
    done = step.check_done(state) if step.check_done is not None else False

    with dpg.group(horizontal=True, parent=parent_tag):
        dpg.add_text("新手学院:", color=TEXT_ACCENT)
        for i, s in enumerate(TUTORIAL_STEPS):
            lbl = f"[{s.code}]" if i == idx else f" {s.code} "
            dpg.add_button(label=lbl, user_data=i, callback=lambda _s, _a, u: on_select_step(u))
        dpg.add_spacer(width=8)
        if idx > 0:
            dpg.add_button(label="上一关", callback=lambda: on_select_step(idx - 1))
        if idx < len(TUTORIAL_STEPS) - 1:
            dpg.add_button(label="下一关 ->", callback=lambda: on_select_step(idx + 1))
        if done:
            dpg.add_text(" [已完成，可去下一关]", color=TEXT_SUCCESS)
        dpg.add_spacer(width=8)
        dpg.add_button(label="隐藏", callback=lambda: on_close())

    dpg.add_text(f"{step.title}  —  {step.goal}", parent=parent_tag, color=TEXT_PRIMARY, wrap=880)
    dpg.add_text(step.action_hint, parent=parent_tag, color=TEXT_WARN, wrap=880)
    dpg.add_text(step.theory_impact, parent=parent_tag, color=TEXT_SUCCESS, wrap=880)
