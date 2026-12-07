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
        code="1.1",
        title="第 1.1 关：调节宽度与思考层数",
        goal="在右侧「模型核心旋钮」调大「大脑宽度」或「思考层数」，观察参数量与硬件门槛变化。",
        action_hint="操作：将右侧「思考层数」从 16 调到 24，观察「理论能力与代价变化」。",
        theory_impact="理论变化：层数↑ → 深度推理与知识容量↑，但体积与推理延迟同步↑。",
        preset="llama",
        target_nav=("L0",),
    ),
    TutorialStep(
        code="1.2",
        title="第 1.2 关：调节 KV 分组头数 (GQA)",
        goal="保持注意力头数不变，减小「KV 分组头数」，体会长上下文显存的显著下降。",
        action_hint="操作：将右侧「KV 分组头数」从 4 调到 2，观察 128K 长文显存节省提示。",
        theory_impact="理论变化：KV 分组头数↓ → 长文 KV 缓存直接减半，吞吐量↑。",
        preset="llama",
        target_nav=("L0",),
    ),
    TutorialStep(
        code="2.1",
        title="第 2.1 关：切换注意力遮罩模式",
        goal="在 L2 注意力模块切换「局部滑窗」或「线性注意力」，对比显存与视野权衡。",
        action_hint="操作：把注意力模式改为 sliding_window（局部滑窗）。",
        theory_impact="理论变化：局部滑窗 → 超长文显存大幅↓、速度↑，但远距离全局记忆略有折损。",
        preset="llama",
        target_nav=("L2", "attn"),
        check_done=_has_l2_attn_mod,
    ),
    TutorialStep(
        code="2.2",
        title="第 2.2 关：开启 QK-Norm 与调优 FFN 倍率",
        goal="勾选「启用 QK-Norm」稳住深层训练，并尝试在 L2 前馈网络调整隐藏层倍率。",
        action_hint="操作：勾选下方的「启用 QK-Norm」，点「锁定当前为基准」对比后续改动。",
        theory_impact="理论变化：QK-Norm → 抑制深层注意力数值发散，训练更稳。",
        preset="llama",
        target_nav=("L2", "attn"),
        check_done=_has_l2_attn_mod,
    ),
    TutorialStep(
        code="3.1",
        title="第 3.1 关：多专家分工与 Top-K 调节",
        goal="在 L2 多专家模块调整「专家总数」与「每次激活专家数」，体会总参数与激活参数分离。",
        action_hint="操作：将专家总数调为 16、每次激活调为 2，观察「推理加速 (MoE)」提示。",
        theory_impact="理论变化：总知识容量↑↑，但每次推理只唤醒 Top-K 专家 → 兼顾容量与速度。",
        preset="moe",
        target_nav=("L2", "ffn"),
    ),
    TutorialStep(
        code="3.2",
        title="第 3.2 关：Qwen 风格残差路由 (共享专家)",
        goal="勾选「启用共享专家（Qwen 风格残差路由）」，让常驻专家兜底通用基础能力。",
        action_hint="操作：勾选下方的「启用共享专家」。",
        theory_impact="理论变化：路由专家专攻细分领域 + 共享专家稳住通用能力，收敛更稳。",
        preset="moe",
        target_nav=("L2", "ffn"),
        check_done=_has_shared_moe,
    ),
    TutorialStep(
        code="4.1",
        title="第 4.1 关：认识 L3 底层算子图",
        goal="钻入注意力模块的 L3 底层算子图，点击「键投影 / 值投影」查看右侧选中节点参数。",
        action_hint="操作：在 L3 画布点击任意投影节点，在右侧直接修改它的输入/输出维度。",
        theory_impact="提示：L3 暴露了注意力内部的完整张量数据流，所有改动都会实时编译进导出代码。",
        preset="llama",
        target_nav=("L3", "attn"),
    ),
    TutorialStep(
        code="4.2",
        title="第 4.2 关：DeepSeek 风格 MLA 低秩压缩",
        goal="为 KV 串联「降维 Linear (out_dim=256) -> 升维 Linear (out_dim=1024)」低秩压缩链。",
        action_hint="操作：在 L3 右键添加 Linear 节点，先降维压缩再升维还原后连入核心注意力。",
        theory_impact="理论变化：MLA 低秩潜空间压缩 → KV 缓存显存断崖式↓，且保持多头维度对齐。",
        preset="llama",
        target_nav=("L3", "attn"),
    ),
    TutorialStep(
        code="5.1",
        title="第 5.1 关：混合扫描核与自定义算子",
        goal="在 L3 右键添加「Scan 扫描核」替换局部注意力，或修改底部「自定义算子」公式。",
        action_hint="操作：在 L3 底部修改前向公式（如引入可学习系数 self.lam * x），确认绿色「语法有效」。",
        theory_impact="理论变化：Scan 线性核 → 恒定显存流式推理；自定义算子 → 可手搓差分注意力等任意新机制。",
        preset="llama",
        target_nav=("L3", "attn"),
    ),
    TutorialStep(
        code="5.2",
        title="第 5.2 关：导出纯 PyTorch 代码并验证",
        goal="点击右上角「导出代码」跑通零显存校验，再用绿色「启动风洞测试」看魔改后的实测曲线。",
        action_hint="操作：点击右上角「导出代码」，确认底部运行日志显示 DRY-RUN OK。",
        theory_impact="闭环达成：您已经掌握了从宏观调参到 L3 底层手搓新架构的全流程。",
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
