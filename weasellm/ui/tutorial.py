"""Progressive tutorial (20 steps) with plain technical wording and action detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import dearpygui.dearpygui as dpg

from weasellm.compiler.loop_semantics import node_loop_spec
from weasellm.ui.i18n import is_en, t
from weasellm.ui.state import AppState
from weasellm.ui.theme import get_tokens

# Single-theme build: the tutorial paints with the same Amber tokens as the studio.
_TOK = get_tokens()
TEXT_PRIMARY = _TOK["text_primary"]
TEXT_MUTED = _TOK["text_secondary"]
TEXT_ACCENT = _TOK["accent"]
TEXT_SUCCESS = _TOK["success"]
TEXT_WARN = _TOK["error"]


@dataclass(frozen=True)
class TutorialStep:
    code: str
    title: str
    goal: str
    steps: str
    detail: str
    impact: str
    preset: str
    target_nav: tuple[str, ...]
    check_done: Callable[[AppState], bool] | None = None


def _nav_deep(s: AppState) -> bool:
    return len(s.nav_stack) >= 2


def _has_curve(s: AppState) -> bool:
    return len(s.proxy_steps) > 0 or s.bench_proc is not None


def _attn_modified(s: AppState) -> bool:
    for sg in s.blueprint.subgraphs.values():
        for n in sg.nodes:
            if n.type == "Attention" and (
                bool(n.params.get("qk_norm", False))
                or n.params.get("mask_type") != "causal"
                or bool(n.params.get("value_residual", False))
                or float(n.params.get("attn_softcap", 0.0)) > 0
            ):
                return True
    return False


def _shared_moe(s: AppState) -> bool:
    for sg in s.blueprint.subgraphs.values():
        for n in sg.nodes:
            if n.type == "MoE" and bool(n.params.get("shared_expert", False)):
                return True
    return False


def _mtp_on(s: AppState) -> bool:
    return any(n.type == "MTP" and float(n.params.get("weight", 0.0)) > 0 for n in s.blueprint.graph.nodes)


def _bitnet(s: AppState) -> bool:
    for sg in list(s.blueprint.subgraphs.values()) + list(s.blueprint.l3_graphs.values()):
        for n in sg.nodes:
            if n.type == "Linear" and str(n.params.get("quant", "fp16")) == "int158":
                return True
    return False


def _mod_on(s: AppState) -> bool:
    return any(n.type == "Repeat" and float(n.params.get("mod_capacity", 1.0)) < 1.0 for n in s.blueprint.graph.nodes)


def _dry_ok(s: AppState) -> bool:
    return bool(getattr(s, "last_dry_run_ok", False))


def _is_looped(s: AppState) -> bool:
    return any(
        n.type in ("Repeat", "Loop")
        and node_loop_spec(n.type, n.params, s.blueprint).is_loop
        for n in s.blueprint.graph.nodes
    )


TUTORIAL_STEPS: tuple[TutorialStep, ...] = (
    TutorialStep(
        "0.1", "画布缩放与面板宽度",
        "熟悉界面基本操作。",
        "在画布内滚动鼠标滚轮放大/缩小；拖动左右两栏之间的竖直分隔线调整右侧面板宽度；在画布空白处点右键打开菜单。",
        "画布缩放只改变节点显示的坐标与间距，不会改动蓝图里保存的位置；左栏保留固定最小宽度，画布不会被挤扁。",
        "不涉及模型结构变化。",
        "llama", ("L0",),
    ),
    TutorialStep(
        "0.2", "逐层钻入与返回",
        "理解四级视图的边界。",
        "点击单塔里任意「第 X 层」进入层内部；点「查看内部」进入模块内部；在模块内部点「查看底层算子图」进入算子视图；按 U 键或退格键逐级返回。",
        "四个视图依次是：全模型拓扑（L0）、单层模块连接（L1）、模块参数（L2）、张量算子图（L3）；界面面包屑用中文名显示当前路径，点面包屑可直接跳回。模型总览层是只读的，添加节点必须在 L1 或 L3 里进行。",
        "视图变化不改变数值结果。",
        "llama", ("L0",), _nav_deep,
    ),
    TutorialStep(
        "0.3", "跑一次风洞基线",
        "建立对照曲线。",
        "点右上角绿色「启动风洞测试」，等待日志出现 16/16 步；运行期间按钮变红，可随时中断。",
        "风洞在小尺寸代理模型上跑固定 token 数，同时训练当前架构和一个参数量对齐的 Llama 基线，记录每步交叉熵。",
        "这一步只建立基准，后续改动都与这条曲线比较。",
        "llama", ("L0",), _has_curve,
    ),
    TutorialStep(
        "1.1", "模型宽度与层数",
        "理解参数量与宽深的关系。",
        "在右侧「模型核心旋钮」把「思考层数」从 16 改到 24；再改回 16，把「大脑宽度」按 64 递增调大。",
        "宽度 d_model 决定每个 token 的向量长度；层数决定串行计算深度。参数量大致按 d_model² × 层数增长，算力同向增长。",
        "层数增加会提升容量与延迟；宽度增加对显存占用影响更大。",
        "llama", ("L0",),
    ),
    TutorialStep(
        "1.2", "GQA 与 KV 分组头数",
        "理解长上下文显存的来源。",
        "保持「注意力头数」为 16，把「KV 分组头数」从 4 改到 2，观察右侧 128K 显存数值。",
        "KV 缓存大小 = 2 × 层数 × n_kv_heads × head_dim × 序列长度 × 精度字节数。n_kv_heads 减半，KV 缓存直接减半，注意力输出精度略有损失。",
        "长文显存下降，吞吐提升。",
        "llama", ("L0",),
    ),
    TutorialStep(
        "1.3", "Loop 节点：循环控制器 + 循环体接线",
        "理解循环体区域与组件级权重共享是两件事。",
        "在预设菜单选「Looped（16 层 × 2 遍）」，对比右侧总参数量与 Llama 16 层堆叠的差别。",
        "Looped 预设在单个节点图里接线：embed → Repeat（16 个独立 Transformer Block）→ Loop → final_norm；Loop.state 反馈回 Repeat 输入，Loop.out 是最终结果。Loop 只携带循环控制参数（遍数、跨遍共享开关）和反馈接线，不拥有循环体；Repeat 的 16 层彼此独立，不使用 weight_binding。跨遍权重共享是 Loop 自己的独立开关：选中 Loop 节点，在「权重共享（跨循环遍复用）」里分别勾选 Attention / FFN / Norm（写 Loop 的 share_attention / share_ffn / share_norm，默认全开）。Looped 预设三者都勾选，所以跨遍复用同一组权重、唯一参数量等于 16 层 Llama，前向算力是 16 层块的 2 倍。",
        "参数量与 16 层 Llama 相同；若取消某个组件的跨遍共享，该组件每一遍会拥有独立参数，参数量随之增加（仅单一 Repeat 循环体支持逐组件独立；多节点循环体会明确报错）。",
        "looped", ("L0",), _is_looped,
    ),
    TutorialStep(
        "2.1", "注意力遮罩模式",
        "理解因果、滑窗、线性的取舍。",
        "钻入 L2 注意力面板，把「注意力模式」切到局部滑窗（可再试双向注意力这个实验选项）。",
        "causal = 每个 token 只能看到它之前的全部 token；sliding_window = 只能看到最近 W 个；bidirectional = 双向（非因果，仅适合编码器/前缀模块，导出会给出警告）。",
        "滑窗降低长文显存，但全局信息获取能力下降；双向注意力会看到未来，不能用于自回归训练。",
        "llama", ("L2", "attn"), _attn_modified,
    ),
    TutorialStep(
        "2.2", "QK-Norm 与前馈倍率",
        "理解训练稳定性与容量的开关。",
        "在注意力面板勾选「启用 QK-Norm」；回到 L1 点前馈网络卡片进入它自己的 L2，拖动「隐藏层倍率」。",
        "QK-Norm 在计算注意力分数前对 query/key 做归一化，避免深层网络中分数方差过大。前馈倍率决定 SwiGLU 中间层宽度，通常取 2.67 或 8/3。",
        "QK-Norm 提升深层训练稳定性；倍率提高容量与参数量。",
        "llama", ("L2", "attn"), _attn_modified,
    ),
    TutorialStep(
        "3.1", "MoE 与 Top-K 路由",
        "理解总参数与激活参数分离。",
        "预设切到 MoE，钻入 L2 多专家面板，把「专家总数」调到 16、「每次激活专家数」调到 2。",
        "每个 token 由路由器选出 Top-K 个专家计算，其余专家不参与。总参数量 = 全部专家之和，单 token 计算量只对应 K 个专家。",
        "总容量大幅提升，单 token 算力接近 K/专家数 的比例。",
        "moe", ("L2", "ffn"),
    ),
    TutorialStep(
        "3.2", "共享专家与 Sigmoid 门控",
        "理解 Qwen2-MoE 与 DeepSeekMoE 的差别。",
        "在 MoE 面板勾选「启用共享专家」，再切换「共享专家门控 Sigmoid」开关，对比两种接法。",
        "共享专家对所有 token 恒定生效。Qwen2-MoE 用一个 nn.Linear(dim,1) 输出 sigmoid 权重乘到共享专家输出上；DeepSeekMoE 直接把共享专家输出加到路由输出。",
        "共享专家稳定通用能力；门控版本多一个可学习标量路径。",
        "moe", ("L2", "ffn"), _shared_moe,
    ),
    TutorialStep(
        "4.1", "L3 张量流与 GQA 维度",
        "看清楚注意力的真实张量形状。",
        "钻入 L3，点「键投影」和「值投影」，看右侧选中节点参数里的 out_dim。",
        "K/V 投影的输出维度是 n_kv_heads × head_dim（当前 4 × 64 = 256），不是 d_model。SDPA 核心块会把 256 维拆成 4 个头，再广播到 16 个 query 头。",
        "这就是 GQA 省显存的机制，不改变输出维度 d_model。",
        "llama", ("L3", "attn"),
    ),
    TutorialStep(
        "4.2", "DeepSeek MLA 完整连线（联合低秩 + 解耦 RoPE）",
        "用原子节点手搓 DeepSeek-V2/V3 的完整 MLA 注意力。",
        "在 L3 添加 c_KV 低秩投影（1024→128）+ Norm，分出无位置编码的 k^C/v；再单独加一路 k^R 投影 → RoPE 节点，用 Concat（n_heads=16）拼回完整 K，并把 SDPA_Core 的 rope_mode 设为 none。",
        "内容支路 (q^C, k^C) 不加 RoPE，位置支路 (q^R, k^R) 单独走 RoPE 节点再拼接——这就是 DeepSeek MLA 的解耦 RoPE。训练态与论文数学完全等价；推理期只需缓存 c_KV 与单头 k^R，可把上投影矩阵吸收进 Q/O 省 90%+ 显存。",
        "用比 GQA 更小的 KV 缓存换回满头 MHA 表达力。",
        "llama", ("L3", "attn"),
    ),
    TutorialStep(
        "5.1", "自定义算子（TensorWrangle）",
        "理解代码逃生舱的用法。",
        "L3 视图是只读派生预览：先点顶部「转换为可编辑子图」把它变成可编辑的自定义子图，再在底部把前向公式改成 out = x * torch.sigmoid(self.lam)，初始化代码用 self.lam = nn.Parameter(torch.tensor(2.0))，确认状态为绿色「语法有效」。",
        "TensorWrangle 会被编译成一个独立 nn.Module，init_code 写进 __init__，forward_code 写进 forward，输入端口名就是变量名。想接两路输入，需要先给节点增加输入端口。",
        "可用于实现门控输出、差分注意力等非标准算子。",
        "llama", ("L3", "attn"),
    ),
    TutorialStep(
        "5.2", "导出并校验",
        "完成一次完整闭环。",
        "点右上角「导出代码」，等待日志出现 DRY-RUN OK。",
        "导出会生成 full_model/model.py（零外部依赖）、config.json、wind_tunnel/bench.py，并在 meta device 上跑一次前向反向检查形状与算子是否合法。",
        "得到可直接训练的纯 PyTorch 代码。",
        "llama", ("L3", "attn"), _dry_ok,
    ),
    TutorialStep(
        "6.1", "MTP 多词元预测",
        "理解单 token 多倍监督的做法。",
        "在右侧选中根图的 mtp 节点，把 weight 从 0 调到 0.3；或直接改原型的 num_extra_heads。",
        "主头预测 t+1，额外头分别预测 t+2、t+3。额外头与输出嵌入共享权重（DeepSeek-V3 做法），因此参数不增加，只有训练目标增加一项交叉熵。",
        "同样 token 数下监督信号变多，小模型收敛通常更快；推理侧可作为投机采样的底座。",
        "llama", ("L0",), _mtp_on,
    ),
    TutorialStep(
        "6.2", "Value Residual（值残差）",
        "理解跨层 V 复用的做法。",
        "钻入 L2 注意力面板，勾选「启用值残差」。",
        "第一层算出的 V 存入模块级缓存，后续每层计算 V_l = V_l + λ·V_1，λ 是可学习标量（每层独立）。该方法出自 ResFormer，参数量只增加每层 1 个标量。",
        "几乎不增加参数与显存，通常能稳定降低验证损失。",
        "llama", ("L2", "attn"), _attn_modified,
    ),
    TutorialStep(
        "6.3", "BitNet 1.58 三值权重",
        "理解低比特训练的做法。",
        "钻入 L3，点任意 Linear，在右侧「选中节点参数」把 quant 改成 int158。",
        "前向时把权重按 absmax 缩放后量化到 {-1, 0, 1}，反向用直通估计器（STE）把梯度原样传回浮点权重。完整 BitNet 配方还会把激活量化到 8-bit。",
        "权重存储从 16 bit 降到约 1.58 bit，模型体积与显存大幅下降。",
        "llama", ("L3", "attn"), _bitnet,
    ),
    TutorialStep(
        "6.4", "YOCO 跨层 KV 共享",
        "理解只缓存一次的 KV 结构。",
        "预设切到「YOCO (跨层 KV 共享)」，在 L1 观察下层自注意力块与上层交叉注意力块的差别。",
        "下半部分用自注意力逐层计算，只有最后一层产出 K/V；上半部分全部改用交叉注意力读取同一份 K/V，不再各自计算新的 KV 缓存。",
        "KV 缓存约减半，长上下文显存下降；表达力略低于全自注意力。",
        "yoco", ("L1", "yoco_cross"),
    ),
    TutorialStep(
        "6.5", "MoD 深度混合",
        "理解按 token 跳过整层的做法。",
        "在 L0 选中根图的 Repeat 节点，把 mod_capacity 设为 0.5（或在选中节点参数里改）。",
        "每个 token 先过一个 nn.Linear(dim,1) 打分，按容量比例取分数最高的那部分 token 进入该层，其余 token 直接从残差路径穿过。这是 Mixture-of-Depths 的做法。",
        "平均只计算一半 token 的该层，算力按容量比例下降。",
        "llama", ("L0",), _mod_on,
    ),
    TutorialStep(
        "6.6", "NoPE 与 Logit 软截断",
        "理解长文外推与数值稳定的两个开关。",
        "在 L2 注意力面板把 RoPE 设为 none（即 NoPE），再把 attn_softcap 设为 30。",
        "NoPE = 不加位置编码，靠因果掩码本身提供顺序信息，Llama 4 的 iRoPE 就是在多数层用 NoPE、少数层插 RoPE。Logit 软截断 = cap·tanh(score/cap)，把注意力分数限制在 ±cap 内。",
        "NoPE 改善超长外推；软截断抑制深层分数发散，但会失去 FlashAttention 加速。",
        "llama", ("L2", "attn"), _attn_modified,
    ),
)


_EN_STEPS: dict[str, tuple[str, str, str, str]] = {
    "0.1": ("Canvas zoom & panel width", "Scroll inside the canvas to zoom; drag the vertical divider between the two panes to resize the right panel; right-click the canvas for the menu.",
            "Zoom only changes the drawn spacing, not the stored node positions. The left pane keeps a fixed minimum width so the canvas is never squeezed.",
            "No model change."),
    "0.2": ("Dive into layers and back", "Click any layer bar to open L1, use 'View inside' for L2, then 'Dive into tensor graph' for L3. Press U or Backspace to go back.",
            "L0 = whole model (read-only overview), L1 = one block, L2 = one module, L3 = tensor operators. Adding nodes is only possible inside L1/L3.",
            "No numeric change."),
    "0.3": ("Run the wind-tunnel baseline", "Click the green 'Start Wind Tunnel' button and wait for 16/16 steps; it turns red while running.",
            "A small proxy model trains together with a parameter-matched Llama baseline and logs cross-entropy per step.",
            "Establishes the reference curve."),
    "1.1": ("Width and depth", "In 'Model Knobs' change n_layers from 16 to 24, then increase d_model.",
            "d_model is the vector width per token; n_layers is the serial depth. Params grow roughly with d_model^2 x layers.",
            "More depth: capacity and latency up. More width: memory up faster."),
    "1.2": ("GQA and KV heads", "Keep n_heads at 16 and change n_kv_heads from 4 to 2; watch the 128K memory line.",
            "KV cache = 2 x layers x n_kv_heads x head_dim x seq_len x bytes. Halving n_kv_heads halves the cache.",
            "Lower long-context memory, slightly lower attention precision."),
    "1.3": ("Loop node: loop controller + body wiring", "Pick the 'Looped (16 layers × 2 passes)' preset.",
            "The Looped preset wires one node graph: embed -> Repeat (16 independent Transformer blocks) -> Loop -> final_norm. Loop.state feeds back into Repeat's input and Loop.out is the final result. Loop carries only loop-control params (pass count, across-pass switches, ...) and the feedback wiring, not the body; the Repeat layers stay independent and do not use weight_binding. Cross-pass weight sharing is the Loop's own switch: select the Loop node and tick Attention / FFN / Norm under 'Weight Sharing (reuse across passes)'; the controls write the Loop's share_attention / share_ffn / share_norm (default ON). The Looped preset ticks all three, so unique params equal a 16-layer Llama and the body compute doubles.",
            "Params match the 16-layer Llama; unticking a component gives every pass its own copy of that component (supported for a single-Repeat body; multi-node bodies refuse mixed sharing), raising the parameter count."),
    "2.1": ("Attention mask modes", "In L2 attention, switch the mode to sliding window (then try the experimental bidirectional mask).",
            "causal = full prefix; sliding_window = last W tokens; bidirectional = non-causal, encoder/prefix only (the export warns).",
            "Long-context memory drops; a bidirectional mask sees the future and must not be used for autoregressive training."),
    "2.2": ("QK-Norm and FFN ratio", "Tick 'Enable QK-Norm'; for the FFN ratio open the FFN block's own L2 and drag the hidden ratio.",
            "QK-Norm normalizes queries/keys before scoring; the FFN ratio sets the SwiGLU hidden width (usually ~2.67).",
            "QK-Norm stabilizes deep training; a bigger ratio raises capacity."),
    "3.1": ("MoE and top-k routing", "Switch to the MoE preset, open L2 MoE, set experts to 16 and top-k to 2.",
            "A router selects top-k experts per token; total params cover all experts but only k run per token.",
            "Large total capacity, small per-token compute."),
    "3.2": ("Shared expert with sigmoid gate", "Tick 'Enable shared expert', then toggle 'Sigmoid gate' and compare.",
            "Qwen2-MoE multiplies the shared expert by sigmoid(Wx); DeepSeekMoE adds it directly.",
            "A stable always-on expert path."),
    "4.1": ("L3 tensor flow and GQA dims", "Dive into L3 and click K/V projections; inspect out_dim in the selected-node panel.",
            "K/V project to n_kv_heads x head_dim (256 here), not d_model; SDPA splits into 4 KV heads and broadcasts to 16 query heads.",
            "This is where GQA saves memory."),
    "4.2": ("DeepSeek MLA (Low-Rank + Decoupled RoPE)", "In L3 add c_KV (1024->128) + Norm for k^C/v, plus a separate k^R -> RoPE branch joined via Concat (n_heads=16), and set SDPA_Core rope_mode=none.",
            "Content (q^C, k^C) stays RoPE-free while decoupled (q^R, k^R) goes through the standalone RoPE node—mathematically identical to DeepSeek-V2/V3 MLA in training.",
            "Full MHA expressiveness with smaller KV cache than GQA."),
    "5.1": ("Custom operator (TensorWrangle)", "The L3 view is a read-only derived preview: press 'Convert to Editable' in the toolbar first, then edit the forward formula to `out = x * torch.sigmoid(self.lam)` with `self.lam = nn.Parameter(torch.tensor(2.0))`; wait for the green 'syntax ok'.",
            "The block is compiled into its own nn.Module: init_code goes to __init__, forward_code to forward, port names become variable names.",
            "Enables gated outputs, differential attention, etc."),
    "5.2": ("Export and verify", "Click 'Export Code' and wait for DRY-RUN OK in the log.",
            "Export writes model.py, config.json, train_example.py and the bench script, then runs a meta-device forward/backward check.",
            "You get trainable plain PyTorch code."),
    "6.1": ("MTP multi-token prediction", "Toggle the MTP chip at the bottom of L0, or set mtp weight to 0.3.",
            "Extra heads predict t+2 and t+3, sharing the output embedding (DeepSeek-V3 style), so params stay the same.",
            "More supervision per token, usually faster convergence."),
    "6.2": ("Value residual (ResFormer)", "In L2 attention tick 'Enable value residual'.",
            "The first layer's V is cached and later layers compute V_l + lambda * V_1 with a learnable scalar.",
            "Near-zero parameters, often a stable loss gain."),
    "6.3": ("BitNet 1.58 ternary weights", "In L3 select any Linear and set quant to int158.",
            "Weights are absmax-scaled and quantized to {-1, 0, 1}, with a straight-through estimator for gradients.",
            "Weight storage drops to ~1.58 bit."),
    "6.4": ("YOCO shared KV", "Pick the YOCO preset and compare the lower self-attention block with the upper cross-attention block in L1.",
            "Only the last self-attention layer produces K/V; every upper layer reads that single cache.",
            "KV cache roughly halves."),
    "6.5": ("MoD mixture of depths", "Select the root Repeat node and set mod_capacity to 0.5.",
            "A per-token router keeps the highest-scoring tokens for the block; the rest bypass through the residual.",
            "Compute scales with capacity."),
    "6.6": ("NoPE and logit soft-capping", "In L2 attention set RoPE to none, and set soft-cap to 30.",
            "NoPE drops positional encoding (Llama 4 iRoPE uses NoPE in most layers). Soft-cap clamps scores with cap*tanh(s/cap).",
            "Better long-context extrapolation, bounded attention logits."),
}

_EN_IMPACT: dict[str, str] = {
    "0.1": "No model change.",
    "0.2": "No numeric change.",
    "0.3": "Establishes the reference curve.",
    "1.1": "Depth raises capacity and latency; width costs memory faster.",
    "1.2": "Lower long-context memory, slightly lower precision.",
    "1.3": "Params and memory drop sharply; compute unchanged.",
    "2.1": "Long-context memory drops, global recall weakens.",
    "2.2": "QK-Norm stabilizes deep training; ratio raises capacity.",
    "3.1": "Large total capacity, small per-token compute.",
    "3.2": "A stable always-on expert path.",
    "4.1": "This is where GQA saves memory.",
    "4.2": "KV cache shrinks a lot.",
    "5.1": "Enables gated outputs, differential attention, etc.",
    "5.2": "You get trainable plain PyTorch code.",
    "6.1": "More supervision per token, usually faster convergence.",
    "6.2": "Near-zero parameters, often a stable loss gain.",
    "6.3": "Weight storage drops to ~1.58 bit.",
    "6.4": "KV cache roughly halves.",
    "6.5": "Compute scales with capacity.",
    "6.6": "Better long-context extrapolation, bounded logits.",
}


def _en_step(step: TutorialStep) -> tuple[str, str, str, str]:
    fallback = (step.title, step.goal, step.steps, step.detail, step.impact)
    got = _EN_STEPS.get(step.code)
    if got is None:
        return fallback[0], fallback[1], fallback[2], fallback[3]
    title, goal, steps, detail = got
    return title, goal, steps, detail


def compute_theoretical_delta(state: AppState) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Compare current blueprint against the pinned baseline and return plain-language deltas."""
    if state.inf_full is None:
        return []
    lf = state.inf_full.ledger
    base_total = max(1, state.baseline_params)
    base_kv = max(0.01, state.baseline_kv_gb)

    lines: list[tuple[str, tuple[int, int, int, int]]] = []
    if is_en():
        ratio_p = lf.total_params / base_total
        if ratio_p > 1.05:
            lines.append((f"• Total params: +{int((ratio_p - 1) * 100)}% vs pinned baseline", TEXT_SUCCESS))
        elif ratio_p < 0.95:
            lines.append((f"• Total params: -{int((1 - ratio_p) * 100)}% vs pinned baseline", TEXT_ACCENT))
        else:
            lines.append(("• Total params: same as pinned baseline", TEXT_MUTED))
        if lf.active_body_params < lf.body_params:
            pct = int(100 * lf.active_body_params / max(1, lf.body_params))
            lines.append((f"• Active params per token: {pct}%", TEXT_SUCCESS))
        kv_ratio = lf.kv_cache_128k_gb / base_kv
        if kv_ratio < 0.85:
            lines.append((f"• 128K KV cache: -{int((1 - kv_ratio) * 100)}%", TEXT_SUCCESS))
        elif kv_ratio > 1.15:
            lines.append((f"• 128K KV cache: +{int((kv_ratio - 1) * 100)}%", TEXT_WARN))
        if any(n.type == "MTP" and float(n.params.get("weight", 0.0)) > 0 for n in state.blueprint.graph.nodes):
            lines.append(("• MTP: multi-token supervision on (no extra params)", TEXT_ACCENT))
        if any(n.type == "Repeat" and float(n.params.get("mod_capacity", 1.0)) < 1.0 for n in state.blueprint.graph.nodes):
            lines.append(("• MoD: some tokens skip the FFN only; attention always runs in full", TEXT_ACCENT))
        if any(
            n.type in ("Repeat", "Loop")
            and node_loop_spec(n.type, n.params, state.blueprint).is_loop
            for n in state.blueprint.graph.nodes
        ):
            lines.append(("• Looped: 16 distinct layers reused across 2 passes, params = 16-layer Llama", TEXT_ACCENT))
        if state.blueprint.l3_graphs:
            lines.append(("• L3 custom graph overrides some modules", TEXT_ACCENT))
        return lines

    ratio_p = lf.total_params / base_total
    if ratio_p > 1.05:
        lines.append((f"• 总参数量: +{int((ratio_p - 1) * 100)}%（相对锁定基准）", TEXT_SUCCESS))
    elif ratio_p < 0.95:
        lines.append((f"• 总参数量: -{int((1 - ratio_p) * 100)}%（相对锁定基准）", TEXT_ACCENT))
    else:
        lines.append(("• 总参数量: 与锁定基准持平", TEXT_MUTED))

    if lf.active_body_params < lf.body_params:
        pct = int(100 * lf.active_body_params / max(1, lf.body_params))
        lines.append((f"• 单 token 激活参数: {pct}%（其余专家不参与计算）", TEXT_SUCCESS))

    kv_ratio = lf.kv_cache_128k_gb / base_kv
    if kv_ratio < 0.85:
        lines.append((f"• 128K KV 缓存: -{int((1 - kv_ratio) * 100)}%", TEXT_SUCCESS))
    elif kv_ratio > 1.15:
        lines.append((f"• 128K KV 缓存: +{int((kv_ratio - 1) * 100)}%", TEXT_WARN))

    if any(n.type == "MTP" and float(n.params.get("weight", 0.0)) > 0 for n in state.blueprint.graph.nodes):
        lines.append(("• MTP: 已开启多词元预测监督（参数不增加）", TEXT_ACCENT))
    if any(n.type == "Repeat" and float(n.params.get("mod_capacity", 1.0)) < 1.0 for n in state.blueprint.graph.nodes):
        lines.append(("• MoD: 部分 token 仅跳过 FFN，Attention 始终完整执行", TEXT_ACCENT))
    if any(
        n.type in ("Repeat", "Loop")
        and node_loop_spec(n.type, n.params, state.blueprint).is_loop
        for n in state.blueprint.graph.nodes
    ):
        lines.append(("• Looped: 16 层不同权重跨 2 遍复用，参数量等于 16 层 Llama", TEXT_ACCENT))
    if state.blueprint.l3_graphs:
        lines.append(("• L3 自定义算子已接管对应模块", TEXT_ACCENT))

    return lines


def render_tutorial_banner(
    parent_tag: int | str,
    state: AppState,
    on_select_step: Callable[[int], None],
    on_close: Callable[[], None],
) -> None:
    dpg.delete_item(parent_tag, children_only=True)
    idx = max(0, min(len(TUTORIAL_STEPS) - 1, state.tutorial_step))
    step = TUTORIAL_STEPS[idx]
    done = step.check_done(state) if step.check_done is not None else False
    total = len(TUTORIAL_STEPS)

    with dpg.group(horizontal=True, parent=parent_tag):
        dpg.add_text(t("tutorial.progress", cur=idx + 1, total=total), color=TEXT_ACCENT)
        dpg.add_button(label=t("tutorial.prev"), callback=lambda: on_select_step(max(0, idx - 1)))
        dpg.add_button(label=t("tutorial.next"), callback=lambda: on_select_step(min(total - 1, idx + 1)))
        dpg.add_text(step.code, color=TEXT_MUTED)
        if done:
            dpg.add_text(t("tutorial.done"), color=TEXT_SUCCESS)
        dpg.add_spacer(width=6)
        dpg.add_button(label=t("tutorial.hide"), callback=lambda: on_close())

    if is_en():
        en_title, en_goal, en_steps, en_detail = _en_step(step)
        dpg.add_text(f"{en_title} — {en_goal}", parent=parent_tag, color=TEXT_PRIMARY, wrap=810)
        dpg.add_text(f"{t('tutorial.step')}{en_steps}", parent=parent_tag, color=TEXT_WARN, wrap=810)
        dpg.add_text(f"{t('tutorial.why')}{en_detail}", parent=parent_tag, color=TEXT_MUTED, wrap=810)
        dpg.add_text(f"{t('tutorial.impact')}{_EN_IMPACT.get(step.code, step.impact)}", parent=parent_tag, color=TEXT_SUCCESS, wrap=810)
        return

    dpg.add_text(f"{step.title} — {step.goal}", parent=parent_tag, color=TEXT_PRIMARY, wrap=810)
    if state.plain_mode:
        p_steps = (
            step.steps.replace("architecture.json", "工程文件")
            .replace("TensorWrangle", "自定义算子")
            .replace("init_code", "初始化区")
            .replace("forward_code", "前向公式区")
            .replace("nn.Module", "独立模块")
            .replace("DRY-RUN OK", "校验通过")
            .replace("d_model", "大脑宽度")
            .replace("n_kv_heads", "KV 分组头数")
            .replace("kv_dim", "KV 维度")
            .replace("`", "")
        )
        p_detail = (
            step.detail.replace("TensorWrangle", "自定义算子")
            .replace("init_code", "初始化区")
            .replace("forward_code", "前向公式区")
            .replace("nn.Module", "独立模块")
            .replace("d_model", "大脑宽度")
            .replace("n_kv_heads", "KV 分组头数")
            .replace("kv_dim", "KV 维度")
            .replace("`", "")
        )
        dpg.add_text(f"操作：{p_steps}", parent=parent_tag, color=TEXT_WARN, wrap=810)
        dpg.add_text(f"原理：{p_detail}", parent=parent_tag, color=TEXT_MUTED, wrap=810)
        dpg.add_text(f"影响：{step.impact}", parent=parent_tag, color=TEXT_SUCCESS, wrap=810)
    else:
        dpg.add_text(f"操作：{step.steps}", parent=parent_tag, color=TEXT_WARN, wrap=810)
        dpg.add_text(f"原理：{step.detail}", parent=parent_tag, color=TEXT_MUTED, wrap=810)
        dpg.add_text(f"影响：{step.impact}", parent=parent_tag, color=TEXT_SUCCESS, wrap=810)
