# WeaselLM Technical Specification (v0.4.0 — Open-Source Desktop CAD)

> **定位：** 面向大模型架构消融与原型验证的**独立原生桌面 CAD 工具**。
> 脱离浏览器与 Web 内核，基于 **Python + DearPyGui (C++ Dear ImGui GPU 渲染)**，以“可信口径的缩比风洞”为核心价值，以“零黑盒纯 PyTorch 代码导出”和“交互式积木画布”为开源工具体验闭环。
>
> *(注：公开开源发布前需核查 PyPI / GitHub 同名项目情况，npm 上已有 `@chtah/weasellm`。) *

---

## 1. System Overview & Hard Rules

核心链路：
`DearPyGui 交互画布` -> `architecture.json (v0.4.0)` -> `纯 Python 静态编译器` -> `导出工程目录 / ZIP（纯 PyTorch model.py + 严谨口径风洞 bench.py）` -> `独立子进程执行 --dry-run 与风洞实测`

### Hard Rules (Constraints)
1. **Zero-Browser Native Desktop:** 不使用 Electron / Chromium / WebView，不启本地 Web 服务。
2. **GUI / Torch 严格进程隔离:** **GUI 进程永远禁止 `import torch`**。所有 `--dry-run`、`allclose` 和 `bench.py` 训练均通过 `subprocess` 调用外部 Python 解释器执行，防止 CUDA 初始化阻塞界面或显存泄漏拖垮编辑器。
3. **Zero-Runtime Export:** 导出的 `model.py` 与 `model_proxy.py` 必须是零黑盒依赖的纯 PyTorch 2.x 代码。
4. **Static-First Compiler:** 拓扑排序、符号 Shape 推导、参数量/FLOPs/显存估算与代码生成均在无 PyTorch/无 GPU 环境下纯静态完成。
5. **No Low-Level Ops & No Distributed Config:** 不做 `MatMul`/`Softmax` 级拆解，不包含 TP/PP/EP 并行配置。
6. **v0.4 范围克制（10 个积木）：** 初版砍掉高数值风险的 `HybridSlot`（fp16 长序列 parallel scan）与 `block_local`（两者均移入 v0.5+ Roadmap），聚焦 **7 个基础积木 + `MoE` + `Chunk`/`Unchunk`**，确保 3 套核心预设（Llama / Looped / PHOTON）全部高可靠落地。

---

## 2. Tech Stack & Repo Structure

- **GUI Framework:** Python 3.10+ + `dearpygui>=2.0`（内置 `node_editor`、`plot`、`file_dialog`）
  - **Windows 体验必选项：** 显式通过 `dpg.add_font` 加载系统 CJK 字体（如 `msyh.ttc` / Noto Sans CJK）、开启 Windows High-DPI 缩放支持、自建命令模式 `Undo/Redo` 栈与节点对齐辅助。
- **Schema & Validation:** `pydantic>=2.0`
- **Export:** Python 标准库 `json` + `zipfile`
- **Verification & Wind Tunnel (Subprocess):** `torch>=2.2`, `datasets`（TinyStories）
- **Testing:** `pytest` + `hypothesis`（可选，用于 Shape 代数属性测试与 DAG Fuzz）

```text
weasellm/
├── pyproject.toml
├── SPEC.md
├── weasellm/
│   ├── __init__.py
│   ├── main.py                  # DearPyGui 启动入口（严禁 import torch）
│   ├── schema.py                # architecture.json v0.4.0 Pydantic 定义与 DimExpr
│   ├── registry/
│   │   └── nodes.py             # 10 个积木元数据、动态端口、Shape/FLOPs 规则
│   ├── compiler/
│   │   ├── resolve.py           # $var 解析，生成 FullConfig / ProxyConfig
│   │   ├── dag.py               # 环检测、Kahn 拓扑排序、权威层数展开统计
│   │   ├── shape_infer.py       # 多轴 DimExpr 推导、Body/Embed 拆分账本、FLOPs、Linter
│   │   ├── proxy_scale.py       # 缩比词表替换、Repeat 缩比与解析法基线求解
│   │   └── codegen.py           # 参数化 Subgraph、函数式 aux_loss、orig_len 传递
│   ├── templates/
│   │   └── bench.py.tmpl        # 多 seed、固定 token 预算、解析基线对齐风洞脚本
│   ├── presets/
│   │   ├── llama.py             # 预设 1：标准 Llama (GQA + RoPE + SwiGLU)
│   │   ├── looped.py            # 预设 2：权重共享 Looped Transformer
│   │   └── photon.py            # 预设 3：Chunk/Unchunk + Cross-Attn 分层架构
│   └── ui/
│       ├── fonts.py             # CJK 字体加载与 Windows High-DPI 初始化
│       ├── history.py           # Undo / Redo 命令栈
│       ├── state.py             # 工程状态管理与本地 .weasellm.json 读写
│       ├── app.py               # 主窗口与菜单栏
│       ├── canvas.py            # dpg.node_editor 画布、多选对齐、Subgraph 标签页
│       ├── inspector.py         # 右侧属性面板（含 $var 引用与端口联动）
│       ├── ledger.py            # 拆账面板（Total / Body / Active Body / Embed / FLOPs）
│       └── wind_tunnel_panel.py # Subprocess 调用 --dry-run / bench.py + 实时 dpg.plot
└── tests/
    ├── test_shape_algebra.py    # DimExpr gcd 幂等性与跨轴属性测试
    ├── test_dag_fuzz.py         # 随机合法 DAG fuzz -> codegen -> meta dry-run
    ├── test_llama_equiv.py      # Llama 预设 vs 手写参考实现 logits allclose + 100步过拟合
    └── test_wind_tunnel.py      # 解析基线匹配与多 seed bench 逻辑测试
```

---

## 3. Unified Schema (`schema_version: "0.4.0"`)

> 统一使用 `0.4.0` 版本号；消除 `GlobalConfig.n_layers` 与 `Repeat.times` 的双源冲突——`GlobalConfig.vars`（或显式超参）仅提供 `$var` 默认值，**图的拓扑与 `Repeat.times`（执行遍数，不是物理层数）是层数的唯一权威数据源（SSOT）**。

```python
from typing import Literal, Union
from pydantic import BaseModel, Field

class SymbolicDim(BaseModel):
    """
    有理数符号维度，支持独立序列轴（如 "S", "S_kv", "S_enc"）以防 Cross-Attention 误匹配。
    每次乘除自动做 gcd 约分，确保 S -> Chunk(4) -> Unchunk(4) 严格还原为 S。
    """
    axis: str                         # e.g. "B", "S", "S_1"
    num: int = 1
    den: int = 1

DimExpr = Union[int, SymbolicDim]

NodeType = Literal[
    "TokenEmbedding",
    "RMSNorm",
    "Attention",
    "SwiGLU",
    "MoE",
    "Linear",
    "Add",
    "Repeat",
    "Chunk",
    "Unchunk",
]

ParamValue = Union[str, int, float, bool]

class ProxyScaleConfig(BaseModel):
    vocab_size: int = 4096            # 独立缩比词表，避免 32k 词表吞噬 70%+ 参数预算
    d_model: int = 256
    n_heads: int = 4
    n_kv_heads: int = 2
    layer_ratio: float = 0.25         # scalable=True 的 Repeat 缩放后最小为 1
    aspect_ratio_tol: float = 0.35    # 基线与代理的宽高比 (d_model / L) 容差带
    baseline_match: Literal["active_body_params", "total_body_params"] = "active_body_params"

class GlobalConfig(BaseModel):
    vocab_size: int = 32000
    d_model: int = 1024
    n_heads: int = 16
    n_kv_heads: int = 4
    n_layers: int = 16                # 仅作为 "$n_layers" 变量池默认值（Repeat.times 的执行遍数），权威深度由图内 Repeat 统计
    max_seq_len: int = 4096
    aux_loss_coef: float = 0.01
    proxy_scale: ProxyScaleConfig = Field(default_factory=ProxyScaleConfig)

class NodeDef(BaseModel):
    id: str
    type: NodeType
    label: str | None = None
    params: dict[str, ParamValue]     # 支持 "$d_model", "$n_layers" 等引用
    position: tuple[float, float] = (0.0, 0.0)

class EdgeDef(BaseModel):
    id: str                           # 必填，供 Linter 精确标红连线
    source: str = Field(alias="from") # "node_id:port" 或 "in:port"
    target: str = Field(alias="to")   # "node_id:port" 或 "out:port"

class SubgraphDef(BaseModel):
    inputs: list[str]
    outputs: list[str]
    nodes: list[NodeDef]
    edges: list[EdgeDef]

class GraphDef(BaseModel):
    inputs: list[str] = Field(default_factory=lambda: ["ids"])
    outputs: list[str] = Field(default_factory=lambda: ["logits"])
    nodes: list[NodeDef]
    edges: list[EdgeDef]

class ArchMeta(BaseModel):
    name: str
    description: str = ""

class ArchBlueprint(BaseModel):
    # Tolerant on read: missing, older semantic versions, legacy ints and unknown future
    # strings are accepted and coerced to SCHEMA_VERSION ("0.4.0"), with a warn migration;
    # saving always writes the current version.
    schema_version: str | int | None = "0.4.0"
    meta: ArchMeta
    global_config: GlobalConfig
    subgraphs: dict[str, SubgraphDef] = Field(default_factory=dict)
    graph: GraphDef

class LintDiagnostic(BaseModel):
    node_id: str | None = None
    edge_id: str | None = None
    subgraph_id: str | None = None
    level: Literal["error", "warn"]
    message: str
```

---

## 4. Node Registry (v0.4 精选 10 个核心积木)

| NodeType | Ports (`In -> Out`) | Key Params | Shape Rule | PyTorch Mapping & Codegen Contract |
| :--- | :--- | :--- | :--- | :--- |
| **TokenEmbedding** | `ids -> out` | `vocab_size`, `dim` | `[B, S] -> [B, S, D]` | `nn.Embedding(vocab_size, dim)`（账本归类为 Embed 参数） |
| **RMSNorm** | `x -> out` | `dim`, `eps` | Keep | 自定义 `RMSNorm(nn.Module)` |
| **Attention** | `attn_mode="self"`: `x -> out`<br>`attn_mode="cross"`: `q, kv -> out` | `dim`, `n_heads`, `n_kv_heads`, `attn_mode`, `mechanism` (`"sdpa"` \| `"linear"`), `rope_mode` (`"self"` \| `"none"`), `mask_type` (`"causal"` \| `"sliding_window"` \| `"bidirectional"`), `window_size`, `attn_softcap`, `qk_norm`, `value_residual` | `self`: `[B, S, D]`<br>`cross`: `[B, S_q, D]`（允许独立序列轴） | GQA + RoPE + `F.scaled_dot_product_attention`（`mechanism="sdpa"`）。`causal` 走 `is_causal=True`；`sliding_window` 在 `cross` 或带窗场景使用带状因果掩码并附带 Linter 显存告警。`mechanism="linear"` 实现因果线性注意力（φ(x)=elu(x)+1，分块扫描，分块内 C×C 三角掩码 + 分块间 D×D 状态，绝不构造 S×S 矩阵），仅支持 `mask_type="causal"`、`attn_mode="self"`、`attn_softcap=0`；详见 `docs/LINEAR_ATTENTION.md` |
| **SwiGLU** | `x -> out` | `dim`, `mult` | Keep | Gate/Up/Down 3 个 `nn.Linear` + `F.silu` |
| **MoE** | `x -> out` | `dim`, `num_experts`, `top_k`, `mult` | Keep | Top-K Router + Expert FFN；**返回 `(out, aux_loss)` 函数式透传，严禁内部 `append` 副作用** |
| **Linear** | `x -> out` | `in_dim`, `out_dim`, `bias`, `tie_weights`, `tie_to` | `[..., in] -> [..., out]` | `nn.Linear`；若 `tie_to` 指向 `TokenEmbedding` 则生成权重共享且账本归为 Head 参数 |
| **Add** | `a, b -> out` | `mode` (`"add"` \| `"weighted"` \| `"gated"`) | `shape(a) == shape(b)`（同一序列轴且比例一致）| `a + b` / Learnable Weight / Sigmoid Gate |
| **Repeat** | Dynamic (inherits `subgraph`) | `subgraph`, `times`, `scalable`; component-level sharing via subgraph nodes' `weight_binding` | Recursive | Static expanded stack (non-loop): `times` independent layers; `weight_binding.repeat_shared` = cross-layer sharing, `unique` = independent. Legacy `share_weights`/`inner_layers`/`mode='loop'` migrate to Repeat(body)+Loop(controller) or a static stack. |
| **Loop** | `x -> out, state` | `times`, `loop_norm`, `dynamic_t`, `bptt_steps`, `t_mean/t_min/t_max` (loop-control only; no subgraph/body_layers/MoD params) | Controller: same shape for `out` and `state` as `x` | Pure loop controller. The looped region is graph wiring in the root graph: feedback `Loop:state -> body entry`, an external initial edge into the same entry (pass 0), body nodes feeding `Loop:x`, and `Loop:out` downstream. The region may be one Repeat or a multi-node path; other cycles/overlapping regions/state-as-downstream are refused. `out` = final pass result, `state` = re-injected feedback value (same tensor for a pure feedback body). Inside a Loop body `weight_binding.repeat_shared` = shared across passes, `unique` = per-pass independent (single-Repeat body; multi-node bodies all-shared only). |
| **Chunk** | `x -> out` | `chunk_size` (`k`), `method` (`"concat_proj"` \| `"mean_pool"`), `out_dim`, `pad_to_multiple` | `[B, S, D] -> [B, S/k, D_out]` | 自动 `F.pad` 到 `k` 的倍数；**`mean_pool` 必须使用 `pad_mask` 做 masked mean**；显式产出并记录 `orig_len` 张量/元数据 |
| **Unchunk** | `x -> out` | `chunk_size` (`k`), `method` (`"repeat"` \| `"linear_split"`), `out_dim`, `source_chunk` | `[B, S/k, D] -> [B, S, D_out]` | Repeat / LinearSplit + Reshape，**读取配对 `source_chunk` 传入的显式 `orig_len` 精确切片还原** |

---

## 5. Compiler Pipeline Hardening (`weasellm/compiler/`)

1. **Variable Resolution (`resolve.py`)**: 解析 `$var` 引用，生成 `FullConfig` 与 `ProxyConfig`（`ProxyConfig` 显式替换 `vocab_size` 为 `proxy_scale.vocab_size`，并对 `scalable=True` 的 `Repeat` 缩比）。
2. **DAG & Depth Analysis (`dag.py`)**: 环检测 + Kahn 拓扑排序；递归遍历 `Repeat` 计算 **物理深度** `total_residual_layers` 与 **执行遍数**（execution depth）`execution_residual_layers`（唯一权威源）。
3. **Symbolic Shape, FLOPs & Split Ledger (`shape_infer.py`)**:
   - 多轴 `DimExpr`（`gcd` 约分 + 独立序列轴识别）沿拓扑序推导张量维度；
   - **账本拆分**：严格拆分为 `Total Params`、`Body Params`、`Active Body Params`、`Embed+Head Params`、`FLOPs/token`、权重显存（FP16/Q4）及 32K/128K KV Cache。
4. **Codegen (`codegen.py`)**:
   - **参数化 Subgraph 类：** 每个 `SubgraphDef` 编译为按调用点传入 `dim_in` / `dim_out` 等实例化参数的 `nn.Module` 类（若同一子图被多个不同尺度调用点复用，各自独立实例化互不干扰）。
   - **纯函数式 `aux_loss` 汇集：** 所有模块按局部返回值累加 `aux_loss`（`out, layer_aux = block(...)` -> `total_aux = total_aux + layer_aux`），完美兼容 `torch.compile`、梯度累积与 `checkpoint`。
   - **显式 `orig_len` 携带：** 编译器在存在 `Chunk -> ... -> Unchunk` 的作用域内自动维护 `chunk_lengths: dict[str, int]`（在 `Subgraph` 或顶层 `forward` 间作为显式参数/返回值透传），确保 `Unchunk` 精确截断恢复动态长度。
   - **统一 `forward` 与 `_init_weights`：** `forward(self, input_ids, labels=None)` 推理返回 `logits`，训练返回 `(logits, total_loss, metrics)`；残差投影缩放使用 `dag.py` 统计的 **执行遍数**（execution depth），不是物理深度。

---

## 6. Rigorous Wind Tunnel (`bench.py`)

### 解决欠定问题：解析求解基线 + 宽高比约束
- **禁止自由搜参：** 根据标准 Llama-style 层的解析参数公式（含 SwiGLU $3 \cdot d \cdot d_{ff}$ 与 GQA $2 d^2 (1 + n_{kv}/n_h)$），直接根据目标 **Active Body Params** 解析求解基线 `d_model` 与 `n_layers`：
  - 优先保持与代理模型相同的层数或宽高比带（`|d_base/L_base - d_proxy/L_proxy| <= aspect_ratio_tol`）；
  - 对齐至 `head_dim` 整数倍，同时校核 **Body Params 偏差 < 3%** 且 **FLOPs/token 偏差 < 5%**。

### 统计显著性要求
- **固定 Token 预算 + 多种子：** 默认连续跑 `--seeds 42,43,44`（3 seeds），固定训练 token 总数（如 TinyStories 30M–50M tokens）与统一词表（`proxy_scale.vocab_size`）。
- **实时与最终报告：** 训练过程向标准输出/JSONL 写入每步 loss（供 DearPyGui `dpg.plot` 实时渲染），结束输出完整对比表：
  ```text
  Model | Body Params (Active/Total) | Embed+Head | FLOPs/tok | Val Loss (mean±std) | Peak VRAM (GB) | Throughput (tok/s)
  ```

---

## 7. Validation Matrix & Milestones (Vertical Slice First)

### 强制测试矩阵 (`tests/`)
1. **`test_llama_equiv.py`（数值等价 + 可训练性）：** 拷贝手写参考 Llama 权重至导出的 `model.py`，校验前向 `logits` 满足 `torch.allclose(..., atol=1e-5, rtol=1e-4)`；固定 seed 跑 100 步单 batch 过拟合，断言 `loss` 显著下降。
2. **`test_shape_algebra.py`（代数属性测试）：** 验证 `DimExpr` 在任意 `Chunk(k) -> Unchunk(k)` 链上满足 `gcd` 幂等还原及多轴隔离。
3. **`test_dag_fuzz.py`（Fuzz 测试）：** 随机生成合法有向无环图 → `codegen` → `torch.device("meta")` dry-run 零报错。
4. **`test_wind_tunnel.py`：** 验证解析法 Llama 基线求解误差与 `bench.py --dry-run` 端到端通过。

### Milestones（先竖切，再横向铺开）
- **M0 (Vertical Slice — 第一刀竖切)：** 只用 `Llama` 预设，从 `schema -> resolve -> dag -> shape_infer -> codegen -> allclose & 100步过拟合 -> bench.py 解析基线与多 seed 对比表` 全线贯通。
- **M1 (Full Compiler Core & Rigorous Ledger)：** 补全 `DimExpr` 多轴代数、完整拆分账本（Body/Embed/FLOPs）、DAG Fuzz 测试与 ZIP/目录导出。
- **M2 (DearPyGui Open-Source Desktop Studio)：** 搭建独立原生窗口（High-DPI + CJK 字体）、`dpg.node_editor` 交互画布（Undo/Redo、多选对齐、Subgraph 标签页）、属性检查器、实时账本与 Linter 标红、subprocess `--dry-run` 与风洞实时 `dpg.plot` 曲线。
- **M3 (Experimental Primitives & Presets)：** 补齐 `Chunk`/`Unchunk`（masked mean + `orig_len` 显式流转）、Cross-Attention、`MoE`（函数式 `aux_loss`），交付 `Looped` 与 `PHOTON` 预设并通过全套等价性与风洞验证。

---

## 8. Depth / Routing Semantics (normative)

The full reference is [`docs/LOOP_AND_MOD_SEMANTICS.md`](docs/LOOP_AND_MOD_SEMANTICS.md);
the four rules below are normative and are enforced by tests.

1. **MoD routing (`MoDWrapper.routing_mode`)**
   - Default and generated value: `"causal_threshold"` (`DEFAULT_MOD_ROUTING_MODE`).
     Codegen always emits `routing_mode=...` explicitly, including for FFN-only MoD,
     where the `Repeat`'s mode is propagated to every `SwiGLU` wrapper it schedules.
   - `"legacy"` (full-sequence top-k) leaks future tokens during training. Old
     blueprints without the parameter are **migrated** to `causal_threshold` with a
     visible warning; an explicit `legacy` value is refused by `export_blueprint` and by
     the Wind Tunnel (node/parameter/value/reason named). It survives only behind
     `weasellm build --allow-legacy-mod-inference`, and the generated source labels every
     such wrapper `INFERENCE-ONLY`.
   - Regression: `tests/test_mod_causality_regression.py` — perturbing the last of 40
     tokens leaves the earlier logits **bit-identical (`0.0`)** for the full model and
     the Wind Tunnel proxy in train mode.
2. **MoE gating.** `top_k == 1` keeps the selected expert's **raw** softmax
   probability (a renormalised single gate is constant → the router got ~4e-12 of
   gradient); `top_k > 1` normalises over the selected top-k (sums to 1), unchanged.
   Regression: `tests/test_moe_router_gradient.py`.
3. **Loop depth.** Four quantities are distinct and reported by the ledger, the exported
   `config.json` (`depth` block), the Wind Tunnel fidelity report and the docs:
   **physical depth** (distinct residual stages the graph owns; the Loop controller owns
   none and its body region counts once), **execution passes / execution depth**
   (body-region stages x Loop `times`; `times` for a static Repeat stack), **unique
   parameter count** (shared-across-passes components count once per body layer; per-pass
   unique components count per pass) and **execution FLOPs** (body-region FLOPs charged
   once for pass 0 and `times-1` more times; the root cost is paid once). `num_loops`
   (runtime pass override) must be an integer in `[1, 1024]`; `0`, negatives, booleans
   and non-integers raise `ValueError` in the generated model, and `Loop.times` /
   `Repeat.times` are lint errors. A hybrid Loop (single-Repeat body with at least one
   `unique` component) additionally caps `num_loops <= times` because only `times`
   per-pass copies exist. The Inspector shows the Loop controller's `times` as
   **执行遍数 / Execution passes** and has no `subgraph` / `body_layers` selector; Weight
   Sharing is a separate section targeting the body components (Repeat subgraph
   components or direct region nodes) and writes their `weight_binding`. Labels are
   display-only and the stored keys (`times`, ...) never change. Legacy body-owning Loop
   nodes and legacy Repeat `share_weights`/`inner_layers`/`mode="loop"` migrate to
   Repeat(body) + Loop(controller) with feedback wiring (or to a static Repeat stack)
   with warnings. Residual-output projections are initialised by
   `0.02 / sqrt(2 x execution_depth)` (previously the physical depth, which was wrong for
   loops). Regression: `tests/test_loop_depth_semantics.py`,
   `tests/test_looped_preset_semantics.py`, `tests/test_loop_parameter_labels.py`.
   Config field semantics: top-level `n_layers` stays **design-time**
   (`global_config.n_layers`, the `$n_layers` variable); `config.semantics` mirrors
   `model.SEMANTICS` and carries the **physical** `n_layers` (plus `design_n_layers`,
   actual/design `n_heads`/`n_kv_heads`), and `config.depth` carries all four
   quantities. The shared trainer checks the authoritative `semantics` block and the
   `depth.physical_residual_layers` consistency, never design `n_layers` against
   physical depth; a wrong vocab/d_model/head count/physical depth is still refused.
   Regression: `tests/test_export_config_semantics.py`.
4. **MoD capacity is a target, not compute.** `capacity` is a schedule knob; with
   `causal_threshold` the measured per-layer activation rate varies (3.125 %–98.4375 %,
   mean 49.02 % at a 50 % target). The ledger marks MoD FLOPs as estimated at the
   target; `bench.py` measures and reports every layer's rate and FLOPs effect, stores
   them in `wind_tunnel/last_run.json` (`mod_activation`) and the results panel renders
   them. Actual MoD FLOPs = dense × measured rate. Regression:
   `tests/test_mod_capacity_reporting.py`.
