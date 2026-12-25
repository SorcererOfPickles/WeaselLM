# WeaselLM

[中文](README.md) | [English](README.en.md)

**原生桌面 LLM 架构 CAD + 零运行时 PyTorch 编译器。**

在画布上把模型做成真实计算图，从模型一路钻到张量算子，实时看参数量 / FLOPs / KV 成本，
再导出一份**纯 PyTorch** —— 换一台机器、不装 WeaselLM 也能训练。

> 名字取自白鼬，因为它很可爱

状态：**Public Alpha RC2**（预发布；tag `v0.4.1-alpha-rc2`，`main` 上还有 tag 之后的修复）。
哪些已验证、哪些实验性、哪些不支持、哪些还没验证，请直接看
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) —— 那里写得很直白。

> **界面英文翻译尚未完成 / The English UI translation is still in progress.**
> 把界面语言切到 English 后，部分面板、节点端口标签与工程窗口仍显示中文；
> 英文截图（`docs/screenshots/en/`）如实反映当前状态。本 README 的英文版 [README.en.md](README.en.md)
> 是完整翻译；未翻译的界面文案不在此处的承诺范围内。

---

## 先看一眼

<p align="center">
  <img src="docs/screenshots/zh/07_auto_layout_photon.png" alt="PHOTON MoD（FFN 选择性共享）语义布局：encoder / bottleneck / decoder / head 四泳道" width="100%">
</p>
<p align="center"><sub><b>PHOTON MoD（FFN 选择性共享）</b>（按 <code>G</code> 语义布局）— encoder / bottleneck / decoder / head 四泳道，Chunk/Unchunk 镜像对称，skip 走外圈，残差汇合贴 Add</sub></p>

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/zh/01_l0_overview.png" alt="L0 模型总览：Llama 预设" width="100%"><br><b>L0 模型总览</b> — Llama 预设，16 层标准堆叠，连线带张量形状</td>
    <td width="50%"><img src="docs/screenshots/zh/02_block_editor.png" alt="L1 块编辑器：RMSNorm → Attention → Add → FFN → Add" width="100%"><br><b>L1 块编辑器</b> — 节点画布与右侧实时资源账本</td>
  </tr>
</table>

## 它能做什么

- **四级 Houdini 式钻取**
  - **L0 宏观图** —— 可编辑的模型 DAG：Chunk/Unchunk 梯形、MoD 菱形、虚线 `Repeat` 容器、
    跨层 skip 弧线，连线上直接标 `[B,S,D]` 张量形状。官方四预设为 llama / looped /
    selectively_tied / photon_mod_loop（另附 moe、yoco、photon 参考架构）
  - **L1 层内** —— `RMSNorm → Attention → Add → FFN → Add`，权重共享按组可见
  - **L2 模块内部** —— GQA、RoPE、QK-Norm、值残差、logit 软截断、SwiGLU 倍率
  - **L3 算子图** —— Q/K/V/O 投影、`SDPA_Core`（softmax 或线性注意力），以及直接写公式的
    `TensorWrangle`。浏览 L3 是只读的派生视图；把模块转成可编辑子图是一个**明确动作**，
    且转换前后数值等价（GPU 上逐位一致）
- **节点编辑与布局** —— 在光标处创建节点、复制/粘贴/带共享权重粘贴/原地复制、多选、
  插入到连线上；统一的撤销/重做覆盖 L0–L3 的画布编辑（L3 派生预览有独立历史）。
  语义缩放按缩放级别显示摘要；自动布局支持横向 (`L`)、纵向 (`Shift+L`)、
  语义 U 形 (`G`) 与紧凑模式。语义模式识别配对 Chunk/Unchunk，把 PHOTON 类图分成
  encoder / bottleneck / decoder / head 四条泳道（详见
  [docs/AUTO_LAYOUT_V2.md](docs/AUTO_LAYOUT_V2.md)）
- **共享文件浏览器** —— 打开 / 保存 / 导出都使用内置的 DearPyGui 文件浏览器，
  不调用原生文件对话框（见 [docs/GUI_DOGFOOD.md](docs/GUI_DOGFOOD.md)）
- **轻量工程** —— 一个工程文件夹可以放多个模型：`project.json` 索引、
  `models/*.loom`、按模型名命名的扁平导出 `exports/<stem>.py` + `<stem>.json`
  和一份共享的 `exports/train.py`、运行记录 `runs/<model_id>/<run_id>/`。
  模型有稳定的 `model_id`，重命名保留运行历史，复制会创建新 id；单独的 `.loom`
  仍然支持。风洞和显式校验所需的 bundle 只缓存在 `.weasellm/export_bundle/`
- **零运行时导出** —— `model.py` / `config.json` / `train_example.py` / `bench.py`，
  以及工程里的 `<stem>.py` + `<stem>.json` + `train.py`，都不含任何 `import weasellm`；
  `train.py` 只依赖 PyTorch 和标准库
- **实时资源账本** —— 参数（按共享权重去重）、FLOPs、KV 缓存；算不准的地方标
  `≈ 估算` / `Unknown` 并附依据，不会假装是 0
- **风洞（Wind Tunnel）** —— 小模型代理对分析式对齐的 Llama 基线。结果里显式记录
  device / dtype，`autocast` 只有真的发生了才算开启，FP16 才用 GradScaler；
  loss / 梯度非有限值会被检测；支持等 body 参数、等 total 参数、等 FLOPs 三种对齐
  （FLOPs 残差 >5% 会拒绝）；给出 proxy 保真度报告、逐层 MoD 实测激活率和 FLOPs 影响；
  非因果结构默认被拒绝，只有明确允许的实验才会运行并扣留 PPL
- **线性注意力** —— `Attention.mechanism='linear'`：因果前缀扫描，特征映射 `elu(x)+1`，
  分块扫描，fp32 累加，支持 GQA 与 fp32/bf16/fp16；导出模型和风洞代理使用逐字节相同的
  内核。线性注意力下与非因果 mask、cross-attention、softcap 等无法表达的组合会被明确
  拒绝（详见 [docs/LINEAR_ATTENTION.md](docs/LINEAR_ATTENTION.md)）
- **能力注册表，拒绝静默降级** —— 每个算子的参数值都有状态：
  `SUPPORTED` / `EXPERIMENTAL` / `NOT_IMPLEMENTED` / `UNEXPOSED` / `INEFFECTIVE`。
  不支持的值在编译期、导出模型的 `__init__` 和 GUI 里都被拒绝或隐藏，
  已审计的参数表见 [docs/PARAMETER_AUDIT.md](docs/PARAMETER_AUDIT.md)
- **Checkpoint 与 RoPE base** —— 显式 L3 物化后参数路径会变（`attn.lam_v → attn.sdpa.lam_v`），
  WeaselLM 用 `strict=True` 迁移旧权重，不静默吞掉参数；优化器状态迁移明确不支持
  （`migrate_training_checkpoint()` 会报错）。自定义 RoPE base 记录在模块状态与
  `config.json` 的 `rope_bases` 里，checkpoint 往返保持，默认 checkpoint 不会把
  base 泄漏成上一次运行的值
- **循环 / MoD / MoE 语义** —— 物理深度与执行遍数、唯一参数量与执行 FLOPs
  分开报告；MoD 默认使用因果的 `causal_threshold`（逐 token 门控），
  会泄漏未来 token 的 `legacy` 全序列 top-k 被训练路径拒绝；MoE `top_k=1`
  使用原始门控概率，路由器有真实梯度。规范见
  [docs/LOOP_AND_MOD_SEMANTICS.md](docs/LOOP_AND_MOD_SEMANTICS.md)

## 截图

下面是真实 DearPyGui 窗口在 `WEASELLM_VIEWPORT=1680x1000` 下的截图
（PNG 为 1664×961 的窗口客户区）。本页使用中文界面；英文界面截图在
[`docs/screenshots/en/`](docs/screenshots/en/)，由 [README.en.md](README.en.md) 使用。
每张图的说明见 [`docs/screenshots/README.md`](docs/screenshots/README.md)；
两组截图都由 [`scripts/capture_readme_screenshots.py`](scripts/capture_readme_screenshots.py)
通过真实视口和界面回调抓取。

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/zh/03_attention_l3.png" alt="L3 注意力算子图（只读派生视图）"><br><b>L3 算子图</b> — Attention 的只读派生视图，“转换为可编辑子图”是明确动作</td>
    <td width="50%"><img src="docs/screenshots/zh/04_wind_tunnel.png" alt="风洞面板：一次完成的合成数据实验"><br><b>风洞</b> — 一次已完成的合成数据实验（CPU / fp32），显示 status、PPL、FLOPs 与基线对比</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/zh/05_project_manager.png" alt="工程管理器：多个模型"><br><b>工程管理器</b> — 同一工程里的四个模型，含参数与导出状态</td>
    <td width="50%"><img src="docs/screenshots/zh/06_file_browser.png" alt="内置文件浏览器打开工程"><br><b>内置文件浏览器</b> — 打开工程时显示 <code>models/</code> 下的 <code>.loom</code> 文件</td>
  </tr>
</table>

## 安装

完整验证过的环境只有 **Windows 11 + Python 3.12**（包声明 `requires-python >=3.10`；
Linux / macOS / 3.10 / 3.11 尚未验证，见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)）。

```bash
# 编辑器 + 编译器（DearPyGui 和 pydantic 是基础依赖）
pip install -e .

# 需要跑风洞时再加 PyTorch
pip install -e ".[torch]"
```

用 `uv` 的话：

```bash
uv run weasellm ui
uv run --extra torch weasellm ui
```

> 旧指引里的 `pip install -e ".[ui]"` / `uv run --extra ui weasellm ui` 仍然可用：
> `ui` 现在是兼容性的空 extra，DearPyGui 已经是基础依赖。
> 如果使用下载的发行包，解压后直接运行 `launch.bat`（或桌面快捷方式安装脚本
> `install_local.bat`）。

## 下载哪个包

当前构建（2026-12-15 的 `scripts/make_dist.py` 产物）实测值；重新打包后体积会有小幅变化。

| 包 | 压缩包 | 解开后 | 内容与能力 |
|---|---|---|---|
| **lite**（默认推荐） | **60.2 MB** | 173.8 MB | 自带 Python 运行时 + DearPyGui + pydantic + 包源码；编辑 / 静态分析 / 保存加载 / 导出 / CLI。**不含 PyTorch，不含风洞** |
| **full** | **189.1 MB** | 696.1 MB | lite + CPU PyTorch 栈（torch、sympy、networkx、jinja2 等），全套含风洞。**不含 CUDA** |
| **dev** | **3.1 MB** | 7.0 MB | 只有源码树（`weasellm/`、`tests/`、`scripts/`、`docs/`、`examples/`），自备虚拟环境 |

> **full 不包含 CUDA。** 想用 NVIDIA 显卡训练，请导出 bundle 后在自己的 CUDA 环境里跑；
> 打包分发页不要写成"下载 full 即可显卡训练"。

Lite 里 `[03] 风洞实验` 面板不会消失，而是显示 `COMPUTE BACKEND NOT DETECTED`
与逐项能力状态，并提示改用 full。逐项验收见
[docs/DISTRIBUTION_ACCEPTANCE.md](docs/DISTRIBUTION_ACCEPTANCE.md)，
体积构成与取舍见 [docs/DISTRIBUTION_AUDIT.md](docs/DISTRIBUTION_AUDIT.md)。
自己打包：`python scripts/make_dist.py --profile lite --out dist_pkgs`
（`--profile lite|full|dev`；哈希写入 `SHA256SUMS.txt`）。

## 快速开始

```bash
weasellm ui                                # 打开工作室
weasellm build llama --out my_export       # 无界面导出（独立 bundle 布局）
python my_export/full_model/model.py --dry-run
```

在界面里用 **文件 → 新建空白模型** 从零搭一个最小 Transformer 的 5 分钟图文流程见
[QUICKSTART.md](QUICKSTART.md)（其中的界面步骤仍适用，但它写于 RC1；导出目录示例是旧的
bundle 布局。工程里的导出以 `exports/<stem>.py` + `<stem>.json` + `train.py` 为准）。
现成工程在 [`examples/`](examples/)。

工程（多模型）目录：

```
<project>/
  project.json                  # 轻量索引：稳定 model_id、相对路径
  models/*.loom                 # 每个可编辑模型一个蓝图
  exports/<stem>.py             # 模型源码（与模型同名）
  exports/<stem>.json           # 配置（按文件名配对）
  exports/train.py              # 所有模型共享的训练 / SFT / 生成入口
  runs/<model_id>/<run_id>/     # architecture.json + run.json + checkpoint
  .weasellm/export_bundle/      # 风洞 / 显式校验用的 bundle 缓存（按需生成）
```

## 预设

参数量为完整模型、唯一参数（权重共享去重），由静态账本核验；七个预设都可以
`weasellm build <preset> --out <dir>`。GUI 的预设菜单列出 llama / looped / moe / yoco /
selectively_tied / photon_mod_loop；`photon` 可通过 CLI（`weasellm build photon`）或打开
包含该架构的 `.loom` 使用。

| 预设 | 思路 | 参数量 |
|---|---|---|
| `llama` | Llama 风格基线（GQA / RoPE / SwiGLU） | 208,978,944（209.0 M） |
| `looped` | 纯 Loop 控制器（1 输入 `x`，2 输出 `out`/`state`）围绕 16 层 Repeat 循环体接线：`embed -> Repeat(16 个独立层) -> Loop(times=2) -> final_norm`，`Loop.state -> Repeat.x` 反馈；Repeat 各层独立（循环体无 weight_binding）；Loop 自己的 `share_attention`/`share_ffn`/`share_norm` 默认开启，跨 2 遍复用同一组参数；16 层体执行 FLOPs 2×，总额 1.76× llama | 208,978,944（209.0 M） |
| `selectively_tied` | FFN 共享、Attention 逐轮独立（非循环） | 51,652,608（51.7 M） |
| `photon` | 两级分块压缩 + 局部解码器 | 432,388,096（432.4 M） |
| `photon_mod_loop` | PHOTON + FFN-only MoD + FFN 选择性权重共享（非循环） | 180,731,904（180.7 M） |
| `moe` | 8×2 专家对照架构 | 1,148,748,800（1,148.7 M） |
| `yoco` | 跨层 KV 共享对照架构 | 208,978,944（209.0 M） |

## 验证与证据

| 验证 | 结果 | 证据 |
|---|---|---|
| 测试套件 | `pytest -q` → **966 passed, 2 skipped** | 本仓库 `main`；见 [TESTING.md](TESTING.md) |
| GUI 狗食 | `python scripts/gui_dogfood.py` → **exit 0（8/8 工作流）** | [docs/GUI_DOGFOOD.md](docs/GUI_DOGFOOD.md) |
| RC2 从空白工程手搭五个架构 | 五个工程共 **209/209** 项检查通过：保存/重建/重开、full+proxy 导出、独立环境 forward/backward、真实语料训练与断点续训、节点重命名不变性、非法架构拒绝 | [docs/RC2_ACCEPTANCE.md](docs/RC2_ACCEPTANCE.md) |
| 导出模型 GPU 验证 | 9 个导出模型 × RTX 4070 / V100：**45/45** 个设备×精度矩阵组合 PASS（RTX 4070：FP32/FP16/BF16；V100：FP32/FP16，BF16 明确拒绝）。每个组合 20/20 有效更新、0 跳过、0 非有限梯度。另有线性注意力溢出输入与断点续训检查全部 PASS | [docs/GPU_EXPORT_VALIDATION.md](docs/GPU_EXPORT_VALIDATION.md) |
| 共享 `train.py` 入口 | `Photon loop ffn mod.py` 在两张卡上通过；同时用 `train.py` 检查的两份配置（`Photon loop.py`、`loop.py`）被配置兼容性检查拒绝（不是模型或 GPU 失败，详见文档） | [docs/GPU_EXPORT_VALIDATION.md](docs/GPU_EXPORT_VALIDATION.md) |
| 极简训练管线 | 导出 → pretrain（保存 checkpoint）→ 同一 checkpoint 上 SFT（prompt/padding 掩码，仅监督 assistant 完成）→ 新进程加载相同 tokenizer 贪心生成；CPU 可复现 | [docs/MINIMAL_TRAINING_PIPELINE.md](docs/MINIMAL_TRAINING_PIPELINE.md) |
| 线性注意力 | 输出与梯度对独立朴素参考：CPU/GPU fp32 ≤1e-5；未来 token 扰动差分 **0.0**；无 `S×S` 分配；RTX 4070 / V100 的 fp32/bf16/fp16 通过 | [docs/LINEAR_ATTENTION.md](docs/LINEAR_ATTENTION.md) |
| L3 物化等价 | 18 个 GPU 用例 `max|Δlogits| = 0.0`；浏览不改蓝图 | [docs/GPU_SEMANTIC_VERIFY.md](docs/GPU_SEMANTIC_VERIFY.md) |
| 自动布局 | 语义 U 形布局后 PHOTON 交叉数 2 → 0、重叠 0；重复布局确定 | [docs/AUTO_LAYOUT_V2.md](docs/AUTO_LAYOUT_V2.md) |
| 能力审计 | 136 行、25 种节点类型；状态与编译期/导出运行时/GUI 一致 | [docs/PARAMETER_AUDIT.md](docs/PARAMETER_AUDIT.md) |

**没有被验证的事情也写在这里。** 完整清单见 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)：
Linux / macOS、Python 3.10/3.11、真实鼠标键盘的 RC2 验收、线性注意力在 sm_75/80/90、MPS、
fp8 和长于 4096 的序列上、以及真实 PHOTON 质量等。GPU 数值等价与训练验收的历史记录见
[docs/TRAINING_ACCEPTANCE.md](docs/TRAINING_ACCEPTANCE.md) 与
[docs/CLOSURE_ACCEPTANCE.md](docs/CLOSURE_ACCEPTANCE.md)。

## 目录结构

```
weasellm/
  schema.py            # Blueprint / Node / Edge / Subgraph（pydantic）
  project.py           # 轻量多模型工程、扁平导出、运行记录
  registry/            # nodes.py 节点定义；capabilities.py 能力注册表
  compiler/            # resolve → dag → shape_infer → weight_binding → codegen；
                       # proxy_scale、checkpoint_migration
  ui/                  # DearPyGui 工作室（Amber Laboratory 主题）
  presets/             # 参考架构
  templates/           # project_train.py / bench.py 等导出模板
tests/                 # CPU 测试；当前 966 passed, 2 skipped
scripts/               # 验收脚本（GPU、GUI dogfood、布局、最小训练管线、README 截图）
docs/                  # 验收记录、审计与语义规范
  screenshots/zh/      # 本 README 使用的中文截图
  screenshots/en/      # README.en.md 使用的英文截图
examples/              # 现成 .loom 与最小训练示例
```

## 测试

```bash
pytest -q                                              # 全量 CPU 测试
python scripts/gui_dogfood.py --out build/gui_dogfood_gate   # GUI 工作流验收（需显示环境）
python scripts/gpu_semantic_verify.py                  # GPU 物化等价门禁（需 CUDA torch）
python scripts/gpu_export_validation.py                # 导出模型 GPU × 精度矩阵（需 CUDA torch）
python scripts/capture_readme_screenshots.py --lang zh # 重新抓取 README 截图（中文）
python scripts/capture_readme_screenshots.py --lang en # （英文）
```

回归策略见 [TESTING.md](TESTING.md)（测试不过不合并；不得削弱断言）。GitHub 上的
CI 会对 `main` 的每次 push/PR 跑 `pytest -q`。

## 文档

- [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) —— 已验证 / 实验性 / 不支持 / 未验证
- [QUICKSTART.md](QUICKSTART.md) —— 从空白工程搭最小 Transformer 的图文流程
- [SPEC.md](SPEC.md) —— 架构与语义规范
- [docs/RC2_ACCEPTANCE.md](docs/RC2_ACCEPTANCE.md) —— RC2 五工程手搭验收
- [docs/PARAMETER_AUDIT.md](docs/PARAMETER_AUDIT.md) —— 参数能力审计（生成文件）
- [docs/LINEAR_ATTENTION.md](docs/LINEAR_ATTENTION.md) —— 因果线性注意力
- [docs/AUTO_LAYOUT_V2.md](docs/AUTO_LAYOUT_V2.md) —— 自动布局与语义泳道
- [docs/GPU_EXPORT_VALIDATION.md](docs/GPU_EXPORT_VALIDATION.md) —— 九个导出模型的 GPU 验证
- [docs/MINIMAL_TRAINING_PIPELINE.md](docs/MINIMAL_TRAINING_PIPELINE.md) —— 导出 → 预训练 → SFT → 生成
- [docs/LOOP_AND_MOD_SEMANTICS.md](docs/LOOP_AND_MOD_SEMANTICS.md) —— 循环深度、MoD 因果性与 MoE 门控语义
- [docs/GUI_DOGFOOD.md](docs/GUI_DOGFOOD.md)、[docs/RELEASE_ENV_ACCEPTANCE.md](docs/RELEASE_ENV_ACCEPTANCE.md)、
  [docs/TRAINING_ACCEPTANCE.md](docs/TRAINING_ACCEPTANCE.md)、[docs/DISTRIBUTION_ACCEPTANCE.md](docs/DISTRIBUTION_ACCEPTANCE.md)
- [RELEASE_NOTES.md](RELEASE_NOTES.md)、[docs/screenshots/README.md](docs/screenshots/README.md)

## 许可证

本仓库采用 **MIT + No Capture License（MITNC-1.1）**：对未被排除的任何人/组织都是 MIT 式宽松条款——可自由使用、复制、修改、合并、发布、分发、再许可和销售；仅对满足特定行为的 AI 实验室（拿公开作品训练基础模型，同时限制公众研究或做不对称 VIP 门控）及其关联方保留权利，并自带安全港与 30 天治愈恢复机制。完整条款见 [LICENSE](LICENSE)。

**个人用户用 AI 工具不受限制**：非排除用户可以为自己的目的，把作品发给任意第三方 AI 服务（包括 Claude 等）；该服务仅可做临时会话推理、短暂 prompt 缓存和法定安全/滥用日志，不得保留、训练、评测或蒸馏（详见 LICENSE §2(d)）。若所用服务默认留存输入或用于训练，请改用零留存/关闭训练的模式。

说明：它**不是 OSI 开源 / FSF 自由软件**（开源定义不允许针对特定主体的歧视），属于 *source-available*；SPDX 自定义标识为 `LicenseRef-MITNC-1.1`，GitHub 会显示为 Other。本仓库自 2026-12-24 起从 MITNC-1.0 升级到 1.1；此前按 1.0 发布的副本仍按 1.0（1.0 文本已冻结，升级需版权人或全体贡献者同意）。它只覆盖本仓库自有的代码与内容；`THIRD_PARTY_LICENSES/` 里的第三方依赖仍按各自的许可证。
