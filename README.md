# WeaselLM

**Native desktop LLM architecture CAD + zero-runtime PyTorch compiler.**

在画布上把模型做成真实计算图，从模型一路钻到张量算子，实时看参数量 / FLOPs / KV 成本，
再导出一份**纯 PyTorch** —— 换一台机器、不装 WeaselLM 也能训练。

> 名字取自传说中唯一能克制蛇怪（Basilisk）的黄鼠狼 —— 用来对抗闭源大模型。

状态：**Public Alpha RC1**。哪些已验证、哪些实验性、哪些不支持、哪些还没验证，
请直接看 [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) —— 那里写得很直白。

---

## 它能做什么

- **四级 Houdini 式钻取**
  - **L0 宏观图** —— 可自由编辑的模型 DAG：Chunk/Unchunk 梯形、MoD 菱形、虚线 `Repeat` 容器、
    跨层 skip 弧线，连线上直接标 `[B,S,D]` 张量形状。官方四预设为 llama / looped /
    selectively_tied / photon_mod_loop（另附 moe、yoco、photon 参考架构）
  - **L1 层内** —— `RMSNorm → Attention → Add → FFN → Add`，权重共享按组可见
  - **L2 模块内部** —— GQA、RoPE、QK-Norm、值残差、logit 软截断、SwiGLU 倍率
  - **L3 算子图** —— Q/K/V/O 投影、`SDPA_Core`，以及直接写公式的 `TensorWrangle`
- **零运行时导出** —— `model.py` / `config.json` / `train_example.py` / `bench.py`，
  不含任何 `import weasellm`
- **实时资源账本** —— 参数（按共享权重去重）、FLOPs、KV 缓存；算不准的地方标 `≈ 估算` / `Unknown`，
  不会假装是 0
- **风洞（Wind Tunnel）** —— 小模型代理对分析式对齐的 Llama 基线
- **显式 L3 物化** —— 浏览 L3 是只读的；把模块转成可编辑子图是一个**明确动作**，
  且转换前后数值等价（GPU 上逐位一致）
- **Checkpoint 迁移** —— 转换后参数路径会变（`attn.lam_v → attn.sdpa.lam_v`），
  WeaselLM 用 `strict=True` 迁移旧权重，不静默吞掉参数

## 安装

```bash
# 只用编辑器 + 编译器（推荐先这样试）
pip install -e ".[ui]"

# 需要跑风洞时再加 PyTorch
pip install -e ".[ui,torch]"
```

用 `uv` 的话：

```bash
uv run --extra ui weasellm ui
```

> 直接 `uv run weasellm ui` **不会**装 GUI 额外依赖，程序会明确提示你加上 `--extra ui`。
> 需要风洞时用 `uv run --extra ui --extra torch weasellm ui`。

## 下载哪个包

| 包 | 解开后 | 压缩包 | 能做什么 |
|---|---|---|---|
| **lite**（默认推荐） | 161.5 MB | **57.7 MB** | 编辑 / 静态分析 / 保存加载 / 导出 / CLI；**不含风洞**，不需要 PyTorch |
| **full** | 659.6 MB | 186.7 MB | 全套，含风洞（**仅 CPU 版 PyTorch**） |
| **dev** | 1.7 MB | 0.5 MB | 只有源码，自备虚拟环境 |

> **full 不包含 CUDA。** 想用 NVIDIA 显卡训练，请导出 bundle 后在自己的 CUDA 环境里跑；
> 打包分发页不要写成"下载 full 即可显卡训练"。

Lite 里 `[03] 风洞实验` 面板不会消失，而是显示 `COMPUTE BACKEND NOT DETECTED`
与逐项能力状态，并提示改用 full。逐项验收见
[docs/DISTRIBUTION_ACCEPTANCE.md](docs/DISTRIBUTION_ACCEPTANCE.md)。

体积构成与取舍见 [docs/DISTRIBUTION_AUDIT.md](docs/DISTRIBUTION_AUDIT.md)；
自己打包：`python scripts/make_dist.py --profile lite --out dist_pkgs`。

## 快速开始

```bash
weasellm ui                                # 打开工作室
weasellm build llama --out my_export       # 无界面导出
python my_export/full_model/model.py --dry-run
```

带"从空白工程搭一个最小 Transformer"的 5 分钟图文流程见 [QUICKSTART.md](QUICKSTART.md)。

## 预设

| 预设 | 思路 | 参数量 |
|---|---|---|
| `llama` | Llama 风格基线（GQA / RoPE / SwiGLU） | 209.0 M |
| `looped` | 单块循环执行 N 次（全权重共享） | 43.8 M |
| `selectively_tied` | FFN 共享、Attention 逐轮独立 | 51.7 M |
| `photon` | 两级分块压缩 + 局部解码器 | 432.4 M |
| `photon_mod_loop` | PHOTON + FFN-only MoD + 选择性共享循环 | 180.7 M |
| `moe` / `yoco` | 对照用参考架构 | — |

七个预设都可以 `weasellm build <preset> --out <dir>`。现成工程在 [`examples/`](examples/)。

## 实测数据（不是宣传语）

RC1 验收实跑，RTX 4070 bf16（除非另注）：

| 运行 | 模型 | 结果 |
|---|---|---|
| 最小训练 | 7.6 M Llama（GUI 导出包） | loss 8.98 → 1.54，val CE 1.36（ppl 3.91），106k tok/s，577 MB |
| V100 fp16 | 同上 | loss 8.98 → 1.85，108k tok/s，547 MB，0 NaN |
| 混合架构探针 | 77.5 M PHOTON | loss 6.49 → 2.64，val CE 2.67，20k tok/s，1.83 GB |
| PHOTON + MoD 50% | 77.5 M | loss 6.45 → 3.00，1.54 GB |
| 长上下文 | 432 M PHOTON | S=512 峰值 1803 MB → S=1024 峰值 1882 MB（2.02×，非 4×） |

原生模块 vs 物化后的 L3 模块：18 个 GPU 用例 `max|Δlogits| = 0.0`（causal、
sliding-window/64、QK-norm、softcap、值残差、GQA，fp32 与 fp16 autocast 都覆盖）。
FP64 因果性：`max|Δlogits[:, :-1]| = 0.0`。

证据：[`docs/TRAINING_ACCEPTANCE.md`](docs/TRAINING_ACCEPTANCE.md)、
[`docs/GPU_SEMANTIC_VERIFY.md`](docs/GPU_SEMANTIC_VERIFY.md)、
[`docs/GUI_DOGFOOD.md`](docs/GUI_DOGFOOD.md)、
[`docs/RELEASE_ENV_ACCEPTANCE.md`](docs/RELEASE_ENV_ACCEPTANCE.md)、
[`docs/CLOSURE_ACCEPTANCE.md`](docs/CLOSURE_ACCEPTANCE.md)。

## 目录结构

```
weasellm/
  schema.py            # Blueprint / Node / Edge / Subgraph（pydantic）
  registry/nodes.py    # 节点注册表：形状、参数、FLOPs、校验
  compiler/            # resolve → dag → shape_infer → weight_binding → codegen
  ui/                  # DearPyGui 工作室（Amber Laboratory 主题）
  presets/             # 参考架构
tests/                 # 222+ 项测试，含 GUI 层与 GPU 门禁
scripts/               # 验收脚本（GPU 等价、GUI 狗食、真实训练、发布环境）
docs/                  # 验收记录与审计报告
```

## 测试

```bash
pytest -q                                   # 全量 CPU 测试
python scripts/gpu_semantic_verify.py       # GPU 等价门禁（需 CUDA torch）
python scripts/gui_dogfood.py               # GUI 工作流验收（需显示环境）
```

回归策略见 [TESTING.md](TESTING.md)（测试不过不合并）。

## 许可证

见 [LICENSE](LICENSE)。
