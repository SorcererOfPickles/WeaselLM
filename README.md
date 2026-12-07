# WeaselLM

**WeaselLM** 是一个面向大模型（LLM）结构消融与原型验证的原生桌面 CAD 工具 + 零黑盒 PyTorch 编译器。
界面基于 Python + DearPyGui，不依赖浏览器内核；设计完的架构可以直接导出成纯 PyTorch 代码去训练，并在内置风洞（Wind Tunnel）里跟基准模型对比。

> 名字取自传说中唯一能克制蛇怪（Basilisk）的黄鼠狼 —— 用来对抗「黑盒架构」。

## 核心特性

- **四级 Houdini 式钻取画布**
  - **L0 模型总览**：单塔视图，支持 Llama / Looped / MoE / YOCO，底部可一键开关 MTP、MoD
  - **L1 层内拓扑**：`RMSNorm → Attention → Add → FFN/MoE → Add`，支持「独立定制此层」真实拆分权重
  - **L2 模块内部**：GQA / RoPE / QK-Norm / 值残差 / Logit 软截断、SwiGLU 倍率、MoE 共享专家与门控
  - **L3 张量算子图**：原子积木自由连线，并用 `TensorWrangle` 直接写自定义算子
- **零黑盒导出**：生成 `model.py`、`config.json`、`train_example.py` 与 `wind_tunnel/bench.py`，不依赖 WeaselLM 运行时即可训练
- **内置风洞**：解析法对齐 Llama 基线，多 seed 训练并实时绘制 Loss 曲线
- **新手 / 硬核双模式**：新手模式用口语化标签，硬核模式显示完整变量名与张量形状
- **20 步渐进式教程**：从缩放画布到手搓 MLA、MTP、BitNet 1.58

## 快速开始

```bash
# 用 uv 直接跑
uv run weasellm ui

# 或者用 pip 安装
pip install -e ".[ui,torch,dev]"
weasellm ui
```

风洞如果想用 N 卡加速：

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### 便携版（无需安装 Python）

把整个 `weasellm` 文件夹拷到本机后，双击 **`install_local.bat`**：它会把程序复制到
`%LOCALAPPDATA%\WeaselLM`、在桌面创建 `WeaselLM` 快捷方式并启动。之后从桌面快捷方式打开即可。

> 为什么不能直接双击 `WeaselLM.vbs`？如果文件夹放在网络盘（如 `Y:`）上，Windows 会把
> `.vbs` 当成「来自网络位置」的脚本并弹出 *Open File - Security Warning*。
> 拷到本地磁盘后就不会再提示，启动也更快。

也可以直接双击 `launch.bat`（会保留一个控制台窗口，便于看到报错）。
日志与崩溃记录位于 `~/.weasellm/logs/`。

## 命令行用法

```bash
weasellm build llama --out ./my_export --zip   # 导出 Llama 预设
weasellm build yoco --out ./yoco_export        # 导出 YOCO 预设
pytest -v                                      # 运行测试
```

---

# WeaselLM (English)

**WeaselLM** is a native desktop CAD tool and zero-runtime PyTorch compiler for LLM architecture ablation and prototyping.
Built on Python + DearPyGui with no browser/WebView; architectures you draw can be exported as plain PyTorch code, trained directly, and compared against a baseline in the built-in wind tunnel.

## Features

- **4-level Houdini-style dive-inside canvas**
  - **L0 overview**: single-tower view with Llama / Looped / MoE / YOCO presets, MTP and MoD toggles
  - **L1 block topology**: `RMSNorm → Attention → Add → FFN/MoE → Add`, with real per-layer splitting via "Make Unique"
  - **L2 module internals**: GQA / RoPE / QK-Norm / value residual / logit soft-capping, SwiGLU ratio, MoE shared experts
  - **L3 tensor graph**: atomic primitives plus `TensorWrangle` for custom operators
- **Zero-runtime export**: `model.py`, `config.json`, `train_example.py` and `wind_tunnel/bench.py` with no WeaselLM dependency
- **Built-in wind tunnel**: analytically matched Llama baseline, multi-seed training with live loss curves
- **Beginner / Hardcore modes** and a 20-step progressive tutorial

## Quick start

```bash
uv run weasellm ui
# or
pip install -e ".[ui,torch,dev]" && weasellm ui
```

CUDA acceleration for the wind tunnel:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Portable build: copy the whole folder to a local disk and run `install_local.bat` once — it copies
the app to `%LOCALAPPDATA%\WeaselLM`, creates a desktop shortcut and starts it.

> Running `WeaselLM.vbs` straight from a network drive (`Y:`) triggers the Windows
> *Open File - Security Warning*, because scripts on network locations are treated as untrusted.
> Copying to a local disk avoids the prompt and starts faster.

## License

MIT
