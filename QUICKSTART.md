# Quick Start — 5 分钟从零到导出

目标：不碰 JSON、不改生成代码，只用界面做出一个能训练的最小 Transformer，并导出。

> 需要 Windows + Python 3.12（RC1 只在这套环境验证过）。

## 0. 安装

```bash
pip install -e ".[ui]"     # 或：uv run --extra ui weasellm ui
weasellm ui
```

第一次启动会看到 Amber Laboratory 界面：左边是画布，右边是四个可拖动高度的面板
（`[01] 模型核心参数` / `[02] 资源遥测` / `[03] 风洞实验` / `[04] 系统日志`）。

## 1. 用预设起步（最快）

`预设` 菜单 → `Llama-Style Baseline`。L0 会画出整塔；连线上有 `[B, S, D]` 形状胶囊。

## 2. 从空白工程自己搭（推荐走一遍）

1. `文件 → 新建空白模型`（会自动进入 **编图模式**）。
2. 顶部 `编辑 → 添加节点`，依次加 `TokenEmbedding`、`RMSNorm`、`Linear`。
3. 从节点右侧输出口拖到下一个节点输入口连线。
4. 双击节点进入 L1/L2 改参数（例如 `n_heads` / `n_kv_heads`、SwiGLU 倍率）。
5. 想用循环结构：加一个 `Repeat`，先点 `新建模块子图` 造一个块，再把 `Repeat` 指向它。

## 3. 看一眼成本

右侧 `[02] 资源遥测` 实时给参数量、FP16 权重体积、KV 缓存。算不准的项会显示 `≈` 或 `Unknown`，
不会假装是 0。

## 4. 可选：插入 Chunk / Unchunk（PHOTON 式压缩）

在 L0 加 `Chunk`（压缩 ×4）→ 中间放 `Repeat` → 再加 `Unchunk`（还原 ×4）。
拓扑视图会把宽度按序列比例缩放，形成沙漏。

## 5. 可选：MoD（FFN-only 稀疏）

选中 `Repeat`（或块内的 `SwiGLU`），在 `[01]` 面板把 `mod_capacity` 设成 `0.5`。
L0 会出现菱形 `MoD 50%` 与 `BYPASS` 旁路。**只跳过 FFN，Attention 始终完整执行。**

## 6. 洞：浏览 vs 物化

双击 `Attention` 节点 → `查看内部 →` 进入 L3。此时是**只读派生视图**（顶部显示可以
`转换为可编辑子图`）。只有你按下那个按钮，才会真正生成一份接管 Codegen 的自定义子图。

## 7. 导出

右上角 `导出代码`。产物：

```
weasellm_export/
  full_model/model.py          # 纯 PyTorch，无 weasellm import
  full_model/config.json
  full_model/train_example.py
  wind_tunnel/bench.py
  architecture.json
```

自检：

```bash
cd weasellm_export
python full_model/model.py --dry-run
python wind_tunnel/bench.py --dry-run
```

## 8. 真的训一个

```bash
# 3 步冒烟
python wind_tunnel/bench.py --dataset_file your_corpus.txt --steps 3
```

或者直接用 `full_model/train_example.py`，它是一份可读的训练循环。

## 9. 存档与重开

`文件 → 保存工程 (.loom)  [Ctrl+S]`：**第一次保存会弹出对话框**，让你选文件夹与文件名；之后 Ctrl+S 直接原地保存。
`文件 → 另存为 (.loom)…  [Ctrl+Shift+S]` 可随时另存一份；`文件 → 打开工程 (.loom)…  [Ctrl+O]` 重新打开。

## 卡住了怎么办

- 右侧 `[04] 系统日志` 会写明当前操作失败的原因；
- `帮助 → 新手教程` 有 20 步渐进式教程；
- 出问题请带上 `weasellm.log` 与 git SHA 提 issue。

## 已知边界（务必看一眼）

[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) 里写清了：Linux/macOS 未验证、
SwiGLU 无损物化**不支持**、训练恢复只支持模型权重（优化器状态不支持）、
`value_residual` 在非循环结构下不生效等。
