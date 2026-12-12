# WeaselLM Phase 5B — Public Alpha 验收报告

基准：`e9546cd`（Phase 5B 完成）。本报告记录 **RTX 4070 + V100 实机**验证结果。

## 0. 环境

| 项 | 值 |
|---|---|
| GPU 0 | NVIDIA GeForce RTX 4070 12GB（sm_89，驱动 581.80） |
| GPU 1 | Tesla V100-SXM2-16GB（sm_70） |
| Python | 3.12.14 (Windows) |
| PyTorch | **2.14.1+cu126**（`arch_list = sm_50/60/61/70/75/80/86/90`） |
| 安装位置 | `archloom-src/.venv-cuda`（独立 venv，不影响便携包里的 CPU `.deps`） |

> 选 `cu126` 而不是 `cu128`：`cu128` wheel 的架构列表不含 `sm_70`，V100 无法运行。
> 4070（sm_89）由 `sm_86` cubin 向上兼容执行。

## 1. 四个 Alpha 预设（4070 / bf16 / bs=4 / seq=256 / 5 步）

| 预设 | 参数量 | tok/s | 峰值显存 | forward+backward | dynamo 图 | graph breaks |
|---|---|---|---|---|---|---|
| `llama` | 209.0 M | 21,492 | 1490.5 MB | ✅ | 1 | 0 |
| `looped` | 43.8 M | 20,626 | 1159.7 MB | ✅ | — | — |
| `selectively_tied` | 51.7 M | 59,470 | 579.4 MB | ✅ | 1 | 0 |
| `photon_mod_loop` | 172.3 M | 11,547 | 1080.3 MB | ✅ | 1 | 0 |

- `torch.compile(backend="eager")`：三套预设前向+反向均通过。
- `torch.compile(backend="inductor")`：**环境阻塞** —— Windows 下 Triton 缓存目录
  `~/.triton` / `%TEMP%\triton_cache` 创建子目录时报 `PermissionError [WinError 5]`，
  与模型代码无关；已安装 `triton-windows 3.9.0`，需在允许该路径写入的环境复测。

## 2. V100（sm_70）验证

| 预设 | dtype | 结果 | 峰值显存 |
|---|---|---|---|
| `llama` | fp16 | forward+backward ✅ | 972 MB |
| `selectively_tied` | fp16 | forward+backward ✅ | 1024 MB |

## 3. 真实语料 Wind Tunnel（GPU）

240 篇独立文档、`--seeds 42,43`、`--max_tokens 16384`、`seq=256`、`bs=8`：

| 模型 | Val Loss | Val PPL | 峰值显存 | tok/s | 有效 Token |
|---|---|---|---|---|---|
| Proxy | 5.8593 ± 0.1282 | 351.91 | 231.5 MB | 279,881 | 16,384 |
| LlamaBaseline | 7.3637 ± 0.0510 | 1578.68 | 268.5 MB | 236,264 | 16,384 |

- 两个 seed 的 `val_hash` 完全一致（`440d9f5abd239343`）→ 验证集固定、可复现。
- Proxy 与 Baseline 使用完全相同的 `train_batches` / `val_batches`。
- **注**：单次短程结果不代表架构优劣，仅证明流水线可用。

## 4. CPU 回归测试

`pytest -q`：**113 passed, 0 failed, 0 skipped**（28.4s）。

## 5. 待解决 / 发布阻塞项

1. `inductor` 后端在 Windows 下的 Triton 缓存目录权限问题（环境级，非代码级）。
2. `MoE` Expert 级绑定、任意 `TensorWrangle` 参数绑定尚未支持。
3. UI 内尚未提供“等参数 / 等 Token / 等 FLOPs”一键对照向导（可用 `bench.py` 手动执行）。
