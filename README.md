# ArchLoom

**ArchLoom** 是一个面向大模型架构消融与原型验证的**独立原生桌面 CAD 工具**（Python + DearPyGui，零浏览器内核、零黑盒导出）。

核心闭环：
`DearPyGui 交互画布` → `architecture.json (v0.4.0)` → `静态编译器（多轴符号 Shape / 拆分账本 / 纯 PyTorch Codegen）` → `独立子进程校验 (--dry-run) 与缩比风洞测试 (bench.py)`

详细设计规范见 [SPEC.md](SPEC.md)。

## 快速规划

- **M0 (Vertical Slice)**: `Llama` 预设端到端打通（Codegen + `allclose` + 100 步过拟合 + 解析基线风洞对比表）
- **M1 (Full Compiler Core)**: 多轴 `DimExpr`、Body/Embed 拆分账本、DAG Fuzz 测试、ZIP/目录导出
- **M2 (DearPyGui Studio)**: 独立原生桌面画布、Undo/Redo、实时账本与 Linter 高亮、风洞实时曲线
- **M3 (Experimental Presets)**: `Chunk`/`Unchunk`、Cross-Attention、`MoE`，交付 `Looped` 与 `PHOTON` 预设
