# README screenshots

Real DearPyGui studio captures from
[`scripts/capture_readme_screenshots.py`](../../scripts/capture_readme_screenshots.py) at
`WEASELLM_VIEWPORT=1680x1000` (the PNGs are the 1664×961 client area), Amber Laboratory theme.
Each state is captured twice, once with the UI in 简体中文 and once in English; the base file
names are identical.

- [`zh/`](zh/) is embedded by the Chinese [README.md](../../README.md).
- [`en/`](en/) is embedded by the English [README.en.md](../../README.en.md).

The captures use the real `build_ui` studio, its own widget callbacks (preset menu, Auto Layout,
File→Open, the Wind Tunnel button, New/Open Project) and a real `dpg.output_frame_buffer` grab;
the sample project and exports are created under the git-ignored `build/readme_screenshots/`.
A few labels (node port names, parts of the project panel) remain bilingual in the English UI
of the current build; the English images are the real English-mode screen, not retouched.

| File | 中文界面 | English UI |
|---|---|---|
| `01_l0_overview.png` | L0 模型总览：Llama 预设的标准 16 层堆叠，连线带 `[B,S,D]` 张量形状 | L0 overview: the Llama preset's standard 16-layer stack with `[B,S,D]` shape capsules |
| `02_block_editor.png` | L1 块编辑器：`RMSNorm → Attention → Add → FFN → Add` 节点画布与资源账本 | L1 block editor: the `RMSNorm → Attention → Add → FFN → Add` node canvas and resource ledger |
| `03_attention_l3.png` | L3 算子图：Attention 的只读派生视图（`转换为可编辑子图` 是明确动作） | L3 operator graph: the read-only derived Attention view ("Convert to editable subgraph" is deliberate) |
| `04_wind_tunnel.png` | 风洞：一次完成的合成数据实验（Llama 代理，CPU / fp32，1024 tokens，1 seed），含 PPL、FLOPs 与基线 | Wind Tunnel: a completed synthetic run (Llama proxy, CPU / fp32, 1024 tokens, 1 seed) with PPL, FLOPs and the baseline |
| `05_project_manager.png` | 工程管理器：同一工程的四个模型（Llama、PHOTON MoD（FFN 选择性共享）、Looped、Selectively Tied） | Project manager: four models in one project (Llama, PHOTON MoD (selective FFN sharing), Looped, Selectively Tied) |
| `06_file_browser.png` | 内置文件浏览器：`文件 → 打开工程` 显示 `models/` 下的 `.loom` 文件 | Built-in file browser: File → Open Project showing the `.loom` files under `models/` |
| `07_auto_layout_photon.png` | PHOTON MoD（FFN 选择性共享）按下 `G` 后的语义 U 形布局：encoder / bottleneck / decoder / head 四泳道 | PHOTON MoD (selective FFN sharing) after pressing `G`: the semantic U-shaped layout with encoder / bottleneck / decoder / head lanes |

Regenerate both sets from the repository root:

```bash
python scripts/capture_readme_screenshots.py --lang zh
python scripts/capture_readme_screenshots.py --lang en
```

Each run writes a `capture_report.json` (SHA-256, byte size, pixel dimensions, checked language
labels, layout strategy/lanes, Wind-Tunnel status) to
`build/readme_screenshots/<lang>/capture_report.json` and refuses a missing, tiny or flat-colour
image.
