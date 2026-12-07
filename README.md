# WeaselLM

**WeaselLM** is a native desktop CAD & zero-runtime PyTorch compiler for LLM architecture ablation and prototyping (Python + DearPyGui, zero browser/WebView).

## Key Features
- **4-Level Houdini-Style Dive-Inside Canvas**:
  - **L0**: Macro single-tower overview (Llama, Looped, MoE, YOCO, MTP, MoD)
  - **L1**: Block topology (`RMSNorm -> Attention -> Add -> FFN/MoE -> Add`) with real `Make Unique` layer splitting
  - **L2**: Module internals (`Attention` GQA/RoPE/QK-Norm/Value Residual/Soft-Cap, `SwiGLU`, `MoE` shared-expert gating)
  - **L3**: Atomic tensor algebra & `TensorWrangle` live code escape hatch
- **Zero-Runtime Export**: Exports standalone `model.py`, `config.json`, `train_example.py`, and `wind_tunnel/bench.py` with zero ArchLoom runtime dependencies.
- **Built-in Wind Tunnel**: Analytical Llama baseline matching + multi-seed loss curve plotting.
- **Beginner / Hardcore Modes** + 20-step progressive interactive tutorial.

## Quick Start

```bash
# 1. Clone & run with uv
uv run archloom ui

# Or with pip
pip install -e ".[ui,torch,dev]"
archloom ui
```

For NVIDIA CUDA acceleration in the Wind Tunnel:
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## CLI Usage

```bash
archloom build llama --out ./my_export --zip
pytest -v
```
