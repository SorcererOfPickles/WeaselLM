"""Regression tests for the modern mechanisms: MTP, Value Residual, BitNet, MoD, soft-cap, YOCO."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import torch

from archloom.compiler.codegen import generate_pytorch
from archloom.compiler.dag import analyze_dag
from archloom.compiler.proxy_scale import build_proxy_blueprint
from archloom.compiler.shape_infer import infer_shapes_and_ledger
from archloom.main import export_blueprint
from archloom.presets import build_llama_preset, build_yoco_preset


def _load(bp, tmp_path: Path, tag: str):
    dag = analyze_dag(bp)
    art = generate_pytorch(bp, dag)
    path = tmp_path / f"m_{tag}.py"
    path.write_text(art.model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"m_{tag}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mtp_adds_supervision_without_extra_params(tmp_path: Path) -> None:
    base = build_proxy_blueprint(build_llama_preset())
    with_mtp = build_proxy_blueprint(build_llama_preset())
    for n in with_mtp.graph.nodes:
        if n.type == "MTP":
            n.params["weight"] = 0.3

    p_base = infer_shapes_and_ledger(base, analyze_dag(base)).ledger.total_params
    p_mtp = infer_shapes_and_ledger(with_mtp, analyze_dag(with_mtp)).ledger.total_params
    assert p_base == p_mtp, "MTP heads are tied to the embedding and must not add parameters"

    mod = _load(with_mtp, tmp_path, "mtp")
    model = mod.ArchLoomModel()
    x = torch.randint(0, with_mtp.global_config.vocab_size, (2, 16))
    _, total_loss, metrics = model(x, labels=x)
    assert total_loss.item() > metrics["ce_loss"].item(), "MTP auxiliary term must add to total loss"
    # Inference path must stay unaffected.
    assert model(x).shape[-1] == with_mtp.global_config.vocab_size


def test_value_residual_and_softcap_render(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_llama_preset())
    for sg in bp.subgraphs.values():
        for n in sg.nodes:
            if n.type == "Attention":
                n.params["value_residual"] = True
                n.params["lambda_init"] = 0.8
                n.params["attn_softcap"] = 30.0
    art = generate_pytorch(bp, analyze_dag(bp))
    assert "self.lam_v = nn.Parameter(torch.tensor(float(lambda_init)))" in art.model_py
    assert "value_residual=True" in art.model_py
    assert "attn_softcap=30.0" in art.model_py
    assert "_VR_SLOT" in art.model_py
    assert "cap * torch.tanh(scores / cap)" in art.model_py

    mod = _load(bp, tmp_path, "vr")
    model = mod.ArchLoomModel()
    x = torch.randint(0, bp.global_config.vocab_size, (2, 16))
    logits = model(x)
    assert torch.isfinite(logits).all()


def test_bitnet_ternary_linear(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_llama_preset())
    for n in bp.graph.nodes:
        if n.type == "Linear":
            n.params["quant"] = "int158"
    art = generate_pytorch(bp, analyze_dag(bp))
    assert "self.lm_head = BitLinear(" in art.model_py
    mod = _load(bp, tmp_path, "bit")
    model = mod.ArchLoomModel()
    w = model.lm_head.weight
    assert w.dtype == torch.float32
    x = torch.randint(0, bp.global_config.vocab_size, (2, 8))
    assert model(x).shape[-1] == bp.global_config.vocab_size


def test_mod_capacity_wraps_repeat(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_llama_preset())
    for n in bp.graph.nodes:
        if n.type == "Repeat":
            n.params["mod_capacity"] = 0.5
    art = generate_pytorch(bp, analyze_dag(bp))
    assert "MoDWrapper(" in art.model_py
    mod = _load(bp, tmp_path, "mod")
    model = mod.ArchLoomModel()
    x = torch.randint(0, bp.global_config.vocab_size, (2, 16))
    assert model(x).shape[-1] == bp.global_config.vocab_size


def test_yoco_exports_and_runs(tmp_path: Path) -> None:
    bp = build_yoco_preset()
    assert "yoco_cross" in bp.subgraphs
    out = tmp_path / "yoco"
    export_blueprint(bp, out)
    proc = subprocess.run(
        [sys.executable, str(out / "full_model" / "model.py"), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DRY-RUN OK" in proc.stdout
    code = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "kv=v_lower_layers_out" in code or "kv=" in code
