"""Regression tests for the 9-point 2026-12-09 PHOTON + MoD patch."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.presets import build_llama_preset, build_photon_preset


def _load_mod(bp, tmp_path: Path, name: str):
    res = resolve_blueprint(bp).blueprint
    art = generate_pytorch(res, analyze_dag(res))
    p = tmp_path / f"{name}.py"
    p.write_text(art.model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mod_ffn_only_residual_inner_false_and_causal_eval(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_llama_preset())
    for n in bp.graph.nodes:
        if n.type == "Repeat":
            n.params["mod_capacity"] = 0.5
            n.params["mod_scope"] = "ffn_only"
    mod = _load_mod(bp, tmp_path, "mod_ffn")
    model = mod.WeaselLMModel()
    x1 = torch.randint(0, bp.global_config.vocab_size, (1, 16))
    x2 = x1.clone()
    x2[0, -1] = (x2[0, -1] + 1) % bp.global_config.vocab_size

    # Train step updates ema_threshold
    model.train()
    _, loss, _ = model(x1, labels=x1)
    loss.backward()
    assert torch.isfinite(loss)

    # Eval mode must be strictly causal and support seq_len=1
    model.eval()
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
        assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-5, rtol=1e-5)
        y_single = model(x1[:, :1])
        assert y_single.shape == (1, 1, bp.global_config.vocab_size)


def test_photon_context_converter_causal_and_rmsnorm_bf16(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_photon_preset())
    mod = _load_mod(bp, tmp_path, "photon_v2")
    model = mod.WeaselLMModel()

    # RMSNorm must preserve bf16 activation dtype with fp32 weights
    norm = mod.RMSNorm(32)
    xb = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    assert norm(xb).dtype == torch.bfloat16

    # Sliding-window attention O(T*W) path on seq_len > window_size
    attn = mod.Attention(32, 4, 2, mask_type="sliding_window", window_size=8)
    assert attn(torch.randn(1, 20, 32)).shape == (1, 20, 32)

    # PHOTON causal no-leakage + bounded _unit_rms aux loss
    x1 = torch.randint(0, bp.global_config.vocab_size, (1, 32))
    x2 = x1.clone()
    x2[0, -1] = (x2[0, -1] + 1) % bp.global_config.vocab_size
    model.train()
    _, loss, info = model(x1, labels=x1)
    loss.backward()
    assert torch.isfinite(loss) and info["aux_loss"].item() < 1.0

    model.eval()
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
        assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-5, rtol=1e-5)
