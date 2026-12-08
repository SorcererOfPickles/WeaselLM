"""Tests for Huginn-style 3-stage recurrent pretraining (input injection, dynamic T, truncated BPTT)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.presets import build_huginn_preset


def test_huginn_preset_dynamic_t_and_bptt(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_huginn_preset())
    dag = analyze_dag(bp)
    assert not dag.diagnostics

    art = generate_pytorch(bp, dag)
    assert "torch.poisson" in art.model_py
    assert "with torch.no_grad():" in art.model_py
    assert "num_loops: int | None = None" in art.model_py

    p = tmp_path / "huginn_model.py"
    p.write_text(art.model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("huginn_model", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.WeaselLMModel()
    x = torch.randint(0, bp.global_config.vocab_size, (2, 16))
    model.train()
    _, loss, _ = model(x, labels=x, num_loops=5)
    loss.backward()
    assert torch.isfinite(loss)

    model.eval()
    with torch.no_grad():
        logits = model(x, num_loops=6)
    assert logits.shape == (2, 16, bp.global_config.vocab_size)
