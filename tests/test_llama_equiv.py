"""Numerical equivalence (torch.allclose) and 100-step overfit calibration tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from archloom.compiler.codegen import generate_pytorch
from archloom.compiler.dag import analyze_dag
from archloom.compiler.proxy_scale import build_proxy_blueprint
from archloom.presets import build_llama_preset
from archloom.ui.state import AppState


def _load_generated_module(model_py: str, tmp_path: Path):
    mod_path = tmp_path / "gen_model.py"
    mod_path.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("gen_model", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_llama_numerical_equivalence_and_overfit(tmp_path: Path) -> None:
    bp = build_llama_preset()
    proxy_bp = build_proxy_blueprint(bp)
    dag = analyze_dag(proxy_bp)
    art = generate_pytorch(proxy_bp, dag)

    mod = _load_generated_module(art.model_py, tmp_path)
    torch.manual_seed(42)
    gen_model = mod.ArchLoomModel()
    gen_model.eval()

    # Hand-written reference forward using the same building blocks
    x = torch.randint(0, proxy_bp.global_config.vocab_size, (2, 16))
    with torch.no_grad():
        logits_gen = gen_model(x)
        h = gen_model.embed(x)
        for blk in gen_model.layers:
            h = h + blk.attn(blk.norm1(h))
            h = h + blk.ffn(blk.norm2(h))
        logits_ref = gen_model.lm_head(gen_model.final_norm(h))

    assert torch.allclose(logits_gen, logits_ref, atol=1e-5, rtol=1e-4)

    # 100-step single-batch overfitting test
    gen_model.train()
    opt = torch.optim.AdamW(gen_model.parameters(), lr=3e-3)
    losses: list[float] = []
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        _, loss, _ = gen_model(x, labels=x)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.25


def test_ui_state_undo_redo_and_add_node() -> None:
    state = AppState()
    n_before = len(state.blueprint.graph.nodes)
    state.add_node("RMSNorm")
    assert len(state.blueprint.graph.nodes) == n_before + 1
    assert state.undo()
    assert len(state.blueprint.graph.nodes) == n_before
    assert state.redo()
    assert len(state.blueprint.graph.nodes) == n_before + 1
