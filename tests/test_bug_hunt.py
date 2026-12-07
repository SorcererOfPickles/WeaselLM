"""Regression tests for the bug-hunt pass: ledger accounting, causal cross-attention,
value residual on chunked sequences, multi-input MoD, MoE top-k clamping, and the
UI attention-mode / layer-click navigation fixes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_preset,
    build_yoco_preset,
)
from weasellm.schema import ProxyScaleConfig
from weasellm.ui.state import AppState

PRESETS = {
    "llama": build_llama_preset,
    "looped": build_looped_preset,
    "moe": build_moe_preset,
    "photon": build_photon_preset,
    "yoco": build_yoco_preset,
}


def _shrink(bp, layers: int = 2):
    """Downscale a preset to a CPU-friendly toy size (topology is preserved)."""
    gc = bp.global_config
    gc.vocab_size = 257
    gc.d_model = 64
    gc.n_heads = 4
    gc.n_kv_heads = 2
    gc.n_layers = layers
    gc.max_seq_len = 64
    gc.proxy_scale = ProxyScaleConfig(
        vocab_size=257, d_model=64, n_heads=4, n_kv_heads=2, layer_ratio=1.0
    )
    for n in bp.graph.nodes:
        if n.type == "Repeat":
            n.params["times"] = layers
    return bp


def _build(bp):
    resolved = resolve_blueprint(bp, proxy=False).blueprint
    dag = analyze_dag(resolved)
    return resolved, dag, generate_pytorch(resolved, dag)


def _load(model_py: str, tmp_path: Path, name: str):
    path = tmp_path / f"{name}.py"
    path.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_chunk_unchunk_parameters_counted_in_ledger(tmp_path: Path) -> None:
    """Photon's Chunk/Unchunk projections must appear in the ledger (they are real weights)."""
    bp = _shrink(build_photon_preset())
    resolved, dag, art = _build(bp)
    inf = infer_shapes_and_ledger(resolved, dag)
    mod = _load(art.model_py, tmp_path, "photon_ledger")
    with torch.device("meta"):
        model = mod.WeaselLMModel()
    real = sum(p.numel() for p in model.parameters())
    assert inf.ledger.total_params == real
    # concat_proj: (k * d) -> d ; linear_split: d -> (k * d)
    d_model, k = bp.global_config.d_model, 4
    assert inf.ledger.body_params >= 2 * k * d_model * d_model


def test_yoco_cross_attention_stays_causal(tmp_path: Path) -> None:
    """Upper-half cross-attention must not read KV from future positions."""
    bp = _shrink(build_yoco_preset())
    resolved, _, art = _build(bp)
    mod = _load(art.model_py, tmp_path, "yoco_causal")
    torch.manual_seed(0)
    model = mod.WeaselLMModel().eval()
    x = torch.randint(0, resolved.global_config.vocab_size, (2, 16))
    with torch.no_grad():
        out = model(x)
        x2 = x.clone()
        x2[:, -1] = (x2[:, -1] + 1) % resolved.global_config.vocab_size
        out2 = model(x2)
    # Positions before the edited token must be bit-identical.
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)


def test_value_residual_works_with_chunked_cross_attention(tmp_path: Path) -> None:
    """A root-level cross-attention over S must not clobber the S/k self-attention V slot."""
    bp = _shrink(build_photon_preset())
    for sg in bp.subgraphs.values():
        for n in sg.nodes:
            if n.type == "Attention":
                n.params["value_residual"] = True
                n.params["lambda_init"] = 0.8
    for n in bp.graph.nodes:
        if n.type == "Attention":
            n.params["value_residual"] = True
            n.params["lambda_init"] = 0.8
    resolved, _, art = _build(bp)
    mod = _load(art.model_py, tmp_path, "photon_vr")
    torch.manual_seed(0)
    model = mod.WeaselLMModel()
    x = torch.randint(0, resolved.global_config.vocab_size, (2, 16))
    logits, loss, _ = model(x, labels=x)
    loss.backward()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)


def test_mod_capacity_accepts_multi_input_repeat(tmp_path: Path) -> None:
    """MoD wrapping the two-input YOCO cross block must forward the KV argument."""
    bp = _shrink(build_yoco_preset())
    for n in bp.graph.nodes:
        if n.type == "Repeat":
            n.params["mod_capacity"] = 0.5
    resolved, _, art = _build(bp)
    mod = _load(art.model_py, tmp_path, "yoco_mod")
    torch.manual_seed(0)
    model = mod.WeaselLMModel()
    x = torch.randint(0, resolved.global_config.vocab_size, (2, 16))
    logits, loss, _ = model(x, labels=x)
    loss.backward()
    assert torch.isfinite(logits).all()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_mod_capacity_is_batch_independent(tmp_path: Path) -> None:
    """MoD capacity routing is per-sequence: a batch item must not change its neighbours."""
    bp = _shrink(build_llama_preset())
    for n in bp.graph.nodes:
        if n.type == "Repeat":
            n.params["mod_capacity"] = 0.5
    resolved, _, art = _build(bp)
    mod = _load(art.model_py, tmp_path, "llama_mod")
    torch.manual_seed(0)
    model = mod.WeaselLMModel().eval()
    x = torch.randint(0, resolved.global_config.vocab_size, (2, 16))
    with torch.no_grad():
        batched = model(x)
        single = model(x[:1])
    assert torch.allclose(batched[0], single[0], atol=1e-6)


def test_moe_topk_clamped_to_num_experts(tmp_path: Path) -> None:
    """Reducing num_experts after raising top_k must not blow up topk or the ledger."""
    bp = _shrink(build_moe_preset(), layers=1)
    for sg in bp.subgraphs.values():
        for n in sg.nodes:
            if n.type == "MoE":
                n.params["num_experts"] = 2
                n.params["top_k"] = 8
    resolved, dag, art = _build(bp)
    inf = infer_shapes_and_ledger(resolved, dag)
    mod = _load(art.model_py, tmp_path, "moe_clamp")
    torch.manual_seed(0)
    model = mod.WeaselLMModel()
    x = torch.randint(0, resolved.global_config.vocab_size, (2, 8))
    logits, loss, _ = model(x, labels=x)
    assert torch.isfinite(loss) and torch.isfinite(logits).all()

    clamped = _shrink(build_moe_preset(), layers=1)
    for sg in clamped.subgraphs.values():
        for n in sg.nodes:
            if n.type == "MoE":
                n.params["num_experts"] = 2
                n.params["top_k"] = 2
    res2, dag2, _ = _build(clamped)
    inf2 = infer_shapes_and_ledger(res2, dag2)
    assert inf.ledger.active_body_params == inf2.ledger.active_body_params


def test_attention_mode_switch_rewires_ports(tmp_path: Path) -> None:
    """Switching L2 attention to cross mode must add q/kv edges instead of dangling x."""
    state = AppState()
    _shrink(state.blueprint)
    state.dive_into("L1", "llama_block")
    state.dive_into("L2", "attn")
    state.set_attention_mode("attn", "cross")
    targets = {e.target for e in state.blueprint.subgraphs["llama_block"].edges}
    assert "attn:q" in targets and "attn:kv" in targets
    assert "attn:x" not in targets

    resolved, _, art = _build(state.blueprint)
    mod = _load(art.model_py, tmp_path, "llama_cross")
    model = mod.WeaselLMModel()
    x = torch.randint(0, resolved.global_config.vocab_size, (2, 16))
    assert torch.isfinite(model(x, labels=x)[1])

    state.set_attention_mode("attn", "self")
    targets = {e.target for e in state.blueprint.subgraphs["llama_block"].edges}
    assert "attn:x" in targets and "attn:kv" not in targets and "attn:q" not in targets


def test_layer_click_maps_to_correct_repeat_block() -> None:
    """YOCO layers 1-8 open the self bubble, 9-16 open the shared-KV cross block."""
    state = AppState()
    state.load_preset("yoco")
    assert state.subgraph_for_layer(1) == "llama_block"
    assert state.subgraph_for_layer(8) == "llama_block"
    assert state.subgraph_for_layer(9) == "yoco_cross"
    assert state.subgraph_for_layer(16) == "yoco_cross"

    state.load_preset("llama")
    assert state.subgraph_for_layer(1) == "llama_block"
    assert state.subgraph_for_layer(16) == "llama_block"


def test_unconnected_node_is_lint_error_and_blocks_export(tmp_path: Path) -> None:
    """A node dropped on the canvas without wiring must fail loudly, not with a KeyError."""
    state = AppState()
    state.dive_into("L1", "llama_block")
    state.add_node("RMSNorm")
    assert any(d.level == "error" for d in state.dag_full.diagnostics)
    with pytest.raises(ValueError):
        export_blueprint(state.blueprint, tmp_path / "bad_bundle")
    assert not (tmp_path / "bad_bundle" / "full_model" / "model.py").exists()


def test_blank_model_export_refuses_unconnected_output(tmp_path: Path) -> None:
    state = AppState()
    state.reset_blank()
    assert any(d.level == "error" for d in state.dag_full.diagnostics)
    with pytest.raises(ValueError):
        export_blueprint(state.blueprint, tmp_path / "blank_bundle")


def test_every_preset_trains_three_real_steps(tmp_path: Path) -> None:
    """End-to-end: tiny export of every preset must survive 3 forward+backward steps."""
    for name, build in PRESETS.items():
        resolved, _, art = _build(_shrink(build()))
        mod = _load(art.model_py, tmp_path, f"train_{name}")
        torch.manual_seed(0)
        model = mod.WeaselLMModel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randint(0, resolved.global_config.vocab_size, (2, 16))
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            logits, loss, _ = model(x, labels=x)
            assert torch.isfinite(loss), name
            loss.backward()
            opt.step()
        assert torch.isfinite(logits).all(), name
