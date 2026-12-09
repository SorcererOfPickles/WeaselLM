"""10-round mathematical correctness, causality, numerical stability, and mixed-precision audit."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.presets import (
    build_huginn_preset,
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_preset,
    build_yoco_preset,
)

PRESET_BUILDERS = {
    "llama": build_llama_preset,
    "looped": build_looped_preset,
    "moe": build_moe_preset,
    "yoco": build_yoco_preset,
    "photon": build_photon_preset,
    "huginn": build_huginn_preset,
}


def _compile_blueprint(bp: Any, tmp_path: Path, name: str = "audit_model"):
    dag = analyze_dag(bp)
    assert not [d for d in dag.diagnostics if d.severity == "error"], dag.diagnostics
    art = generate_pytorch(bp, dag)
    p = tmp_path / f"{name}.py"
    p.write_text(art.model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, art


# ---------------------------------------------------------------------------
# Round 1 — Strict Causality Sweep
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", list(PRESET_BUILDERS.keys()))
def test_r1_preset_strict_causality(preset_name: str, tmp_path: Path) -> None:
    torch.manual_seed(42)
    bp = build_proxy_blueprint(PRESET_BUILDERS[preset_name]())
    mod, _ = _compile_blueprint(bp, tmp_path, f"r1_{preset_name}")
    model = mod.WeaselLMModel()
    model.eval()

    vocab = bp.global_config.vocab_size
    x1 = torch.randint(0, vocab, (2, 16))
    x2 = x1.clone()
    x2[:, -1] = (x2[:, -1] + 1) % vocab

    with torch.no_grad():
        logits1 = model(x1)
        logits2 = model(x2)
        if isinstance(logits1, tuple):
            logits1 = logits1[0]
        if isinstance(logits2, tuple):
            logits2 = logits2[0]

    assert torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-5), (
        f"{preset_name} violated causality: max diff = {(logits1[:, :-1] - logits2[:, :-1]).abs().max().item()}"
    )


@pytest.mark.parametrize("seq_len", [5, 16, 21])
def test_r1_attention_sliding_window_causality(seq_len: int, tmp_path: Path) -> None:
    torch.manual_seed(42)
    bp = build_proxy_blueprint(build_llama_preset())
    mod, _ = _compile_blueprint(bp, tmp_path, f"r1_sw_{seq_len}")
    attn = mod.Attention(dim=64, n_heads=4, n_kv_heads=2, mask_type="sliding_window", window_size=8)
    attn.eval()

    x1 = torch.randn(2, seq_len, 64)
    x2 = x1.clone()
    x2[:, -1] = torch.randn_like(x2[:, -1])

    with torch.no_grad():
        y1 = attn(x1)
        y2 = attn(x2)

    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-5), (
        f"sliding_window(seq_len={seq_len}) violated causality: max diff = {(y1[:, :-1] - y2[:, :-1]).abs().max().item()}"
    )


def test_r1_attention_softcap_causality(tmp_path: Path) -> None:
    torch.manual_seed(42)
    bp = build_proxy_blueprint(build_llama_preset())
    mod, _ = _compile_blueprint(bp, tmp_path, "r1_softcap")
    attn = mod.Attention(dim=64, n_heads=4, n_kv_heads=2, mask_type="causal", attn_softcap=30.0)
    attn.eval()

    x1 = torch.randn(2, 16, 64)
    x2 = x1.clone()
    x2[:, -1] = torch.randn_like(x2[:, -1])

    with torch.no_grad():
        y1 = attn(x1)
        y2 = attn(x2)

    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-5), (
        f"attn_softcap violated causality: max diff = {(y1[:, :-1] - y2[:, :-1]).abs().max().item()}"
    )


def test_r1_attention_sliding_window_softcap_causality(tmp_path: Path) -> None:
    torch.manual_seed(42)
    bp = build_proxy_blueprint(build_llama_preset())
    mod, _ = _compile_blueprint(bp, tmp_path, "r1_sw_softcap")
    attn = mod.Attention(dim=64, n_heads=4, n_kv_heads=2, mask_type="sliding_window", window_size=8, attn_softcap=30.0)
    attn.eval()

    x1 = torch.randn(2, 16, 64)
    x2 = x1.clone()
    x2[:, -1] = torch.randn_like(x2[:, -1])

    with torch.no_grad():
        y1 = attn(x1)
        y2 = attn(x2)

    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-5), (
        f"sliding_window+softcap violated causality: max diff = {(y1[:, :-1] - y2[:, :-1]).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Round 2 — MoDWrapper Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod_scope", ["block", "ffn_only"])
@pytest.mark.parametrize("value_residual", [False, True])
def test_r2_mod_wrapper_edge_cases(mod_scope: str, value_residual: bool, tmp_path: Path) -> None:
    torch.manual_seed(7)
    bp = build_proxy_blueprint(build_llama_preset())
    for n in bp.graph.nodes:
        if n.type == "TransformerBlock":
            n.params["mod_capacity"] = 0.5
            n.params["mod_scope"] = mod_scope
            n.params["value_residual"] = value_residual
    mod, _ = _compile_blueprint(bp, tmp_path, f"r2_mod_{mod_scope}_{int(value_residual)}")
    model = mod.WeaselLMModel()
    vocab = bp.global_config.vocab_size

    # train() + backward + bf16 autocast
    model.train()
    x = torch.randint(0, vocab, (2, 12))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, loss, _ = model(x, labels=x)
    assert torch.isfinite(loss)
    loss.backward()

    # eval() normal seq_len and seq_len=1, with bf16 autocast
    model.eval()
    for seq_len in (12, 1):
        xe = torch.randint(0, vocab, (2, seq_len))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(xe)
        assert out.shape == (2, seq_len, vocab)
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# Round 3 — MoE Math & Precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shared_expert,shared_gate", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("top_k", [1, 2])
def test_r3_moe_math_and_bf16_precision(shared_expert: bool, shared_gate: bool, top_k: int, tmp_path: Path) -> None:
    torch.manual_seed(11)
    bp = build_proxy_blueprint(build_llama_preset())
    mod, _ = _compile_blueprint(bp, tmp_path, f"r3_moe_{int(shared_expert)}_{int(shared_gate)}_{top_k}")
    moe = mod.MoE(
        dim=64,
        num_experts=4,
        top_k=top_k,
        mult=2.0,
        shared_expert=shared_expert,
        shared_expert_gate=shared_gate,
    )
    x = torch.randn(2, 16, 64, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, aux_loss = moe(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert torch.isfinite(aux_loss)
    (out.float().sum() + aux_loss).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Uniform routing check: zero router weights -> uniform probs (1/E) -> aux_loss == 1.0
    moe_u = mod.MoE(dim=64, num_experts=4, top_k=top_k, mult=2.0)
    with torch.no_grad():
        moe_u.router.weight.zero_()
    _, aux_u = moe_u(torch.randn(2, 16, 64))
    assert abs(aux_u.item() - 1.0) < 1e-5, f"Expected uniform aux_loss ~1.0, got {aux_u.item()}"


# ---------------------------------------------------------------------------
# Round 4 — Scan_Core Numerical Stability & Causality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_r4_scan_core_stability_and_causality(dtype: torch.dtype, tmp_path: Path) -> None:
    torch.manual_seed(13)
    bp = build_proxy_blueprint(build_llama_preset())
    mod, _ = _compile_blueprint(bp, tmp_path, f"r4_scan_{str(dtype).split('.')[-1]}")
    scan = mod.Scan_Core(mode="linear_decay", chunk_size=32, decay_min=0.1)

    u = torch.randn(2, 256, 32, dtype=dtype, requires_grad=True)
    decay = torch.randn(2, 256, 32, dtype=dtype, requires_grad=True)
    out, last = scan(u, decay)
    assert out.shape == (2, 256, 32)
    assert last.shape == (2, 1, 32)
    assert torch.isfinite(out).all(), f"Non-finite Scan_Core forward in {dtype}"
    assert torch.isfinite(last).all()

    out.float().sum().backward()
    assert u.grad is not None and torch.isfinite(u.grad).all(), f"Non-finite u.grad in {dtype}"
    assert decay.grad is not None and torch.isfinite(decay.grad).all(), f"Non-finite decay.grad in {dtype}"

    # Strict causality: perturb u[:, -1] and decay[:, -1]
    u1 = torch.randn(2, 256, 32, dtype=torch.float32)
    d1 = torch.randn(2, 256, 32, dtype=torch.float32)
    u2 = u1.clone()
    d2 = d1.clone()
    u2[:, -1] = torch.randn_like(u2[:, -1]) * 10.0
    d2[:, -1] = torch.randn_like(d2[:, -1]) * 10.0

    with torch.no_grad():
        o1, _ = scan(u1, d1)
        o2, _ = scan(u2, d2)
    assert torch.allclose(o1[:, :-1], o2[:, :-1], atol=1e-5), (
        f"Scan_Core violated causality: max diff = {(o1[:, :-1] - o2[:, :-1]).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Round 5 — SDPA_Core & L3 Tensor Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mask_type", ["causal", "sliding_window"])
def test_r5_sdpa_core_gqa_rope_bf16_causality(mask_type: str, tmp_path: Path) -> None:
    torch.manual_seed(17)
    bp = build_proxy_blueprint(build_llama_preset())
    mod, _ = _compile_blueprint(bp, tmp_path, f"r5_sdpa_{mask_type}")
    sdpa = mod.SDPA_Core(
        mask_type=mask_type,
        n_heads=4,
        n_kv_heads=2,
        rope_mode="self",
        max_seq_len=8,  # intentionally smaller than seq_len=16 to test cos_cached growth
    )
    q = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 16, 32, dtype=torch.bfloat16)
    v = torch.randn(2, 16, 32, dtype=torch.bfloat16)
    out = sdpa(q, k, v)
    assert out.shape == (2, 16, 64)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    # Strict causality check in fp32
    qf1 = torch.randn(2, 16, 64)
    kf1 = torch.randn(2, 16, 32)
    vf1 = torch.randn(2, 16, 32)
    qf2, kf2, vf2 = qf1.clone(), kf1.clone(), vf1.clone()
    qf2[:, -1] = torch.randn_like(qf2[:, -1])
    kf2[:, -1] = torch.randn_like(kf2[:, -1])
    vf2[:, -1] = torch.randn_like(vf2[:, -1])
    with torch.no_grad():
        y1 = sdpa(qf1, kf1, vf1)
        y2 = sdpa(qf2, kf2, vf2)
    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-5), (
        f"SDPA_Core({mask_type}) violated causality: max diff = {(y1[:, :-1] - y2[:, :-1]).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# Round 6 — BitLinear 1.58-bit Quantization
# ---------------------------------------------------------------------------


def test_r6_bitlinear_zero_weights_bf16_ste(tmp_path: Path) -> None:
    torch.manual_seed(19)
    bp = build_proxy_blueprint(build_llama_preset())
    mod, _ = _compile_blueprint(bp, tmp_path, "r6_bitlinear")

    # 1. All-zero weights: no div-by-zero / NaN, STE gradient still flows
    bl_zero = mod.BitLinear(32, 16, bias=False)
    with torch.no_grad():
        bl_zero.weight.zero_()
    x = torch.randn(2, 8, 32)
    y = bl_zero(x)
    assert torch.isfinite(y).all()
    assert (y == 0).all()
    y.sum().backward()
    assert bl_zero.weight.grad is not None
    assert torch.isfinite(bl_zero.weight.grad).all()
    assert bl_zero.weight.grad.abs().sum().item() > 0

    # 2. bf16 native + autocast STE gradient flow
    bl_bf16 = mod.BitLinear(32, 16, bias=False).to(torch.bfloat16)
    x_bf16 = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    y_bf16 = bl_bf16(x_bf16)
    assert y_bf16.dtype == torch.bfloat16
    assert torch.isfinite(y_bf16).all()
    y_bf16.float().sum().backward()
    assert bl_bf16.weight.grad is not None
    assert torch.isfinite(bl_bf16.weight.grad).all()
    assert bl_bf16.weight.grad.abs().sum().item() > 0


# ---------------------------------------------------------------------------
# Round 7 — MTPHeads & Loss Math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [2, 3, 4, 8])
def test_r7_mtp_heads_short_seqs_and_loss_separation(seq_len: int, tmp_path: Path) -> None:
    torch.manual_seed(23)
    bp = build_proxy_blueprint(build_llama_preset())
    for n in bp.graph.nodes:
        if n.type == "MTP":
            n.params["num_extra_heads"] = 2
            n.params["weight"] = 0.3
    mod, _ = _compile_blueprint(bp, tmp_path, f"r7_mtp_{seq_len}")
    model = mod.WeaselLMModel()
    model.train()
    vocab = bp.global_config.vocab_size

    x = torch.randint(0, vocab, (2, seq_len))
    logits, total_loss, metrics = model(x, labels=x)
    assert logits.shape == (2, seq_len, vocab)
    assert torch.isfinite(total_loss)
    assert torch.isfinite(metrics["ce_loss"])
    assert torch.isfinite(metrics["aux_loss"])

    if seq_len >= 4:
        # MTP head 0 is active when seq_len >= 4, so total_loss > ce_loss
        assert total_loss.item() > metrics["ce_loss"].item()
    else:
        # Too short for shift=2 with <= shift+1 guard; aux_loss == 0
        assert torch.allclose(total_loss, metrics["ce_loss"])

    total_loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


# ---------------------------------------------------------------------------
# Round 8 — Huginn Loop + Truncated BPTT + Pure-Functional VR
# ---------------------------------------------------------------------------


def test_r8_huginn_loop_bptt_vr_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(29)
    bp = build_proxy_blueprint(build_huginn_preset())
    for n in bp.graph.nodes:
        if n.type == "LoopContainer":
            n.params["bptt_steps"] = 2
            n.params["num_loops"] = 4
            if "inner_layers" in n.params:
                n.params["inner_layers"] = 2
        if n.type == "TransformerBlock":
            n.params["value_residual"] = True
    mod, _ = _compile_blueprint(bp, tmp_path, "r8_huginn_vr")
    model = mod.WeaselLMModel()
    model.train()
    vocab = bp.global_config.vocab_size

    x = torch.randint(0, vocab, (2, 16))
    logits, loss, _ = model(x, labels=x, num_loops=4)
    assert logits.shape == (2, 16, vocab)
    assert torch.isfinite(loss)
    loss.backward()

    # Verify gradients flow to weights
    nonzero_grads = [
        name for name, p in model.named_parameters()
        if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
    ]
    assert len(nonzero_grads) > 0, "Expected non-zero gradients in Huginn + BPTT + VR"

    # Verify pure-functional VR returns detached v_out and works under torch.utils.checkpoint
    attn = mod.Attention(dim=64, n_heads=4, n_kv_heads=2, value_residual=True)
    h_in = torch.randn(2, 12, 64, requires_grad=True)
    h1, v_anchor = attn(h_in, return_v=True)
    assert v_anchor is not None
    assert not v_anchor.requires_grad and v_anchor.grad_fn is None, "v_anchor must be detached"

    h2 = torch.utils.checkpoint.checkpoint(
        lambda t, va: attn(t, v_anchor=va),
        h1,
        v_anchor,
        use_reentrant=False,
    )
    h2.sum().backward()
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()
    assert attn.lam_v.grad is not None and torch.isfinite(attn.lam_v.grad).all()


# ---------------------------------------------------------------------------
# Round 9 — YOCO Shared-KV Cross-Attention
# ---------------------------------------------------------------------------


def test_r9_yoco_shared_kv_cross_attention_bf16_qknorm(tmp_path: Path) -> None:
    torch.manual_seed(31)
    bp = build_proxy_blueprint(build_yoco_preset())
    for n in bp.graph.nodes:
        if n.type == "TransformerBlock":
            n.params["qk_norm"] = True
    mod, _ = _compile_blueprint(bp, tmp_path, "r9_yoco")
    model = mod.WeaselLMModel()
    model.eval()
    vocab = bp.global_config.vocab_size

    # Full YOCO preset causality + bf16 autocast + qk_norm=True
    x1 = torch.randint(0, vocab, (2, 16))
    x2 = x1.clone()
    x2[:, -1] = (x2[:, -1] + 1) % vocab
    with torch.no_grad():
        l1 = model(x1)
        l2 = model(x2)
    assert torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5)

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        l_bf16 = model(x1)
    assert torch.isfinite(l_bf16).all()

    # Direct Attention cross-attention test: kv_len == seq_len, kv_len > seq_len, kv_len < seq_len
    attn = mod.Attention(dim=64, n_heads=4, n_kv_heads=2, mask_type="causal", rope_mode="self", qk_norm=True)
    attn.eval()
    for seq_len, kv_len in [(12, 12), (8, 16), (16, 8)]:
        q_in = torch.randn(2, seq_len, 64)
        kv_in1 = torch.randn(2, kv_len, 64)
        kv_in2 = kv_in1.clone()
        kv_in2[:, -1] = torch.randn_like(kv_in2[:, -1])
        with torch.no_grad():
            y1 = attn(q_in, kv=kv_in1)
            y2 = attn(q_in, kv=kv_in2)
        assert y1.shape == (2, seq_len, 64)
        assert torch.isfinite(y1).all()
        # Any query position < kv_len - 1 must not see kv[:, -1]
        safe_end = min(seq_len, kv_len - 1)
        if safe_end > 0:
            assert torch.allclose(y1[:, :safe_end], y2[:, :safe_end], atol=1e-5), (
                f"YOCO cross-attn (seq={seq_len}, kv={kv_len}) violated causality"
            )


# ---------------------------------------------------------------------------
# Round 10 — Ledger Exactness (shape_infer.py vs named_parameters())
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", list(PRESET_BUILDERS.keys()))
def test_r10_ledger_exactness_vs_actual_params(preset_name: str, tmp_path: Path) -> None:
    bp = build_proxy_blueprint(PRESET_BUILDERS[preset_name]())
    dag = analyze_dag(bp)
    ledger = infer_shapes_and_ledger(bp, dag)
    mod, _ = _compile_blueprint(bp, tmp_path, f"r10_{preset_name}")
    model = mod.WeaselLMModel()

    actual_params = sum(p.numel() for p in set(model.parameters()))
    est_params = ledger.ledger.total_params
    rel_err = abs(est_params - actual_params) / max(1, actual_params)
    assert rel_err <= 0.01, (
        f"{preset_name} ledger mismatch: est={est_params:,}, actual={actual_params:,} "
        f"(rel_err={rel_err * 100:.2f}%)"
    )









