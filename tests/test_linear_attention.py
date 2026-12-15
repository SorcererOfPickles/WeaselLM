"""Causal linear attention: algorithm, chunked-scan memory, gradients, dtypes, export.

The mechanism is ``Attention.mechanism='linear'`` (and the L3 ``SDPA_Core``): causal
linear attention with the ELU+1 feature map, evaluated as a chunked scan.  The tests
below compare it against an independent naive reference (explicit prefix sums, no
chunking), prove causality and prefix consistency, check the GQA path, measure that the
largest allocation grows linearly with ``S`` while no ``S x S`` tensor is ever created,
cover fp32/bf16/fp16 on CPU, and verify that the normal export and the Wind-Tunnel proxy
use the identical kernel.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.presets.llama import build_llama_preset
from weasellm.registry.capabilities import (
    LINEAR_ATTN_CHUNK,
    NOT_IMPLEMENTED,
    SUPPORTED,
    accepted_values,
    combination_errors,
    experimental_values,
    selectable_values,
    status_of,
)
from weasellm.registry.nodes import NODE_REGISTRY, ResourceContext
from weasellm.ui.state import AppState

REPO_ROOT = Path(__file__).resolve().parents[1]
PARAM_TOL = 1e-5
GRAD_TOL = 1e-4


# ---------------------------------------------------------------------------
# Helpers: generated module + independent naive reference
# ---------------------------------------------------------------------------
def _set_mechanism(blueprint, mechanism: str):
    for node in blueprint.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params["mechanism"] = mechanism
            node.params["mask_type"] = "causal"
    return blueprint


def _small_linear_blueprint():
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers, gc.max_seq_len = 1, 64
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = 64, 32, 4, 2
    ps.layer_ratio = 0.25
    return _set_mechanism(bp, "linear")


def _generate(blueprint):
    resolved = resolve_blueprint(blueprint, proxy=False).blueprint
    dag = analyze_dag(resolved)
    return generate_pytorch(resolved, dag)


def _ns_from_source(source: str, tag: str = "linear_attn") -> dict:
    ns: dict = {"__name__": f"generated_{tag}"}
    exec(compile(source, f"<{tag}>", "exec"), ns)
    return ns


def _linear_ns() -> dict:
    return _ns_from_source(_generate(_small_linear_blueprint()).model_py)


def _naive_causal_linear_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, eps: float = 1e-6
) -> torch.Tensor:
    """Independent reference: explicit per-token prefix sums, no chunking, no mask.

    ``num_i = phi(q_i) @ sum_{j<=i} phi(k_j)^T v_j`` and
    ``den_i = phi(q_i) . sum_{j<=i} phi(k_j)``, accumulated one token at a time.
    """
    phi_q = F.elu(q) + 1.0
    phi_k = F.elu(k) + 1.0
    bsz, n_heads, seq_len, _head_dim = q.shape
    value_dim = v.shape[-1]
    num_acc = q.new_zeros(bsz, n_heads, q.shape[-1], value_dim)
    den_acc = q.new_zeros(bsz, n_heads, q.shape[-1])
    outs: list[torch.Tensor] = []
    for i in range(seq_len):
        k_i = phi_k[:, :, i]
        v_i = v[:, :, i]
        num_acc = num_acc + k_i.unsqueeze(-1) * v_i.unsqueeze(-2)
        den_acc = den_acc + k_i
        q_i = phi_q[:, :, i]
        num = torch.matmul(q_i.unsqueeze(-2), num_acc).squeeze(-2)
        den = (q_i * den_acc).sum(dim=-1)
        outs.append(num / (den.unsqueeze(-1) + eps))
    return torch.stack(outs, dim=2)


def _rand(shape, dtype=torch.float32, requires_grad=False, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=dtype, requires_grad=requires_grad)


# ---------------------------------------------------------------------------
# 1. The kernel: outputs and gradients vs the naive reference
# ---------------------------------------------------------------------------
def test_chunk_constant_is_shared_between_registry_and_codegen() -> None:
    assert LINEAR_ATTN_CHUNK == 64
    source = _generate(_small_linear_blueprint()).model_py
    assert f"_LINEAR_ATTN_CHUNK = {LINEAR_ATTN_CHUNK}" in source


def test_outputs_and_gradients_match_naive_reference_fp32() -> None:
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    q = _rand((2, 3, 64, 16), requires_grad=True, seed=1)
    k = _rand((2, 3, 64, 16), requires_grad=True, seed=2)
    v = _rand((2, 3, 64, 16), requires_grad=True, seed=3)

    out = helper(q, k, v)
    ref = _naive_causal_linear_attention(q, k, v)
    output_err = float((out - ref).abs().max().item())
    assert output_err <= PARAM_TOL, f"output max abs error {output_err:.3e} > {PARAM_TOL:.0e}"

    # Same scalar objective through both graphs, then compare all three gradients.
    w = _rand((2, 3, 64, 16), seed=4)
    (out * w).sum().backward()
    grads = {name: t.grad.detach().clone() for name, t in (("q", q), ("k", k), ("v", v))}
    for t in (q, k, v):
        t.grad = None
    (ref * w).sum().backward()
    grad_err = max(
        float((grads[name] - t.grad).abs().max().item())
        for name, t in (("q", q), ("k", k), ("v", v))
    )
    assert grad_err <= GRAD_TOL, f"grad max abs error {grad_err:.3e} > {GRAD_TOL:.0e}"


def test_non_divisible_sequence_length_matches_naive_reference() -> None:
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    q = _rand((2, 2, 17, 8), seed=5)
    k = _rand((2, 2, 17, 8), seed=6)
    v = _rand((2, 2, 17, 8), seed=7)
    out = helper(q, k, v, 8)  # C=8 does not divide S=17
    ref = _naive_causal_linear_attention(q, k, v)
    err = float((out - ref).abs().max().item())
    assert err <= PARAM_TOL, err
    # One short final block must not be dropped or padded into the output.
    assert tuple(out.shape) == (2, 2, 17, 8)


def test_sequence_shorter_than_chunk_still_matches_reference() -> None:
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    for seq_len in (1, 2, 3, 7, 63, 64, 65):
        q = _rand((1, 1, seq_len, 4), seed=seq_len)
        k = _rand((1, 1, seq_len, 4), seed=seq_len + 100)
        v = _rand((1, 1, seq_len, 4), seed=seq_len + 200)
        out = helper(q, k, v, 8)
        ref = _naive_causal_linear_attention(q, k, v)
        err = float((out - ref).abs().max().item())
        assert err <= PARAM_TOL, (seq_len, err)


# ---------------------------------------------------------------------------
# 2. Causality: future-token perturbation and prefix consistency
# ---------------------------------------------------------------------------
def test_future_token_perturbation_leaves_earlier_outputs_unchanged() -> None:
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    q = _rand((1, 1, 40, 8), seed=10)
    k = _rand((1, 1, 40, 8), seed=11)
    v = _rand((1, 1, 40, 8), seed=12)
    perturbed_v = v.clone()
    perturbed_v[:, :, 20] += 7.0  # a *future* token relative to positions 0..19

    out = helper(q, k, v, 8)
    out_perturbed = helper(q, k, perturbed_v, 8)
    diff = float((out[:, :, :20] - out_perturbed[:, :, :20]).abs().max().item())
    assert diff == 0.0, f"future tokens leaked into the past: max diff {diff:.3e}"
    # The perturbed position itself *does* change (the test is not vacuous).
    assert float((out[:, :, 20] - out_perturbed[:, :, 20]).abs().max().item()) > 0.0


def test_prefix_consistency_full_vs_prefix_run() -> None:
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    q = _rand((1, 2, 64, 8), seed=20)
    k = _rand((1, 2, 64, 8), seed=21)
    v = _rand((1, 2, 64, 8), seed=22)
    full = helper(q, k, v, 8)
    prefix = helper(q[:, :, :39], k[:, :, :39], v[:, :, :39], 8)
    err = float((full[:, :, :39] - prefix).abs().max().item())
    assert err <= PARAM_TOL, f"prefix differs from the full run: {err:.3e}"


# ---------------------------------------------------------------------------
# 3. GQA (kv heads < q heads) through the exported Attention module
# ---------------------------------------------------------------------------
def test_gqa_attention_matches_the_expanded_kv_reference() -> None:
    ns = _linear_ns()
    attn = ns["Attention"](
        dim=32, n_heads=4, n_kv_heads=2, mechanism="linear", rope_mode="none", mask_type="causal"
    )
    attn.eval()
    x = _rand((2, 16, 32), seed=30)
    with torch.no_grad():
        out = attn(x)

    bsz, seq_len, _ = x.shape
    head_dim = 8
    q = attn.q_proj(x).view(bsz, seq_len, 4, head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(bsz, seq_len, 2, head_dim).transpose(1, 2)
    v = attn.v_proj(x).view(bsz, seq_len, 2, head_dim).transpose(1, 2)
    k_exp = k.repeat_interleave(2, dim=1)
    v_exp = v.repeat_interleave(2, dim=1)
    ref = _naive_causal_linear_attention(q, k_exp, v_exp)
    ref = ref.transpose(1, 2).contiguous().view(bsz, seq_len, 32)
    ref = attn.o_proj(ref)
    err = float((out - ref).abs().max().item())
    assert err <= PARAM_TOL, err


# ---------------------------------------------------------------------------
# 4. Memory: linear growth and *no* S x S tensor
# ---------------------------------------------------------------------------
class _AllocationRecorder(TorchDispatchMode):
    """Records every ATen output shape and the live bytes at each op boundary."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, ...]] = []
        self.max_live_bytes = 0
        self.peak_numel = 0

    @staticmethod
    def _collect(obj, acc: dict[int, int]) -> None:
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            acc[storage.data_ptr()] = storage.nbytes()
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _AllocationRecorder._collect(item, acc)
        elif isinstance(obj, dict):
            for item in obj.values():
                _AllocationRecorder._collect(item, acc)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        acc: dict[int, int] = {}
        self._collect(args, acc)
        self._collect(kwargs or {}, acc)
        self._collect(out, acc)
        self.max_live_bytes = max(self.max_live_bytes, sum(acc.values()))

        def visit(obj) -> None:
            if isinstance(obj, torch.Tensor):
                self.shapes.append(tuple(obj.shape))
                self.peak_numel = max(self.peak_numel, int(obj.numel()))
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    visit(item)

        visit(out)
        return out


def test_memory_grows_linearly_and_no_s_squared_tensor_is_allocated() -> None:
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    measurements: dict[int, tuple[int, int]] = {}
    for seq_len in (128, 256, 512):
        q = _rand((1, 2, seq_len, 32), seed=seq_len)
        k = _rand((1, 2, seq_len, 32), seed=seq_len + 1)
        v = _rand((1, 2, seq_len, 32), seed=seq_len + 2)
        recorder = _AllocationRecorder()
        with recorder:
            out = helper(q, k, v)
        assert tuple(out.shape) == (1, 2, seq_len, 32)
        # Never an S x S (or larger) score matrix, for any S above one block.
        s_squared = [
            shape for shape in recorder.shapes if len(shape) >= 2 and shape[-1] == seq_len and shape[-2] == seq_len
        ]
        assert not s_squared, f"S x S tensor allocated: {s_squared[:4]}"
        measurements[seq_len] = (recorder.peak_numel, recorder.max_live_bytes)

    small_numel, small_live = measurements[128]
    mid_numel, mid_live = measurements[256]
    big_numel, big_live = measurements[512]
    # The largest single allocation is the output: exactly linear in S.
    assert mid_numel == 2 * small_numel
    assert big_numel == 2 * mid_numel
    # Peak live bytes also grow ~linearly (bounded by 3x for a 4x sequence increase).
    assert big_live <= 3 * small_live, (small_live, mid_live, big_live)
    assert big_live >= 1.5 * small_live, (small_live, mid_live, big_live)


# ---------------------------------------------------------------------------
# 5. Dtype coverage (CPU): fp32, bf16, fp16 forward + backward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(torch.float32, PARAM_TOL), (torch.bfloat16, 2e-2), (torch.float16, 5e-3)],
    ids=["fp32", "bf16", "fp16"],
)
def test_dtype_forward_backward_and_fp32_agreement(dtype: torch.dtype, tol: float) -> None:
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    q = _rand((2, 2, 48, 16), seed=40).to(dtype).requires_grad_()
    k = _rand((2, 2, 48, 16), seed=41).to(dtype).requires_grad_()
    v = _rand((2, 2, 48, 16), seed=42).to(dtype).requires_grad_()
    out = helper(q, k, v, 16)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    out.pow(2).mean().backward()
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        assert tensor.grad is not None, name
        assert tensor.grad.dtype == dtype, (name, tensor.grad.dtype)
        assert torch.isfinite(tensor.grad).all(), name

    ref = _naive_causal_linear_attention(
        q.detach().float(), k.detach().float(), v.detach().float()
    )
    err = float((out.detach().float() - ref).abs().max().item())
    assert err <= tol, (dtype, err)


def test_fp16_autocast_does_not_overflow_the_fp32_scan() -> None:
    """Autocast must not turn the fp32 scan's matmuls back into fp16.

    Reviewer scenario: Q=K=0, V=1, seq_len=1153 (> 1024), head dim 64.  Every
    phi(k)=1, so the normaliser reaches 1153 at the last token and an fp16 matmul
    overflows from position 1024 on.  The kernel disables autocast for the scan, so
    the output stays finite and matches the fp32 result even while autocast is active.
    """
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    q = torch.zeros(1, 1, 1153, 64)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)

    expected = helper(q, k, v)
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        out = helper(q, k, v)

    assert out.dtype == torch.float32
    assert torch.isfinite(out).all(), "autocast scan produced non-finite values"
    assert float((out[..., 1023:, :] - 1.0).abs().max().item()) <= 1e-3
    assert float((out - expected).abs().max().item()) <= 1e-3
    assert float(out[0, 0, -1, 0].item()) == pytest.approx(1.0, abs=1e-3)


def test_fp16_inputs_under_autocast_backward_is_finite_and_in_dtype() -> None:
    """fp16 inputs under autocast still return fp16 and keep differentiable grads."""
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    q = (torch.zeros(1, 2, 130, 16) + 0.1).half().requires_grad_()
    k = (torch.zeros(1, 2, 130, 16) + 0.2).half().requires_grad_()
    v = (torch.ones(1, 2, 130, 16) + 0.3).half().requires_grad_()
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        out = helper(q, k, v)
        out.float().pow(2).mean().backward()
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all()
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        assert tensor.grad is not None, name
        assert tensor.grad.dtype == torch.float16, (name, tensor.grad.dtype)
        assert torch.isfinite(tensor.grad).all(), name


def test_generated_linear_model_forward_backward_under_cpu_autocast() -> None:
    """The full exported linear Attention path stays finite under CPU fp16 autocast."""
    ns = _linear_ns()
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    ids = torch.randint(0, 64, (1, 32))
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        logits, loss, metrics = model.FORWARD(ids, labels=ids)
        loss.backward()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fp16 autocast regression")
def test_fp16_autocast_scan_gpu_1153_and_backward() -> None:
    """Same 1153-token overflow scenario on CUDA, plus fp16 inputs and gradients."""
    ns = _linear_ns()
    helper = ns["_causal_linear_attention"]
    device = torch.device("cuda")
    q = torch.zeros(1, 1, 1153, 64, device=device)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = helper(q, k, v)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all(), "CUDA autocast scan produced non-finite values"
    assert float((out[..., 1023:, :] - 1.0).abs().max().item()) <= 1e-3
    assert float(out[0, 0, -1, 0].item()) == pytest.approx(1.0, abs=1e-3)

    qh = torch.zeros(1, 2, 130, 16, device=device, dtype=torch.float16).requires_grad_()
    kh = torch.zeros_like(qh).requires_grad_()
    vh = torch.ones_like(qh).requires_grad_()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outh = helper(qh, kh, vh)
        outh.float().pow(2).mean().backward()
    assert outh.dtype == torch.float16
    assert torch.isfinite(outh).all()
    for name, tensor in (("q", qh), ("k", kh), ("v", vh)):
        assert tensor.grad is not None, name
        assert tensor.grad.dtype == torch.float16, (name, tensor.grad.dtype)
        assert torch.isfinite(tensor.grad).all(), name


# ---------------------------------------------------------------------------
# 6. Registry / inspector / ledger / FLOPs / L3
# ---------------------------------------------------------------------------
def test_registry_exposes_the_mechanism_and_its_honest_status() -> None:
    assert accepted_values("Attention", "mechanism") == ("sdpa", "linear")
    assert accepted_values("SDPA_Core", "mechanism") == ("sdpa", "linear")
    assert status_of("Attention", "mechanism", "linear") is SUPPORTED
    assert status_of("Attention", "mechanism", "sdpa") is SUPPORTED
    # No EXPERIMENTAL badge remains once the acceptance tests exist and pass; the
    # unverified combinations are documented in the caveat instead.
    assert experimental_values("Attention", "mechanism") == ()
    assert "linear" in selectable_values("Attention", "mechanism")
    assert status_of("Attention", "mask_type", "linear_attn") is NOT_IMPLEMENTED


def test_inspector_offers_the_mechanism_picker() -> None:
    from weasellm.ui import inspector as inspector_mod

    labels, mapping = inspector_mod._combo_options("Attention", "mechanism")
    assert set(mapping.values()) == {"sdpa", "linear"}
    from weasellm.ui import diagram

    assert diagram._mechanism_choices() == ["sdpa", "linear"]


def test_l3_derived_graph_carries_the_mechanism() -> None:
    state = AppState()
    state.blueprint = _small_linear_blueprint()
    state.recompute()
    block = state.blueprint.subgraphs["llama_block"]
    attention = next(n for n in block.nodes if n.type == "Attention")
    graph = state._derive_attention_graph(attention)
    assert graph is not None
    core = next(n for n in graph.nodes if n.type == "SDPA_Core")
    assert core.params["mechanism"] == "linear"
    assert core.params["mask_type"] == "causal"


def test_ledger_params_are_identical_and_flops_drop_the_quadratic_term() -> None:
    sdpa = _small_linear_blueprint()
    _set_mechanism(sdpa, "sdpa")
    linear = _small_linear_blueprint()
    ledgers = {}
    for name, blueprint in (("sdpa", sdpa), ("linear", linear)):
        resolved = resolve_blueprint(blueprint, proxy=False).blueprint
        dag = analyze_dag(resolved)
        inferred = infer_shapes_and_ledger(resolved, dag)
        ledgers[name] = inferred.ledger
    # Mechanism changes compute, not parameters.
    assert ledgers["linear"].body_params == ledgers["sdpa"].body_params
    assert ledgers["linear"].total_params == ledgers["sdpa"].total_params
    # The estimator drops the quadratic 4*dim*max_seq_len term for the linear kernel.
    assert ledgers["linear"].flops_per_token < ledgers["sdpa"].flops_per_token
    linear_mark = [
        ms for ms in ledgers["linear"].module_stats if ms.field == "flops" and "linear" in (ms.stat.detail or "")
    ]
    assert linear_mark, ledgers["linear"].module_stats


def test_flops_estimator_is_sequence_independent_for_linear() -> None:
    spec = NODE_REGISTRY["Attention"]
    params = {"dim": 512, "n_heads": 8, "n_kv_heads": 2, "mechanism": "linear"}
    sdpa_params = dict(params, mechanism="sdpa")

    def flops(p, seq):
        ctx = ResourceContext(d_model=512, vocab_size=1024, seq_len=seq, n_heads=8, n_kv_heads=2)
        return spec.estimate_flops(p, ctx)

    assert flops(params, 1024) == flops(params, 512)  # per-token cost has no S term
    assert flops(params, 4096) == flops(params, 2048)
    # Softmax attention keeps the 4*dim*S term: doubling the context nearly doubles the
    # per-token cost once the projection term is diluted.
    assert flops(sdpa_params, 4096) > 1.5 * flops(sdpa_params, 2048)
    assert flops(params, 4096) < flops(sdpa_params, 4096) / 2


def test_old_blueprint_without_mechanism_defaults_to_sdpa() -> None:
    """An old project has only ``mask_type``: it must keep using softmax attention."""
    old = _small_linear_blueprint()
    explicit = _small_linear_blueprint()
    for node in old.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params.pop("mechanism", None)
    for node in explicit.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params["mechanism"] = "sdpa"
    old_src = _generate(old).model_py
    assert "mechanism='sdpa'" in old_src
    old_ns = _ns_from_source(old_src, "legacy_no_mechanism")
    explicit_ns = _ns_from_source(_generate(explicit).model_py, "explicit_sdpa")
    torch.manual_seed(0)
    old_model = old_ns["WeaselLMModel"]().eval()
    torch.manual_seed(0)
    explicit_model = explicit_ns["WeaselLMModel"]().eval()
    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        a = old_model(ids)
        b = explicit_model(ids)
    assert torch.equal(a, b)


def test_illegal_mechanism_mask_combination_is_refused_everywhere() -> None:
    params = {"mechanism": "linear", "mask_type": "sliding_window", "dim": 32, "n_heads": 4, "n_kv_heads": 2}
    issues = combination_errors("Attention", params, node_id="attn")
    assert issues and issues[0].level == "error"
    assert "mask_type='sliding_window'" in issues[0].message
    assert "mechanism='linear'" in issues[0].message
    assert "Reason:" in issues[0].message

    blueprint = _small_linear_blueprint()
    for node in blueprint.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params["mask_type"] = "sliding_window"
    with pytest.raises(ValueError, match="mechanism='linear'") as excinfo:
        _generate(blueprint)
    assert "mask_type='sliding_window'" in str(excinfo.value)

    # The exported runtime refuses the combination itself.
    ns = _linear_ns()
    with pytest.raises(ValueError, match="mechanism='linear'"):
        ns["Attention"](dim=8, n_heads=2, n_kv_heads=1, mechanism="linear", mask_type="sliding_window")
    with pytest.raises(ValueError, match="mechanism='linear'"):
        ns["SDPA_Core"](mechanism="linear", mask_type="bidirectional")

    # And the Wind Tunnel refuses it before exporting.
    state = AppState()
    state.blueprint = blueprint
    state.recompute()
    blocker = state.wind_tunnel_blocker()
    assert blocker is not None and "mask_type='sliding_window'" in blocker


# ---------------------------------------------------------------------------
# 7. Export + Wind-Tunnel proxy use the identical implementation
# ---------------------------------------------------------------------------
def _kernel_source(source: str) -> str:
    match = re.search(
        r"def _causal_linear_attention\(.*?\n(?=\n\nclass |\Z)", source, re.DOTALL
    )
    assert match is not None, "the generated module has no linear-attention kernel"
    return match.group(0)


def test_export_and_proxy_share_the_identical_kernel(tmp_path: Path) -> None:
    from weasellm.main import export_blueprint

    out = tmp_path / "bundle"
    export_blueprint(_small_linear_blueprint(), out)
    full = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    proxy = (out / "wind_tunnel" / "model_proxy.py").read_text(encoding="utf-8")
    assert _kernel_source(full) == _kernel_source(proxy)
    assert "mechanism='linear'" in full and "mechanism='linear'" in proxy
    # The proxy itself runs the linear mechanism.
    dry = subprocess.run(
        [sys.executable, "bench.py", "--dry-run", "--device", "cpu", "--dtype", "fp32"],
        cwd=out / "wind_tunnel",
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert "bench.py --dry-run OK" in dry.stdout


def test_legacy_linear_attn_blueprint_is_migrated_on_export(tmp_path: Path, capsys) -> None:
    from weasellm.main import export_blueprint

    blueprint = _small_linear_blueprint()
    for node in blueprint.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params.pop("mechanism", None)
            node.params["mask_type"] = "linear_attn"
    out = tmp_path / "bundle"
    export_blueprint(blueprint, out)
    printed = capsys.readouterr().out
    assert "linear_attn" in printed and "migrated" in printed
    model_py = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "mechanism='linear'" in model_py
    assert "mask_type='causal'" in model_py
    module = _ns_from_source(model_py, "legacy_migrated")
    model = module["WeaselLMModel"]().eval()
    with torch.no_grad():
        logits = model(torch.randint(0, 64, (2, 8)))
    assert tuple(logits.shape) == (2, 8, 64)
