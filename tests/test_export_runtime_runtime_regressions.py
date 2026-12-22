"""Fresh-export runtime regressions for the audited defects.

Every test here compiles a *fresh* model with the current ``generate_pytorch``:
the reviewer's attached exports predate several fixes (MoE top-1, num_loops,
seq_len=1, execution-depth residual init), so source-level checks alone are not
enough.  These tests pin the emitted behaviour of the current generator.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from weasellm.compiler.codegen import (
    MAX_NUM_LOOPS,
    generate_pytorch,
)
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset
from weasellm.presets.looped import build_looped_preset
from weasellm.presets.moe import build_moe_preset
from weasellm.presets.photon import build_photon_preset
from weasellm.presets.photon_mod_loop import build_photon_mod_loop_preset
from weasellm.presets.selectively_tied import build_selectively_tied_preset

SIX_KINDS = ("llama", "looped", "moe", "photon", "photon_mod_loop", "selectively_tied")
#: The reviewer's seven exported architectures: the six presets plus llama with
#: FFN-only MoD (``SwiGLU`` wrapped in ``MoDWrapper``: the ``ffnonly`` export).
SEVEN_KINDS = SIX_KINDS + ("ffn_only",)


def _small_bp(kind: str):
    builders = {
        "llama": build_llama_preset,
        "looped": build_looped_preset,
        "moe": build_moe_preset,
        "photon": build_photon_preset,
        "photon_mod_loop": build_photon_mod_loop_preset,
        "selectively_tied": build_selectively_tied_preset,
    }
    if kind == "ffn_only":
        bp = build_llama_preset()
        for node in bp.graph.nodes:
            if node.type == "Repeat":
                node.params["mod_capacity"] = 0.5
                node.params["mod_scope"] = "ffn_only"
    else:
        bp = builders[kind]()
    gc = bp.global_config
    gc.vocab_size = 128
    gc.d_model = 32
    gc.n_heads = 4
    gc.n_kv_heads = 2
    gc.n_layers = 2
    gc.max_seq_len = 32
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 2
            node.params["scalable"] = False
    return bp


def _fresh_model(bp, name: str):
    resolved = resolve_blueprint(bp).blueprint
    art = generate_pytorch(resolved, analyze_dag(resolved))
    ns: dict = {"__name__": name}
    exec(compile(art.model_py, f"<{name}>", "exec"), ns)
    return ns, art.model_py


def _load_bench(bundle_root: Path, module_name: str):
    wt = bundle_root / "wind_tunnel"
    inserted = not sys.path or sys.path[0] != str(wt)
    if inserted:
        sys.path.insert(0, str(wt))
    # Several bundles in one test session may each write ``model_proxy.py``; the
    # name is a top-level module, so drop the cached one to bind to this bundle.
    sys.modules.pop("model_proxy", None)
    try:
        spec = importlib.util.spec_from_file_location(module_name, wt / "bench.py")
        assert spec is not None and spec.loader is not None
        bench = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = bench
        spec.loader.exec_module(bench)
    finally:
        # Do not leak this bundle's top-level ``model_proxy`` into later tests: another
        # test may import a differently-shaped bundle in the same process.
        sys.modules.pop("model_proxy", None)
        if inserted and str(wt) in sys.path:
            sys.path.remove(str(wt))
    return bench


# ---------------------------------------------------------------------------
# 1. MoE top-1: raw probability and an isolated router gradient
# ---------------------------------------------------------------------------
def test_fresh_moe_top1_uses_raw_probability_and_has_isolated_router_grad() -> None:
    bp = _small_bp("moe")
    for node in bp.subgraphs["llama_block"].nodes:
        if node.type == "MoE":
            node.params["top_k"] = 1
    ns, source = _fresh_model(bp, "fresh_moe_top1")
    assert "if self.top_k > 1:" in source, "top-1 renormalisation guard missing from fresh export"

    torch.manual_seed(1)
    model = ns["WeaselLMModel"]()
    model.eval()
    moes = [m for m in model.modules() if type(m).__name__ == "MoE"]
    assert moes, "fresh MoE export has no MoE module"
    moe = moes[0]
    dim = int(moe.router.in_features)
    x = torch.randn(2, 8, dim)

    # The selected token is weighted by its RAW softmax probability, not by 1.0.
    with torch.no_grad():
        flat = x.reshape(-1, dim)
        probs = torch.softmax(moe.router(flat).float(), dim=-1)
        top_p, top_i = probs.topk(1, dim=-1)
        recon = torch.zeros_like(flat)
        for expert_id in range(moe.num_experts):
            rows = (top_i[:, 0] == expert_id).nonzero(as_tuple=False).squeeze(-1)
            if rows.numel():
                recon[rows] = moe.experts[expert_id](flat[rows]) * top_p[rows]
    moe.zero_grad(set_to_none=True)
    out, _aux = moe(x)
    with torch.no_grad():
        assert torch.allclose(recon, out.reshape(-1, out.shape[-1]), atol=1e-6)
        assert not torch.allclose(out.reshape(-1, out.shape[-1]), flat, atol=1e-6)

    # Isolated: loss depends only on the selected expert's gated output (no aux loss).
    out.sum().backward()
    assert moe.router.weight.grad is not None
    grad_max = float(moe.router.weight.grad.abs().max().item())
    assert grad_max > 1e-6, f"isolated top-1 router gradient collapsed: {grad_max:.3e}"

    # The full model has 8 routers (2 layers x 4? / 2 layers): each must learn too.
    torch.manual_seed(0)
    full = ns["WeaselLMModel"]()
    full.train()
    ids = torch.randint(0, int(full.vocabulary()), (2, 8))
    _logits, loss, _metrics = full(ids, labels=ids)
    loss.backward()
    routers = [m for m in full.modules() if type(m).__name__ == "MoE"]
    assert routers
    full_grads = [
        float(m.router.weight.grad.abs().max().item())
        for m in routers
        if m.router.weight.grad is not None
    ]
    assert full_grads and min(full_grads) > 1e-8, full_grads


def test_old_top1_renormalisation_is_algebraically_constant() -> None:
    """Guard the test itself: p/p really does kill the isolated router gradient."""
    from weasellm.compiler.codegen import _PREAMBLE

    ns: dict = {}
    exec(_PREAMBLE, ns)
    torch.manual_seed(3)
    moe = ns["MoE"](dim=16, num_experts=4, top_k=1, mult=1.0)
    x = torch.randn(2, 8, 16)
    flat = x.reshape(-1, 16)
    probs = torch.softmax(moe.router(flat).float(), dim=-1)
    top_p, top_i = torch.topk(probs, 1, dim=-1)
    old_w = top_p / (top_p.sum(dim=-1, keepdim=True) + 1e-9)
    old_out = torch.zeros_like(flat)
    for e in range(moe.num_experts):
        rows = (top_i[:, 0] == e).nonzero(as_tuple=False).squeeze(-1)
        if rows.numel():
            old_out[rows] = moe.experts[e](flat[rows]) * old_w[rows]
    moe.zero_grad(set_to_none=True)
    old_out.sum().backward()
    old_grad = float(moe.router.weight.grad.abs().max().item())
    assert old_grad < 1e-3, f"old p/p expression unexpectedly has a router gradient: {old_grad:.3e}"


# ---------------------------------------------------------------------------
# 2/3. Supervised-target loss: -100 masks, zero valid targets, seq_len=1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", SIX_KINDS)
def test_fresh_export_empty_supervision_is_finite_zero_and_differentiable(kind: str) -> None:
    ns, source = _fresh_model(_small_bp(kind), f"empty_sup_{kind}")
    assert "ignore_index=-100" in source
    assert "_valid_targets" in source

    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.train()
    ids = torch.randint(0, int(model.vocabulary()), (2, 8))
    labels = torch.full_like(ids, -100)
    _logits, total, metrics = model(ids, labels=labels)
    assert torch.isfinite(total).all()
    assert torch.isfinite(metrics["ce_loss"]).all()
    assert torch.isfinite(metrics["aux_loss"]).all()
    assert float(metrics["ce_loss"].detach()) == 0.0
    assert float(total.detach()) == 0.0
    assert total.requires_grad, "empty-supervision loss must stay differentiable"

    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert all(float(g.abs().max().item()) == 0.0 for g in grads)


@pytest.mark.parametrize("kind", SIX_KINDS)
def test_fresh_export_one_valid_target_matches_hand_computation(kind: str) -> None:
    ns, _source = _fresh_model(_small_bp(kind), f"one_valid_{kind}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.eval()
    ids = torch.randint(0, int(model.vocabulary()), (2, 8))
    labels = torch.full_like(ids, -100)
    # Exactly one supervised shifted position: labels[0, 1] -> shift_labels[0, 0].
    labels[0, 1] = ids[0, 1]

    _logits, _total, metrics = model(ids, labels=labels)
    with torch.no_grad():
        logits = model(ids)
    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    mask = shift_labels != -100
    assert int(mask.sum()) == 1
    expected = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="mean")
    assert torch.allclose(metrics["ce_loss"].detach(), expected, atol=1e-6)


@pytest.mark.parametrize("kind", SIX_KINDS)
def test_fresh_export_seq_len_one_with_labels_returns_zero(kind: str) -> None:
    ns, _source = _fresh_model(_small_bp(kind), f"seq1_{kind}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.eval()
    ids = torch.randint(0, int(model.vocabulary()), (2, 1))
    _logits, total, metrics = model(ids, labels=ids)
    assert torch.isfinite(total).all()
    assert float(metrics["ce_loss"].detach()) == 0.0
    assert float(total.detach()) == 0.0


def test_bench_training_loop_skips_all_masked_batches_and_tokens(tmp_path: Path, monkeypatch) -> None:
    bp = _small_bp("llama")
    bundle = tmp_path / "bundle"
    export_blueprint(bp, bundle)
    monkeypatch.syspath_prepend(str(bundle / "wind_tunnel"))
    bench = _load_bench(bundle, "bench_empty_supervision_probe")

    vocab = int(json.loads((bundle / "wind_tunnel" / "baseline_spec.json").read_text(encoding="utf-8"))["vocab_size"])
    torch.manual_seed(0)
    model = bench.WeaselLMModel()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    masked = torch.full((2, 8), -100, dtype=torch.long)
    result = bench.train_one_run(
        "masked", model, 0, [masked], [], 1e-3, torch.device("cpu"), None
    )
    assert result["effective_tokens"] == 0.0, "all-masked batch was counted as tokens"
    for key, value in model.state_dict().items():
        assert torch.equal(before[key], value.detach()), f"optimizer stepped on no-supervision batch: {key}"

    # A mixed run counts only the supervised batch's tokens.
    torch.manual_seed(1)
    model2 = bench.WeaselLMModel()
    supervised = torch.randint(0, vocab, (2, 8))
    result2 = bench.train_one_run(
        "mixed", model2, 0, [masked.clone(), supervised], [], 1e-3, torch.device("cpu"), None
    )
    assert result2["effective_tokens"] == float(supervised.numel())


def test_bench_baseline_loss_handles_masks_and_seq_len_one() -> None:
    # Uses the shared template's LlamaBaseline directly via an exported bundle.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bundle = root / "bundle"
        export_blueprint(_small_bp("llama"), bundle)
        bench = _load_bench(bundle, "bench_baseline_loss_probe")
        vocab = 128
        baseline = bench.LlamaBaseline(
            vocab_size=vocab, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, ffn_mult=2.6667
        )
        ids = torch.randint(0, vocab, (2, 8))
        labels = torch.full_like(ids, -100)
        _logits, loss, info = baseline(ids, labels=labels)
        assert torch.isfinite(loss).all()
        assert float(info["ce_loss"].detach()) == 0.0
        assert float(loss.detach()) == 0.0
        ids1 = ids[:, :1]
        _logits1, loss1, info1 = baseline(ids1, labels=ids1)
        assert torch.isfinite(loss1).all()
        assert float(info1["ce_loss"].detach()) == 0.0


# ---------------------------------------------------------------------------
# 4. num_loops is strict at runtime on a fresh fully-tied loop
# ---------------------------------------------------------------------------
def test_fresh_loop_rejects_bad_num_loops_strictly() -> None:
    bp = _small_bp("looped")
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 8
            node.params["scalable"] = False
            # Explicit single-block Loop (1 physical block x 8 passes).
            node.params["mode"] = "loop"
            node.params["body_layers"] = 1
    ns, source = _fresh_model(bp, "fresh_loop_validate")
    assert "_validate_num_loops" in source
    model = ns["WeaselLMModel"]()
    ids = torch.randint(0, int(model.vocabulary()), (1, 8))
    for bad in (0, -1, False, True, 1.7, 2.0, "2", MAX_NUM_LOOPS + 1):
        with pytest.raises(ValueError):
            model(ids, num_loops=bad)
    for good in (1, 2, 8):
        logits = model(ids, num_loops=good)
        assert logits.shape == (1, 8, int(model.vocabulary()))


# ---------------------------------------------------------------------------
# 5. RoPE base survives a checkpoint round-trip bitwise
# ---------------------------------------------------------------------------
def test_custom_rope_base_state_dict_roundtrip_is_bitwise_identical(tmp_path: Path) -> None:
    ns, _source = _fresh_model(_small_bp("llama"), "fresh_rope_ckpt")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.eval()
    ids = torch.randint(0, int(model.vocabulary()), (2, 8))
    with torch.no_grad():
        default_logits = model(ids).detach().clone()
    model.set_rope_base(1000.0)
    with torch.no_grad():
        expected = model(ids).detach().clone()
    assert not torch.equal(expected, default_logits), "test input does not exercise the base"

    checkpoint = tmp_path / "custom_rope.pt"
    torch.save(model.state_dict(), checkpoint)
    fresh = ns["WeaselLMModel"]()
    fresh.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    fresh.eval()
    with torch.no_grad():
        restored = fresh(ids).detach().clone()
    assert torch.equal(expected, restored), (
        "custom rope_base was lost on checkpoint restore: "
        f"max|Δ|={(expected - restored).abs().max().item():.3e}"
    )

    # Default-base resume must stay bitwise identical too.
    torch.manual_seed(0)
    default_model = ns["WeaselLMModel"]()
    default_model.eval()
    with torch.no_grad():
        default_expected = default_model(ids).detach().clone()
    fresh_default = ns["WeaselLMModel"]()
    fresh_default.load_state_dict(default_model.state_dict(), strict=True)
    fresh_default.eval()
    with torch.no_grad():
        default_restored = fresh_default(ids).detach().clone()
    assert torch.equal(default_expected, default_restored)


def test_saved_config_records_rope_bases(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    export_blueprint(_small_bp("llama"), bundle)
    cfg = json.loads((bundle / "full_model" / "config.json").read_text(encoding="utf-8"))
    assert cfg["rope_bases"], "config.json lost its rope_bases record"
    assert all(float(v) == 10000.0 for v in cfg["rope_bases"].values())


def test_l3_sdpa_core_and_rope_node_rope_base_updates_lazy_cache() -> None:
    from weasellm.compiler.codegen import _PREAMBLE

    ns: dict = {}
    exec(_PREAMBLE, ns)
    sdpa = ns["SDPA_Core"](dim=32, n_heads=4, n_kv_heads=4, rope_mode="self", rope_base=10000.0)
    q = torch.randn(1, 8, 32)
    k = torch.randn(1, 8, 32)
    v = torch.randn(1, 8, 32)
    with torch.no_grad():
        default = sdpa(q, k, v)
        sdpa.set_rope_base(1000.0)
        custom = sdpa(q, k, v)
    assert not torch.equal(default, custom)
    sdpa.set_rope_base(10000.0)
    with torch.no_grad():
        assert torch.equal(default, sdpa(q, k, v))

    rope = ns["RoPENode"](n_heads=2, max_seq_len=32, base=10000.0)
    x = torch.randn(1, 8, 16)
    with torch.no_grad():
        d = rope(x)
        rope.set_rope_base(1000.0)
        c = rope(x)
    assert not torch.equal(d, c)
    rope.set_rope_base(10000.0)
    with torch.no_grad():
        assert torch.equal(d, rope(x))


# ---------------------------------------------------------------------------
# 6. MoD rates refresh in every branch, and readers use the fresh values
# ---------------------------------------------------------------------------
def _ffn_mod_bp(times: int = 2):
    bp = _small_bp("llama")
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = times
            node.params["mod_capacity"] = 0.5
            node.params["mod_scope"] = "ffn_only"
    return bp


def test_fresh_mod_stats_refresh_when_capacity_changes_to_full_execution() -> None:
    ns, _source = _fresh_model(_ffn_mod_bp(), "fresh_mod_rates")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.eval()
    wrappers = [m for m in model.modules() if type(m).__name__ == "MoDWrapper"]
    assert wrappers
    ids = torch.randint(0, int(model.vocabulary()), (2, 8))
    mod = wrappers[0]
    mod.capacity = 0.5
    with torch.no_grad():
        model(ids)
    assert mod.last_target_rate == pytest.approx(0.5)
    assert mod.last_total_tokens == 16
    old_actual = mod.last_actual_rate
    old_target = mod.last_target_rate

    mod.capacity = 1.0
    with torch.no_grad():
        model(ids)
    assert mod.last_target_rate == pytest.approx(1.0)
    assert mod.last_actual_rate == pytest.approx(1.0)
    assert mod.last_active_tokens == mod.last_total_tokens == 16
    assert (old_actual, old_target) != (mod.last_actual_rate, mod.last_target_rate)


def test_bench_mod_layer_report_uses_fresh_rates_and_flops(tmp_path: Path, monkeypatch) -> None:
    bp = _ffn_mod_bp()
    bundle = tmp_path / "bundle"
    export_blueprint(bp, bundle)
    monkeypatch.syspath_prepend(str(bundle / "wind_tunnel"))
    bench = _load_bench(bundle, "bench_mod_fresh_rates_probe")
    vocab = int(json.loads((bundle / "wind_tunnel" / "baseline_spec.json").read_text(encoding="utf-8"))["vocab_size"])
    torch.manual_seed(0)
    model = bench.WeaselLMModel()
    mods = [m for m in model.modules() if type(m).__name__ == "MoDWrapper"]
    assert mods
    for m in mods:
        m.capacity = 1.0
    batch = torch.randint(0, vocab, (2, 8))
    report: list[dict] = []
    bench.evaluate_model(model, [batch], torch.device("cpu"), layer_report=report)
    assert report and len(report) == len(mods)
    for row in report:
        assert row["target_capacity"] == pytest.approx(1.0)
        assert row["actual_rate"] == pytest.approx(1.0)
        assert row["actual_flops_per_token"] == row["dense_flops_per_token"]
        assert row["target_flops_per_token"] == row["dense_flops_per_token"]


# ---------------------------------------------------------------------------
# 7. Fresh fully-tied loop residual init uses the execution depth
# ---------------------------------------------------------------------------
def test_fresh_loop_residual_init_scales_with_execution_depth() -> None:
    expected = {8: 0.02 / math.sqrt(2 * 8), 1: 0.02 / math.sqrt(2)}
    measured = {}
    for times in (8, 1):
        bp = build_looped_preset()
        gc = bp.global_config
        gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 512, 8, 2
        gc.n_layers = times
        gc.max_seq_len = 16
        for node in bp.graph.nodes:
            if node.type == "Repeat":
                node.params["times"] = times
                node.params["scalable"] = False
                # Explicit single-block Loop (1 physical block x `times` passes).
                node.params["mode"] = "loop"
                node.params["body_layers"] = 1
        ns, source = _fresh_model(bp, f"loop_init_{times}")
        assert f"math.sqrt(2 * {times})" in source, "fresh export did not scale by execution depth"
        torch.manual_seed(0)
        model = ns["WeaselLMModel"]()
        projs = [
            m.o_proj.weight
            for m in model.modules()
            if type(m).__name__ == "Attention" and getattr(m, "o_proj", None) is not None
        ]
        assert projs
        std = float(projs[0].std().item())
        measured[times] = std
        assert std == pytest.approx(expected[times], rel=0.05)
    # Reviewer's reported scale: ~0.0050 for the default 8-loop block, ~0.0141 for 1 pass.
    assert measured[8] == pytest.approx(0.0050, abs=0.0006)
    assert measured[1] == pytest.approx(0.0141, abs=0.0010)
    assert measured[8] / measured[1] == pytest.approx(1.0 / math.sqrt(8), rel=0.05)


# ---------------------------------------------------------------------------
# 8. FP16 cross-entropy: sum + normalisation in FP32 (no half-precision overflow)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", SEVEN_KINDS)
def test_fp16_cross_entropy_is_computed_in_fp32_for_every_architecture(kind: str) -> None:
    """The reviewer's fp16 repro: a pure ``.half()`` model must not overflow the CE sum.

    With vocab 128 the per-target CE is ~ln(128)=4.85 nats, so 512 x 32 = 16,384
    valid targets sum to ~79k > fp16's 65,504 ceiling: the old half-precision
    ``F.cross_entropy(..., reduction="sum") / valid`` produced ``inf`` here.  The
    fixed loss casts the logits to fp32 before the sum, divides by an fp32
    valid-target count, and returns an fp32 scalar.
    """
    ns, source = _fresh_model(_small_bp(kind), f"fp16_all_{kind}")
    assert "shift_logits.float().reshape(-1, shift_logits.size(-1))" in source
    assert "shift_logits.new_tensor(float(_valid_targets), dtype=torch.float32)" in source
    assert "Dtype policy" in source

    torch.manual_seed(0)
    model = ns["WeaselLMModel"]().eval().half()
    ids = torch.randint(0, 128, (512, 33))
    with torch.no_grad():
        logits = model(ids)
        assert torch.isfinite(logits).all()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        valid = int((shift_labels != -100).sum().item())
        assert valid == 512 * 32
        ce_sum = F.cross_entropy(
            shift_logits.float().reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        assert float(ce_sum) > 65504.0, "test configuration no longer overflows fp16"
        reference = ce_sum / torch.tensor(float(valid), dtype=torch.float32)
        _logits, loss, metrics = model(ids, labels=ids)

    assert loss.dtype == torch.float32
    assert metrics["ce_loss"].dtype == torch.float32
    assert metrics["aux_loss"].dtype == torch.float32
    assert loss.ndim == 0
    assert torch.isfinite(loss).all()
    assert torch.allclose(metrics["ce_loss"].detach(), reference, atol=1e-4, rtol=1e-6), (
        f"fp16 CE loss {float(metrics['ce_loss'])} != fp32 reference {float(reference)}"
    )


def test_fp16_8192_targets_loss_is_finite_and_matches_fp32_reference() -> None:
    """Exact reviewer repro: standard model, ``.half()``, batch [256, 33], 8,192 targets."""
    bp = _small_bp("llama")
    gc = bp.global_config
    gc.vocab_size = 8192
    gc.d_model = 16
    gc.n_heads = 2
    gc.n_kv_heads = 1
    gc.n_layers = 1
    gc.max_seq_len = 40
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 1
    ns, _source = _fresh_model(bp, "fp16_8192_targets")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]().eval().half()
    ids = torch.randint(0, 8192, (256, 33))

    with torch.no_grad():
        logits = model(ids)
        assert torch.isfinite(logits).all()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        valid = int((shift_labels != -100).sum().item())
        assert valid == 8192
        ce_sum = F.cross_entropy(
            shift_logits.float().reshape(-1, 8192),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        assert float(ce_sum) > 65504.0, "the reported 8,192-target case no longer overflows fp16"
        reference = ce_sum / torch.tensor(float(valid), dtype=torch.float32)
        # Same logits, fp32 CE: ~ln(8192)=9.01 nats; the pre-fix half sum was ~74k -> inf.
        assert 8.5 < float(reference) < 9.5, float(reference)
        _logits, loss, metrics = model(ids, labels=ids)

    assert loss.dtype == torch.float32
    assert metrics["ce_loss"].dtype == torch.float32
    assert torch.isfinite(loss).all()
    assert torch.allclose(metrics["ce_loss"].detach(), reference, atol=1e-5, rtol=1e-6), (
        f"fp16 CE loss {float(metrics['ce_loss'])} != fp32 reference {float(reference)}"
    )

    # Differentiable: gradients through the fp16 model stay finite and non-trivial.
    model.train()
    model.zero_grad(set_to_none=True)
    _logits, loss2, _metrics = model(ids, labels=ids)
    assert loss2.requires_grad
    loss2.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().max().item()) > 0.0 for g in grads)


@pytest.mark.parametrize("kind", SEVEN_KINDS)
def test_fp16_all_masked_labels_return_fp32_zero_and_finite_grads(kind: str) -> None:
    ns, _source = _fresh_model(_small_bp(kind), f"fp16_empty_{kind}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]().train().half()
    ids = torch.randint(0, 128, (2, 8))
    labels = torch.full_like(ids, -100)
    model.zero_grad(set_to_none=True)
    _logits, total, metrics = model(ids, labels=labels)
    assert total.dtype == torch.float32
    assert metrics["ce_loss"].dtype == torch.float32
    assert torch.isfinite(total).all()
    assert float(metrics["ce_loss"].detach()) == 0.0
    assert float(total.detach()) == 0.0
    assert total.requires_grad
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert all(float(g.abs().max().item()) == 0.0 for g in grads)


# ---------------------------------------------------------------------------
# 9. A default checkpoint resets construction-time RoPE defaults on load
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", SEVEN_KINDS)
def test_default_checkpoint_resets_mutated_rope_base_to_construction_defaults(kind: str) -> None:
    ns, _source = _fresh_model(_small_bp(kind), f"rope_default_reset_{kind}")
    torch.manual_seed(0)
    default = ns["WeaselLMModel"]().eval()
    ids = torch.randint(0, int(default.vocabulary()), (2, 8))
    with torch.no_grad():
        expected = default(ids).detach().clone()
    checkpoint = default.state_dict()
    assert not any("_weasel_rope_bases" in k for k in checkpoint), (
        "a default-base checkpoint must not carry rope metadata"
    )

    # Wrong weights AND a mutated base: loading must replace both, including the base.
    torch.manual_seed(1)
    mutated = ns["WeaselLMModel"]().eval()
    mutated.set_rope_base(1000.0)
    with torch.no_grad():
        mutated_logits = mutated(ids).detach().clone()
    assert not torch.equal(mutated_logits, expected)
    mutated.load_state_dict(checkpoint, strict=True)
    with torch.no_grad():
        restored = mutated(ids).detach().clone()
    assert torch.equal(expected, restored), (
        f"{kind}: default checkpoint left stale RoPE base, max|delta|="
        f"{(expected - restored).abs().max().item():.3e}"
    )
    assert mutated.rope_bases() == default.rope_bases()


# ---------------------------------------------------------------------------
# 10. RoPE metadata at any module prefix (model nested in nn.ModuleDict)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", SEVEN_KINDS)
def test_nested_model_rope_metadata_roundtrips_strict_at_any_prefix(kind: str) -> None:
    ns, _source = _fresh_model(_small_bp(kind), f"rope_nested_{kind}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]().eval()
    ids = torch.randint(0, int(model.vocabulary()), (2, 8))

    # Custom base: metadata key is saved under ``net.`` and consumed under strict=True.
    model.set_rope_base(1000.0)
    with torch.no_grad():
        expected_custom = model(ids).detach().clone()
    custom_state = torch.nn.ModuleDict({"net": model}).state_dict()
    assert "net._weasel_rope_bases" in custom_state
    assert "_weasel_rope_bases" not in custom_state
    fresh_parent = torch.nn.ModuleDict({"net": ns["WeaselLMModel"]().eval()})
    fresh_parent.load_state_dict(custom_state, strict=True)
    with torch.no_grad():
        restored_custom = fresh_parent["net"](ids).detach().clone()
    assert torch.equal(expected_custom, restored_custom), (
        f"{kind}: nested custom-base checkpoint lost its RoPE base, max|delta|="
        f"{(expected_custom - restored_custom).abs().max().item():.3e}"
    )

    # Default base: no metadata, and loading into a mutated nested model restores defaults.
    torch.manual_seed(0)
    default = ns["WeaselLMModel"]().eval()
    with torch.no_grad():
        expected_default = default(ids).detach().clone()
    default_state = torch.nn.ModuleDict({"net": default}).state_dict()
    assert not any("_weasel_rope_bases" in k for k in default_state)
    nested_mutated = torch.nn.ModuleDict({"net": ns["WeaselLMModel"]().eval()})
    nested_mutated["net"].set_rope_base(1000.0)
    nested_mutated.load_state_dict(default_state, strict=True)
    with torch.no_grad():
        restored_default = nested_mutated["net"](ids).detach().clone()
    assert torch.equal(expected_default, restored_default), (
        f"{kind}: nested default checkpoint left stale RoPE base, max|delta|="
        f"{(expected_default - restored_default).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("kind", SEVEN_KINDS)
def test_standalone_custom_rope_checkpoint_key_and_load_unchanged(kind: str) -> None:
    """The standalone key stays ``_weasel_rope_bases`` and still round-trips strictly."""
    ns, _source = _fresh_model(_small_bp(kind), f"rope_standalone_{kind}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]().eval()
    ids = torch.randint(0, int(model.vocabulary()), (2, 8))
    model.set_rope_base(1000.0)
    with torch.no_grad():
        expected = model(ids).detach().clone()
    state = model.state_dict()
    assert "_weasel_rope_bases" in state
    fresh = ns["WeaselLMModel"]().eval()
    fresh.load_state_dict(state, strict=True)
    with torch.no_grad():
        restored = fresh(ids).detach().clone()
    assert torch.equal(expected, restored)


# ---------------------------------------------------------------------------
# 11. Low-precision RoPE cache follows the module dtype, independent of load order
# ---------------------------------------------------------------------------
def _rope_modules(model) -> list:
    return [m for m in model.modules() if type(m).__name__ == "RotaryEmbedding"]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("kind", SEVEN_KINDS)
def test_low_precision_rope_cache_follows_model_and_load_order(
    kind: str, dtype: torch.dtype, tmp_path: Path
) -> None:
    """Converting before or after ``load_state_dict`` must give identical logits.

    Reviewer repro: custom base 1000 -> low-precision model -> save.  Loading into a
    fresh instance *already* converted used to rebuild ``cos_cached``/``sin_cached``
    in float32 (via the restore-time ``set_base``), changing the logits.  The cache
    now follows the instance dtype on both conversion and ``set_base``.
    """
    ns, _source = _fresh_model(_small_bp(kind), f"rope_lowprec_{kind}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]().eval()
    model.set_rope_base(1000.0)
    model = model.to(dtype)
    ids = torch.randint(0, int(model.vocabulary()), (2, 8))
    with torch.no_grad():
        expected = model(ids).detach().clone()
    ropes = _rope_modules(model)
    assert ropes, f"{kind}: generated model has no RotaryEmbedding cache"
    for rope in ropes:
        assert rope.cos_cached.dtype == dtype and rope.sin_cached.dtype == dtype, (
            f"{kind}/{dtype}: RoPE cache did not follow the model dtype: "
            f"{rope.cos_cached.dtype} / {rope.sin_cached.dtype}"
        )

    checkpoint = tmp_path / f"rope_lowprec_{kind}_{dtype}.pt"
    torch.save(model.state_dict(), checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    convert_then_load = ns["WeaselLMModel"]().eval().to(dtype)
    convert_then_load.load_state_dict(state, strict=True)
    load_then_convert = ns["WeaselLMModel"]().eval()
    load_then_convert.load_state_dict(state, strict=True)
    load_then_convert = load_then_convert.to(dtype)

    with torch.no_grad():
        got_convert_then_load = convert_then_load(ids).detach().clone()
        got_load_then_convert = load_then_convert(ids).detach().clone()
    diff_a = (expected - got_convert_then_load).abs().max().item()
    diff_b = (expected - got_load_then_convert).abs().max().item()
    diff_ab = (got_convert_then_load - got_load_then_convert).abs().max().item()
    assert torch.equal(expected, got_convert_then_load), (
        f"{kind}/{dtype}: convert-then-load logits differ from pre-save, max|delta|={diff_a:.6g}"
    )
    assert torch.equal(expected, got_load_then_convert), (
        f"{kind}/{dtype}: load-then-convert logits differ from pre-save, max|delta|={diff_b:.6g}"
    )
    assert torch.equal(got_convert_then_load, got_load_then_convert), (
        f"{kind}/{dtype}: load order changed the logits, max|delta|={diff_ab:.6g}"
    )
    for fresh in (convert_then_load, load_then_convert):
        for rope in _rope_modules(fresh):
            assert rope.cos_cached.dtype == dtype and rope.sin_cached.dtype == dtype, (
                f"{kind}/{dtype}: restored RoPE cache lost the instance dtype: "
                f"{rope.cos_cached.dtype} / {rope.sin_cached.dtype}"
            )


def test_rope_cache_tracks_dtype_changes_after_construction() -> None:
    ns, _source = _fresh_model(_small_bp("llama"), "rope_apply_dtype")
    model = ns["WeaselLMModel"]().eval()
    rope = _rope_modules(model)[0]
    # Snapshot the exact fp32 cache to prove a dtype round-trip refreshes the values,
    # not merely re-casts the already-rounded low-precision cache back up.
    fp32_cache = rope.cos_cached.clone()
    for convert in (torch.float16, torch.bfloat16, torch.float32):
        model = model.to(dtype=convert)
        assert rope.cos_cached.dtype == convert and rope.sin_cached.dtype == convert, (
            f"to({convert}): cache dtype did not follow: "
            f"{rope.cos_cached.dtype} / {rope.sin_cached.dtype}"
        )
        assert rope.inv_freq.dtype == convert
    model = model.half()
    assert rope.cos_cached.dtype == torch.float16 and rope.sin_cached.dtype == torch.float16
    model = model.bfloat16()
    assert rope.cos_cached.dtype == torch.bfloat16 and rope.sin_cached.dtype == torch.bfloat16
    model = model.float()
    assert rope.cos_cached.dtype == torch.float32 and rope.sin_cached.dtype == torch.float32
    assert torch.equal(rope.cos_cached, fp32_cache), (
        "float() kept bf16-rounded cache values instead of refreshing from the base"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_set_rope_base_on_converted_model_preserves_cache_dtype(dtype: torch.dtype) -> None:
    ns, _source = _fresh_model(_small_bp("llama"), "rope_setbase_dtype")
    model = ns["WeaselLMModel"]().eval().to(dtype)
    model.set_rope_base(1000.0)
    for rope in _rope_modules(model):
        assert rope.cos_cached.dtype == dtype and rope.sin_cached.dtype == dtype, (
            f"{dtype}: set_rope_base rebuilt the cache in {rope.cos_cached.dtype}"
        )
    # Rebuild-then-convert and convert-then-rebuild must hold identical cache values.
    rebuilt_then_converted = ns["WeaselLMModel"]().eval()
    rebuilt_then_converted.set_rope_base(1000.0)
    rebuilt_then_converted = rebuilt_then_converted.to(dtype)
    for rebuilt, converted in zip(_rope_modules(model), _rope_modules(rebuilt_then_converted)):
        assert torch.equal(rebuilt.cos_cached, converted.cos_cached)
        assert torch.equal(rebuilt.sin_cached, converted.sin_cached)


def test_lazy_rope_caches_follow_converted_module_and_dtype_changes() -> None:
    from weasellm.compiler.codegen import _PREAMBLE

    ns: dict = {}
    exec(_PREAMBLE, ns)
    sdpa = ns["SDPA_Core"](
        dim=32, n_heads=4, n_kv_heads=4, rope_mode="self", rope_base=1000.0
    ).to(torch.bfloat16)
    q = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        out = sdpa(q, k, v)
    assert out.dtype == torch.bfloat16
    assert sdpa._rope.cos_cached.dtype == torch.bfloat16 and sdpa._rope.sin_cached.dtype == torch.bfloat16
    sdpa = sdpa.float()
    assert sdpa._rope.cos_cached.dtype == torch.float32 and sdpa._rope.sin_cached.dtype == torch.float32

    rope = ns["RoPENode"](n_heads=2, max_seq_len=32, base=1000.0).to(torch.bfloat16)
    x = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        y = rope(x)
    assert y.dtype == torch.bfloat16
    assert rope._rope.cos_cached.dtype == torch.bfloat16 and rope._rope.sin_cached.dtype == torch.bfloat16
    rope = rope.float()
    assert rope._rope.cos_cached.dtype == torch.float32 and rope._rope.sin_cached.dtype == torch.float32
