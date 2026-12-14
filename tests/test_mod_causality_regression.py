"""P0 regression: Mixture-of-Depths routing must be causal on a training path.

The defect: a generated FFN-only-MoD ``model.py`` did not pass ``routing_mode`` into
``MoDWrapper``, so the wrapper silently used ``legacy`` -- a top-k over the **whole
sequence**, which lets future tokens decide which earlier tokens are processed.  The
reviewer measured a prefix-logit error of 0.412273 with ``legacy`` versus 8.05e-7 with
``causal_threshold``.

These tests are deliberately end-to-end (export -> import -> forward) for the full model
and the Wind Tunnel proxy, in **train** mode (the mode the bug affected).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from weasellm.compiler.codegen import (
    assert_mod_routing_is_causal,
    generate_pytorch,
    mod_causality_findings,
)
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.migration import migrate_legacy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset
from weasellm.schema import ArchBlueprint

SEQ = 40


def _ffn_mod_blueprint() -> ArchBlueprint:
    """A small FFN-only MoD project (the reported configuration)."""
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    gc.n_layers = 4
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 4
            node.params["scalable"] = False
            node.params["mod_capacity"] = 0.5
            node.params["mod_scope"] = "ffn_only"
    return bp


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("mod_causality")
    export_blueprint(_ffn_mod_blueprint(), root)
    spec = json.loads((root / "wind_tunnel" / "baseline_spec.json").read_text(encoding="utf-8"))
    return {
        "root": root,
        "full": _load(root / "full_model" / "model.py", "mod_causal_full"),
        "proxy": _load(root / "wind_tunnel" / "model_proxy.py", "mod_causal_proxy"),
        "proxy_vocab": int(spec["vocab_size"]),
    }


def _perturb_last_token(model, vocab: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    ids = torch.randint(0, vocab, (1, SEQ))
    assert ids.shape == (1, SEQ)
    ids2 = ids.clone()
    ids2[0, -1] = (ids[0, -1] + 1) % vocab
    model.train()  # the leak only exists on the training path
    with torch.no_grad():
        a = model(ids)
        b = model(ids2)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    return a, b


def _mod_wrappers(model) -> list:
    return [m for m in model.modules() if type(m).__name__ == "MoDWrapper"]


def _set_mod_mode(model, mode: str) -> int:
    count = 0
    for wrapper in _mod_wrappers(model):
        wrapper.routing_mode = mode
        count += 1
    return count


@pytest.mark.parametrize("variant", ["full", "proxy"])
def test_default_mod_model_prefix_logits_are_exactly_unchanged(exported, variant) -> None:
    """Perturbing the last of 40 tokens must change *only* the last position (0.0)."""
    vocab = 256 if variant == "full" else exported["proxy_vocab"]
    torch.manual_seed(3)
    model = exported[variant].WeaselLMModel()
    wrappers = _mod_wrappers(model)
    assert wrappers, "the FFN-only MoD project emitted no MoDWrapper"
    assert all(w.routing_mode == "causal_threshold" for w in wrappers), [
        w.routing_mode for w in wrappers
    ]

    logits_a, logits_b = _perturb_last_token(model, vocab, seed=0)
    prefix_delta = (logits_a[:, :-1] - logits_b[:, :-1]).abs().max().item()
    last_delta = (logits_a[:, -1] - logits_b[:, -1]).abs().max().item()
    assert prefix_delta == 0.0, f"{variant}: future token leaked into the prefix (max {prefix_delta})"
    assert last_delta > 0.0, f"{variant}: the perturbation changed nothing (vacuous test)"


@pytest.mark.parametrize("variant", ["full", "proxy"])
def test_legacy_routing_does_leak_so_the_regression_test_is_not_vacuous(exported, variant) -> None:
    """The same input under the old default must leak -- proof the check can fail."""
    vocab = 256 if variant == "full" else exported["proxy_vocab"]
    torch.manual_seed(3)
    model = exported[variant].WeaselLMModel()
    assert _set_mod_mode(model, "legacy") > 0
    logits_a, logits_b = _perturb_last_token(model, vocab, seed=0)
    prefix_delta = (logits_a[:, :-1] - logits_b[:, :-1]).abs().max().item()
    assert prefix_delta > 0.0, (
        f"{variant}: legacy routing produced an identical prefix; the leakage test would "
        "pass for the wrong reason"
    )
    _set_mod_mode(model, "causal_threshold")


def test_generated_sources_name_the_causal_mode_and_never_default_to_legacy(exported) -> None:
    for variant in ("full", "proxy"):
        rel = (
            Path("full_model") / "model.py"
            if variant == "full"
            else Path("wind_tunnel") / "model_proxy.py"
        )
        source = (exported["root"] / rel).read_text(encoding="utf-8")
        mod_lines = [
            ln.strip()
            for ln in source.splitlines()
            if "MoDWrapper(" in ln and not ln.strip().startswith("class ")
        ]
        assert mod_lines, f"{variant}: no MoDWrapper line in the generated source"
        assert all("routing_mode='causal_threshold'" in ln for ln in mod_lines), mod_lines
        assert "routing_mode='legacy'" not in source


def test_migration_upgrades_old_blueprints_and_keeps_explicit_legacy_visible() -> None:
    old = _ffn_mod_blueprint()
    assert "routing_mode" not in next(n for n in old.graph.nodes if n.type == "Repeat").params
    migrated, diagnostics = migrate_legacy_blueprint(old)
    repeat = next(n for n in migrated.graph.nodes if n.type == "Repeat")
    assert repeat.params["routing_mode"] == "causal_threshold"
    assert any("routing_mode" in d.message and "leak" in d.message for d in diagnostics)

    explicit = _ffn_mod_blueprint()
    next(n for n in explicit.graph.nodes if n.type == "Repeat").params["routing_mode"] = "legacy"
    kept, warnings = migrate_legacy_blueprint(explicit)
    assert next(n for n in kept.graph.nodes if n.type == "Repeat").params["routing_mode"] == "legacy"
    assert any("refuse" in d.message.lower() or "refused" in d.message.lower() for d in warnings)


def test_old_blueprint_export_uses_the_causal_router_not_legacy(tmp_path: Path) -> None:
    """The whole chain: a legacy-form project exports a causal wrapper."""
    old = _ffn_mod_blueprint()  # no routing_mode at all
    export_blueprint(old, tmp_path)
    source = (tmp_path / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "routing_mode='causal_threshold'" in source
    assert "routing_mode='legacy'" not in source


def test_export_and_wind_tunnel_refuse_explicit_legacy_with_node_param_value_reason(
    tmp_path: Path,
) -> None:
    legacy = _ffn_mod_blueprint()
    next(n for n in legacy.graph.nodes if n.type == "Repeat").params["routing_mode"] = "legacy"
    findings = mod_causality_findings(legacy)
    assert findings and findings[0]["parameter"] == "routing_mode"
    assert findings[0]["value"] == "legacy"
    assert "leak" in findings[0]["reason"]
    with pytest.raises(ValueError) as excinfo:
        assert_mod_routing_is_causal(legacy)
    message = str(excinfo.value)
    assert "legacy" in message and "routing_mode" in message and "leak" in message
    assert "layers" in message  # the node id
    with pytest.raises(ValueError):
        export_blueprint(legacy, tmp_path / "refused")
    assert not (tmp_path / "refused" / "full_model" / "model.py").exists()

    # Explicit inference-only opt-in: emitted and labelled, never silent.
    export_blueprint(legacy, tmp_path / "inference_only", allow_legacy_mod=True)
    source = (tmp_path / "inference_only" / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "routing_mode='legacy'" in source
    assert "INFERENCE-ONLY" in source


def test_wind_tunnel_blocker_refuses_legacy() -> None:
    from weasellm.ui.state import AppState

    state = AppState()
    state.blueprint = _ffn_mod_blueprint()
    state.recompute()
    assert state.wind_tunnel_blocker() is None
    next(n for n in state.blueprint.graph.nodes if n.type == "Repeat").params["routing_mode"] = "legacy"
    state.recompute()
    blocker = state.wind_tunnel_blocker()
    assert blocker is not None
    assert "routing_mode" in blocker and "legacy" in blocker and "leak" in blocker.lower()
    # The static ledger also carries a visible warning naming the node.
    assert any(
        d.level == "warn" and "routing_mode" in d.message
        for d in state.inf_full.diagnostics
    )


def test_ffn_only_repeat_mode_reaches_every_swiglu_wrapper(tmp_path: Path) -> None:
    """The Repeat schedules the FFN wrappers; its mode must reach all of them."""
    bp = _ffn_mod_blueprint()
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["routing_mode"] = "causal_threshold"
    resolved = resolve_blueprint(bp)
    art = generate_pytorch(resolved.blueprint, analyze_dag(resolved.blueprint))
    wrappers = [
        ln.strip() for ln in art.model_py.splitlines()
        if "MoDWrapper(" in ln and "residual_inner=False" in ln
    ]
    assert wrappers, "no per-SwiGLU MoDWrapper was emitted"
    assert all("routing_mode='causal_threshold'" in ln for ln in wrappers), wrappers
