"""RC2 follow-up: ``ProxyScaleConfig.lock`` pins proxy fields to the original model.

A locked field is never auto-scaled and never silently rounded: incompatible locks raise
``ProxyScaleLockError``.  The locked set is recorded in ``architecture.json`` and in the
proxy fidelity report so a locked run can never be mistaken for an auto-scaled one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from weasellm.compiler.proxy_scale import (
    ProxyScaleLockError,
    build_proxy_blueprint,
    normalize_proxy_scale,
    normalized_proxy_scale,
)
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.main import export_blueprint
from weasellm.presets import build_llama_preset
from weasellm.schema import ProxyScaleConfig
from weasellm.ui.state import build_proxy_fidelity_report


def _locked_llama(*locks: str):
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 16_000, 768, 12, 3
    gc.n_layers = 8
    gc.proxy_scale.lock = tuple(locks)
    return bp


def test_locked_fields_keep_the_original_values_through_resolve() -> None:
    bp = _locked_llama("vocab_size", "d_model", "n_heads", "n_kv_heads", "layer_ratio")
    proxy = build_proxy_blueprint(bp)
    gc = proxy.global_config

    assert gc.vocab_size == 16_000
    assert gc.d_model == 768
    assert gc.n_heads == 12
    assert gc.n_kv_heads == 3
    # Locking layer_ratio means full depth (the original has no ratio).
    assert proxy.graph.nodes  # resolved graph exists
    repeat = next(node for node in proxy.graph.nodes if node.type == "Repeat")
    assert int(repeat.params["times"]) == 8

    # The actual attention module resolves to the locked head geometry too.
    attn = next(
        node for node in proxy.subgraphs["llama_block"].nodes if node.type == "Attention"
    )
    assert int(attn.params["dim"]) == 768
    assert int(attn.params["n_heads"]) == 12
    assert int(attn.params["n_kv_heads"]) == 3


def test_locked_heads_survive_resolve_with_auto_width() -> None:
    """The documented example: ``lock=("n_heads", "n_kv_heads")`` preserves head counts."""
    bp = build_llama_preset()  # 1024 / 16 / 4, proxy width 256
    bp.global_config.proxy_scale.lock = ("n_heads", "n_kv_heads")

    proxy = build_proxy_blueprint(bp)
    assert proxy.global_config.d_model == 256  # width still auto-scales
    assert proxy.global_config.n_heads == 16
    assert proxy.global_config.n_kv_heads == 4

    resolved = resolve_blueprint(bp, proxy=True).blueprint
    assert resolved.global_config.n_heads == 16
    assert resolved.global_config.n_kv_heads == 4


def test_unlocked_normalization_is_unchanged() -> None:
    bp = build_llama_preset()
    ps = normalized_proxy_scale(bp)
    assert ps.lock == ()
    assert (ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads) == (4096, 256, 4, 1)
    assert ps.layer_ratio == 0.25


def test_incompatible_locked_width_and_heads_raise() -> None:
    # 768 is not divisible by 10: refuse instead of rounding the proxy width.
    bp = build_llama_preset()
    bp.global_config.d_model, bp.global_config.n_heads, bp.global_config.n_kv_heads = 768, 10, 5
    bp.global_config.proxy_scale.lock = ("d_model", "n_heads", "n_kv_heads")
    with pytest.raises(ProxyScaleLockError) as excinfo:
        build_proxy_blueprint(bp)
    message = str(excinfo.value)
    assert "not divisible" in message
    assert "768" in message and "10" in message
    assert "Refusing" in message

    with pytest.raises(ProxyScaleLockError):
        normalized_proxy_scale(bp)


def test_locked_kv_heads_must_match_the_preserved_gqa_ratio() -> None:
    bp = build_llama_preset()  # 16:4 == 4:1; proxy n_heads=4 derives 1 KV head
    bp.global_config.proxy_scale.lock = ("n_kv_heads",)
    with pytest.raises(ProxyScaleLockError) as excinfo:
        build_proxy_blueprint(bp)
    message = str(excinfo.value)
    assert "n_kv_heads=4" in message
    assert "would derive n_kv_heads=1" in message
    assert "refusing" in message.lower()


def test_unknown_lock_field_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown field"):
        ProxyScaleConfig(lock=("bogus",))
    # A config built before this validation (e.g. an old .loom) is still refused at
    # normalization time with the same actionable message.
    bp = build_llama_preset()
    bp.global_config.proxy_scale.lock = ("bogus",)
    with pytest.raises(ProxyScaleLockError, match="unknown field"):
        normalized_proxy_scale(bp)


def test_lock_is_recorded_in_architecture_and_fidelity_report(tmp_path: Path) -> None:
    bp = build_llama_preset()
    bp.global_config.proxy_scale.lock = ("n_heads", "n_kv_heads")
    out = tmp_path / "bundle"
    export_blueprint(bp, out)

    architecture = json.loads((out / "architecture.json").read_text(encoding="utf-8"))
    assert architecture["global_config"]["proxy_scale"]["lock"] == ["n_heads", "n_kv_heads"]

    report = build_proxy_fidelity_report(bp)
    rows = {row["key"]: row for row in report["rows"]}
    assert rows["lock"]["display"] == "LOCKED: n_heads, n_kv_heads"
    assert report["lock"] == ["n_heads", "n_kv_heads"]
    assert report["lock_note"] is None

    # No lock -> no extra row (default fidelity schema unchanged), but a note says so.
    plain = build_proxy_fidelity_report(build_llama_preset())
    assert "lock" not in {row["key"] for row in plain["rows"]}
    assert plain["lock_note"] == "LOCKED: none (all proxy fields auto-scaled)"
    assert plain["lock"] == []


def test_exported_architecture_keeps_the_lock_after_normalization(tmp_path: Path) -> None:
    bp = _locked_llama("d_model", "n_heads", "n_kv_heads")
    normalized = normalize_proxy_scale(bp)
    assert normalized.global_config.proxy_scale.lock == ("d_model", "n_heads", "n_kv_heads")
    # The original project is not mutated by normalization.
    assert bp.global_config.proxy_scale.lock == ("d_model", "n_heads", "n_kv_heads")
