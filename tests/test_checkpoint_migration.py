"""Tests for native -> materialized L3 checkpoint migration."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from weasellm.compiler.checkpoint_migration import (
    L3_PARAM_RENAMES,
    CheckpointMigrationError,
    build_key_map,
    migrate_state_dict,
    migrate_training_checkpoint,
    optimizer_state_migration_supported,
)
from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets import build_llama_preset, build_selectively_tied_preset
from weasellm.schema import ArchBlueprint
from weasellm.ui.state import AppState


def _load_generated(model_py: str, tmp_path: Path, name: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{name}.py"
    path.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compile_model(bp: ArchBlueprint, tmp_path: Path, name: str):
    resolved = resolve_blueprint(bp)
    dag = analyze_dag(resolved.blueprint)
    errors = [d for d in dag.diagnostics if d.level == "error"]
    assert errors == []
    artifacts = generate_pytorch(resolved.blueprint, dag)
    return _load_generated(artifacts.model_py, tmp_path, name).WeaselLMModel()


def _materialize_attention(bp: ArchBlueprint) -> ArchBlueprint:
    """Persist an editable L3 graph for ``llama_block.attn`` (the UI conversion path)."""
    state = AppState()
    state.blueprint = copy.deepcopy(bp)
    key = state.materialize_l3_graph("llama_block", "attn")
    assert key == "llama_block.attn"
    return state.blueprint


def _enable_all_sdpa_params(bp: ArchBlueprint) -> None:
    """Turn on every Attention flag that puts a parameter inside SDPA_Core."""
    for subgraph in bp.subgraphs.values():
        for node in subgraph.nodes:
            if node.type == "Attention":
                node.params["qk_norm"] = True
                node.params["value_residual"] = True


@pytest.fixture(scope="module")
def llama_case(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """Native llama (all SDPA params enabled), its checkpoint, and the materialized twin."""
    bp = build_llama_preset()
    _enable_all_sdpa_params(bp)
    native = _compile_model(bp, tmp_path_factory.mktemp("native_llama"), "native_llama")
    native.eval()
    old_state = native.state_dict()

    generator = torch.Generator().manual_seed(1234)
    x = torch.randint(0, bp.global_config.vocab_size, (2, 16), generator=generator)
    with torch.no_grad():
        logits_before = native(x).clone()

    materialized_bp = _materialize_attention(bp)
    materialized = _compile_model(
        materialized_bp, tmp_path_factory.mktemp("materialized_llama"), "materialized_llama"
    )
    materialized.eval()
    report = migrate_state_dict(old_state, materialized, strict=True)
    with torch.no_grad():
        logits_after = materialized(x).clone()

    return SimpleNamespace(
        blueprint=bp,
        old_state=old_state,
        native=native,
        materialized=materialized,
        report=report,
        x=x,
        logits_before=logits_before,
        logits_after=logits_after,
    )


def test_native_llama_checkpoint_migrates_into_materialized_l3(llama_case: SimpleNamespace) -> None:
    report = llama_case.report
    assert report.ok is True
    assert report.missing == []
    assert report.unexpected == []
    assert report.shape_mismatches == []
    assert report.dtype_mismatches == []
    assert report.unchanged > 0
    assert report.shared_params_checked >= 1

    # The rules themselves are the empirically-derived SDPA_Core nesting.
    assert L3_PARAM_RENAMES == {
        "SDPA_Core": {
            "lam_v": "lam_v",
            "q_norm.weight": "q_norm.weight",
            "k_norm.weight": "k_norm.weight",
        }
    }
    renamed = dict(report.renamed)
    n_layers = llama_case.blueprint.global_config.n_layers
    assert len(report.renamed) == 3 * n_layers
    for layer in range(n_layers):
        prefix = f"layers.{layer}.attn"
        assert renamed[f"{prefix}.lam_v"] == f"{prefix}.sdpa.lam_v"
        assert renamed[f"{prefix}.q_norm.weight"] == f"{prefix}.sdpa.q_norm.weight"
        assert renamed[f"{prefix}.k_norm.weight"] == f"{prefix}.sdpa.k_norm.weight"
        # q/k/v/o projections are siblings and must not move.
        assert f"{prefix}.q_proj.weight" not in renamed
        assert f"{prefix}.o_proj.weight" not in renamed

    key_map = build_key_map(llama_case.old_state, llama_case.materialized)
    expected = "layers.0.attn.sdpa.lam_v"
    assert key_map["layers.0.attn.lam_v"] == expected
    # The map covers the converted namespace, including unchanged projection names.
    assert key_map["layers.0.attn.q_proj.weight"] == "layers.0.attn.q_proj.weight"


def test_logits_are_bitwise_identical_after_migration(llama_case: SimpleNamespace) -> None:
    # atol=0: migration must not perturb the math at all.
    assert torch.equal(llama_case.logits_before, llama_case.logits_after)
    assert (llama_case.logits_before - llama_case.logits_after).abs().max().item() == 0.0


def test_shape_mismatch_raises_and_never_silently_passes(llama_case: SimpleNamespace) -> None:
    tampered = dict(llama_case.old_state)
    tampered["layers.0.attn.lam_v"] = torch.zeros(4)
    with pytest.raises(CheckpointMigrationError) as excinfo:
        migrate_state_dict(tampered, llama_case.materialized, strict=True)
    report = excinfo.value.report
    assert report is not None
    assert report.ok is False
    assert any(mismatch[0] == "layers.0.attn.lam_v" for mismatch in report.shape_mismatches)
    # The failed migration must not have partially loaded the tampered tensor.
    assert not torch.equal(
        llama_case.materialized.state_dict()["layers.0.attn.sdpa.lam_v"], torch.zeros(4)
    )


def test_shared_parameter_identity_is_preserved(
    tmp_path: Path,
) -> None:
    bp = build_selectively_tied_preset()
    bp.global_config.d_model = 64
    bp.global_config.n_heads = 8
    bp.global_config.n_kv_heads = 2
    bp.global_config.n_layers = 4
    bp.global_config.vocab_size = 256
    bp.global_config.max_seq_len = 64
    _enable_all_sdpa_params(bp)

    native = _compile_model(bp, tmp_path / "native_tied", "native_tied")
    old_state = native.state_dict()
    materialized = _compile_model(
        _materialize_attention(bp), tmp_path / "materialized_tied", "materialized_tied"
    )
    report = migrate_state_dict(old_state, materialized, strict=True)
    assert report.ok is True
    assert report.shared_params_checked >= 4  # embed/lm_head + 3 repeat-shared FFN weights

    # The migrated model still binds the repeat-shared SwiGLU weights to one Parameter.
    for attr in ("gate_proj", "up_proj", "down_proj"):
        first = getattr(materialized.layers[0].ffn, attr).weight
        second = getattr(materialized.layers[1].ffn, attr).weight
        assert first is second
        assert torch.equal(first, getattr(native.layers[0].ffn, attr).weight)

    # `is` on the state dict holds when parameters are returned (keep_vars=True);
    # a normal state_dict exposes the same storage for both tied names.
    kept = materialized.state_dict(keep_vars=True)
    assert kept["layers.0.ffn.gate_proj.weight"] is kept["layers.1.ffn.gate_proj.weight"]
    plain = materialized.state_dict()
    assert (
        plain["layers.0.ffn.gate_proj.weight"].data_ptr()
        == plain["layers.1.ffn.gate_proj.weight"].data_ptr()
    )


def test_unconverted_checkpoint_is_a_noop(llama_case: SimpleNamespace) -> None:
    report = migrate_state_dict(llama_case.old_state, llama_case.native, strict=True)
    assert report.renamed == []
    assert report.missing == []
    assert report.unexpected == []
    assert report.ok is True
    assert build_key_map(llama_case.old_state, llama_case.native) == {}


def test_optimizer_state_restore_is_explicitly_unsupported(llama_case: SimpleNamespace) -> None:
    assert optimizer_state_migration_supported() is False
    checkpoint = {"model_state_dict": llama_case.old_state, "optimizer": {"state": {}}}
    with pytest.raises(NotImplementedError) as excinfo:
        migrate_training_checkpoint(checkpoint, llama_case.materialized)
    message = str(excinfo.value).lower()
    assert "optimizer state" in message
    assert "not supported" in message
    assert "restart training" in message
