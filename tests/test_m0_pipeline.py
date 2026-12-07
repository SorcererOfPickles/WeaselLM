"""End-to-end M0 vertical slice tests for the Llama preset."""

from __future__ import annotations

import ast
from pathlib import Path

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint, solve_analytical_baseline
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset


def test_m0_llama_full_pipeline() -> None:
    bp = build_llama_preset()
    resolved = resolve_blueprint(bp, proxy=False)
    assert not resolved.diagnostics

    dag = analyze_dag(resolved.blueprint)
    assert not dag.diagnostics
    assert dag.total_residual_layers == 16

    inf = infer_shapes_and_ledger(resolved.blueprint, dag)
    assert not inf.diagnostics
    assert inf.ledger.body_params > 0
    assert inf.ledger.embed_head_params > 0
    assert inf.ledger.total_params == inf.ledger.body_params + inf.ledger.embed_head_params

    artifacts = generate_pytorch(resolved.blueprint, dag)
    # Verify generated Python is syntactically valid
    ast.parse(artifacts.model_py)
    assert "class WeaselLMModel(nn.Module):" in artifacts.model_py
    assert "class Subgraph_LlamaBlock(nn.Module):" in artifacts.model_py
    assert "--dry-run" in artifacts.model_py


def test_m0_proxy_scaling_and_baseline_solver() -> None:
    bp = build_llama_preset()
    proxy_bp = build_proxy_blueprint(bp)
    dag = analyze_dag(proxy_bp)
    assert dag.total_residual_layers == 4  # 16 * 0.25

    inf = infer_shapes_and_ledger(proxy_bp, dag)
    assert not inf.diagnostics
    assert inf.ledger.embed_head_params < inf.ledger.body_params  # 4096 vocab doesn't eat budget

    baseline = solve_analytical_baseline(
        inf.ledger.active_body_params,
        inf.ledger.flops_per_token,
        proxy_bp,
    )
    rel_err = abs(baseline.body_params - inf.ledger.active_body_params) / inf.ledger.active_body_params
    assert rel_err < 0.05


def test_m0_export_bundle(tmp_path: Path) -> None:
    bp = build_llama_preset()
    export_blueprint(bp, tmp_path)
    assert (tmp_path / "architecture.json").exists()
    assert (tmp_path / "full_model" / "model.py").exists()
    assert (tmp_path / "full_model" / "config.json").exists()
    assert (tmp_path / "wind_tunnel" / "model_proxy.py").exists()
    assert (tmp_path / "wind_tunnel" / "baseline_spec.json").exists()
