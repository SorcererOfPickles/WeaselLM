"""P1 regression: MoD capacity is a target, not the measured compute ratio.

With ``causal_threshold`` every token is gated independently, so a layer can route
3.125% of its tokens while another routes 98.4375% (mean 49.02% in the review) even
though the target capacity is 50%.  The ledger and the Wind Tunnel must therefore report
**per-layer measured activation** plus the compute/FLOPs effect -- never equate the
target capacity with actual compute.  The per-layer numbers are persisted in
``wind_tunnel/last_run.json`` and shown in the results panel and the ledger.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset


def _ffn_mod_blueprint(resolved: bool = False):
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
    # Export needs the *unresolved* $vars so the proxy can downscale the vocabulary;
    # ledger/bench checks use the resolved full blueprint.
    return resolve_blueprint(bp).blueprint if resolved else bp


def test_ledger_reports_per_layer_target_and_flops_basis() -> None:
    bp = _ffn_mod_blueprint(resolved=True)
    inf = infer_shapes_and_ledger(bp, analyze_dag(bp))
    ledger = inf.ledger
    assert len(ledger.mod_layers) == 4, ledger.mod_layers
    for row in ledger.mod_layers:
        assert row.target_capacity == pytest.approx(0.5)
        assert row.scope == "ffn_only"
        assert row.inner_params and row.inner_params > 0
        assert row.flops_dense > 0
        assert row.flops_at_target == pytest.approx(row.flops_dense * 0.5, rel=1e-6)
    # The MoD FLOPs are an ESTIMATE keyed to the target, with the caveat in the detail.
    # One mark per module definition (the four instances share the same FLOPs row above).
    mod_marks = [
        ms for ms in ledger.module_stats
        if ms.field == "flops" and "MoD target capacity" in (ms.stat.detail or "")
    ]
    assert mod_marks
    assert all("not the measured activation rate" in ms.stat.detail for ms in mod_marks)
    assert ledger.flops_stat.kind != "exact", "target-capacity FLOPs must not be claimed exact"


def test_bench_measures_each_layer_and_prints_per_layer_rates(tmp_path: Path, monkeypatch, capsys) -> None:
    export_blueprint(_ffn_mod_blueprint(), tmp_path)
    wt = tmp_path / "wind_tunnel"
    monkeypatch.syspath_prepend(str(wt))
    spec = importlib.util.spec_from_file_location("bench_capacity_probe", wt / "bench.py")
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)

    vocab = int(json.loads((wt / "baseline_spec.json").read_text(encoding="utf-8"))["vocab_size"])
    train_batches, val_batches = bench._build_batches(
        vocab_size=vocab, batch_size=2, seq_len=16, seed=42, total_steps=2, val_steps=2,
        synthetic=True,
    )
    bench._set_seed(0)
    model = bench.WeaselLMModel()
    layer_report: list[dict] = []
    bench.evaluate_model(model, val_batches, torch.device("cpu"), layer_report=layer_report)
    printed = capsys.readouterr().out
    assert "mod_layer_rates=" in printed
    assert "mod_layer_capacities=" in printed
    assert len(layer_report) == 4, layer_report
    for row in layer_report:
        assert row["target_capacity"] == pytest.approx(0.5)
        assert 0.0 <= row["actual_rate"] <= 1.0
        assert row["dense_flops_per_token"] > 0
        assert row["target_flops_per_token"] == pytest.approx(
            row["dense_flops_per_token"] * row["target_capacity"], rel=1e-6
        )
        assert row["actual_flops_per_token"] == pytest.approx(
            row["dense_flops_per_token"] * row["actual_rate"], rel=1e-6
        )
    # The aggregate rate is the token-weighted mean, and the per-layer rates are parseable.
    from weasellm.ui.state import AppState

    rates = AppState.parse_mod_layer_rates(printed)
    assert len(rates) == 4
    assert float(AppState.parse_mod_active_rate(printed)) == pytest.approx(
        sum(row["actual_rate"] for row in layer_report) / len(layer_report), abs=5e-4
    )


def test_last_run_payload_carries_per_layer_activation(tmp_path: Path) -> None:
    from weasellm.ui.state import AppState

    state = AppState()
    state.blueprint = _ffn_mod_blueprint()
    state.recompute()
    layer = {
        "name": "layers.ffn",
        "target_capacity": 0.5,
        "actual_rate": 0.03125,
        "dense_flops_per_token": 10000,
        "target_flops_per_token": 5000,
        "actual_flops_per_token": 312,
        "routing_mode": "causal_threshold",
    }
    state.wt_result = {
        "event": "summary",
        "mod": {
            "routing_mode": "causal_threshold",
            "per_layer": [layer],
            "mean_actual_rate": 0.03125,
            "mean_target_capacity": 0.5,
            "target_to_actual_ratio": 0.0625,
            "compute_effect": {"actual_flops_per_token": 312, "target_flops_per_token": 5000},
            "caveat": "target capacity is a schedule knob, not the compute ratio",
        },
    }
    payload = state._wind_tunnel_results_payload("completed")
    activation = payload["mod_activation"]
    assert activation["active"] is True
    assert activation["source"] == "bench_summary"
    assert activation["per_layer"][0]["actual_rate"] == pytest.approx(0.03125)
    assert activation["target_to_actual_ratio"] == pytest.approx(0.0625)
    assert "schedule knob" in activation["caveat"]

    state.bench_log_path = tmp_path / "wind_tunnel" / "bench_log.jsonl"
    path = state.write_wind_tunnel_results("completed")
    assert path is not None and path.is_file()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["mod_activation"]["per_layer"][0]["actual_rate"] == pytest.approx(0.03125)


def test_stdout_only_run_still_persists_per_layer_rates(tmp_path: Path) -> None:
    """An older bundle prints the per-layer line but writes no ``mod`` summary block."""
    from weasellm.ui.state import AppState

    state = AppState()
    state.mod_layer_rates = [0.03125, 0.984375]
    state.mod_layer_details = [
        {"name": "layer 1", "actual_rate": 0.03125},
        {"name": "layer 2", "actual_rate": 0.984375},
    ]
    activation = state._wind_tunnel_results_payload("completed")["mod_activation"]
    assert activation["active"] is True
    assert activation["source"] == "stdout"
    assert [round(row["actual_rate"], 6) for row in activation["per_layer"]] == [0.03125, 0.984375]
    assert activation["mean_actual_rate"] == pytest.approx((0.03125 + 0.984375) / 2)

