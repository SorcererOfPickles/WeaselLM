"""RC2 follow-up: equal-FLOPs comparison must use the ledger estimator.

The Wind Tunnel's ``--compare-mode flops`` may only claim "equal FLOPs" while also
recording *how* those FLOPs were estimated and how far the integer solution missed.
These tests pin the solver to ``shape_infer``'s ledger (not a private formula), require
an explicit refusal when no solution exists, and check the exported summary fields.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import (
    FLOPS_BASIS,
    FLOPS_MATCH_TOLERANCE,
    BaselineSolverError,
    build_proxy_blueprint,
    measure_llama_baseline,
    solve_analytical_baseline,
)
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_photon_preset,
)


def _proxy_ledger(builder):
    proxy = build_proxy_blueprint(builder())
    inf = infer_shapes_and_ledger(proxy, analyze_dag(proxy))
    return proxy, inf.ledger


@pytest.mark.parametrize(
    "builder",
    [build_llama_preset, build_photon_preset, build_looped_preset],
    ids=["llama", "photon", "looped"],
)
def test_flops_solver_matches_proxy_ledger_within_tolerance(builder) -> None:
    proxy, ledger = _proxy_ledger(builder)
    target = int(ledger.flops_per_token)
    spec = solve_analytical_baseline(
        ledger.active_body_params, target, proxy, mode="flops"
    )

    relative = abs(spec.flops_per_token - target) / target
    assert relative <= FLOPS_MATCH_TOLERANCE
    assert spec.match_mode == "flops"
    # The residual is reported, not rounded away.
    assert spec.match_error == pytest.approx(relative, rel=1e-12, abs=1e-12)
    # The basis that was actually used is recorded on the spec.
    assert spec.flops_basis == FLOPS_BASIS
    assert "flops_per_token" in spec.flops_basis
    assert "attention" in spec.flops_basis.lower()

    # The reported FLOPs are shape_infer's measurement of the *solved* baseline, so the
    # baseline in bench.py and the solver cannot drift onto different estimators.
    body, total, flops = measure_llama_baseline(
        spec.vocab_size,
        spec.d_model,
        spec.n_layers,
        spec.n_heads,
        spec.n_kv_heads,
        proxy.global_config.max_seq_len,
        spec.ffn_mult,
    )
    assert (body, total, flops) == (
        spec.body_params,
        spec.total_params,
        spec.flops_per_token,
    )


def test_flops_solver_refuses_when_no_solution_exists() -> None:
    proxy, ledger = _proxy_ledger(build_llama_preset)

    # A target below the smallest Llama baseline (which still pays the LM-head matmul)
    # has no solution: refuse with a clear message instead of silently mismatching.
    with pytest.raises(BaselineSolverError) as excinfo:
        solve_analytical_baseline(ledger.active_body_params, 1, proxy, mode="flops")
    message = str(excinfo.value)
    assert "FLOPs/token" in message
    assert "Refusing" in message
    assert "1" in message

    # An absurd target would need an unbounded depth: also refused.
    with pytest.raises(BaselineSolverError):
        solve_analytical_baseline(
            ledger.active_body_params, ledger.flops_per_token * 10**6, proxy, mode="flops"
        )


def test_flops_mode_rejects_unknown_mode() -> None:
    proxy, ledger = _proxy_ledger(build_llama_preset)
    with pytest.raises(ValueError, match="unknown baseline compare mode"):
        solve_analytical_baseline(
            ledger.active_body_params, ledger.flops_per_token, proxy, mode="params"
        )


def test_generated_bench_flops_summary_records_basis_and_error(tmp_path: Path) -> None:
    """The exported summary carries ``flops_basis`` + relative ``match_error``."""
    out = tmp_path / "bundle"
    export_blueprint(build_llama_preset(), out)
    wind_tunnel = out / "wind_tunnel"
    log = tmp_path / "flops.jsonl"

    run = subprocess.run(
        [
            sys.executable,
            "bench.py",
            "--synthetic",
            "--max_tokens",
            "64",
            "--seq_len",
            "8",
            "--batch_size",
            "1",
            "--seeds",
            "42",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--compare-mode",
            "flops",
            "--log_jsonl",
            str(log),
        ],
        cwd=wind_tunnel,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, (run.stdout, run.stderr)
    assert "flops basis:" in run.stdout.lower()

    records = [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summaries = [record for record in records if record.get("event") == "summary"]
    assert len(summaries) == 1
    summary = summaries[0]

    assert summary["compare_mode"] == "flops"
    assert summary["compare_label"] == "EQUAL FLOPs"
    assert summary["match_mode"] == "flops"
    assert summary["flops_basis"] == FLOPS_BASIS
    assert isinstance(summary["match_error"], float)
    assert 0.0 <= summary["match_error"] <= FLOPS_MATCH_TOLERANCE

    flops_match = summary["flops_match"]
    assert flops_match["basis"] == "flops"
    assert flops_match["kind"] == "estimated"
    assert flops_match["target"] > 0 and flops_match["actual"] > 0
    assert flops_match["error"] <= FLOPS_MATCH_TOLERANCE
    assert flops_match["error"] == pytest.approx(summary["match_error"], rel=1e-12)

    proxy_model, baseline_model = summary["models"]
    assert proxy_model["flops_per_token"] == flops_match["target"]
    assert baseline_model["flops_per_token"] == flops_match["actual"]
    assert baseline_model["param_match"] is None
    assert baseline_model["flops_match"]["error"] <= FLOPS_MATCH_TOLERANCE

    # The exported bundle records the estimator's context length too (the quadratic term
    # is computed at max_seq_len, not at the training --seq_len).
    spec = json.loads((wind_tunnel / "baseline_spec.json").read_text(encoding="utf-8"))
    assert spec["max_seq_len"] == 4096
    assert spec["flops_basis"] == FLOPS_BASIS

    # The exported template solver's number must agree with the ledger measurement of the
    # same solved Llama shape (the standalone script cannot import shape_infer, so the
    # closed form is pinned here against the real estimator).
    import importlib.util

    old_path = list(sys.path)
    sys.path.insert(0, str(wind_tunnel))
    try:
        module_spec = importlib.util.spec_from_file_location("rc2flops_bench", wind_tunnel / "bench.py")
        assert module_spec is not None and module_spec.loader is not None
        template_bench = importlib.util.module_from_spec(module_spec)
        sys.modules["rc2flops_bench"] = template_bench
        module_spec.loader.exec_module(template_bench)
    finally:
        sys.path[:] = old_path

    template_spec = template_bench.solve_baseline_spec(
        flops_match["target"], "flops", spec["vocab_size"], spec["max_seq_len"]
    )
    assert template_spec["flops_per_token"] == flops_match["actual"]
    assert template_spec["match_error"] == pytest.approx(summary["match_error"], rel=1e-12)
    body, total, flops = measure_llama_baseline(
        spec["vocab_size"],
        template_spec["d_model"],
        template_spec["n_layers"],
        template_spec["n_heads"],
        template_spec["n_kv_heads"],
        spec["max_seq_len"],
        template_spec["ffn_mult"],
    )
    assert flops == template_spec["flops_per_token"]


def test_gui_offers_flops_mode_and_renders_residual_and_basis() -> None:
    """The Comparison combo exposes the mode and the panel shows err + basis."""
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.state import AppState

    def walk_texts(tag: str) -> list[str]:
        texts: list[str] = []

        def walk(node) -> None:
            for child in dpg.get_item_children(node, 1) or []:
                if dpg.get_item_type(child).endswith("mvText"):
                    try:
                        texts.append(str(dpg.get_value(child)))
                    except Exception:  # noqa: BLE001 - item mid-rebuild
                        pass
                walk(child)

        walk(tag)
        return texts

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        items = list(dpg.get_item_configuration("wt_compare_combo")["items"])
        assert "EQUAL FLOPs" in items

        dpg.set_value("wt_compare_combo", "EQUAL FLOPs")
        callback = dpg.get_item_configuration("wt_compare_combo")["callback"]
        assert callback is not None
        dpg.run_callbacks([(callback, "wt_compare_combo", "EQUAL FLOPs", None)])
        assert state.wt_compare_mode == "flops"

        state.wt_status = "COMPLETED"
        state.wt_result = {
            "event": "summary",
            "mode": "synthetic",
            "compare_mode": "flops",
            "compare_label": "EQUAL FLOPs",
            "match_mode": "flops",
            "match_error": 0.008,
            "flops_basis": FLOPS_BASIS,
            "equal_tokens": True,
            "seeds": [42],
            "vocab_size": 4096,
            "execution": {
                "device": "cpu", "device_name": "test-cpu", "dtype": "fp32",
                "autocast": False, "autocast_dtype": None, "grad_scaler": False,
                "capability": None, "notes": [],
            },
            "models": [{
                "model": "Proxy", "body_params": 1000, "body_params_kind": "exact",
                "total_params": 2000, "total_params_kind": "exact",
                "flops_per_token": 28_000_000, "flops_per_token_kind": "estimated",
                "val_loss": 1.0, "val_ppl": 2.0, "tokens_per_sec": 10,
                "effective_tokens": 64, "peak_vram_mb": None, "elapsed_s": 0.1,
            }],
        }
        tags["refresh_all"]()
        results_text = " | ".join(walk_texts("wt_results_group"))
        assert "COMPARE: flops (err 0.8%)" in results_text
        assert "FLOPs BASIS:" in results_text
        assert "ledger flops_per_token" in results_text
        # The small-model disclaimer is bilingual and carries the parameter ratio.
        assert "代理规模结论" in results_text
        assert "Proxy-scale caveat" in results_text
        assert "proxy/full body params" in results_text
    finally:
        dpg.destroy_context()
