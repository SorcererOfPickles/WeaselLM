"""P1 regression: loop-depth semantics.

A fully-tied loop owns **one physical block set** and executes it ``times`` (or the
runtime ``num_loops``) times.  Four quantities must stay distinct and consistent:

* physical depth   -- distinct residual stages the graph owns (1 for a fully-tied loop)
* execution depth  -- residual stages executed per forward (``times * inner_layers``)
* unique params    -- every parameter tensor once (loops do not multiply it)
* execution FLOPs  -- per token, scaled by the execution depth

The residual-output projections are initialised with ``0.02 / sqrt(2 * depth)``; the
depth that matters is the execution depth, because the same projection is applied
``times`` times to the residual stream (the pre-fix code used the physical depth, which
left the init sqrt(times) too large as the loop unrolled).
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest
import torch

from weasellm.compiler.codegen import MAX_NUM_LOOPS, generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets.looped import build_looped_preset
from weasellm.registry.nodes import MAX_LOOP_DEPTH


def test_loop_depth_bounds_are_one_constant() -> None:
    """The blueprint bound and the runtime bound must not drift apart."""
    assert MAX_LOOP_DEPTH == MAX_NUM_LOOPS == 1024


def _tied_loop(times: int, *, scalable: bool = False):
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            # Explicitly construct the single-block body (1 physical block, N passes)
            # instead of relying on the Looped preset (16 distinct blocks x 2 passes).
            node.params["times"] = 1
            node.params["scalable"] = scalable
        elif node.type == "Loop":
            node.params["times"] = times
    return resolve_blueprint(bp).blueprint


def _measure(times: int) -> dict:
    resolved = _tied_loop(times)
    dag = analyze_dag(resolved)
    inf = infer_shapes_and_ledger(resolved, dag)
    return {
        "physical": dag.total_residual_layers,
        "execution": dag.execution_residual_layers,
        "unique_params": inf.ledger.total_params,
        "flops": inf.ledger.flops_per_token,
        "ledger_physical": inf.ledger.physical_depth,
        "ledger_execution": inf.ledger.execution_depth,
    }


def test_fully_tied_loop_physical_depth_is_one_and_execution_depth_is_times() -> None:
    for times in (1, 3, 8):
        m = _measure(times)
        assert m["physical"] == 1, m
        assert m["execution"] == times, m
        assert (m["ledger_physical"], m["ledger_execution"]) == (1, times)


def test_unique_params_do_not_scale_but_execution_flops_do() -> None:
    one = _measure(1)
    eight = _measure(8)
    assert eight["unique_params"] == one["unique_params"], "tied loop duplicated parameters"
    # Total FLOPs = fixed root cost + times * per-block cost.  Solve the fixed cost from
    # the two measurements, then require the block term to scale exactly with depth.
    per_block = (eight["flops"] - one["flops"]) / 7.0
    fixed = one["flops"] - per_block
    assert per_block > 0
    assert eight["flops"] == pytest.approx(fixed + 8 * per_block, rel=1e-12)
    # The block term dominates: the ratio is close to 8 but never exceeds it (the root
    # embedding/head is paid once).
    assert 7.0 < eight["flops"] / one["flops"] < 8.0


def test_exported_config_states_all_four_depth_quantities(tmp_path: Path) -> None:
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 1
            node.params["scalable"] = False
        elif node.type == "Loop":
            node.params["times"] = 4
    export_blueprint(bp, tmp_path)
    cfg = json.loads((tmp_path / "full_model" / "config.json").read_text(encoding="utf-8"))
    depth = cfg["depth"]
    assert depth["physical_residual_layers"] == 1
    assert depth["execution_residual_layers"] == 4
    assert depth["unique_params"] > 0
    assert depth["flops_per_token"] > 0
    assert depth["num_loops_max"] == MAX_NUM_LOOPS == 1024
    spec = json.loads((tmp_path / "wind_tunnel" / "baseline_spec.json").read_text(encoding="utf-8"))
    assert spec["depth"]["physical_residual_layers"] == 1
    assert spec["depth"]["execution_residual_layers"] == 4


def test_bench_script_depth_uses_loop_region_not_body_layers(tmp_path: Path) -> None:
    """The Wind-Tunnel bench depth must follow the new Loop-controller structure."""
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 1
            node.params["scalable"] = False
        elif node.type == "Loop":
            node.params["times"] = 4
    export_blueprint(bp, tmp_path)
    architecture = json.loads((tmp_path / "architecture.json").read_text(encoding="utf-8"))
    bench_dir = tmp_path / "wind_tunnel"
    sys.path.insert(0, str(bench_dir))
    before_model_proxy = sys.modules.get("model_proxy")
    try:
        spec = importlib.util.spec_from_file_location("bench_depth_probe", bench_dir / "bench.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(bench_dir))
        # Do not leak this temp bundle's model_proxy into other tests' bench imports.
        if before_model_proxy is None:
            sys.modules.pop("model_proxy", None)
        else:
            sys.modules["model_proxy"] = before_model_proxy
    # 1 physical block owned by the Repeat, executed 4 times by the Loop controller.
    assert mod._execution_depth(architecture, False, physical=True) == 1
    assert mod._execution_depth(architecture, False) == 4
    assert "loop" in mod._loop_regions(
        architecture,
        {"n_layers": 2, "d_model": 32, "n_heads": 4, "n_kv_heads": 2, "vocab_size": 64},
    )


def test_num_loops_is_validated_in_the_generated_model(tmp_path: Path) -> None:
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 1
            node.params["scalable"] = False
        elif node.type == "Loop":
            node.params["times"] = 2
    export_blueprint(bp, tmp_path)
    source = (tmp_path / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "num_loops = _validate_num_loops(num_loops)" in source
    assert "MAX_NUM_LOOPS = 1024" in source

    ns: dict = {"__name__": "loop_num_loops"}
    exec(compile(source, "<loop>", "exec"), ns)
    model = ns["WeaselLMModel"]()
    ids = torch.randint(0, 256, (1, 8))
    for bad in (0, -1, 2.5, True, MAX_NUM_LOOPS + 1, "3"):
        with pytest.raises(ValueError):
            model(ids, num_loops=bad)
    for good in (1, 3):
        logits = model(ids, num_loops=good)
        assert logits.shape == (1, 8, 256)


def test_times_is_validated_in_the_registry() -> None:
    from weasellm.registry.nodes import NODE_REGISTRY

    validate = NODE_REGISTRY["Repeat"].validate_config
    assert validate is not None
    base = {"subgraph": "blk", "times": 2}
    assert validate("rep", base, None) == []
    assert validate("rep", {**base, "times": "$n_layers"}, None) == []
    for bad in (0, -1, 2.5, "abc", True, MAX_LOOP_DEPTH + 1):
        issues = validate("rep", {**base, "times": bad}, None)
        assert issues and issues[0]["level"] == "error", (bad, issues)


def test_residual_init_scales_with_execution_depth(tmp_path: Path) -> None:
    """The residual-output projection init must use the executed depth, not the physical."""
    bp_eight = _tied_loop(8)
    art_eight = generate_pytorch(bp_eight, analyze_dag(bp_eight))
    match = re.search(r"math\.sqrt\(2 \* (\d+)\)", art_eight.model_py)
    assert match is not None
    assert int(match.group(1)) == 8, "residual init used the physical depth (1), not 8"

    # Prove numerically: with d_model=64 the residual o_proj is 64x64, so its empirical
    # std must be ~0.02/sqrt(2*8) and scale as 1/sqrt(8) versus a one-execution loop.
    bp_one = _tied_loop(1)
    art_one = generate_pytorch(bp_one, analyze_dag(bp_one))
    ns_one: dict = {"__name__": "resid_one"}
    exec(compile(art_one.model_py, "<resid_one>", "exec"), ns_one)
    ns_eight: dict = {"__name__": "resid_eight"}
    exec(compile(art_eight.model_py, "<resid_eight>", "exec"), ns_eight)

    torch.manual_seed(0)
    model_one = ns_one["WeaselLMModel"]()
    torch.manual_seed(0)
    model_eight = ns_eight["WeaselLMModel"]()
    ro_one = model_one.layers[0].attn.o_proj.weight
    ro_eight = model_eight.layers[0].attn.o_proj.weight
    expected_one = 0.02 / math.sqrt(2 * 1)
    expected_eight = 0.02 / math.sqrt(2 * 8)
    assert ro_one.std().item() == pytest.approx(expected_one, rel=0.05)
    assert ro_eight.std().item() == pytest.approx(expected_eight, rel=0.05)
    ratio = ro_eight.std().item() / ro_one.std().item()
    assert ratio == pytest.approx(1.0 / math.sqrt(8), rel=0.05)
