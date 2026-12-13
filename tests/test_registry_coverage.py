"""Node-registry coverage audit: exact SDPA_Core counting, honest Unknown stats,
deduplicated ledger equality, and migration diagnostics for ambiguous L3 keys.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import (
    build_huginn_preset,
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_mod_loop_preset,
    build_photon_preset,
    build_selectively_tied_preset,
    build_yoco_preset,
)
from weasellm.registry.nodes import (
    NODE_REGISTRY,
    StatValue,
    coverage_report,
    l3_migration_hint,
    resolve_l3_override_key,
)
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    SubgraphDef,
)
from weasellm.ui.ledger import static_coverage_lines
from weasellm.ui.state import AppState

PRESETS = {
    "llama": build_llama_preset,
    "looped": build_looped_preset,
    "moe": build_moe_preset,
    "photon": build_photon_preset,
    "photon_mod_loop": build_photon_mod_loop_preset,
    "selectively_tied": build_selectively_tied_preset,
    "huginn": build_huginn_preset,
    "yoco": build_yoco_preset,
}
# The four presets covered by docs/ALPHA_ACCEPTANCE.md.
ALPHA_PRESETS = ("llama", "looped", "selectively_tied", "photon_mod_loop")

SMALL_DIMS = {
    "d_model": 64,
    "n_heads": 4,
    "n_kv_heads": 2,
    "n_layers": 2,
    "vocab_size": 128,
    "max_seq_len": 32,
}


def _small(preset: str) -> ArchBlueprint:
    bp = PRESETS[preset]()
    for key, value in SMALL_DIMS.items():
        setattr(bp.global_config, key, value)
    return bp


def _infer(bp: ArchBlueprint):
    res = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(res.blueprint)
    assert not [d for d in dag.diagnostics if d.level == "error"], [d.message for d in dag.diagnostics]
    return res.blueprint, dag, infer_shapes_and_ledger(res.blueprint, dag)


def _load_model(export_dir: Path, tag: str):
    model_path = export_dir / "full_model" / "model.py"
    spec = importlib.util.spec_from_file_location(f"cov_{tag}", model_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.WeaselLMModel()


def _assert_dedup_matches_ledger(bp: ArchBlueprint, tag: str, tmp_path: Path) -> int:
    res = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(res.blueprint)
    inf = infer_shapes_and_ledger(res.blueprint, dag)
    out_dir = tmp_path / tag
    export_blueprint(bp, out_dir)
    model = _load_model(out_dir, tag)
    unique_params = sum(p.numel() for p in set(model.parameters()))
    assert inf.ledger.total_params == unique_params, (
        f"{tag}: ledger disagrees with deduplicated model parameters: "
        f"ledger={inf.ledger.total_params:,} real={unique_params:,} "
        f"delta={inf.ledger.total_params - unique_params:+,}"
    )
    # Sanity: the ledger is not accidentally counting tied tensors twice.
    assert unique_params <= sum(p.numel() for p in model.parameters())
    return unique_params


def _hand_written_attention_l3(dim: int, n_heads: int, n_kv_heads: int) -> SubgraphDef:
    """The emitted decomposition of Attention, plus qk_norm + value_residual."""
    kv_dim = n_kv_heads * (dim // n_heads)
    return SubgraphDef(
        inputs=["x"],
        outputs=["out"],
        nodes=[
            NodeDef(id="q_proj", type="Linear", params={"in_dim": dim, "out_dim": dim, "bias": False}),
            NodeDef(id="k_proj", type="Linear", params={"in_dim": dim, "out_dim": kv_dim, "bias": False}),
            NodeDef(id="v_proj", type="Linear", params={"in_dim": dim, "out_dim": kv_dim, "bias": False}),
            NodeDef(
                id="sdpa",
                type="SDPA_Core",
                params={
                    "mask_type": "causal",
                    "window_size": 0,
                    "scale": 0.0,
                    "dim": dim,
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "rope_mode": "none",
                    "qk_norm": True,
                    "value_residual": True,
                    "lambda_init": 1.0,
                },
            ),
            NodeDef(id="o_proj", type="Linear", params={"in_dim": dim, "out_dim": dim, "bias": False}),
        ],
        edges=[
            EdgeDef(id="hw1", **{"from": "in:x", "to": "q_proj:x"}),
            EdgeDef(id="hw2", **{"from": "in:x", "to": "k_proj:x"}),
            EdgeDef(id="hw3", **{"from": "in:x", "to": "v_proj:x"}),
            EdgeDef(id="hw4", **{"from": "q_proj:out", "to": "sdpa:q"}),
            EdgeDef(id="hw5", **{"from": "k_proj:out", "to": "sdpa:k"}),
            EdgeDef(id="hw6", **{"from": "v_proj:out", "to": "sdpa:v"}),
            EdgeDef(id="hw7", **{"from": "sdpa:out", "to": "o_proj:x"}),
            EdgeDef(id="hw8", **{"from": "o_proj:out", "to": "out:out"}),
        ],
    )


# ---------------------------------------------------------------------------
# 1. SDPA_Core is counted exactly inside a hand-written L3 graph
# ---------------------------------------------------------------------------
def test_sdpa_core_spec_counts_qk_norm_and_lambda_scalar() -> None:
    spec = NODE_REGISTRY["SDPA_Core"]
    assert spec.infer_shape is not None
    assert spec.count_params is not None
    assert spec.estimate_flops is not None
    assert spec.validate_config is not None

    from weasellm.registry.nodes import ResourceContext

    dim, n_heads, n_kv_heads = 64, 4, 2
    head_dim = dim // n_heads
    base = ResourceContext(d_model=dim, vocab_size=128, seq_len=32)
    plain = {"dim": dim, "n_heads": n_heads, "n_kv_heads": n_kv_heads}
    assert spec.count_params(plain, base) == (0, 0, 0)
    with_norm = {**plain, "qk_norm": True}
    assert spec.count_params(with_norm, base)[0] == 2 * head_dim
    with_vr = {**plain, "value_residual": True}
    # The emitted model creates one scalar lam_v (verified against model.py below),
    # not one value per KV head.
    assert spec.count_params(with_vr, base)[0] == 1
    assert spec.count_params({**with_norm, **with_vr}, base)[0] == 2 * head_dim + 1
    # No qk_norm when dim is unknown -> head_dim 0 -> no norms
    assert spec.count_params({**plain, "qk_norm": True, "dim": 0}, base)[0] == 0
    assert spec.validate_config("sdpa", {"dim": 65, "n_heads": 4}, None), "dim%n_heads must error"


def test_sdpa_core_emitted_module_shapes_match_the_spec() -> None:
    """Verify the assumption directly against the generated model.py module."""
    bp = _small("llama")
    bp.l3_graphs["llama_block.attn"] = _hand_written_attention_l3(64, 4, 2)
    res = resolve_blueprint(bp, proxy=False)
    mod = _load_module_text(generate_pytorch(res.blueprint, analyze_dag(res.blueprint)).model_py)
    sdpa = mod.SDPA_Core(dim=64, n_heads=4, n_kv_heads=2, qk_norm=True, value_residual=True, rope_mode="none")
    shapes = {name: tuple(p.shape) for name, p in sdpa.named_parameters()}
    assert shapes["q_norm.weight"] == (16,)
    assert shapes["k_norm.weight"] == (16,)
    assert shapes["lam_v"] == ()  # scalar, numel() == 1 (NOT per KV head)
    assert sum(p.numel() for p in sdpa.parameters()) == 2 * 16 + 1


def _load_module_text(model_py: str, tag: str = "sdpa_shapes"):
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="dsh_cov_")) / f"{tag}.py"
    tmp.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(tag, tmp)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


def test_hand_written_l3_graph_with_sdpa_core_is_counted_exactly(tmp_path: Path) -> None:
    """A hand-written L3 graph setting qk_norm/value_residual is no longer under-counted."""
    bp = _small("llama")
    bp.l3_graphs["llama_block.attn"] = _hand_written_attention_l3(64, 4, 2)
    res = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(res.blueprint)
    inf = infer_shapes_and_ledger(res.blueprint, dag)

    out_dir = tmp_path / "hand_written_sdpa"
    export_blueprint(bp, out_dir)
    model = _load_model(out_dir, "hand_written_sdpa")
    real = sum(p.numel() for p in set(model.parameters()))
    assert inf.ledger.total_params == real, (
        f"SDPA_Core in a hand-written L3 graph was mis-counted: ledger={inf.ledger.total_params:,} "
        f"real={real:,} delta={inf.ledger.total_params - real:+,}"
    )

    # Replacing the L3 graph with a graph without qk_norm/value_residual must shrink
    # the ledger by exactly the SDPA_Core-owned parameters (2 layers x (2*head_dim + 1)).
    bp_plain = _small("llama")
    graph = _hand_written_attention_l3(64, 4, 2)
    for node in graph.nodes:
        if node.type == "SDPA_Core":
            node.params["qk_norm"] = False
            node.params["value_residual"] = False
    bp_plain.l3_graphs["llama_block.attn"] = graph
    _, _, inf_plain = _infer(bp_plain)
    assert inf.ledger.total_params - inf_plain.ledger.total_params == 2 * (2 * 16 + 1)

    # The emitted L3 module really owns those tensors.
    names = [n for n, _ in model.named_parameters() if "sdpa" in n]
    assert any("q_norm.weight" in n for n in names)
    assert any("k_norm.weight" in n for n in names)
    assert any(n.endswith("lam_v") for n in names)


# ---------------------------------------------------------------------------
# 2. Coverage report completeness (machine-checkable audit)
# ---------------------------------------------------------------------------
def test_coverage_report_covers_every_node_type() -> None:
    report = coverage_report()
    assert {entry.node_type for entry in report} == set(NODE_REGISTRY)
    valid = {"exact", "estimated", "unknown"}
    for entry in report:
        for column in ("infer_shape", "count_params", "estimate_flops", "validate_config"):
            assert getattr(entry, column) in valid, (entry.node_type, column)
        assert isinstance(entry.codegen, bool)
        # Nothing may be silently missing: every node type has an implementation for
        # shape/params/validation. FLOPs may be explicitly Unknown (never 0-in-disguise).
        assert entry.infer_shape != "unknown", entry.node_type
        assert entry.count_params != "unknown", entry.node_type
        assert entry.validate_config != "unknown", entry.node_type
    flops_unknown = {e.node_type for e in report if e.estimate_flops == "unknown"}
    assert flops_unknown == {"TensorWrangle"}, flops_unknown
    # MoD is a wrapper modifier, not an emittable module; everything else is emitted.
    not_emitted = {e.node_type for e in report if not e.codegen}
    assert not_emitted == {"MoD"}, not_emitted


def test_coverage_report_marks_unknown_measurements_explicitly() -> None:
    by_type = {e.node_type: e for e in coverage_report()}
    assert by_type["TensorWrangle"].estimate_flops == "unknown"
    assert by_type["TensorWrangle"].count_params == "estimated"
    assert by_type["MLA"].estimate_flops == "estimated"
    assert by_type["SDPA_Core"].count_params == "exact"
    # Every entry carries a machine-readable note for its non-exact columns.
    for entry in coverage_report():
        if "estimated" in (entry.count_params, entry.estimate_flops) or "unknown" in (
            entry.count_params,
            entry.estimate_flops,
        ):
            assert entry.notes, f"{entry.node_type} must explain its non-exact stat"


def test_codegen_column_is_machine_checked() -> None:
    """The ``codegen`` column is verified by really calling ``_emit_module_init``."""
    from weasellm.compiler.codegen import CODEGEN_NODE_TYPES, _emit_module_init
    from weasellm.compiler.resolve import resolve_param

    bp = _small("llama")
    pool = {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "vocab_size": 128,
        "n_layers": 2,
        "max_seq_len": 32,
        "head_dim": 16,
        "kv_dim": 32,
        "aux_loss_coef": 0.01,
    }
    assert CODEGEN_NODE_TYPES <= set(NODE_REGISTRY)
    for node_type in CODEGEN_NODE_TYPES:
        spec = NODE_REGISTRY[node_type]  # type: ignore[index]
        params = {k: resolve_param(v, pool) for k, v in spec.default_params.items()}
        line = _emit_module_init(NodeDef(id="probe", type=node_type, params=params), bp, allow_l3=False)
        assert line, node_type
    for node_type in set(NODE_REGISTRY) - CODEGEN_NODE_TYPES:
        spec = NODE_REGISTRY[node_type]
        params = {k: resolve_param(v, pool) for k, v in spec.default_params.items()}
        # ``MoD`` is not even part of ``schema.NodeType``: build the NodeDef without
        # pydantic validation to prove codegen still refuses to emit it.
        probe = NodeDef.model_construct(id="probe", type=node_type, params=params)
        with pytest.raises(NotImplementedError):
            _emit_module_init(probe, bp, allow_l3=False)
    # The coverage flag itself must agree with the attempt above.
    flags = {e.node_type: e.codegen for e in coverage_report()}
    for node_type in CODEGEN_NODE_TYPES:
        assert flags[node_type] is True, node_type
    for node_type in set(NODE_REGISTRY) - CODEGEN_NODE_TYPES:
        assert flags[node_type] is False, node_type


def test_docs_registry_coverage_table_matches_code() -> None:
    doc = Path(__file__).resolve().parents[1] / "docs" / "REGISTRY_COVERAGE.md"
    assert doc.exists(), "docs/REGISTRY_COVERAGE.md is missing"
    text = doc.read_text(encoding="utf-8")
    documented = set(re.findall(r"^\|\s*`?([A-Za-z_]+)`?\s*\|", text, flags=re.MULTILINE))
    documented.discard("NodeType")
    assert documented == set(NODE_REGISTRY), (
        "docs/REGISTRY_COVERAGE.md is out of sync with weasellm.registry.nodes.NODE_REGISTRY: "
        f"missing={sorted(set(NODE_REGISTRY) - documented)}, extra={sorted(documented - set(NODE_REGISTRY))}"
    )
    for entry in coverage_report():
        assert f"`{entry.node_type}`" in text
        assert entry.count_params in text


# ---------------------------------------------------------------------------
# 3. Deduplicated ledger equality across every preset
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", list(PRESETS))
def test_ledger_total_params_equals_deduplicated_parameters(preset: str, tmp_path: Path) -> None:
    """``ledger.total_params`` == ``sum(p.numel() for p in set(model.parameters()))``.

    Covers all four Alpha presets (llama, looped, selectively_tied, photon_mod_loop),
    which exercise full weight tying (looped) and partial tying (selectively_tied).
    """
    bp = _small(preset)
    _assert_dedup_matches_ledger(bp, f"dedup_{preset}", tmp_path)


@pytest.mark.parametrize("preset", list(ALPHA_PRESETS))
def test_alpha_presets_are_exact_not_just_close(preset: str, tmp_path: Path) -> None:
    bp = _small(preset)
    unique = _assert_dedup_matches_ledger(bp, f"alpha_{preset}", tmp_path)
    assert unique > 0


def test_ledger_equality_after_explicit_l3_materialization(tmp_path: Path) -> None:
    """Materializing llama_block.attn (Linear + SDPA_Core) must stay exact."""
    bp = _small("llama")
    state = AppState()
    state.blueprint = bp
    state.recompute()
    key = state.materialize_l3_graph("llama_block", "attn")
    assert key == "llama_block.attn"
    assert key in state.blueprint.l3_graphs
    # The graph really took over the module (otherwise this is native-vs-native).
    res = resolve_blueprint(state.blueprint, proxy=False)
    assert resolve_l3_override_key(res.blueprint, "llama_block", "attn") == key

    inf = infer_shapes_and_ledger(res.blueprint, analyze_dag(res.blueprint))
    out_dir = tmp_path / "materialized_attn"
    export_blueprint(state.blueprint, out_dir)
    model = _load_model(out_dir, "materialized_attn")
    real = sum(p.numel() for p in set(model.parameters()))
    assert inf.ledger.total_params == real, (
        f"materialized llama_block.attn ledger mismatch: ledger={inf.ledger.total_params:,} real={real:,}"
    )


# ---------------------------------------------------------------------------
# 4. No silent zeros: Unknown / Estimated stats
# ---------------------------------------------------------------------------
def _wrangle_blueprint(init_code: str) -> ArchBlueprint:
    return ArchBlueprint(
        meta=ArchMeta(name="wrangle_unknown"),
        global_config=GlobalConfig(vocab_size=64, d_model=32, n_heads=2, n_kv_heads=2, n_layers=1),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding", params={"vocab_size": 64, "dim": 32}),
                NodeDef(
                    id="weird",
                    type="TensorWrangle",
                    params={
                        "inputs": ["x"],
                        "outputs": ["out"],
                        "init_code": init_code,
                        "forward_code": "out = x",
                        "output_shapes": {"out": "same_as(x)"},
                    },
                ),
                NodeDef(
                    id="head",
                    type="Linear",
                    params={"in_dim": 32, "out_dim": 64, "tie_weights": True, "tie_to": "emb"},
                ),
            ],
            edges=[
                EdgeDef(id="w1", **{"from": "in:ids", "to": "emb:ids"}),
                EdgeDef(id="w2", **{"from": "emb:out", "to": "weird:x"}),
                EdgeDef(id="w3", **{"from": "weird:out", "to": "head:x"}),
                EdgeDef(id="w4", **{"from": "head:out", "to": "out:logits"}),
            ],
        ),
    )


def test_unparseable_tensorwrangle_is_unknown_not_zero() -> None:
    bp = _wrangle_blueprint("self.lam = nn.Parameter(")
    _, _, inf = _infer(bp)
    ledger = inf.ledger
    assert ledger.param_stat.kind == "unknown"
    assert ledger.param_stat.value is None
    assert "root.weird" in ledger.unknown_modules()
    assert any(ms.field == "flops" and ms.stat.value is None and ms.module == "root.weird" for ms in ledger.module_stats)
    # The UI/ledger never prints a silent 0 for that module.
    lines = static_coverage_lines(ledger)
    assert any("Unknown" in line for line in lines)
    assert not any(line.strip().endswith("0") for line in lines)
    # And it is loudly diagnosed, not silently swallowed.
    assert any(d.level == "warn" and "TensorWrangle" in d.message for d in inf.diagnostics)


def test_exact_tensorwrangle_stays_exact() -> None:
    bp = _wrangle_blueprint("self.lam = nn.Parameter(torch.tensor(0.5))")
    _, _, inf = _infer(bp)
    assert inf.ledger.param_stat.is_exact
    assert infer_shapes_and_ledger(
        resolve_blueprint(bp, proxy=False).blueprint,
        analyze_dag(resolve_blueprint(bp, proxy=False).blueprint),
    ).ledger.body_params >= 1
    # Legacy numeric shape is unchanged: exactly one scalar parameter.
    assert inf.ledger.body_params == 1


def test_moe_expert_level_and_mla_flops_are_marked() -> None:
    _, _, inf_moe = _infer(_small("moe"))
    expert = [ms for ms in inf_moe.ledger.module_stats if ms.field == "expert_level"]
    assert expert, "MoE expert-level usage must be reported as Unknown, not omitted"
    assert all(ms.stat.kind == "unknown" for ms in expert)

    bp_mla = _small("llama")
    for node in bp_mla.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.type = "MLA"
            node.params = {
                "dim": "$d_model",
                "n_heads": "$n_heads",
                "kv_lora_rank": 32,
                "q_lora_rank": 32,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 8,
                "v_head_dim": 16,
                "rope_base": 10000.0,
            }
    _, _, inf_mla = _infer(bp_mla)
    mla_flops = [ms for ms in inf_mla.ledger.module_stats if ms.field == "flops" and "attn" in ms.module]
    assert mla_flops, "MLA FLOPs must be marked estimated (two equivalent compute paths)"
    assert all(ms.stat.kind == "estimated" for ms in mla_flops)
    # Native MLA parameter counting is exact (verified against the emitted module).
    assert inf_mla.ledger.param_stat.is_exact


def test_stat_value_type_contract() -> None:
    assert StatValue.exact(3).format() == "3"
    assert StatValue.estimated(1234).format() == "≈1,234"
    assert StatValue.unknown("no rule").format() == "Unknown"
    with pytest.raises(ValueError):
        StatValue(value=None, kind="exact")
    with pytest.raises(ValueError):
        StatValue(value=1, kind="unknown")
    with pytest.raises(ValueError):
        StatValue(value=1, kind="approximately")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Ambiguous legacy L3 keys: visible diagnostic + migration hint
# ---------------------------------------------------------------------------
def _legacy_linear_graph() -> SubgraphDef:
    return SubgraphDef(
        inputs=["x"],
        outputs=["out"],
        nodes=[NodeDef(id="proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False})],
        edges=[
            EdgeDef(id="lg1", **{"from": "in:x", "to": "proj:x"}),
            EdgeDef(id="lg2", **{"from": "proj:out", "to": "out:out"}),
        ],
    )


def test_ambiguous_legacy_l3_key_has_diagnostic_and_migration_hint(tmp_path: Path) -> None:
    bp = _small("photon")  # both llama_block and local_dec_block define "attn"
    bp.l3_graphs["attn"] = _legacy_linear_graph()

    res = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(res.blueprint)
    assert resolve_l3_override_key(res.blueprint, "llama_block", "attn") is None, (
        "an ambiguous bare key must never silently take over a module"
    )
    inf = infer_shapes_and_ledger(res.blueprint, dag)

    warns = [d for d in inf.diagnostics if d.level == "warn" and "ambiguous" in d.message]
    assert warns, [d.message for d in inf.diagnostics]
    message = warns[0].message
    assert "'attn'" in message
    assert "llama_block" in message and "local_dec_block" in message
    assert 'rename the key to "<subgraph>.attn"' in message
    assert "llama_block.attn" in message
    assert message == (
        "Bare L3 override key 'attn' is ambiguous across scopes "
        "(llama_block, local_dec_block) and is ignored; "
        + l3_migration_hint("attn", ["llama_block", "local_dec_block"])
    )

    art = generate_pytorch(res.blueprint, dag)
    header = art.model_py.split("class ", 1)[0]
    assert "# WARNING" in header
    assert "attn" in header and "rename the key to" in header and "llama_block.attn" in header

    # The same warning reaches the ledger panel through AppState.recompute().
    state = AppState()
    state.blueprint = bp
    state.recompute()
    messages = [d.message for d in state.inf_full.diagnostics]
    assert any("ambiguous" in m and "rename the key to" in m for m in messages), messages


def test_aggregation_survives_non_exact_module() -> None:
    """A non-exact module must degrade to estimated/unknown, never raise.

    Regression: ``LedgerSummary._aggregate`` read ``.kind``/``.stat`` off the
    ``ModuleStat`` wrapper, so any hand-written L3 ``TensorWrangle`` crashed
    ``ledger.param_stat`` with AttributeError.
    """
    from weasellm.presets.llama import build_llama_preset
    from weasellm.schema import NodeDef

    bp = build_llama_preset()
    bp.subgraphs["llama_block"].nodes.append(
        NodeDef(
            id="wr_probe",
            type="TensorWrangle",
            params={
                "inputs": ["x"],
                "outputs": ["out"],
                "init_code": "self.w = nn.Parameter(torch.ones(2) * 0.5)",
                "forward_code": "out = x * self.w.mean()",
            },
        )
    )
    res = resolve_blueprint(bp, proxy=False)
    inf = infer_shapes_and_ledger(res.blueprint, analyze_dag(res.blueprint))
    ledger = inf.ledger

    # No exception, and the honesty markers are wired through.
    assert ledger.param_stat.kind == "estimated"
    assert ledger.flops_stat.kind == "unknown"
    assert "llama_block.wr_probe" in ledger.unknown_modules()
    assert "llama_block.wr_probe" in ledger.estimated_modules()
