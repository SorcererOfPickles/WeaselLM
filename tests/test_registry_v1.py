"""Phase 2 regression tests: Node Registry V1 + First-Batch Migration."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.presets.llama import build_llama_preset
from weasellm.registry.nodes import NODE_REGISTRY, NodeSpec
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    SubgraphDef,
)


def _exec_generated_ns(code: str) -> dict:
    ns: dict = {}
    exec(compile(code, "<generated_model>", "exec"), ns)
    return ns


def _exec_generated_model(code: str):
    return _exec_generated_ns(code)["WeaselLMModel"]


def test_registry_v1_interface_and_no_circular_import() -> None:
    reserved_fields = (
        "emit_code",
        "weight_binding",
        "aux_loss_spec",
        "runtime_state_spec",
        "backend_hints",
        "gui_meta",
        "migrate_schema",
    )
    for node_type, spec in NODE_REGISTRY.items():
        assert isinstance(spec, NodeSpec)
        assert spec.schema_version == "1.0", f"{node_type} schema_version != '1.0'"
        for field_name in reserved_fields:
            assert hasattr(spec, field_name), f"{node_type} missing reserved field {field_name}"

    first_batch = ("Linear", "RMSNorm", "Add", "SwiGLU", "MTP")
    for nt in first_batch:
        spec = NODE_REGISTRY[nt]
        assert callable(spec.infer_shape), f"{nt} infer_shape not callable"
        assert callable(spec.count_params), f"{nt} count_params not callable"
        assert callable(spec.estimate_flops), f"{nt} estimate_flops not callable"
        assert callable(spec.validate_config), f"{nt} validate_config not callable"

    # Verify no circular import in a fresh Python process
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import weasellm.registry.nodes; "
                "import weasellm.compiler.shape_infer; "
                "import weasellm.compiler.codegen"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Circular import detected:\n{res.stderr}"


def _make_repeat_bp(times: int, share_weights: bool, nested_times: int | None = None) -> ArchBlueprint:
    inner_nodes = [
        NodeDef(id="norm", type="RMSNorm", params={"dim": 64}),
    ]
    inner_edges = [
        EdgeDef(id="e1", source="in:x", target="norm:x"),
        EdgeDef(id="e2", source="norm:out", target="out:x"),
    ]
    subgraphs = {
        "Inner": SubgraphDef(name="Inner", inputs=["x"], outputs=["x"], nodes=inner_nodes, edges=inner_edges),
    }

    if nested_times is None:
        main_nodes = [
            NodeDef(
                id="rep",
                type="Repeat",
                params={"subgraph": "Inner", "times": times, "share_weights": share_weights},
            ),
        ]
        main_edges = [
            EdgeDef(id="m1", source="in:tokens", target="rep:x"),
            EdgeDef(id="m2", source="rep:out", target="out:logits"),
        ]
    else:
        subgraphs["Outer"] = SubgraphDef(
            name="Outer",
            inputs=["x"],
            outputs=["x"],
            nodes=[
                NodeDef(
                    id="inner_rep",
                    type="Repeat",
                    params={
                        "subgraph": "Inner",
                        "times": nested_times,
                        "share_weights": share_weights,
                    },
                ),
            ],
            edges=[
                EdgeDef(id="o1", source="in:x", target="inner_rep:x"),
                EdgeDef(id="o2", source="inner_rep:out", target="out:x"),
            ],
        )
        main_nodes = [
            NodeDef(
                id="rep",
                type="Repeat",
                params={"subgraph": "Outer", "times": times, "share_weights": share_weights},
            ),
        ]
        main_edges = [
            EdgeDef(id="m1", source="in:tokens", target="rep:x"),
            EdgeDef(id="m2", source="rep:out", target="out:logits"),
        ]

    return ArchBlueprint(
        meta=ArchMeta(name="repeat_test"),
        global_config=GlobalConfig(d_model=64, vocab_size=256, seq_len=32),
        graph=GraphDef(nodes=main_nodes, edges=main_edges),
        subgraphs=subgraphs,
    )


def test_shared_vs_independent_repeat_and_nested_repeat() -> None:
    bp1 = _make_repeat_bp(times=1, share_weights=False)
    inf1 = infer_shapes_and_ledger(bp1, analyze_dag(bp1))

    bp4_shared = _make_repeat_bp(times=4, share_weights=True)
    inf4_shared = infer_shapes_and_ledger(bp4_shared, analyze_dag(bp4_shared))
    assert inf4_shared.ledger.body_params == inf1.ledger.body_params
    assert inf4_shared.ledger.flops_per_token == 4 * inf1.ledger.flops_per_token

    bp4_indep = _make_repeat_bp(times=4, share_weights=False)
    inf4_indep = infer_shapes_and_ledger(bp4_indep, analyze_dag(bp4_indep))
    assert inf4_indep.ledger.body_params == 4 * inf1.ledger.body_params
    assert inf4_indep.ledger.flops_per_token == 4 * inf1.ledger.flops_per_token

    # Nested Repeat: outer=2, inner=3 -> 6x FLOPs; 6x params if independent, 1x if shared
    bp_nested_indep = _make_repeat_bp(times=2, share_weights=False, nested_times=3)
    inf_nested_indep = infer_shapes_and_ledger(bp_nested_indep, analyze_dag(bp_nested_indep))
    assert inf_nested_indep.ledger.body_params == 6 * inf1.ledger.body_params
    assert inf_nested_indep.ledger.flops_per_token == 6 * inf1.ledger.flops_per_token

    bp_nested_shared = _make_repeat_bp(times=2, share_weights=True, nested_times=3)
    inf_nested_shared = infer_shapes_and_ledger(bp_nested_shared, analyze_dag(bp_nested_shared))
    assert inf_nested_shared.ledger.body_params == inf1.ledger.body_params
    assert inf_nested_shared.ledger.flops_per_token == 6 * inf1.ledger.flops_per_token


def test_weighted_add_and_gated_add_error() -> None:
    bp_weighted = ArchBlueprint(
        meta=ArchMeta(name="weighted_add"),
        global_config=GlobalConfig(d_model=32, vocab_size=128, seq_len=16),
        graph=GraphDef(
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding", params={"vocab_size": 128, "dim": 32}),
                NodeDef(id="add", type="Add", params={"mode": "weighted"}),
                NodeDef(id="head", type="Linear", params={"in_dim": 32, "out_dim": 128, "bias": False}),
            ],
            edges=[
                EdgeDef(id="e1", source="in:tokens", target="emb:ids"),
                EdgeDef(id="e2", source="emb:out", target="add:a"),
                EdgeDef(id="e3", source="emb:out", target="add:b"),
                EdgeDef(id="e4", source="add:out", target="head:x"),
                EdgeDef(id="e5", source="head:out", target="out:logits"),
            ],
        ),
    )
    dag_w = analyze_dag(bp_weighted)
    inf_w = infer_shapes_and_ledger(bp_weighted, dag_w)
    assert not any(d.level == "error" for d in inf_w.diagnostics)
    assert inf_w.ledger.body_params == 1

    artifacts = generate_pytorch(bp_weighted, dag_w)
    ns = _exec_generated_ns(artifacts.model_py)
    model_cls = ns["WeaselLMModel"]
    model = model_cls()
    actual_params = sum(p.numel() for p in model.parameters())
    assert actual_params == inf_w.ledger.total_params

    # Gated Add must produce a LintDiagnostic(level="error") in infer_shapes_and_ledger
    bp_gated = ArchBlueprint(
        meta=ArchMeta(name="gated_add"),
        global_config=GlobalConfig(d_model=32, vocab_size=128, seq_len=16),
        graph=GraphDef(
            nodes=[
                NodeDef(id="add", type="Add", params={"mode": "gated"}),
            ],
            edges=[
                EdgeDef(id="e1", source="in:tokens", target="add:a"),
                EdgeDef(id="e2", source="in:tokens", target="add:b"),
                EdgeDef(id="e3", source="add:out", target="out:logits"),
            ],
        ),
    )
    inf_g = infer_shapes_and_ledger(bp_gated, analyze_dag(bp_gated))
    assert any(d.level == "error" for d in inf_g.diagnostics)

    add_comb_cls = ns["AddComb"]
    with pytest.raises(NotImplementedError):
        add_comb_cls(mode="gated")


def test_mtp_tied_vs_untied_params_and_flops() -> None:
    d_model = 64
    vocab_size = 256
    num_extra = 2

    # Tied: TokenEmbedding present -> has_embed=True
    bp_tied = ArchBlueprint(
        meta=ArchMeta(name="mtp_tied"),
        global_config=GlobalConfig(d_model=d_model, vocab_size=vocab_size, seq_len=16),
        graph=GraphDef(
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding"),
                NodeDef(id="mtp", type="MTP", params={"num_extra": num_extra}),
            ],
            edges=[
                EdgeDef(id="e1", source="in:tokens", target="emb:ids"),
                EdgeDef(id="e2", source="emb:out", target="mtp:x"),
                EdgeDef(id="e3", source="mtp:out", target="out:logits"),
            ],
        ),
    )
    inf_tied = infer_shapes_and_ledger(bp_tied, analyze_dag(bp_tied))

    # Untied: no TokenEmbedding -> has_embed=False
    bp_untied = ArchBlueprint(
        meta=ArchMeta(name="mtp_untied"),
        global_config=GlobalConfig(d_model=d_model, vocab_size=vocab_size, seq_len=16),
        graph=GraphDef(
            nodes=[
                NodeDef(id="mtp", type="MTP", params={"num_extra": num_extra}),
            ],
            edges=[
                EdgeDef(id="e1", source="in:tokens", target="mtp:x"),
                EdgeDef(id="e2", source="mtp:out", target="out:logits"),
            ],
        ),
    )
    inf_untied = infer_shapes_and_ledger(bp_untied, analyze_dag(bp_untied))

    # Tied has TokenEmbedding (d_model * vocab_size) in embed_head_params;
    # Untied has MTP's own num_extra * d_model * vocab_size in embed_head_params.
    assert inf_tied.ledger.embed_head_params == d_model * vocab_size
    assert inf_untied.ledger.embed_head_params == num_extra * d_model * vocab_size
    assert inf_tied.ledger.flops_per_token == inf_untied.ledger.flops_per_token

    # FLOPs scaling under Repeat
    bp_mtp_rep = ArchBlueprint(
        meta=ArchMeta(name="mtp_repeat"),
        global_config=GlobalConfig(d_model=d_model, vocab_size=vocab_size, seq_len=16),
        graph=GraphDef(
            nodes=[
                NodeDef(
                    id="rep",
                    type="Repeat",
                    params={"subgraph": "MTPSub", "times": 3, "share_weights": True},
                ),
            ],
            edges=[
                EdgeDef(id="e1", source="in:tokens", target="rep:x"),
                EdgeDef(id="e2", source="rep:out", target="out:logits"),
            ],
        ),
        subgraphs={
            "MTPSub": SubgraphDef(
                name="MTPSub",
                inputs=["x"],
                outputs=["x"],
                nodes=[
                    NodeDef(id="mtp", type="MTP", params={"num_extra": num_extra}),
                ],
                edges=[
                    EdgeDef(id="s1", source="in:x", target="mtp:x"),
                    EdgeDef(id="s2", source="mtp:out", target="out:x"),
                ],
            )
        },
    )
    inf_rep = infer_shapes_and_ledger(bp_mtp_rep, analyze_dag(bp_mtp_rep))
    assert inf_rep.ledger.flops_per_token == 3 * inf_untied.ledger.flops_per_token


def test_legacy_json_load_compile_and_checkpoint_compat() -> None:
    legacy_json = build_llama_preset().model_dump_json()
    bp = ArchBlueprint.model_validate_json(legacy_json)

    resolved = resolve_blueprint(bp, proxy=True)
    assert not resolved.diagnostics

    dag = analyze_dag(resolved.blueprint)
    assert not dag.diagnostics

    inf = infer_shapes_and_ledger(resolved.blueprint, dag)
    assert not inf.diagnostics

    artifacts = generate_pytorch(resolved.blueprint, dag)
    model_cls = _exec_generated_model(artifacts.model_py)

    torch.manual_seed(0)
    m1 = model_cls()
    m1.eval()

    x = torch.randint(0, resolved.blueprint.global_config.vocab_size, (2, 16))
    with torch.no_grad():
        y1 = m1(x)

    sd = m1.state_dict()
    m2 = model_cls()
    m2.load_state_dict(sd, strict=True)
    m2.eval()
    with torch.no_grad():
        y2 = m2(x)

    assert torch.equal(y1, y2)
