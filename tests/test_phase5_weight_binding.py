"""Phase 5 tests: Module-Level Weight Binding V1."""

from __future__ import annotations

import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.compiler.weight_binding import resolve_weight_bindings
from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, GlobalConfig, GraphDef, NodeDef, SubgraphDef


def _make_repeat_blueprint(ffn_wb: dict | None = None, times: int = 3, mod_cap: float = 1.0) -> ArchBlueprint:
    ffn_params: dict = {"dim": 32, "hidden_dim": 64}
    if ffn_wb is not None:
        ffn_params["weight_binding"] = ffn_wb

    block_sg = SubgraphDef(
        inputs=["x"],
        outputs=["out"],
        nodes=[
            NodeDef(id="norm1", type="RMSNorm", params={"dim": 32}),
            NodeDef(id="attn", type="Attention", params={"dim": 32, "n_heads": 4, "n_kv_heads": 2}),
            NodeDef(id="add1", type="Add", params={}),
            NodeDef(id="norm2", type="RMSNorm", params={"dim": 32}),
            NodeDef(id="ffn", type="SwiGLU", params=ffn_params),
            NodeDef(id="add2", type="Add", params={}),
        ],
        edges=[
            EdgeDef(id="e1", source="in:x", target="norm1:x"),
            EdgeDef(id="e2", source="norm1:out", target="attn:x"),
            EdgeDef(id="e3", source="in:x", target="add1:a"),
            EdgeDef(id="e4", source="attn:out", target="add1:b"),
            EdgeDef(id="e5", source="add1:out", target="norm2:x"),
            EdgeDef(id="e6", source="norm2:out", target="ffn:x"),
            EdgeDef(id="e7", source="add1:out", target="add2:a"),
            EdgeDef(id="e8", source="ffn:out", target="add2:b"),
            EdgeDef(id="e9", source="add2:out", target="out:out"),
        ],
    )

    return ArchBlueprint(
        meta=ArchMeta(name="phase5_test", author="test", description=""),
        global_config=GlobalConfig(d_model=32, n_heads=4, n_kv_heads=2, vocab_size=64, max_seq_len=32),
        subgraphs={"block": block_sg},
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding", params={"dim": 32, "vocab_size": 64}),
                NodeDef(
                    id="layers",
                    type="Repeat",
                    params={"subgraph": "block", "times": times, "mod_capacity": mod_cap},
                ),
                NodeDef(id="head", type="Linear", params={"in_dim": 32, "out_dim": 64, "bias": False}),
            ],
            edges=[
                EdgeDef(id="r1", source="in:ids", target="emb:ids"),
                EdgeDef(id="r2", source="emb:out", target="layers:x"),
                EdgeDef(id="r3", source="layers:out", target="head:x"),
                EdgeDef(id="r4", source="head:out", target="out:logits"),
            ],
        ),
    )


def test_weight_binding_validation_errors():
    # Cycle in explicit chain + missing target + shape mismatch
    bp = ArchBlueprint(
        meta=ArchMeta(name="err_test", author="test", description=""),
        global_config=GlobalConfig(d_model=32, n_heads=4, n_kv_heads=2, vocab_size=64, max_seq_len=32),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="a", type="Linear", params={"in_dim": 32, "out_dim": 32, "weight_binding": {"mode": "explicit", "bind_to": "b"}}),
                NodeDef(id="b", type="Linear", params={"in_dim": 32, "out_dim": 32, "weight_binding": {"mode": "explicit", "bind_to": "a"}}),
                NodeDef(id="c", type="Linear", params={"in_dim": 32, "out_dim": 32, "weight_binding": {"mode": "explicit", "bind_to": "missing"}}),
                NodeDef(id="g1", type="RMSNorm", params={"dim": 32, "weight_binding": {"mode": "group_shared", "group_id": "g"}}),
                NodeDef(id="g2", type="RMSNorm", params={"dim": 64, "weight_binding": {"mode": "group_shared", "group_id": "g"}}),
            ],
            edges=[],
        ),
    )
    plan = resolve_weight_bindings(bp)
    errors = [d for d in plan.diagnostics if d.level == "error"]
    assert len(errors) >= 4
    msgs = " | ".join(d.message for d in errors)
    assert "Cycle detected" in msgs
    assert "not found" in msgs
    assert "incompatible" in msgs


def test_shape_infer_repeat_shared_counts_params_once_flops_all():
    bp_unique = _make_repeat_blueprint(ffn_wb=None, times=3)
    bp_shared = _make_repeat_blueprint(ffn_wb={"mode": "repeat_shared"}, times=3)

    res_u = infer_shapes_and_ledger(bp_unique, analyze_dag(bp_unique))
    res_s = infer_shapes_and_ledger(bp_shared, analyze_dag(bp_shared))

    # SwiGLU(32, hidden_dim=85) has 3 * 32 * 85 = 8160 params per layer; sharing across 3 layers saves 2 * 8160 = 16320 params
    assert res_u.ledger.body_params - res_s.ledger.body_params == 2 * (3 * 32 * 85)
    # FLOPs per token must be identical!
    assert res_u.ledger.flops_per_token == res_s.ledger.flops_per_token


def test_codegen_repeat_shared_ties_parameters_and_isolates_mod_state():
    bp = _make_repeat_blueprint(ffn_wb={"mode": "repeat_shared"}, times=3, mod_cap=0.5)
    dag = analyze_dag(bp)
    res = infer_shapes_and_ledger(bp, dag)
    art = generate_pytorch(bp, dag)

    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()

    # 1. Parameter object identity for SwiGLU
    b0 = model.layers[0].inner
    b1 = model.layers[1].inner
    b2 = model.layers[2].inner
    assert b1.ffn.gate_proj.weight is b0.ffn.gate_proj.weight
    assert b2.ffn.up_proj.weight is b0.ffn.up_proj.weight
    assert b2.ffn.down_proj.weight is b0.ffn.down_proj.weight

    # Attention and RMSNorm remain unique
    assert b1.attn.q_proj.weight is not b0.attn.q_proj.weight
    assert b1.norm1.weight is not b0.norm1.weight

    # MoDWrapper ema_threshold buffer is isolated per instance
    assert model.layers[1].ema_threshold is not model.layers[0].ema_threshold

    # 2. Deduplicated parameter count matches ledger
    dedup_params = sum(p.numel() for p in set(model.parameters()))
    assert dedup_params == res.ledger.total_params

    # 3. Forward + backward gradient accumulation works
    x = torch.randint(0, 64, (2, 8))
    logits, loss, _ = model(x, labels=x)
    assert logits.shape == (2, 8, 64)
    loss.backward()
    assert b0.ffn.gate_proj.weight.grad is not None
