"""Tests for Registry V1.1: ParamIdentity, TokenEmbedding/Attention/Repeat handlers, and Explicit Weight Binding."""

from __future__ import annotations

from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.registry.nodes import NODE_REGISTRY, ParamIdentity, ResourceContext
from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, GlobalConfig, GraphDef, NodeDef


def test_param_identity_and_resource_context_defaults() -> None:
    pid = ParamIdentity(param_id="embed", shape=(32000, 512))
    assert pid.param_id == "embed"
    assert pid.shape == (32000, 512)
    assert pid.dtype == "fp16"
    assert pid.tied_to is None

    ctx = ResourceContext(d_model=512, vocab_size=32000, seq_len=1024)
    assert ctx.param_registry == {}
    assert ctx.seen_param_ids == set()


def test_v1_1_registry_handlers_present() -> None:
    for node_type in ("TokenEmbedding", "Attention", "Repeat"):
        spec = NODE_REGISTRY[node_type]
        assert spec.infer_shape is not None
        assert spec.count_params is not None
        assert spec.estimate_flops is not None
        assert spec.validate_config is not None


def test_linear_explicit_weight_binding_and_untied() -> None:
    # 1. Tied with matching shape -> 0 extra params, no error
    bp_tied = ArchBlueprint(
        meta=ArchMeta(name="TiedTest"),
        global_config=GlobalConfig(vocab_size=100, d_model=32, n_heads=2, n_kv_heads=2),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="embed", type="TokenEmbedding", params={"vocab_size": 100, "dim": 32}),
                NodeDef(id="head", type="Linear", params={"in_dim": 32, "out_dim": 100, "tie_weights": True, "tie_to": "embed"}),
            ],
            edges=[
                EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
                EdgeDef(id="e2", **{"from": "embed:out", "to": "head:x"}),
                EdgeDef(id="e3", **{"from": "head:out", "to": "out:logits"}),
            ],
        ),
    )
    inf_tied = infer_shapes_and_ledger(bp_tied, analyze_dag(bp_tied))
    assert not inf_tied.diagnostics
    assert inf_tied.ledger.embed_head_params == 100 * 32

    # 2. Tied with mismatched shape -> error diagnostic
    bp_mismatch = ArchBlueprint(
        meta=ArchMeta(name="MismatchTest"),
        global_config=GlobalConfig(vocab_size=100, d_model=32, n_heads=2, n_kv_heads=2),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="embed", type="TokenEmbedding", params={"vocab_size": 100, "dim": 32}),
                NodeDef(id="head", type="Linear", params={"in_dim": 32, "out_dim": 64, "tie_weights": True, "tie_to": "embed"}),
            ],
            edges=[
                EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
                EdgeDef(id="e2", **{"from": "embed:out", "to": "head:x"}),
                EdgeDef(id="e3", **{"from": "head:out", "to": "out:logits"}),
            ],
        ),
    )
    inf_mismatch = infer_shapes_and_ledger(bp_mismatch, analyze_dag(bp_mismatch))
    assert any(d.level == "error" and "shape mismatch" in d.message for d in inf_mismatch.diagnostics)

    # 3. Untied (tie_weights=False) -> counts in_dim * out_dim even when TokenEmbedding exists
    bp_untied = ArchBlueprint(
        meta=ArchMeta(name="UntiedTest"),
        global_config=GlobalConfig(vocab_size=100, d_model=32, n_heads=2, n_kv_heads=2),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="embed", type="TokenEmbedding", params={"vocab_size": 100, "dim": 32}),
                NodeDef(id="head", type="Linear", params={"in_dim": 32, "out_dim": 100, "tie_weights": False}),
            ],
            edges=[
                EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
                EdgeDef(id="e2", **{"from": "embed:out", "to": "head:x"}),
                EdgeDef(id="e3", **{"from": "head:out", "to": "out:logits"}),
            ],
        ),
    )
    inf_untied = infer_shapes_and_ledger(bp_untied, analyze_dag(bp_untied))
    assert not inf_untied.diagnostics
    assert inf_untied.ledger.embed_head_params == 2 * 100 * 32


def test_mtp_explicit_weight_binding() -> None:
    ctx_tied = ResourceContext(
        d_model=32,
        vocab_size=100,
        seq_len=64,
        has_embed=True,
        param_registry={"embed": ParamIdentity(param_id="embed", shape=(100, 32))},
    )
    mtp_count = NODE_REGISTRY["MTP"].count_params
    assert mtp_count is not None
    assert mtp_count({"dim": 32, "vocab_size": 100, "num_extra_heads": 2}, ctx_tied) == (0, 0, 0)
    assert mtp_count({"dim": 32, "vocab_size": 100, "num_extra_heads": 2, "tie_weights": False}, ctx_tied) == (0, 0, 2 * 32 * 100)
