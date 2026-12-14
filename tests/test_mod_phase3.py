import torch
import torch.nn as nn

from weasellm.compiler.codegen import _PREAMBLE, _emit_module_init


def _load_mod_wrapper():
    ns: dict = {}
    exec(_PREAMBLE, ns)
    return ns["MoDWrapper"]


MoDWrapper = _load_mod_wrapper()
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.registry.nodes import NODE_REGISTRY, ResourceContext
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    SubgraphDef,
)


def test_mod_wrapper_legacy_rates():
    inner = nn.Linear(8, 8, bias=False)
    # The default must be the causal mode: 'legacy' is now an explicit inference-only
    # choice (its full-sequence top-k leaks future tokens during training).
    default_mod = MoDWrapper(inner, dim=8, capacity=0.5)
    assert default_mod.routing_mode == "causal_threshold"
    assert default_mod.last_target_rate == 0.5

    mod = MoDWrapper(inner, dim=8, capacity=0.5, routing_mode="legacy")
    assert mod.routing_mode == "legacy"
    assert mod.last_target_rate == 0.5

    x = torch.randn(2, 6, 8)
    mod.train()
    y = mod(x)
    assert y.shape == x.shape
    assert mod.last_actual_rate == 0.5

    mod.eval()
    y_eval = mod(x)
    assert y_eval.shape == x.shape
    assert 0.0 <= mod.last_actual_rate <= 1.0


def test_mod_wrapper_causal_threshold_no_future_leakage_and_grad():
    torch.manual_seed(0)
    inner = nn.Linear(8, 8, bias=False)
    mod = MoDWrapper(inner, dim=8, capacity=0.5, routing_mode="causal_threshold")
    mod.ema_threshold.fill_(0.0)  # select all tokens so gradient always flows
    mod.train()

    x1 = torch.randn(1, 5, 8)
    x2 = x1.clone()
    x2[:, 3:, :] = torch.randn(1, 2, 8)  # mutate future tokens

    y1 = mod(x1)
    y2 = mod(x2)
    # Earlier tokens must be identical (strictly causal, zero future-token dependency)
    assert torch.allclose(y1[:, :3, :], y2[:, :3, :], atol=1e-6)
    assert mod.last_actual_rate == 1.0

    # Gradient must flow through router score in train()
    loss = y1.sum()
    loss.backward()
    assert mod.router.weight.grad is not None
    assert mod.router.weight.grad.abs().sum().item() > 0.0


def test_mod_wrapper_causal_threshold_empty_mask():
    inner = nn.Linear(8, 8, bias=False)
    x = torch.randn(2, 4, 8)

    mod_res = MoDWrapper(inner, dim=8, capacity=0.5, residual_inner=True, routing_mode="causal_threshold")
    mod_res.ema_threshold.fill_(2.0)  # sigmoid < 2.0 -> empty mask
    mod_res.train()
    y_res = mod_res(x)
    assert torch.equal(y_res, x)
    assert mod_res.last_actual_rate == 0.0

    mod_no_res = MoDWrapper(inner, dim=8, capacity=0.5, residual_inner=False, routing_mode="causal_threshold")
    mod_no_res.ema_threshold.fill_(2.0)
    mod_no_res.train()
    y_no_res = mod_no_res(x)
    assert torch.equal(y_no_res, torch.zeros_like(x))
    assert mod_no_res.last_actual_rate == 0.0


def test_emit_module_init_routing_mode():
    n_leg = NodeDef(
        id="ffn_leg",
        type="SwiGLU",
        params={"dim": 64, "mod_capacity": 0.5, "routing_mode": "legacy"},
    )
    n_default = NodeDef(id="ffn_default", type="SwiGLU", params={"dim": 64, "mod_capacity": 0.5})
    n_ct = NodeDef(
        id="ffn_ct",
        type="SwiGLU",
        params={"dim": 64, "mod_capacity": 0.5, "routing_mode": "causal_threshold"},
    )
    bp = ArchBlueprint(
        meta=ArchMeta(name="test_mod"),
        global_config=GlobalConfig(d_model=64, vocab_size=128, max_seq_len=32),
        graph=GraphDef(nodes=[n_leg, n_default, n_ct], edges=[]),
    )
    s_leg = _emit_module_init(n_leg, bp)
    s_default = _emit_module_init(n_default, bp)
    s_ct = _emit_module_init(n_ct, bp)
    # The mode is always named, even when it is the default: a reviewer of model.py must
    # never have to know a distant class default to see how tokens are routed.
    assert "routing_mode='legacy'" in s_leg
    assert "INFERENCE-ONLY" in s_leg
    assert "routing_mode='causal_threshold'" in s_default
    assert "routing_mode='causal_threshold'" in s_ct
    assert "INFERENCE-ONLY" not in s_default


def test_mod_registry_and_repeat_attention_lint():
    assert "MoD" in NODE_REGISTRY
    spec = NODE_REGISTRY["MoD"]
    assert spec.weight_binding is not None
    assert spec.aux_loss_spec is not None
    ctx = ResourceContext(d_model=64, vocab_size=128, seq_len=32, param_mult=2)
    _, total_p, active_p = spec.count_params({"dim": 64, "capacity": 0.25}, ctx)
    assert total_p == 128
    assert active_p == 128

    bp = ArchBlueprint(
        meta=ArchMeta(name="test_mod_lint"),
        global_config=GlobalConfig(d_model=64, vocab_size=128, max_seq_len=32),
        graph=GraphDef(
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding", params={"vocab_size": 128, "dim": 64}),
                NodeDef(
                    id="rep",
                    type="Repeat",
                    params={"subgraph": "blk", "times": 1, "mod_capacity": 0.5, "mod_scope": "block"},
                ),
            ],
            edges=[EdgeDef(id="e1", source="emb:out", target="rep:x")],
        ),
        subgraphs={
            "blk": SubgraphDef(
                inputs=["x"],
                outputs=["out"],
                nodes=[
                    NodeDef(
                        id="attn",
                        type="Attention",
                        params={"dim": 64, "n_heads": 4, "n_kv_heads": 4},
                    )
                ],
                edges=[
                    EdgeDef(id="se1", source="blk:x", target="attn:x"),
                    EdgeDef(id="se2", source="attn:out", target="blk:out"),
                ],
            )
        },
    )
    dag = analyze_dag(bp)
    res = infer_shapes_and_ledger(bp, dag)
    warnings = [d for d in res.diagnostics if d.level == "warn"]
    assert any("mod_scope='ffn_only'" in d.message for d in warnings)
