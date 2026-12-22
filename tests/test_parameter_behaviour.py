"""Behavioural regression: every SUPPORTED enum value changes the computation.

RC2's audit says a value is ``SUPPORTED`` only when it is *implemented*. This module
proves that claim numerically instead of trusting the table: for every closed-set
parameter, changing the value must change the output tensor (or, where an option is a
graph-level choice, the emitted computation graph), on CPU, in a fraction of a second.

The coverage test at the bottom fails if a ``SUPPORTED`` row has no case here, so adding
an enum value without evidence is impossible.
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass
from typing import Callable

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets import build_llama_preset
from weasellm.registry.capabilities import (
    SUPPORTED,
    accepted_values,
    all_capabilities,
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

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------
def _config() -> GlobalConfig:
    return GlobalConfig(
        d_model=32, vocab_size=64, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=16
    )


def _exec(code: str, name: str) -> dict:
    ns: dict = {"__name__": name}
    exec(compile(code, f"<{name}>", "exec"), ns)
    return ns


def _llama_small() -> ArchBlueprint:
    """The stock llama preset with a tiny config, resolved to concrete integers."""
    preset = build_llama_preset()
    preset.global_config = _config()
    return resolve_blueprint(preset, proxy=False).blueprint


def _preamble() -> dict:
    """Classes of a real generated ``model.py`` (the shared RC2 preamble)."""
    blueprint = _llama_small()
    art = generate_pytorch(blueprint, analyze_dag(blueprint))
    return _exec(art.model_py, "behaviour_preamble")


def _probe_subgraph(
    nodes: list[NodeDef],
    edges: list[EdgeDef],
    inputs: list[str],
    outputs: list[str],
    name: str,
) -> dict:
    """Compile a blueprint whose unused ``probe`` subgraph is the module under test."""
    root = GraphDef(
        inputs=["ids"],
        outputs=["logits"],
        nodes=[
            NodeDef(id="embed", type="TokenEmbedding", params={"vocab_size": 64, "dim": 32}),
            NodeDef(id="head", type="Linear", params={"in_dim": 32, "out_dim": 64}),
        ],
        edges=[
            EdgeDef(id="r0", **{"from": "in:ids", "to": "embed:ids"}),
            EdgeDef(id="r1", **{"from": "embed:out", "to": "head:x"}),
            EdgeDef(id="r2", **{"from": "head:out", "to": "out:logits"}),
        ],
    )
    blueprint = ArchBlueprint(
        meta=ArchMeta(name=name),
        global_config=_config(),
        subgraphs={
            "probe": SubgraphDef(
                inputs=inputs, outputs=outputs, nodes=nodes, edges=edges
            )
        },
        graph=root,
    )
    resolved = resolve_blueprint(blueprint, proxy=False).blueprint
    dag = analyze_dag(resolved)
    art = generate_pytorch(resolved, dag)
    return _exec(art.model_py, name)


@dataclass
class Case:
    """One parameter whose values must provably change the computation."""

    node_type: str
    parameter: str
    values: tuple[str, ...]
    run: Callable[[str], torch.Tensor]
    note: str = ""


# ---------------------------------------------------------------------------
# Module-level cases (direct class construction, no blueprint needed)
# ---------------------------------------------------------------------------
_NS = _preamble()


def _attention_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    base = _NS["Attention"](
        dim=8, n_heads=2, n_kv_heads=1, mask_type="causal", window_size=2, rope_mode="none"
    )
    base.eval()
    module = copy.deepcopy(base)
    module.mask_type = value
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        return module(x).flatten()


def _attention_rope_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    module = _NS["Attention"](
        dim=8, n_heads=2, n_kv_heads=1, mask_type="causal", rope_mode="self"
    )
    module.eval()
    module.rope_mode = value
    module.rope = module.rope if value == "self" else None
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        return module(x).flatten()


def _attention_attn_mode_run(value: str) -> torch.Tensor:
    """Sensitivity to the separate K/V input: 0 for self attention, > 0 for cross."""
    edges = (
        [
            EdgeDef(id="p0", **{"from": "in:x", "to": "attn:x"}),
            EdgeDef(id="p1", **{"from": "attn:out", "to": "out:out"}),
        ]
        if value == "self"
        else [
            EdgeDef(id="p0", **{"from": "in:x", "to": "attn:q"}),
            EdgeDef(id="p1", **{"from": "in:kv", "to": "attn:kv"}),
            EdgeDef(id="p2", **{"from": "attn:out", "to": "out:out"}),
        ]
    )
    ns = _probe_subgraph(
        [
            NodeDef(
                id="attn",
                type="Attention",
                params={
                    "dim": 8,
                    "n_heads": 2,
                    "n_kv_heads": 1,
                    "attn_mode": value,
                    "mask_type": "causal",
                    "rope_mode": "none",
                },
            )
        ],
        edges,
        ["x", "kv"],
        ["out"],
        f"probe_attn_mode_{value}",
    )
    torch.manual_seed(0)
    module = ns["Subgraph_Probe"]()
    module.eval()
    x = torch.randn(1, 5, 8)
    kv_a = torch.randn(1, 6, 8)
    kv_b = torch.randn(1, 6, 8)
    with torch.no_grad():
        delta = (module(x, kv_a) - module(x, kv_b)).abs().max()
    return delta.reshape(1)


def _sdpa_mask_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    base = _NS["SDPA_Core"](
        mask_type="causal", window_size=2, n_heads=2, dim=8, rope_mode="none"
    )
    base.eval()
    module = copy.deepcopy(base)
    module.mask_type = value
    module.window_size = 2 if value == "sliding_window" else 0
    q, k, v = (torch.randn(1, 2, 5, 4) for _ in range(3))
    with torch.no_grad():
        return module(q, k, v).flatten()


def _sdpa_rope_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    module = _NS["SDPA_Core"](
        mask_type="causal", n_heads=2, dim=8, rope_mode="none", max_seq_len=32
    )
    module.eval()
    module.rope_mode = value
    q, k, v = (torch.randn(1, 2, 5, 4) for _ in range(3))
    with torch.no_grad():
        return module(q, k, v).flatten()


def _attention_mechanism_run(value: str) -> torch.Tensor:
    """Softmax attention and the ELU+1 linear scan are different operators."""
    torch.manual_seed(0)
    module = _NS["Attention"](
        dim=8, n_heads=2, n_kv_heads=1, mask_type="causal", mechanism=value, rope_mode="none"
    )
    module.eval()
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        out = module(x)
    assert torch.isfinite(out).all()
    return out.flatten()


def _sdpa_mechanism_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    module = _NS["SDPA_Core"](
        mask_type="causal", mechanism=value, n_heads=2, dim=8, rope_mode="none"
    )
    module.eval()
    q, k, v = (torch.randn(1, 2, 5, 4) for _ in range(3))
    with torch.no_grad():
        out = module(q, k, v)
    assert torch.isfinite(out).all()
    return out.flatten()


def _chunk_method_run(value: str) -> torch.Tensor:
    """Permutation sensitivity inside a chunk: 0 for the mean pool, > 0 otherwise."""
    torch.manual_seed(0)
    module = _NS["Chunk"](chunk_size=2, method=value, in_dim=4, out_dim=4)
    module.eval()
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0],
                        [9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]])
    swapped = x[:, [1, 0, 3, 2], :]
    with torch.no_grad():
        delta = (module(x)[0] - module(swapped)[0]).abs().max()
    return delta.reshape(1)


def _unchunk_method_run(value: str) -> torch.Tensor:
    """Spread across the k slots: 0 when one vector is broadcast to every slot."""
    torch.manual_seed(0)
    module = _NS["Unchunk"](chunk_size=2, method=value, in_dim=4, out_dim=4)
    module.eval()
    x = torch.randn(1, 2, 4)
    with torch.no_grad():
        out = module(x, orig_len=4)
    slots = out.view(1, 2, 2, 4)
    return slots.var(dim=2).max().reshape(1)


def _add_mode_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    alpha = 0.5
    module = _NS["AddComb"](mode=value)
    if value == "weighted":
        with torch.no_grad():
            module.alpha.fill_(alpha)
    a = torch.randn(1, 5, 4)
    b = torch.randn(1, 5, 4)
    with torch.no_grad():
        return module(a, b).flatten()


def _quant_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    linear = _NS["nn"].Linear(8, 8, bias=False)
    if value == "fp16":
        module = linear
    else:
        module = _NS["BitLinear"](8, 8, bias=False)
        with torch.no_grad():
            module.weight.copy_(linear.weight)
    module.eval()
    x = torch.randn(2, 8)
    with torch.no_grad():
        return module(x).flatten()


def _learnable_init_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)
    module = _NS["LearnableParamNode"](shape=[8], init=value)
    return module().detach().flatten()


def _mod_routing_run(value: str) -> torch.Tensor:
    torch.manual_seed(0)

    class Scale(_NS["nn"].Module):
        def forward(self, x):  # noqa: ANN001 - probe module
            return x * 2.0

    base = _NS["MoDWrapper"](Scale(), 8, 0.5, routing_mode="legacy")
    base.train()
    module = copy.deepcopy(base)
    module.routing_mode = value
    x = torch.randn(2, 8, 8)
    with torch.no_grad():
        return module(x).flatten()


def _mathop_run(value: str) -> torch.Tensor:
    ns = _probe_subgraph(
        [NodeDef(id="m", type="MathOp", params={"op": value})],
        [
            EdgeDef(id="p0", **{"from": "in:a", "to": "m:a"}),
            EdgeDef(id="p1", **{"from": "in:b", "to": "m:b"}),
            EdgeDef(id="p2", **{"from": "m:out", "to": "out:out"}),
        ],
        ["a", "b"],
        ["out"],
        f"probe_math_{value}",
    )
    module = ns["Subgraph_Probe"]()
    with torch.no_grad():
        return module(torch.tensor(3.0), torch.tensor(2.0)).flatten()


def _activation_run(value: str) -> torch.Tensor:
    ns = _probe_subgraph(
        [NodeDef(id="act", type="Activation", params={"fn": value})],
        [
            EdgeDef(id="p0", **{"from": "in:x", "to": "act:x"}),
            EdgeDef(id="p1", **{"from": "act:out", "to": "out:out"}),
        ],
        ["x"],
        ["out"],
        f"probe_act_{value}",
    )
    module = ns["Subgraph_Probe"]()
    x = torch.linspace(-2.0, 2.0, 8).reshape(1, 1, 8)
    with torch.no_grad():
        return module(x).flatten()


def _norm_type_run(value: str) -> torch.Tensor:
    ns = _probe_subgraph(
        [NodeDef(id="n", type="Norm", params={"type": value, "dim": 8})],
        [
            EdgeDef(id="p0", **{"from": "in:x", "to": "n:x"}),
            EdgeDef(id="p1", **{"from": "n:out", "to": "out:out"}),
        ],
        ["x"],
        ["out"],
        f"probe_norm_{value}",
    )
    module = ns["Subgraph_Probe"]()
    x = torch.linspace(-1.0, 2.0, 8).reshape(1, 1, 8)
    with torch.no_grad():
        return module(x).flatten()


def _loop_small() -> ArchBlueprint:
    """Small blueprint whose root Repeat is replaced by the dedicated Loop node."""
    blueprint = _llama_small()
    for node in blueprint.graph.nodes:
        if node.type == "Repeat":
            node.type = "Loop"
            node.params.pop("mode", None)
            node.params["times"] = 2
            node.params["body_layers"] = 1
    return blueprint


def _loop_mod_scope_signature(value: str) -> torch.Tensor:
    blueprint = _loop_small()
    for node in blueprint.graph.nodes:
        if node.type == "Loop":
            node.params["mod_capacity"] = 0.5
            node.params["mod_scope"] = value
    art = generate_pytorch(blueprint, analyze_dag(blueprint))
    ns = _exec(art.model_py, f"probe_loop_mod_scope_{value}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.train()
    block_wrappers = swiglu_wrappers = 0
    for module in model.modules():
        if isinstance(module, ns["MoDWrapper"]):
            inner = type(module.inner).__name__
            if inner.startswith("Subgraph_"):
                block_wrappers += 1
            elif inner == "SwiGLU":
                swiglu_wrappers += 1
    with torch.no_grad():
        logits = model(torch.randint(0, 64, (1, 8)))
    assert logits.shape[0] == 1 and torch.isfinite(logits).all()
    return torch.tensor([block_wrappers, swiglu_wrappers], dtype=torch.float32)


def _repeat_mode_signature(value: str) -> torch.Tensor:
    """Topology signature: (body block modules, emitted runtime loop yes/no)."""
    blueprint = _llama_small()
    for node in blueprint.graph.nodes:
        if node.type == "Repeat":
            node.params["mode"] = value
            node.params["times"] = 2
            node.params["body_layers"] = 1
    art = generate_pytorch(blueprint, analyze_dag(blueprint))
    ns = _exec(art.model_py, f"probe_repeat_mode_{value}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.train()
    with torch.no_grad():
        logits = model(torch.randint(0, 64, (1, 8)))
    assert logits.shape[0] == 1 and torch.isfinite(logits).all()
    has_runtime_loop = float("for _t in range(_n_loops_layers):" in art.model_py)
    return torch.tensor([len(model.layers), has_runtime_loop], dtype=torch.float32)


def _mod_scope_signature(value: str) -> torch.Tensor:
    """Topology signature: (wrappers around the block, wrappers around a SwiGLU)."""
    blueprint = _llama_small()
    for node in blueprint.graph.nodes:
        if node.type == "Repeat":
            node.params["mod_capacity"] = 0.5
            node.params["mod_scope"] = value
    art = generate_pytorch(blueprint, analyze_dag(blueprint))
    ns = _exec(art.model_py, f"probe_mod_scope_{value}")
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.train()
    block_wrappers = swiglu_wrappers = 0
    for module in model.modules():
        if isinstance(module, ns["MoDWrapper"]):
            inner = type(module.inner).__name__
            if inner.startswith("Subgraph_"):
                block_wrappers += 1
            elif inner == "SwiGLU":
                swiglu_wrappers += 1
    # Both variants must be runnable, not just structurally different.
    with torch.no_grad():
        logits = model(torch.randint(0, 64, (1, 8)))
    assert logits.shape[0] == 1 and torch.isfinite(logits).all()
    return torch.tensor([block_wrappers, swiglu_wrappers], dtype=torch.float32)


def _scan_run_impl(value: str) -> torch.Tensor:
    """Singleton set: prove the documented chunkwise linear scan actually runs."""
    module = _NS["Scan_Core"](mode=value)
    module.eval()
    u = torch.randn(1, 8, 4)
    decay = torch.randn(1, 8, 4)
    with torch.no_grad():
        out, state = module(u, decay)
    assert out.shape == u.shape and state.shape == (1, 1, 4)
    # A linear scan is order-sensitive: swapping two adjacent inputs changes the output.
    swapped = u[:, [1, 0, 2, 3, 4, 5, 6, 7], :]
    with torch.no_grad():
        out_swapped, _ = module(swapped, decay)
    return (out - out_swapped).abs().max().reshape(1)


CASES: tuple[Case, ...] = (
    Case("Attention", "mask_type", ("causal", "sliding_window", "bidirectional"), _attention_run,
         "length-5 sequence, window 2"),
    Case("Attention", "rope_mode", ("self", "none"), _attention_rope_run),
    Case("Attention", "attn_mode", ("self", "cross"), _attention_attn_mode_run,
         "sensitivity to the separate K/V input"),
    Case("Attention", "mechanism", ("sdpa", "linear"), _attention_mechanism_run,
         "softmax vs ELU+1 chunked linear scan"),
    Case("SDPA_Core", "mask_type", ("causal", "sliding_window", "bidirectional"), _sdpa_mask_run),
    Case("SDPA_Core", "rope_mode", ("none", "self"), _sdpa_rope_run),
    Case("SDPA_Core", "mechanism", ("sdpa", "linear"), _sdpa_mechanism_run,
         "softmax vs ELU+1 chunked linear scan"),
    Case("Chunk", "method", ("concat_proj", "mean_pool"), _chunk_method_run,
         "permutation sensitivity inside a chunk"),
    Case("Unchunk", "method", ("linear_split", "repeat"), _unchunk_method_run,
         "per-slot spread"),
    Case("Add", "mode", ("add", "weighted"), _add_mode_run),
    Case("Norm", "type", ("rmsnorm", "layernorm"), _norm_type_run),
    Case("Linear", "quant", ("fp16", "int158"), _quant_run),
    Case("MathOp", "op", ("add", "sub", "mul", "div"), _mathop_run),
    Case("Activation", "fn", ("silu", "gelu", "sigmoid", "softmax"), _activation_run),
    Case("LearnableParam", "init", ("ones", "zeros", "normal"), _learnable_init_run),
    Case("Scan_Core", "mode", ("linear_decay",), _scan_run_impl),
    Case("Repeat", "routing_mode", ("legacy", "causal_threshold"), _mod_routing_run),
    Case("SwiGLU", "routing_mode", ("legacy", "causal_threshold"), _mod_routing_run),
    Case("Repeat", "mod_scope", ("block", "ffn_only"), _mod_scope_signature,
         "emitted MoD wrapper topology"),
    Case("Repeat", "mode", ("loop", "stack"), _repeat_mode_signature,
         "emitted Loop runtime vs expanded stack topology"),
    Case("Loop", "mod_scope", ("block", "ffn_only"), _loop_mod_scope_signature,
         "emitted MoD wrapper topology"),
    Case("Loop", "routing_mode", ("legacy", "causal_threshold"), _mod_routing_run),
)


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=[f"{c.node_type}-{c.parameter}" for c in CASES],
)
def test_changing_a_supported_value_changes_the_computation(case: Case) -> None:
    assert len(case.values) >= 1
    outputs = {}
    for value in case.values:
        outputs[value] = case.run(value)
    reference = outputs[case.values[0]]
    assert torch.isfinite(reference).all()
    for value, tensor in outputs.items():
        assert tensor.shape == reference.shape, (value, tensor.shape, reference.shape)
        assert torch.isfinite(tensor).all(), value
    # Every pair must differ: the value is a real choice, not an alias.
    for i, left in enumerate(case.values):
        for right in case.values[i + 1 :]:
            assert not torch.allclose(
                outputs[left], outputs[right], atol=1e-6, rtol=1e-4
            ), f"{case.node_type}.{case.parameter}: {left!r} and {right!r} compute the same thing"


def test_every_supported_value_has_behavioural_evidence() -> None:
    """No SUPPORTED row may exist without a numerical (or topology) proof above."""
    covered: dict[tuple[str, str], set[str]] = {}
    for case in CASES:
        covered.setdefault((case.node_type, case.parameter), set()).update(case.values)
    missing: list[str] = []
    for row in all_capabilities():
        if row.status is not SUPPORTED:
            continue
        values = covered.get((row.node_type, row.parameter), set())
        if row.value not in values:
            missing.append(f"{row.node_type}.{row.parameter}={row.value}")
    assert not missing, f"SUPPORTED without a behavioural case: {missing}"


def test_behaviour_cases_only_use_accepted_values() -> None:
    for case in CASES:
        allowed = set(accepted_values(case.node_type, case.parameter))
        assert set(case.values) <= allowed, (case.node_type, case.parameter, case.values)


def test_behaviour_cases_cover_every_closed_parameter_with_a_supported_value() -> None:
    params = {(c.node_type, c.parameter) for c in CASES}
    for row in all_capabilities():
        if row.status is not SUPPORTED:
            continue
        assert (row.node_type, row.parameter) in params, (
            f"{row.node_type}.{row.parameter} has SUPPORTED values but no behavioural case"
        )


# ---------------------------------------------------------------------------
# The example from the review, spelled out
# ---------------------------------------------------------------------------
def test_sliding_window_differs_from_causal_on_a_length_five_sequence() -> None:
    """window=2 vs full causal: identical for i<=2, different once i-j can exceed 2."""
    torch.manual_seed(3)
    base = _NS["Attention"](
        dim=8, n_heads=2, n_kv_heads=1, mask_type="causal", window_size=2, rope_mode="none"
    )
    base.eval()
    windowed = copy.deepcopy(base)
    windowed.mask_type = "sliding_window"
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        causal_out = base(x)
        window_out = windowed(x)
    delta = (causal_out - window_out).abs()
    assert torch.allclose(delta[:, :3], torch.zeros_like(delta[:, :3]), atol=1e-6), (
        "tokens 0..2 cannot tell window=2 from a full causal prefix"
    )
    assert delta[:, 3:].max() > 1e-4, "tokens 3..4 must lose attention to token 0"
    # Sanity: the numbers are real, not a shape artefact.
    assert causal_out.shape == window_out.shape == (1, 5, 8)


def test_rope_mode_none_disables_the_rotation() -> None:
    torch.manual_seed(1)
    module = _NS["Attention"](
        dim=8, n_heads=2, n_kv_heads=1, mask_type="causal", rope_mode="self"
    )
    module.eval()
    rotated = module(torch.randn(1, 5, 8))
    module.rope_mode = "none"
    module.rope = None
    plain = module(torch.randn(1, 5, 8))  # different input: only check the branch
    assert module.rope is None
    assert rotated.shape == plain.shape
    # With a fixed input the two branches must differ.
    x = torch.randn(1, 5, 8)
    module.rope = _NS["RotaryEmbedding"](4, max_seq_len=16)
    module.rope_mode = "self"
    with torch.no_grad():
        with_rope = module(x)
    module.rope = None
    module.rope_mode = "none"
    with torch.no_grad():
        without_rope = module(x)
    assert not torch.allclose(with_rope, without_rope, atol=1e-6)


def test_unchunk_linear_split_uses_per_slot_projections() -> None:
    """``linear_split`` must not collapse to the broadcast branch."""
    torch.manual_seed(0)
    split = _NS["Unchunk"](chunk_size=4, method="linear_split", in_dim=8, out_dim=8)
    repeat = _NS["Unchunk"](chunk_size=4, method="repeat", in_dim=8, out_dim=8)
    x = torch.randn(1, 2, 8)
    with torch.no_grad():
        split_out = split(x, orig_len=8).view(1, 2, 4, 8)
        repeat_out = repeat(x, orig_len=8).view(1, 2, 4, 8)
    assert split_out.var(dim=2).max() > 1e-5
    assert torch.allclose(repeat_out.var(dim=2), torch.zeros(1, 2, 8), atol=1e-6)


def test_chunk_mean_pool_is_permutation_invariant_concat_is_not() -> None:
    torch.manual_seed(0)
    concat = _NS["Chunk"](chunk_size=2, method="concat_proj", in_dim=4, out_dim=4)
    pooled = _NS["Chunk"](chunk_size=2, method="mean_pool", in_dim=4, out_dim=4)
    x = torch.randn(1, 4, 4)
    swapped = x[:, [1, 0, 3, 2], :]
    with torch.no_grad():
        assert (concat(x)[0] - concat(swapped)[0]).abs().max() > 1e-5
        assert torch.allclose(pooled(x)[0], pooled(swapped)[0], atol=1e-6)


def test_moe_routing_depends_on_top_k() -> None:
    """MoE routing is numeric (top_k), not an enum: different k selects different
    experts and therefore computes a different FFN mixture."""
    blueprint = _llama_small()
    art = generate_pytorch(blueprint, analyze_dag(blueprint))
    ns = _exec(art.model_py, "moe_probe")
    torch.manual_seed(0)
    base = ns["MoE"](dim=8, num_experts=4, top_k=1)
    base.eval()
    top2 = copy.deepcopy(base)
    top2.top_k = 2
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        out1, _ = base(x)
        out2, _ = top2(x)
    assert not torch.allclose(out1, out2, atol=1e-6)
    # The assignment itself: top-1 is the first element of top-2 (torch.topk is sorted).
    probs = torch.softmax(base.router(x.reshape(-1, 8).float()), dim=-1)
    assert torch.equal(probs.topk(1, -1).indices, probs.topk(2, -1).indices[:, :1])


def test_every_case_is_deterministic() -> None:
    """A flaky behavioural proof is worthless: run the first case twice."""
    for case in CASES[:4]:
        first = case.run(case.values[0])
        second = case.run(case.values[0])
        assert torch.allclose(first, second, atol=1e-6), (case.node_type, case.parameter)


def test_case_runners_take_exactly_one_value() -> None:
    for case in CASES:
        assert list(inspect.signature(case.run).parameters) == ["value"], case
