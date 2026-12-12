"""Metadata, default params, and dynamic port rules for the 10 v0.4 primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from weasellm.schema import NodeDef, NodeType, ParamValue, SubgraphDef, SymbolicDim, TensorShape


@dataclass(frozen=True)
class ResourceContext:
    """Context passed to node resource-accounting handlers."""

    d_model: int
    vocab_size: int
    seq_len: int
    param_mult: int = 1
    flops_mult: float = 1.0
    seq_scale: float = 1.0
    active_scale: float = 1.0
    has_embed: bool = True


@dataclass(frozen=True)
class NodeSpec:
    """Static specification of an WeaselLM primitive block."""

    node_type: NodeType
    category: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    default_params: dict[str, ParamValue] = field(default_factory=dict)
    milestone: str = "M0"
    schema_version: str = "1.0"
    params_schema: dict[str, Any] = field(default_factory=dict)
    infer_shape: Callable[[dict[str, Any], dict[str, TensorShape], ResourceContext], dict[str, TensorShape]] | None = None
    count_params: Callable[[dict[str, Any], ResourceContext], tuple[int, int, int]] | None = None
    estimate_flops: Callable[[dict[str, Any], ResourceContext], int] | None = None
    validate_config: Callable[[str, dict[str, Any], str | None], list[dict[str, Any]]] | None = None
    emit_code: Any = None
    weight_binding: Any = None
    aux_loss_spec: Any = None
    runtime_state_spec: Any = None
    backend_hints: Any = None
    gui_meta: Any = None
    migrate_schema: Any = None


# ---------------------------------------------------------------------------
# V1 Node Handlers (First-Batch: Linear, RMSNorm, Add, SwiGLU, MTP)
# ---------------------------------------------------------------------------

def _rmsnorm_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    dim = int(p.get("dim", ctx.d_model))
    return {"out": in_shapes["x"] if "x" in in_shapes else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]}


def _rmsnorm_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    params = dim * ctx.param_mult
    return (params, params, 0)


def _rmsnorm_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    return int(round(2 * dim * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


def _swiglu_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    dim = int(p.get("dim", ctx.d_model))
    return {"out": in_shapes["x"] if "x" in in_shapes else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]}


def _swiglu_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    mult = float(p.get("mult", 2.6667))
    d_ff = int(round(dim * mult))
    ffn_params = 3 * dim * d_ff
    ffn_mod_cap = float(p.get("mod_capacity", 1.0))
    eff_act = ctx.active_scale * (ffn_mod_cap if ffn_mod_cap < 1.0 else 1.0)
    router_p = dim if ffn_mod_cap < 1.0 else 0
    body = (ffn_params + router_p) * ctx.param_mult
    active_body = int(round((ffn_params * eff_act + router_p) * ctx.param_mult))
    return (body, active_body, 0)


def _swiglu_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    mult = float(p.get("mult", 2.6667))
    d_ff = int(round(dim * mult))
    ffn_params = 3 * dim * d_ff
    ffn_mod_cap = float(p.get("mod_capacity", 1.0))
    eff_act = ctx.active_scale * (ffn_mod_cap if ffn_mod_cap < 1.0 else 1.0)
    return int(round(2 * ffn_params * ctx.flops_mult * ctx.seq_scale * eff_act))


def _linear_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    out_dim = int(p.get("out_dim", ctx.vocab_size))
    if "x" in in_shapes:
        base_shp = list(in_shapes["x"])
        base_shp[-1] = out_dim
        return {"out": base_shp}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), out_dim]}


def _linear_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    if bool(p.get("tie_weights", False)):
        return (0, 0, 0)
    in_dim = int(p.get("in_dim", ctx.d_model))
    out_dim = int(p.get("out_dim", ctx.vocab_size))
    bias = bool(p.get("bias", False))
    lin_params = (in_dim * out_dim + (out_dim if bias else 0)) * ctx.param_mult
    if out_dim == ctx.vocab_size:
        return (0, 0, lin_params)
    return (lin_params, lin_params, 0)


def _linear_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    in_dim = int(p.get("in_dim", ctx.d_model))
    out_dim = int(p.get("out_dim", ctx.vocab_size))
    return int(round(2 * in_dim * out_dim * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


def _add_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    if "a" in in_shapes:
        return {"out": in_shapes["a"]}
    if "b" in in_shapes:
        return {"out": in_shapes["b"]}
    return {}


def _add_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    if str(p.get("mode", "add")) == "weighted":
        params = 1 * ctx.param_mult
        return (params, params, 0)
    return (0, 0, 0)


def _add_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    return 0


def _add_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    if str(p.get("mode", "add")) == "gated":
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "Add(mode='gated') is not implemented yet",
            }
        ]
    return []


def _mtp_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    v_size = int(p.get("vocab_size", ctx.vocab_size))
    return {"aux": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), v_size]}


def _mtp_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    if ctx.has_embed:
        return (0, 0, 0)
    dim = int(p.get("dim", ctx.d_model))
    v_size = int(p.get("vocab_size", ctx.vocab_size))
    n_extra = int(p.get("num_extra_heads", 2))
    params = n_extra * dim * v_size * ctx.param_mult
    return (0, 0, params)


def _mtp_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    v_size = int(p.get("vocab_size", ctx.vocab_size))
    n_extra = int(p.get("num_extra_heads", 2))
    return int(round(2 * n_extra * dim * v_size * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


NODE_REGISTRY: dict[NodeType, NodeSpec] = {
    "TokenEmbedding": NodeSpec(
        node_type="TokenEmbedding",
        category="IO",
        inputs=("ids",),
        outputs=("out",),
        default_params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        milestone="M0",
    ),
    "RMSNorm": NodeSpec(
        node_type="RMSNorm",
        category="Norm",
        inputs=("x",),
        outputs=("out",),
        default_params={"dim": "$d_model", "eps": 1e-6},
        milestone="M0",
        infer_shape=_rmsnorm_infer_shape,
        count_params=_rmsnorm_count_params,
        estimate_flops=_rmsnorm_estimate_flops,
        validate_config=lambda nid, p, sg: [],
    ),
    "Attention": NodeSpec(
        node_type="Attention",
        category="Sequence",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "dim": "$d_model",
            "n_heads": "$n_heads",
            "n_kv_heads": "$n_kv_heads",
            "attn_mode": "self",
            "rope_mode": "self",
            "mask_type": "causal",
            "window_size": 512,
        },
        milestone="M0",
    ),
    "MLA": NodeSpec(
        node_type="MLA",
        category="SequenceMixing",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "dim": "$d_model",
            "n_heads": "$n_heads",
            "kv_lora_rank": 128,
            "q_lora_rank": 128,
            "qk_nope_head_dim": 48,
            "qk_rope_head_dim": 16,
            "v_head_dim": 64,
            "rope_base": 10000.0,
        },
        milestone="M0",
    ),
    "SwiGLU": NodeSpec(
        node_type="SwiGLU",
        category="FFN",
        inputs=("x",),
        outputs=("out",),
        default_params={"dim": "$d_model", "mult": 2.6667},
        milestone="M0",
        infer_shape=_swiglu_infer_shape,
        count_params=_swiglu_count_params,
        estimate_flops=_swiglu_estimate_flops,
        validate_config=lambda nid, p, sg: [],
    ),
    "MoE": NodeSpec(
        node_type="MoE",
        category="FFN",
        inputs=("x",),
        outputs=("out",),
        default_params={"dim": "$d_model", "num_experts": 8, "top_k": 2, "mult": 2.6667},
        milestone="M3",
    ),
    "Linear": NodeSpec(
        node_type="Linear",
        category="Projection",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "in_dim": "$d_model",
            "out_dim": "$vocab_size",
            "bias": False,
            "tie_weights": False,
            "tie_to": "",
            "quant": "fp16",
        },
        milestone="M0",
        infer_shape=_linear_infer_shape,
        count_params=_linear_count_params,
        estimate_flops=_linear_estimate_flops,
        validate_config=lambda nid, p, sg: (
            [{"node_id": nid, "subgraph_id": sg, "level": "error", "message": "Linear in_dim/out_dim must be > 0"}]
            if int(p.get("in_dim", 1)) <= 0 or int(p.get("out_dim", 1)) <= 0
            else []
        ),
    ),
    "Add": NodeSpec(
        node_type="Add",
        category="Combinator",
        inputs=("a", "b"),
        outputs=("out",),
        default_params={"mode": "add"},
        milestone="M0",
        infer_shape=_add_infer_shape,
        count_params=_add_count_params,
        estimate_flops=_add_estimate_flops,
        validate_config=_add_validate_config,
    ),
    "Repeat": NodeSpec(
        node_type="Repeat",
        category="Control",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "subgraph": "",
            "times": "$n_layers",
            "share_weights": False,
            "scalable": True,
        },
        milestone="M0",
    ),
    "Chunk": NodeSpec(
        node_type="Chunk",
        category="Multiscale",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "chunk_size": 4,
            "method": "concat_proj",
            "out_dim": "$d_model",
            "pad_to_multiple": True,
        },
        milestone="M3",
    ),
    "Unchunk": NodeSpec(
        node_type="Unchunk",
        category="Multiscale",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "chunk_size": 4,
            "method": "linear_split",
            "out_dim": "$d_model",
            "source_chunk": "",
        },
        milestone="M3",
    ),
    # Level 3: Open Tensor Algebra Primitives (9, incl. Linear above)
    "Split": NodeSpec(
        node_type="Split",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out_0", "out_1"),
        default_params={"dim": -1, "sizes": [2, 2]},
        milestone="L3",
    ),
    "Concat": NodeSpec(
        node_type="Concat",
        category="L3_Algebra",
        inputs=("in_0", "in_1"),
        outputs=("out",),
        default_params={"dim": -1, "num_inputs": 2},
        milestone="L3",
    ),
    "Reshape": NodeSpec(
        node_type="Reshape",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"shape_expr": "[B, S, n_heads, -1]"},
        milestone="L3",
    ),
    "Permute": NodeSpec(
        node_type="Permute",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"dims": [0, 2, 1, 3]},
        milestone="L3",
    ),
    "MathOp": NodeSpec(
        node_type="MathOp",
        category="L3_Algebra",
        inputs=("a", "b"),
        outputs=("out",),
        default_params={"op": "add"},
        milestone="L3",
    ),
    "Activation": NodeSpec(
        node_type="Activation",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"fn": "silu"},
        milestone="L3",
    ),
    "Norm": NodeSpec(
        node_type="Norm",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"type": "rmsnorm", "dim": "$d_model"},
        milestone="L3",
    ),
    "RoPE": NodeSpec(
        node_type="RoPE",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"n_heads": 1, "rope_base": 10000.0},
        milestone="L3",
    ),
    "LearnableParam": NodeSpec(
        node_type="LearnableParam",
        category="L3_Algebra",
        inputs=(),
        outputs=("out",),
        default_params={"shape": [1], "init": "ones"},
        milestone="L3",
    ),
    # Level 3: Protected Sequence Mixing Cores (2)
    "SDPA_Core": NodeSpec(
        node_type="SDPA_Core",
        category="L3_Core",
        inputs=("q", "k", "v"),
        outputs=("out",),
        default_params={"mask_type": "causal", "window_size": 512, "scale": 0.0},
        milestone="L3",
    ),
    "Scan_Core": NodeSpec(
        node_type="Scan_Core",
        category="L3_Core",
        inputs=("u", "decay"),
        outputs=("out", "state_out"),
        default_params={"mode": "linear_decay"},
        milestone="L3",
    ),
    # Level 3: Ultimate Escape Hatch
    "TensorWrangle": NodeSpec(
        node_type="TensorWrangle",
        category="L3_Wrangle",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "label": "自定义张量算子 (Wrangle)",
            "inputs": ["x"],
            "outputs": ["out"],
            "init_code": "self.lam = nn.Parameter(torch.tensor(0.8))",
            "forward_code": "out = self.lam * x",
            "output_shapes": {"out": "same_as(x)"},
        },
        milestone="L3",
    ),
    # Level 0: Multi-Token Prediction heads (Meta parallel style / DeepSeek-V3 aux objective)
    "MTP": NodeSpec(
        node_type="MTP",
        category="L0_Head",
        inputs=("x",),
        outputs=("aux",),
        default_params={
            "dim": "$d_model",
            "vocab_size": "$vocab_size",
            "num_extra_heads": 2,
            "weight": 0.0,
        },
        milestone="M0",
        infer_shape=_mtp_infer_shape,
        count_params=_mtp_count_params,
        estimate_flops=_mtp_estimate_flops,
        validate_config=lambda nid, p, sg: [],
    ),
}


def resolve_node_ports(
    node: NodeDef,
    subgraphs: dict[str, SubgraphDef] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return concrete (input_ports, output_ports) for dynamic nodes."""
    spec = NODE_REGISTRY[node.type]

    if node.type == "Attention":
        attn_mode = node.params.get("attn_mode", "self")
        if attn_mode == "cross":
            return (("q", "kv"), ("out",))
        return (("x",), ("out",))

    if node.type == "Repeat":
        sg_name = str(node.params.get("subgraph", ""))
        if subgraphs and sg_name in subgraphs:
            sg = subgraphs[sg_name]
            return (tuple(sg.inputs), tuple(sg.outputs))

    if node.type == "Split":
        sizes = node.params.get("sizes", [2, 2])
        n_out = len(sizes) if isinstance(sizes, list) and len(sizes) > 0 else 2
        return (("x",), tuple(f"out_{i}" for i in range(n_out)))

    if node.type == "Concat":
        n_in = int(node.params.get("num_inputs", 2))
        return (tuple(f"in_{i}" for i in range(max(1, n_in))), ("out",))

    if node.type == "TensorWrangle":
        ins = node.params.get("inputs", ["x"])
        outs = node.params.get("outputs", ["out"])
        in_t = tuple(str(i) for i in ins) if isinstance(ins, list) else ("x",)
        out_t = tuple(str(o) for o in outs) if isinstance(outs, list) else ("out",)
        return (in_t, out_t)

    return (spec.inputs, spec.outputs)
