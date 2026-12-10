"""Metadata, default params, and dynamic port rules for the 10 v0.4 primitives."""

from __future__ import annotations

from dataclasses import dataclass, field

from weasellm.schema import NodeDef, NodeType, ParamValue, SubgraphDef


@dataclass(frozen=True)
class NodeSpec:
    """Static specification of an WeaselLM primitive block."""

    node_type: NodeType
    category: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    default_params: dict[str, ParamValue] = field(default_factory=dict)
    milestone: str = "M0"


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
    ),
    "Add": NodeSpec(
        node_type="Add",
        category="Combinator",
        inputs=("a", "b"),
        outputs=("out",),
        default_params={"mode": "add"},
        milestone="M0",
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
