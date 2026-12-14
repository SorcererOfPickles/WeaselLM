"""Standard Llama-style preset blueprint (GQA + RoPE + SwiGLU + RMSNorm)."""

from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    SCHEMA_VERSION,
    SubgraphDef,
)


def build_block_subgraph() -> SubgraphDef:
    """Return the canonical pre-norm Transformer block used by ``llama_block``.

    Extracted so the GUI's "New Block Subgraph" action (RC1 B2) can create a
    minimal, *valid* block from a blank project instead of hand-writing JSON:
    RMSNorm -> Attention -> Add(residual) -> RMSNorm -> SwiGLU -> Add.
    """
    return SubgraphDef(
        inputs=["x"],
        outputs=["out"],
        nodes=[
            NodeDef(
                id="norm1",
                type="RMSNorm",
                params={"dim": "$d_model", "eps": 1e-6},
                position=(115.0, 70.0),
            ),
            NodeDef(
                id="attn",
                type="Attention",
                params={
                    "dim": "$d_model",
                    "n_heads": "$n_heads",
                    "n_kv_heads": "$n_kv_heads",
                    "attn_mode": "self",
                    "rope_mode": "self",
                    "mask_type": "causal",
                    "window_size": 512,
                },
                position=(275.0, 70.0),
            ),
            NodeDef(
                id="res1",
                type="Add",
                params={"mode": "add"},
                position=(345.0, 265.0),
            ),
            NodeDef(
                id="norm2",
                type="RMSNorm",
                params={"dim": "$d_model", "eps": 1e-6},
                position=(445.0, 70.0),
            ),
            NodeDef(
                id="ffn",
                type="SwiGLU",
                params={"dim": "$d_model", "mult": 2.6667},
                position=(605.0, 70.0),
            ),
            NodeDef(
                id="res2",
                type="Add",
                params={"mode": "add"},
                position=(665.0, 265.0),
            ),
        ],
        edges=[
            EdgeDef(id="sg_e1", **{"from": "in:x", "to": "norm1:x"}),
            EdgeDef(id="sg_e2", **{"from": "norm1:out", "to": "attn:x"}),
            EdgeDef(id="sg_e3", **{"from": "in:x", "to": "res1:a"}),
            EdgeDef(id="sg_e4", **{"from": "attn:out", "to": "res1:b"}),
            EdgeDef(id="sg_e5", **{"from": "res1:out", "to": "norm2:x"}),
            EdgeDef(id="sg_e6", **{"from": "norm2:out", "to": "ffn:x"}),
            EdgeDef(id="sg_e7", **{"from": "res1:out", "to": "res2:a"}),
            EdgeDef(id="sg_e8", **{"from": "ffn:out", "to": "res2:b"}),
            EdgeDef(id="sg_e9", **{"from": "res2:out", "to": "out:out"}),
        ],
    )


def build_llama_preset() -> ArchBlueprint:
    """Build the canonical Llama-style ArchBlueprint used in M0 vertical slice."""
    block = build_block_subgraph()

    root = GraphDef(
        inputs=["ids"],
        outputs=["logits"],
        nodes=[
            NodeDef(
                id="embed",
                type="TokenEmbedding",
                params={"vocab_size": "$vocab_size", "dim": "$d_model"},
                position=(240.0, 100.0),
            ),
            NodeDef(
                id="layers",
                type="Repeat",
                params={
                    "subgraph": "llama_block",
                    "times": "$n_layers",
                    "share_weights": False,
                    "scalable": True,
                },
                position=(240.0, 220.0),
            ),
            NodeDef(
                id="final_norm",
                type="RMSNorm",
                params={"dim": "$d_model", "eps": 1e-6},
                position=(240.0, 340.0),
            ),
            NodeDef(
                id="lm_head",
                type="Linear",
                params={
                    "in_dim": "$d_model",
                    "out_dim": "$vocab_size",
                    "bias": False,
                    "tie_weights": True,
                    "tie_to": "embed",
                },
                position=(240.0, 460.0),
            ),
            NodeDef(
                id="mtp",
                type="MTP",
                params={
                    "dim": "$d_model",
                    "vocab_size": "$vocab_size",
                    "num_extra_heads": 2,
                    "weight": 0.0,
                },
                position=(560.0, 460.0),
            ),
        ],
        edges=[
            EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
            EdgeDef(id="e2", **{"from": "embed:out", "to": "layers:x"}),
            EdgeDef(id="e3", **{"from": "layers:out", "to": "final_norm:x"}),
            EdgeDef(id="e4", **{"from": "final_norm:out", "to": "lm_head:x"}),
            EdgeDef(id="e6", **{"from": "final_norm:out", "to": "mtp:x"}),
            EdgeDef(id="e5", **{"from": "lm_head:out", "to": "out:logits"}),
        ],
    )

    return ArchBlueprint(
        schema_version=SCHEMA_VERSION,
        meta=ArchMeta(
            name="Llama-Style Baseline",
            description="Pre-norm Transformer with RMSNorm, RoPE, GQA, and SwiGLU.",
        ),
        global_config=GlobalConfig(),
        subgraphs={"llama_block": block},
        graph=root,
    )
