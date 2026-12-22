"""Huginn-style 3-stage recurrent pretraining preset (prelude -> recurrent -> coda)."""

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    NodeDef,
    SubgraphDef,
)


def _build_recurrent_block() -> SubgraphDef:
    """Recurrent Loop body: a single feedback input x -> block output out.

    The dedicated Loop node has one input (the feedback state), so the body is a
    plain pre-norm block with qk_norm (the old two-input input-injection variant
    could not be expressed through the Loop node's single input port).
    """
    return SubgraphDef(
        inputs=["x"],
        outputs=["out"],
        nodes=[
            NodeDef(id="norm1", type="RMSNorm", params={"dim": "$d_model", "eps": 1e-6}, position=(240.0, 100.0)),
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
                    "qk_norm": True,
                },
                position=(420.0, 100.0),
            ),
            NodeDef(id="res1", type="Add", params={"mode": "add"}, position=(580.0, 220.0)),
            NodeDef(id="norm2", type="RMSNorm", params={"dim": "$d_model", "eps": 1e-6}, position=(580.0, 360.0)),
            NodeDef(id="ffn", type="SwiGLU", params={"dim": "$d_model", "mult": 3.0}, position=(740.0, 360.0)),
            NodeDef(id="res2", type="Add", params={"mode": "add"}, position=(900.0, 220.0)),
        ],
        edges=[
            EdgeDef(id="hr1", **{"from": "in:x", "to": "norm1:x"}),
            EdgeDef(id="hr2", **{"from": "norm1:out", "to": "attn:x"}),
            EdgeDef(id="hr3", **{"from": "in:x", "to": "res1:a"}),
            EdgeDef(id="hr4", **{"from": "attn:out", "to": "res1:b"}),
            EdgeDef(id="hr5", **{"from": "res1:out", "to": "norm2:x"}),
            EdgeDef(id="hr6", **{"from": "norm2:out", "to": "ffn:x"}),
            EdgeDef(id="hr7", **{"from": "res1:out", "to": "res2:a"}),
            EdgeDef(id="hr8", **{"from": "ffn:out", "to": "res2:b"}),
            EdgeDef(id="hr9", **{"from": "res2:out", "to": "out:out"}),
        ],
    )


def build_huginn_preset() -> ArchBlueprint:
    """Build a 3-stage Huginn-style recurrent preset: prelude(4) -> Loop(1 body block, BPTT) -> coda(4)."""
    bp = build_llama_preset()
    bp.meta = ArchMeta(
        name="Huginn (三段式循环)",
        description="Prelude (4) -> dedicated Loop recurrent body with dynamic T & truncated BPTT -> Coda (4).",
    )
    bp.subgraphs["huginn_recurrent"] = _build_recurrent_block()
    # The recurrent Loop shares every component across its passes (the historical
    # all-weight-shared loop).  Per-component sharing is now explicit on the body.
    for sn in bp.subgraphs["huginn_recurrent"].nodes:
        if sn.type in ("Attention", "SwiGLU", "RMSNorm"):
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
    bp.graph.nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
            position=(240.0, 80.0),
        ),
        NodeDef(
            id="prelude",
            type="Repeat",
            params={"subgraph": "llama_block", "times": 4, "scalable": True},
            position=(240.0, 180.0),
        ),
        NodeDef(
            id="recurrent",
            type="Loop",
            params={
                "subgraph": "huginn_recurrent",
                "body_layers": 1,
                "times": 4,
                "scalable": True,
                "dynamic_t": True,
                "t_mean": 4.0,
                "t_min": 2,
                "t_max": 8,
                "bptt_steps": 2,
            },
            position=(240.0, 280.0),
        ),
        NodeDef(
            id="coda",
            type="Repeat",
            params={"subgraph": "llama_block", "times": 4, "scalable": True},
            position=(240.0, 380.0),
        ),
        NodeDef(
            id="final_norm",
            type="RMSNorm",
            params={"dim": "$d_model", "eps": 1e-6},
            position=(240.0, 480.0),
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
            position=(240.0, 580.0),
        ),
    ]
    bp.graph.edges = [
        EdgeDef(id="he1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="he2", **{"from": "embed:out", "to": "prelude:x"}),
        EdgeDef(id="he3", **{"from": "prelude:out", "to": "recurrent:x"}),
        EdgeDef(id="he5", **{"from": "recurrent:out", "to": "coda:x"}),
        EdgeDef(id="he6", **{"from": "coda:out", "to": "final_norm:x"}),
        EdgeDef(id="he7", **{"from": "final_norm:out", "to": "lm_head:x"}),
        EdgeDef(id="he8", **{"from": "lm_head:out", "to": "out:logits"}),
    ]
    return bp
