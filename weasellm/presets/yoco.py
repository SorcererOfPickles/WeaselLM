"""YOCO preset: first half self-attention, second half cross-attention over shared KV."""

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    NodeDef,
    SubgraphDef,
)


def _build_cross_block() -> SubgraphDef:
    """Upper-half block: self-attn replaced by cross-attn reading the shared KV tensor."""
    return SubgraphDef(
        inputs=["x", "kv"],
        outputs=["out"],
        nodes=[
            NodeDef(id="norm1", type="RMSNorm", params={"dim": "$d_model", "eps": 1e-6}, position=(140.0, 40.0)),
            NodeDef(
                id="attn",
                type="Attention",
                params={
                    "dim": "$d_model",
                    "n_heads": "$n_heads",
                    "n_kv_heads": "$n_kv_heads",
                    "attn_mode": "cross",
                    "rope_mode": "none",
                    "mask_type": "causal",
                },
                position=(380.0, 40.0),
            ),
            NodeDef(id="res1", type="Add", params={"mode": "add"}, position=(620.0, 180.0)),
            NodeDef(id="norm2", type="RMSNorm", params={"dim": "$d_model", "eps": 1e-6}, position=(620.0, 320.0)),
            NodeDef(id="ffn", type="SwiGLU", params={"dim": "$d_model", "mult": 2.6667}, position=(830.0, 320.0)),
            NodeDef(id="res2", type="Add", params={"mode": "add"}, position=(830.0, 180.0)),
        ],
        edges=[
            EdgeDef(id="yc1", **{"from": "in:x", "to": "norm1:x"}),
            EdgeDef(id="yc2", **{"from": "norm1:out", "to": "attn:q"}),
            EdgeDef(id="yc3", **{"from": "in:kv", "to": "attn:kv"}),
            EdgeDef(id="yc4", **{"from": "in:x", "to": "res1:a"}),
            EdgeDef(id="yc5", **{"from": "attn:out", "to": "res1:b"}),
            EdgeDef(id="yc6", **{"from": "res1:out", "to": "norm2:x"}),
            EdgeDef(id="yc7", **{"from": "norm2:out", "to": "ffn:x"}),
            EdgeDef(id="yc8", **{"from": "res1:out", "to": "res2:a"}),
            EdgeDef(id="yc9", **{"from": "ffn:out", "to": "res2:b"}),
            EdgeDef(id="yc10", **{"from": "res2:out", "to": "out:out"}),
        ],
    )


def build_yoco_preset() -> ArchBlueprint:
    """Build YOCO: lower half self-attn layers produce one KV tensor reused by the upper half."""
    bp = build_llama_preset()
    bp.meta = ArchMeta(
        name="YOCO (跨层 KV 共享)",
        description="Lower half self-attention, upper half cross-attention over one shared KV tensor.",
    )
    # Drop the MTP head so the YOCO demo stays a clean tower.
    bp.graph.nodes = [n for n in bp.graph.nodes if n.type != "MTP"]
    bp.graph.edges = [e for e in bp.graph.edges if e.source.split(":")[0] != "mtp" and e.target.split(":")[0] != "mtp"]
    # The upper half inherits the llama root's vertical stack, but inserting it
    # between ``lower_layers`` and ``final_norm`` needs the stack re-spaced:
    # it used to sit at (240, 330) right on top of ``final_norm`` (240, 340),
    # and the whole 5-node tower is now laid out top -> bottom at 140-unit steps.
    for node in bp.graph.nodes:
        if node.id == "embed":
            node.position = (240.0, 80.0)
        elif node.type == "RMSNorm" and node.id == "final_norm":
            node.position = (240.0, 520.0)
        elif node.type == "Linear":
            node.position = (240.0, 660.0)

    bp.subgraphs["yoco_cross"] = _build_cross_block()

    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.id = "lower_layers"
            node.params.update({"subgraph": "llama_block", "times": 8, "scalable": True})
            node.position = (240.0, 220.0)

    # Rebuild root edges against the renamed repeat node and append the upper half.
    edges = []
    for e in bp.graph.edges:
        src = e.source.replace("layers:", "lower_layers:")
        dst = e.target.replace("layers:", "lower_layers:")
        edges.append(EdgeDef(id=e.id, **{"from": src, "to": dst}))

    bp.graph.nodes.append(
        NodeDef(
            id="upper_layers",
            type="Repeat",
            params={
                "subgraph": "yoco_cross",
                "times": 8,
                "scalable": True,
            },
            position=(240.0, 360.0),
        )
    )
    bp.graph.edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "lower_layers:x"}),
        EdgeDef(id="e3", **{"from": "upper_layers:out", "to": "final_norm:x"}),
        EdgeDef(id="e4", **{"from": "final_norm:out", "to": "lm_head:x"}),
        EdgeDef(id="e5", **{"from": "lm_head:out", "to": "out:logits"}),
        EdgeDef(id="yo1", **{"from": "lower_layers:out", "to": "upper_layers:x"}),
        EdgeDef(id="yo2", **{"from": "lower_layers:out", "to": "upper_layers:kv"}),
    ]
    return bp
