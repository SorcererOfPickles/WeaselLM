"""Mixture-of-Experts (MoE) preset blueprint."""

from archloom.presets.llama import build_llama_preset
from archloom.schema import ArchBlueprint, ArchMeta, NodeDef


def build_moe_preset() -> ArchBlueprint:
    """Build a standard MoE Transformer preset (8 experts, top-2 routing)."""
    bp = build_llama_preset()
    bp.meta = ArchMeta(
        name="MoE (8x2 Experts)",
        description="Transformer with Top-2 Mixture-of-Experts FFN.",
    )
    sg = bp.subgraphs["llama_block"]
    new_nodes: list[NodeDef] = []
    for n in sg.nodes:
        if n.id == "ffn":
            new_nodes.append(
                NodeDef(
                    id="ffn",
                    type="MoE",
                    params={"dim": "$d_model", "num_experts": 8, "top_k": 2, "mult": 2.6667},
                    position=n.position,
                )
            )
        else:
            new_nodes.append(n)
    sg.nodes = new_nodes
    return bp
