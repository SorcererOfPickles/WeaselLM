"""Selectively-tied Transformer preset blueprint (unique Attention/RMSNorm, repeat_shared SwiGLU)."""

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import ArchBlueprint, ArchMeta


def build_selectively_tied_preset() -> ArchBlueprint:
    """Build a 4-layer Transformer with unique Attention/RMSNorm and repeat_shared SwiGLU."""
    bp = build_llama_preset()
    bp.meta = ArchMeta(
        name="Selectively Tied",
        description=(
            "4-layer Repeat(share_weights=False) with unique Attention/RMSNorm and repeat_shared SwiGLU. "
            "This is not a loop (layers share FFN weights; no repeated execution)."
        ),
    )
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 4
            node.params["share_weights"] = False
    if "llama_block" in bp.subgraphs:
        for node in bp.subgraphs["llama_block"].nodes:
            if node.type in ("Attention", "RMSNorm"):
                node.params["weight_binding"] = {"mode": "unique"}
            elif node.type == "SwiGLU":
                node.params["weight_binding"] = {"mode": "repeat_shared"}
    return bp
