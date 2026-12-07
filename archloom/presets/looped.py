"""Weight-shared Looped Transformer preset blueprint."""

from archloom.presets.llama import build_llama_preset
from archloom.schema import ArchBlueprint, ArchMeta


def build_looped_preset() -> ArchBlueprint:
    """Build a weight-shared Looped Transformer preset (f o f o ...)."""
    bp = build_llama_preset()
    bp.meta = ArchMeta(
        name="Looped Transformer",
        description="Weight-shared Transformer block iterated N times.",
    )
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["share_weights"] = True
    return bp
