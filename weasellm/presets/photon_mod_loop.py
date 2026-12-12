"""PHOTON + MoD (ffn_only) + Looped SwiGLU preset blueprint."""

from weasellm.presets.photon import build_photon_preset
from weasellm.schema import ArchBlueprint, ArchMeta


def build_photon_mod_loop_preset() -> ArchBlueprint:
    """Build a PHOTON preset with MoD (capacity=0.5, ffn_only) on enc1 and repeat_shared SwiGLU."""
    bp = build_photon_preset()
    bp.meta = ArchMeta(
        name="PHOTON MoD Loop",
        description="PHOTON with MoD (capacity=0.5, ffn_only) on enc1 and repeat_shared SwiGLU.",
    )
    for node in bp.graph.nodes:
        if node.id == "enc1" and node.type == "Repeat":
            node.params["mod_capacity"] = 0.5
            node.params["mod_scope"] = "ffn_only"
    if "llama_block" in bp.subgraphs:
        for node in bp.subgraphs["llama_block"].nodes:
            if node.type == "SwiGLU":
                node.params["weight_binding"] = {"mode": "repeat_shared"}
    return bp
