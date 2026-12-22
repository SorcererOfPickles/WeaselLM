"""PHOTON + MoD (ffn_only) + selective FFN weight-sharing preset blueprint."""

from weasellm.presets.photon import build_photon_preset
from weasellm.registry.capabilities import DEFAULT_MOD_ROUTING_MODE
from weasellm.schema import ArchBlueprint, ArchMeta


def build_photon_mod_loop_preset() -> ArchBlueprint:
    """Build a PHOTON preset with MoD (capacity=0.5, ffn_only) on enc1 and repeat_shared SwiGLU.

    The SwiGLU/FFN weights are shared across layers, but the graph is not a loop:
    the expanded stack (``Repeat.mode="stack"``) holds independent layers and nothing
    executes repeatedly.  The preset key ``photon_mod_loop`` is kept for compatibility.
    """
    bp = build_photon_preset()
    bp.meta = ArchMeta(
        name="PHOTON MoD (selective FFN sharing)",
        description=(
            "PHOTON with FFN-only MoD (capacity=0.5) on enc1 and repeat_shared SwiGLU. "
            "This is not a loop: layers share FFN weights; there is no repeated execution."
        ),
    )
    for node in bp.graph.nodes:
        if node.id == "enc1" and node.type == "Repeat":
            node.params["mod_capacity"] = 0.5
            node.params["mod_scope"] = "ffn_only"
            # Shipped projects are current-format: name the causal routing mode so the
            # export does not have to migrate (and warn about) a missing value.
            node.params["routing_mode"] = DEFAULT_MOD_ROUTING_MODE
    if "llama_block" in bp.subgraphs:
        for node in bp.subgraphs["llama_block"].nodes:
            if node.type == "SwiGLU":
                node.params["weight_binding"] = {"mode": "repeat_shared"}
    return bp
