"""Looped Transformer preset blueprint: 16 distinct layers, 2 passes, cross-pass sharing."""

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import ArchBlueprint, ArchMeta


def build_looped_preset() -> ArchBlueprint:
    """Build the Looped Transformer preset.

    The default configuration is **16 distinct Transformer layers with unique
    weights, executed for 2 passes**.  The Loop node (``Repeat.mode="loop"``) owns
    the body (``body_layers="$n_layers"``, default 16 independent blocks) and the
    execution count (``times=2`` passes).  Weight sharing is the separate,
    per-component mechanism: every body component (Attention / FFN / Norm) carries
    ``weight_binding={"mode": "repeat_shared"}``, which inside a Loop means "reuse
    the same parameters across passes" (never across the 16 distinct layers).

    ``loop_norm`` is explicitly off so the body has exactly the same unique
    parameters as a 16-layer Llama body.
    """
    bp = build_llama_preset()
    bp.meta = ArchMeta(
        name="Looped Transformer (16 layers × 2 passes)",
        description=(
            "16 distinct Transformer layers (unique weights per layer) executed for "
            "2 passes; Attention, FFN and Norm weights are shared across the passes "
            "(f o f o ...)."
        ),
    )
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params.pop("share_weights", None)
            node.params.pop("inner_layers", None)
            node.params.update(
                {
                    # A Loop node: body = body_layers independent blocks, times = passes.
                    "mode": "loop",
                    "body_layers": "$n_layers",
                    "times": 2,
                    # Keep unique params exactly equal to the 16-layer Llama body.
                    "loop_norm": False,
                }
            )
    if "llama_block" in bp.subgraphs:
        for sn in bp.subgraphs["llama_block"].nodes:
            if sn.type in ("Attention", "SwiGLU", "RMSNorm"):
                sn.params["weight_binding"] = {"mode": "repeat_shared"}
    return bp
