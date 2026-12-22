"""Looped Transformer preset blueprint: dedicated Loop node, 16 blocks x 2 passes."""

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import ArchBlueprint, ArchMeta


def build_looped_preset() -> ArchBlueprint:
    """Build the Looped Transformer preset.

    The graph uses the dedicated **Loop node** (one input ``x``, outputs ``out`` and
    ``state``): its body has 16 independent blocks (``body_layers="$n_layers"``) and
    the body is executed for 2 passes (``times=2``).  Weight sharing is the separate,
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
            "Dedicated Loop node: a body of 16 distinct Transformer layers (unique "
            "weights per layer) executed for 2 passes; Attention, FFN and Norm weights "
            "are shared across the passes (f o f o ...)."
        ),
    )
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.type = "Loop"
            node.params.pop("share_weights", None)
            node.params.pop("inner_layers", None)
            node.params.pop("mode", None)
            node.params.update(
                {
                    # A dedicated Loop node: body = body_layers independent blocks,
                    # times = execution passes; outputs out + state.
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
        # The Loop body has one feedback input x.
    return bp
