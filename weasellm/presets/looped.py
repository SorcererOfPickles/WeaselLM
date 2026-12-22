"""Looped Transformer preset: Repeat(16 layers) + Loop controller (2 passes)."""

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, NodeDef


def build_looped_preset() -> ArchBlueprint:
    """Build the Looped Transformer preset.

    Wiring::

        embed -> Repeat(16 layers) -> Loop(times=2) -> final_norm -> head
                 ^                     |
                 +------ Loop.state ---+   (feedback; pass 0 uses embed via the
                                             external initial edge into Repeat:x)

    The Loop node is a pure controller (``x`` input, ``out`` + ``state`` outputs).
    Weight sharing is the separate per-component mechanism: every body component
    (Attention / FFN / Norm inside the Repeat body) carries
    ``weight_binding={"mode": "repeat_shared"}``, which inside a Loop region means
    "reuse the same parameters across passes"; the 16 Repeat layers keep their own
    weights (Repeat is the static stack).
    """
    bp = build_llama_preset()
    bp.meta = ArchMeta(
        name="Looped Transformer (16 layers × 2 passes)",
        description=(
            "Repeat(16 distinct Transformer layers) with a Loop controller "
            "(times=2). The Loop:state feedback re-injects the body into the Repeat "
            "and Loop:out is the final result; Attention/FFN/Norm weights are shared "
            "across the two passes."
        ),
    )
    # The Loop body is the Repeat stack.  Its 16 layers stay independently weighted;
    # repeat_shared on the subgraph components means "shared across loop passes".
    if "llama_block" in bp.subgraphs:
        for sn in bp.subgraphs["llama_block"].nodes:
            if sn.type in ("Attention", "SwiGLU", "RMSNorm"):
                sn.params["weight_binding"] = {"mode": "repeat_shared"}

    loop_id = "loop"
    loop = NodeDef(
        id=loop_id,
        type="Loop",
        params={"times": 2, "loop_norm": False},
        position=(240.0, 320.0),
    )
    repeat = next(n for n in bp.graph.nodes if n.type == "Repeat")
    # The Repeat output feeds Loop.x; Loop.out feeds the downstream graph.
    # Remove the old direct Repeat -> final_norm edge; insert Repeat -> Loop and
    # Loop -> final_norm as well as the Loop.state -> Repeat feedback.  The existing
    # embed -> Repeat:x edge stays as the pass-0 initial value.
    bp.graph.edges = [
        e
        for e in bp.graph.edges
        if not (e.source == f"{repeat.id}:out" and e.target == "final_norm:x")
    ]
    bp.graph.nodes.append(loop)
    bp.graph.edges.extend(
        [
            EdgeDef(
                id="loop_in_edge",
                **{"from": f"{repeat.id}:out", "to": f"{loop_id}:x"},
            ),
            EdgeDef(id="loop_out_edge", **{"from": f"{loop_id}:out", "to": "final_norm:x"}),
            EdgeDef(
                id="loop_state_feedback",
                **{"from": f"{loop_id}:state", "to": f"{repeat.id}:x"},
            ),
        ]
    )
    # Move the Repeat left of the Loop for readability (positions are metadata only).
    repeat.position = (120.0, 220.0)
    loop.position = (360.0, 220.0)
    return bp
