"""PHOTON-style 2-level hierarchical Chunk/Unchunk preset blueprint (L=2) with Context Converter & Local Decoder."""

import copy

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    SCHEMA_VERSION,
)


def build_photon_preset() -> ArchBlueprint:
    """Build a 2-level hierarchical PHOTON (L=2) blueprint with bounded local causal decoder."""
    llama = build_llama_preset()
    local_block = copy.deepcopy(llama.subgraphs["llama_block"])
    for n in local_block.nodes:
        if n.type == "Attention":
            n.params["mask_type"] = "sliding_window"
            n.params["window_size"] = 64
    subgraphs = dict(llama.subgraphs)
    subgraphs["local_dec_block"] = local_block

    # Default drawing layout: a two-row snake instead of one 13-node strip.
    # The node canvas keeps node widgets at a fixed pixel size while zoom only
    # scales positions, so a single 3,400-unit row was fitted at ~31% zoom and
    # every node overlapped its neighbour.  Row 1 runs left -> right through the
    # encoder arm; row 2 turns down at the fusion point and runs right -> left
    # through the decoder/tail (the same shape Auto Layout "horizontal" gives
    # this graph).  Topology and parameters are untouched.
    root = GraphDef(
        inputs=["ids"],
        outputs=["logits"],
        # The output node's long sample label is ~260 px wide while Fit All
        # budgets only ~168 graph units for it, so at the two-row fit zoom it
        # used to be cut off at the right canvas edge.  Park it under lm_head
        # instead of at ``max_x + 125`` (top-right): the edge is short and the
        # node is fully visible at the same fit zoom.
        port_positions={"__out__": (520.0, 560.0)},
        nodes=[
            NodeDef(
                id="embed",
                type="TokenEmbedding",
                params={"vocab_size": "$vocab_size", "dim": "$d_model"},
                position=(300.0, 80.0),
            ),
            NodeDef(
                id="chunk1",
                type="Chunk",
                params={
                    "chunk_size": 4,
                    "method": "concat_proj",
                    "in_dim": "$d_model",
                    "out_dim": "$d_model",
                    "pad_to_multiple": True,
                },
                position=(600.0, 80.0),
            ),
            NodeDef(
                id="enc1",
                type="Repeat",
                params={
                    "subgraph": "llama_block",
                    "times": "$n_layers",
                    "scalable": True,
                },
                position=(900.0, 60.0),
            ),
            NodeDef(
                id="chunk2",
                type="Chunk",
                params={
                    "chunk_size": 4,
                    "method": "concat_proj",
                    "in_dim": "$d_model",
                    "out_dim": "$d_model",
                    "pad_to_multiple": True,
                },
                position=(1310.0, 80.0),
            ),
            NodeDef(
                id="enc2",
                type="Repeat",
                params={
                    "subgraph": "llama_block",
                    "times": "$n_layers",
                    "scalable": True,
                },
                position=(1610.0, 60.0),
            ),
            NodeDef(
                id="unchunk2",
                type="Unchunk",
                params={
                    "chunk_size": 4,
                    "method": "linear_split",
                    "in_dim": "$d_model",
                    "out_dim": "$d_model",
                    "intra_chunk_ar": True,
                    "source_chunk": "chunk2",
                },
                position=(2020.0, 80.0),
            ),
            NodeDef(
                id="lat1_fuse",
                type="Add",
                params={"mode": "add"},
                position=(2238.0, 380.0),
            ),
            NodeDef(
                id="unchunk1",
                type="Unchunk",
                params={
                    "chunk_size": 4,
                    "method": "linear_split",
                    "in_dim": "$d_model",
                    "out_dim": "$d_model",
                    "intra_chunk_ar": True,
                    "source_chunk": "chunk1",
                },
                position=(1938.0, 380.0),
            ),
            NodeDef(
                id="unchunk1_norm",
                type="RMSNorm",
                params={"dim": "$d_model", "eps": 1e-6},
                position=(1618.0, 380.0),
            ),
            NodeDef(
                id="tok_fuse",
                type="Add",
                params={"mode": "add"},
                position=(1318.0, 380.0),
            ),
            NodeDef(
                id="local_dec",
                type="Repeat",
                params={
                    "subgraph": "local_dec_block",
                    "times": 2,
                    "scalable": False,
                },
                position=(908.0, 360.0),
            ),
            NodeDef(
                id="final_norm",
                type="RMSNorm",
                params={"dim": "$d_model", "eps": 1e-6},
                position=(600.0, 380.0),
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
                position=(300.0, 380.0),
            ),
        ],
        edges=[
            EdgeDef(id="pe1", **{"from": "in:ids", "to": "embed:ids"}),
            EdgeDef(id="pe2", **{"from": "embed:out", "to": "chunk1:x"}),
            EdgeDef(id="pe3", **{"from": "chunk1:out", "to": "enc1:x"}),
            EdgeDef(id="pe4", **{"from": "enc1:out", "to": "chunk2:x"}),
            EdgeDef(id="pe5", **{"from": "chunk2:out", "to": "enc2:x"}),
            EdgeDef(id="pe6", **{"from": "enc2:out", "to": "unchunk2:x"}),
            EdgeDef(id="pe7", **{"from": "enc1:out", "to": "lat1_fuse:a"}),
            EdgeDef(id="pe7b", **{"from": "unchunk2:out", "to": "lat1_fuse:b"}),
            EdgeDef(id="pe7c", **{"from": "lat1_fuse:out", "to": "unchunk1:x"}),
            EdgeDef(id="pe8", **{"from": "unchunk1:out", "to": "unchunk1_norm:x"}),
            EdgeDef(id="pe8b", **{"from": "embed:out", "to": "tok_fuse:a"}),
            EdgeDef(id="pe8c", **{"from": "unchunk1_norm:out", "to": "tok_fuse:b"}),
            EdgeDef(id="pe8d", **{"from": "tok_fuse:out", "to": "local_dec:x"}),
            EdgeDef(id="pe9", **{"from": "local_dec:out", "to": "final_norm:x"}),
            EdgeDef(id="pe10", **{"from": "final_norm:out", "to": "lm_head:x"}),
            EdgeDef(id="pe11", **{"from": "lm_head:out", "to": "out:logits"}),
        ],
    )

    return ArchBlueprint(
        schema_version=SCHEMA_VERSION,
        meta=ArchMeta(
            name="PHOTON Hierarchical",
            description="2-level PHOTON (L=2) with Context Converter + bounded local causal decoder (window=64).",
        ),
        global_config=GlobalConfig(),
        subgraphs=subgraphs,
        graph=root,
    )
