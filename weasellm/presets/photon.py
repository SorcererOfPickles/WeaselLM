"""PHOTON-style 2-level hierarchical Chunk/Unchunk preset blueprint (L=2)."""

from weasellm.presets.llama import build_llama_preset
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
)


def build_photon_preset() -> ArchBlueprint:
    """Build a 2-level hierarchical PHOTON (L=2) blueprint."""
    llama = build_llama_preset()
    root = GraphDef(
        inputs=["ids"],
        outputs=["logits"],
        nodes=[
            NodeDef(
                id="embed",
                type="TokenEmbedding",
                params={"vocab_size": "$vocab_size", "dim": "$d_model"},
                position=(240.0, 80.0),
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
                position=(140.0, 210.0),
            ),
            NodeDef(
                id="enc1",
                type="Repeat",
                params={
                    "subgraph": "llama_block",
                    "times": "$n_layers",
                    "share_weights": False,
                    "scalable": True,
                },
                position=(380.0, 210.0),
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
                position=(620.0, 210.0),
            ),
            NodeDef(
                id="enc2",
                type="Repeat",
                params={
                    "subgraph": "llama_block",
                    "times": "$n_layers",
                    "share_weights": False,
                    "scalable": True,
                },
                position=(860.0, 210.0),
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
                position=(620.0, 350.0),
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
                position=(380.0, 350.0),
            ),
            NodeDef(
                id="final_norm",
                type="RMSNorm",
                params={"dim": "$d_model", "eps": 1e-6},
                position=(240.0, 480.0),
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
                position=(520.0, 480.0),
            ),
        ],
        edges=[
            EdgeDef(id="pe1", **{"from": "in:ids", "to": "embed:ids"}),
            EdgeDef(id="pe2", **{"from": "embed:out", "to": "chunk1:x"}),
            EdgeDef(id="pe3", **{"from": "chunk1:out", "to": "enc1:x"}),
            EdgeDef(id="pe4", **{"from": "enc1:out", "to": "chunk2:x"}),
            EdgeDef(id="pe5", **{"from": "chunk2:out", "to": "enc2:x"}),
            EdgeDef(id="pe6", **{"from": "enc2:out", "to": "unchunk2:x"}),
            EdgeDef(id="pe7", **{"from": "unchunk2:out", "to": "unchunk1:x"}),
            EdgeDef(id="pe8", **{"from": "unchunk1:out", "to": "final_norm:x"}),
            EdgeDef(id="pe9", **{"from": "final_norm:out", "to": "lm_head:x"}),
            EdgeDef(id="pe10", **{"from": "lm_head:out", "to": "out:logits"}),
        ],
    )

    return ArchBlueprint(
        meta=ArchMeta(
            name="PHOTON Hierarchical",
            description="2-level hierarchical PHOTON (L=2): Chunk(4)->Enc1->Chunk(4)->Enc2->Unchunk(4)->Unchunk(4).",
        ),
        global_config=GlobalConfig(),
        subgraphs=llama.subgraphs,
        graph=root,
    )
