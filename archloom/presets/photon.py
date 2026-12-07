"""PHOTON-style hierarchical Chunk/Unchunk + Cross-Attention preset blueprint."""

from archloom.presets.llama import build_llama_preset
from archloom.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
)


def build_photon_preset() -> ArchBlueprint:
    """Build a hierarchical Chunk(4) -> Latent Repeat -> Unchunk(4) + Cross-Attn blueprint."""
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
                id="chunk",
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
                id="latent_layers",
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
                id="unchunk",
                type="Unchunk",
                params={
                    "chunk_size": 4,
                    "method": "linear_split",
                    "in_dim": "$d_model",
                    "out_dim": "$d_model",
                    "source_chunk": "chunk",
                },
                position=(680.0, 210.0),
            ),
            NodeDef(
                id="cross_attn",
                type="Attention",
                params={
                    "dim": "$d_model",
                    "n_heads": "$n_heads",
                    "n_kv_heads": "$n_kv_heads",
                    "attn_mode": "cross",
                    "rope_mode": "none",
                    "mask_type": "causal",
                },
                position=(240.0, 350.0),
            ),
            NodeDef(
                id="res_out",
                type="Add",
                params={"mode": "add"},
                position=(520.0, 350.0),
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
            EdgeDef(id="pe2", **{"from": "embed:out", "to": "chunk:x"}),
            EdgeDef(id="pe3", **{"from": "chunk:out", "to": "latent_layers:x"}),
            EdgeDef(id="pe4", **{"from": "latent_layers:out", "to": "unchunk:x"}),
            EdgeDef(id="pe5", **{"from": "embed:out", "to": "cross_attn:q"}),
            EdgeDef(id="pe6", **{"from": "unchunk:out", "to": "cross_attn:kv"}),
            EdgeDef(id="pe7", **{"from": "embed:out", "to": "res_out:a"}),
            EdgeDef(id="pe8", **{"from": "cross_attn:out", "to": "res_out:b"}),
            EdgeDef(id="pe9", **{"from": "res_out:out", "to": "final_norm:x"}),
            EdgeDef(id="pe10", **{"from": "final_norm:out", "to": "lm_head:x"}),
            EdgeDef(id="pe11", **{"from": "lm_head:out", "to": "out:logits"}),
        ],
    )

    return ArchBlueprint(
        meta=ArchMeta(
            name="PHOTON Hierarchical",
            description="Chunk(4) bottom-up -> Latent Transformer -> Unchunk(4) + Cross-Attention.",
        ),
        global_config=GlobalConfig(),
        subgraphs=llama.subgraphs,
        graph=root,
    )
