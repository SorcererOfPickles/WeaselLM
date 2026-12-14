"""A hand-written *old* ``.loom`` project for the UI migration regressions.

The file is a real blueprint (written through the schema, not a mock) that carries what
an RC1-era project looked like:

* an ``Attention`` node with the removed ``mask_type='linear_attn'`` alias and **no**
  ``mechanism`` parameter;
* a ``Repeat`` with ``mod_capacity < 1`` but **no** ``routing_mode`` (the parameter did
  not exist yet);
* a ``SwiGLU`` with an explicit ``routing_mode='legacy'`` (kept, inference-only);
* the legacy bare L3 graph key (``"attn"`` instead of ``"llama_block.attn"``);
* a renamed/removed string field (``legacy_attn_alias``) that the current registry does
  not know;
* removed-from-codegen fields (``source_chunk`` / ``param_scope`` / ``pad_to_multiple``).
"""

from __future__ import annotations

from pathlib import Path

from weasellm.presets import build_photon_mod_loop_preset
from weasellm.schema import ArchBlueprint

#: A string field that no current node spec / capability row knows (removed or renamed).
LEGACY_STRING_PARAM = "legacy_attn_alias"


def build_legacy_blueprint() -> ArchBlueprint:
    """The RC1-era project as an in-memory blueprint (still carrying legacy values)."""
    blueprint = build_photon_mod_loop_preset()
    root_nodes = {node.id: node for node in blueprint.graph.nodes}
    block = blueprint.subgraphs["llama_block"]

    # Repeat: mod_capacity was set, but routing_mode did not exist yet.
    repeat = root_nodes["enc1"]
    repeat.params["mod_capacity"] = 0.5
    repeat.params.pop("routing_mode", None)

    ffn = next(node for node in block.nodes if node.type == "SwiGLU")
    ffn.params["mod_capacity"] = 0.5
    ffn.params["routing_mode"] = "legacy"  # explicit value: kept, warned

    attn = next(node for node in block.nodes if node.type == "Attention")
    attn.params["mask_type"] = "linear_attn"
    attn.params.pop("mechanism", None)
    attn.params[LEGACY_STRING_PARAM] = "linear_attn"

    # A field that codegen stopped reading (INEFFECTIVE / legacy compatibility).
    unchunk = root_nodes["unchunk1"]
    unchunk.params["source_chunk"] = "chunk0"

    # Old projects stored bare L3 keys; the loader restores them verbatim.
    blueprint.l3_graphs["attn"] = block.model_copy(deep=True)
    return blueprint


def write_legacy_loom(path: Path) -> Path:
    """Write the old project to ``path`` exactly as an old release saved it."""
    path.write_text(
        build_legacy_blueprint().model_dump_json(indent=2, by_alias=True),
        encoding="utf-8",
    )
    return path
