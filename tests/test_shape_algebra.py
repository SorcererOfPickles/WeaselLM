"""Schema and preset smoke test for the ArchLoom skeleton."""

from archloom.presets.llama import build_llama_preset
from archloom.registry.nodes import resolve_node_ports
from archloom.schema import ArchBlueprint, SymbolicDim


def test_llama_preset_roundtrip() -> None:
    blueprint = build_llama_preset()
    raw = blueprint.model_dump_json(by_alias=True)
    loaded = ArchBlueprint.model_validate_json(raw)
    assert loaded.schema_version == "0.4.0"
    assert "llama_block" in loaded.subgraphs
    attn_node = next(n for n in loaded.subgraphs["llama_block"].nodes if n.id == "attn")
    assert resolve_node_ports(attn_node, loaded.subgraphs) == (("x",), ("out",))


def test_symbolic_dim_gcd_normalization() -> None:
    dim = SymbolicDim(axis="S", num=1, den=4).scale(mul_num=4, mul_den=1)
    assert dim.num == 1
    assert dim.den == 1
    assert dim.format_expr() == "S"
