"""The ``photon_mod_loop`` preset shares FFN weights across layers; it is not a loop.

Like ``selectively_tied``, its layers are independent (a static ``Repeat`` stack)
and only the SwiGLU/FFN weights are shared across layers
(``weight_binding.mode=repeat_shared``); nothing is executed repeatedly.  The stored
preset key and module name stay ``photon_mod_loop`` for compatibility, but every
user-facing label must avoid the word "loop"/"循环".
"""

from __future__ import annotations

from weasellm.compiler.weight_binding import resolve_weight_bindings
from weasellm.presets.photon_mod_loop import build_photon_mod_loop_preset
from weasellm.ui import i18n


def _label(code: str) -> str:
    previous = i18n.get_lang()
    i18n.set_lang(code)
    try:
        return i18n.t("preset.photon_mod_loop")
    finally:
        i18n.set_lang(previous)


def test_preset_menu_label_has_no_loop_wording() -> None:
    zh = _label("zh")
    en = _label("en")
    assert "PHOTON MoD" in zh and "FFN" in zh and "选择性共享" in zh
    assert "PHOTON MoD" in en and "FFN" in en and "selective" in en.lower() and "sharing" in en.lower()
    assert "loop" not in en.lower()
    assert "循环" not in zh
    # The key itself is intentionally unchanged.
    assert "preset.photon_mod_loop" in i18n._TABLE


def test_preset_meta_says_not_a_loop_and_structure_is_unchanged() -> None:
    bp = build_photon_mod_loop_preset()
    assert bp.meta.name == "PHOTON MoD (selective FFN sharing)"
    assert "loop" not in bp.meta.name.lower()
    description = bp.meta.description.lower()
    assert "not a loop" in description
    assert "share ffn weights" in description
    assert "no repeated execution" in description

    repeats = [n for n in bp.graph.nodes if n.type == "Repeat"]
    assert repeats
    for node in repeats:
        assert "mode" not in node.params
        assert "share_weights" not in node.params
    assert not any(n.type == "Loop" for n in bp.graph.nodes)
    enc1 = next(n for n in bp.graph.nodes if n.id == "enc1")
    assert enc1.params["mod_capacity"] == 0.5
    assert enc1.params["mod_scope"] == "ffn_only"

    ffn = next(n for n in bp.subgraphs["llama_block"].nodes if n.id == "ffn")
    assert ffn.params["weight_binding"] == {"mode": "repeat_shared"}
    plan = resolve_weight_bindings(bp)
    assert plan.get("llama_block", "ffn").mode == "repeat_shared"
    assert plan.get("llama_block", "attn").mode == "unique"
