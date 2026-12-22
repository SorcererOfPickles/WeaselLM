"""The L0 overview shows the Loop node's body × passes, out/state ports and shared components."""

from __future__ import annotations

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui")

from weasellm.ui import diagram, i18n  # noqa: E402
from weasellm.ui.state import AppState  # noqa: E402

HOST = "canvas_container"


def _render_texts(monkeypatch, preset: str, mutate=None) -> str:
    texts: list[str] = []
    monkeypatch.setattr(
        diagram,
        "_draw_text",
        lambda pos, text, *args, **kwargs: texts.append(str(text)),
    )
    state = AppState()
    state.load_preset(preset)
    if mutate is not None:
        mutate(state)
        state.recompute()
    dpg.create_context()
    previous_lang = i18n.get_lang()
    i18n.set_lang("en")
    try:
        with dpg.window(tag="overview_host_window"):
            with dpg.child_window(tag=HOST, horizontal_scrollbar=True):
                pass
        diagram.render_2d_diagram(HOST, state, zoom=1.0)
    finally:
        i18n.set_lang(previous_lang)
        dpg.destroy_context()
    return "\n".join(texts)


def test_looped_overview_shows_loop_body_x_passes_and_all_shared_components(monkeypatch) -> None:
    texts = _render_texts(monkeypatch, "looped")
    assert "LOOP x2 PASSES × 16 BLOCKS" in texts
    assert "OUT | STATE" in texts
    assert "SHARED ACROSS PASSES: ATTN+FFN+NORM" in texts
    # New structure: the Loop controller shows the feedback wiring, and its body is
    # the separate 16-layer Repeat stack rendered in flow order.
    assert "FEEDBACK -> layers:x" in texts
    assert "STACK x16" in texts
    assert "REPEAT x" not in texts


def test_overview_badge_lists_only_the_shared_components(monkeypatch) -> None:
    def _attention_only(state: AppState) -> None:
        for sn in state.blueprint.subgraphs["llama_block"].nodes:
            if sn.type == "Attention":
                sn.params["weight_binding"] = {"mode": "repeat_shared"}
            elif sn.type in ("SwiGLU", "RMSNorm"):
                sn.params["weight_binding"] = {"mode": "unique"}

    texts = _render_texts(monkeypatch, "looped", _attention_only)
    assert "LOOP x2 PASSES × 16 BLOCKS" in texts
    assert "SHARED ACROSS PASSES: ATTN" in texts
    assert "SHARED ACROSS PASSES: ATTN+FFN+NORM" not in texts
    assert "SHARED ACROSS PASSES: ATTN+NORM" not in texts
    # The Loop still shows out/state and the feedback edge target.
    assert "OUT | STATE" in texts
    assert "FEEDBACK -> layers:x" in texts
