"""L0 overview: compact LOOP diamond, loop-back arrow, independent Repeat stack.

The Loop controller is drawn as a small diamond labelled just ``LOOP ×N``; the feedback
arrow is a clean orthogonal line from the diamond back to the loop-start node (the
Repeat body), with its arrowhead at the Repeat.  The Repeat body's layers are
independent (no shared/weight-tied styling in the Looped preset).
"""

from __future__ import annotations

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui")

from weasellm.ui import diagram, i18n, ledger  # noqa: E402
from weasellm.ui.state import AppState  # noqa: E402

HOST = "canvas_container"


def _rect_for(key: str):
    for rect in diagram.get_last_diagram_hit_rects():
        if rect[4] == key:
            return rect
    raise AssertionError(f"no hit rect for {key!r}")


def _click_center(rect) -> bool:
    x1, y1, x2, y2 = rect[:4]
    return diagram.handle_diagram_click((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _render(monkeypatch, preset: str = "looped", mutate=None):
    texts: list[str] = []
    arrows: list[tuple[tuple[float, float], tuple[float, float]]] = []
    lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    dives: list[int] = []
    monkeypatch.setattr(
        diagram,
        "_draw_text",
        lambda pos, text, *args, **kwargs: texts.append(str(text)),
    )
    monkeypatch.setattr(
        diagram,
        "_draw_arrow",
        lambda p1, p2, *args, **kwargs: arrows.append((tuple(p1), tuple(p2))),
    )
    monkeypatch.setattr(
        diagram,
        "_draw_line",
        lambda p1, p2, *args, **kwargs: lines.append((tuple(p1), tuple(p2))),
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
        diagram.render_2d_diagram(
            HOST,
            state,
            zoom=1.0,
            on_select_layer=lambda layer: dives.append(layer),
            on_selection_changed=lambda: None,
        )
        geo = diagram.get_last_drawlist_geometry()
        hit_keys = [rect[4] for rect in diagram.get_last_diagram_hit_rects()]
        design_loop = diagram._topology_design_rects(state, 854.0).get("L0:loop:loop")
    finally:
        i18n.set_lang(previous_lang)
        dpg.destroy_context()
    return texts, arrows, lines, state, geo, hit_keys, design_loop, dives


def test_looped_overview_draws_compact_loop_diamond_and_independent_repeat(monkeypatch) -> None:
    texts, arrows, lines, state, geo, hit_keys, design_loop, _dives = _render(monkeypatch)
    joined = "\n".join(texts)
    # Loop representation is just "LOOP ×2"; the long body/passes/sharing/out-state
    # header and the in-container feedback annotation are gone.
    assert "LOOP ×2" in texts
    assert "LOOP x2 PASSES" not in joined
    assert "16 BLOCKS" not in joined
    assert "OUT | STATE" not in joined
    assert "FEEDBACK ->" not in joined
    assert "SHARED ACROSS PASSES" not in joined
    # The Repeat body is a plain independent stack: no weight-shared/selective-tie look.
    assert "STACK x16" in joined
    assert "SELECTIVE-TIE" not in joined
    assert "ATTN+FFN+NORM" not in joined
    # Compact Loop diamond is clickable and its design key is registered.
    assert "L0:loop:loop" in hit_keys
    assert design_loop is not None
    assert design_loop.w >= 150.0 and design_loop.h <= 60.0
    # Geometry is visible and the feedback arrow was drawn (an arrow call ending at
    # the Repeat body's right edge, with orthogonal feed segments ending at a channel).
    assert geo is not None and geo.content_is_visible()
    ox, oy = geo.origin_x, geo.origin_y
    arrows_shifted = [((a[0] + ox, a[1] + oy), (b[0] + ox, b[1] + oy)) for a, b in arrows]
    lines_shifted = [((a[0] + ox, a[1] + oy), (b[0] + ox, b[1] + oy)) for a, b in lines]
    repeat_rect = next(
        rect for rect in diagram.get_last_diagram_hit_rects() if rect[4] == "L0:repeat:layers"
    )
    repeat_right = repeat_rect[2]
    repeat_mid_y = (repeat_rect[1] + repeat_rect[3]) / 2.0
    loop_rect = next(
        rect for rect in diagram.get_last_diagram_hit_rects() if rect[4] == "L0:loop:loop"
    )
    loop_right = loop_rect[2]
    # DPG draw_arrow puts the head at p1.  The loop-back arrow must therefore have
    # p1 at the Repeat's right edge (head into the Repeat) and its tail at the channel.
    feedback_arrow = next(
        (
            (p1, p2)
            for p1, p2 in arrows_shifted
            if abs(p1[1] - repeat_mid_y) < 1.5 and abs(p1[0] - (repeat_right + 2.0)) < 2.5
        ),
        None,
    )
    assert feedback_arrow is not None, arrows_shifted
    p1, p2 = feedback_arrow
    assert p1[0] == pytest.approx(repeat_right + 2.0, abs=2.5)
    # The tail is a right-side channel beyond both boxes (not inside the Loop/Repeat),
    # and it is inside the layout width so the arrow cannot be clipped.  Head (p1) is
    # to the left of the tail (p2): the arrow points INTO the Repeat, not away.
    assert p2[0] > max(loop_right, repeat_right)
    assert p2[0] <= 854.0 - 10.0
    assert p1[0] < p2[0]
    # Two orthogonal feedback segments leave the Loop's right point and rise/fall to
    # the Repeat's centre line (horizontal + vertical).
    loop_mid_y = (loop_rect[1] + loop_rect[3]) / 2.0
    assert any(
        abs(a[1] - loop_mid_y) < 1.0 and abs(b[1] - loop_mid_y) < 1.0
        and abs(a[0] - loop_rect[2]) < 1.0 and abs(b[0] - p2[0]) < 1.0
        for a, b in lines_shifted
    ), lines_shifted
    assert any(
        abs(a[0] - p2[0]) < 1.0 and abs(b[0] - p2[0]) < 1.0
        and abs(a[1] - loop_mid_y) < 1.0 and abs(b[1] - repeat_mid_y) < 1.0
        for a, b in lines_shifted
    ), lines_shifted


def test_loop_diamond_click_selects_then_dives_into_body_subgraph(monkeypatch) -> None:
    texts, _arrows, _lines, state, _geo, _hit_keys, _design, dives = _render(monkeypatch)
    assert "LOOP ×2" in texts
    key = "L0:loop:loop"
    rect = _rect_for(key)
    assert _click_center(rect) is False
    assert state.diagram_selected == key
    assert dives == []
    assert state.nav_stack == [("L0", "模型总览")]
    # Second click dives into the loop body's Repeat subgraph (first body layer = 1).
    assert _click_center(rect) is True
    assert dives == [1]


def test_loop_overview_ignores_sharing_switches_and_keeps_simple_label(monkeypatch) -> None:
    def _all_off(state: AppState) -> None:
        for n in state.blueprint.graph.nodes:
            if n.type == "Loop":
                n.params["share_attention"] = False
                n.params["share_ffn"] = False
                n.params["share_norm"] = False

    texts, _arrows, _lines, _state, _geo, hit_keys, _design, _dives = _render(monkeypatch, mutate=_all_off)
    joined = "\n".join(texts)
    # The Loop stays "LOOP ×2"; switching sharing OFF must not add badge/header noise.
    assert "LOOP ×2" in texts
    assert "SHARED" not in joined
    assert "UNSHARED" not in joined
    assert "STACK x16" in joined
    assert "L0:loop:loop" in hit_keys


def test_loop_feedback_arrow_geometry_is_orthogonal_and_bounded() -> None:
    loop_rect = (390.0, 300.0, 150.0, 58.0)
    start_rect = (210.0, 70.0, 360.0, 90.0)
    geom = diagram._loop_feedback_arrow_geometry(loop_rect, start_rect, 854.0, 1.0)
    loop_cy = 300.0 + 29.0
    start_cy = 70.0 + 45.0
    start_right = 210.0 + 360.0
    loop_right = 390.0 + 150.0
    seg1, seg2 = geom["segments"]
    # Horizontal from the Loop's right point to the channel.
    assert seg1[0] == pytest.approx((loop_right, loop_cy))
    assert seg1[1][1] == pytest.approx(loop_cy)
    assert seg1[1][0] > max(loop_right, start_right)
    # Vertical along the channel from the Loop row up to the Repeat row.
    assert seg2[0][0] == pytest.approx(seg1[1][0])
    assert seg2[1] == pytest.approx((seg1[1][0], start_cy))
    # DPG draw_arrow's head is p1: geometry puts the head at the Repeat's right edge
    # (pointing left into the Repeat) and the tail at the channel.
    ap1, ap2 = geom["arrow"]
    assert ap1 == pytest.approx((start_right + 2.0, start_cy))
    assert ap2 == pytest.approx((seg1[1][0], start_cy))
    assert ap1[0] < ap2[0], "loop-back arrow must point into the Repeat (head at p1)"
    assert geom["channel_x"] <= 854.0 - 12.0
    # Narrow layout: the channel never exceeds the layout width.
    narrow = diagram._loop_feedback_arrow_geometry(loop_rect, (40.0, 70.0, 600.0, 90.0), 700.0, 1.0)
    assert narrow["channel_x"] <= 700.0
    assert narrow["arrow"][0][0] < narrow["channel_x"]
    assert narrow["arrow"][0][0] < narrow["arrow"][1][0]


def test_loop_overview_loop_diamond_does_not_mark_repeat_as_tied(monkeypatch) -> None:
    state = AppState()
    state.load_preset("looped")
    assert ledger.tie_chip_status(state.blueprint) == ("TIE: FULL-TIED", True)
    # The Repeat container itself is not a shared cross-layer stack anymore.
    texts, _arrows, _lines, _state, _geo, _hit_keys, _design, _dives = _render(monkeypatch)
    joined = "\n".join(texts)
    assert "STACK x16" in joined
    assert "SELECTIVE-TIE" not in joined
