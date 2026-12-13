"""Interaction regressions for the L0 overview / L2 drawlist diagrams.

Three UX bugs are covered here:

1. the L0 overview drawlist used to hug its content on the left (a large empty dark
   area on the right), so the canvas must fill the hosting scroll container;
2. a single click used to dive in, which was far too easy, so a click now only
   selects and a *second* click on the same box dives;
3. the selected box must be visibly highlighted (``#FFD166`` + brighter fill), and
   clicking empty space must clear the selection.

The tests drive the real ``build_ui`` wiring and route clicks through
``weasellm.ui.diagram.handle_diagram_click``, i.e. exactly the path a DearPyGui
drawlist click handler takes.
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import diagram
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState


@pytest.fixture()
def ui():
    """A real (headless) studio UI plus its state."""
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


def _rect_for(key: str) -> tuple[float, float, float, float]:
    for x1, y1, x2, y2, rect_key in diagram.get_last_diagram_hit_rects():
        if rect_key == key:
            return x1, y1, x2, y2
    raise AssertionError(f"no hit box for {key!r}: {diagram.get_last_diagram_hit_rects()}")


def _center(rect: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = rect
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _click(rect: tuple[float, float, float, float]) -> bool:
    return diagram.handle_diagram_click(*_center(rect))


# ---------------------------------------------------------------------------
# 1. First click selects, second click on the same box dives (no single-click dive)
# ---------------------------------------------------------------------------
def test_single_click_selects_and_second_click_dives(ui) -> None:
    state, tags = ui
    tags["refresh_all"]()

    layer_key = "L0:layer:1"
    rect = _rect_for(layer_key)

    # First click: select only, no navigation.
    assert _click(rect) is False
    assert state.diagram_selected == layer_key
    assert state.nav_stack == [("L0", "模型总览")]

    # Repaint (what the app's frame loop does when the selection changes), then a
    # second click on the *same* already-selected layer dives into Level 1.
    tags["refresh_all"]()
    assert _click(_rect_for(layer_key)) is True
    assert state.nav_stack[-1][0] == "L1"
    assert len(state.nav_stack) == 2


# ---------------------------------------------------------------------------
# 2. Clicking empty space deselects
# ---------------------------------------------------------------------------
def test_clicking_empty_space_clears_the_selection(ui) -> None:
    state, tags = ui
    tags["refresh_all"]()

    rect = _rect_for("L0:layer:2")
    assert _click(rect) is False
    assert state.diagram_selected == "L0:layer:2"

    # The top-left corner is outside every drawn box: the selection is cleared and
    # nothing is navigated.
    assert diagram.handle_diagram_click(2.0, 2.0) is False
    assert state.diagram_selected is None
    assert state.nav_stack == [("L0", "模型总览")]


# ---------------------------------------------------------------------------
# 3. The L0 drawlist canvas fills the host container (drawing border spans the panel)
# ---------------------------------------------------------------------------
def test_l0_drawlist_fills_the_container_width(ui, monkeypatch) -> None:
    _state, tags = ui
    # A 1680x1000 window leaves roughly a 1400 px wide canvas column.
    monkeypatch.setattr(diagram, "_container_size", lambda *args, **kwargs: (1400.0, 900.0))
    tags["refresh_all"]()

    geo = diagram.get_last_drawlist_geometry()
    assert geo is not None
    assert geo.kind == "L0-tower"
    assert geo.container_w == pytest.approx(1400.0)
    assert geo.canvas_w >= geo.container_w  # fills the viewport width
    assert geo.canvas_h >= 900.0  # fills at least the visible height
    assert geo.content_is_visible(), geo

    # The drawing itself is centred horizontally inside the canvas instead of
    # hugging the left edge.
    assert geo.content_center_x == pytest.approx(geo.canvas_w / 2.0, abs=1.5)
    assert geo.content_min_x + geo.origin_x >= diagram.DRAWLIST_PADDING - 0.5


# ---------------------------------------------------------------------------
# 4. The expanded L0 flow selects a Repeat container before diving
# ---------------------------------------------------------------------------
def test_expanded_flow_repeat_requires_a_second_click(ui) -> None:
    state, tags = ui
    state.load_preset("looped")
    state.expand_loops = True
    tags["refresh_all"]()

    geo = diagram.get_last_drawlist_geometry()
    assert geo is not None and geo.kind == "L0-topology"
    repeat_keys = [
        key
        for *_, key in diagram.get_last_diagram_hit_rects()
        if key is not None and key.startswith("L0:repeat:")
    ]
    assert repeat_keys, "the expanded loop must expose a clickable Repeat container"
    key = repeat_keys[0]

    assert _click(_rect_for(key)) is False
    assert state.diagram_selected == key
    assert state.nav_stack == [("L0", "模型总览")]

    tags["refresh_all"]()
    assert _click(_rect_for(key)) is True
    assert state.nav_stack[-1][0] == "L1"


# ---------------------------------------------------------------------------
# 5. L2 module cards behave identically (select first, dive on the second click)
# ---------------------------------------------------------------------------
def test_l2_card_select_then_dive(ui) -> None:
    state, tags = ui
    state.dive_into("L1", "llama_block")
    state.dive_into("L2", "attn")
    tags["refresh_all"]()
    assert tags["view_kind"]() == "module"

    geo = diagram.get_last_drawlist_geometry()
    assert geo is not None and geo.kind == "L2-attention"
    assert geo.canvas_w >= geo.container_w

    card_keys = [
        key
        for *_, key in diagram.get_last_diagram_hit_rects()
        if key is not None and key.startswith("L2:attn:card:")
    ]
    assert card_keys
    key = card_keys[0]

    assert _click(_rect_for(key)) is False
    assert state.diagram_selected == key
    assert state.nav_stack[-1] == ("L2", "attn")

    tags["refresh_all"]()
    assert _click(_rect_for(key)) is True
    assert state.nav_stack[-1][0] == "L3"
