"""Regression tests for diagram rebuilds and drawlist sizing.

The user log showed a hard crash while clicking a breadcrumb:

    File "weasellm/ui/diagram.py", line 878, in _render_topological_flow
        dpg.bind_item_handler_registry(dl_id, ihr)
    Exception: [1005] bind_item_handler_registry  Item not found: 87054

``_jump_crumb`` rebuilds the diagram while a stale drawlist id was still referenced.
These tests rebuild the L0/L2 diagrams repeatedly (preset switches, loop expansion,
dive in/out and breadcrumb jumps) and assert that nothing raises and that the
drawlist is sized to its measured content instead of cropping it.
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import diagram
from weasellm.ui.app import build_ui
from weasellm.ui.diagram import (
    DRAWLIST_PADDING,
    get_last_drawlist_geometry,
    get_last_module_bounds,
    render_2d_diagram,
    render_module_internals,
)
from weasellm.ui.state import AppState

HOST = "canvas_container"


@pytest.fixture()
def dpg_context():
    """A headless DearPyGui context with the real canvas container as host."""
    dpg.create_context()
    try:
        with dpg.window(tag="host_window"):
            with dpg.child_window(tag=HOST, horizontal_scrollbar=True):
                pass
        yield
    finally:
        dpg.destroy_context()


def _render_l0(state: AppState, zoom: float = 1.0) -> None:
    render_2d_diagram(HOST, state, zoom=zoom, on_select_layer=lambda idx: setattr(state, "selected_layer", idx))


def _go_to(state: AppState, *nav: tuple[str, str]) -> None:
    state.nav_stack = [("L0", "模型总览"), *nav]
    state.active_graph = "diagram" if len(nav) == 0 else f"{nav[-1][0]}:{nav[-1][1]}"


def test_repeated_l0_rebuild_through_presets_and_breadcrumb_jumps(dpg_context) -> None:
    """Rebuilding L0 (the breadcrumb path) must never bind a stale drawlist id."""
    state = AppState()
    for _round in range(3):
        for preset in ("looped", "photon_mod_loop", "selectively_tied", "llama"):
            state.load_preset(preset)
            state.expand_loops = True
            _render_l0(state)
            _render_l0(state)  # immediate rebuild (state.dirty -> refresh)

            # Breadcrumb path: dive in, then jump back to L0 (this used to crash).
            state.dive_into("L1", "llama_block")
            state.dive_into("L2", "attn")
            state.dive_into("L3", "attn")
            state.jump_to_crumb(1)  # back to L1
            state.jump_to_crumb(0)  # back to L0 overview
            state.expand_loops = True
            _render_l0(state)

            # Folded (non-topological) tower path rebuilds too.
            state.load_preset("llama")
            _render_l0(state)
            state.expand_loops = True
            _render_l0(state)


def test_real_refresh_all_survives_preset_switches_and_breadcrumb_jumps() -> None:
    """The user-facing path: build_ui -> refresh_all while breadcrumb-jumping."""
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        refresh_all = tags["refresh_all"]

        for _round in range(2):
            for preset in ("looped", "photon_mod_loop", "llama"):
                state.load_preset(preset)
                state.expand_loops = True
                refresh_all()
                refresh_all()

                state.dive_into("L1", "llama_block")
                refresh_all()
                state.dive_into("L2", "attn")
                refresh_all()
                state.dive_into("L3", "attn")
                refresh_all()

                # Exactly what _jump_crumb does (nav_stack truncation + graph switch).
                state.jump_to_crumb(2)
                refresh_all()
                state.jump_to_crumb(0)
                refresh_all()
                state.expand_loops = True
                refresh_all()

                geo = get_last_drawlist_geometry()
                assert geo is None or geo.canvas_w > 0
    finally:
        dpg.destroy_context()


def test_rebuild_at_several_zooms_does_not_raise(dpg_context) -> None:
    state = AppState()
    state.load_preset("looped")
    state.expand_loops = True
    for zoom in (0.6, 1.0, 1.4, 2.0, 1.0):
        _render_l0(state, zoom=zoom)  # refresh_all passes state.graph_zoom
        geo = get_last_drawlist_geometry()
        assert geo is not None
        assert geo.canvas_w > 0 and geo.canvas_h > 0


def test_expanded_loop_diagram_is_sized_to_its_content(dpg_context) -> None:
    """The expanded-loop drawing used to be cut off on the LEFT ("rs]" fragments)."""
    state = AppState()
    state.load_preset("looped")
    state.expand_loops = True
    for zoom in (1.0, 1.4, 2.0):
        _render_l0(state, zoom=zoom)
        geo = get_last_drawlist_geometry()
        assert geo is not None
        assert geo.kind == "L0-topology"
        # Nothing may fall outside the drawlist once its origin shift is applied.
        assert geo.content_is_visible(), geo
        assert geo.canvas_w >= geo.content_width + 2 * DRAWLIST_PADDING - 1.5
        assert geo.canvas_h >= geo.content_height + 2 * DRAWLIST_PADDING - 1.5


def test_l0_tower_and_l2_module_diagrams_are_not_clipped(dpg_context, monkeypatch) -> None:
    """L0 stacked tower and L2 module drawlists must cover their measured content."""
    # Simulate a narrow canvas window, where the L2 cards used to overflow both sides.
    monkeypatch.setattr(diagram, "_parent_extent", lambda *a, **k: (620, 500))

    state = AppState()
    state.load_preset("llama")
    _render_l0(state)
    tower = get_last_drawlist_geometry()
    assert tower is not None and tower.kind == "L0-tower"
    assert tower.content_is_visible(), tower

    for module_id, kind in (("attn", "L2-attention"), ("ffn", "L2-ffn")):
        _go_to(state, ("L1", "llama_block"), ("L2", module_id))
        render_module_internals(HOST, state, module_id, on_change=lambda: None, on_dive_l3=lambda mid: None)
        geo = get_last_drawlist_geometry()
        assert geo is not None and geo.kind == kind
        assert geo.content_is_visible(), geo
        assert geo.canvas_w >= geo.content_width + 2 * DRAWLIST_PADDING - 1.5
        assert get_last_module_bounds() is not None


def test_binding_a_handler_to_a_deleted_drawlist_is_ignored(dpg_context) -> None:
    """The exact crash: bind_item_handler_registry on an id that no longer exists."""
    drawlist = dpg.add_drawlist(width=120, height=90, parent=HOST)
    assert dpg.does_item_exist(drawlist)
    dpg.delete_item(drawlist)
    assert dpg.does_item_exist(drawlist) is False

    # No exception: the guarded binder simply refuses to touch a dead drawlist.
    assert diagram._safe_bind_click(drawlist, lambda *args: None) is None
    assert diagram._safe_bind_click(987654321, lambda *args: None) is None
    assert diagram._safe_bind_click(None, lambda *args: None) is None


def test_theme_and_delete_guards_never_raise_on_stale_ids(dpg_context) -> None:
    assert diagram._safe_bind_theme(987654321, object()) is False
    assert diagram._safe_bind_theme(None, object()) is False
    diagram._safe_delete(987654321)
    diagram._clear_children(987654321)


def test_render_module_internals_twice_rebuilds_cleanly(dpg_context) -> None:
    state = AppState()
    state.load_preset("llama")
    for _ in range(3):
        for module_id in ("attn", "ffn"):
            _go_to(state, ("L1", "llama_block"), ("L2", module_id))
            render_module_internals(HOST, state, module_id, on_change=lambda: None, on_dive_l3=lambda mid: None)
            render_module_internals(HOST, state, module_id, on_change=lambda: None, on_dive_l3=lambda mid: None)
