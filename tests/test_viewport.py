"""Viewport regression tests: graph space must never move when the camera does.

These tests are headless on purpose: the viewport maths lives in
``weasellm.ui.viewport`` and is DearPyGui-free, so zoom/pan/Fit All can be
verified without opening a window or touching the 3D pipeline.  The Maya-style
unified viewport keys (``F`` frame, ``A`` fit all, ``Home`` reset) are exercised
through the real ``build_ui`` tag table so every level shares one code path.
"""

from __future__ import annotations

import math

import dearpygui.dearpygui as dpg
import pytest

from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_photon_mod_loop_preset,
    build_selectively_tied_preset,
)
from weasellm.ui import app as app_module
from weasellm.ui.app import build_ui
from weasellm.ui.canvas import get_canvas_content_bounds, get_canvas_selection_bounds
from weasellm.ui.state import AppState
from weasellm.ui.viewport import (
    CANVAS_PADDING,
    ROUTING_CHANNEL_W,
    Bounds,
    CanvasPlacement,
    Rect,
    Viewport,
    bounds_from_rects,
    clamp_zoom,
    graph_content_bounds,
    graph_content_rects,
    handle_wheel,
    lateral_channel_rects,
    node_rects,
    repeat_container_rect,
    selection_bounds,
    wheel_should_zoom,
)

VIEW_W = 900.0
VIEW_H = 620.0


@pytest.fixture()
def ui():
    """A real (headless) studio UI plus its state, driven through the tag table."""
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


def _alpha_blueprints():
    return {
        "llama": build_llama_preset(),
        "looped": build_looped_preset(),
        "selectively_tied": build_selectively_tied_preset(),
        "photon_mod_loop": build_photon_mod_loop_preset(),
    }


# ---------------------------------------------------------------------------
# 1. Zoom keeps the mouse anchor point stable
# ---------------------------------------------------------------------------
def test_zoom_keeps_the_mouse_anchor_point_stable() -> None:
    viewport = Viewport(zoom=1.0, pan_x=36.0, pan_y=-18.0)
    for anchor in ((0.0, 0.0), (220.0, 140.0), (VIEW_W, VIEW_H)):
        graph_point = viewport.screen_to_graph(anchor)
        for factor in (1.1, 0.9, 1.5, 0.5, 2.0):
            zoomed = viewport.zoomed_at(anchor, viewport.zoom * factor)
            sx, sy = zoomed.graph_to_screen(graph_point)
            assert math.isclose(sx, anchor[0], abs_tol=1e-6), (anchor, factor, sx)
            assert math.isclose(sy, anchor[1], abs_tol=1e-6), (anchor, factor, sy)


def test_zoom_anchor_stable_through_the_canvas_placement() -> None:
    """The real canvas transform (padding + translation) must keep the anchor fixed too."""
    blueprint = build_photon_mod_loop_preset()
    bounds = graph_content_bounds(blueprint, "root")
    assert bounds is not None
    placement = CanvasPlacement(Viewport(1.0, 0.0, 0.0), bounds)

    node = blueprint.graph.nodes[2]
    anchor = placement.place(node.position)  # cursor exactly on the node's corner
    graph_point = placement.unplace(anchor)

    for factor in (1.1, 1.5, 0.75):
        next_placement = placement.zoom_at_canvas_point(anchor, placement.viewport.zoom * factor)
        sx, sy = next_placement.place(graph_point)
        assert math.isclose(sx, anchor[0], abs_tol=1e-6)
        assert math.isclose(sy, anchor[1], abs_tol=1e-6)


def test_clamp_zoom_never_produces_a_broken_viewport() -> None:
    for bad in (0.0, -5.0, float("nan")):
        assert clamp_zoom(bad) == 1.0
    assert clamp_zoom(99.0) == 2.0
    assert clamp_zoom(0.001) == 0.1


# ---------------------------------------------------------------------------
# 2. Fit All covers nodes *and* containers / channels / labels
# ---------------------------------------------------------------------------
def test_fit_all_bounds_cover_nodes_containers_and_channels() -> None:
    blueprint = build_photon_mod_loop_preset()
    rects = node_rects(blueprint, "root")
    assert rects, "preset should have root nodes"

    bounds = graph_content_bounds(blueprint, "root")
    assert bounds is not None

    # Every node rectangle is inside the Fit All bounds.
    for node_id, rect in rects.items():
        assert bounds.contains_rect(rect), node_id

    # Repeat containers extend beyond the bare node rectangle.
    repeats = [n for n in blueprint.graph.nodes if n.type == "Repeat"]
    assert repeats
    for node in repeats:
        container = repeat_container_rect(rects[node.id])
        assert bounds.contains_rect(container)
        assert container.right > rects[node.id].right

    # Cross-layer residual channels are reserved and covered.
    channels = lateral_channel_rects(blueprint, "root", rects)
    assert channels, "photon_mod_loop has lateral residual edges"
    for channel in channels:
        assert bounds.contains_rect(channel)
        assert channel.w >= ROUTING_CHANNEL_W - 1e-6

    bare_nodes = bounds_from_rects(rects.values())
    assert bare_nodes is not None
    # Containers/labels/channels extend the drawing beyond the bare node union.
    assert bounds.width > bare_nodes.width
    assert bounds.min_y < bare_nodes.min_y
    assert bounds.min_x <= bare_nodes.min_x


@pytest.mark.parametrize("preset_name", ["llama", "looped", "selectively_tied", "photon_mod_loop"])
def test_fit_all_puts_every_node_inside_the_visible_viewport(preset_name: str) -> None:
    blueprint = _alpha_blueprints()[preset_name]
    bounds = graph_content_bounds(blueprint, "root")
    assert bounds is not None

    fitted = Viewport().fit(bounds, VIEW_W, VIEW_H)
    placement = CanvasPlacement(fitted, bounds)
    assert 0.1 <= fitted.zoom <= 2.0

    for node_id, rect in node_rects(blueprint, "root").items():
        x0, y0 = placement.place((rect.x, rect.y))
        x1, y1 = placement.place((rect.right, rect.bottom))
        assert 0.0 <= x0 <= VIEW_W, (preset_name, node_id, x0)
        assert 0.0 <= y0 <= VIEW_H, (preset_name, node_id, y0)
        assert 0.0 <= x1 <= VIEW_W, (preset_name, node_id, x1)
        assert 0.0 <= y1 <= VIEW_H, (preset_name, node_id, y1)


def test_fit_all_keeps_large_label_and_container_content_visible() -> None:
    """A Repeat container with a long label must not be cropped by the fitted view."""
    blueprint = build_selectively_tied_preset()
    bounds = graph_content_bounds(blueprint, "root")
    assert bounds is not None
    fitted = Viewport().fit(bounds, 480.0, 360.0)  # deliberately small window
    placement = CanvasPlacement(fitted, bounds)
    for rect in graph_content_rects(blueprint, "root"):
        x0, y0 = placement.place((rect.x, rect.y))
        x1, y1 = placement.place((rect.right, rect.bottom))
        assert -0.5 <= x0 and x1 <= 480.5, (rect, x0, x1)
        assert -0.5 <= y0 and y1 <= 360.5, (rect, y0, y1)


def test_fit_all_padding_is_respected() -> None:
    blueprint = build_llama_preset()
    bounds = graph_content_bounds(blueprint, "root")
    assert bounds is not None
    fitted = Viewport().fit(bounds, VIEW_W, VIEW_H)
    placement = CanvasPlacement(fitted, bounds)
    x0, y0 = placement.place((bounds.min_x, bounds.min_y))
    assert x0 >= CANVAS_PADDING - 1e-6
    assert y0 >= CANVAS_PADDING - 1e-6


# ---------------------------------------------------------------------------
# 3. Pan / zoom / Fit All never mutate the blueprint
# ---------------------------------------------------------------------------
def test_pan_and_zoom_never_mutate_blueprint_node_positions() -> None:
    state = AppState()
    state.load_preset("photon_mod_loop")
    before = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    subgraph_before = {
        sg_id: {n.id: tuple(n.position) for n in sg.nodes} for sg_id, sg in state.blueprint.subgraphs.items()
    }

    state.zoom_at(1.6, (320.0, 240.0))
    state.pan_by(-140.0, 65.0)
    state.zoom_at(0.8, (10.0, 10.0))
    bounds = graph_content_bounds(state.blueprint, "root")
    assert bounds is not None
    state.set_viewport(Viewport().fit(bounds, VIEW_W, VIEW_H))
    state.reset_view()

    after = {n.id: tuple(n.position) for n in state.blueprint.graph.nodes}
    assert after == before
    assert {sg_id: {n.id: tuple(n.position) for n in sg.nodes} for sg_id, sg in state.blueprint.subgraphs.items()} == subgraph_before


def test_placed_positions_round_trip_and_leave_graph_space_alone() -> None:
    blueprint = build_llama_preset()
    bounds = graph_content_bounds(blueprint, "root")
    assert bounds is not None
    positions = {n.id: tuple(n.position) for n in blueprint.graph.nodes}
    snapshot = {nid: tuple(pos) for nid, pos in positions.items()}

    placement = CanvasPlacement(Viewport(1.5, pan_x=-40.0, pan_y=12.0), bounds)
    for node_id, pos in positions.items():
        screen = placement.place(pos)
        assert screen != pos or (pos == (0.0, 0.0))
        back = placement.unplace(screen)
        assert math.isclose(back[0], pos[0], abs_tol=1e-6)
        assert math.isclose(back[1], pos[1], abs_tol=1e-6)
        # graph space still untouched
        node = next(n for n in blueprint.graph.nodes if n.id == node_id)
        assert tuple(node.position) == snapshot[node_id]


def test_canvas_grows_with_content_instead_of_clipping_it() -> None:
    blueprint = build_photon_mod_loop_preset()
    bounds = graph_content_bounds(blueprint, "root")
    assert bounds is not None

    # Zooming in must enlarge the canvas instead of cropping the right-hand side.
    for zoom in (1.0, 1.5, 2.0):
        placement = CanvasPlacement(Viewport(zoom, 0.0, 0.0), bounds)
        cw, ch = placement.canvas_size(VIEW_W, VIEW_H)
        assert cw >= bounds.width * zoom + 2 * CANVAS_PADDING - 1e-6
        assert ch >= bounds.height * zoom + 2 * CANVAS_PADDING - 1e-6
        x1, y1 = placement.place((bounds.max_x, bounds.max_y))
        assert x1 <= cw and y1 <= ch

    # The largest node rectangle always lands fully inside the generated canvas.
    for node_id, rect in node_rects(blueprint, "root").items():
        placement = CanvasPlacement(Viewport(1.5, 0.0, 0.0), bounds)
        x0, y0 = placement.place((rect.x, rect.y))
        x1, y1 = placement.place((rect.right, rect.bottom))
        cw, ch = placement.canvas_size(VIEW_W, VIEW_H)
        assert 0.0 <= x0 and x1 <= cw, (node_id, x0, x1, cw)
        assert 0.0 <= y0 and y1 <= ch, (node_id, y0, y1, ch)

    # Panning right/down grows the canvas so the drawing stays reachable.
    panned = CanvasPlacement(Viewport(1.0, 0.0, 0.0).panned_by(400.0, 260.0), bounds)
    pw, ph = panned.canvas_size(VIEW_W, VIEW_H)
    x1, y1 = panned.place((bounds.max_x, bounds.max_y))
    assert x1 <= pw and y1 <= ph
    assert pw > VIEW_W


def test_selection_bounds_cover_the_selected_node_only() -> None:
    blueprint = build_photon_mod_loop_preset()
    target = blueprint.graph.nodes[2]
    bounds = selection_bounds(blueprint, "root", [target.id])
    assert bounds is not None
    rect = node_rects(blueprint, "root")[target.id]
    assert bounds.contains_rect(rect)
    assert bounds.width >= rect.w
    assert selection_bounds(blueprint, "root", []) is None


# ---------------------------------------------------------------------------
# 4. Wheel: Maya-style, the wheel always zooms over the canvas
# ---------------------------------------------------------------------------
def test_plain_wheel_zooms_at_the_cursor_and_ctrl_is_an_alias() -> None:
    """Intentional spec change: a plain wheel now zooms (``Ctrl+Wheel`` is an alias).

    The previous behaviour (plain wheel scrolls, Ctrl+Wheel zooms) is deliberately
    gone because the user asked for Maya-style unified viewport keys.
    """
    viewport = Viewport(1.0, 10.0, 20.0)
    anchor = (310.0, 205.0)
    graph_point = viewport.screen_to_graph(anchor)

    for ctrl_down in (False, True):
        for delta in (1.0, -1.0):
            zoomed = handle_wheel(
                viewport,
                delta=delta,
                ctrl_down=ctrl_down,
                wheel_zoom_mode=False,
                over_canvas=True,
                anchor=anchor,
            )
            assert zoomed.zoom != viewport.zoom, (ctrl_down, delta)
            if delta > 0:
                assert zoomed.zoom > viewport.zoom
            else:
                assert zoomed.zoom < viewport.zoom
            # The graph point under the cursor must not move.
            sx, sy = zoomed.graph_to_screen(graph_point)
            assert math.isclose(sx, anchor[0], abs_tol=1e-6)
            assert math.isclose(sy, anchor[1], abs_tol=1e-6)

    # A plain wheel zooms now, with or without Ctrl.
    assert wheel_should_zoom(ctrl_down=False, wheel_zoom_mode=False, over_canvas=True) is True
    assert wheel_should_zoom(ctrl_down=True, wheel_zoom_mode=False, over_canvas=True) is True


def test_wheel_outside_the_canvas_still_never_zooms() -> None:
    """Panels keep their normal wheel scrolling; only the canvas owns the wheel."""
    viewport = Viewport(1.0, 10.0, 20.0)
    for ctrl_down in (False, True):
        unchanged = handle_wheel(
            viewport,
            delta=1.0,
            ctrl_down=ctrl_down,
            wheel_zoom_mode=True,
            over_canvas=False,
            anchor=(200.0, 150.0),
        )
        assert unchanged == viewport
    assert wheel_should_zoom(ctrl_down=False, wheel_zoom_mode=True, over_canvas=False) is False
    assert wheel_should_zoom(ctrl_down=True, wheel_zoom_mode=True, over_canvas=False) is False


# ---------------------------------------------------------------------------
# 5. Maya-style unified viewport keys at every level (shared command path)
# ---------------------------------------------------------------------------
def _dive_to_l2(state: AppState, tags: dict) -> None:
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    state.dive_into("L2", "attn")
    tags["refresh_all"]()


def test_viewport_command_is_the_single_shared_path(ui) -> None:
    _state, tags = ui
    for name in ("frame", "fit", "reset", "frame_selected", "fit_all", "reset_view", "f", "a", "home"):
        assert callable(tags["viewport_command"])
        tags["viewport_command"](name)  # must never raise, at any level
    assert tags["view_kind"]() == "diagram"  # L0 overview after construction
    # No cursor position in a headless run: the hotkey wrapper is a safe no-op.
    tags["viewport_hotkey"]("frame")
    tags["viewport_hotkey"]("fit")
    tags["viewport_hotkey"]("reset")


def test_wheel_zoom_on_the_l0_diagram_changes_zoom_and_keeps_the_anchor(ui) -> None:
    """The wheel handler routes through _apply_zoom; drawlist views defer their scroll."""
    state, tags = ui
    assert tags["view_kind"]() == "diagram"
    before = state.graph_zoom
    tags["apply_zoom"](before * 1.1, (300.0, 240.0))  # exactly what _on_mouse_wheel calls
    assert state.graph_zoom > before
    assert tags["zoom_state"]["pending_scroll"] is not None
    tags["render_view"]()  # the rebuild consumes the deferred scroll offset
    assert tags["zoom_state"]["pending_scroll"] is None


def test_hotkey_f_frames_the_selected_node(ui, monkeypatch) -> None:
    state, tags = ui
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"

    target = state.blueprint.subgraphs["llama_block"].nodes[0]
    monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: [target.id])
    state.set_viewport(Viewport(1.0, 0.0, 0.0))

    tags["viewport_command"]("frame")

    bounds = get_canvas_selection_bounds(state.blueprint, "llama_block", [target.id])
    assert bounds is not None
    view_w, view_h = tags["zoom_state"]["view_size"]
    expected = Viewport(1.0).fit(bounds, view_w, view_h, padding=56.0, max_zoom=1.5)
    assert state.graph_zoom == pytest.approx(expected.zoom)
    assert state.pan_x == pytest.approx(expected.pan_x)
    assert state.pan_y == pytest.approx(expected.pan_y)
    assert "聚焦" in state.last_log or "Framed" in state.last_log


def test_hotkey_a_fits_all_and_f_without_selection_falls_back_to_fit(ui, monkeypatch) -> None:
    state, tags = ui
    state.dive_into("L1", "llama_block")
    tags["refresh_all"]()
    monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: [])

    state.set_viewport(Viewport(1.8, 40.0, 30.0))
    tags["viewport_command"]("fit")

    bounds = get_canvas_content_bounds(state.blueprint, "llama_block")
    assert bounds is not None
    view_w, view_h = tags["zoom_state"]["view_size"]
    expected = Viewport().fit(bounds.expanded(4.0), view_w, view_h, padding=CANVAS_PADDING + 8.0)
    assert state.graph_zoom == pytest.approx(expected.zoom)
    assert state.pan_x == pytest.approx(expected.pan_x)
    assert state.pan_y == pytest.approx(expected.pan_y)

    # F with nothing selected == Fit All.
    state.set_viewport(Viewport(1.8, 40.0, 30.0))
    tags["viewport_command"]("frame")
    assert state.graph_zoom == pytest.approx(expected.zoom)
    assert state.pan_x == pytest.approx(expected.pan_x)
    assert state.pan_y == pytest.approx(expected.pan_y)


def test_hotkeys_work_at_the_l2_diagram_level(ui) -> None:
    state, tags = ui
    _dive_to_l2(state, tags)
    assert tags["view_kind"]() == "module"

    # Zoom in first so Fit All / Reset View have something to undo.
    state.set_viewport(Viewport(1.7, 20.0, 10.0))
    tags["viewport_command"]("frame")  # no node selection at L2 -> Fit All fallback
    assert (state.graph_zoom, state.pan_x, state.pan_y) == (1.0, 0.0, 0.0)

    state.set_viewport(Viewport(1.4, 12.0, 6.0))
    tags["viewport_command"]("fit")
    assert (state.graph_zoom, state.pan_x, state.pan_y) == (1.0, 0.0, 0.0)

    state.set_viewport(Viewport(1.9, -30.0, 25.0))
    tags["viewport_command"]("home")  # Home = Reset View
    assert (state.graph_zoom, state.pan_x, state.pan_y) == (1.0, 0.0, 0.0)
    assert state.last_log


def test_alt_middle_pan_is_not_gated_to_node_editors(ui) -> None:
    """Panning must stay available on the drawlist levels (L0 overview, L2)."""
    state, tags = ui
    assert tags["view_kind"]() == "diagram"
    before = (state.graph_zoom, state.pan_x, state.pan_y)
    tags["pan_by"](18.0, -12.0)  # used to early-return when no node canvas exists
    assert (state.graph_zoom, state.pan_x, state.pan_y) != before
    assert state.graph_zoom == before[0]  # panning never changes zoom

    _dive_to_l2(state, tags)
    tags["pan_by"](-8.0, 5.0)
    assert tags["view_kind"]() == "module"


def test_app_state_keeps_explicit_viewport_state() -> None:
    state = AppState()
    assert state.graph_zoom == 1.0
    assert (state.pan_x, state.pan_y) == (0.0, 0.0)
    assert state.wheel_zoom_mode is False

    state.set_viewport(Viewport(1.5, -120.0, 44.0))
    assert state.graph_zoom == 1.5
    state.reset_pan()
    assert (state.pan_x, state.pan_y) == (0.0, 0.0)
    assert state.graph_zoom == 1.5
    state.reset_view()
    assert (state.graph_zoom, state.pan_x, state.pan_y) == (1.0, 0.0, 0.0)


def test_bounds_helpers_are_consistent() -> None:
    rects = [Rect(0.0, 0.0, 10.0, 10.0), Rect(40.0, 20.0, 5.0, 5.0)]
    bounds = bounds_from_rects(rects)
    assert bounds == Bounds(0.0, 0.0, 45.0, 25.0)
    assert bounds_from_rects([]) is None
    assert bounds.union(Rect(-5.0, -5.0, 1.0, 1.0)) == Bounds(-5.0, -5.0, 45.0, 25.0)
    with pytest.raises(ValueError):
        Rect(0.0, 0.0, -1.0, 0.0)
