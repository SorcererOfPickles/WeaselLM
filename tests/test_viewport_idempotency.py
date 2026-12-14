"""Viewport idempotency regressions: ``F`` / ``A`` / ``Home`` must never creep.

The reproducible bug was:

    fullscreen -> load the Llama baseline -> L0 Overview -> select a layer ->
    press ``F`` repeatedly -> the drawing shrinks into a tiny cluster near the top,
    and afterwards ``A`` appears to do nothing.

Root cause: ``Fit All`` on the drawlist levels read the *rendered* canvas size and
divided it by the *current* zoom (``Bounds(0, 0, canvas_w / zoom, canvas_h / zoom)``).
Because the canvas is always at least as tall as the window, ``bounds / zoom`` grew as
the zoom shrank, so every press multiplied the zoom by ``(view - 2*padding)/container``
- a geometric shrink that stopped at the minimum zoom (``A`` then "did nothing").
A second, smaller feedback loop lived in ``_capture_live_sizes``, which divided the
measured node size by the zoom, making selection bounds camera-dependent.

These tests pin the fixed contract down at every level that shares the viewport code:

* ``F`` / ``A`` are **absolute** cameras computed from graph-space bounds;
* pressing them any number of times is bit-identical;
* the result does not depend on the camera you start from;
* alternating commands never drift;
* a window resize is picked up and the selection is still centred;
* graph space (node positions, ``total_params``) is never mutated by a camera.
"""

from __future__ import annotations

import logging

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import app as app_module
from weasellm.ui import diagram
from weasellm.ui.app import build_ui
from weasellm.ui.canvas import get_canvas_content_bounds, get_canvas_selection_bounds
from weasellm.ui.state import AppState
from weasellm.ui.viewport import (
    CAMERA_MAX_ZOOM,
    CAMERA_MIN_ZOOM,
    CANVAS_PADDING,
    DIAGRAM_MIN_ZOOM,
    MIN_ZOOM,
    NODE_EDITOR_MIN_ZOOM,
    NODE_EDITOR_MAX_ZOOM,
    PAN_KEEP_VISIBLE,
    Bounds,
    CanvasPlacement,
    Viewport,
    camera_for_bounds,
)

REPEAT = 100
PRESET = "llama"
BLOCK = "llama_block"

#: Layout containers the camera must never resize / scroll.  ``canvas_container`` is
#: the canvas itself; it has to keep filling its slot (width/height ``-1``).
WORKSPACE_TAGS = (
    "brand_bar_slot",
    "graph_tabs_bar",
    "left_panel",
    "right_panel",
    "canvas_container",
    "tutorial_container",
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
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


def _camera(state: AppState) -> tuple[float, float, float]:
    return (state.graph_zoom, state.pan_x, state.pan_y)


def _go_to_l1(state: AppState, tags: dict) -> None:
    state.load_preset(PRESET)
    state.dive_into("L1", BLOCK)
    tags["refresh_all"]()
    tags["render_view"]()
    assert tags["view_kind"]() == "graph"


def _go_to_l3(state: AppState, tags: dict) -> None:
    state.load_preset(PRESET)
    state.dive_into("L1", BLOCK)
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    tags["refresh_all"]()
    tags["render_view"]()
    assert tags["view_kind"]() == "graph"


def _select(monkeypatch, node_ids: list[str]) -> None:
    monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: list(node_ids))


def _first_node(state: AppState, graph_key: str):
    if graph_key == "root":
        return state.blueprint.graph.nodes[0]
    if graph_key.startswith("L3:"):
        graph = state.active_l3_graph()
        assert graph is not None
        return graph.nodes[0]
    return state.blueprint.subgraphs[graph_key].nodes[0]


def _node_positions(state: AppState) -> dict[str, tuple[float, float]]:
    snapshot: dict[str, tuple[float, float]] = {
        f"root:{node.id}": tuple(node.position) for node in state.blueprint.graph.nodes
    }
    for sg_id, sg in state.blueprint.subgraphs.items():
        for node in sg.nodes:
            snapshot[f"{sg_id}:{node.id}"] = tuple(node.position)
    for sg_id, sg in state.blueprint.l3_graphs.items():
        for node in sg.nodes:
            snapshot[f"L3:{sg_id}:{node.id}"] = tuple(node.position)
    return snapshot


def _select_l0_layer(state: AppState, tags: dict, layer: int = 2) -> str:
    """Click an L0 overview layer exactly like the UI does (first click selects)."""
    tags["refresh_all"]()
    key = f"L0:layer:{layer}"
    for x1, y1, x2, y2, rect_key in diagram.get_last_diagram_hit_rects():
        if rect_key == key:
            diagram.handle_diagram_click((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            tags["render_view"]()
            assert state.diagram_selected == key
            return key
    raise AssertionError(f"L0 overview has no {key!r} hit box")


def _assert_centred(
    state: AppState,
    graph_key: str,
    node_ids: list[str],
    view_size,
    padding: float = 56.0,
) -> None:
    """The selection's graph-space centre must land on the centre of its frame.

    ``Viewport.fit`` (and therefore the absolute camera) centres the bounds inside the
    requested padded frame: with ``padding == CANVAS_PADDING`` that is the exact
    viewport centre.  ``F`` uses a wider inset, so the same camera places the centre at
    the frame centre while the on-screen bias stays bounded by that inset.
    """
    from weasellm.ui.viewport import CANVAS_PADDING

    bounds = get_canvas_selection_bounds(state.view_blueprint(), graph_key, node_ids)
    assert bounds is not None
    frame = CanvasPlacement(state.viewport(), bounds, padding=padding)
    sx, sy = frame.place((bounds.cx, bounds.cy))
    assert sx == pytest.approx(float(view_size[0]) / 2.0, abs=1e-6)
    assert sy == pytest.approx(float(view_size[1]) / 2.0, abs=1e-6)
    # No hidden drift in the renderer's coordinate convention: the drawn centre stays
    # inside the frame inset of the viewport centre.
    on_screen = CanvasPlacement(state.viewport(), bounds, padding=CANVAS_PADDING).place(
        (bounds.cx, bounds.cy)
    )
    assert abs(on_screen[0] - float(view_size[0]) / 2.0) <= padding
    assert abs(on_screen[1] - float(view_size[1]) / 2.0) <= padding


# ---------------------------------------------------------------------------
# 1. F repeated 100x with an unchanged selection
# ---------------------------------------------------------------------------
def test_frame_selected_100x_is_identical_l0_overview(ui) -> None:
    """The reported repro: L0 overview, a selected layer, F pressed 100 times.

    ``F`` must *zoom* the drawing to the selected box again (the idempotency fix had
    reduced it to a scroll), while the absolute camera keeps it from creeping.
    """
    state, tags = ui
    _select_l0_layer(state, tags, layer=2)
    fit_camera = _camera(state)
    fit_zoom = fit_camera[0]

    tags["viewport_command"]("frame")
    first = _camera(state)
    # The camera frames the *design-space* box of the selected layer only.
    selected = diagram.diagram_selection_design_bounds(
        state, "L0:layer:2", *diagram.diagram_parent_size()
    )
    assert selected is not None
    expected = camera_for_bounds(
        selected, *tags["zoom_state"]["view_size"], max_zoom=CAMERA_MAX_ZOOM
    )
    assert first == pytest.approx((expected.zoom, expected.pan_x, expected.pan_y), abs=1e-9)
    assert first[0] > fit_zoom, (first[0], fit_zoom)  # it really zoomed in
    assert CAMERA_MIN_ZOOM <= first[0] <= CAMERA_MAX_ZOOM

    for _ in range(REPEAT):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert _camera(state) == first  # bit-identical, not merely close

    # Back to the whole drawing: A is the absolute fit camera again.
    tags["viewport_command"]("fit")
    assert _camera(state) == fit_camera
    assert CAMERA_MIN_ZOOM <= state.graph_zoom <= CAMERA_MAX_ZOOM


def test_frame_selected_100x_is_identical_l1_node_editor(ui, monkeypatch) -> None:
    state, tags = ui
    _go_to_l1(state, tags)
    target = _first_node(state, BLOCK)
    _select(monkeypatch, [target.id])

    tags["viewport_command"]("frame")
    first = _camera(state)
    for _ in range(REPEAT):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert _camera(state) == first
        _ = get_canvas_content_bounds(state.blueprint, BLOCK)  # the drawing is stable
    assert CAMERA_MIN_ZOOM <= first[0] <= CAMERA_MAX_ZOOM


# ---------------------------------------------------------------------------
# 2. A (Fit All) repeated 100x
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("level", ["overview", "l1"])
def test_fit_all_100x_is_identical(ui, monkeypatch, level: str) -> None:
    state, tags = ui
    if level == "l1":
        _go_to_l1(state, tags)
    else:
        tags["refresh_all"]()
        tags["render_view"]()
    _select(monkeypatch, [])

    tags["viewport_command"]("fit")
    first = _camera(state)
    if level == "overview":
        # (a) A is the absolute fit of the 1:1 layout model, within the camera range.
        bounds = diagram.diagram_design_bounds(state, *diagram.diagram_parent_size())
        expected = camera_for_bounds(
            bounds, *tags["zoom_state"]["view_size"], max_zoom=CAMERA_MAX_ZOOM
        )
        assert first == pytest.approx((expected.zoom, expected.pan_x, expected.pan_y), abs=1e-9)
        assert CAMERA_MIN_ZOOM <= first[0] <= CAMERA_MAX_ZOOM
    for _ in range(REPEAT):
        tags["viewport_command"]("fit")
        tags["render_view"]()
        assert _camera(state) == first
    assert CAMERA_MIN_ZOOM <= state.graph_zoom <= CAMERA_MAX_ZOOM


# ---------------------------------------------------------------------------
# 3. F is independent of the initial camera
# ---------------------------------------------------------------------------
def test_frame_selected_ignores_the_initial_camera_l1(ui, monkeypatch) -> None:
    state, tags = ui
    _go_to_l1(state, tags)
    target = _first_node(state, BLOCK)
    _select(monkeypatch, [target.id])

    starts = [
        Viewport(0.2, -900.0, 640.0),
        Viewport(1.0, 0.0, 0.0),
        Viewport(1.9, 120.0, -80.0),
        Viewport(CAMERA_MIN_ZOOM, 5000.0, 5000.0),
        Viewport(CAMERA_MAX_ZOOM, -3000.0, 2000.0),
    ]
    results = []
    for start in starts:
        state.set_viewport(start)
        tags["viewport_command"]("frame")
        results.append(_camera(state))
    for camera in results[1:]:
        assert camera == pytest.approx(results[0], abs=1e-9)


def test_frame_selected_ignores_the_initial_camera_l3(ui, monkeypatch) -> None:
    state, tags = ui
    _go_to_l3(state, tags)
    target = _first_node(state, state.active_graph)
    _select(monkeypatch, [target.id])

    results = []
    for start in (Viewport(0.25, -400.0, 250.0), Viewport(1.0, 0.0, 0.0), Viewport(1.8, 60.0, 40.0)):
        state.set_viewport(start)
        tags["viewport_command"]("frame")
        results.append(_camera(state))
    for camera in results[1:]:
        assert camera == pytest.approx(results[0], abs=1e-9)


# ---------------------------------------------------------------------------
# 4. F / A / Home alternating 30x must not drift
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("level", ["overview", "l1", "l3"])
def test_alternating_frame_fit_reset_never_drifts(ui, monkeypatch, level: str) -> None:
    state, tags = ui
    if level == "l1":
        _go_to_l1(state, tags)
        graph_key = BLOCK
    elif level == "l3":
        _go_to_l3(state, tags)
        graph_key = state.active_graph
    else:
        tags["refresh_all"]()
        tags["render_view"]()
        graph_key = None

    if graph_key is not None:
        target = _first_node(state, graph_key)
        _select(monkeypatch, [target.id])
    else:
        _select(monkeypatch, [])

    for _ in range(30):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        after_frame = _camera(state)
        tags["viewport_command"]("fit")
        tags["render_view"]()
        after_fit = _camera(state)
        tags["viewport_command"]("home")
        tags["render_view"]()
        after_home = _camera(state)

    # Every command is absolute, so a second lap reproduces the same three cameras.
    for _ in range(2):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert _camera(state) == pytest.approx(after_frame, abs=1e-9)
        tags["viewport_command"]("fit")
        tags["render_view"]()
        assert _camera(state) == pytest.approx(after_fit, abs=1e-9)
        tags["viewport_command"]("home")
        tags["render_view"]()
        assert _camera(state) == pytest.approx(after_home, abs=1e-9)
    assert after_home == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)


# ---------------------------------------------------------------------------
# 5. A window resize is picked up and F still centres the selection
# ---------------------------------------------------------------------------
def test_frame_selected_centres_the_selection_after_a_window_resize(ui, monkeypatch) -> None:
    state, tags = ui
    _go_to_l1(state, tags)
    target = _first_node(state, BLOCK)
    _select(monkeypatch, [target.id])

    tags["viewport_command"]("frame")
    small_view = tuple(tags["zoom_state"]["view_size"])

    # Fullscreen: the client grows, the instrument column stays ~470 px, the canvas
    # container reports the new area (this is what the resize handler re-measures).
    new_w, new_h = 1600, 980
    right_w = 470.0
    canvas_w = new_w - right_w - 12.0
    canvas_h = new_h - 96.0 - 12.0
    real_rect = app_module.dpg.get_item_rect_size

    def fake_rect(tag, *args, **kwargs):
        if str(tag) == "right_panel":
            return (right_w, float(new_h))
        if str(tag) == "canvas_container":
            return (canvas_w, canvas_h)
        return real_rect(tag, *args, **kwargs)

    monkeypatch.setattr(app_module.dpg, "get_viewport_client_width", lambda: new_w)
    monkeypatch.setattr(app_module.dpg, "get_viewport_client_height", lambda: new_h)
    monkeypatch.setattr(app_module.dpg, "get_item_rect_size", fake_rect)

    tags["viewport_command"]("frame")
    large_view = tuple(tags["zoom_state"]["view_size"])
    assert large_view[0] > small_view[0] + 200.0, (small_view, large_view)

    _assert_centred(state, BLOCK, [target.id], large_view)

    # And it is still idempotent at the new window size.
    assert _camera(state) == _camera(state)
    first = _camera(state)
    for _ in range(5):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert _camera(state) == pytest.approx(first, abs=1e-9)
    _assert_centred(state, BLOCK, [target.id], large_view)


# ---------------------------------------------------------------------------
# 5b. Entering fullscreen re-measures the brand bar / headers but keeps the camera
# ---------------------------------------------------------------------------
def test_window_resize_refreshes_headers_without_touching_camera_or_graph(ui, monkeypatch) -> None:
    state, tags = ui
    tags["refresh_all"]()
    tags["render_view"]()
    camera_before = _camera(state)
    positions_before = _node_positions(state)

    real_rect = app_module.dpg.get_item_rect_size

    def fake_rect(tag, *args, **kwargs):
        if str(tag) == "left_panel":
            return (1500.0, 940.0)
        if str(tag) == "right_panel":
            return (470.0, 940.0)
        return real_rect(tag, *args, **kwargs)

    monkeypatch.setattr(app_module.dpg, "get_item_rect_size", fake_rect)

    brand_before = list(dpg.get_item_children("brand_bar_slot", 1) or [])
    assert app_module.handle_viewport_resize(
        tags["zoom_state"], tags["refresh_right_headers"], 1680, 1000
    ) is True
    brand_after = list(dpg.get_item_children("brand_bar_slot", 1) or [])
    # The brand bar was rebuilt (new item ids) and stretched to the new panel width.
    assert brand_after and brand_after != brand_before
    assert float(dpg.get_item_configuration(brand_after[-1])["width"]) >= 1400.0

    # A resize must never move the camera or the nodes; it only re-measures.
    assert _camera(state) == camera_before
    assert _node_positions(state) == positions_before
    assert tags["zoom_state"]["dirty"] is True
    assert tags["zoom_state"]["view_size"][0] > 1000.0
    assert tags["zoom_state"]["view_size"][1] > 800.0

    # Not-ready sizes are ignored (no bogus re-layout on the first frame).
    assert app_module.handle_viewport_resize(tags["zoom_state"], tags["refresh_right_headers"], 10, 10) is False


# ---------------------------------------------------------------------------
# 6. Camera operations never mutate graph space
# ---------------------------------------------------------------------------
def test_viewport_operations_never_mutate_graph_space(ui, monkeypatch) -> None:
    state, tags = ui
    positions_before = _node_positions(state)
    params_before = state.inf_full.ledger.total_params
    assert params_before > 0

    _select_l0_layer(state, tags, layer=3)
    for _ in range(5):
        for command in ("frame", "fit", "home"):
            tags["viewport_command"](command)
            tags["render_view"]()
        state.set_viewport(Viewport(1.7, -250.0, 133.0))
        tags["apply_zoom"](state.graph_zoom * 1.1, (300.0, 200.0))
        tags["pan_by"](44.0, -19.0)
        tags["render_view"]()

    _go_to_l1(state, tags)
    target = _first_node(state, BLOCK)
    _select(monkeypatch, [target.id])
    for _ in range(5):
        for command in ("frame", "fit", "home"):
            tags["viewport_command"](command)
            tags["render_view"]()
        tags["viewport_command"]("frame")
        tags["render_view"]()

    assert _node_positions(state) == positions_before
    assert state.inf_full.ledger.total_params == params_before
    # Recomputing from the untouched blueprint yields the same ledger.
    state.recompute()
    assert state.inf_full.ledger.total_params == params_before


# ---------------------------------------------------------------------------
# 7. L3 shares the very same camera behaviour
# ---------------------------------------------------------------------------
def test_l3_node_editor_camera_is_absolute_and_idempotent(ui, monkeypatch) -> None:
    state, tags = ui
    _go_to_l3(state, tags)
    target = _first_node(state, state.active_graph)
    _select(monkeypatch, [target.id])
    positions_before = _node_positions(state)
    params_before = state.inf_full.ledger.total_params

    tags["viewport_command"]("frame")
    first = _camera(state)
    _assert_centred(state, state.active_graph, [target.id], tags["zoom_state"]["view_size"])
    for _ in range(REPEAT):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert _camera(state) == first

    # Fit All is absolute too, and independent of the camera we start from.
    tags["viewport_command"]("fit")
    fit_camera = _camera(state)
    state.set_viewport(Viewport(0.3, 800.0, -400.0))
    tags["viewport_command"]("fit")
    assert _camera(state) == pytest.approx(fit_camera, abs=1e-9)

    assert _node_positions(state) == positions_before
    assert state.inf_full.ledger.total_params == params_before


# ---------------------------------------------------------------------------
# 8. The camera helper is total: no NaN pan for empty / broken input
# ---------------------------------------------------------------------------
def test_camera_for_bounds_is_tolerant_of_empty_and_broken_input() -> None:
    neutral = Viewport()
    assert camera_for_bounds(None, 880.0, 620.0) == neutral
    assert camera_for_bounds(Bounds(0.0, 0.0, 0.0, 0.0), 0.0, 0.0) == neutral
    assert camera_for_bounds(Bounds(0.0, 0.0, 10.0, 10.0), float("nan"), 620.0) == neutral
    assert camera_for_bounds(Bounds(0.0, 0.0, 10.0, 10.0), 880.0, float("inf")) == neutral

    broken = camera_for_bounds(
        Bounds(float("nan"), 0.0, 10.0, 10.0),
        880.0,
        620.0,
    )
    assert broken == neutral

    # A zero-size selection (one collapsed node) is framed, never NaN.
    point = camera_for_bounds(Bounds(120.0, 80.0, 120.0, 80.0), 880.0, 620.0)
    assert point.zoom > 0.0
    assert all(map(math_is_finite, (point.zoom, point.pan_x, point.pan_y)))
    placement = CanvasPlacement(point, Bounds(120.0, 80.0, 120.0, 80.0))
    sx, sy = placement.place((120.0, 80.0))
    assert sx == pytest.approx(440.0, abs=1e-6)
    assert sy == pytest.approx(310.0, abs=1e-6)

    # Enormous bounds hit the lower camera clamp instead of collapsing to zero.
    huge = camera_for_bounds(Bounds(-50_000.0, -50_000.0, 50_000.0, 50_000.0), 880.0, 620.0)
    assert huge.zoom == pytest.approx(CAMERA_MIN_ZOOM)

    # A tiny drawing is capped by the upper camera clamp.
    tiny = camera_for_bounds(Bounds(0.0, 0.0, 1.0, 1.0), 880.0, 620.0)
    assert tiny.zoom == pytest.approx(CAMERA_MAX_ZOOM)


def math_is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


# ---------------------------------------------------------------------------
# 9. The debug channel prints the fields the user was asked to capture
# ---------------------------------------------------------------------------
def test_viewport_debug_flag_logs_bounds_and_cameras(ui, monkeypatch, caplog) -> None:
    state, tags = ui
    monkeypatch.setenv(app_module.VIEWPORT_DEBUG_ENV, "1")
    caplog.set_level(logging.DEBUG, logger="weasellm")
    tags["refresh_all"]()
    tags["viewport_command"]("fit")

    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "graph_bounds=" in text
    assert "selected_bounds=" in text
    assert "viewport_size=" in text
    assert "zoom_before=" in text and "zoom_after=" in text
    assert "pan_before=" in text and "pan_after=" in text

    record = app_module.viewport_debug_record(
        "frame",
        graph_bounds=Bounds(0.0, 0.0, 400.0, 200.0),
        selected_bounds=Bounds(10.0, 10.0, 60.0, 40.0),
        view_size=(880.0, 620.0),
        before=Viewport(1.0, 0.0, 0.0),
        after=Viewport(1.5, 12.0, -8.0),
    )
    assert record["graph_bounds"] == (0.0, 0.0, 400.0, 200.0)
    assert record["selected_bounds"] == (10.0, 10.0, 60.0, 40.0)
    assert record["viewport_size"] == (880.0, 620.0)
    assert record["zoom_before"] == 1.0 and record["zoom_after"] == 1.5
    assert record["pan_before"] == (0.0, 0.0) and record["pan_after"] == (12.0, -8.0)


# ---------------------------------------------------------------------------
# 10. The L0 overview opens fitted + centred, once, without a shrink loop
# ---------------------------------------------------------------------------
def test_l0_overview_default_camera_is_centred_and_stable(ui) -> None:
    state, tags = ui
    tags["refresh_all"]()
    tags["render_view"]()

    # P1: the first paint is already fitted (not left at 100% hugging the left edge).
    assert state.graph_zoom >= CAMERA_MIN_ZOOM
    default_camera = _camera(state)

    bounds = diagram.diagram_design_bounds(state, *diagram.diagram_parent_size())
    expected = camera_for_bounds(bounds, *tags["zoom_state"]["view_size"], max_zoom=CAMERA_MAX_ZOOM)
    assert default_camera == pytest.approx((expected.zoom, expected.pan_x, expected.pan_y), abs=1e-9)

    # Re-entering the level does not re-fit (no camera creep on every refresh) …
    for _ in range(3):
        tags["refresh_all"]()
        tags["render_view"]()
        assert _camera(state) == pytest.approx(default_camera, abs=1e-9)

    # … but a preset load / returning to L0 is a fresh absolute fit.
    state.load_preset("llama")
    tags["refresh_all"]()
    tags["render_view"]()
    assert _camera(state) == pytest.approx(default_camera, abs=1e-9)


# ---------------------------------------------------------------------------
# 11. L0 F/A are absolute cameras again; L2 stays the constant 1:1 camera
# ---------------------------------------------------------------------------
def test_drawlist_levels_apply_absolute_cameras(ui) -> None:
    state, tags = ui
    tags["refresh_all"]()
    tags["render_view"]()
    fit_camera = _camera(state)

    # L0 overview: wheel-zoom to a deliberate level, then A restores the absolute fit.
    state.set_viewport(Viewport(1.6, 0.0, 0.0))
    tags["render_view"]()
    for _ in range(5):
        tags["viewport_command"]("fit")
        tags["render_view"]()
        assert _camera(state) == fit_camera

    # F with no diagram selection falls back to the same Fit All camera.
    state.diagram_selected = None
    state.set_viewport(Viewport(1.9, 0.0, 0.0))
    tags["render_view"]()
    tags["viewport_command"]("frame")
    tags["render_view"]()
    assert _camera(state) == fit_camera

    # L2 module view: the diagram is drawn 1:1, so the absolute camera is 100% and
    # never accumulates either.
    state.dive_into("L1", BLOCK)
    state.dive_into("L2", "attn")
    tags["refresh_all"]()
    assert tags["view_kind"]() == "module"
    for _ in range(20):
        tags["viewport_command"]("frame")
        tags["viewport_command"]("fit")
        assert _camera(state) == (1.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 12. The interactive floors: the diagram may wheel-zoom down to the 10% absolute
#     floor, the node editor keeps its own 35% floor.
# ---------------------------------------------------------------------------
def test_diagram_wheel_zoom_never_goes_below_the_floor(ui) -> None:
    state, tags = ui
    assert tags["view_kind"]() == "diagram"
    assert state.graph_zoom >= DIAGRAM_MIN_ZOOM
    assert DIAGRAM_MIN_ZOOM == MIN_ZOOM

    # 200 wheel-out events (the real UI path: _on_mouse_wheel -> _apply_zoom).
    for _ in range(200):
        tags["apply_zoom"](state.graph_zoom / 1.1, (300.0, 200.0))
    assert state.graph_zoom == pytest.approx(DIAGRAM_MIN_ZOOM, abs=1e-12)
    assert state.graph_zoom < 0.35  # genuinely zooms out past the old 35% floor

    # A deliberately tiny request is clamped to the same hard floor, not accepted.
    tags["apply_zoom"](0.05, (300.0, 200.0))
    assert state.graph_zoom == pytest.approx(DIAGRAM_MIN_ZOOM, abs=1e-12)
    assert state.graph_zoom >= DIAGRAM_MIN_ZOOM

    # The node editor keeps a saner (higher) interactive floor.
    state.dive_into("L1", BLOCK)
    tags["refresh_all"]()
    assert tags["view_kind"]() == "graph"
    for _ in range(200):
        tags["apply_zoom"](state.graph_zoom / 1.1, (300.0, 200.0))
    assert state.graph_zoom == pytest.approx(NODE_EDITOR_MIN_ZOOM, abs=1e-12)
    assert DIAGRAM_MIN_ZOOM < NODE_EDITOR_MIN_ZOOM


# ---------------------------------------------------------------------------
# 13. (d) Camera commands / wheel zooms never move the blueprint
# ---------------------------------------------------------------------------
def test_l0_fit_frame_and_wheel_zoom_never_mutate_graph_space(ui) -> None:
    state, tags = ui
    positions_before = _node_positions(state)
    params_before = state.inf_full.ledger.total_params

    for _ in range(60):
        tags["apply_zoom"](state.graph_zoom / 1.1, (300.0, 200.0))
    assert _camera(state)[0] == pytest.approx(DIAGRAM_MIN_ZOOM, abs=1e-12)
    tags["viewport_command"]("fit")
    tags["render_view"]()

    _select_l0_layer(state, tags, layer=2)
    for _ in range(20):
        tags["viewport_command"]("frame")
        tags["render_view"]()
    tags["viewport_command"]("fit")
    tags["render_view"]()

    assert _node_positions(state) == positions_before
    assert state.inf_full.ledger.total_params == params_before
    state.recompute()
    assert state.inf_full.ledger.total_params == params_before


# ---------------------------------------------------------------------------
# 14. The viewport bug: F in L0 Graph Edit must not resize the whole workspace
# ---------------------------------------------------------------------------
def _enter_l0_graph_edit(state: AppState, tags: dict) -> None:
    """Switch the real studio UI into L0 编图模式 / Graph Edit (root graph)."""
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    tags["render_view"]()
    assert tags["view_kind"]() == "graph"


def _layout_snapshot() -> dict[str, dict[str, object]]:
    """Recorded geometry of every workspace container the camera must never touch."""
    snapshot: dict[str, dict[str, object]] = {}
    for tag in WORKSPACE_TAGS:
        if not dpg.does_item_exist(tag):
            continue
        try:
            rect = tuple(float(value) for value in dpg.get_item_rect_size(tag))
        except Exception:  # noqa: BLE001 - container torn down / not laid out
            rect = None
        config = dpg.get_item_configuration(tag)
        snapshot[tag] = {
            "rect": rect,
            "width": config.get("width"),
            "height": config.get("height"),
        }
    return snapshot


def _assert_workspace_unchanged(before: dict, after: dict) -> None:
    assert after.keys() == before.keys()
    for tag, expected in before.items():
        assert after[tag] == expected, f"{tag} changed: {expected!r} -> {after[tag]!r}"


def _assert_canvas_still_fills_its_slot() -> None:
    """The node editor canvas keeps "fill the panel" sizes (never a zoomed pixel size)."""
    for tag in ("canvas_container", "l3_editor_wrap"):
        if not dpg.does_item_exist(tag):
            continue
        config = dpg.get_item_configuration(tag)
        assert config.get("width") in (-1, 0), (tag, config.get("width"))
        assert config.get("height") in (-1, 0), (tag, config.get("height"))


def test_l0_graph_edit_frame_selected_50x_never_resizes_the_workspace(ui, monkeypatch) -> None:
    """The reported repro: L0 编图模式, a selected node, ``F`` pressed 50 times.

    The entire left workspace used to shrink: the brand bar / breadcrumb scrolled out
    and the drawing collapsed, because the zoom was written into the *container* size
    instead of only into the canvas transform.  After the fix the containers are
    bit-identical and the camera is bit-identical on every press.
    """
    state, tags = ui
    _enter_l0_graph_edit(state, tags)
    target = _first_node(state, "root")
    _select(monkeypatch, [target.id])

    before = _layout_snapshot()
    _assert_canvas_still_fills_its_slot()
    # The brand bar (logo) is built and stays built.
    assert dpg.get_item_children("brand_bar_slot", 1)
    assert dpg.get_item_children("graph_tabs_bar", 1)

    tags["viewport_command"]("frame")
    first = _camera(state)
    assert NODE_EDITOR_MIN_ZOOM <= first[0] <= CAMERA_MAX_ZOOM

    for _ in range(50):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert _camera(state) == first  # absolute camera: bit-identical, no creep
        _assert_workspace_unchanged(before, _layout_snapshot())
        _assert_canvas_still_fills_its_slot()
        assert dpg.get_item_children("brand_bar_slot", 1)
        assert dpg.get_item_children("graph_tabs_bar", 1)

    _assert_workspace_unchanged(before, _layout_snapshot())
    # The framed node is the graph-space rectangle of the selection, centred once.
    bounds = get_canvas_selection_bounds(state.blueprint, "root", [target.id])
    assert bounds is not None
    placement = CanvasPlacement(state.viewport(), bounds, padding=56.0)
    view_w, view_h = tags["zoom_state"]["view_size"]
    sx, sy = placement.place((bounds.cx, bounds.cy))
    assert sx == pytest.approx(float(view_w) / 2.0, abs=1e-6)
    assert sy == pytest.approx(float(view_h) / 2.0, abs=1e-6)


def test_l0_graph_edit_home_restores_after_50x_frame_even_from_the_broken_state(ui, monkeypatch) -> None:
    """``Home`` (Reset View) always restores 100% + pan 0 and a full-size workspace.

    The bug was irreversible: the canvas container kept the huge pixel size it had
    been given by the camera and ``Home`` could not shrink it back.  The test first
    reproduces that poisoned state explicitly, then presses ``Home``.
    """
    state, tags = ui
    _enter_l0_graph_edit(state, tags)
    before = _layout_snapshot()
    target = _first_node(state, "root")
    _select(monkeypatch, [target.id])

    for _ in range(50):
        tags["viewport_command"]("frame")
        tags["render_view"]()
    framed = _camera(state)
    assert framed != (1.0, 0.0, 0.0)

    # Re-create the old bug's leftover state: a zoom-scaled container plus a pan that
    # pushed the whole drawing off-screen.
    dpg.configure_item("canvas_container", width=3238, height=661)
    state.set_viewport(Viewport(1.0, 784.0, -37.0))

    tags["viewport_command"]("home")
    # Home repairs the container before the next re-render, so the workspace is fully
    # visible immediately (this is what the old build could never do again).
    _assert_canvas_still_fills_its_slot()
    tags["render_view"]()
    assert _camera(state) == (1.0, 0.0, 0.0)
    _assert_canvas_still_fills_its_slot()
    _assert_workspace_unchanged(before, _layout_snapshot())


@pytest.mark.parametrize("level", ["l1", "l3"])
def test_frame_selected_50x_never_resizes_the_workspace_in_the_node_editor(ui, monkeypatch, level: str) -> None:
    state, tags = ui
    if level == "l1":
        _go_to_l1(state, tags)
        graph_key = BLOCK
    else:
        _go_to_l3(state, tags)
        graph_key = state.active_graph
    target = _first_node(state, graph_key)
    _select(monkeypatch, [target.id])

    before = _layout_snapshot()
    _assert_canvas_still_fills_its_slot()
    tags["viewport_command"]("frame")
    first = _camera(state)
    assert NODE_EDITOR_MIN_ZOOM <= first[0] <= CAMERA_MAX_ZOOM

    for _ in range(50):
        tags["viewport_command"]("frame")
        tags["render_view"]()
        assert _camera(state) == first
        _assert_workspace_unchanged(before, _layout_snapshot())
        _assert_canvas_still_fills_its_slot()

    tags["viewport_command"]("home")
    tags["render_view"]()
    assert _camera(state) == (1.0, 0.0, 0.0)
    _assert_workspace_unchanged(before, _layout_snapshot())


def test_no_code_path_sets_a_container_size_from_a_zoom_scaled_value(ui, monkeypatch) -> None:
    """(d) Record ``dpg.configure_item`` while the zoom changes: sizes must be constant.

    Only the *canvas transform* may depend on the zoom: no ``width``/``height``
    keyword passed to a widget may change when the zoom changes.
    """
    state, tags = ui
    _enter_l0_graph_edit(state, tags)
    target = _first_node(state, "root")
    _select(monkeypatch, [target.id])

    real_configure = app_module.dpg.configure_item
    recorded: list[tuple[str, dict[str, object]]] = []

    def spy(tag, **kwargs):
        sized = {key: kwargs[key] for key in ("width", "height") if key in kwargs}
        if sized:
            recorded.append((str(tag), sized))
        return real_configure(tag, **kwargs)

    monkeypatch.setattr(app_module.dpg, "configure_item", spy)

    state.set_viewport(Viewport(1.0, 0.0, 0.0))
    recorded.clear()
    tags["render_view"]()
    at_100_percent = list(recorded)

    state.set_viewport(Viewport(3.4, -260.0, 40.0))
    recorded.clear()
    tags["render_view"]()
    at_340_percent = list(recorded)

    # Every container write is independent of the zoom …
    assert at_100_percent == at_340_percent, (at_100_percent, at_340_percent)
    # … the canvas is exercised (and keeps the "fill the slot" constant) …
    assert any(tag == "canvas_container" for tag, _sized in at_100_percent)
    for tag, sized in at_100_percent:
        for key, value in sized.items():
            assert value in (-1, 0), f"{tag}.{key} = {value!r} is not a layout constant"


def test_node_editor_pan_and_zoom_can_never_lose_the_graph(ui) -> None:
    """Zoom is clamped to [0.35, 4.0] and pan always keeps a sliver of the graph visible."""
    state, tags = ui
    _enter_l0_graph_edit(state, tags)
    view_w, view_h = tags["zoom_state"]["view_size"]
    bounds = get_canvas_content_bounds(state.blueprint, "root")
    assert bounds is not None

    for dx, dy in ((100000.0, 100000.0), (-100000.0, -100000.0), (0.0, 100000.0), (-100000.0, 0.0)):
        tags["pan_by"](dx, dy)
        placement = CanvasPlacement(state.viewport(), bounds)
        x0, y0 = placement.place((bounds.min_x, bounds.min_y))
        x1, y1 = placement.place((bounds.max_x, bounds.max_y))
        assert x1 >= PAN_KEEP_VISIBLE - 1e-6, (dx, dy, x0, x1)
        assert x0 <= float(view_w) - PAN_KEEP_VISIBLE + 1e-6, (dx, dy, x0, x1)
        assert y1 >= PAN_KEEP_VISIBLE - 1e-6, (dx, dy, y0, y1)
        assert y0 <= float(view_h) - PAN_KEEP_VISIBLE + 1e-6, (dx, dy, y0, y1)

    # The wheel floor/ceiling is the node-editor range, never the collapsed sliver.
    for _ in range(40):
        tags["apply_zoom"](0.1, (view_w / 2.0, view_h / 2.0))
    assert state.graph_zoom == pytest.approx(NODE_EDITOR_MIN_ZOOM, abs=1e-12)
    for _ in range(40):
        tags["apply_zoom"](99.0, (view_w / 2.0, view_h / 2.0))
    assert state.graph_zoom == pytest.approx(NODE_EDITOR_MAX_ZOOM, abs=1e-12)


def test_resize_settle_never_runs_during_a_camera_install(ui) -> None:
    """The resize settle loop stands down while an absolute camera is installed."""
    state, tags = ui
    zoom_state = tags["zoom_state"]

    zoom_state["camera_installing"] = 1
    try:
        assert app_module.handle_viewport_resize(zoom_state, None, 1680, 1000) is False
    finally:
        zoom_state["camera_installing"] = 0

    # A genuine resize is picked up exactly once; an identical re-measure is a no-op
    # (that is what used to re-feed a shrunken size into the next camera command).
    assert app_module.handle_viewport_resize(zoom_state, None, 1680, 1000) is True
    assert app_module.handle_viewport_resize(zoom_state, None, 1680, 1000) is False
    assert zoom_state["view_size"] == zoom_state["last_stable_view_size"]

    # Installing a camera leaves the guard clean and records the settle skip.
    _enter_l0_graph_edit(state, tags)
    tags["viewport_command"]("fit")
    assert zoom_state["camera_installing"] == 0
    assert zoom_state["camera_epoch"] >= 1
    assert zoom_state["camera_settle_skip"] >= 1
    assert zoom_state["camera_view_size"] == pytest.approx(tuple(zoom_state["view_size"]))

