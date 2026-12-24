"""Default drawing layouts of the shipped presets.

The node canvas keeps node widgets at a fixed pixel size while the camera only
scales node *positions*.  A preset whose default positions put 13 nodes in one
3,400-unit row is therefore fitted at ~31% zoom and the fixed-size boxes overlap
(the PHOTON / PHOTON+MoD "messy preset" report).  PHOTON now ships a two-row
snake like Auto Layout "horizontal" gives; YOCO's inserted upper half no longer
sits on top of ``final_norm``.

These tests pin the default coordinates (not only the Auto Layout output) so
loading a preset is tidy without pressing L first.
"""

from __future__ import annotations

import pytest

from weasellm.ui.canvas import get_canvas_content_bounds
from weasellm.ui.state import AppState
from weasellm.ui.viewport import (
    CAMERA_MAX_ZOOM,
    CANVAS_PADDING,
    MIN_ZOOM,
    CanvasPlacement,
    camera_for_bounds,
    node_rects,
)

PRESETS = (
    "llama",
    "looped",
    "moe",
    "yoco",
    "selectively_tied",
    "photon",
    "photon_mod_loop",
)


def _load(preset: str):
    state = AppState()
    state.load_preset(preset)
    assert state.blueprint.graph.nodes, f"{preset} root graph is empty"
    return state.blueprint


def _overlaps(rects: dict[str, tuple[float, float, float, float]]) -> list[tuple[str, str]]:
    bad: list[tuple[str, str]] = []
    ids = list(rects)
    for i in range(len(ids)):
        ax, ay, aw, ah = rects[ids[i]]
        for j in range(i + 1, len(ids)):
            bx, by, bw, bh = rects[ids[j]]
            ox = min(ax + aw, bx + bw) - max(ax, bx)
            oy = min(ay + ah, by + bh) - max(ay, by)
            if ox > 0.01 and oy > 0.01:
                bad.append((ids[i], ids[j]))
    return bad


def _screen_rects(bp, view_w: float, view_h: float):
    """Fit camera + conservative *screen-pixel* node boxes.

    Minimal-detail widgets measured in the real studio are 78-157 px wide and
    76-98 px tall; 160 x 110 x 100 is a safe upper bound for any node type.  These
    sizes do NOT scale with the camera, which is exactly what broke the old
    single-row PHOTON layout.
    """
    bounds = get_canvas_content_bounds(bp, "root")
    assert bounds is not None
    camera = camera_for_bounds(
        bounds.expanded(8.0),
        view_w,
        view_h,
        padding=CANVAS_PADDING + 8.0,
        min_zoom=MIN_ZOOM,
        max_zoom=CAMERA_MAX_ZOOM,
    )
    placement = CanvasPlacement(camera, bounds, padding=CANVAS_PADDING)
    rects: dict[str, tuple[float, float, float, float]] = {}
    for node in bp.graph.nodes:
        x, y = placement.place(node.position)
        w = 160.0 if node.type in ("Repeat", "Loop") else 110.0
        rects[node.id] = (x, y, w, 100.0)
    return camera, rects


# ---------------------------------------------------------------------------
# every preset: default positions must not overlap in graph space
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
def test_default_root_layout_has_no_graph_overlap(preset: str) -> None:
    bp = _load(preset)
    rects = node_rects(bp, "root")
    assert _overlaps({k: (r.x, r.y, r.w, r.h) for k, r in rects.items()}) == []


# ---------------------------------------------------------------------------
# PHOTON / PHOTON+MoD: two-row snake instead of a single 13-node strip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", ("photon", "photon_mod_loop"))
def test_photon_default_layout_is_a_two_row_snake(preset: str) -> None:
    bp = _load(preset)
    pos = {n.id: n.position for n in bp.graph.nodes}
    assert len(pos) == 13

    # Row 1 (encoder arm): left -> right ending at unchunk2.
    top = ["embed", "chunk1", "enc1", "chunk2", "enc2", "unchunk2"]
    # Row 2 (decoder/tail): turns down at lat1_fuse and runs right -> left.
    bottom = ["lat1_fuse", "unchunk1", "unchunk1_norm", "tok_fuse", "local_dec", "final_norm", "lm_head"]
    top_y = max(pos[n][1] for n in top)
    bottom_y = min(pos[n][1] for n in bottom)
    assert bottom_y - top_y >= 240.0, "two rows need a real vertical gap"
    assert [pos[n][0] for n in top] == sorted(pos[n][0] for n in top)
    assert [pos[n][0] for n in bottom] == sorted((pos[n][0] for n in bottom), reverse=True)
    # The rows share no vertical band: every top node sits above every bottom node.
    assert max(pos[n][1] for n in top) < min(pos[n][1] for n in bottom)

    xs = [p[0] for p in pos.values()]
    assert max(xs) - min(xs) <= 2200.0, "the chain must not collapse back into one long strip"


@pytest.mark.parametrize("preset", ("photon", "photon_mod_loop"))
@pytest.mark.parametrize(
    ("view_w", "view_h"),
    [
        (1217.0, 841.0),  # 1680x1000 window, right panel open
        (2000.0, 1200.0),  # wide / maximised window
    ],
)
def test_photon_default_fit_keeps_fixed_size_nodes_apart(
    preset: str, view_w: float, view_h: float
) -> None:
    bp = _load(preset)
    camera, rects = _screen_rects(bp, view_w, view_h)
    # The old one-row layout fitted at ~0.31 and made every node overlap.
    assert camera.zoom >= 0.42, f"fit zoom {camera.zoom:.3f} is too small for fixed-size nodes"
    assert _overlaps(rects) == []


# ---------------------------------------------------------------------------
# YOCO: the inserted upper half must sit between lower_layers and final_norm
# ---------------------------------------------------------------------------
def test_yoco_upper_layers_is_stacked_clear_of_final_norm() -> None:
    bp = _load("yoco")
    pos = {n.id: n.position for n in bp.graph.nodes}
    order = ["embed", "lower_layers", "upper_layers", "final_norm", "lm_head"]
    assert set(order) <= set(pos)
    ys = [pos[n][1] for n in order]
    assert ys == sorted(ys) and len(set(ys)) == len(ys), f"YOCO stack order broken: {ys}"
    rects = node_rects(bp, "root")
    assert _overlaps({k: (r.x, r.y, r.w, r.h) for k, r in rects.items()}) == []
    # Regression: upper_layers at y=330 vs final_norm at y=340 used to collide.
    assert pos["final_norm"][1] - pos["upper_layers"][1] >= 120.0
