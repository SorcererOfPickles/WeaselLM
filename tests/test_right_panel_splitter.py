"""Right-panel section splitter regressions.

The Wind Tunnel section is created with ``height=-1`` (stretch to fill the rest of
the right panel).  Dragging the splitter *above* it used to feed that ``-1``
sentinel into the resize math as if it were a real height: the ledger collapsed to
141 px, the Wind Tunnel to 90 px, and the rest of the panel became an empty black
area.  These tests pin both the pure drag math and the live DPG press/drag path.
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui.app import (
    DEFAULT_SECTION_HEIGHTS,
    MIN_SECTION_HEIGHT,
    build_ui,
    compute_split_drag,
)
from weasellm.ui.state import AppState


@pytest.fixture()
def ui():
    """Real headless studio (no viewport): only widget configuration is inspected."""
    dpg.create_context()
    try:
        state = AppState()
        state.recompute()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


def _install_pointer(monkeypatch, splitter: str, sizes: dict[str, float] | None) -> None:
    """Pretend the cursor is hovering ``splitter`` and sections have ``sizes``."""
    monkeypatch.setattr(
        dpg,
        "is_item_hovered",
        lambda tag: str(tag) == splitter,
    )
    monkeypatch.setattr(dpg, "get_mouse_pos", lambda local=False: [1000.0, 500.0])
    if sizes is None:
        def _no_layout(_tag):
            raise RuntimeError("not laid out")

        monkeypatch.setattr(dpg, "get_item_rect_size", _no_layout)
    else:
        monkeypatch.setattr(
            dpg,
            "get_item_rect_size",
            lambda tag: [420.0, float(sizes.get(str(tag), 0.0))],
        )


def _press(tags, monkeypatch, idx: int) -> None:
    _install_pointer(monkeypatch, f"splitter_{idx}", _SIZES)
    tags["on_mouse_click"](None, 0)


# Heights as measured in the live 1680x1000 layout: inspector 196, ledger 232 and
# the stretch Wind Tunnel section taking the remaining 459 px.
_SIZES = {
    "inspector_section": 196.0,
    "ledger_section": 232.0,
    "plot_section": 459.0,
}


# ---------------------------------------------------------------------------
# pure drag math
# ---------------------------------------------------------------------------
def test_stretch_lower_never_treats_minus_one_as_actual_height():
    new_upper, new_lower = compute_split_drag(232.0, 459.0, 80.0, lower_stretches=True)
    assert new_upper == pytest.approx(312.0)
    assert new_lower is None  # caller keeps the stretch section at -1
    # The old bug collapsed both sections to 141 / 90.
    assert new_upper != pytest.approx(141.0)


def test_stretch_lower_clamps_against_measured_stretch_height():
    # Growing past the room left must leave MIN_SECTION_HEIGHT for the stretch panel.
    new_upper, new_lower = compute_split_drag(232.0, 459.0, 5000.0, lower_stretches=True)
    assert new_upper == pytest.approx(232.0 + 459.0 - MIN_SECTION_HEIGHT)
    assert new_lower is None
    # Shrinking stops at the minimum for the fixed upper section.
    new_upper, new_lower = compute_split_drag(232.0, 459.0, -5000.0, lower_stretches=True)
    assert new_upper == pytest.approx(MIN_SECTION_HEIGHT)
    assert new_lower is None
    # Delta 0 is a no-op.
    assert compute_split_drag(280.0, 300.0, 0.0, lower_stretches=True) == (280.0, None)


def test_fixed_pair_keeps_symmetric_shift_and_minimums():
    new_upper, new_lower = compute_split_drag(196.0, 232.0, 60.0, lower_stretches=False)
    assert new_upper == pytest.approx(256.0)
    assert new_lower == pytest.approx(172.0)
    # The lower section may never drop below the minimum: the upper stops too.
    new_upper, new_lower = compute_split_drag(196.0, 232.0, 5000.0, lower_stretches=False)
    assert new_lower == pytest.approx(MIN_SECTION_HEIGHT)
    assert new_upper == pytest.approx(196.0 + 232.0 - MIN_SECTION_HEIGHT)
    new_upper, new_lower = compute_split_drag(196.0, 232.0, -5000.0, lower_stretches=False)
    assert new_upper == pytest.approx(MIN_SECTION_HEIGHT)
    assert new_lower == pytest.approx(196.0 + 232.0 - MIN_SECTION_HEIGHT)


def test_default_heights_keep_the_wind_tunnel_as_the_only_stretch_section():
    assert DEFAULT_SECTION_HEIGHTS["plot"] == -1
    assert DEFAULT_SECTION_HEIGHTS["inspector"] > 0
    assert DEFAULT_SECTION_HEIGHTS["ledger"] > 0


# ---------------------------------------------------------------------------
# live press -> drag path (real handlers, headless DPG widgets)
# ---------------------------------------------------------------------------
def test_bottom_splitter_press_measures_stretch_height_and_grows_ledger(ui, monkeypatch):
    _state, tags = ui
    heights = tags["section_heights"]
    assert heights["plot"] == -1

    _press(tags, monkeypatch, 1)  # splitter between ledger and Wind Tunnel
    split = tags["zoom_state"]["split"]
    assert split is not None and split[0] == 1
    # The stretch section's *measured* height (459), not the -1 sentinel.
    assert split[1] == pytest.approx(232.0)
    assert split[2] == pytest.approx(459.0)

    tags["on_splitter_drag"](None, (0, 0, 80))  # DPG drag payload: (button, dx, dy)
    assert heights["ledger"] == pytest.approx(312.0)
    assert heights["plot"] == -1, "Wind Tunnel must stay the stretch section"
    assert dpg.get_item_configuration("ledger_section")["height"] == 312
    assert dpg.get_item_configuration("plot_section")["height"] == -1
    # Regression: the old code set ledger=141 and plot=90 and left the panel blank.
    assert dpg.get_item_configuration("plot_section")["height"] != 90


def test_bottom_splitter_clamps_so_wind_tunnel_keeps_a_minimum(ui, monkeypatch):
    _state, tags = ui
    heights = tags["section_heights"]
    _press(tags, monkeypatch, 1)
    tags["on_splitter_drag"](None, (0, 0, 5000))
    assert heights["plot"] == -1
    assert heights["ledger"] == pytest.approx(232.0 + 459.0 - MIN_SECTION_HEIGHT)
    assert dpg.get_item_configuration("plot_section")["height"] == -1

    # Fresh press for the upward clamp (the drag start is captured per press).
    _press(tags, monkeypatch, 1)
    tags["on_splitter_drag"](None, (0, 0, -5000))
    assert heights["plot"] == -1
    assert heights["ledger"] == pytest.approx(MIN_SECTION_HEIGHT)


def test_top_splitter_still_resizes_inspector_and_ledger_and_plot_stays_stretch(ui, monkeypatch):
    _state, tags = ui
    heights = tags["section_heights"]
    _press(tags, monkeypatch, 0)  # splitter between inspector and ledger
    split = tags["zoom_state"]["split"]
    assert split is not None and split[0] == 0
    assert split[1] == pytest.approx(196.0)
    assert split[2] == pytest.approx(232.0)

    tags["on_splitter_drag"](None, (0, 0, 40))
    assert heights["inspector"] == pytest.approx(236.0)
    assert heights["ledger"] == pytest.approx(192.0)
    assert heights["plot"] == -1
    assert dpg.get_item_configuration("plot_section")["height"] == -1


def test_unmeasured_stretch_section_uses_positive_fallback(ui, monkeypatch):
    """Before the first layout frame the stretch height is unmeasured; still safe."""
    _state, tags = ui
    heights = tags["section_heights"]
    _install_pointer(monkeypatch, "splitter_1", None)  # get_item_rect_size raises
    tags["on_mouse_click"](None, 0)
    split = tags["zoom_state"]["split"]
    assert split is not None and split[0] == 1
    assert split[2] > 0, "the -1 sentinel must never reach the drag math"
    tags["on_splitter_drag"](None, (0, 0, 10))
    assert heights["plot"] == -1
    assert heights["ledger"] == pytest.approx(split[1] + 10)
    assert dpg.get_item_configuration("plot_section")["height"] == -1


def test_release_clears_split_state_and_does_not_touch_heights(ui, monkeypatch):
    _state, tags = ui
    heights = tags["section_heights"]
    _press(tags, monkeypatch, 1)
    tags["on_splitter_drag"](None, (0, 0, 30))
    before = dict(heights)
    tags["on_mouse_release"](None, None)
    assert tags["zoom_state"]["split"] is None
    assert heights == before
    assert heights["plot"] == -1
