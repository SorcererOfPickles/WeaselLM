"""Window title encoding: ASCII separator + Unicode (CJK) project names.

The OS title bar previously showed ``WeaselLM 鈁?Photon loop ffn mod.loom`` because
the em dash separator (``—``) was mangled by a legacy-encoding path on Windows.  The
title now uses an ASCII `` - `` separator, while the project-name part stays Unicode so
Chinese file names display as-is.
"""

from __future__ import annotations

import contextlib

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui.app import build_ui, project_window_title
from weasellm.ui.state import AppState


def test_title_string_has_ascii_separator_and_no_replacement_chars(tmp_path) -> None:
    for name in (
        "Photon loop ffn mod.loom",
        "光子 循环.loom",
        "线性注意力-测试.loom",
        "Emoji \U0001f600.loom",
    ):
        title = project_window_title(tmp_path / name)
        assert title == f"WeaselLM - {name}"
        assert "\u2014" not in title, "em dash separator would mojibake on Windows"
        assert "\ufffd" not in title
        # The title must be valid UTF-8 (CJK names survive, no lone surrogates).
        assert title.encode("utf-8").decode("utf-8") == title


def test_title_defaults_to_untitled_and_cleans_control_characters(tmp_path) -> None:
    assert project_window_title(None) == "WeaselLM - untitled"
    title = project_window_title(tmp_path / ("bad\nname\t.loom"))
    assert "\n" not in title and "\t" not in title
    assert title.startswith("WeaselLM - bad")


@pytest.fixture()
def gui_viewport(gui_available):
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    dpg.create_context()
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(title="WeaselLM - title encoding regression", width=900, height=600)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            dpg.destroy_context()
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui viewport: {exc}")
    try:
        yield state, tags
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


@pytest.mark.parametrize(
    "name",
    ["Photon loop ffn mod.loom", "光子 循环.loom"],
)
def test_real_viewport_title_for_ascii_and_chinese_project_names(
    gui_viewport, name, tmp_path
) -> None:
    state, tags = gui_viewport
    state.project_path = tmp_path / name
    tags["set_title_from_project"]()

    title = dpg.get_viewport_title()
    assert title == f"WeaselLM - {name}"
    assert "\ufffd" not in title
    assert "\u2014" not in title
    # The string Python hands to DearPyGui is UTF-8 clean and preserves the CJK name.
    assert title.encode("utf-8").decode("utf-8") == title
