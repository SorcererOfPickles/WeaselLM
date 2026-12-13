"""Headless smoke test for DearPyGui UI construction (never imports torch)."""

from __future__ import annotations

import os
import subprocess
import sys

import dearpygui.dearpygui as dpg

from weasellm.ui import app as app_module
from weasellm.ui import file_browser as file_browser_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState


def test_ui_builds_without_torch() -> None:
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        assert "main_window" in tags
    finally:
        dpg.destroy_context()

    # Verify in a fresh subprocess that importing/building UI never imports torch
    code = (
        "import sys, dearpygui.dearpygui as dpg; "
        "from weasellm.ui.app import build_ui; from weasellm.ui.state import AppState; "
        "dpg.create_context(); build_ui(AppState()); dpg.destroy_context(); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=os.environ.copy(), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def _key_handlers() -> list:
    return [
        item
        for item in dpg.get_all_items()
        if dpg.get_item_type(item) == "mvAppItemType::mvKeyPressHandler"
    ]


def test_every_registered_key_handler_resolves(tmp_path, monkeypatch) -> None:
    """Regression: removed hotkey helpers left lambdas that raised ``NameError``.

    Firing every handler exactly as DearPyGui's callback dispatcher would is what
    turns a dangling name reference into a failing test instead of a studio crash.
    """
    monkeypatch.setenv(file_browser_module.STATE_ENV, str(tmp_path / "file_browser.json"))
    dpg.create_context()
    try:
        build_ui(AppState())
        handlers = _key_handlers()
        assert handlers, "the studio must register its keyboard shortcuts"
        for item in handlers:
            callback = dpg.get_item_configuration(item)["callback"]
            assert callback is not None, f"key handler {item} has no callback"
            # No modifiers held: every handler must resolve and simply no-op.
            dpg.run_callbacks([(callback, item, None, None)])
    finally:
        dpg.destroy_context()


def test_ctrl_s_saves_in_place_or_opens_the_browser(tmp_path, monkeypatch) -> None:
    """Ctrl+S: save when a project exists, otherwise open the save browser."""
    monkeypatch.setenv(file_browser_module.STATE_ENV, str(tmp_path / "file_browser.json"))
    keys_down: set[int] = set()
    monkeypatch.setattr(app_module.dpg, "is_key_down", lambda key: key in keys_down)

    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        save_handlers = [
            item
            for item in _key_handlers()
            if dpg.get_item_configuration(item)["key"] == dpg.mvKey_S
        ]
        assert len(save_handlers) == 2, "Ctrl+S and Ctrl+Shift+S both bind to S"
        save, save_as = save_handlers

        # 1. Ctrl+S on a fresh project opens the shared save browser.
        keys_down = {dpg.mvKey_LControl}
        dpg.run_callbacks([(dpg.get_item_configuration(save)["callback"], save, None, None)])
        dialog = tags["file_browser"]()
        assert dialog is not None and dialog.is_open
        assert dialog.mode == "save"
        assert state.project_path is None
        dialog.close()

        # 2. Ctrl+Shift+S opens it too (save-as), Ctrl+S does not.
        keys_down = {dpg.mvKey_LControl, dpg.mvKey_LShift}
        dpg.run_callbacks([(dpg.get_item_configuration(save)["callback"], save, None, None)])
        assert not dialog.is_open, "Ctrl+Shift+S must not trigger the plain save"
        dpg.run_callbacks([(dpg.get_item_configuration(save_as)["callback"], save_as, None, None)])
        dialog = tags["file_browser"]()
        assert dialog is not None and dialog.is_open and dialog.mode == "save"
        dialog.close()

        # 3. With a project path, Ctrl+S saves in place and opens no dialog.
        target = tmp_path / "saved.loom"
        state.project_path = target
        keys_down = {dpg.mvKey_LControl}
        dpg.run_callbacks([(dpg.get_item_configuration(save)["callback"], save, None, None)])
        assert target.is_file(), "Ctrl+S with a project path must write the file"
        assert tags["file_browser"]() is not None and not tags["file_browser"]().is_open
    finally:
        dpg.destroy_context()
