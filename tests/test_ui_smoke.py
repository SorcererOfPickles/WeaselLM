"""Headless smoke test for DearPyGui UI construction (never imports torch)."""

from __future__ import annotations

import os
import subprocess
import sys

import dearpygui.dearpygui as dpg

from archloom.ui.app import build_ui
from archloom.ui.state import AppState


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
        "from archloom.ui.app import build_ui; from archloom.ui.state import AppState; "
        "dpg.create_context(); build_ui(AppState()); dpg.destroy_context(); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=os.environ.copy(), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
