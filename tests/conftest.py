"""Shared pytest configuration for the WeaselLM suite.

The suite exercises the DearPyGui studio head-lessly.  DearPyGui needs a GL/X context even
for ``create_context()``, so on Linux CI the tests run under Xvfb (see
``.github/workflows/ci.yml``); on a machine without a display the GUI tests skip with a
clear reason instead of aborting the process.
"""

from __future__ import annotations

import os
import sys

import pytest


def _gui_available() -> tuple[bool, str]:
    try:
        import dearpygui.dearpygui as dpg
    except Exception as exc:  # noqa: BLE001 - dependency not installed
        return False, f"dearpygui unavailable: {exc}"
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return False, "no DISPLAY (run the suite under xvfb-run)"
    try:
        dpg.create_context()
        dpg.destroy_context()
    except Exception as exc:  # noqa: BLE001 - no GL context
        return False, f"dearpygui cannot create a context: {exc}"
    return True, ""


GUI_OK, GUI_SKIP_REASON = _gui_available()


@pytest.fixture(scope="session")
def gui_available() -> bool:
    """True when a DearPyGui context can be created in this environment."""
    return GUI_OK


def pytest_collection_modifyitems(config, items):
    """Skip GUI tests with an explicit reason when no GL/X context is available."""
    if GUI_OK:
        return
    skip = pytest.mark.skip(reason=f"GUI test skipped: {GUI_SKIP_REASON}")
    for item in items:
        if "dpg" in getattr(item, "fixturenames", ()) or "ui" in getattr(item, "fixturenames", ()):
            item.add_marker(skip)


# Real-viewport tests create and destroy DearPyGui viewports.  On some headless drivers
# that segfaults inside the GL driver (the process dies with SIGSEGV, so pytest cannot
# even report it).  CI keeps them on by default; setting WEASELLM_SKIP_VIEWPORT_TESTS=1
# gives a deterministic run on a machine whose GL stack cannot survive it.
import os as _os_env


def pytest_collection_modifyitems(config, items):  # noqa: F811 - intentional second hook
    """Skip real-viewport tests when the environment asks for it."""
    if _os_env.getenv("WEASELLM_SKIP_VIEWPORT_TESTS") not in {"1", "true", "yes"}:
        return
    skip = pytest.mark.skip(reason="WEASELLM_SKIP_VIEWPORT_TESTS=1 (no real viewport here)")
    for item in items:
        fixtures = set(getattr(item, "fixturenames", ()))
        if fixtures & {"viewport_dpg", "gui_viewport"}:
            item.add_marker(skip)
