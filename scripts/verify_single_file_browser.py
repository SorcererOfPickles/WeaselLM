#!/usr/bin/env python
"""Headless proof that the studio has exactly one file browser.

The old hand-rolled ``file_panel`` (and its ``file_panel_*`` tags) is gone: Save,
Save As, Open and Export all construct ``weasellm.ui.file_browser.FileBrowserDialog``.
This script builds the real studio with no viewport and drives that dialog through its
public helpers:

1. Save -> navigate to a temp folder -> name it ``测试工程`` -> ``accept()`` and assert
   that the first save wrote the whole project package (``测试工程/测试工程.loom``
   beside ``full_model/`` and ``wind_tunnel/``), that ``state.project_path`` exists
   and ends in ``.loom`` (Unicode path included), and that ``state.export_dir`` points
   at the package folder.
2. Export -> ``accept()`` a temp folder and assert that ``state.export_dir`` points
   there and that the exported bundle was actually written.
3. Grep ``weasellm/ui/app.py`` and assert no ``file_panel`` implementation survives.

Usage:
    python scripts/verify_single_file_browser.py

Exit code is non-zero when any assertion fails.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("WEASELLM_VIEWPORT", "1680x1000")


def main() -> int:
    import dearpygui.dearpygui as dpg

    from weasellm.ui import file_browser
    from weasellm.ui.app import build_ui
    from weasellm.ui.file_browser import FileBrowserDialog
    from weasellm.ui.state import AppState

    scratch = Path(tempfile.mkdtemp(prefix="weasellm_one_browser_"))
    # Keep the remembered-directory JSON out of the real user profile.
    os.environ[file_browser.STATE_ENV] = str(scratch / "file_browser_state.json")

    dpg.create_context()
    try:
        state = AppState()
        state.load_preset("llama")
        tags = build_ui(state)

        # (a) Save -> temp dir -> Chinese file name -> accept ------------------
        # The first save defaults to a *project package*: <name>/<name>.loom beside
        # the fast-export bundle (full_model/ + wind_tunnel/).
        save_dir = scratch / "projects"
        save_dir.mkdir(parents=True)
        assert state.project_path is None
        tags["save_loom"]()
        save_dialog = tags["file_browser"]()
        assert isinstance(save_dialog, FileBrowserDialog), type(save_dialog)
        assert save_dialog.is_open and save_dialog.mode == "save"
        assert save_dialog.package is True, "the first save must default to a project package"
        assert save_dialog.navigate(save_dir) is True
        dpg.set_value(save_dialog.tags["name"], "测试工程")
        save_dialog.accept()
        project = state.project_path
        assert project is not None, "Save did not record state.project_path"
        package_dir = save_dir / "测试工程"
        assert project == (package_dir / "测试工程.loom").resolve(), project
        assert project.is_file(), project
        assert project.suffix == ".loom", project
        assert state.export_dir == package_dir.resolve(), state.export_dir
        for relative in ("full_model/model.py", "wind_tunnel/bench.py"):
            assert (package_dir / relative).is_file(), f"package is missing {relative}"
        assert not save_dialog.is_open, "the Save browser stayed open after accept"
        save_evidence = (
            f"project_path={project} exists={project.is_file()} "
            f"export_dir={state.export_dir} bundle=full_model/model.py+wind_tunnel/bench.py"
        )

        # (b) Export -> temp dir -> accept ------------------------------------
        export_dir = scratch / "exports"
        export_dir.mkdir(parents=True)
        tags["export_to"]()
        export_dialog = tags["file_browser"]()
        assert isinstance(export_dialog, FileBrowserDialog), type(export_dialog)
        assert export_dialog.is_open and export_dialog.mode == "directory"
        assert export_dialog.navigate(export_dir) is True
        export_dialog.accept()
        assert state.export_dir == export_dir.resolve(), state.export_dir
        assert not export_dialog.is_open, "the Export browser stayed open after accept"
        bundle_files = [
            export_dir / "architecture.json",
            export_dir / "full_model" / "model.py",
            export_dir / "wind_tunnel" / "bench.py",
        ]
        for path in bundle_files:
            assert path.is_file(), f"export bundle is missing {path}"
        assert state.last_dry_run_ok is False, "the folder browser must not verify on its own"
        export_evidence = f"export_dir={state.export_dir} files={[p.name for p in bundle_files]}"

        # (c) Only one browser implementation remains -------------------------
        source = (ROOT / "weasellm" / "ui" / "app.py").read_text(encoding="utf-8")
        assert "file_panel" not in source, "app.py still contains the hand-rolled file_panel"
        assert "_open_file_panel" not in source
        assert "FileBrowserDialog(" in source, "app.py does not construct FileBrowserDialog"
        constructor_sites = source.count("FileBrowserDialog(")
        assert constructor_sites == 3, f"expected save/open/export branches, got {constructor_sites}"
        browser_evidence = f"app.py: file_panel=0, FileBrowserDialog constructor sites={constructor_sites}"

        print("PASS (a) Save browser:", save_evidence)
        print("PASS (b) Export browser:", export_evidence)
        print("PASS (c) Single browser:", browser_evidence)
        return 0
    finally:
        # A failed assertion still tears the context down; the traceback is the report.
        with contextlib.suppress(Exception):
            dpg.destroy_context()


if __name__ == "__main__":
    raise SystemExit(main())
