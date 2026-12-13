"""Real-viewport geometry check for the in-app file browser.

The pytest suite runs headlessly (no viewport, no frames) and checks the deterministic
layout plan.  This script closes the loop with an actual DearPyGui viewport: it builds
the dialog, resizes it to three sizes, renders frames, and asserts from the *real*
widget rectangles that the fixed bottom bar stays inside the window rectangle.

It also simulates 100/125/150/175/200 % DPI by changing the global font scale and
checks every size at every scale.

Run::

    python scripts/verify_file_browser_layout.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import dearpygui.dearpygui as dpg

# Make the script runnable from a source checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weasellm.ui.file_browser import FileBrowserDialog  # noqa: E402

SIZES = ((760, 520), (1000, 700), (1280, 860))
SCALES = (1.0, 1.25, 1.5, 1.75, 2.0)
FOLDERS = ("alpha", "beta", "中文 文件夹", "with space")


def _viewport_size() -> tuple[int, int]:
    """Honor ``WEASELLM_VIEWPORT=1680x1000`` like the studio does."""
    raw = os.environ.get("WEASELLM_VIEWPORT", "")
    match = raw.lower().replace(" ", "").split("x")
    if len(match) == 2:
        try:
            width, height = int(match[0]), int(match[1])
            if width >= 480 and height >= 360:
                return width, height
        except ValueError:
            pass
    return 1440, 960


VIEWPORT = _viewport_size()


def _state_pos(item) -> list[float]:
    state = dpg.get_item_state(item)
    pos = state.get("pos")
    return [float(pos[0]), float(pos[1])] if pos else [0.0, 0.0]


def _state_size(item) -> list[float]:
    state = dpg.get_item_state(item)
    size = state.get("rect_size")
    return [float(size[0]), float(size[1])] if size else [0.0, 0.0]


def _window_rect() -> tuple[float, float, float, float]:
    pos = _state_pos(window_tag)
    size = _state_size(window_tag)
    return pos[0], pos[1], size[0], size[1]


def _footer_rect() -> tuple[float, float, float, float]:
    """Absolute footer rect: window pos + root pos + footer pos (all parent-relative)."""
    wx, wy, _ww, _wh = _window_rect()
    rx, ry = _state_pos(root_tag)
    fx, fy = _state_pos(footer_tag)
    fw, fh = _state_size(footer_tag)
    return wx + rx + fx, wy + ry + fy, fw, fh


def _assert_inside(width: int, height: int) -> None:
    wx, wy, ww, wh = _window_rect()
    fx, fy, fw, fh = _footer_rect()
    assert fx >= wx - 0.5, (width, height, "footer left of window", fx, wx)
    assert fy >= wy - 0.5, (width, height, "footer above window", fy, wy)
    assert fx + fw <= wx + ww + 0.5, (width, height, "footer right of window", fx + fw, wx + ww)
    assert fy + fh <= wy + wh + 0.5, (width, height, "footer below window", fy + fh, wy + wh)
    assert ww >= width - 0.5 and wh >= height - 0.5 or (width, height) == (0, 0)


def _list_rows() -> list[int | str]:
    """Selectable rows inside the middle list (tooltips are not rows)."""
    children = dpg.get_item_children(list_tag, 1) or []
    return [child for child in children if dpg.get_item_type(child).endswith("mvSelectable")]


def _assert_rows_visible(width: int, height: int) -> None:
    """Every entry must have a real rectangle covering the list width.

    Regression guard: ``add_selectable(width=-1)`` produced 5 px wide rows, so the
    list looked empty while ``items``/the footer count were correct.
    """
    lw, _lh = _state_size(list_tag)
    rows = _list_rows()
    assert len(rows) == len(FOLDERS) + 2, (width, height, "row count", len(rows))
    for row in rows:
        rw, rh = _state_size(row)
        assert rw > 0 and rh > 0, (width, height, "empty row rect", dpg.get_item_label(row), rw, rh)
        assert rw >= lw * 0.6, (width, height, "row narrower than the list", dpg.get_item_label(row), rw, lw)
    labels = "\n".join(str(dpg.get_item_label(row)) for row in rows)
    for name in [*FOLDERS, "one.loom", "two.loom"]:
        assert name in labels, (width, height, "missing label", name)


def _assert_overwrite_row_visible(dialog, width: int, height: int) -> tuple[float, float]:
    """The inline overwrite confirmation must occupy a real footer rectangle.

    Same bug class as the old new-folder prompt: a nested ``dpg.window(modal=True)``
    is silently hidden behind the browser's modal, so the user saw nothing.  This
    reads the live widget rectangle after the row is shown at the current size/scale.
    """
    dialog._ask_overwrite(tree_path / "one.loom")
    for _ in range(2):
        dpg.render_dearpygui_frame()
    dialog.relayout()
    for _ in range(2):
        dpg.render_dearpygui_frame()
    row = dialog.tags["overwrite_row"]
    assert dpg.is_item_shown(row) is True, (width, height, "overwrite row not shown")
    rw, rh = _state_size(row)
    assert rw > 0 and rh > 0, (width, height, "overwrite row has no rectangle", rw, rh)
    for name in ("overwrite_prompt", "overwrite_confirm", "overwrite_cancel"):
        cw, ch = _state_size(dialog.tags[name])
        assert cw > 0 and ch > 0, (width, height, f"{name} has no rectangle", cw, ch)
    _assert_inside(width, height)
    return rw, rh


def _cancel_overwrite(dialog) -> None:
    dialog.cancel_overwrite()
    for _ in range(2):
        dpg.render_dearpygui_frame()
    dialog.relayout()
    for _ in range(2):
        dpg.render_dearpygui_frame()
    assert dialog.overwrite_visible is False


def main() -> int:
    tree = Path(tempfile.mkdtemp(prefix="weasellm_fb_layout_"))
    for name in FOLDERS:
        (tree / name).mkdir()
    for name in ("one.loom", "two.loom"):
        (tree / name).write_text("{}", encoding="utf-8")

    dpg.create_context()
    dpg.create_viewport(title="WeaselLM file-browser layout check", width=VIEWPORT[0], height=VIEWPORT[1])
    dpg.setup_dearpygui()
    dpg.show_viewport()

    global window_tag, root_tag, footer_tag, list_tag, tree_path
    tree_path = tree
    failures: list[str] = []
    try:
        for scale in SCALES:
            dpg.set_global_font_scale(scale)
            dialog = FileBrowserDialog(
                mode="open",
                title="Layout check",
                start_dir=tree,
                on_accept=lambda path: None,
            )
            dialog.open()
            window_tag = dialog.window_tag
            root_tag = dialog.tags["root"]
            footer_tag = dialog.tags["footer"]
            list_tag = dialog.tags["list"]
            try:
                for width, height in SIZES:
                    dpg.configure_item(window_tag, width=width, height=height)
                    for _ in range(4):
                        dpg.render_dearpygui_frame()
                    dialog.relayout()
                    for _ in range(2):
                        dpg.render_dearpygui_frame()
                    wx, wy, ww, wh = _window_rect()
                    fx, fy, fw, fh = _footer_rect()
                    try:
                        _assert_inside(width, height)
                    except AssertionError as exc:
                        failures.append(f"scale={scale:.2f} size={width}x{height}: {exc}")
                    try:
                        _assert_rows_visible(width, height)
                    except AssertionError as exc:
                        failures.append(f"scale={scale:.2f} size={width}x{height}: rows: {exc}")
                    overwrite_w = overwrite_h = 0.0
                    try:
                        overwrite_w, overwrite_h = _assert_overwrite_row_visible(dialog, width, height)
                    except AssertionError as exc:
                        failures.append(
                            f"scale={scale:.2f} size={width}x{height}: overwrite row: {exc}"
                        )
                    finally:
                        try:
                            _cancel_overwrite(dialog)
                        except AssertionError as exc:
                            failures.append(
                                f"scale={scale:.2f} size={width}x{height}: overwrite cancel: {exc}"
                            )
                    lw, _lh = _state_size(list_tag)
                    row_widths = [int(_state_size(row)[0]) for row in _list_rows()]
                    print(
                        f"scale={scale:.2f} requested={width}x{height} actual={ww:.0f}x{wh:.0f} "
                        f"window=({wx:.0f},{wy:.0f}) footer=({fx:.0f},{fy:.0f},{fw:.0f},{fh:.0f}) "
                        f"inside={fy + fh <= wy + wh + 0.5} list_w={lw:.0f} "
                        f"rows={len(row_widths)} row_w={min(row_widths, default=0)}..{max(row_widths, default=0)} "
                        f"overwrite_row={overwrite_w:.0f}x{overwrite_h:.0f}"
                    )
            finally:
                dialog.close()
                # Let DearPyGui retire the modal window before the next dialog is
                # created; recreating a modal in the same frame makes DPG close it.
                for _ in range(2):
                    try:
                        dpg.render_dearpygui_frame()
                    except Exception:  # noqa: BLE001
                        break
        dpg.set_global_font_scale(1.0)
    finally:
        dpg.destroy_context()
        shutil.rmtree(tree, ignore_errors=True)

    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("\nOK: the footer stayed inside the window and every list row is visible at every size/scale.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
