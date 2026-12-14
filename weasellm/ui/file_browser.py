"""Reusable in-app file browser dialog for WeaselLM (DearPyGui only).

DearPyGui's native file dialog aborts the process when it has to enumerate a large
home directory on Windows (see ``crash_native.log``), so the studio never calls it.
This module is a self-contained, theme-matched replacement that can be reused for
open, save, and folder-pick flows.

Design constraints (the parent wires the dialog up itself):

* **No native dialogs.**  Everything here is a DearPyGui window.
* **One visual language.**  Colors/themes come from :mod:`weasellm.ui.theme`
  (``get_tokens``, ``get_compact_panel_theme``, ``draw_inverted_header``) and text
  from :mod:`weasellm.ui.i18n` (``is_en`` / ``t``).
* **Frozen layout.**  The dialog window itself never scrolls.  Only the middle list
  is a scrolling child; the top bar, left nav and bottom bar have explicit heights
  recomputed from the live content rectangle (``dpg.get_item_rect_size``).
* **User-visible errors.**  Every path/filesystem failure becomes a status line in
  the bottom bar, never a traceback.

Public API::

    class FileBrowserDialog:
        def __init__(self, *, mode: str, title: str, start_dir: Path | None = None,
                     default_name: str = "", extension: str = ".loom",
                     on_accept: Callable[[Path], None]) -> None: ...
        def open(self) -> None: ...
        def close(self) -> None: ...

A handful of extra public helpers (``navigate``, ``go_back``, ``accept``,
``layout_rects``, ...) exist so tests and automation can drive the same code paths
the widgets use; they are not required by the parent's wiring.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import dearpygui.dearpygui as dpg

from weasellm import paths as weasellm_paths
from weasellm.ui.i18n import is_en, t
from weasellm.ui.theme import (
    apply_global_theme,
    draw_inverted_header,
    get_accent_button_theme,
    get_compact_panel_theme,
    get_danger_button_theme,
    get_tokens,
)

__all__ = [
    "FILE_BROWSER_MODES",
    "STATE_ENV",
    "FileBrowserDialog",
    "enumerate_roots",
    "normalize_extension",
    "quick_places",
    "resolve_path",
]

#: Supported dialog modes.  ``directory`` is used by export/import flows that pick a
#: folder instead of a file.
FILE_BROWSER_MODES = ("save", "open", "directory")

#: Environment override for the remembered-state JSON, used by tests and automation.
STATE_ENV = "WEASELLM_FILE_BROWSER_STATE"
STATE_FILENAME = "file_browser.json"

#: The middle list is capped so a pathological directory cannot freeze the UI.
MAX_ENTRIES = 500
#: How many recently visited folders are remembered (the last one is shown first).
MAX_RECENT = 6

_GAP_X = 6
_GAP_Y = 3
_PAD_X = 8
_PAD_Y = 6
_TITLEBAR_H = 19

#: Window padding either side of the list child window's content region, in pixels
#: (the theme's ``WindowPadding`` is ``(8, 8)`` and does not scale with font size).
_LIST_PAD_X = 16
#: Right-hand gutter reserved for the list's vertical scrollbar so an elided label can
#: never be wide enough to make the child window scroll horizontally.
_SCROLLBAR_RESERVE = 14
#: Slack subtracted from the measured content width before eliding a row label, so the
#: rough text-width estimate never overshoots the real widget rectangle.
_LABEL_SAFETY = 10


# ---------------------------------------------------------------------------
# Small helpers (DearPyGui-free so they can be unit-tested)
# ---------------------------------------------------------------------------
def _txt(key: str, zh: str, en: str, **fmt: object) -> str:
    """Localized text with an i18n-table override.

    The shared table in :mod:`weasellm.ui.i18n` may not know the ``file_browser.*``
    keys yet (another worker owns that file).  ``t()`` returns the key unchanged when
    it is missing, in which case the local bilingual fallback is used.  If the keys
    are later added to the shared table they automatically win.
    """
    text = t(key)
    if text == key:
        text = en if is_en() else zh
    try:
        return text.format(**fmt) if fmt else text
    except (KeyError, IndexError, ValueError):
        return text


def normalize_extension(raw: object) -> str:
    """Normalize a user extension field to ``".loom"`` style (empty means all files)."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if text in ("*", "*.*", ".*"):
        return ""
    if text.startswith("*."):
        text = text[1:]
    if not text.startswith("."):
        text = "." + text
    return text


def resolve_path(raw: str | os.PathLike[str], base: Path) -> Path:
    """Resolve a typed/pasted path against ``base`` and return an absolute path.

    Accepts Windows drive-only input (``C:``), Explorer's quoted ``"C:\\foo"`` form,
    environment variables and ``~``.  Never raises for malformed input; a path that
    cannot be resolved is returned as an absolute :class:`Path` best effort.
    """
    text = os.path.expandvars(str(raw).strip().strip('"').strip("'"))
    if os.name == "nt" and re.fullmatch(r"[A-Za-z]:", text):
        text += "\\"
    if not text:
        text = "."
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = Path(base) / path
    try:
        return path.resolve(strict=False)
    except (OSError, RuntimeError):
        try:
            return Path(os.path.abspath(str(path)))
        except (OSError, ValueError):
            return Path(str(path))


def enumerate_roots() -> list[Path]:
    """Every filesystem root the dialog can jump to.

    Windows: all logical drives (``os.listdrives()``, with a ``GetLogicalDrives``
    fallback for old Pythons).  POSIX: ``/``.  Duplicates are removed.
    """
    if os.name != "nt":
        return [Path("/")]
    raw: Iterable[str]
    try:
        raw = list(os.listdrives())  # Python 3.12+
    except (AttributeError, OSError):
        raw = _logical_drives_fallback()
    roots: list[Path] = []
    for item in raw:
        text = str(item).strip()
        if not text:
            continue
        if re.fullmatch(r"[A-Za-z]:", text):
            text += "\\"
        path = Path(text)
        if path not in roots:
            roots.append(path)
    return roots


def _logical_drives_fallback() -> list[str]:
    """``GetLogicalDrives`` bitmask -> ``["C:\\", "D:\\", ...]`` (Windows only)."""
    try:  # pragma: no cover - exercised only on Windows without os.listdrives
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        mask = int(kernel32.GetLogicalDrives())
    except Exception:  # noqa: BLE001 - any ctypes failure falls back to home drive
        return []
    drives: list[str] = []
    for index in range(26):
        if mask & (1 << index):
            drives.append(f"{chr(ord('A') + index)}:\\")
    return drives


def quick_places() -> list[tuple[str, Path]]:
    """Existing shortcut folders from :mod:`weasellm.paths` (label, absolute path)."""
    home = Path.home()
    candidates: list[tuple[str, Path]] = [
        (_txt("file_browser.home", "主目录", "Home"), home),
        (_txt("file_browser.documents", "文档", "Documents"), home / "Documents"),
        (_txt("file_browser.desktop", "桌面", "Desktop"), home / "Desktop"),
        (_txt("file_browser.projects", "工程", "Projects"), weasellm_paths.get_projects_dir()),
        (_txt("file_browser.exports", "导出", "Exports"), weasellm_paths.get_exports_dir()),
    ]
    seen: set[str] = set()
    out: list[tuple[str, Path]] = []
    for label, path in candidates:
        try:
            resolved = path.expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = path.expanduser()
        key = os.path.normcase(str(resolved))
        if key in seen or not resolved.is_dir():
            continue
        seen.add(key)
        out.append((label, resolved))
    return out


def _state_path() -> Path:
    """Remembered-state file path.

    Prefers ``weasellm.paths.state_dir()`` when the parent adds it; today it falls
    back to the existing writable user-data directory, keeping the same JSON shape.
    """
    override = os.environ.get(STATE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    state_dir = getattr(weasellm_paths, "state_dir", None)
    if callable(state_dir):
        try:
            return Path(state_dir()) / STATE_FILENAME
        except Exception:  # noqa: BLE001 - a broken helper must not break the dialog
            pass
    return weasellm_paths.get_user_data_dir() / STATE_FILENAME


def _estimate_text_width(text: str, scale: float = 1.0) -> int:
    """Rough label width in pixels (CJK glyphs are about twice as wide as ASCII)."""
    width = sum(14.0 if ord(ch) > 127 else 7.5 for ch in str(text))
    return max(1, int(round(width * scale)))


def _glyph_width(ch: str) -> float:
    """Unscaled estimated advance of one glyph (CJK is about twice ASCII)."""
    return 14.0 if ord(ch) > 127 else 7.5


def _elide_to_width(text: str, max_px: float, scale: float = 1.0) -> str:
    """Truncate ``text`` with an ellipsis so its estimated width fits ``max_px``.

    DearPyGui selectables are not clipped by the parent child window: a label wider
    than the content region expands the row and introduces a horizontal scrollbar.
    Eliding up front keeps every row inside the list and keeps the full name available
    through the row tooltip.
    """
    text = str(text)
    if _estimate_text_width(text, scale) <= max_px:
        return text
    ellipsis = "…"
    budget = max(0.0, max_px - _glyph_width(ellipsis) * scale)
    kept: list[str] = []
    used = 0.0
    for ch in text:
        advance = _glyph_width(ch) * scale
        if used + advance > budget:
            break
        kept.append(ch)
        used += advance
    return "".join(kept) + ellipsis if kept else ellipsis


def _row_label(name: str, is_dir: bool, max_px: float, scale: float = 1.0) -> str:
    """``[DIR] folder`` or ``file`` label, elided to the available row width."""
    prefix = "[DIR] " if is_dir else ""
    room = max(1.0, max_px - _estimate_text_width(prefix, scale))
    return prefix + _elide_to_width(name, room, scale)


def _clamp(value: float, low: float, high: float) -> float:
    if high < low:
        low, high = high, low
    return max(low, min(high, value))


def _safe_size(item: int | str) -> tuple[int, int]:
    """``dpg.get_item_rect_size`` that returns ``(0, 0)`` before the first frame."""
    try:
        size = dpg.get_item_rect_size(item)
        return int(size[0]), int(size[1])
    except Exception:  # noqa: BLE001 - no context / item already deleted
        return 0, 0


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Entry:
    path: Path
    name: str
    is_dir: bool


class FileBrowserDialog:
    """A themed, resizable DearPyGui file/folder picker.

    Parameters
    ----------
    mode:
        ``"save"`` (file name + overwrite confirmation), ``"open"`` (existing file)
        or ``"directory"`` (folder picker; export/import flows use this).
    title:
        Window/header title.  Callers pass their own localized string.
    start_dir:
        Initial folder.  When missing/invalid the dialog falls back to the last
        successful directory, then the projects folder, then the home folder.
    default_name:
        Pre-filled file name (save/open).  The extension is appended on accept when
        the name has no suffix.
    extension:
        Default extension, e.g. ``".loom"``.  Empty/``"*.*"`` shows and accepts all
        files.  The bottom bar's extension field is editable.
    on_accept:
        Called once with the absolute :class:`Path` of the chosen file/folder after
        the dialog closes.  Exceptions raised by the callback are shown as a status
        message and the dialog stays open.
    package:
        ``save`` mode only: render the ``Save as project package`` checkbox.  When
        it is on, accepting writes ``<name>/<name>.loom`` and lets the parent run the
        fast export into ``<name>/``.  ``None`` means "on", i.e. the default for a
        first save; :class:`weasellm.ui.app` passes ``False`` when a project already
        exists.  The checkbox's live value is exposed as :attr:`package` and the
        value used for the accepted path as :attr:`accepted_package`.
    """

    def __init__(
        self,
        *,
        mode: str,
        title: str,
        start_dir: Path | None = None,
        default_name: str = "",
        extension: str = ".loom",
        package: bool | None = None,
        on_accept: Callable[[Path], None],
    ) -> None:
        if mode not in FILE_BROWSER_MODES:
            raise ValueError(f"mode must be one of {FILE_BROWSER_MODES}, got {mode!r}")
        if not callable(on_accept):
            raise TypeError("on_accept must be callable")

        self.mode = mode
        self.title = str(title or _txt("file_browser.title", "文件浏览器", "File Browser"))
        self.extension = normalize_extension(extension)
        self.default_name = str(default_name or "")
        # "First save" is the only save that can become a project package: a later
        # Save As into an existing project keeps the single-file default (the caller
        # passes ``package=state.project_path is None``; direct callers get the
        # first-save default here).
        self.package = bool(mode == "save") if package is None else bool(package)
        self.accepted_package = False
        self._on_accept = on_accept

        self.tags: dict[str, int | str] = {}
        self.accepted_path: Path | None = None
        self.last_error: str = ""
        self.status_message: str = ""
        self.last_layout: dict[str, Any] | None = None
        self._is_open = False
        self._tag: int | str | None = None
        self._resize_registry: int | str | None = None
        self._key_registry: int | str | None = None
        self._new_folder_window: int | str | None = None
        self._new_folder_visible = False
        self._overwrite_visible = False
        self._pending_overwrite: Path | None = None
        self._pending_package = False
        self._window_size = (940, 660)
        self._header_width = 0
        self._nav_width = 0
        self._nav_paths: list[Path] = []
        self._entries: list[_Entry] = []
        self._entry_rows: dict[str, int | str] = {}
        self._entry_registries: list[int | str] = []
        #: Width the current row labels were laid out for (0 before the first
        #: render); relayout re-elides when the list width changes materially.
        self._row_width = 0
        #: Font scale the current row labels were elided for.  A font-scale change
        #: keeps the pixel budget but grows every glyph, so labels must be re-elided.
        self._row_label_scale = 0.0
        self._selected_row: int | str | None = None
        self._selected_path: Path | None = None

        self._start_dir: Path | None = None
        if start_dir is not None:
            try:
                candidate = Path(start_dir).expanduser()
                self._start_dir = candidate.resolve(strict=False) if candidate.exists() else candidate
            except (OSError, RuntimeError, ValueError):
                self._start_dir = None

        self._last_dir: Path | None = None
        self._recent: list[Path] = []
        self._load_state()

        self._current = self._resolve_initial_dir()
        self._back: list[Path] = []
        self._forward: list[Path] = []

    # -- public read-only state ------------------------------------------------
    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def window_tag(self) -> int | str | None:
        return self._tag

    @property
    def current_dir(self) -> Path:
        return self._current

    @property
    def last_dir(self) -> Path | None:
        return self._last_dir

    @property
    def recent_dirs(self) -> list[Path]:
        return list(self._recent)

    @property
    def nav_paths(self) -> list[Path]:
        """Absolute paths in left-nav order (last successful directory first)."""
        return list(self._nav_paths)

    @property
    def pending_overwrite(self) -> Path | None:
        return self._pending_overwrite

    @property
    def overwrite_visible(self) -> bool:
        """True while the inline overwrite confirmation row is showing."""
        return self._overwrite_visible

    @property
    def entries(self) -> list[str]:
        """Visible entry names, folders first then files."""
        return [entry.name for entry in self._visible_entries()]

    @property
    def selected_path(self) -> Path | None:
        return self._selected_path

    @classmethod
    def list_roots(cls) -> list[Path]:
        """All drive roots (Windows) or ``/`` (POSIX)."""
        return enumerate_roots()

    # -- construction ----------------------------------------------------------
    def _resolve_initial_dir(self) -> Path:
        candidates: list[Path] = []
        if self._start_dir is not None:
            candidates.append(self._start_dir)
        if self._last_dir is not None:
            candidates.append(self._last_dir)
        try:
            candidates.append(weasellm_paths.get_projects_dir())
        except Exception:  # noqa: BLE001
            pass
        try:
            candidates.append(weasellm_paths.get_user_data_dir())
        except Exception:  # noqa: BLE001
            pass
        candidates.append(Path.home())
        for candidate in candidates:
            try:
                if candidate.is_file():
                    candidate = candidate.parent
                if candidate.is_dir():
                    return candidate.resolve(strict=False)
            except (OSError, RuntimeError):
                continue
        return Path.home()

    def _ui_scale(self) -> float:
        """Simulated DPI scale from the live global font scale (0.75 .. 2.5)."""
        try:
            scale = float(dpg.get_global_font_scale())
        except Exception:  # noqa: BLE001 - no DearPyGui context
            scale = 1.0
        if not math.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        return _clamp(scale, 0.75, 2.5)

    def _viewport_size(self) -> tuple[int, int]:
        try:
            width = int(dpg.get_viewport_client_width())
            height = int(dpg.get_viewport_client_height())
        except Exception:  # noqa: BLE001 - headless/test context
            return 1680, 1000
        if width < 200 or height < 200:
            return 1680, 1000
        return width, height

    def _initial_geometry(self) -> tuple[int, int, int, int]:
        """Return ``(width, height, min_width, min_height)`` scaled to the viewport."""
        scale = self._ui_scale()
        vw, vh = self._viewport_size()
        max_w = max(360, vw - 40)
        max_h = max(300, vh - 60)
        min_w = min(max(360, int(round(620 * scale))), max_w)
        min_h = min(max(280, int(round(440 * scale))), max_h)
        width = max(min_w, min(int(round(940 * scale)), max_w))
        height = max(min_h, min(int(round(660 * scale)), max_h))
        return width, height, min_w, min_h

    # -- pure layout -----------------------------------------------------------
    def layout_rects(self, width: int | float, height: int | float) -> dict[str, Any]:
        """Deterministic layout plan for a ``width`` x ``height`` window.

        All rectangles are window-local.  ``footer_rect`` is always inside the
        window rectangle; the first frame replaces the estimated title-bar chrome
        with the live content rect measured by ``relayout()``.
        """
        scale = self._ui_scale()
        win_w = max(1, int(width))
        win_h = max(1, int(height))

        # Degenerate windows (a test or a broken layout) still get a footer that is
        # inside the window rectangle; normal windows get the themed padding/chrome.
        if win_w < 40 or win_h < 60:
            content_x = 0
            content_y = 0
            content_w = win_w
            content_h = win_h
        else:
            content_x = _PAD_X
            content_y = _TITLEBAR_H + _PAD_Y
            content_w = max(1, win_w - 2 * _PAD_X - 2)
            content_h = max(1, win_h - _TITLEBAR_H - 2 * _PAD_Y - 2)

        top_h = max(0, min(max(48, int(round(34 + 32 * scale))), content_h))
        bottom_h = max(0, min(max(64, int(round(46 + 52 * scale))), content_h))
        min_middle = max(0, int(round(96 * scale)))
        # The inline "new folder" row lives in the top bar; opening it grows the bar
        # (never the footer or the list's minimum) so the dialog still fits.
        if self._new_folder_visible:
            top_h = min(content_h, top_h + self._new_folder_row_height(scale))
        # The inline overwrite confirmation lives in the footer; showing it grows the
        # footer (the same trick as the new-folder row) instead of opening a nested
        # modal window, which DearPyGui silently hides behind an open modal.
        if self._overwrite_visible:
            bottom_h = min(content_h, bottom_h + self._overwrite_row_height(scale))

        # Never let fixed bars squeeze the list below its minimum; shrink them in
        # the order bottom -> top, keeping the footer inside the window.
        available = content_h - top_h - bottom_h - 2 * _GAP_Y
        if available < min_middle:
            deficit = min_middle - available
            shrink = min(deficit, max(0, bottom_h - int(round(58 * scale))))
            bottom_h -= shrink
            deficit -= shrink
            shrink = min(deficit, max(0, top_h - int(round(40 * scale))))
            top_h -= shrink
        top_h = max(0, min(top_h, content_h))
        bottom_h = max(0, min(bottom_h, max(0, content_h - top_h)))
        middle_h = max(0, content_h - top_h - bottom_h - 2 * _GAP_Y)

        nav_w = int(round(content_w * 0.27))
        nav_w = max(int(round(168 * scale)), nav_w)
        nav_w = min(int(round(320 * scale)), nav_w)
        nav_w = min(nav_w, max(int(round(120 * scale)), content_w - int(round(260 * scale))))
        nav_w = max(1, min(nav_w, max(1, content_w - 2)))
        list_w = max(1, content_w - nav_w - _GAP_X)

        top_y = content_y
        middle_y = content_y + top_h + _GAP_Y
        footer_y = content_y + content_h - bottom_h

        footer_inner = max(40, content_w - 4)
        nav_btn_w = max(24, int(round(32 * scale)))
        new_folder_label = _txt("file_browser.new_folder", "新建文件夹", "New folder")
        new_folder_w = max(int(round(92 * scale)), _estimate_text_width(new_folder_label, scale) + 18)
        address_w = content_w - 3 * nav_btn_w - new_folder_w - 4 * _GAP_X - 2
        if address_w < int(round(120 * scale)):
            new_folder_w = max(int(round(70 * scale)), new_folder_w - (int(round(120 * scale)) - address_w))
            address_w = content_w - 3 * nav_btn_w - new_folder_w - 4 * _GAP_X - 2
        address_w = max(60, address_w)
        name_label_w = _estimate_text_width(_txt("file_browser.name", "文件名", "File name"), scale)
        ext_label_w = _estimate_text_width(_txt("file_browser.type", "类型", "Type"), scale)
        ext_w = int(_clamp(round(96 * scale), 64, max(64, footer_inner // 3)))
        gap_total = 4 * _GAP_X
        name_w = footer_inner - name_label_w - ext_label_w - ext_w - gap_total
        if name_w < int(round(120 * scale)):
            ext_w = max(48, ext_w - (int(round(120 * scale)) - name_w))
            name_w = footer_inner - name_label_w - ext_label_w - ext_w - gap_total
        name_w = max(60, min(name_w, footer_inner))
        accept_w = int(_clamp(round(112 * scale), 88, max(88, footer_inner // 2)))
        cancel_w = int(_clamp(round(84 * scale), 64, max(64, footer_inner // 3)))
        status_w = max(80, footer_inner - 2 * _GAP_X)
        new_folder_create_w = int(_clamp(round(96 * scale), 64, max(64, content_w // 3)))
        new_folder_cancel_w = int(_clamp(round(80 * scale), 56, max(56, content_w // 4)))
        new_folder_input_w = max(
            60, content_w - new_folder_create_w - new_folder_cancel_w - 2 * _GAP_X
        )
        overwrite_confirm_w = int(_clamp(round(132 * scale), 96, max(96, footer_inner // 3)))
        overwrite_cancel_w = int(_clamp(round(84 * scale), 64, max(64, footer_inner // 4)))
        overwrite_prompt_w = max(
            80,
            footer_inner - overwrite_confirm_w - overwrite_cancel_w - 2 * _GAP_X,
        )

        return {
            "window_w": win_w,
            "window_h": win_h,
            "scale": scale,
            "content_x": content_x,
            "content_y": content_y,
            "content_w": content_w,
            "content_h": content_h,
            "top_h": top_h,
            "middle_h": middle_h,
            "bottom_h": bottom_h,
            "nav_w": nav_w,
            "list_w": list_w,
            "top_rect": (content_x, top_y, content_w, top_h),
            "middle_rect": (content_x, middle_y, content_w, middle_h),
            "nav_rect": (content_x, middle_y, nav_w, middle_h),
            "list_rect": (content_x + nav_w + _GAP_X, middle_y, list_w, middle_h),
            "footer_rect": (content_x, footer_y, content_w, bottom_h),
            "name_w": name_w,
            "ext_w": ext_w,
            "accept_w": accept_w,
            "cancel_w": cancel_w,
            "status_w": status_w,
            "header_w": content_w,
            "nav_btn_w": nav_btn_w,
            "new_folder_w": new_folder_w,
            "address_w": address_w,
            "new_folder_input_w": new_folder_input_w,
            "new_folder_create_w": new_folder_create_w,
            "new_folder_cancel_w": new_folder_cancel_w,
            "overwrite_confirm_w": overwrite_confirm_w,
            "overwrite_cancel_w": overwrite_cancel_w,
            "overwrite_prompt_w": overwrite_prompt_w,
            "accept_label": self._accept_label(),
        }

    @staticmethod
    def _new_folder_row_height(scale: float) -> int:
        """Height the inline new-folder row adds to the top bar."""
        return max(22, int(round(28 * scale))) + _GAP_Y

    @staticmethod
    def _overwrite_row_height(scale: float) -> int:
        """Height the inline overwrite confirmation row adds to the footer."""
        return max(24, int(round(30 * scale))) + _GAP_Y

    def _accept_label(self) -> str:
        if self.mode == "save":
            return _txt("file_browser.save", "保存 Save", "Save")
        if self.mode == "open":
            return _txt("file_browser.open", "打开 Open", "Open")
        return _txt("file_browser.select", "选择 Select", "Select")

    # -- open / close ----------------------------------------------------------
    def open(self) -> None:
        """Create, theme, populate and show the dialog window."""
        try:
            self._open_impl()
        except Exception as exc:  # noqa: BLE001 - a dialog must never crash the studio
            self.last_error = _txt(
                "file_browser.open_failed", "无法打开文件浏览器: {err}", "Could not open the file browser: {err}", err=exc
            )
            self.status_message = self.last_error
            try:
                self.close()  # remove any partially-built window
            except Exception:  # noqa: BLE001
                pass

    def _open_impl(self) -> None:
        if self._is_open:
            self.close()
        apply_global_theme()

        width, height, min_w, min_h = self._initial_geometry()
        self._window_size = (width, height)
        plan = self.layout_rects(width, height)
        self._tag = f"weasellm_file_browser_{id(self):x}"
        tag = self._tag

        with dpg.window(
            tag=tag,
            label=self.title,
            width=width,
            height=height,
            min_size=[min_w, min_h],
            modal=True,
            no_scrollbar=True,
            no_scroll_with_mouse=True,
            on_close=self._on_window_close,
        ):
            with dpg.child_window(
                tag=f"{tag}_root",
                width=-1,
                height=-1,
                border=False,
                no_scrollbar=True,
                no_scroll_with_mouse=True,
            ):
                # Fixed top bar -------------------------------------------------
                with dpg.child_window(
                    tag=f"{tag}_top",
                    width=plan["content_w"],
                    height=plan["top_h"],
                    border=False,
                    no_scrollbar=True,
                    no_scroll_with_mouse=True,
                ):
                    with dpg.group(tag=f"{tag}_header_slot"):
                        pass
                    with dpg.group(horizontal=True):
                        self.tags["back"] = dpg.add_button(
                            label="←", callback=self._on_back_click, width=plan["nav_btn_w"]
                        )
                        self.tags["forward"] = dpg.add_button(
                            label="→", callback=self._on_forward_click, width=plan["nav_btn_w"]
                        )
                        self.tags["up"] = dpg.add_button(
                            label="↑", callback=self._on_up_click, width=plan["nav_btn_w"]
                        )
                        self.tags["address"] = dpg.add_input_text(
                            tag=f"{tag}_address",
                            width=plan["address_w"],
                            hint=_txt("file_browser.address_hint", "输入绝对路径后回车…", "Type a path and press Enter…"),
                            on_enter=True,
                            callback=self._on_address_enter,
                        )
                        self.tags["new_folder"] = dpg.add_button(
                            label=_txt("file_browser.new_folder", "新建文件夹", "New folder"),
                            callback=self._on_new_folder_click,
                            width=plan["new_folder_w"],
                        )
                    for key in ("back", "forward", "up"):
                        _tooltip(self.tags[key], _nav_tip(key))
                    dpg.bind_item_theme(self.tags["new_folder"], get_accent_button_theme())

                    # Inline "new folder" row (hidden until the top-bar button is
                    # pressed).  It has to live *inside* this modal window: DearPyGui
                    # silently hides any new top-level window created while a modal is
                    # open, which is why the old modal prompt never appeared.
                    with dpg.group(tag=f"{tag}_new_folder_row", horizontal=True, show=False):
                        self.tags["new_folder_input"] = dpg.add_input_text(
                            tag=f"{tag}_new_folder_name",
                            width=plan["new_folder_input_w"],
                            default_value="",
                            hint=_txt(
                                "file_browser.new_folder_hint",
                                "输入名称后回车创建",
                                "Type a name and press Enter",
                            ),
                            on_enter=True,
                            callback=self._on_new_folder_enter,
                        )
                        self.tags["new_folder_create"] = dpg.add_button(
                            tag=f"{tag}_new_folder_create",
                            label=_txt("file_browser.create", "创建 Create", "Create"),
                            callback=self._on_new_folder_enter,
                            width=plan["new_folder_create_w"],
                        )
                        self.tags["new_folder_cancel"] = dpg.add_button(
                            tag=f"{tag}_new_folder_cancel",
                            label=_txt("file_browser.cancel", "取消", "Cancel"),
                            callback=self._on_new_folder_cancel,
                            width=plan["new_folder_cancel_w"],
                        )
                    dpg.bind_item_theme(self.tags["new_folder_create"], get_accent_button_theme())

                    # Middle: fixed left nav + the only scrolling region -------
                with dpg.group(horizontal=True):
                    with dpg.child_window(
                        tag=f"{tag}_nav",
                        width=plan["nav_w"],
                        height=plan["middle_h"],
                        border=True,
                        no_scrollbar=True,
                        no_scroll_with_mouse=True,
                    ):
                        pass
                    with dpg.child_window(
                        tag=f"{tag}_list",
                        width=plan["list_w"],
                        height=plan["middle_h"],
                        border=True,
                    ):
                        pass

                # Fixed bottom bar ---------------------------------------------
                with dpg.child_window(
                    tag=f"{tag}_footer",
                    width=plan["content_w"],
                    height=plan["bottom_h"],
                    border=False,
                    no_scrollbar=True,
                    no_scroll_with_mouse=True,
                ):
                    with dpg.group(horizontal=True):
                        dpg.add_text(_txt("file_browser.name", "文件名", "File name"), color=get_tokens()["text_secondary"])
                        self.tags["name"] = dpg.add_input_text(
                            tag=f"{tag}_name",
                            width=plan["name_w"],
                            default_value=self.default_name,
                            on_enter=True,
                            callback=self._on_name_enter,
                        )
                        dpg.add_text(_txt("file_browser.type", "类型", "Type"), color=get_tokens()["text_secondary"])
                        self.tags["ext"] = dpg.add_input_text(
                            tag=f"{tag}_ext",
                            width=plan["ext_w"],
                            default_value=self.extension,
                            on_enter=True,
                            callback=self._on_accept_click,
                        )
                    self.tags["status"] = dpg.add_text(
                        "",
                        tag=f"{tag}_status",
                        wrap=plan["status_w"],
                        color=get_tokens()["text_secondary"],
                    )
                    # Inline overwrite confirmation (hidden until a collision).  It has
                    # to live *inside* the modal browser: DearPyGui silently hides a
                    # nested `dpg.window(modal=True)`, which is why the old prompt never
                    # appeared in a real viewport.  The footer grows this one row
                    # instead; Enter = overwrite, Esc = cancel (see the key handlers).
                    with dpg.group(tag=f"{tag}_overwrite_row", horizontal=True, show=False):
                        self.tags["overwrite_prompt"] = dpg.add_text(
                            self._overwrite_prompt_text(),
                            color=get_tokens()["text_primary"],
                            wrap=plan["overwrite_prompt_w"],
                        )
                        self.tags["overwrite_confirm"] = dpg.add_button(
                            tag=f"{tag}_overwrite_confirm",
                            label=self._overwrite_confirm_text(),
                            callback=self._on_overwrite_confirm,
                            width=plan["overwrite_confirm_w"],
                        )
                        dpg.bind_item_theme(self.tags["overwrite_confirm"], get_danger_button_theme())
                        self.tags["overwrite_cancel"] = dpg.add_button(
                            tag=f"{tag}_overwrite_cancel",
                            label=_txt("file_browser.cancel", "取消", "Cancel"),
                            callback=self._on_overwrite_cancel,
                            width=plan["overwrite_cancel_w"],
                        )
                    with dpg.group(horizontal=True):
                        self.tags["accept"] = dpg.add_button(
                            label=plan["accept_label"],
                            callback=self._on_accept_click,
                            width=plan["accept_w"],
                        )
                        self.tags["cancel"] = dpg.add_button(
                            label=_txt("file_browser.cancel", "取消", "Cancel"),
                            callback=self._on_cancel_click,
                            width=plan["cancel_w"],
                        )
                        dpg.bind_item_theme(self.tags["accept"], get_accent_button_theme())
                        if self.mode == "save":
                            self.tags["package"] = dpg.add_checkbox(
                                tag=f"{tag}_package",
                                label=_txt(
                                    "file_browser.package",
                                    "保存为工程包 (文件夹)",
                                    "Save as project package",
                                ),
                                default_value=self.package,
                                callback=self._on_package_toggle,
                            )

        self.tags["root"] = f"{tag}_root"
        self.tags["top"] = f"{tag}_top"
        self.tags["header_slot"] = f"{tag}_header_slot"
        self.tags["nav"] = f"{tag}_nav"
        self.tags["list"] = f"{tag}_list"
        self.tags["footer"] = f"{tag}_footer"
        self.tags["new_folder_row"] = f"{tag}_new_folder_row"
        self.tags["overwrite_row"] = f"{tag}_overwrite_row"

        dpg.bind_item_theme(tag, get_compact_panel_theme())
        _center_window(tag, width, height, self._viewport_size())
        self._is_open = True
        self._header_width = 0
        self._nav_width = 0
        self.last_layout = plan

        # Populate from the remembered/current directory before the first layout.
        self._navigate(self._current, record=False)

        # Resize handler: relayout from the live content rectangle.
        try:
            with dpg.item_handler_registry() as registry:
                dpg.add_item_resize_handler(callback=self._on_window_resize)
            dpg.bind_item_handler_registry(tag, registry)
            self._resize_registry = registry
        except Exception:  # noqa: BLE001 - older DPG builds without resize handlers
            self._resize_registry = None

        # Esc cancels the inline new-folder prompt / the inline overwrite confirmation
        # (Enter is handled by the inputs and, for the confirmation, by its own handler).
        try:
            with dpg.handler_registry(tag=f"{tag}_keys") as key_registry:
                dpg.add_key_press_handler(dpg.mvKey_Escape, callback=self._on_escape_key)
                dpg.add_key_press_handler(dpg.mvKey_Return, callback=self._on_return_key)
            self._key_registry = key_registry
        except Exception:  # noqa: BLE001 - key handlers are a convenience
            self._key_registry = None

        # The first frame knows the real title-bar height / content width.  Two
        # cheap callbacks settle the layout without ever rendering a frame ourselves.
        for frame in (1, 3):
            try:
                dpg.set_frame_callback(frame, self._deferred_relayout)
            except Exception:  # noqa: BLE001 - no viewport in tests
                pass

        self._apply_layout(plan)
        self._update_history_buttons()
        self._focus_initial()

    def _focus_initial(self) -> None:
        target = None
        wanted = "name" if self.mode == "save" else "address"
        target = self.tags.get(wanted)
        if target is None:
            return
        try:
            dpg.focus_item(target)
        except Exception:  # noqa: BLE001 - no viewport / tab focus unavailable
            pass

    def close(self) -> None:
        """Delete the dialog window and its inline helpers; safe to call twice."""
        for key in ("new_folder",):
            item = getattr(self, f"_{key}_window", None)
            if item is not None:
                try:
                    if dpg.does_item_exist(item):
                        dpg.delete_item(item)
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, f"_{key}_window", None)
        self._pending_overwrite = None
        self._pending_package = False
        self._overwrite_visible = False
        self._new_folder_visible = False

        if self._key_registry is not None:
            try:
                if dpg.does_item_exist(self._key_registry):
                    dpg.delete_item(self._key_registry)
            except Exception:  # noqa: BLE001
                pass
            self._key_registry = None

        if self._resize_registry is not None:
            try:
                if dpg.does_item_exist(self._resize_registry):
                    dpg.delete_item(self._resize_registry)
            except Exception:  # noqa: BLE001
                pass
            self._resize_registry = None

        if self._tag is not None:
            try:
                if dpg.does_item_exist(self._tag):
                    dpg.delete_item(self._tag)
            except Exception:  # noqa: BLE001
                pass
        self._tag = None
        self._is_open = False
        self._entries = []
        self._entry_rows = {}
        self._entry_registries = []
        self._row_width = 0
        self._row_label_scale = 0.0
        self._selected_row = None

    # -- live layout -----------------------------------------------------------
    def _on_window_resize(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        # DearPyGui callbacks must never raise into the render loop.
        try:
            self.relayout()
        except Exception:  # noqa: BLE001
            pass

    def _deferred_relayout(self, *args: Any) -> None:
        try:
            if self._is_open:
                self.relayout()
        except Exception:  # noqa: BLE001
            pass

    def relayout(
        self,
        width: int | float | None = None,
        height: int | float | None = None,
        *,
        plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Re-measure the live content rect and resize every band accordingly."""
        if not self._is_open or not self._tag or not dpg.does_item_exist(self._tag):
            fallback = plan or self.layout_rects(width or self._window_size[0], height or self._window_size[1])
            self.last_layout = fallback
            return fallback

        if plan is None:
            if width is not None and height is not None:
                plan = self.layout_rects(width, height)
            else:
                root_w, root_h = _safe_size(self.tags["root"])
                if root_w > 40 and root_h > 40:
                    # The root child is borderless and padding-free: its usable size is
                    # one pixel smaller than the child rect (child border).
                    plan = self.layout_rects(self._window_size[0], self._window_size[1])
                    plan = dict(plan)
                    plan["content_w"] = max(1, root_w - 1)
                    plan["content_h"] = max(1, root_h - 1)
                    # Re-run the vertical sizing with the measured content height.
                    plan = self._replan(plan)
                else:
                    win_w, win_h = _safe_size(self._tag)
                    if win_w > 60 and win_h > 60:
                        self._window_size = (win_w, win_h)
                    plan = self.layout_rects(*self._window_size)

        self.last_layout = plan
        self._apply_layout(plan)
        return plan

    def _replan(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Rebuild the vertical plan for measured content width/height."""
        scale = plan["scale"]
        content_w = int(plan["content_w"])
        content_h = int(plan["content_h"])
        content_x = int(plan["content_x"])
        content_y = int(plan["content_y"])
        top_h = int(plan["top_h"])
        bottom_h = int(plan["bottom_h"])
        min_middle = max(20, int(round(80 * scale)))
        available = content_h - top_h - bottom_h - 2 * _GAP_Y
        if available < min_middle:
            deficit = min_middle - available
            shrink = min(deficit, max(0, bottom_h - int(round(58 * scale))))
            bottom_h -= shrink
            deficit -= shrink
            shrink = min(deficit, max(0, top_h - int(round(40 * scale))))
            top_h -= shrink
        middle_h = max(0, content_h - top_h - bottom_h - 2 * _GAP_Y)
        nav_w = int(plan["nav_w"])
        nav_w = max(1, min(nav_w, max(1, content_w - 2)))
        list_w = max(1, content_w - nav_w - _GAP_X)
        top_y = content_y
        middle_y = content_y + top_h + _GAP_Y
        footer_y = content_y + content_h - bottom_h
        nf_create_w = int(_clamp(round(96 * scale), 64, max(64, content_w // 3)))
        nf_cancel_w = int(_clamp(round(80 * scale), 56, max(56, content_w // 4)))
        footer_inner = max(40, content_w - 4)
        ow_confirm_w = int(_clamp(round(132 * scale), 96, max(96, footer_inner // 3)))
        ow_cancel_w = int(_clamp(round(84 * scale), 64, max(64, footer_inner // 4)))
        plan.update(
            {
                "top_h": top_h,
                "bottom_h": bottom_h,
                "middle_h": middle_h,
                "nav_w": nav_w,
                "list_w": list_w,
                "top_rect": (content_x, top_y, content_w, top_h),
                "middle_rect": (content_x, middle_y, content_w, middle_h),
                "nav_rect": (content_x, middle_y, nav_w, middle_h),
                "list_rect": (content_x + nav_w + _GAP_X, middle_y, list_w, middle_h),
                "footer_rect": (content_x, footer_y, content_w, bottom_h),
                "header_w": content_w,
                "status_w": max(80, content_w - 4 - 2 * _GAP_X),
                "new_folder_input_w": max(60, content_w - nf_create_w - nf_cancel_w - 2 * _GAP_X),
                "new_folder_create_w": nf_create_w,
                "new_folder_cancel_w": nf_cancel_w,
                "overwrite_confirm_w": ow_confirm_w,
                "overwrite_cancel_w": ow_cancel_w,
                "overwrite_prompt_w": max(80, footer_inner - ow_confirm_w - ow_cancel_w - 2 * _GAP_X),
            }
        )
        return plan

    def _apply_layout(self, plan: dict[str, Any]) -> None:
        if not self._tag or not dpg.does_item_exist(self._tag):
            return
        self._window_size = (int(plan["window_w"]), int(plan["window_h"]))
        try:
            dpg.configure_item(self.tags["top"], width=plan["content_w"], height=plan["top_h"])
            dpg.configure_item(self.tags["nav"], width=plan["nav_w"], height=plan["middle_h"])
            dpg.configure_item(self.tags["list"], width=plan["list_w"], height=plan["middle_h"])
            dpg.configure_item(self.tags["footer"], width=plan["content_w"], height=plan["bottom_h"])
            dpg.configure_item(self.tags["address"], width=plan["address_w"])
            for key in ("back", "forward", "up"):
                dpg.configure_item(self.tags[key], width=plan["nav_btn_w"])
            dpg.configure_item(self.tags["new_folder"], width=plan["new_folder_w"])
            dpg.configure_item(self.tags["name"], width=plan["name_w"])
            dpg.configure_item(self.tags["ext"], width=plan["ext_w"])
            dpg.configure_item(self.tags["accept"], width=plan["accept_w"])
            dpg.configure_item(self.tags["cancel"], width=plan["cancel_w"])
            dpg.configure_item(self.tags["status"], wrap=plan["status_w"])
            dpg.configure_item(self.tags["accept"], label=plan["accept_label"])
            dpg.configure_item(self.tags["new_folder_input"], width=plan["new_folder_input_w"])
            dpg.configure_item(self.tags["new_folder_create"], width=plan["new_folder_create_w"])
            dpg.configure_item(self.tags["new_folder_cancel"], width=plan["new_folder_cancel_w"])
            dpg.configure_item(self.tags["overwrite_confirm"], width=plan["overwrite_confirm_w"])
            dpg.configure_item(self.tags["overwrite_cancel"], width=plan["overwrite_cancel_w"])
            dpg.configure_item(self.tags["overwrite_prompt"], wrap=plan["overwrite_prompt_w"])
        except Exception:  # noqa: BLE001 - item disappearing during close
            return

        if int(plan["nav_w"]) != self._nav_width:
            self._nav_width = int(plan["nav_w"])
            self._build_nav(plan)
        if int(plan["header_w"]) != self._header_width:
            self._header_width = int(plan["header_w"])
            self._redraw_header(plan)
        # Re-elide row labels only when the list width or the font scale really moved:
        # a drag emits a relayout every frame and re-configuring hundreds of rows is
        # needless churn.
        row_px = self._measure_row_width(plan)
        scale_changed = abs(self._ui_scale() - self._row_label_scale) >= 0.01
        if self._entry_rows and (scale_changed or abs(row_px - self._row_width) >= 8):
            self._relabel_entries(row_px)
            if scale_changed:
                # The content region sampled above can still reflect the previous
                # frame's font geometry; re-measure once the new scale has rendered.
                self._schedule_relayout(1)

    def _schedule_relayout(self, frames: int = 1) -> None:
        """Run :meth:`_deferred_relayout` after ``frames`` frames (viewport only)."""
        try:
            dpg.set_frame_callback(dpg.get_frame_count() + max(1, int(frames)), self._deferred_relayout)
        except Exception:  # noqa: BLE001 - headless tests have no viewport
            pass

    def _redraw_header(self, plan: dict[str, Any]) -> None:
        slot = self.tags.get("header_slot")
        if slot is None or not dpg.does_item_exist(slot):
            return
        try:
            dpg.delete_item(slot, children_only=True)
            mode_text = {
                "save": _txt("file_browser.mode_save", "保存 / SAVE", "SAVE"),
                "open": _txt("file_browser.mode_open", "打开 / OPEN", "OPEN"),
                "directory": _txt("file_browser.mode_directory", "文件夹 / FOLDER", "FOLDER"),
            }[self.mode]
            draw_inverted_header(slot, "[F]", self.title, mode_text, width=max(220, int(plan["header_w"])))
        except Exception:  # noqa: BLE001 - header is decoration only
            pass

    # -- left navigation -------------------------------------------------------
    def _build_nav(self, plan: dict[str, Any]) -> None:
        nav = self.tags.get("nav")
        if nav is None or not dpg.does_item_exist(nav):
            return
        try:
            dpg.delete_item(nav, children_only=True)
        except Exception:  # noqa: BLE001
            return
        self._nav_paths = []
        tokens = get_tokens()
        scale = float(plan.get("scale", 1.0))
        nav_w = int(plan.get("nav_w", 200))
        nav_inner = max(60, nav_w - 4)

        def heading(text: str) -> None:
            dpg.add_text(text, parent=nav, color=tokens["border_l1_ctrl"])

        def add_path(
            label: str,
            path: Path,
            *,
            width: int = -1,
            max_chars: int | None = None,
        ) -> None:
            try:
                resolved = path.expanduser().resolve(strict=False)
            except (OSError, RuntimeError):
                resolved = path
            if resolved in self._nav_paths:
                return
            self._nav_paths.append(resolved)
            if max_chars is None:
                max_chars = max(10, int(nav_inner / max(8.0, 8.0 * scale)))
            button = dpg.add_button(
                label=_elide(label, max_chars),
                parent=nav,
                width=width,
                user_data=str(resolved),
                callback=self._on_nav_click,
            )
            _tooltip(button, str(resolved))
            try:
                if resolved == self._current:
                    dpg.bind_item_theme(button, get_accent_button_theme())
            except Exception:  # noqa: BLE001
                pass

        def add_grid(entries: list[tuple[str, Path]]) -> None:
            if not entries:
                return
            columns = 2 if nav_inner >= int(round(150 * scale)) else 1
            column_w = max(48, int((nav_inner - (columns - 1) * _GAP_X) / columns))
            chars = max(4, int(column_w / max(7.0, 8.0 * scale)))
            for start in range(0, len(entries), columns):
                with dpg.group(horizontal=True, parent=nav):
                    for label, path in entries[start : start + columns]:
                        add_path(label, path, width=column_w, max_chars=chars)

        heading(_txt("file_browser.places", "位置 / PLACES", "PLACES"))
        # Requirement: the last successful directory is the first nav entry.
        last = self._last_dir if self._last_dir is not None and _is_dir(self._last_dir) else self._current
        if last is not None and _is_dir(last):
            label = (
                _txt("file_browser.current_place", "当前位置 · {name}", "Current · {name}", name=last.name or str(last))
                if last == self._current
                else _txt("file_browser.last_place", "上次位置 · {name}", "Last · {name}", name=last.name or str(last))
            )
            add_path(label, last)
        add_grid(list(quick_places()))

        recent = [path for path in self._recent if _is_dir(path) and path != last]
        if recent:
            heading(_txt("file_browser.recent", "最近 / RECENT", "RECENT"))
            add_grid(
                [
                    (
                        _txt("file_browser.recent_item", "↺ {name}", "↺ {name}", name=path.name or str(path)),
                        path,
                    )
                    for path in recent[:MAX_RECENT]
                ]
            )

        roots = enumerate_roots()
        if roots:
            heading(_txt("file_browser.drives", "驱动器 / DRIVES", "DRIVES"))
            label_w = max(44, int(round(42 * scale)))
            columns = max(1, int((nav_inner + _GAP_X) // (label_w + _GAP_X)))
            drive_w = max(32, int((nav_inner - (columns - 1) * _GAP_X) / columns))
            for start in range(0, len(roots), columns):
                chunk = roots[start : start + columns]
                with dpg.group(horizontal=True, parent=nav):
                    for root in chunk:
                        if all(root != existing for existing in self._nav_paths):
                            self._nav_paths.append(root)
                        button = dpg.add_button(
                            label=str(root),
                            width=drive_w,
                            user_data=str(root),
                            callback=self._on_nav_click,
                        )
                        _tooltip(button, str(root))
                        try:
                            if root == self._current:
                                dpg.bind_item_theme(button, get_accent_button_theme())
                        except Exception:  # noqa: BLE001
                            pass

    def _on_nav_click(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        if user_data is None:
            return
        self.navigate(Path(str(user_data)))

    # -- navigation ------------------------------------------------------------
    def navigate(self, path: str | os.PathLike[str]) -> bool:
        """Navigate to ``path`` (absolute or relative to the current directory)."""
        return self._navigate(path, record=True)

    def _navigate(
        self,
        path: str | os.PathLike[str],
        *,
        record: bool,
        remember: bool | None = None,
    ) -> bool:
        if remember is None:
            remember = record
        try:
            target = resolve_path(path, self._current)
            entries, error = self._read_entries(target)
            if error:
                self._set_error(error)
                return False
            same = target == self._current
            if not same and record:
                self._back.append(self._current)
                self._forward.clear()
            self._current = target
            self._entries = entries
            self._render_entries()
            self._set_address(str(target))
            self._set_status(self._listing_summary())
            self._update_history_buttons()
            if remember:
                self._remember(target)
            if self._is_open and self.last_layout is not None:
                self._build_nav(self.last_layout)
            return True
        except Exception as exc:  # noqa: BLE001 - filesystem errors are user-visible
            self._set_error(
                _txt("file_browser.navigate_failed", "无法打开: {err}", "Could not open: {err}", err=exc)
            )
            return False

    def go_back(self) -> bool:
        if not self._back:
            return False
        target = self._back.pop()
        self._forward.append(self._current)
        return self._navigate(target, record=False, remember=True)

    def go_forward(self) -> bool:
        if not self._forward:
            return False
        target = self._forward.pop()
        self._back.append(self._current)
        return self._navigate(target, record=False, remember=True)

    def go_up(self) -> bool:
        parent = self._current.parent
        if parent == self._current:
            return False
        return self._navigate(parent, record=True)

    def refresh(self) -> bool:
        """Re-read the current directory without touching the history stacks."""
        return self._navigate(self._current, record=False)

    def set_address(self, path: str | os.PathLike[str]) -> None:
        """Put ``path`` in the address bar without navigating."""
        item = self.tags.get("address")
        if item is not None and dpg.does_item_exist(item):
            try:
                dpg.set_value(item, str(path))
            except Exception:  # noqa: BLE001
                pass

    def _set_address(self, text: str) -> None:
        self.set_address(text)

    def _on_address_enter(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        raw = app_data
        if not isinstance(raw, str) or not raw.strip():
            item = self.tags.get("address")
            try:
                raw = str(dpg.get_value(item)) if item is not None else ""
            except Exception:  # noqa: BLE001
                raw = ""
        if not str(raw).strip():
            self._set_error(_txt("file_browser.empty_address", "请输入路径", "Enter a path"))
            return
        self.navigate(str(raw))

    def _on_back_click(self, *args: Any) -> None:
        self.go_back()

    def _on_forward_click(self, *args: Any) -> None:
        self.go_forward()

    def _on_up_click(self, *args: Any) -> None:
        self.go_up()

    def _update_history_buttons(self) -> None:
        for key, enabled in (("back", bool(self._back)), ("forward", bool(self._forward))):
            item = self.tags.get(key)
            if item is None:
                continue
            try:
                if dpg.does_item_exist(item):
                    if enabled:
                        dpg.enable_item(item)
                    else:
                        dpg.disable_item(item)
            except Exception:  # noqa: BLE001
                pass

    # -- directory listing -----------------------------------------------------
    def _read_entries(self, folder: Path) -> tuple[list[_Entry], str]:
        try:
            if not folder.exists():
                return [], _txt(
                    "file_browser.missing", "路径不存在: {path}", "Path does not exist: {path}", path=folder
                )
            if not folder.is_dir():
                return [], _txt(
                    "file_browser.not_folder", "不是文件夹: {path}", "Not a folder: {path}", path=folder
                )
        except (OSError, RuntimeError) as exc:
            return [], _txt(
                "file_browser.inspect_failed", "无法检查路径: {err}", "Could not inspect the path: {err}", err=exc
            )

        entries: list[_Entry] = []
        try:
            with os.scandir(folder) as iterator:
                for item in iterator:
                    name = item.name
                    if not name or name.startswith("."):
                        continue
                    try:
                        is_dir = bool(item.is_dir(follow_symlinks=False))
                    except OSError:
                        is_dir = False
                    entries.append(_Entry(Path(item.path), name, is_dir))
        except PermissionError:
            return [], _txt(
                "file_browser.denied", "无权限访问: {path}", "Permission denied: {path}", path=folder
            )
        except OSError as exc:
            return [], _txt(
                "file_browser.read_failed", "无法读取文件夹: {err}", "Could not read the folder: {err}", err=exc
            )
        return entries, ""

    def _visible_entries(self) -> list[_Entry]:
        dirs = [entry for entry in self._entries if entry.is_dir]
        files: list[_Entry] = []
        if self.mode != "directory":
            extension = self._current_extension()
            for entry in self._entries:
                if entry.is_dir:
                    continue
                if self.mode == "open" and extension and entry.path.suffix.lower() != extension.lower():
                    continue
                files.append(entry)
        dirs.sort(key=lambda entry: entry.name.casefold())
        files.sort(key=lambda entry: entry.name.casefold())
        return (dirs + files)[:MAX_ENTRIES]

    def _listing_summary(self) -> str:
        visible = self._visible_entries()
        dirs = sum(1 for entry in visible if entry.is_dir)
        files = len(visible) - dirs
        return _txt(
            "file_browser.count",
            "{dirs} 个文件夹，{files} 个文件",
            "{dirs} folders, {files} files",
            dirs=dirs,
            files=files,
        )

    def _measure_row_width(self, plan: dict[str, Any] | None = None) -> int:
        """Explicit width for one list row, measured from the live list rect.

        A child window's content region is the authoritative width (it already
        accounts for the window padding and, when present, the vertical scrollbar).
        DearPyGui draws a selectable's frame around the configured width, so the
        frame padding is subtracted to make the row exactly fill the content region.
        Before the first frame - when ``get_available_content_region`` has nothing
        useful yet - the deterministic layout plan provides a conservative estimate.
        """
        listing = self.tags.get("list")
        if listing is not None and dpg.does_item_exist(listing):
            try:
                region = dpg.get_available_content_region(listing)
                if region and int(region[0]) >= 80:
                    # 8 px = the selectable's fixed frame padding.
                    return max(40, int(region[0]) - 8)
            except Exception:  # noqa: BLE001 - no viewport / not laid out yet
                pass
        active = plan if plan is not None else self.last_layout
        list_w = int(active.get("list_w", 0)) if active else 0
        if list_w <= 0:
            list_w = int(self._window_size[0] * 0.7)
        return max(40, list_w - _LIST_PAD_X - _SCROLLBAR_RESERVE - 8)

    def _relabel_entries(self, row_px: int) -> None:
        """Re-elide (and re-size) every rendered row after the list width changed."""
        if not self._entry_rows or row_px <= 0:
            return
        scale = self._ui_scale()
        label_px = max(24, row_px - _LABEL_SAFETY)
        entries = {entry.name: entry for entry in self._visible_entries()}
        changed = False
        for name, row in self._entry_rows.items():
            entry = entries.get(name)
            if entry is None:
                continue
            try:
                if dpg.does_item_exist(row):
                    dpg.configure_item(
                        row,
                        label=_row_label(entry.name, entry.is_dir, label_px, scale),
                        width=row_px,
                    )
                    changed = True
            except Exception:  # noqa: BLE001 - row vanished during close
                pass
        if changed:
            self._row_width = row_px
            self._row_label_scale = scale

    def _render_entries(self) -> None:
        listing = self.tags.get("list")
        if listing is None or not dpg.does_item_exist(listing):
            return
        for registry in self._entry_registries:
            try:
                if dpg.does_item_exist(registry):
                    dpg.delete_item(registry)
            except Exception:  # noqa: BLE001
                pass
        self._entry_registries = []
        self._entry_rows = {}
        self._selected_row = None
        self._row_width = 0
        self._row_label_scale = 0.0
        try:
            dpg.delete_item(listing, children_only=True)
        except Exception:  # noqa: BLE001
            return

        visible = self._visible_entries()
        tokens = get_tokens()
        if not visible:
            dpg.add_text(
                _txt("file_browser.empty", "空文件夹", "Empty folder"),
                parent=listing,
                color=tokens["border_l1_ctrl"],
            )
            return

        scale = self._ui_scale()
        row_px = self._measure_row_width()
        label_px = max(24, row_px - _LABEL_SAFETY)
        self._row_width = row_px
        self._row_label_scale = scale
        for index, entry in enumerate(visible):
            row_tag = f"{self._tag}_row_{index}"
            row = dpg.add_selectable(
                tag=row_tag,
                label=_row_label(entry.name, entry.is_dir, label_px, scale),
                parent=listing,
                # NOTE: ``-1`` means "fill the parent" only for *container* items.
                # A selectable is a leaf widget: a negative width reaches ImGui as a
                # negative size and clamps to a ~5 px sliver, which made every row
                # invisible.  Give the row an explicit content width and re-apply it
                # from ``_apply_layout`` whenever the list is resized.
                width=row_px,
                user_data=str(entry.path),
                callback=self._on_entry_click,
            )
            self._entry_rows[entry.name] = row
            _tooltip(row, str(entry.path))
            if entry.is_dir:
                try:
                    with dpg.item_handler_registry() as registry:
                        dpg.add_item_double_clicked_handler(
                            callback=self._on_entry_double_click, user_data=str(entry.path)
                        )
                    dpg.bind_item_handler_registry(row, registry)
                    self._entry_registries.append(registry)
                except Exception:  # noqa: BLE001 - double-click is a convenience
                    pass

        if len(visible) >= MAX_ENTRIES:
            dpg.add_text(
                _txt(
                    "file_browser.truncated",
                    "仅显示前 {n} 项，请在地址栏输入更具体的路径",
                    "Showing the first {n} entries; type a more specific path",
                    n=MAX_ENTRIES,
                ),
                parent=listing,
                color=tokens["error"],
            )

    def _on_entry_click(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        if user_data is None:
            return
        path = Path(str(user_data))
        self._select_entry(path, sender)
        if path.is_dir():
            self._set_status(
                _txt("file_browser.enter_hint", "双击进入: {name}", "Double-click to open: {name}", name=path.name)
            )
        else:
            self._set_name(path.name)
            self._set_status(_txt("file_browser.selected", "已选择: {name}", "Selected: {name}", name=path.name))

    def _on_entry_double_click(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        if user_data is None:
            return
        self.activate_entry(Path(str(user_data)))

    def _select_entry(self, path: Path, row: int | str | None = None) -> None:
        self._selected_path = path
        if self._selected_row is not None:
            try:
                if dpg.does_item_exist(self._selected_row):
                    dpg.set_value(self._selected_row, False)
            except Exception:  # noqa: BLE001
                pass
        if row is not None:
            self._selected_row = row
            try:
                dpg.set_value(row, True)
            except Exception:  # noqa: BLE001
                pass

    def activate_entry(self, entry: str | os.PathLike[str]) -> bool:
        """Activate an entry as if double-clicked (folder enters, file opens/selects)."""
        try:
            raw = Path(entry)
            target = raw if raw.is_absolute() else self._current / raw
            target = resolve_path(target, self._current)
            if target.is_dir():
                return self._navigate(target, record=True)
            if target.is_file():
                if self.mode == "open":
                    return self._deliver(target)
                self._set_name(target.name)
                self._set_status(
                    _txt("file_browser.selected", "已选择: {name}", "Selected: {name}", name=target.name)
                )
                self._select_entry(target)
                return True
            self._set_error(
                _txt("file_browser.missing", "路径不存在: {path}", "Path does not exist: {path}", path=target)
            )
            return False
        except Exception as exc:  # noqa: BLE001
            self._set_error(_txt("file_browser.activate_failed", "无法打开: {err}", "Could not open: {err}", err=exc))
            return False

    # -- accepting -------------------------------------------------------------
    def _current_extension(self) -> str:
        item = self.tags.get("ext")
        if item is not None and dpg.does_item_exist(item):
            try:
                return normalize_extension(dpg.get_value(item))
            except Exception:  # noqa: BLE001
                pass
        return self.extension

    def _name_value(self) -> str:
        item = self.tags.get("name")
        if item is not None and dpg.does_item_exist(item):
            try:
                return str(dpg.get_value(item) or "").strip()
            except Exception:  # noqa: BLE001
                pass
        return self.default_name.strip()

    def _set_name(self, name: str) -> None:
        item = self.tags.get("name")
        if item is not None and dpg.does_item_exist(item):
            try:
                dpg.set_value(item, name)
            except Exception:  # noqa: BLE001
                pass

    def accept(self) -> None:
        """Apply the bottom-bar action (save/open/select)."""
        try:
            self._accept_impl()
        except Exception as exc:  # noqa: BLE001 - never a traceback
            self._set_error(_txt("file_browser.accept_failed", "操作失败: {err}", "Action failed: {err}", err=exc))

    def _accept_impl(self) -> None:
        # Enter / the accept button are also the confirmation shortcut: while the
        # inline row is showing, they mean "overwrite" (Esc means "cancel").
        if self._pending_overwrite is not None:
            self.confirm_overwrite()
            return
        if self.mode == "directory":
            self._deliver(self._current)
            return

        raw_name = self._name_value()
        if self.mode == "open" and not raw_name:
            # "Pick the package folder": the open browser may sit *inside* a project
            # package; accepting with no name then loads its only .loom.
            only = _single_loom(self._current)
            if only is not None:
                self._deliver(only)
                return
            self._set_error(_txt("file_browser.enter_name", "请填写文件名", "Enter a file name"))
            return
        if not raw_name:
            self._set_error(_txt("file_browser.enter_name", "请填写文件名", "Enter a file name"))
            return

        target = resolve_path(raw_name, self._current)
        extension = self._current_extension()

        if self.mode == "save":
            if not target.suffix and extension:
                target = target.with_name(target.name + extension)
            if not target.parent.is_dir():
                self._set_error(
                    _txt(
                        "file_browser.parent_missing",
                        "目标文件夹不存在: {path}",
                        "Target folder does not exist: {path}",
                        path=target.parent,
                    )
                )
                return
            if self.package:
                self._accept_package(target)
                return
            if target.is_dir():
                self._set_error(
                    _txt("file_browser.is_folder", "同名文件夹已存在: {path}", "A folder with that name exists: {path}", path=target)
                )
                return
            if target.exists():
                self._ask_overwrite(target)
                return
            self._deliver(target)
            return

        # open
        if target.is_dir():
            # A project package is a folder: picking it loads its single .loom.
            only = _single_loom(target)
            if only is not None:
                self._deliver(only)
                return
            self._navigate(target, record=True)
            return
        if not target.exists() and extension and target.suffix.lower() != extension.lower():
            alternative = target.with_name(target.name + extension)
            if alternative.is_file():
                target = alternative
        if not target.exists():
            self._set_error(
                _txt("file_browser.file_missing", "文件不存在: {path}", "File does not exist: {path}", path=target)
            )
            return
        if not target.is_file():
            self._set_error(_txt("file_browser.not_file", "不是文件: {path}", "Not a file: {path}", path=target))
            return
        self._deliver(target)

    # -- project package -------------------------------------------------------
    def _accept_package(self, target: Path) -> None:
        """Accept ``<name>.loom`` as ``<name>/<name>.loom`` (a project package).

        The folder is created here (or an empty one reused); a *non-empty* folder is
        never written into without the inline confirmation.  A file occupying the
        folder name is skipped with the same `` (2)`` suffix logic the new-folder
        prompt uses.
        """
        base = target.with_suffix("") if target.suffix else target
        package_dir = self._package_dir_for(base)
        inner = package_dir / target.name
        if package_dir.exists() and not _dir_is_empty(package_dir):
            self._ask_overwrite(inner, package=True)
            return
        self._deliver(inner, package=True)

    def _package_dir_for(self, base: Path) -> Path:
        """``base`` (or ``base (2)``…) as a directory, creating it when absent.

        An existing empty directory is reused; an existing non-empty directory is
        returned untouched so the caller can ask before overwriting it.
        """
        suffix = 0
        while True:
            candidate = base if suffix == 0 else base.with_name(f"{base.name} ({suffix + 1})")
            try:
                if candidate.is_dir():
                    return candidate
                if candidate.exists():
                    suffix += 1
                    if suffix > 9999:
                        raise OSError("too many entries share that name")
                    continue
                candidate.mkdir(parents=False, exist_ok=False)
                return candidate
            except FileExistsError:
                suffix += 1
                if suffix > 9999:
                    raise OSError("too many entries share that name") from None

    # -- overwrite confirmation (inline footer row) ----------------------------
    @staticmethod
    def _overwrite_prompt_text() -> str:
        return _txt("file_browser.overwrite_prompt", "文件已存在，覆盖？", "The file already exists. Overwrite it?")

    @staticmethod
    def _overwrite_confirm_text() -> str:
        return _txt("file_browser.overwrite_replace", "覆盖 / 替换", "Overwrite / Replace")

    def _focus_overwrite_confirm(self) -> None:
        item = self.tags.get("overwrite_confirm")
        try:
            if item is not None and dpg.does_item_exist(item):
                dpg.focus_item(item)
        except Exception:  # noqa: BLE001 - no viewport / focus unavailable
            pass

    def _ask_overwrite(self, target: Path, *, package: bool = False) -> None:
        """Show the inline footer confirmation (never a nested modal window).

        DearPyGui silently hides a ``dpg.window(modal=True)`` created while another
        modal is open, so the old prompt never appeared in a real viewport.  The row
        lives inside this dialog's footer; the footer grows by one row and the dialog
        stays open until Enter (overwrite) or Esc / Cancel (keep everything typed).
        """
        self._pending_overwrite = target
        self._pending_package = bool(package)
        self._overwrite_visible = True
        row = self.tags.get("overwrite_row")
        if row is not None and dpg.does_item_exist(row):
            try:
                dpg.configure_item(row, show=True)
            except Exception:  # noqa: BLE001
                pass
        # The row lives in the fixed footer, so the footer has to grow.
        self.relayout()
        self._focus_overwrite_confirm()
        if package:
            message = _txt(
                "file_browser.overwrite_package_target",
                "工程包已存在，覆盖将写入: {path}",
                "The project package exists; overwriting writes into: {path}",
                path=target.parent,
            )
        else:
            message = _txt(
                "file_browser.overwrite_target",
                "将覆盖: {path}",
                "Will overwrite: {path}",
                path=target,
            )
        self._set_error(message)

    def _hide_overwrite_prompt(self) -> None:
        """Hide the inline row, forget the pending target and restore the layout."""
        self._overwrite_visible = False
        self._pending_overwrite = None
        self._pending_package = False
        row = self.tags.get("overwrite_row")
        if row is not None and dpg.does_item_exist(row):
            try:
                dpg.configure_item(row, show=False)
            except Exception:  # noqa: BLE001
                pass
            self.relayout()

    def confirm_overwrite(self) -> bool:
        """Confirm a pending overwrite (same path the row's button takes)."""
        target = self._pending_overwrite
        package = self._pending_package
        if target is None:
            return False
        self._hide_overwrite_prompt()
        return self._deliver(target, package=package)

    def cancel_overwrite(self) -> None:
        had_pending = self._pending_overwrite is not None
        self._hide_overwrite_prompt()
        if had_pending:
            self._set_status(_txt("file_browser.cancelled", "已取消", "Cancelled"))

    def _on_overwrite_confirm(self, *args: Any) -> None:
        self.confirm_overwrite()

    def _on_overwrite_cancel(self, *args: Any) -> None:
        self.cancel_overwrite()

    def _deliver(self, target: Path, *, package: bool | None = None) -> bool:
        try:
            final = resolve_path(target, self._current)
        except Exception:  # noqa: BLE001
            final = target
        # The accept callback runs before close(); app.py reads this flag to decide
        # between a single .loom save and a project package.
        self.accepted_package = bool(self.package if package is None else package)
        try:
            self._on_accept(final)
        except Exception as exc:  # noqa: BLE001 - visible error, dialog stays open
            self.accepted_package = False
            self._set_error(
                _txt("file_browser.callback_failed", "无法完成操作: {err}", "Could not complete the action: {err}", err=exc)
            )
            return False
        self.accepted_path = final
        self.close()
        return True

    def _on_window_close(self, *args: Any) -> None:
        """The window's X button closes the dialog (never a traceback)."""
        self.close()

    def _on_accept_click(self, *args: Any) -> None:
        self.accept()

    def _on_name_enter(self, *args: Any) -> None:
        self.accept()

    def _on_cancel_click(self, *args: Any) -> None:
        self.close()

    # -- new folder ------------------------------------------------------------
    def _new_folder_default_name(self) -> str:
        """Localized placeholder that pre-fills the inline folder-name field."""
        return _txt("file_browser.new_folder_default", "新建文件夹", "New folder")

    def _focus_new_folder_input(self) -> None:
        item = self.tags.get("new_folder_input")
        try:
            if item is not None and dpg.does_item_exist(item):
                dpg.focus_item(item)
        except Exception:  # noqa: BLE001 - no viewport / focus unavailable
            pass

    def _on_new_folder_click(self, *args: Any) -> None:
        """Top-bar button: reveal the inline name field (never a nested modal)."""
        try:
            self._show_new_folder_prompt()
        except Exception as exc:  # noqa: BLE001 - a prompt failure must not crash
            self._set_error(
                _txt("file_browser.new_folder_failed", "无法新建文件夹: {err}", "Could not create the folder: {err}", err=exc)
            )

    def _show_new_folder_prompt(self) -> None:
        """Show the inline name row, pre-filled and focused."""
        self._new_folder_visible = True
        row = self.tags.get("new_folder_row")
        if row is not None and dpg.does_item_exist(row):
            try:
                dpg.configure_item(row, show=True)
            except Exception:  # noqa: BLE001
                pass
            # The prompt row lives in the fixed top bar, so the bar has to grow.
            self.relayout()
        item = self.tags.get("new_folder_input")
        if item is not None and dpg.does_item_exist(item):
            try:
                dpg.set_value(item, self._new_folder_default_name())
            except Exception:  # noqa: BLE001
                pass
            # Focus only works once the row is visible.
            self._focus_new_folder_input()
        self._set_status(
            _txt(
                "file_browser.new_folder_prompt_hint",
                "输入名称后回车创建，Esc 取消",
                "Type a name and press Enter; Esc cancels",
            )
        )

    def _hide_new_folder_prompt(self, *, cancelled: bool = False) -> None:
        """Hide the inline name row (the footer keeps whatever message was set)."""
        self._new_folder_visible = False
        row = self.tags.get("new_folder_row")
        if row is not None and dpg.does_item_exist(row):
            try:
                dpg.configure_item(row, show=False)
            except Exception:  # noqa: BLE001
                pass
            self.relayout()
        if cancelled:
            self._set_status(_txt("file_browser.cancelled", "已取消", "Cancelled"))

    def _on_new_folder_enter(self, *args: Any) -> None:
        self.create_folder()

    def _on_new_folder_cancel(self, *args: Any) -> None:
        self._hide_new_folder_prompt(cancelled=True)

    def _on_escape_key(self, *args: Any) -> None:
        """Esc cancels the dialog (or the innermost inline prompt first).

        The inline overwrite confirmation / new-folder prompt stay modal within the
        dialog: the first Esc dismisses them, the next Esc closes the whole dialog
        without accepting anything.  No other studio shortcut runs while it is open.
        """
        if self._pending_overwrite is not None:
            self.cancel_overwrite()
            return
        if self._new_folder_visible:
            self._hide_new_folder_prompt(cancelled=True)
            return
        self.close()

    def _on_return_key(self, *args: Any) -> None:
        """Enter confirms a pending overwrite (the spec's keyboard shortcut)."""
        if self._pending_overwrite is not None:
            self.confirm_overwrite()

    def _on_package_toggle(self, sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """The footer checkbox decides whether accept writes a package or a file."""
        if app_data is None:
            item = self.tags.get("package")
            try:
                app_data = dpg.get_value(item) if item is not None else self.package
            except Exception:  # noqa: BLE001
                app_data = self.package
        self.package = bool(app_data)

    # Backwards-compatible name for callers/tests written against the old modal.
    def _open_new_folder_prompt(self) -> None:
        self._show_new_folder_prompt()

    def _validate_folder_name(self, raw: object) -> tuple[str, str]:
        """Return ``(clean_name, error)``; ``error`` is empty when the name is valid."""
        raw_text = str(raw or "")
        text = raw_text.strip()
        if not text:
            return "", _txt("file_browser.enter_folder_name", "请填写文件夹名", "Enter a folder name")
        if text != raw_text:
            return "", _txt(
                "file_browser.invalid_folder_spaces",
                "文件夹名不能以空格开头或结尾",
                "A folder name cannot start or end with a space",
            )
        if text in (".", "..") or text.startswith("."):
            return "", _txt(
                "file_browser.invalid_folder", "文件夹名不能以点开头", "A folder name cannot start with a dot"
            )
        if "/" in text or "\\" in text:
            return "", _txt(
                "file_browser.invalid_folder",
                "文件夹名不能包含路径分隔符",
                "A folder name cannot contain a path separator",
            )
        if any(ch in text for ch in '<>:"|?*') or any(ord(ch) < 32 for ch in text):
            return "", _txt(
                "file_browser.invalid_folder_chars",
                '文件夹名不能包含 < > : " | ? * 等字符',
                'A folder name cannot contain < > : " | ? *',
            )
        if text.endswith("."):
            return "", _txt(
                "file_browser.invalid_folder_dot",
                "文件夹名不能以点结尾",
                "A folder name cannot end with a dot",
            )
        return text, ""

    def _mkdir_unique(self, base: str) -> Path:
        """Create ``base`` in the current folder, suffixing `` (2)``, `` (3)`` … on collision."""
        suffix = 0
        while True:
            name = base if suffix == 0 else f"{base} ({suffix + 1})"
            target = self._current / name
            try:
                target.mkdir(parents=True, exist_ok=False)
                return target
            except FileExistsError:
                suffix += 1
                if suffix > 9999:
                    raise OSError("too many folders share that name") from None

    def create_folder(self, name: str | None = None) -> Path | None:
        """Create a folder in the current directory, refresh, select it and report it.

        The dialog stays in the current folder (like Explorer / Finder); creating a
        folder never navigates, overwrites, or closes the browser.
        """
        try:
            if name is None:
                item = self.tags.get("new_folder_input")
                if item is not None and dpg.does_item_exist(item):
                    try:
                        name = dpg.get_value(item)
                    except Exception:  # noqa: BLE001
                        name = ""
            text, error = self._validate_folder_name(name)
            if error:
                # Invalid input keeps the field open and focused for a quick fix.
                self._set_error(error)
                self._focus_new_folder_input()
                return None

            try:
                created = self._mkdir_unique(text)
            except OSError as exc:
                # Windows permission/sharing errors go to the footer verbatim.
                self._set_error(
                    _txt(
                        "file_browser.new_folder_failed",
                        "无法新建文件夹: {err}",
                        "Could not create the folder: {err}",
                        err=exc,
                    )
                )
                self._focus_new_folder_input()
                return None

            self._hide_new_folder_prompt()
            resolved = created.resolve(strict=False)
            self.refresh()
            self._select_entry(resolved, self._entry_rows.get(created.name))
            self._set_status(
                _txt("file_browser.folder_created", "已新建文件夹: {name}", "Created folder: {name}", name=created.name)
            )
            return resolved
        except Exception as exc:  # noqa: BLE001 - a filesystem surprise must stay visible
            self._set_error(
                _txt("file_browser.new_folder_failed", "无法新建文件夹: {err}", "Could not create the folder: {err}", err=exc)
            )
            return None

    # -- status ----------------------------------------------------------------
    def _set_status(self, message: str) -> None:
        self.last_error = ""
        self.status_message = message
        item = self.tags.get("status")
        if item is None or not dpg.does_item_exist(item):
            return
        try:
            dpg.set_value(item, message)
            dpg.configure_item(item, color=get_tokens()["text_secondary"])
        except Exception:  # noqa: BLE001
            pass

    def _set_error(self, message: str) -> None:
        self.last_error = message
        self.status_message = message
        item = self.tags.get("status")
        if item is None or not dpg.does_item_exist(item):
            return
        try:
            dpg.set_value(item, message)
            dpg.configure_item(item, color=get_tokens()["error"])
        except Exception:  # noqa: BLE001
            pass

    # -- remembered state ------------------------------------------------------
    def _load_state(self) -> None:
        path = _state_path()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(payload, dict):
            return
        last = payload.get("last_dir")
        if isinstance(last, str) and last.strip():
            try:
                candidate = Path(last).expanduser()
                if candidate.is_dir():
                    self._last_dir = candidate.resolve(strict=False)
            except (OSError, RuntimeError):
                pass
        recent = payload.get("recent")
        if isinstance(recent, list):
            for item in recent:
                if not isinstance(item, str) or not item.strip():
                    continue
                try:
                    candidate = Path(item).expanduser()
                    if candidate.is_dir() and candidate not in self._recent:
                        self._recent.append(candidate.resolve(strict=False))
                except (OSError, RuntimeError):
                    continue
        self._recent = self._recent[:MAX_RECENT]

    def _remember(self, folder: Path) -> None:
        try:
            resolved = folder.resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = folder
        self._last_dir = resolved
        self._recent = [resolved] + [path for path in self._recent if path != resolved]
        self._recent = self._recent[:MAX_RECENT]
        payload = {
            "last_dir": str(resolved),
            "recent": [str(path) for path in self._recent],
        }
        path = _state_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, path)
        except (OSError, ValueError):
            # Persisting the last folder is a convenience; never fail the dialog.
            pass


# ---------------------------------------------------------------------------
# Tiny widget helpers
# ---------------------------------------------------------------------------
def _tooltip(item: int | str, text: str) -> None:
    try:
        with dpg.tooltip(item):
            dpg.add_text(text)
    except Exception:  # noqa: BLE001 - tooltips are decoration only
        pass


def _elide(text: str, max_chars: int) -> str:
    text = str(text)
    if max_chars <= 1 or len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 1)] + "…"


def _nav_tip(key: str) -> str:
    return {
        "back": _txt("file_browser.tip_back", "后退", "Back"),
        "forward": _txt("file_browser.tip_forward", "前进", "Forward"),
        "up": _txt("file_browser.tip_up", "上一级", "Up one level"),
    }.get(key, "")


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except (OSError, RuntimeError):
        return False


def _dir_is_empty(folder: Path) -> bool:
    """True when ``folder`` exists and holds no entries (unreadable counts as full)."""
    try:
        with os.scandir(folder) as iterator:
            return next(iterator, None) is None
    except OSError:
        return False


def _single_loom(folder: Path) -> Path | None:
    """The only ``.loom`` directly inside ``folder``, or ``None``.

    Used by open mode: picking a project-package folder (which contains exactly one
    ``.loom`` beside ``full_model/`` / ``wind_tunnel/``) loads that project instead
    of just navigating into the folder.
    """
    try:
        if not folder.is_dir():
            return None
        found = sorted(
            entry
            for entry in folder.iterdir()
            if entry.is_file() and entry.suffix.lower() == ".loom"
        )
    except (OSError, RuntimeError):
        return None
    return found[0] if len(found) == 1 else None


def _center_window(tag: int | str, width: int, height: int, viewport: tuple[int, int]) -> None:
    vw, vh = viewport
    x = max(0, (int(vw) - int(width)) // 2)
    y = max(0, (int(vh) - int(height)) // 2)
    try:
        dpg.set_item_pos(tag, [x, y])
    except Exception:  # noqa: BLE001 - test contexts have no viewport
        pass
