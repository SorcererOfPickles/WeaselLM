"""Centralized WeaselLM UI design system (colors, radii, spacing, typography)."""

from __future__ import annotations

import itertools
import threading
from typing import Any

import dearpygui.dearpygui as dpg

# Amber Laboratory high-contrast Soyuz/BRT FUI node headers (R, G, B)
# Dark bronze / olive-amber headers paired with bright #FFD77A text and 2px #F5B82E outline.
AMBER_NODE_COLORS: dict[str, tuple[int, int, int]] = {
    "TokenEmbedding": (56, 46, 18),
    "Linear": (62, 50, 18),
    "RMSNorm": (44, 54, 30),
    "Attention": (86, 62, 18),
    "SwiGLU": (48, 60, 32),
    "MoE": (82, 48, 24),
    "Repeat": (92, 46, 24),
    "Loop": (104, 40, 46),
    "Add": (46, 44, 24),
    "Chunk": (44, 56, 34),
    "Unchunk": (44, 56, 34),
    "Split": (58, 48, 20),
    "Concat": (58, 48, 20),
    "Reshape": (58, 48, 20),
    "Permute": (58, 48, 20),
    "MathOp": (52, 58, 30),
    "Activation": (52, 58, 30),
    "Norm": (44, 54, 30),
    "LearnableParam": (76, 60, 20),
    "SDPA_Core": (94, 62, 18),
    "Scan_Core": (94, 62, 18),
    "TensorWrangle": (86, 46, 26),
}

THEME_TOKENS: dict[str, dict[str, Any]] = {
    "amber": {
        "name": "amber",
        "bg_canvas": (8, 9, 7, 255),
        "bg_panel": (18, 19, 15, 255),
        "bg_window": (8, 9, 7, 255),
        "bg_card": (18, 19, 15, 255),
        "border": (245, 184, 46, 200),
        "border_l0_grid": (48, 41, 26, 255),
        "border_l1_ctrl": (120, 96, 43, 255),
        "border_l2_panel": (217, 164, 49, 255),
        "border_l3_active": (255, 209, 102, 255),
        "border_structural": (130, 98, 28, 255),
        "grid_line": (130, 98, 28, 80),
        "text_secondary": (196, 154, 66, 255),
        "text_primary": (255, 215, 122, 255),
        "text_black": (8, 9, 7, 255),
        "accent": (245, 184, 46, 255),
        "success": (164, 181, 121, 255),
        "error": (211, 107, 73, 255),
        "link_color": (245, 184, 46, 220),
        "link_hovered": (255, 215, 122, 255),
        "arrow_color": (245, 184, 46, 240),
        "pin_color": (245, 184, 46, 255),
        "rounding": 0,
        "node_rounding": 0,
        "card_rounding": 0,
        "border_size": 1,
        "window_padding": (8, 8),
        "item_spacing": (6, 4),
        "node_padding": (8, 5),
        "link_thickness": 2.2,
        "button_bg": (28, 30, 20, 255),
        "button_hover": (48, 46, 26, 255),
        "button_active": (72, 60, 28, 255),
        "frame_bg": (14, 16, 11, 255),
        "frame_bg_hover": (28, 30, 20, 255),
        "frame_bg_active": (44, 42, 24, 255),
        "header_bg": (32, 34, 22, 255),
        "header_hover": (52, 50, 28, 255),
        "header_active": (72, 62, 30, 255),
        "node_bg_hovered": (26, 28, 19, 255),
        "node_bg_selected": (38, 36, 20, 255),
        "primary_btn_bg": (58, 70, 42, 255),
        "primary_btn_hover": (76, 92, 54, 255),
        "primary_btn_active": (46, 56, 33, 255),
        "primary_btn_text": (255, 215, 122, 255),
        "accent_btn_bg": (26, 28, 18, 255),
        "accent_btn_hover": (46, 44, 24, 255),
        "accent_btn_active": (18, 20, 13, 255),
        "accent_btn_text": (245, 184, 46, 255),
        "accent_btn_border": (196, 154, 66, 255),
        "danger_btn_bg": (146, 66, 42, 255),
        "danger_btn_hover": (178, 84, 54, 255),
        "danger_btn_active": (118, 52, 32, 255),
        "danger_btn_text": (255, 232, 180, 255),
        "plot_line_primary": (245, 184, 46, 255),
        "plot_line_secondary": (164, 181, 121, 255),
        "node_colors": AMBER_NODE_COLORS,
    },
}

_ACTIVE_THEME: str = "amber"


def set_active_theme(name: str) -> None:
    """Kept for API compatibility; WeaselLM ships a single theme (Amber Laboratory).

    The old "Classic Slate" palette was removed in RC1 so the product has one visual
    identity; passing its name is accepted but has no effect.
    """
    global _ACTIVE_THEME
    _ACTIVE_THEME = "amber"


def get_active_theme() -> str:
    """Return the active UI theme name (always ``"amber"`` in RC1)."""
    return _ACTIVE_THEME


def get_tokens() -> dict[str, Any]:
    """Return the active theme's design token dictionary."""
    return THEME_TOKENS[_ACTIVE_THEME]


# ---------------------------------------------------------------------------
# Resilient theme creation
#
# DearPyGui 2.3.1 keeps the *alias* table (checked by ``add_theme`` -> "Alias
# already exists") and the *item* table (checked by ``does_item_exist``) as two
# separate registries.  Some delete/rebuild paths leave an alias behind whose
# item is unreachable: ``does_item_exist(tag)`` is False while
# ``does_alias_exist(tag)`` is True and ``get_alias_id(tag)`` returns the dead
# id.  The old ``if dpg.does_item_exist(tag): return tag`` guard missed exactly
# that state, so ``dpg.theme(tag=tag)`` raised inside ``contextlib.__enter__``,
# its ``finally`` popped a container that had never been pushed, and the
# enclosing ``with dpg.node_editor(...)`` then died with "[1009] No container to
# pop" - taking the whole studio down.  Every theme creator below goes through
# ``_create_theme`` so a bad alias only ever costs colours.
# ---------------------------------------------------------------------------

#: requested base tag -> tag of the live theme actually created for it.
_THEME_TAG_CACHE: dict[str, str] = {}
_THEME_TAG_LOCK = threading.RLock()


def _theme_item_alive(tag: Any) -> bool:
    """``does_item_exist`` that never raises (context may be torn down)."""
    try:
        return bool(dpg.does_item_exist(tag))
    except Exception:  # noqa: BLE001 - item registry unavailable
        return False


def _theme_alias_taken(tag: str) -> bool:
    """True when DearPyGui's alias registry already owns ``tag``."""
    try:
        return bool(dpg.does_alias_exist(tag))
    except Exception:  # noqa: BLE001 - old DearPyGui without does_alias_exist
        return False


def _live_theme_tag(tag: str) -> bool:
    """True when ``tag`` resolves to an existing *theme* item."""
    if not _theme_item_alive(tag):
        return False
    try:
        return str(dpg.get_item_type(tag)).endswith("mvTheme")
    except Exception:  # noqa: BLE001 - item vanished between the two calls
        return False


def _discard_dangling_alias(tag: str) -> bool:
    """Free an alias whose item is unreachable; True when ``tag`` is usable.

    An existing item is never touched (an alias owned by a non-theme item is
    left alone so the caller falls back to a unique tag instead).  When the
    alias resolves to a dead id, that id is deleted through the alias and the
    alias entry itself is removed via ``remove_alias``.
    """
    if _theme_item_alive(tag):
        return _live_theme_tag(tag)
    if not _theme_alias_taken(tag):
        return True
    alias_id: Any = 0
    try:
        alias_id = dpg.get_alias_id(tag)
    except Exception:  # noqa: BLE001
        alias_id = 0
    if alias_id:
        try:
            dpg.delete_item(alias_id)
        except Exception:  # noqa: BLE001 - already gone
            pass
    try:
        dpg.remove_alias(tag)
    except Exception:  # noqa: BLE001 - alias already gone
        pass
    return not _theme_alias_taken(tag)


def _free_theme_tag(base: str) -> str:
    """Return ``base`` if its alias is free, else a deterministic unique tag."""
    if not _theme_alias_taken(base):
        return base
    for index in itertools.count(1):
        candidate = f"{base}__{index}"
        if not _theme_alias_taken(candidate):
            return candidate
    return base  # pragma: no cover - itertools.count never ends


def _create_theme(base_tag: str, populate: Any) -> int | str | None:
    """Create (or reuse) a theme without ever raising into the UI loop.

    ``populate(theme_id)`` adds the components/colours/styles using explicit
    ``parent=`` arguments (never the ``with dpg.theme(...)`` context manager), so
    even a surprise failure cannot unbalance DearPyGui's container stack.  The
    resolved tag (which may be a unique fallback) is cached; if no theme can be
    created at all this returns ``None`` and callers simply skip the binding.
    """
    with _THEME_TAG_LOCK:
        cached = _THEME_TAG_CACHE.get(base_tag)
        if cached and _live_theme_tag(cached):
            return cached
        if _live_theme_tag(base_tag):
            _THEME_TAG_CACHE[base_tag] = base_tag
            return base_tag
        # Recover the exact failure mode from the crash: alias registered but
        # the item behind it is gone.
        if _theme_alias_taken(base_tag) and not _theme_item_alive(base_tag):
            _discard_dangling_alias(base_tag)
        tag = _free_theme_tag(base_tag)
        for _attempt in range(4):
            if _theme_alias_taken(tag):
                tag = _free_theme_tag(base_tag)
            theme_id = None
            try:
                theme_id = dpg.add_theme(tag=tag)
            except Exception:  # noqa: BLE001 - e.g. Alias already exists
                theme_id = None
            if theme_id is None:
                # A failed add_theme may still have registered the alias.
                _discard_dangling_alias(tag)
                tag = _free_theme_tag(base_tag)
                continue
            try:
                populate(theme_id)
            except Exception:  # noqa: BLE001 - keep the partial theme: colours degrade
                pass
            _THEME_TAG_CACHE[base_tag] = tag
            return tag
        _THEME_TAG_CACHE.pop(base_tag, None)
        return None


def _theme_component(theme_id: int | str, item_type: int) -> int | str:
    """Add a theme component with an explicit parent (no context manager)."""
    return dpg.add_theme_component(item_type, parent=theme_id)


def apply_global_theme() -> None:
    """Bind a clean, unified global theme to DearPyGui based on active tokens."""
    tok = get_tokens()
    base_tag = f"weasellm_global_theme_{_ACTIVE_THEME}"

    def _populate(theme_id):
        rnd = tok["rounding"]
        comp = _theme_component(theme_id, dpg.mvAll)
        dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, rnd, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, rnd, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, rnd, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_PopupRounding, rnd, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_ScrollbarRounding, rnd, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, rnd, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_TabRounding, rnd, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_WindowBorderSize, tok["border_size"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_ChildBorderSize, tok["border_size"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, tok["border_size"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, *tok["window_padding"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, *tok["item_spacing"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_WindowBg, tok["bg_window"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ChildBg, tok["bg_panel"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_PopupBg, tok["bg_panel"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_MenuBarBg, tok["bg_panel"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Border, tok.get("border_l1_ctrl", tok["border"]), parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Separator, tok.get("border_l1_ctrl", tok["border"]), parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Text, tok["text_primary"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_TextDisabled, tok["text_secondary"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_FrameBg, tok["frame_bg"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, tok["frame_bg_hover"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, tok["frame_bg_active"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Header, tok["header_bg"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, tok["header_hover"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, tok["header_active"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_CheckMark, tok["accent"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Button, tok["button_bg"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["button_hover"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["button_active"], parent=comp)
        # Node-editor colors also live in the global theme: some DPG builds
        # ignore per-item node themes for the grid/link colors.
        dpg.add_theme_color(dpg.mvNodeCol_GridBackground, tok["bg_canvas"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_GridLine, tok["grid_line"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_Link, tok["link_color"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_LinkHovered, tok["link_hovered"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, tok["bg_card"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, tok["node_bg_hovered"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, tok["node_bg_selected"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok.get("border_l2_panel", tok["border"]), parent=comp, category=dpg.mvThemeCat_Nodes)
        if hasattr(dpg, "mvNodeCol_NodeOutlineSelected"):
            dpg.add_theme_color(dpg.mvNodeCol_NodeOutlineSelected, tok.get("border_l3_active", tok["accent"]), parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_Pin, tok["pin_color"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, tok["node_rounding"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(dpg.mvNodeStyleVar_NodePadding, *tok["node_padding"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(dpg.mvNodeStyleVar_LinkThickness, tok["link_thickness"], parent=comp, category=dpg.mvThemeCat_Nodes)
        # Plot colors
        dpg.add_theme_color(dpg.mvPlotCol_FrameBg, tok["bg_panel"], parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_color(dpg.mvPlotCol_PlotBg, tok["bg_canvas"], parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_color(dpg.mvPlotCol_PlotBorder, tok["border"], parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_color(dpg.mvPlotCol_LegendBg, tok["bg_panel"], parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_color(dpg.mvPlotCol_LegendBorder, tok["border"], parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_color(dpg.mvPlotCol_LegendText, tok["text_primary"], parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_color(dpg.mvPlotCol_TitleText, tok["text_primary"], parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_color(dpg.mvPlotCol_InlayText, tok["text_secondary"], parent=comp, category=dpg.mvThemeCat_Plots)

    tag = _create_theme(base_tag, _populate)
    if tag is None:
        return
    try:
        dpg.bind_theme(tag)
    except Exception:  # noqa: BLE001 - degraded styling must not abort startup
        pass


def get_soft_grid_theme() -> int | str:
    tok = get_tokens()
    base_tag = f"theme_soft_grid_{_ACTIVE_THEME}"

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvAll)
        dpg.add_theme_color(dpg.mvNodeCol_GridBackground, tok["bg_canvas"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_GridLine, tok["grid_line"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_Link, tok["link_color"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_LinkHovered, tok["link_hovered"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, tok["bg_card"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, tok["node_bg_hovered"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, tok["node_bg_selected"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok["border"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, tok["node_rounding"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(dpg.mvNodeStyleVar_NodePadding, *tok["node_padding"], parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(dpg.mvNodeStyleVar_LinkThickness, tok["link_thickness"], parent=comp, category=dpg.mvThemeCat_Nodes)

    return _create_theme(base_tag, _populate)


def get_primary_button_theme() -> int | str:
    tok = get_tokens()
    base_tag = f"theme_primary_green_btn_{_ACTIVE_THEME}"

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvButton)
        dpg.add_theme_color(dpg.mvThemeCol_Button, tok["primary_btn_bg"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["primary_btn_hover"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["primary_btn_active"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Text, tok["primary_btn_text"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Border, tok.get("border_l3_active", tok["success"]), parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, tok["rounding"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, tok["border_size"], parent=comp)

    return _create_theme(base_tag, _populate)


def get_node_link_theme(kind: str = "main") -> int | str:
    """Edge style: main data flow (amber) vs cross-layer residual (sage, thinner)."""
    tok = get_tokens()
    kind = "residual" if str(kind) == "residual" else "main"
    base_tag = f"theme_node_link_{kind}_{_ACTIVE_THEME}"
    if kind == "residual":
        color = tok["success"]
        hovered = (206, 222, 162, 255)
        thickness = 1.8
    else:
        color = tok["link_color"]
        hovered = tok["link_hovered"]
        thickness = tok["link_thickness"]

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvNodeLink)
        dpg.add_theme_color(dpg.mvNodeCol_Link, color, parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(dpg.mvNodeCol_LinkHovered, hovered, parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_style(
            dpg.mvNodeStyleVar_LinkThickness, thickness, parent=comp, category=dpg.mvThemeCat_Nodes
        )

    return _create_theme(base_tag, _populate)


def get_compact_panel_theme() -> int | str:
    """Slightly tighter spacing for dense report panels (ledger)."""
    base_tag = f"theme_compact_panel_{_ACTIVE_THEME}"

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvAll)
        dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 6, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 6, 3, parent=comp)

    return _create_theme(base_tag, _populate)


def get_compact_log_theme() -> int | str:
    """Tighter padding/spacing so the narrow run-log card can show two lines."""
    base_tag = f"theme_compact_log_{_ACTIVE_THEME}"

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvAll)
        dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 4, parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 6, 4, parent=comp)

    return _create_theme(base_tag, _populate)


def get_accent_button_theme() -> int | str:
    """Subtle outlined button used for in-canvas 'dive inside' actions."""
    tok = get_tokens()
    base_tag = f"theme_accent_btn_{_ACTIVE_THEME}"

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvButton)
        dpg.add_theme_color(dpg.mvThemeCol_Button, tok["accent_btn_bg"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["accent_btn_hover"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["accent_btn_active"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Text, tok["accent_btn_text"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Border, tok["accent_btn_border"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, tok["rounding"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 1, parent=comp)

    return _create_theme(base_tag, _populate)


def get_danger_button_theme() -> int | str:
    tok = get_tokens()
    base_tag = f"theme_danger_red_btn_{_ACTIVE_THEME}"

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvButton)
        dpg.add_theme_color(dpg.mvThemeCol_Button, tok["danger_btn_bg"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["danger_btn_hover"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["danger_btn_active"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Text, tok["danger_btn_text"], parent=comp)
        dpg.add_theme_color(dpg.mvThemeCol_Border, tok["error"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, tok["rounding"], parent=comp)
        dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, tok["border_size"], parent=comp)

    return _create_theme(base_tag, _populate)


def get_danger_red_button_theme() -> int | str:
    """Backwards-compatible alias for get_danger_button_theme()."""
    return get_danger_button_theme()


def get_node_theme(node_type: str, shared_weight: bool = False) -> int | str:
    tok = get_tokens()
    suffix = "_shared" if shared_weight else ""
    base_tag = f"theme_node_{_ACTIVE_THEME}_{node_type}{suffix}"
    colors_map = tok["node_colors"]
    r, g, b = colors_map.get(node_type, (78, 72, 44) if _ACTIVE_THEME == "amber" else (90, 96, 112))

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvAll)
        dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (r, g, b, 255), parent=comp, category=dpg.mvThemeCat_Nodes)
        dpg.add_theme_color(
            dpg.mvNodeCol_TitleBarHovered,
            (min(255, r + 22), min(255, g + 22), min(255, b + 20), 255),
            parent=comp,
            category=dpg.mvThemeCat_Nodes,
        )
        dpg.add_theme_color(
            dpg.mvNodeCol_TitleBarSelected,
            (min(255, r + 36), min(255, g + 34), min(255, b + 28), 255),
            parent=comp,
            category=dpg.mvThemeCat_Nodes,
        )
        dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, tok["node_rounding"], parent=comp, category=dpg.mvThemeCat_Nodes)
        if _ACTIVE_THEME == "amber" and not shared_weight:
            dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok.get("border_l2_panel", tok["border"]), parent=comp, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodeBorderThickness, 2.0, parent=comp, category=dpg.mvThemeCat_Nodes)
        if not shared_weight and hasattr(dpg, "mvNodeCol_NodeOutlineSelected"):
            # #FFD166 L3-active outline: the first click selects/highlights (dive = 2nd click).
            dpg.add_theme_color(
                dpg.mvNodeCol_NodeOutlineSelected,
                tok.get("border_l3_active", tok["accent"]),
                parent=comp,
                category=dpg.mvThemeCat_Nodes,
            )
        if shared_weight:
            dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok["success"], parent=comp, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodeBorderThickness, 2.0, parent=comp, category=dpg.mvThemeCat_Nodes)

    return _create_theme(base_tag, _populate)


def get_splitter_theme() -> int | str:
    """Nearly invisible 7px bar used as a draggable divider between right-panel sections."""
    tok = get_tokens()
    base_tag = f"theme_splitter_{_ACTIVE_THEME}"

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvButton)
        dpg.add_theme_color(dpg.mvThemeCol_Button, tok["bg_panel"], parent=comp, category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["border_l1_ctrl"], parent=comp, category=dpg.mvThemeCat_Core)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["accent"], parent=comp, category=dpg.mvThemeCat_Core)
        dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 0, parent=comp, category=dpg.mvThemeCat_Core)
        dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0, parent=comp, category=dpg.mvThemeCat_Core)
        dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 0, parent=comp, category=dpg.mvThemeCat_Core)

    return _create_theme(base_tag, _populate)


def draw_inverted_header(
    parent_tag: int | str,
    code: str,
    title: str,
    right_text: str = "",
    width: int = 380,
) -> int | str:
    """Draw a compact BRT/Soyuz-style solid #F5B82E amber header bar with #080907 black text."""
    tok = get_tokens()
    bar_h = 24
    dl = dpg.add_drawlist(width=width, height=bar_h, parent=parent_tag)
    dpg.draw_rectangle(
        (0, 0),
        (width, bar_h),
        color=tok["accent"],
        fill=tok["accent"],
        parent=dl,
    )
    left_label = f"{code} {title}".strip()
    dpg.draw_text(
        (6, 4),
        left_label,
        color=tok["text_black"],
        size=15,
        parent=dl,
    )
    if right_text:
        # Approximate character width (CJK chars ~14px, ASCII ~7.5px) for right alignment
        est_w = sum(14 if ord(ch) > 127 else 7.5 for ch in right_text)
        rx = max(190.0, width - est_w - 8.0)
        dpg.draw_text(
            (rx, 5),
            right_text,
            color=tok["text_black"],
            size=14,
            parent=dl,
        )
    return dl


def get_plot_series_theme(primary: bool = True) -> int | str:
    """Theme for Wind Tunnel plot line series."""
    tok = get_tokens()
    kind = "primary" if primary else "secondary"
    base_tag = f"theme_plot_series_{_ACTIVE_THEME}_{kind}"
    color = tok["plot_line_primary"] if primary else tok["plot_line_secondary"]

    def _populate(theme_id):
        comp = _theme_component(theme_id, dpg.mvLineSeries)
        dpg.add_theme_color(dpg.mvPlotCol_Line, color, parent=comp, category=dpg.mvThemeCat_Plots)
        dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, 2.0, parent=comp, category=dpg.mvThemeCat_Plots)

    return _create_theme(base_tag, _populate)


def draw_ermine_emblem(dl_id: int | str, cx: float, cy: float, r: float) -> None:
    """Draw a sleek, refined horizontal winter ermine silhouette matching Mustela erminea proportions."""
    sx = r * 2.6
    sy = r * 0.95

    def p(nx: float, ny: float) -> tuple[float, float]:
        return (cx + nx * sx, cy + ny * sy)

    erm_white = (255, 246, 218, 255)    # #FFF6DA ivory winter coat
    erm_warm = (242, 206, 124, 255)     # #F2CE7C soft cream-amber underside
    erm_line = (180, 140, 56, 255)      # #B48C38 crisp amber outline
    tail_tip = (20, 18, 12, 255)        # #14120C dark tip with amber outline so it reads on dark bg
    eye_col = (12, 12, 10, 255)

    # 1. Iconic black-tipped tail (left) with crisp amber hairline so it stays visible on #0E100B
    dpg.draw_polygon(
        [p(-0.98, 0.30), p(-0.76, 0.22), p(-0.75, 0.36), p(-0.95, 0.42)],
        color=erm_line, fill=tail_tip, thickness=1.0, parent=dl_id,
    )
    # Tail base (ivory-white)
    dpg.draw_polygon(
        [p(-0.76, 0.22), p(-0.38, 0.16), p(-0.36, 0.30), p(-0.75, 0.36)],
        color=erm_white, fill=erm_white, parent=dl_id,
    )

    # 2. Continuous sleek body + graceful rising neck + head
    silhouette = [
        p(-0.38, 0.16),  # hip top
        p(-0.18, 0.02),  # back arch
        p(0.18, 0.00),   # mid-back
        p(0.42, -0.22),  # neck rise
        p(0.56, -0.44),  # crown of head
        p(0.74, -0.44),  # forehead
        p(0.95, -0.26),  # pointed snout tip
        p(0.86, -0.14),  # chin
        p(0.62, -0.12),  # throat
        p(0.48, 0.20),   # chest
        p(0.32, 0.34),   # front belly
        p(-0.30, 0.34),  # rear belly
    ]
    dpg.draw_polygon(silhouette, color=erm_white, fill=erm_white, parent=dl_id)

    # Subtle warm cream underside facet for low-poly depth
    dpg.draw_polygon(
        [p(-0.30, 0.34), p(0.32, 0.34), p(0.48, 0.20), p(0.24, 0.22), p(-0.18, 0.24)],
        color=erm_warm, fill=erm_warm, parent=dl_id,
    )

    # 3. Short tucked paws (front & rear)
    dpg.draw_polygon(
        [p(0.34, 0.32), p(0.44, 0.30), p(0.48, 0.50), p(0.36, 0.50)],
        color=erm_white, fill=erm_white, parent=dl_id,
    )
    dpg.draw_polygon(
        [p(-0.22, 0.32), p(-0.10, 0.32), p(-0.08, 0.48), p(-0.20, 0.48)],
        color=erm_warm, fill=erm_warm, parent=dl_id,
    )

    # 4. Small rounded ear, dark eye, and tiny nose dot
    dpg.draw_triangle(p(0.54, -0.42), p(0.58, -0.58), p(0.66, -0.44), color=erm_warm, fill=erm_warm, parent=dl_id)
    dpg.draw_circle(p(0.75, -0.32), max(1.3, r * 0.09), color=eye_col, fill=eye_col, parent=dl_id)
    dpg.draw_circle(p(0.94, -0.24), max(1.0, r * 0.06), color=eye_col, fill=eye_col, parent=dl_id)
