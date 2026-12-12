"""Centralized WeaselLM UI design system (colors, radii, spacing, typography)."""

from __future__ import annotations

from typing import Any

import dearpygui.dearpygui as dpg

# Backwards-compatible Classic Slate module-level constants
BG_WINDOW = (24, 28, 38, 255)
BG_PANEL = (32, 37, 49, 255)
BG_CANVAS = (36, 42, 56, 255)
BG_CARD = (42, 49, 66, 255)
GRID_LINE = (78, 90, 116, 80)
BORDER_SUBTLE = (62, 72, 92, 255)
LINK_COLOR = (145, 195, 245, 220)
ARROW_COLOR = (165, 195, 228, 230)

TEXT_PRIMARY = (240, 244, 252, 255)
TEXT_MUTED = (172, 184, 204, 255)
TEXT_ACCENT = (132, 202, 255, 255)
TEXT_SUCCESS = (138, 230, 162, 255)
TEXT_WARN = (248, 210, 120, 255)

NODE_ROUNDING = 8
FRAME_ROUNDING = 6
CARD_ROUNDING = 8
WINDOW_PADDING = (10, 10)
ITEM_SPACING = (8, 6)
NODE_PADDING = (10, 6)
LINK_THICKNESS = 2.2

# Classic Slate functional node title bar colors (R, G, B)
NODE_COLORS: dict[str, tuple[int, int, int]] = {
    "TokenEmbedding": (66, 134, 202),
    "Linear": (66, 134, 202),
    "RMSNorm": (72, 158, 148),
    "Attention": (212, 126, 56),
    "SwiGLU": (74, 166, 98),
    "MoE": (158, 92, 188),
    "Repeat": (196, 82, 104),
    "Add": (112, 124, 146),
    "Chunk": (56, 168, 184),
    "Unchunk": (56, 168, 184),
    "Split": (92, 142, 194),
    "Concat": (92, 142, 194),
    "Reshape": (92, 142, 194),
    "Permute": (92, 142, 194),
    "MathOp": (118, 156, 108),
    "Activation": (118, 156, 108),
    "Norm": (72, 158, 148),
    "LearnableParam": (182, 142, 72),
    "SDPA_Core": (216, 114, 54),
    "Scan_Core": (216, 114, 54),
    "TensorWrangle": (166, 88, 198),
}

# Amber Laboratory muted olive / amber / rust instrument node headers (R, G, B)
AMBER_NODE_COLORS: dict[str, tuple[int, int, int]] = {
    "TokenEmbedding": (78, 72, 42),
    "Linear": (82, 74, 44),
    "RMSNorm": (64, 76, 52),
    "Attention": (118, 86, 38),
    "SwiGLU": (72, 84, 52),
    "MoE": (112, 72, 46),
    "Repeat": (124, 68, 44),
    "Add": (68, 66, 46),
    "Chunk": (66, 78, 54),
    "Unchunk": (66, 78, 54),
    "Split": (78, 72, 44),
    "Concat": (78, 72, 44),
    "Reshape": (78, 72, 44),
    "Permute": (78, 72, 44),
    "MathOp": (74, 82, 50),
    "Activation": (74, 82, 50),
    "Norm": (64, 76, 52),
    "LearnableParam": (106, 88, 42),
    "SDPA_Core": (126, 82, 38),
    "Scan_Core": (126, 82, 38),
    "TensorWrangle": (114, 68, 44),
}

THEME_TOKENS: dict[str, dict[str, Any]] = {
    "amber": {
        "name": "amber",
        "bg_canvas": (12, 14, 9, 255),
        "bg_panel": (24, 27, 17, 255),
        "bg_window": (12, 14, 9, 255),
        "bg_card": (24, 27, 17, 255),
        "border": (61, 56, 37, 255),
        "grid_line": (61, 56, 37, 90),
        "text_secondary": (152, 128, 71, 255),
        "text_primary": (212, 174, 85, 255),
        "accent": (242, 193, 78, 255),
        "success": (164, 181, 121, 255),
        "error": (211, 107, 73, 255),
        "link_color": (212, 174, 85, 215),
        "link_hovered": (242, 193, 78, 255),
        "arrow_color": (212, 174, 85, 230),
        "pin_color": (242, 193, 78, 255),
        "rounding": 0,
        "node_rounding": 0,
        "card_rounding": 0,
        "border_size": 1,
        "window_padding": (8, 8),
        "item_spacing": (6, 4),
        "node_padding": (8, 5),
        "link_thickness": 2.0,
        "button_bg": (32, 36, 23, 255),
        "button_hover": (48, 52, 34, 255),
        "button_active": (61, 56, 37, 255),
        "frame_bg": (18, 21, 13, 255),
        "frame_bg_hover": (32, 36, 23, 255),
        "frame_bg_active": (44, 46, 28, 255),
        "header_bg": (34, 38, 24, 255),
        "header_hover": (52, 54, 34, 255),
        "header_active": (66, 62, 38, 255),
        "node_bg_hovered": (32, 36, 23, 255),
        "node_bg_selected": (44, 46, 26, 255),
        "primary_btn_bg": (58, 70, 42, 255),
        "primary_btn_hover": (76, 92, 54, 255),
        "primary_btn_active": (46, 56, 33, 255),
        "primary_btn_text": (242, 193, 78, 255),
        "accent_btn_bg": (30, 34, 21, 255),
        "accent_btn_hover": (48, 50, 32, 255),
        "accent_btn_active": (22, 25, 16, 255),
        "accent_btn_text": (242, 193, 78, 255),
        "accent_btn_border": (152, 128, 71, 255),
        "danger_btn_bg": (146, 66, 42, 255),
        "danger_btn_hover": (178, 84, 54, 255),
        "danger_btn_active": (118, 52, 32, 255),
        "danger_btn_text": (248, 232, 192, 255),
        "plot_line_primary": (242, 193, 78, 255),
        "plot_line_secondary": (164, 181, 121, 255),
        "node_colors": AMBER_NODE_COLORS,
    },
    "slate": {
        "name": "slate",
        "bg_canvas": BG_CANVAS,
        "bg_panel": BG_PANEL,
        "bg_window": BG_WINDOW,
        "bg_card": BG_CARD,
        "border": BORDER_SUBTLE,
        "grid_line": GRID_LINE,
        "text_secondary": TEXT_MUTED,
        "text_primary": TEXT_PRIMARY,
        "accent": TEXT_ACCENT,
        "success": TEXT_SUCCESS,
        "error": (255, 105, 105, 255),
        "link_color": LINK_COLOR,
        "link_hovered": (190, 225, 255, 255),
        "arrow_color": ARROW_COLOR,
        "pin_color": (214, 196, 96, 255),
        "rounding": FRAME_ROUNDING,
        "node_rounding": NODE_ROUNDING,
        "card_rounding": CARD_ROUNDING,
        "border_size": 1,
        "window_padding": WINDOW_PADDING,
        "item_spacing": ITEM_SPACING,
        "node_padding": NODE_PADDING,
        "link_thickness": LINK_THICKNESS,
        "button_bg": (48, 56, 70, 255),
        "button_hover": (64, 76, 96, 255),
        "button_active": (78, 94, 120, 255),
        "frame_bg": (38, 44, 58, 255),
        "frame_bg_hover": (48, 56, 74, 255),
        "frame_bg_active": (58, 68, 88, 255),
        "header_bg": (44, 52, 68, 255),
        "header_hover": (58, 68, 88, 255),
        "header_active": (68, 80, 104, 255),
        "node_bg_hovered": (48, 56, 76, 255),
        "node_bg_selected": (54, 64, 86, 255),
        "primary_btn_bg": (46, 138, 82, 255),
        "primary_btn_hover": (60, 165, 100, 255),
        "primary_btn_active": (38, 118, 70, 255),
        "primary_btn_text": (255, 255, 255, 255),
        "accent_btn_bg": (52, 68, 92, 255),
        "accent_btn_hover": (68, 92, 124, 255),
        "accent_btn_active": (44, 58, 78, 255),
        "accent_btn_text": (158, 214, 255, 255),
        "accent_btn_border": (98, 138, 178, 255),
        "danger_btn_bg": (185, 52, 58, 255),
        "danger_btn_hover": (215, 68, 74, 255),
        "danger_btn_active": (155, 42, 48, 255),
        "danger_btn_text": (255, 255, 255, 255),
        "plot_line_primary": (132, 202, 255, 255),
        "plot_line_secondary": (138, 230, 162, 255),
        "node_colors": NODE_COLORS,
    },
}

_ACTIVE_THEME: str = "amber"


def set_active_theme(name: str) -> None:
    """Switch active UI theme ('amber' or 'slate')."""
    global _ACTIVE_THEME
    if name in THEME_TOKENS:
        _ACTIVE_THEME = name


def get_active_theme() -> str:
    """Return active UI theme name ('amber' or 'slate')."""
    return _ACTIVE_THEME


def get_tokens() -> dict[str, Any]:
    """Return the active theme's design token dictionary."""
    return THEME_TOKENS[_ACTIVE_THEME]


def apply_global_theme() -> None:
    """Bind a clean, unified global theme to DearPyGui based on active tokens."""
    tok = get_tokens()
    tag = f"weasellm_global_theme_{_ACTIVE_THEME}"
    if not dpg.does_item_exist(tag):
        rnd = tok["rounding"]
        with dpg.theme(tag=tag):
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, rnd)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, rnd)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, rnd)
                dpg.add_theme_style(dpg.mvStyleVar_PopupRounding, rnd)
                dpg.add_theme_style(dpg.mvStyleVar_ScrollbarRounding, rnd)
                dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, rnd)
                dpg.add_theme_style(dpg.mvStyleVar_TabRounding, rnd)
                dpg.add_theme_style(dpg.mvStyleVar_WindowBorderSize, tok["border_size"])
                dpg.add_theme_style(dpg.mvStyleVar_ChildBorderSize, tok["border_size"])
                dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, tok["border_size"])
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, *tok["window_padding"])
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, *tok["item_spacing"])
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, tok["bg_window"])
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, tok["bg_panel"])
                dpg.add_theme_color(dpg.mvThemeCol_PopupBg, tok["bg_panel"])
                dpg.add_theme_color(dpg.mvThemeCol_MenuBarBg, tok["bg_panel"])
                dpg.add_theme_color(dpg.mvThemeCol_Border, tok["border"])
                dpg.add_theme_color(dpg.mvThemeCol_Separator, tok["border"])
                dpg.add_theme_color(dpg.mvThemeCol_Text, tok["text_primary"])
                dpg.add_theme_color(dpg.mvThemeCol_TextDisabled, tok["text_secondary"])
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, tok["frame_bg"])
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, tok["frame_bg_hover"])
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, tok["frame_bg_active"])
                dpg.add_theme_color(dpg.mvThemeCol_Header, tok["header_bg"])
                dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, tok["header_hover"])
                dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, tok["header_active"])
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, tok["accent"])
                dpg.add_theme_color(dpg.mvThemeCol_Button, tok["button_bg"])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["button_hover"])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["button_active"])
                # Node-editor colors also live in the global theme: some DPG builds
                # ignore per-item node themes for the grid/link colors.
                dpg.add_theme_color(dpg.mvNodeCol_GridBackground, tok["bg_canvas"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_GridLine, tok["grid_line"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_Link, tok["link_color"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_LinkHovered, tok["link_hovered"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, tok["bg_card"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, tok["node_bg_hovered"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, tok["node_bg_selected"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok["border"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_Pin, tok["pin_color"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, tok["node_rounding"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_style(dpg.mvNodeStyleVar_NodePadding, *tok["node_padding"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_style(dpg.mvNodeStyleVar_LinkThickness, tok["link_thickness"], category=dpg.mvThemeCat_Nodes)
                # Plot colors
                dpg.add_theme_color(dpg.mvPlotCol_FrameBg, tok["bg_panel"], category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_PlotBg, tok["bg_canvas"], category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_PlotBorder, tok["border"], category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_LegendBg, tok["bg_panel"], category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_LegendBorder, tok["border"], category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_LegendText, tok["text_primary"], category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_TitleText, tok["text_primary"], category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_InlayText, tok["text_secondary"], category=dpg.mvThemeCat_Plots)
    dpg.bind_theme(tag)


def get_soft_grid_theme() -> int | str:
    tok = get_tokens()
    tag = f"theme_soft_grid_{_ACTIVE_THEME}"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvNodeCol_GridBackground, tok["bg_canvas"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_GridLine, tok["grid_line"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_Link, tok["link_color"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_LinkHovered, tok["link_hovered"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, tok["bg_card"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, tok["node_bg_hovered"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, tok["node_bg_selected"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok["border"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, tok["node_rounding"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodePadding, *tok["node_padding"], category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_LinkThickness, tok["link_thickness"], category=dpg.mvThemeCat_Nodes)
    return tag


def get_primary_button_theme() -> int | str:
    tok = get_tokens()
    tag = f"theme_primary_green_btn_{_ACTIVE_THEME}"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, tok["primary_btn_bg"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["primary_btn_hover"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["primary_btn_active"])
            dpg.add_theme_color(dpg.mvThemeCol_Text, tok["primary_btn_text"])
            dpg.add_theme_color(dpg.mvThemeCol_Border, tok["success"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, tok["rounding"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, tok["border_size"])
    return tag


def get_compact_panel_theme() -> int | str:
    """Slightly tighter spacing for dense report panels (ledger)."""
    tag = f"theme_compact_panel_{_ACTIVE_THEME}"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 6)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 6, 3)
    return tag


def get_compact_log_theme() -> int | str:
    """Tighter padding/spacing so the narrow run-log card can show two lines."""
    tag = f"theme_compact_log_{_ACTIVE_THEME}"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 4)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 6, 4)
    return tag


def get_accent_button_theme() -> int | str:
    """Subtle outlined button used for in-canvas 'dive inside' actions."""
    tok = get_tokens()
    tag = f"theme_accent_btn_{_ACTIVE_THEME}"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, tok["accent_btn_bg"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["accent_btn_hover"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["accent_btn_active"])
            dpg.add_theme_color(dpg.mvThemeCol_Text, tok["accent_btn_text"])
            dpg.add_theme_color(dpg.mvThemeCol_Border, tok["accent_btn_border"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, tok["rounding"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 1)
    return tag


def get_danger_button_theme() -> int | str:
    tok = get_tokens()
    tag = f"theme_danger_red_btn_{_ACTIVE_THEME}"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, tok["danger_btn_bg"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["danger_btn_hover"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["danger_btn_active"])
            dpg.add_theme_color(dpg.mvThemeCol_Text, tok["danger_btn_text"])
            dpg.add_theme_color(dpg.mvThemeCol_Border, tok["error"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, tok["rounding"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, tok["border_size"])
    return tag


def get_danger_red_button_theme() -> int | str:
    """Backwards-compatible alias for get_danger_button_theme()."""
    return get_danger_button_theme()


def get_node_theme(node_type: str, shared_weight: bool = False) -> int | str:
    tok = get_tokens()
    suffix = "_shared" if shared_weight else ""
    tag = f"theme_node_{_ACTIVE_THEME}_{node_type}{suffix}"
    if dpg.does_item_exist(tag):
        return tag
    colors_map = tok["node_colors"]
    r, g, b = colors_map.get(node_type, (78, 72, 44) if _ACTIVE_THEME == "amber" else (90, 96, 112))
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (r, g, b, 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(
                dpg.mvNodeCol_TitleBarHovered,
                (min(255, r + 22), min(255, g + 22), min(255, b + 20), 255),
                category=dpg.mvThemeCat_Nodes,
            )
            dpg.add_theme_color(
                dpg.mvNodeCol_TitleBarSelected,
                (min(255, r + 36), min(255, g + 34), min(255, b + 28), 255),
                category=dpg.mvThemeCat_Nodes,
            )
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, tok["node_rounding"], category=dpg.mvThemeCat_Nodes)
            if shared_weight:
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok["success"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_style(dpg.mvNodeStyleVar_NodeBorderThickness, 2.0, category=dpg.mvThemeCat_Nodes)
    return tag


def get_plot_series_theme(primary: bool = True) -> int | str:
    """Theme for Wind Tunnel plot line series."""
    tok = get_tokens()
    kind = "primary" if primary else "secondary"
    tag = f"theme_plot_series_{_ACTIVE_THEME}_{kind}"
    if dpg.does_item_exist(tag):
        return tag
    color = tok["plot_line_primary"] if primary else tok["plot_line_secondary"]
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvLineSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots)
            dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, 2.0, category=dpg.mvThemeCat_Plots)
    return tag
