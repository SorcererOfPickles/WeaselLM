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
    "slate": {
        "name": "slate",
        "bg_canvas": BG_CANVAS,
        "bg_panel": BG_PANEL,
        "bg_window": BG_WINDOW,
        "bg_card": BG_CARD,
        "border": BORDER_SUBTLE,
        "border_structural": BORDER_SUBTLE,
        # Same #FFD166 L3-active outline as Amber: selected nodes must read identically.
        "border_l3_active": (255, 209, 102, 255),
        "grid_line": GRID_LINE,
        "text_secondary": TEXT_MUTED,
        "text_primary": TEXT_PRIMARY,
        "text_black": (24, 28, 38, 255),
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
                dpg.add_theme_color(dpg.mvThemeCol_Border, tok.get("border_l1_ctrl", tok["border"]))
                dpg.add_theme_color(dpg.mvThemeCol_Separator, tok.get("border_l1_ctrl", tok["border"]))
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
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok.get("border_l2_panel", tok["border"]), category=dpg.mvThemeCat_Nodes)
                if hasattr(dpg, "mvNodeCol_NodeOutlineSelected"):
                    dpg.add_theme_color(dpg.mvNodeCol_NodeOutlineSelected, tok.get("border_l3_active", tok["accent"]), category=dpg.mvThemeCat_Nodes)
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
            dpg.add_theme_color(dpg.mvThemeCol_Border, tok.get("border_l3_active", tok["success"]))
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
            if _ACTIVE_THEME == "amber" and not shared_weight:
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok.get("border_l2_panel", tok["border"]), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_style(dpg.mvNodeStyleVar_NodeBorderThickness, 2.0, category=dpg.mvThemeCat_Nodes)
            if not shared_weight and hasattr(dpg, "mvNodeCol_NodeOutlineSelected"):
                # #FFD166 L3-active outline: the first click selects/highlights (dive = 2nd click).
                dpg.add_theme_color(
                    dpg.mvNodeCol_NodeOutlineSelected,
                    tok.get("border_l3_active", tok["accent"]),
                    category=dpg.mvThemeCat_Nodes,
                )
            if shared_weight:
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, tok["success"], category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_style(dpg.mvNodeStyleVar_NodeBorderThickness, 2.0, category=dpg.mvThemeCat_Nodes)
    return tag


def get_splitter_theme() -> int | str:
    """Nearly invisible 7px bar used as a draggable divider between right-panel sections."""
    tok = get_tokens()
    tag = f"theme_splitter_{_ACTIVE_THEME}"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, tok["bg_panel"], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tok["border_l1_ctrl"], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, tok["accent"], category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 0, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 0, category=dpg.mvThemeCat_Core)
    return tag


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
    tag = f"theme_plot_series_{_ACTIVE_THEME}_{kind}"
    if dpg.does_item_exist(tag):
        return tag
    color = tok["plot_line_primary"] if primary else tok["plot_line_secondary"]
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvLineSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, color, category=dpg.mvThemeCat_Plots)
            dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, 2.0, category=dpg.mvThemeCat_Plots)
    return tag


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
