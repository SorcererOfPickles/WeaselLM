"""Centralized WeaselLM UI design system (colors, radii, spacing, typography)."""

from __future__ import annotations

import dearpygui.dearpygui as dpg

# Surface & Canvas palette (soft, friendly deep blue-slate for science/edu UI)
BG_WINDOW = (24, 28, 38, 255)
BG_PANEL = (32, 37, 49, 255)
BG_CANVAS = (36, 42, 56, 255)
BG_CARD = (42, 49, 66, 255)
GRID_LINE = (78, 90, 116, 80)
BORDER_SUBTLE = (62, 72, 92, 255)
LINK_COLOR = (145, 195, 245, 220)
ARROW_COLOR = (165, 195, 228, 230)

# Typography colors
TEXT_PRIMARY = (240, 244, 252, 255)
TEXT_MUTED = (172, 184, 204, 255)
TEXT_ACCENT = (132, 202, 255, 255)
TEXT_SUCCESS = (138, 230, 162, 255)
TEXT_WARN = (248, 210, 120, 255)

# Radii & spacing
NODE_ROUNDING = 8
FRAME_ROUNDING = 6
CARD_ROUNDING = 8
WINDOW_PADDING = (10, 10)
ITEM_SPACING = (8, 6)
NODE_PADDING = (10, 6)
LINK_THICKNESS = 2.2

# Functional node title bar colors (R, G, B) - brighter, friendlier contrast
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


def apply_global_theme() -> None:
    """Bind a clean, unified global theme to DearPyGui."""
    tag = "weasellm_global_theme"
    if not dpg.does_item_exist(tag):
        with dpg.theme(tag=tag):
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 6)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 6)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, FRAME_ROUNDING)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, *WINDOW_PADDING)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, *ITEM_SPACING)
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, BG_WINDOW)
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, BG_PANEL)
                dpg.add_theme_color(dpg.mvThemeCol_Border, BORDER_SUBTLE)
                dpg.add_theme_color(dpg.mvThemeCol_Text, TEXT_PRIMARY)
                dpg.add_theme_color(dpg.mvThemeCol_Button, (48, 56, 70, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (64, 76, 96, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (78, 94, 120, 255))
                # Node-editor colors also live in the global theme: some DPG builds
                # ignore per-item node themes for the grid/link colors.
                dpg.add_theme_color(dpg.mvNodeCol_GridBackground, BG_CANVAS, category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_GridLine, GRID_LINE, category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_Link, LINK_COLOR, category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_LinkHovered, (190, 225, 255, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, BG_CARD, category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, (48, 56, 76, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, (54, 64, 86, 255), category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_NodeOutline, BORDER_SUBTLE, category=dpg.mvThemeCat_Nodes)
                dpg.add_theme_color(dpg.mvNodeCol_Pin, (214, 196, 96, 255), category=dpg.mvThemeCat_Nodes)
    dpg.bind_theme(tag)


def get_soft_grid_theme() -> int | str:
    tag = "theme_soft_grid"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvNodeCol_GridBackground, BG_CANVAS, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_GridLine, GRID_LINE, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_Link, LINK_COLOR, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_NodeBackground, BG_CARD, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundHovered, (48, 56, 76, 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_NodeBackgroundSelected, (54, 64, 86, 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, NODE_ROUNDING, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodePadding, *NODE_PADDING, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_LinkThickness, LINK_THICKNESS, category=dpg.mvThemeCat_Nodes)
    return tag


def get_primary_button_theme() -> int | str:
    tag = "theme_primary_green_btn"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (46, 138, 82, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (60, 165, 100, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (38, 118, 70, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255, 255))
    return tag


def get_compact_panel_theme() -> int | str:
    """Slightly tighter spacing for dense report panels (ledger)."""
    tag = "theme_compact_panel"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 10, 8)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 3)
    return tag


def get_compact_log_theme() -> int | str:
    """Tighter padding/spacing so the narrow run-log card can show two lines."""
    tag = "theme_compact_log"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 4)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 4)
    return tag


def get_accent_button_theme() -> int | str:
    """Subtle outlined button used for in-canvas 'dive inside' actions."""
    tag = "theme_accent_btn"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (52, 68, 92, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (68, 92, 124, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (44, 58, 78, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (158, 214, 255, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (98, 138, 178, 255))
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 1)
    return tag


def get_danger_red_button_theme() -> int | str:
    tag = "theme_danger_red_btn"
    if dpg.does_item_exist(tag):
        return tag
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (185, 52, 58, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (215, 68, 74, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (155, 42, 48, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255, 255))
    return tag


def get_node_theme(node_type: str) -> int | str:
    tag = f"theme_node_{node_type}"
    if dpg.does_item_exist(tag):
        return tag
    r, g, b = NODE_COLORS.get(node_type, (90, 96, 112))
    with dpg.theme(tag=tag):
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvNodeCol_TitleBar, (r, g, b, 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_TitleBarHovered, (min(255, r + 24), min(255, g + 24), min(255, b + 24), 255), category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_color(dpg.mvNodeCol_TitleBarSelected, (min(255, r + 38), min(255, g + 38), min(255, b + 38), 255), category=dpg.mvThemeCat_Nodes)
    return tag
