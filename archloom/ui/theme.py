"""Centralized ArchLoom UI design system (colors, radii, spacing, typography)."""

from __future__ import annotations

import dearpygui.dearpygui as dpg

# Surface & Canvas palette (clean, low-fatigue slate)
BG_WINDOW = (26, 29, 36, 255)
BG_PANEL = (32, 36, 44, 255)
BG_CANVAS = (34, 38, 47, 255)
GRID_LINE = (50, 56, 68, 55)
BORDER_SUBTLE = (56, 63, 78, 255)
LINK_COLOR = (135, 180, 225, 210)
ARROW_COLOR = (160, 185, 215, 220)

# Typography colors
TEXT_PRIMARY = (238, 242, 248, 255)
TEXT_MUTED = (165, 175, 192, 255)
TEXT_ACCENT = (125, 195, 255, 255)
TEXT_SUCCESS = (135, 225, 155, 255)
TEXT_WARN = (245, 205, 115, 255)

# Radii & spacing
NODE_ROUNDING = 6
FRAME_ROUNDING = 5
CARD_ROUNDING = 6
WINDOW_PADDING = (10, 10)
ITEM_SPACING = (8, 6)
LINK_THICKNESS = 2.0

# Functional node title bar colors (R, G, B)
NODE_COLORS: dict[str, tuple[int, int, int]] = {
    "TokenEmbedding": (56, 116, 178),
    "Linear": (56, 116, 178),
    "RMSNorm": (68, 138, 130),
    "Attention": (192, 112, 48),
    "SwiGLU": (66, 146, 86),
    "MoE": (142, 78, 168),
    "Repeat": (176, 68, 88),
    "Add": (102, 108, 124),
    "Chunk": (48, 152, 166),
    "Unchunk": (48, 152, 166),
    "Split": (84, 128, 176),
    "Concat": (84, 128, 176),
    "Reshape": (84, 128, 176),
    "Permute": (84, 128, 176),
    "MathOp": (106, 138, 96),
    "Activation": (106, 138, 96),
    "Norm": (68, 138, 130),
    "LearnableParam": (162, 126, 62),
    "SDPA_Core": (198, 102, 46),
    "Scan_Core": (198, 102, 46),
    "TensorWrangle": (150, 74, 182),
}


def apply_global_theme() -> None:
    """Bind a clean, unified global theme to DearPyGui."""
    tag = "archloom_global_theme"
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
            dpg.add_theme_style(dpg.mvNodeStyleVar_NodeCornerRounding, NODE_ROUNDING, category=dpg.mvThemeCat_Nodes)
            dpg.add_theme_style(dpg.mvNodeStyleVar_LinkThickness, LINK_THICKNESS, category=dpg.mvThemeCat_Nodes)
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
