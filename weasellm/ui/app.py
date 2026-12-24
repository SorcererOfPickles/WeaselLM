"""DearPyGui native desktop studio for WeaselLM (never imports torch)."""

from __future__ import annotations

import ast
import logging
import math
import os
from collections import Counter
from pathlib import Path
from typing import Callable

import dearpygui.dearpygui as dpg

from weasellm.compiler.weight_binding import BINDABLE_NODE_TYPES
from weasellm.registry.nodes import NODE_REGISTRY, resolve_node_ports
from weasellm.schema import ArchBlueprint, EdgeDef, NodeDef, NodeType
from weasellm.runtime_caps import detect_compute_backend
from weasellm.formatting import format_params
from weasellm.project import EXPORTS_DIR as PROJECT_EXPORTS_DIR
from weasellm.project import MODELS_DIR as PROJECT_MODELS_DIR
from weasellm.project import PROJECT_INDEX as PROJECT_INDEX_NAME
from weasellm.project import Project
from weasellm.ui import browser_state
from weasellm.ui.canvas import (
    canvas_center_graph_position,
    capture_live_sizes,
    clear_live_canvas,
    clear_logical_selection,
    creation_position,
    cursor_graph_position,
    edges_near_point,
    free_dangling_ui_tag,
    get_canvas_content_bounds,
    get_canvas_editor_id,
    get_canvas_origin,
    get_canvas_placement,
    get_canvas_selection_bounds,
    get_live_graph_key,
    get_selected_link_edge_ids,
    get_selected_node_ids,
    graph_nodes_and_edges,
    handle_canvas_click,
    node_graph_rects,
    render_node_canvas,
    reset_click_state,
    set_logical_selection,
    snap_to_grid,
    sync_node_positions,
    take_last_dragged_node_ids,
    wire_segments,
)
from weasellm.ui.diagram import (
    diagram_design_bounds,
    diagram_parent_size,
    diagram_selection_design_bounds,
    get_last_diagram_hit_rects,
    get_last_drawlist_geometry,
    get_last_drawlist_tag,
    get_last_module_bounds,
    render_2d_diagram,
    render_module_internals,
)
from weasellm.ui.file_browser import FileBrowserDialog
from weasellm.ui.i18n import is_en, set_lang, t
from weasellm.ui.history import PreviewUndoRedoStack
from weasellm.ui.inspector import render_inspector_panel
from weasellm.ui.ledger import render_ledger_panel
from weasellm.ui.state import (
    AppState,
    WT_COMPARE_LABELS,
    WT_COMPARE_MODES,
    WT_CANCELLED,
    WT_COMPLETED,
    WT_DEVICE_CHOICES,
    WT_DTYPE_CHOICES,
    WT_FAILED,
    WT_IDLE,
    WT_RESULT_DISK,
    WT_RUNNING,
    blueprint_hash,
    normalize_wt_status,
    split_l3_key,
    wind_tunnel_compare_label,
    wind_tunnel_compare_mode_from_label,
)
from weasellm.ui.viewport import (
    CAMERA_MAX_ZOOM,
    CANVAS_PADDING,
    DIAGRAM_MIN_ZOOM,
    MAX_ZOOM,
    MIN_ZOOM,
    NODE_EDITOR_MIN_ZOOM,
    NODE_EDITOR_MAX_ZOOM,
    ZOOM_STEP,
    Viewport,
    camera_for_bounds,
    clamp_camera_zoom,
    clamp_pan_to_bounds,
    clamp_zoom,
)
from weasellm.ui.theme import (
    apply_global_theme,
    draw_ermine_emblem,
    draw_inverted_header,
    get_accent_button_theme,
    get_active_theme,
    get_compact_log_theme,
    get_compact_panel_theme,
    get_danger_red_button_theme,
    get_plot_series_theme,
    get_primary_button_theme,
    get_splitter_theme,
    get_tokens,
)
from weasellm.ui.tutorial import TUTORIAL_STEPS, render_tutorial_banner

# Right-hand instrument column: order matters for the draggable splitters.
# The log moved into its own window (View -> System Log), like a DCC script editor;
# the freed height goes to the Wind Tunnel results panel.
SECTION_ORDER = ["inspector", "ledger", "plot"]
# The Wind Tunnel takes every pixel the log panel used to occupy: `-1` means
# "stretch to fill the remaining height of the right panel".
DEFAULT_SECTION_HEIGHTS = {"inspector": 196, "ledger": 232, "plot": -1}

#: Smallest usable height a right-panel section may be dragged to.
MIN_SECTION_HEIGHT = 90.0
#: Height assumed for a stretch section that has not been laid out/measured yet
#: (only used for clamping a drag; the live widget height wins once it exists).
STRETCH_SECTION_FALLBACK_HEIGHT = 160.0


def compute_split_drag(
    upper_height: float,
    lower_height: float,
    delta: float,
    *,
    lower_stretches: bool,
    min_height: float = MIN_SECTION_HEIGHT,
) -> tuple[float, float | None]:
    """New ``(upper, lower)`` heights for a right-panel splitter drag.

    The last section (Wind Tunnel) is created with ``height=-1`` so it fills
    whatever the panel has left.  Treating that sentinel as a real height in the
    drag math collapsed it to its minimum the first time the bottom splitter was
    touched (and left a large empty area below the fixed sections).  When the
    lower neighbour stretches, only the upper (fixed) section changes; the lower
    one keeps ``-1`` and DPG re-fills it.  ``None`` tells the caller to leave the
    lower section's stretch height untouched.
    """
    min_h = float(min_height)
    upper = max(min_h, float(upper_height))
    if lower_stretches:
        # ``lower_height`` is the measured height of the stretch section at press
        # time: it bounds how far the fixed upper section may grow.
        lower = max(min_h, float(lower_height))
        total = upper + lower
        new_upper = max(min_h, min(upper + float(delta), total - min_h))
        return new_upper, None
    lower = max(min_h, float(lower_height))
    new_upper = max(min_h, upper + float(delta))
    shift = new_upper - upper
    if lower - shift < min_h:
        shift = lower - min_h
        new_upper = upper + shift
    return new_upper, lower - shift

#: Comfortable framing ceiling for Frame Selected in the node editor.  It is *not* the
#: hard limit: every node-editor camera is clamped to
#: ``[NODE_EDITOR_MIN_ZOOM, CAMERA_MAX_ZOOM]`` (0.35 .. 4.0) in ``_install_camera``.
NODE_EDITOR_FRAME_MAX_ZOOM = 1.5

#: Existing package logger; ``WEASELLM_VIEWPORT_DEBUG=1`` raises it to DEBUG so the
#: Frame Selected / Fit All / Reset View camera can be captured from the log file.
_VIEWPORT_LOGGER = logging.getLogger("weasellm.viewport")
VIEWPORT_DEBUG_ENV = "WEASELLM_VIEWPORT_DEBUG"


def viewport_debug_enabled() -> bool:
    """True when ``WEASELLM_VIEWPORT_DEBUG`` asks for per-command camera logs."""
    return os.environ.get(VIEWPORT_DEBUG_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _fmt_bound(value, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(number):
        return "nan"
    return f"{number:.{digits}f}"


def _fmt_bounds(bounds) -> str:
    if bounds is None:
        return "None"
    return (
        f"[{_fmt_bound(bounds.min_x)}, {_fmt_bound(bounds.min_y)} .. "
        f"{_fmt_bound(bounds.max_x)}, {_fmt_bound(bounds.max_y)}]"
    )


def _fmt_number(value, digits: int = 6) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(number):
        return "nan"
    return f"{number:.{digits}f}"


def _fmt_pair(pair) -> str:
    if pair is None:
        return "(nan, nan)"
    try:
        return f"({_fmt_number(pair[0])}, {_fmt_number(pair[1])})"
    except (TypeError, ValueError, IndexError):
        return "(nan, nan)"


def viewport_debug_record(
    command: str,
    *,
    graph_bounds=None,
    selected_bounds=None,
    view_size=None,
    before: Viewport | None = None,
    after: Viewport | None = None,
) -> dict[str, object]:
    """The exact fields the viewport debug line reports (also used by tests)."""
    size = None
    if view_size is not None:
        try:
            size = (float(view_size[0]), float(view_size[1]))
        except (TypeError, ValueError, IndexError):
            size = None
    return {
        "command": str(command),
        "graph_bounds": None
        if graph_bounds is None
        else (graph_bounds.min_x, graph_bounds.min_y, graph_bounds.max_x, graph_bounds.max_y),
        "selected_bounds": None
        if selected_bounds is None
        else (selected_bounds.min_x, selected_bounds.min_y, selected_bounds.max_x, selected_bounds.max_y),
        "viewport_size": size,
        "zoom_before": None if before is None else float(before.zoom),
        "pan_before": None if before is None else (float(before.pan_x), float(before.pan_y)),
        "zoom_after": None if after is None else float(after.zoom),
        "pan_after": None if after is None else (float(after.pan_x), float(after.pan_y)),
    }


def log_viewport_camera(
    command: str,
    *,
    graph_bounds=None,
    selected_bounds=None,
    view_size=None,
    before: Viewport | None = None,
    after: Viewport | None = None,
) -> str:
    """Emit (DEBUG) one camera line: bounds, viewport size, zoom/pan before & after."""
    record = viewport_debug_record(
        command,
        graph_bounds=graph_bounds,
        selected_bounds=selected_bounds,
        view_size=view_size,
        before=before,
        after=after,
    )
    size = record["viewport_size"]
    size_text = "None" if size is None else f"{_fmt_bound(size[0], 1)}x{_fmt_bound(size[1], 1)}"
    message = (
        f"[viewport] {record['command']} "
        f"graph_bounds={_fmt_bounds(graph_bounds)} "
        f"selected_bounds={_fmt_bounds(selected_bounds)} "
        f"viewport_size={size_text} "
        f"zoom_before={_fmt_number(record['zoom_before'])} "
        f"pan_before={_fmt_pair(record['pan_before'])} "
        f"zoom_after={_fmt_number(record['zoom_after'])} "
        f"pan_after={_fmt_pair(record['pan_after'])}"
    )
    enabled = viewport_debug_enabled()
    if enabled and _VIEWPORT_LOGGER.level > logging.DEBUG:
        # The shipped log level is INFO; the env flag opts the viewport channel in.
        _VIEWPORT_LOGGER.setLevel(logging.DEBUG)
    if enabled or _VIEWPORT_LOGGER.isEnabledFor(logging.DEBUG):
        _VIEWPORT_LOGGER.debug("%s", message)
    return message



_L0_MACRO_NODES: tuple[NodeType, ...] = (
    "TokenEmbedding",
    "Repeat",
    "Loop",
    "RMSNorm",
    "Linear",
    "Chunk",
    "Unchunk",
    "Add",
    "MTP",
)


def _node_types_for_level(top_lvl: str, is_l3: bool | None = None) -> list[str]:
    """Node types offerable at a given level.

    Levels used to share one menu, so L0 offered operator-level nodes and L3 offered
    block-level ones.  Each level now has an explicit allow-list:

    * **L0** — macro architecture only (embedding, Repeat, norms, Linear, Chunk/Unchunk,
      Add, MTP).
    * **L1** — block internals (norms, Attention/MLA/MoE/SwiGLU, Add, MTP).
    * **L3** — tensor operators (L3-only registry entries + Linear).
    """
    from weasellm.registry.nodes import NODE_REGISTRY

    if top_lvl == "L0":
        return [nt for nt in _L0_MACRO_NODES if nt in NODE_REGISTRY]
    if top_lvl == "L1":
        block_types = ("RMSNorm", "Attention", "MLA", "MoE", "SwiGLU", "Add", "MTP")
        return [nt for nt in block_types if nt in NODE_REGISTRY]
    if top_lvl == "L3" or is_l3:
        return [
            nt for nt, spec in NODE_REGISTRY.items()
            if spec.category.startswith("L3_") or nt == "Linear"
        ]
    return []


def graph_error_messages(blueprint: ArchBlueprint) -> list[str]:
    """Error-level diagnostics of a *candidate* blueprint (pure; never mutates it).

    This is the existing shape-inference pipeline (``resolve_blueprint`` -> DAG ->
    ``infer_shapes_and_ledger``), used to validate an insert-on-wire before anything
    is committed.  A candidate is accepted only when it introduces no *new* error.
    """
    from weasellm.compiler.dag import analyze_dag
    from weasellm.compiler.resolve import resolve_blueprint
    from weasellm.compiler.shape_infer import infer_shapes_and_ledger

    resolved = resolve_blueprint(blueprint, proxy=False)
    dag = analyze_dag(resolved.blueprint)
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    diagnostics = list(resolved.diagnostics) + list(inferred.diagnostics)
    return [d.message for d in diagnostics if d.level == "error"]


def next_edge_id(edges) -> str:
    """First free ``e_N`` edge id for ``edges`` (the registry's naming scheme)."""
    existing = {str(e.id) for e in edges}
    idx = len(edges) + 1
    while f"e_{idx}" in existing:
        idx += 1
    return f"e_{idx}"


def remap_endpoint(endpoint: str, id_map: dict[str, str]) -> str:
    """Map a ``node:port`` endpoint onto a copied node id (``in:``/``out:`` untouched)."""
    node_id, sep, port = str(endpoint).partition(":")
    if not sep or node_id in ("in", "out"):
        return str(endpoint)
    return f"{id_map.get(node_id, node_id)}:{port}"


def plan_wire_insertion(
    blueprint: ArchBlueprint,
    graph_key: str,
    node_id: str,
    edge_id: str,
) -> tuple[dict[str, str] | None, str | None]:
    """Decide whether ``node_id`` can be spliced into one wire.

    Rewiring is ``producer -> node.<in>`` and ``node.<out> -> consumer``.  Every
    input/output port pair is tried against the *existing shape inference*; the first
    pair that adds no error diagnostic wins.  Nothing is mutated.

    Returns ``(plan, None)`` on success or ``(None, reason)`` with an actionable
    refusal reason (no ports, port already wired, shape mismatch).
    """
    nodes, edges = graph_nodes_and_edges(blueprint, graph_key)
    node = next((n for n in nodes if n.id == node_id), None)
    edge = next((e for e in edges if e.id == edge_id), None)
    if node is None or edge is None:
        return None, "找不到要插入的节点或连线"
    in_ports, out_ports = resolve_node_ports(node, blueprint.subgraphs)
    if not in_ports or not out_ports:
        return None, (
            f"{node.id} ({node.type}) 没有输入或输出端口，不能插在连线上"
            if not is_en()
            else f"{node.id} ({node.type}) has no input/output port, so it cannot sit on a wire"
        )
    used_inputs = {e.target for e in edges if e.target.split(":", 1)[0] == node_id}
    used_outputs = {e.source for e in edges if e.source.split(":", 1)[0] == node_id}
    try:
        baseline = Counter(graph_error_messages(blueprint))
    except Exception as exc:  # noqa: BLE001 - a broken graph must refuse, not crash
        return None, f"当前图无法完成形状推断: {exc}"
    first_reason: str | None = None
    for in_port in in_ports:
        if f"{node_id}:{in_port}" in used_inputs:
            continue
        for out_port in out_ports:
            if f"{node_id}:{out_port}" in used_outputs:
                continue
            candidate = blueprint.model_copy(deep=True)
            _c_nodes, candidate_edges = graph_nodes_and_edges(candidate, graph_key)
            candidate_edges[:] = [e for e in candidate_edges if e.id != edge_id]
            candidate_edges.append(
                EdgeDef(id=next_edge_id(candidate_edges), **{"from": edge.source, "to": f"{node_id}:{in_port}"})
            )
            candidate_edges.append(
                EdgeDef(id=next_edge_id(candidate_edges), **{"from": f"{node_id}:{out_port}", "to": edge.target})
            )
            try:
                added = Counter(graph_error_messages(candidate)) - baseline
            except Exception as exc:  # noqa: BLE001 - report, never guess
                first_reason = first_reason or f"形状校验无法完成: {exc}"
                continue
            if not added:
                return (
                    {
                        "source": edge.source,
                        "target": edge.target,
                        "in_port": in_port,
                        "out_port": out_port,
                    },
                    None,
                )
            if first_reason is None:
                first_reason = next(iter(added.elements()))
    if first_reason is None:
        first_reason = (
            "该节点的输入/输出端口已经连线，无法再插入"
            if not is_en()
            else "the node's ports are already wired, so it cannot be inserted"
        )
    return None, first_reason


def _load_cjk_font_if_available() -> None:
    font_candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for fp in font_candidates:
        if fp.exists():
            with dpg.font_registry():
                with dpg.font(str(fp), 16) as default_font:
                    # DearPyGui 2.3+ loads CJK ranges automatically; range hints are a no-op.
                    pass
                dpg.bind_font(default_font)
            break


def project_window_title(project_path: Path | None) -> str:
    """Return the OS window title for a project.

    The separator is deliberately ASCII: the previous em dash (``—``) reached the
    Windows title bar as GBK mojibake (``WeaselLM 鈁?...``) because the native title
    text did not survive the legacy-encoding path.  The project name itself stays
    Unicode so Chinese file names display correctly; only characters that cannot be
    encoded at all (lone surrogates) and control characters are removed.
    """
    name = project_path.name if project_path is not None else "untitled"
    clean = str(name).encode("utf-8", "replace").decode("utf-8", "replace")
    clean = "".join(ch for ch in clean if ch.isprintable()).strip()
    return f"WeaselLM - {clean or 'untitled'}"


#: Floating Tab node-palette dimensions (also used to keep it inside the viewport).
TAB_SEARCH_WIDTH = 300
TAB_SEARCH_HEIGHT = 420
POPUP_VIEWPORT_MARGIN = 8


def _clamp_popup_position(
    mouse: tuple[float, float] | list[float],
    viewport_origin: tuple[float, float],
    viewport_size: tuple[float, float],
    popup_size: tuple[float, float] = (TAB_SEARCH_WIDTH, TAB_SEARCH_HEIGHT),
    margin: float = POPUP_VIEWPORT_MARGIN,
) -> tuple[int, int]:
    """Screen position for a floating popup that keeps it fully inside the viewport.

    Prefers placing the popup down-right of the cursor.  Near the bottom it flips
    *above* the cursor (and near the right edge it flips left), then clamps to the
    viewport's inner rectangle so it can never be clipped by the window edge.
    """
    mx, my = float(mouse[0]), float(mouse[1])
    vx, vy = float(viewport_origin[0]), float(viewport_origin[1])
    vw, vh = float(viewport_size[0]), float(viewport_size[1])
    pw, ph = float(popup_size[0]), float(popup_size[1])
    left = vx + margin
    top = vy + margin
    right = max(left, vx + vw - pw - margin)
    bottom = max(top, vy + vh - ph - margin)
    x = mx if (mx + pw) <= (vx + vw - margin) else (mx - pw)
    y = my if (my + ph) <= (vy + vh - margin) else (my - ph)
    x = min(max(x, left), right)
    y = min(max(y, top), bottom)
    return int(round(x)), int(round(y))


def _viewport_client_rect() -> tuple[float, float, float, float]:
    """``(x, y, width, height)`` of the viewport client area in DPG coordinates.

    DearPyGui's mouse and window/item positions are both **client-relative** on
    Windows (``get_mouse_pos(local=False)`` returns the OS cursor minus the client
    origin; a window placed at ``[x, y]`` lands at that client point).  The client
    rect therefore starts at ``(0, 0)``; ``get_viewport_pos()`` is the OS window's
    outer rectangle and must NOT be added to either coordinate.
    """
    width = height = 0.0
    try:
        width = float(dpg.get_viewport_client_width() or 0.0)
        height = float(dpg.get_viewport_client_height() or 0.0)
    except Exception:  # noqa: BLE001
        pass
    if width <= 0.0 or height <= 0.0:
        try:
            width = float(dpg.get_viewport_width() or 0.0) if width <= 0.0 else width
            height = float(dpg.get_viewport_height() or 0.0) if height <= 0.0 else height
        except Exception:  # noqa: BLE001
            pass
    if width <= 0.0:
        width = 1680.0
    if height <= 0.0:
        height = 1000.0
    return 0.0, 0.0, width, height


def build_ui(state: AppState) -> dict[str, int | str]:
    """Construct all DearPyGui windows and widgets; returns key tags for testing."""
    _load_cjk_font_if_available()
    apply_global_theme()

    tags: dict[str, int | str] = {}
    #: The one file browser in the studio (save / open / export all share it).
    _file_browser: FileBrowserDialog | None = None
    zoom_state = {
        "value": state.graph_zoom,
        "dirty": False,
        "refresh_all": False,
        "view_size": (880.0, 620.0),
        "split": None,
        "pending_scroll": None,
    }
    section_heights = dict(DEFAULT_SECTION_HEIGHTS)
    #: Auto Layout V2 menu options (persist for the session; tags expose them to tests).
    layout_options = {"fit_after": False, "selected_only": False}

    # RC2 node editing: per-studio clipboard + undo history for derived L3 previews.
    # A derived L3 graph is not persisted in the blueprint, so its edits cannot be
    # restored by the project history (that would revert the whole project).  The
    # preview stack snapshots the SubgraphDef instead; ``preview_seen`` holds the
    # graph as of the previous refresh and is diffed to detect preview edits made by
    # *any* path (add / delete / link / inspector param edit / drag).
    node_clipboard: dict[str, object] = {
        "nodes": [],
        "edges": [],
        "graph": None,
        "anchor": (0.0, 0.0),
    }
    preview_history: dict[str, PreviewUndoRedoStack] = {}
    preview_seen: dict[str, str] = {}
    preview_restoring: set[str] = set()

    def _reset_preview_history() -> None:
        preview_history.clear()
        preview_seen.clear()
        preview_restoring.clear()

    def _resize_sections(
        upper: str,
        lower: str,
        start_upper: float,
        start_lower: float,
        delta,
    ) -> None:
        """Drag handler for the thin bars between right-panel sections."""
        dy = 0.0
        if isinstance(delta, (list, tuple)):
            if len(delta) >= 3:
                dy = float(delta[2])
            elif len(delta) >= 2:
                dy = float(delta[1])
        if lower == "log":
            new_h = max(90.0, min(start_upper + dy, 1200.0))
            section_heights[upper] = new_h
            dpg.configure_item(f"{upper}_section", height=int(new_h))
            return
        # ``section_heights`` stores ``-1`` for the stretch section (Wind Tunnel).
        # Never feed that sentinel into the drag math: the bottom splitter used to
        # turn both neighbours into tiny fixed heights and leave the panel blank.
        store_lower = section_heights.get(lower, -1)
        try:
            lower_stretches = float(store_lower) < 0.0
        except (TypeError, ValueError):
            lower_stretches = True
        new_upper, new_lower = compute_split_drag(
            start_upper,
            start_lower,
            dy,
            lower_stretches=lower_stretches,
        )
        section_heights[upper] = new_upper
        dpg.configure_item(f"{upper}_section", height=int(new_upper))
        if lower_stretches or new_lower is None:
            # The stretch section keeps height=-1 and refills the remaining panel.
            return
        section_heights[lower] = new_lower
        dpg.configure_item(f"{lower}_section", height=int(new_lower))

    def _section_start_height(name: str) -> float:
        """Height of a section at drag start, measured when it is laid out.

        The stretch section's stored height is ``-1``; its *actual* height is the
        room left for it and must be measured, otherwise the first bottom-splitter
        drag clamps the upper section against a bogus height.
        """
        try:
            measured = float(dpg.get_item_rect_size(f"{name}_section")[1])
        except Exception:  # noqa: BLE001 - not laid out yet / headless
            measured = 0.0
        if measured > 0.0:
            return measured
        stored = section_heights.get(name, -1)
        try:
            value = float(stored)
        except (TypeError, ValueError):
            value = -1.0
        return value if value > 0.0 else STRETCH_SECTION_FALLBACK_HEIGHT

    def _make_splitter(idx: int) -> None:
        bar = dpg.add_button(label="", height=7, width=-1, tag=f"splitter_{idx}")
        dpg.bind_item_theme(bar, get_splitter_theme())


    with dpg.window(
        tag="log_window",
        label="SYSTEM LOG / 系统日志",
        show=False,
        width=620,
        height=420,
        pos=[180, 160],
    ):
        with dpg.child_window(tag="log_container", height=-1, border=False):
            dpg.bind_item_theme("log_container", get_compact_log_theme())
            dpg.add_text(t("panel.log"), tag="log_title", color=get_tokens()["accent"])
            dpg.add_text(state.last_log, tag="log_text", wrap=560)

    # Lightweight multi-model Project panel: model list, rename, duplicate and
    # flat export (current / all).  Hidden until Project -> Model List is opened.
    with dpg.window(
        tag="project_window",
        label="工程 / PROJECT",
        show=False,
        width=640,
        height=540,
        pos=[160, 110],
    ):
        dpg.add_text("当前工程: (未打开)" if not is_en() else "Project: (none)", tag="project_path_text", wrap=600)
        with dpg.group(horizontal=True):
            dpg.add_button(label=t("project.new"), tag="project_new_btn", callback=lambda: _project_new_dialog())
            dpg.add_button(label=t("project.open"), tag="project_open_btn", callback=lambda: _project_open_dialog())
            dpg.add_button(
                label=t("project.add_current"),
                tag="project_add_btn",
                callback=lambda: _project_add_current(),
            )
        dpg.add_separator()
        dpg.add_text("模型列表（名称 / 参数）" if not is_en() else "Models (name / params)", tag="project_list_title")
        dpg.add_listbox(
            [],
            tag="project_model_list",
            num_items=8,
            width=-1,
            callback=lambda _s, _a: _project_refresh_detail(),
        )
        dpg.add_text("", tag="project_model_detail", wrap=600)
        dpg.add_button(
            label=t("project.open_selected"),
            tag="project_open_model_btn",
            callback=lambda: _project_open_selected(),
        )
        with dpg.group(horizontal=True):
            dpg.add_input_text(
                tag="project_rename_input",
                hint="新名称 / New name",
                width=260,
            )
            dpg.add_button(label=t("project.rename"), tag="project_rename_btn", callback=lambda: _project_rename())
            dpg.add_button(
                label=t("project.duplicate"), tag="project_duplicate_btn", callback=lambda: _project_duplicate()
            )
        with dpg.group(horizontal=True):
            dpg.add_button(
                label=t("project.export_current"),
                tag="project_export_current_btn",
                callback=lambda: _project_export_current(),
            )
            dpg.add_button(
                label=t("project.export_all"),
                tag="project_export_all_btn",
                callback=lambda: _project_export_all(),
            )

    with dpg.window(tag="main_window", label="WeaselLM Studio (v0.4.0)"):
        with dpg.menu_bar():
            with dpg.menu(label=t("menu.file"), tag="menu_file"):
                dpg.add_menu_item(label=t("file.new"), callback=lambda: _new_blank())
                dpg.add_menu_item(label=t("file.open"), callback=lambda: _open_loom())
                dpg.add_menu_item(label=t("file.save"), callback=lambda: _save_loom())
                dpg.add_menu_item(label=t("file.save_as"), callback=lambda: _save_loom_as())
                dpg.add_menu_item(label=t("file.export_png"), callback=lambda: _export_png())
                dpg.add_menu_item(
                    label="导出代码到… / Export Code to…",
                    callback=lambda: _open_export_panel(),
                )
            with dpg.menu(label=t("menu.project"), tag="menu_project"):
                dpg.add_menu_item(label=t("project.new"), callback=lambda: _project_new_dialog())
                dpg.add_menu_item(label=t("project.open"), callback=lambda: _project_open_dialog())
                dpg.add_separator()
                dpg.add_menu_item(label=t("project.models"), callback=lambda: _project_show_window())
                dpg.add_menu_item(label=t("project.add_current"), callback=lambda: _project_add_current())
                dpg.add_menu_item(label=t("project.rename"), callback=lambda: _project_show_window())
                dpg.add_menu_item(label=t("project.duplicate"), callback=lambda: _project_duplicate())
                dpg.add_separator()
                dpg.add_menu_item(
                    label=t("project.export_current"), callback=lambda: _project_export_current()
                )
                dpg.add_menu_item(label=t("project.export_all"), callback=lambda: _project_export_all())
            with dpg.menu(label=t("menu.presets"), tag="menu_presets"):
                dpg.add_menu_item(label=t("preset.llama"), callback=lambda: _switch_preset("llama"))
                dpg.add_menu_item(label=t("preset.looped"), callback=lambda: _switch_preset("looped"))
                dpg.add_menu_item(label=t("preset.moe"), callback=lambda: _switch_preset("moe"))
                dpg.add_menu_item(label=t("preset.yoco"), callback=lambda: _switch_preset("yoco"))
                dpg.add_menu_item(label=t("preset.selectively_tied"), callback=lambda: _switch_preset("selectively_tied"))
                dpg.add_menu_item(label=t("preset.photon_mod_loop"), callback=lambda: _switch_preset("photon_mod_loop"))
                dpg.add_separator()
                dpg.add_menu_item(label=t("preset.blank"), callback=lambda: _new_blank())
            with dpg.menu(label=t("menu.edit"), tag="menu_edit"):
                dpg.add_menu_item(label=t("edit.undo"), callback=lambda: _undo())
                dpg.add_menu_item(label=t("edit.redo"), callback=lambda: _redo())
                dpg.add_separator()
                dpg.add_menu_item(label=t("edit.copy_nodes"), callback=lambda: _copy_selection())
                dpg.add_menu_item(label=t("edit.paste_nodes"), callback=lambda: _paste_nodes())
                dpg.add_menu_item(
                    label=t("edit.paste_shared"),
                    callback=lambda: _paste_nodes(shared=True),
                )
                dpg.add_menu_item(label=t("edit.duplicate_nodes"), callback=lambda: _duplicate_selection())
                dpg.add_menu_item(label=t("edit.select_all"), callback=lambda: _select_all())
                dpg.add_separator()
                dpg.add_menu_item(label=t("edit.autolayout"), callback=lambda: _auto_layout("horizontal"))
                dpg.add_menu_item(label=t("edit.autolayout_vertical"), callback=lambda: _auto_layout("vertical"))
                dpg.add_menu_item(label=t("edit.autolayout_semantic"), callback=lambda: _auto_layout("semantic"))
                dpg.add_menu_item(label=t("edit.autolayout_compact"), callback=lambda: _auto_layout("compact"))
                dpg.add_menu_item(
                    label=t("edit.autolayout_fit"),
                    tag="layout_fit_after",
                    check=True,
                    default_value=False,
                    callback=lambda _s, value: layout_options.__setitem__("fit_after", bool(value)),
                )
                dpg.add_menu_item(
                    label=t("edit.autolayout_selected"),
                    tag="layout_selected_only",
                    check=True,
                    default_value=False,
                    callback=lambda _s, value: layout_options.__setitem__("selected_only", bool(value)),
                )
                dpg.add_menu_item(label=t("edit.new_block"), callback=lambda: _new_block_subgraph())
                dpg.add_menu_item(label=t("edit.copy_json"), callback=lambda: _copy_blueprint_json())
                with dpg.menu(label=t("menu.add_node"), tag="add_node_menu"):
                    pass
            with dpg.menu(label="视图" if not is_en() else "View", tag="menu_view"):
                dpg.add_menu_item(
                    label="系统日志 / System Log",
                    callback=lambda: _toggle_log_window(),
                )
                dpg.add_separator()
                dpg.add_menu_item(
                    label="适配全图 (Fit All)  [A]" if not is_en() else "Fit All  [A]",
                    callback=lambda: _viewport_command("fit"),
                )
                dpg.add_menu_item(
                    label="聚焦选中 (Frame Selected)  [F]" if not is_en() else "Frame Selected  [F]",
                    callback=lambda: _viewport_command("frame"),
                )
                dpg.add_menu_item(
                    label="重置视图 (Reset View)  [Home]" if not is_en() else "Reset View  [Home]",
                    callback=lambda: _viewport_command("reset"),
                )
                dpg.add_separator()
                dpg.add_menu_item(
                    label="缩放 100% (1:1)" if not is_en() else "Zoom 100% (1:1)",
                    callback=lambda: _apply_zoom(1.0),
                )
            with dpg.menu(label=t("menu.actions"), tag="menu_actions"):
                dpg.add_menu_item(label=t("action.export_code"),
                                  callback=lambda: _run_dry_run(verify=False))
                dpg.add_menu_item(label=t("action.dry_run"),
                                  callback=lambda: _run_dry_run(verify=True))
                dpg.add_menu_item(label=t("action.wind_tunnel"), callback=lambda: _toggle_wind_tunnel())
            with dpg.menu(label=t("menu.help"), tag="menu_help"):
                dpg.add_menu_item(label=t("help.diag_zip"), callback=lambda: _export_diag_zip())
            with dpg.menu(label=t("menu.language"), tag="menu_language"):
                dpg.add_menu_item(label="简体中文", callback=lambda: _set_lang("zh"))
                dpg.add_menu_item(label="English", callback=lambda: _set_lang("en"))
            dpg.add_spacer(tag="toolbar_spacer", width=700)
            _wt_backend = detect_compute_backend()
            btn_wt = dpg.add_button(label=t("action.wind_tunnel"), tag="btn_wind_tunnel", callback=lambda: _toggle_wind_tunnel())
            dpg.bind_item_theme(btn_wt, get_primary_button_theme())
            if not _wt_backend.wind_tunnel_available:
                dpg.configure_item("btn_wind_tunnel", enabled=False)
                with dpg.tooltip("btn_wind_tunnel"):
                    dpg.add_text(
                        "Wind Tunnel needs PyTorch; use the Full build."
                        if is_en()
                        else "风洞需要 PyTorch，请使用 Full 发行版。",
                    )
            dpg.add_button(label=t("action.export_code"), tag="btn_dry_run", callback=lambda: _run_dry_run())
            _exp_btn = dpg.add_button(label="导出到…", tag="btn_export_to", callback=lambda: _open_export_panel())
            _log_btn = dpg.add_button(label="日志 Log", tag="btn_log", callback=lambda: _toggle_log_window())

        # Left column has a fixed width (so the canvas is never squeezed) and the right
        # column stretches; the border between them stays draggable.
        with dpg.table(header_row=False, resizable=True, policy=dpg.mvTable_SizingFixedFit, borders_innerV=True, pad_outerX=False):
            # The canvas column takes all remaining width so zooming never squeezes the
            # graph into a fixed 912 px strip; the instrument column keeps a stable 420 px.
            dpg.add_table_column(init_width_or_weight=912, width_stretch=True)
            dpg.add_table_column(init_width_or_weight=420, width_fixed=True)
            with dpg.table_row():
                with dpg.child_window(tag="left_panel", width=-1, height=-1, border=False):
                    with dpg.group(tag="brand_bar_slot"):
                        pass
                    with dpg.group(horizontal=True, tag="graph_tabs_bar"):
                        pass
                    with dpg.child_window(tag="tutorial_container", width=-1, height=190, border=True, show=state.show_tutorial):
                        pass
                    with dpg.child_window(tag="canvas_container", border=False, horizontal_scrollbar=True):
                        pass

                with dpg.child_window(tag="right_panel", width=-1, height=-1, border=False):
                    # Each section: pinned amber header (never scrolls) + scrolling body.
                    # The thin bars between sections are draggable to resize them.
                    def _section_body(name: str) -> None:
                        if name == "inspector":
                            with dpg.child_window(tag="inspector_container", height=-1, border=False):
                                pass
                        elif name == "ledger":
                            with dpg.child_window(tag="ledger_container", height=-1, border=False):
                                dpg.bind_item_theme("ledger_container", get_compact_panel_theme())
                        elif name == "plot":
                            with dpg.child_window(tag="plot_container", height=-1, border=False):
                                _backend = detect_compute_backend()
                                if not _backend.wind_tunnel_available:
                                    # Lite build: keep the panel visible (never hide it) but
                                    # say plainly that the compute backend is missing.
                                    with dpg.group(tag="wt_offline_group"):
                                        dpg.add_text(
                                            "COMPUTE BACKEND NOT DETECTED"
                                            if is_en()
                                            else "未检测到计算后端",
                                            color=(245, 184, 46),
                                        )
                                        dpg.add_text(
                                            "This is the Lite build: architecture CAD, static analysis and "
                                            "code export are unaffected. Wind Tunnel needs PyTorch."
                                            if is_en()
                                            else "当前为 Lite 发行版本。架构设计、静态分析及代码导出不受影响；"
                                                 "风洞实验需要 PyTorch。",
                                            wrap=380,
                                        )
                                        dpg.add_separator()
                                        for _label, _status, _ok in _backend.status_rows():
                                            with dpg.group(horizontal=True):
                                                dpg.add_text(_label, color=(214, 210, 196))
                                                dpg.add_text(
                                                    _status,
                                                    color=(164, 181, 121) if _ok else (211, 107, 73),
                                                )
                                        dpg.add_separator()
                                        dpg.add_text(
                                            "Use the Full build to enable the built-in Wind Tunnel."
                                            if is_en()
                                            else "使用 Full 发行版以启用内置风洞实验。",
                                            color=(245, 184, 46),
                                            wrap=380,
                                        )
                                        if _backend.error:
                                            dpg.add_text(
                                                f"detail: {_backend.error}", color=(120, 96, 43), wrap=380
                                            )
                                with dpg.collapsing_header(label="Wind Tunnel Settings", tag="wt_settings_header", default_open=False):
                                    dpg.add_checkbox(
                                        label="Synthetic (Smoke Test)",
                                        default_value=state.wt_synthetic,
                                        callback=lambda _s, a: setattr(state, "wt_synthetic", bool(a)),
                                    )
                                    dpg.add_combo(
                                        label="Device",
                                        tag="wt_device_combo",
                                        items=list(WT_DEVICE_CHOICES),
                                        default_value=state.wt_device,
                                        width=150,
                                        callback=lambda _s, a: setattr(state, "wt_device", str(a)),
                                    )
                                    dpg.add_combo(
                                        label="Dtype",
                                        tag="wt_dtype_combo",
                                        items=list(WT_DTYPE_CHOICES),
                                        default_value=state.wt_dtype,
                                        width=150,
                                        callback=lambda _s, a: setattr(state, "wt_dtype", str(a)),
                                    )
                                    dpg.add_combo(
                                        label="Comparison",
                                        tag="wt_compare_combo",
                                        items=[WT_COMPARE_LABELS[mode] for mode in WT_COMPARE_MODES],
                                        default_value=WT_COMPARE_LABELS.get(state.wt_compare_mode, WT_COMPARE_LABELS["body"]),
                                        width=190,
                                        callback=lambda _s, a: setattr(
                                            state,
                                            "wt_compare_mode",
                                            wind_tunnel_compare_mode_from_label(str(a)),
                                        ),
                                    )
                                    dpg.add_checkbox(
                                        label="Equal token budget",
                                        tag="wt_equal_tokens",
                                        default_value=state.wt_equal_tokens,
                                        callback=lambda _s, a: setattr(state, "wt_equal_tokens", bool(a)),
                                    )
                                    dpg.add_checkbox(
                                        label=(
                                            "Allow non-causal experiment "
                                            "(results labelled NON-CAUSAL, PPL withheld)"
                                        ),
                                        tag="wt_allow_non_causal",
                                        default_value=state.wt_allow_non_causal,
                                        callback=lambda _s, a: setattr(
                                            state, "wt_allow_non_causal", bool(a)
                                        ),
                                    )
                                    dpg.add_input_text(
                                        label="Dataset",
                                        default_value=state.wt_dataset,
                                        callback=lambda _s, a: setattr(state, "wt_dataset", str(a)),
                                    )
                                    dpg.add_input_text(
                                        label="Dataset File",
                                        default_value=state.wt_dataset_file,
                                        callback=lambda _s, a: setattr(state, "wt_dataset_file", str(a)),
                                    )
                                    dpg.add_input_text(
                                        label="Tokenizer",
                                        tag="wt_tokenizer_input",
                                        default_value=state.wt_tokenizer,
                                        callback=lambda _s, a: setattr(state, "wt_tokenizer", str(a)),
                                    )
                                    dpg.add_input_int(
                                        label="Max Tokens",
                                        default_value=state.wt_max_tokens,
                                        min_value=128,
                                        min_clamped=True,
                                        callback=lambda _s, a: setattr(state, "wt_max_tokens", int(a)),
                                    )
                                    dpg.add_input_int(
                                        label="Seq Len",
                                        default_value=state.wt_seq_len,
                                        min_value=16,
                                        min_clamped=True,
                                        callback=lambda _s, a: setattr(state, "wt_seq_len", int(a)),
                                    )
                                    dpg.add_input_text(
                                        label="Seeds",
                                        default_value=state.wt_seeds,
                                        callback=lambda _s, a: setattr(state, "wt_seeds", str(a)),
                                    )
                                    with dpg.group(horizontal=True):
                                        dpg.add_button(
                                            label="Stop 停止",
                                            tag="btn_wt_stop",
                                            enabled=False,
                                            callback=lambda: _stop_wind_tunnel(),
                                        )
                                        dpg.add_text(
                                            "sets status CANCELLED",
                                            color=(120, 130, 110),
                                        )
                                with dpg.group(tag="wt_results_group"):
                                    pass
                                with dpg.collapsing_header(
                                    label="[05] PROXY FIDELITY", tag="wt_fidelity_header", default_open=True
                                ):
                                    with dpg.group(tag="wt_fidelity_group"):
                                        pass
                                with dpg.plot(label=t("panel.plot"), tag="wt_plot", height=-1, width=-1):
                                    dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthEast, outside=True)
                                    dpg.add_plot_axis(dpg.mvXAxis, label="", tag="wt_x_axis")
                                    with dpg.plot_axis(dpg.mvYAxis, label="", tag="wt_y_axis"):
                                        dpg.add_line_series([], [], label=t("panel.series_proxy"), tag="wt_proxy_series")
                                        dpg.add_line_series([], [], label=t("panel.series_base"), tag="wt_base_series")
                                dpg.bind_item_theme("wt_proxy_series", get_plot_series_theme(primary=True))
                                dpg.bind_item_theme("wt_base_series", get_plot_series_theme(primary=False))
                                dpg.set_axis_limits("wt_x_axis", 0.0, 20.0)
                                dpg.set_axis_limits("wt_y_axis", 0.0, 9.0)
                        # (the system log lives in its own window: see log_window)

                    for _idx, _name in enumerate(SECTION_ORDER):
                        _h = section_heights.get(_name, -1)
                        with dpg.child_window(tag=f"{_name}_section", height=_h, border=True):
                            with dpg.group(tag=f"{_name}_header_slot"):
                                pass
                            _section_body(_name)
                        if _idx < len(SECTION_ORDER) - 1:
                            _make_splitter(_idx)

    def _select_layer(l_idx: int) -> None:
        if l_idx == -10:  # toggle MTP heads
            for n in state.blueprint.graph.nodes:
                if n.type == "MTP":
                    n.params["weight"] = 0.0 if float(n.params.get("weight", 0.0)) > 0 else 0.3
            state.recompute()
            zoom_state["refresh_all"] = True
            return
        if l_idx == -11:  # toggle MoD capacity on the repeat node
            for n in state.blueprint.graph.nodes:
                if n.type == "Repeat":
                    n.params["mod_capacity"] = 1.0 if float(n.params.get("mod_capacity", 1.0)) < 1.0 else 0.5
            state.recompute()
            zoom_state["refresh_all"] = True
            return
        _sync_positions_now()
        state.selected_layer = l_idx
        sg_target = state.subgraph_for_layer(l_idx)
        state.dive_into("L1", sg_target)
        _enter_graph_view()
        zoom_state["refresh_all"] = True

    def _enter_graph_view() -> None:
        """A new graph keeps the zoom level but starts centred (no stale pan)."""
        state.reset_pan()
        reset_click_state()
        zoom_state["dirty"] = True

    def _dive_into_l1(sg_id: str) -> None:
        if sg_id in state.blueprint.subgraphs:
            _sync_positions_now()
            state.dive_into("L1", sg_id)
            _enter_graph_view()
            zoom_state["refresh_all"] = True

    def _dive_into_module(mod_id: str) -> None:
        _sync_positions_now()
        state.dive_into("L2", mod_id)
        _enter_graph_view()
        zoom_state["refresh_all"] = True

    def _dive_into_l3(mod_id: str) -> None:
        _sync_positions_now()
        state.dive_into("L3", mod_id)
        _enter_graph_view()
        zoom_state["refresh_all"] = True

    def _check_wrangle_syntax(init_code: str, fwd_code: str) -> tuple[bool, str]:
        for label, code in (("init_code", init_code), ("forward_code", fwd_code)):
            src = code.strip()
            if not src:
                continue
            try:
                ast.parse(src)
            except SyntaxError as exc:
                return False, f"语法错误 ({label} L{exc.lineno}): {exc.msg}"
        return True, "语法有效"

    # ------------------------------------------------------------------
    # Viewport helpers (graph space is never mutated here)
    # ------------------------------------------------------------------
    def _ctrl_down() -> bool:
        return bool(dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl))

    def _shift_down() -> bool:
        return bool(dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift))

    def _alt_down() -> bool:
        return bool(dpg.is_key_down(dpg.mvKey_LAlt) or dpg.is_key_down(dpg.mvKey_RAlt))

    def _panel_size(tag: str) -> tuple[float, float] | None:
        """Measured size of a layout item, or ``None`` when the layout is not ready."""
        try:
            size = dpg.get_item_rect_size(tag)
        except Exception:  # noqa: BLE001 - item not created yet
            return None
        if not size:
            return None
        try:
            width, height = float(size[0]), float(size[1])
        except (TypeError, ValueError, IndexError):
            return None
        if width <= 0.0 or height <= 0.0:
            return None
        return width, height

    def _canvas_view_size() -> tuple[float, float]:
        """Visible canvas area, measured from the layout instead of the camera.

        The canvas container is **never** resized by the camera any more: the node
        editor and the drawlist both fill it, so its rect is a stable, zoom-independent
        viewport size.  That is what breaks the old resize <-> camera feedback loop
        (a zoomed canvas used to report its own enlarged size back as "the window").

        A measurement wider/taller than the left panel can only be the legacy layout
        left over from that bug, so it is clamped back to the panel instead of being
        trusted - the next render restores the container to "fill" anyway.
        """
        measured = _panel_size("canvas_container")
        if measured is not None and measured[0] > 320.0 and measured[1] > 240.0:
            width, height = measured
            panel = _panel_size("left_panel")
            if panel is not None:
                width = min(width, panel[0])
                height = min(height, panel[1])
            size = (width, height)
            zoom_state["view_size"] = size
            return size
        try:
            client_w = float(dpg.get_viewport_client_width())
            client_h = float(dpg.get_viewport_client_height())
        except Exception:
            client_w = client_h = 0.0
        right_w = 420.0
        try:
            measured = float(dpg.get_item_rect_size("right_panel")[0])
            if measured > 200.0:
                right_w = measured
        except Exception:
            pass
        origin = get_canvas_origin()
        if client_w > 320.0 and client_h > 240.0 and origin is not None:
            size = (
                max(360.0, client_w - right_w - origin[0] - 12.0),
                max(240.0, client_h - origin[1] - 12.0),
            )
            zoom_state["view_size"] = size
            return size
        cached = zoom_state.get("view_size") or (880.0, 620.0)
        return float(cached[0]), float(cached[1])

    def _canvas_rect_min() -> tuple[float, float] | None:
        # Child windows have no rect_min state in DPG 2.3; the canvas origin is
        # calibrated from the live nodes (rect_min - pos) by weasellm.ui.canvas.
        origin = get_canvas_origin()
        if origin is not None:
            return origin
        try:
            rmin = dpg.get_item_rect_min("canvas_container")
        except Exception:
            return None
        if not rmin:
            return None
        return float(rmin[0]), float(rmin[1])

    def _browser_window_tag() -> int | str | None:
        """Tag of the live file-browser window, if one is open."""
        browser = _file_browser
        if browser is None or not browser.is_open:
            return None
        return browser.window_tag

    def _file_dialog_open() -> bool:
        """True while the modal in-app file browser owns the keyboard / mouse.

        The dialog registers its own Esc/Enter handlers on a private registry; every
        global studio shortcut and canvas input handler must stand down until it
        closes, otherwise TAB opens the node palette over the dialog and keys like
        F/A/L/Home/U/Delete/Ctrl+Z mutate the drawing behind the modal.
        """
        browser = _file_browser
        if browser is not None and getattr(browser, "is_open", False):
            return True
        # Also trust the live DearPyGui modal window even if a dialog instance was
        # replaced by a test/fixture but its window is still shown.
        tag = _browser_window_tag()
        if tag is None and browser is not None:
            tag = getattr(browser, "window_tag", None)
        if tag is not None:
            try:
                if dpg.does_item_exist(tag):
                    cfg = dpg.get_item_configuration(tag)
                    if cfg.get("show") and cfg.get("modal"):
                        return True
            except Exception:  # noqa: BLE001 - torn-down dialog / no context
                pass
        return False

    def _item_rect(tag) -> tuple[float, float, float, float] | None:
        """Absolute viewport rect ``(x1, y1, x2, y2)`` of an item, or ``None``."""
        try:
            item_state = dpg.get_item_state(tag)
            rmin = item_state.get("rect_min") or item_state.get("pos")
            rsize = item_state.get("rect_size")
        except Exception:  # noqa: BLE001 - stale tag / layout not ready
            return None
        if not rmin or not rsize:
            return None
        try:
            x, y = float(rmin[0]), float(rmin[1])
            w, h = float(rsize[0]), float(rsize[1])
        except (TypeError, ValueError, IndexError):
            return None
        if w <= 0.0 or h <= 0.0:
            return None
        return x, y, x + w, y + h

    def _point_in_rect(pos, rect: tuple[float, float, float, float] | None) -> bool:
        if rect is None or not pos:
            return False
        x, y = float(pos[0]), float(pos[1])
        return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]

    def _overlay_under_mouse(pos) -> bool:
        """A popup/floating window that must keep the wheel and clicks for itself."""
        overlays = ["log_window", "canvas_context_menu", "diagram_context_menu", "tab_search_popup"]
        browser_tag = _browser_window_tag()
        if browser_tag is not None:
            overlays.append(browser_tag)
        for overlay in overlays:
            try:
                if not dpg.does_item_exist(overlay):
                    continue
                if not dpg.get_item_configuration(overlay).get("show"):
                    continue
            except Exception:  # noqa: BLE001 - a torn-down popup is not hovered
                continue
            # A window's own "hovered" flag is false while a child widget is under the
            # cursor (the file browser is all children), so the rectangle is checked too.
            if _point_in_rect(pos, _item_rect(overlay)):
                return True
            try:
                if dpg.is_item_hovered(overlay):
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False

    def _canvas_hover_tags() -> list[int | str]:
        """The widgets that actually receive input inside the canvas container.

        ``is_item_hovered("canvas_container")`` is false whenever the cursor is over a
        *child* of the container: the node editor, a node inside it, or the L0/L2
        drawlist.  The parent's hover state alone therefore looked like "the pointer is
        not on the canvas" and blocked wheel zoom and double-click dive.
        """
        tags: list[int | str] = ["canvas_container"]
        for getter in (get_canvas_editor_id, get_last_drawlist_tag):
            try:
                tag = getter()
            except Exception:  # noqa: BLE001 - no live canvas yet
                tag = None
            if tag is not None:
                tags.append(tag)
        tags.append("l3_editor_wrap")
        return tags

    def _canvas_widget_rect() -> tuple[float, float, float, float] | None:
        """Rect of the live node editor / drawlist (the container has no rect in DPG)."""
        for tag in _canvas_hover_tags():
            if tag == "canvas_container":
                continue
            rect = _item_rect(tag)
            if rect is not None:
                return rect
        return None

    def _mouse_over_canvas() -> bool:
        """True when the cursor is genuinely over the graph canvas.

        Floats (the system log, menus, the file browser) are checked first because they
        can sit on top of the canvas; then the canvas *children* are asked, since a
        child window does not report itself hovered while a child is under the cursor.
        The older geometry test remains as a fallback for builds without a hover API.
        """
        if _file_dialog_open():
            return False
        pos = dpg.get_mouse_pos(local=False)
        if not pos:
            return False
        x, y = float(pos[0]), float(pos[1])
        try:
            if _overlay_under_mouse(pos):
                return False
            # The right-hand panels are never the canvas, even when a zoomed drawlist
            # is logically wider than its clipped container.
            right_w = 420.0
            try:
                measured = float(dpg.get_item_rect_size("right_panel")[0])
                if measured > 200.0:
                    right_w = measured
            except Exception:  # noqa: BLE001
                pass
            try:
                client_w = float(dpg.get_viewport_client_width())
            except Exception:  # noqa: BLE001
                client_w = 0.0
            if y < 96.0 or x < 0.0 or (client_w > 0.0 and x > client_w - right_w - 4.0):
                return False

            for tag in _canvas_hover_tags():
                if not dpg.does_item_exist(tag):
                    continue
                if dpg.is_item_hovered(tag):
                    return True
            # Nothing reports hover, but inside the canvas widget is still the canvas
            # (some DPG builds only flag the parent or the drawlist, not both).
            if _point_in_rect(pos, _canvas_widget_rect()):
                return True
            if dpg.does_item_exist("canvas_container"):
                return False
        except Exception:  # noqa: BLE001 - older DPG builds: fall back to geometry
            pass
        origin = _canvas_rect_min()
        if origin is not None:
            w, h = _canvas_view_size()
            if 0.0 <= x - origin[0] <= w and 0.0 <= y - origin[1] <= h:
                return True
            # The drawing can be larger than the visible area (scrolled), so fall
            # back to the column test instead of rejecting the event.
        return True

    def _canvas_anchor() -> tuple[float, float]:
        """Mouse position in canvas-local viewport space (falls back to the canvas centre)."""
        w, h = _canvas_view_size()
        pos = dpg.get_mouse_pos(local=False)
        rmin = _canvas_rect_min()
        if pos and rmin is not None:
            x, y = float(pos[0]) - rmin[0], float(pos[1]) - rmin[1]
            if -6.0 <= x <= w + 64.0 and -6.0 <= y <= h + 64.0:
                return x, y
        return w / 2.0, h / 2.0

    def _current_graph_key() -> str | None:
        top_lvl, top_id = state.nav_stack[-1]
        if top_lvl == "L0":
            return "root" if state.l0_edit_mode else None
        if top_lvl == "L3":
            return f"L3:{top_id}"
        if top_lvl == "L1":
            return top_id
        return None

    def _current_view_kind() -> str:
        """``graph`` (node editor), ``diagram`` (L0 tower) or ``module`` (L2 drawlist)."""
        top_lvl = state.nav_stack[-1][0]
        if top_lvl == "L0":
            return "graph" if state.l0_edit_mode else "diagram"
        if top_lvl in ("L1", "L3"):
            return "graph"
        return "module"

    def _remove_ui_tag(tag: str) -> bool:
        """Delete a top-level popup/handler by tag and free any dangling alias."""
        try:
            if dpg.does_item_exist(tag):
                dpg.delete_item(tag)
        except Exception:  # noqa: BLE001 - already gone / mid-rebuild
            pass
        try:
            return bool(free_dangling_ui_tag(tag))
        except Exception:  # noqa: BLE001
            return True

    # ---- floating Tab node palette (created once, show/hide; never deleted while
    # the studio is running unless the caller explicitly removes the tag) --------
    _TAB_SEARCH_WINDOW = "tab_search_window"
    _TAB_SEARCH_STATE: dict[str, object] = {
        "mouse": None,
        "anchor": None,
        "options": [],
        "top_lvl": "",
    }

    def _tab_search_is_open() -> bool:
        """True when the persistent palette window is shown and its alias is live."""
        try:
            if not dpg.does_item_exist(_TAB_SEARCH_WINDOW):
                return False
            if not bool(dpg.get_item_configuration(_TAB_SEARCH_WINDOW).get("show")):
                return False
            return bool(dpg.does_item_exist("tab_search_popup"))
        except Exception:  # noqa: BLE001 - context torn down / mid-rebuild
            return False

    def _tab_search_rect() -> tuple[float, float, float, float] | None:
        try:
            if not dpg.does_item_exist(_TAB_SEARCH_WINDOW):
                return None
            if not bool(dpg.get_item_configuration(_TAB_SEARCH_WINDOW).get("show")):
                return None
            pos = dpg.get_item_pos(_TAB_SEARCH_WINDOW)
            if not pos:
                return None
            x, y = float(pos[0]), float(pos[1])
            return x, y, x + float(TAB_SEARCH_WIDTH), y + float(TAB_SEARCH_HEIGHT)
        except Exception:  # noqa: BLE001
            return None

    def _point_in_tab_search(pos) -> bool:
        rect = _tab_search_rect()
        if rect is None or not pos:
            return False
        try:
            x, y = float(pos[0]), float(pos[1])
        except (TypeError, ValueError, IndexError):
            return False
        return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]

    def _cursor_over_tab_search() -> bool:
        try:
            return _point_in_tab_search(dpg.get_mouse_pos(local=False))
        except Exception:  # noqa: BLE001
            return False

    def _ensure_tab_search_alias() -> bool:
        """Add the public ``tab_search_popup`` alias while the palette is shown.

        The item itself lives under the internal ``tab_search_window`` tag and is
        created once; the public alias is removed on close so existing callers/tests
        that treat ``does_item_exist("tab_search_popup")`` as "palette visible" keep
        working, without deleting/recreating widgets during callbacks.
        """
        try:
            win_id = dpg.get_alias_id(_TAB_SEARCH_WINDOW)
            if dpg.does_alias_exist("tab_search_popup"):
                same = False
                try:
                    same = dpg.get_alias_id("tab_search_popup") == win_id
                except Exception:  # noqa: BLE001 - dangling alias
                    same = False
                if not same:
                    try:
                        dpg.remove_alias("tab_search_popup")
                    except Exception:  # noqa: BLE001
                        pass
            if not dpg.does_alias_exist("tab_search_popup"):
                dpg.add_alias("tab_search_popup", win_id)
            return bool(dpg.does_item_exist("tab_search_popup"))
        except Exception:  # noqa: BLE001
            return False

    def _ensure_tab_search_window() -> str | None:
        """Create the palette window once (explicit ``parent=`` adds, no ``with``)."""
        win = _TAB_SEARCH_WINDOW
        want = ("tab_search_header", "tab_search_hint", "tab_search_input", "tab_search_list")
        try:
            exists = bool(dpg.does_item_exist(win))
        except Exception:  # noqa: BLE001
            exists = False
        if exists:
            try:
                complete = all(dpg.does_item_exist(tag) for tag in want)
            except Exception:  # noqa: BLE001
                complete = False
            if complete:
                return win
            # Partially built window: drop it and rebuild once.
            try:
                dpg.delete_item(win)
            except Exception:  # noqa: BLE001
                pass
            try:
                free_dangling_ui_tag(win)
            except Exception:  # noqa: BLE001
                pass
        try:
            dpg.add_window(
                tag=win,
                show=False,
                no_title_bar=True,
                no_resize=True,
                no_collapse=True,
                autosize=False,
                width=TAB_SEARCH_WIDTH,
                height=TAB_SEARCH_HEIGHT,
                pos=[0, 0],
            )
            tokens = get_tokens()
            dpg.add_text("", tag="tab_search_header", parent=win, color=tokens["accent"])
            dpg.add_text(
                "",
                tag="tab_search_hint",
                parent=win,
                color=tokens.get("text_secondary", (170, 170, 170, 255)),
                wrap=int(TAB_SEARCH_WIDTH) - 20,
            )
            dpg.add_input_text(
                tag="tab_search_input",
                parent=win,
                hint="搜索节点 / Search…",
                width=-1,
                callback=lambda: _refresh_tab_search_matches(),
            )
            dpg.add_separator(parent=win)
            dpg.add_child_window(tag="tab_search_list", parent=win, height=-1, border=False)
            try:
                dpg.bind_item_theme(win, get_compact_panel_theme())
            except Exception:  # noqa: BLE001 - theme is cosmetic
                pass
            return win
        except Exception as exc:  # noqa: BLE001 - palette degrades, studio lives
            logging.getLogger("weasellm").error("Tab palette creation failed: %s", exc)
            try:
                free_dangling_ui_tag(win)
            except Exception:  # noqa: BLE001
                pass
            return None

    def _refresh_tab_search_matches() -> None:
        raw = str(dpg.get_value("tab_search_input") or "")
        cleaned = raw.replace("\t", "")
        if cleaned != raw:
            try:
                dpg.set_value("tab_search_input", cleaned)
            except Exception:  # noqa: BLE001 - input vanished mid-callback
                pass
        query = cleaned.strip().lower()
        try:
            dpg.delete_item("tab_search_list", children_only=True)
        except Exception:  # noqa: BLE001
            return
        options = list(_TAB_SEARCH_STATE.get("options") or [])
        matches = [nt for nt in options if query in nt.lower()] or options
        tokens = get_tokens()
        for nt in matches:
            row = dpg.add_button(
                label=nt,
                parent="tab_search_list",
                width=-1,
                user_data=nt,
                callback=lambda s, a, u: _choose_tab_search_node(u),
            )
            if nt == matches[0]:
                try:
                    dpg.bind_item_theme(row, get_accent_button_theme())
                except Exception:  # noqa: BLE001
                    pass
        if not matches:
            dpg.add_text(
                "无匹配节点" if not is_en() else "no matching node",
                parent="tab_search_list",
                color=tokens.get("text_muted", tokens.get("border_l1_ctrl", (170, 170, 170, 255))),
            )

    def _choose_tab_search_node(node_type: NodeType) -> None:
        anchor = _TAB_SEARCH_STATE.get("anchor")
        _close_tab_search()
        _add_node(node_type, anchor)

    def _show_tab_search(popup_pos: tuple[int, int]) -> bool:
        win = _ensure_tab_search_window()
        if win is None:
            return False
        try:
            dpg.configure_item(win, show=True, pos=[int(popup_pos[0]), int(popup_pos[1])])
        except Exception as exc:  # noqa: BLE001
            logging.getLogger("weasellm").error("Tab palette show failed: %s", exc)
            _close_tab_search()
            return False
        if not _ensure_tab_search_alias():
            _close_tab_search()
            return False
        return True

    def _close_tab_search(*, restore_focus: bool = True) -> bool:
        """Hide the palette, drop its public alias and return focus to the studio.

        ``restore_focus=False`` is used for mouse-outside closes: focusing a toolbar
        button during the mouse-down would steal the click from the menu / widget the
        user just clicked (e.g. the Preset menu).  The hidden search field is ignored by
        ``_text_editing()`` in that case, and the clicked widget takes focus naturally.
        """
        was_open = _tab_search_is_open()
        try:
            if dpg.does_item_exist(_TAB_SEARCH_WINDOW):
                dpg.configure_item(_TAB_SEARCH_WINDOW, show=False)
        except Exception:  # noqa: BLE001
            pass
        try:
            if dpg.does_alias_exist("tab_search_popup"):
                dpg.remove_alias("tab_search_popup")
        except Exception:  # noqa: BLE001
            pass
        _TAB_SEARCH_STATE["mouse"] = None
        _TAB_SEARCH_STATE["anchor"] = None
        _TAB_SEARCH_STATE["options"] = []
        if was_open and restore_focus:
            # Hiding the window alone can leave DPG's focused item on the hidden search
            # input (a child window is not a valid focus target).  Move focus to a
            # visible toolbar button so the keyboard immediately returns to the studio;
            # `_text_editing()` additionally ignores any lingering hidden-palette focus.
            for focus_tag in ("btn_log", "btn_dry_run", "btn_wind_tunnel", "canvas_container"):
                try:
                    if dpg.does_item_exist(focus_tag):
                        dpg.focus_item(focus_tag)
                        break
                except Exception:  # noqa: BLE001 - try the next visible item
                    continue
        return was_open

    def _tab_search_focused() -> bool:
        """True when the open palette's own search input owns the keyboard focus."""
        if not _tab_search_is_open():
            return False
        try:
            if not dpg.does_item_exist("tab_search_input"):
                return False
        except Exception:  # noqa: BLE001
            return False
        focused = None
        try:
            focused = dpg.get_focused_item()
        except Exception:  # noqa: BLE001
            focused = None
        if focused == "tab_search_input":
            return True
        try:
            if focused is not None and dpg.does_alias_exist("tab_search_input"):
                if dpg.get_alias_id("tab_search_input") == focused:
                    return True
        except Exception:  # noqa: BLE001
            pass
        try:
            return bool(dpg.is_item_focused("tab_search_input"))
        except Exception:  # noqa: BLE001
            return False

    def _tab_search_mouse_unchanged(mouse) -> bool:
        """True when the cursor is still at (within a 2px jitter of) the open spot."""
        previous = _TAB_SEARCH_STATE.get("mouse")
        if previous is None or mouse is None:
            return False
        try:
            return (
                abs(float(previous[0]) - float(mouse[0])) <= 2.0
                and abs(float(previous[1]) - float(mouse[1])) <= 2.0
            )
        except (TypeError, ValueError, IndexError):
            return False

    def _close_tab_search_if_outside(mouse=None) -> bool:
        """Close the palette when a click lands outside it (inside clicks keep it)."""
        if not _tab_search_is_open():
            return False
        pos = mouse
        if pos is None:
            try:
                pos = dpg.get_mouse_pos(local=False)
            except Exception:  # noqa: BLE001
                pos = None
        if pos and _point_in_tab_search(pos):
            return False
        # A click outside closes the palette but must keep its click: do not move
        # keyboard focus to a toolbar button during this mouse-down.
        return _close_tab_search(restore_focus=False)

    def _dismiss_tab_search() -> bool:
        """Esc: close the palette if open; otherwise leave the studio untouched."""
        if _tab_search_is_open():
            return _close_tab_search()
        return False

    def _on_global_right_click(sender=None, app_data=None) -> None:
        """Right-click anywhere outside the palette closes it (normal menu still runs)."""
        _close_tab_search_if_outside()

    def _open_tab_search() -> None:
        """Tab: searchable node palette for the current level (Houdini/Maya style).

        The palette is a create-once/show-hide window, so no alias/container churn
        happens during callbacks.  It is viewport-clamped (flip above/left, then
        clamp inside the client rect).  Pressing Tab again:
          * cursor still over the palette / at the opening spot -> toggles it closed;
          * cursor moved outside -> repositions/reopens at the new cursor spot.
        Esc and any click outside the palette close it; other text inputs keep Tab.
        """
        if _file_dialog_open():
            return
        top_lvl = state.nav_stack[-1][0]
        if _current_view_kind() != "graph" or top_lvl not in ("L0", "L1", "L3"):
            _close_tab_search()
            return
        palette_open = _tab_search_is_open()
        palette_focused = _tab_search_focused()
        if _text_editing() and not palette_focused:
            return
        try:
            pos = dpg.get_mouse_pos(local=False) or [300, 300]
        except Exception:  # noqa: BLE001
            pos = [300, 300]
        mouse = (float(pos[0]), float(pos[1]))
        if palette_open and (_point_in_tab_search(mouse) or _tab_search_mouse_unchanged(mouse)):
            _close_tab_search()
            return
        _ensure_tab_search_window()
        vp_x, vp_y, vp_w, vp_h = _viewport_client_rect()
        popup_pos = _clamp_popup_position(
            mouse,
            (vp_x, vp_y),
            (vp_w, vp_h),
            (float(TAB_SEARCH_WIDTH), float(TAB_SEARCH_HEIGHT)),
        )
        options = _node_types_for_level(top_lvl)
        _TAB_SEARCH_STATE["options"] = options
        _TAB_SEARCH_STATE["anchor"] = cursor_graph_position()
        _TAB_SEARCH_STATE["mouse"] = mouse
        _TAB_SEARCH_STATE["top_lvl"] = top_lvl
        header = (
            ("新建节点 / NEW NODE  ·  " + top_lvl)
            if not is_en()
            else ("NEW NODE  ·  " + top_lvl)
        )
        hint = (
            "Esc 关闭 · 点击外部关闭 · Tab 收起（移动鼠标后再按 Tab 换位置）"
            if not is_en()
            else "Esc closes · click outside closes · Tab toggles (move mouse + Tab to reposition)"
        )
        try:
            dpg.set_value("tab_search_header", header)
            dpg.set_value("tab_search_hint", hint)
            dpg.set_value("tab_search_input", "")
        except Exception:  # noqa: BLE001 - window vanished mid-open
            pass
        if not _show_tab_search(popup_pos):
            return
        _refresh_tab_search_matches()
        try:
            dpg.focus_item("tab_search_input")
        except Exception:  # noqa: BLE001
            pass

    def _canvas_scroll() -> tuple[float, float]:
        """Current scroll offset of the canvas container (the camera for drawlist views)."""
        try:
            return float(dpg.get_x_scroll("canvas_container")), float(dpg.get_y_scroll("canvas_container"))
        except Exception:  # noqa: BLE001 - no container yet / not scrollable
            return 0.0, 0.0

    def _scroll_canvas_to(x: float, y: float) -> None:
        """Scroll the canvas container (used by pan + cursor-anchored zoom at L0/L2)."""
        if not dpg.does_item_exist("canvas_container"):
            return
        try:
            dpg.set_x_scroll("canvas_container", max(0.0, float(x)))
            dpg.set_y_scroll("canvas_container", max(0.0, float(y)))
        except Exception:  # noqa: BLE001 - container not scrollable in this layout
            pass

    def _apply_pending_scroll() -> None:
        """Apply a scroll offset computed before the drawing was rebuilt."""
        pending = zoom_state.get("pending_scroll")
        if pending is None:
            return
        zoom_state["pending_scroll"] = None
        _scroll_canvas_to(float(pending[0]), float(pending[1]))

    def _viewport_command(name: str) -> None:
        """One shared viewport entry point for buttons, menu items and hotkeys.

        L0 (overview tower and graph-edit canvas), L1, L2 and L3 all dispatch through
        this command table, so ``F`` (frame selected), ``A`` (fit all) and ``Home``
        (reset view) behave identically at every level.
        """
        command = str(name).strip().lower().replace("-", "_").replace(" ", "_")
        commands = {
            "frame": _frame_selected,
            "frame_selected": _frame_selected,
            "f": _frame_selected,
            "fit": _fit_all,
            "fit_all": _fit_all,
            "a": _fit_all,
            "reset": _reset_view,
            "reset_view": _reset_view,
            "home": _reset_view,
        }
        handler = commands.get(command)
        if handler is not None:
            handler()

    def _viewport_hotkey(name: str) -> None:
        """Fire a viewport command from a hotkey, but only while over the canvas.

        Plain ``F`` / ``A`` are Maya-style *viewport* keys, so they must not fire while
        the user is typing into an inspector field or the L3 wrangle editor, and never
        while the modal file browser owns the keyboard.
        """
        if _file_dialog_open():
            return
        if _text_editing():
            return
        if _mouse_over_canvas():
            _viewport_command(name)

    def _current_graph_bounds():
        """Graph-space bounds of the graph currently on screen (``None`` off the editor)."""
        key = _current_graph_key()
        if key is None:
            return None
        try:
            # ``view_blueprint`` injects a read-only L3 preview so Fit All / Frame
            # Selected see the same nodes the canvas is drawing.
            return get_canvas_content_bounds(state.view_blueprint(), key)
        except Exception:  # noqa: BLE001 - a broken blueprint must not break the UI
            return None

    def _clamp_node_editor_pan(viewport: Viewport, bounds=None) -> Viewport:
        """Keep at least a sliver of the graph inside the node-editor viewport.

        Pan/zoom are the only things allowed to move here; the clamp is a pure
        function of the graph bounds and the (stable) viewport size, so it can never
        fight with the absolute Frame Selected / Fit All camera.
        """
        if bounds is None:
            bounds = _current_graph_bounds()
        view_w, view_h = _canvas_view_size()
        return clamp_pan_to_bounds(viewport, bounds, view_w, view_h)

    def _sync_positions_now() -> None:
        """Persist node drags while the current placement still matches the screen.

        Every camera command has to call this *first*: ``sync_node_positions`` compares the
        widget position against the placement it used when the node was drawn.  Changing
        pan/zoom first made that comparison look like a drag, so panning the canvas rewrote
        the graph coordinates and the nodes snapped back to their old spots.
        """
        try:
            key = get_live_graph_key()
            if key is None:
                return
            sync_node_positions(state.blueprint_for_graph(key), key)
        except Exception:  # noqa: BLE001 - a broken canvas must not break the camera
            pass

    def _apply_zoom(new_zoom: float, anchor: tuple[float, float] | None = None) -> None:
        """Zoom around ``anchor`` so the graph point under the cursor stays fixed."""
        _sync_positions_now()
        point = anchor if anchor is not None else _canvas_anchor()
        if _current_view_kind() == "graph":
            # The node editor may zoom out further than a diagram, but never far
            # enough to collapse the drawing into an unreadable sliver; the ceiling is
            # the same hard 400% as the absolute `F`/`A` camera clamp.  After a Fit All
            # of a very large graph (zoom < 35 %) the interactive floor follows the
            # current zoom, so a wheel-out is never forced to zoom *in*.
            floor = min(NODE_EDITOR_MIN_ZOOM, float(state.graph_zoom))
            target = clamp_zoom(float(new_zoom), floor, NODE_EDITOR_MAX_ZOOM)
            placement = get_canvas_placement() if get_canvas_origin() is not None else None
            if placement is not None:
                viewport = placement.zoom_at_canvas_point(point, target).viewport
            else:
                viewport = state.viewport().zoomed_at(
                    (point[0] - CANVAS_PADDING, point[1] - CANVAS_PADDING), target
                )
            clamped = _clamp_node_editor_pan(viewport)
            state.set_viewport(clamped)
            zoom_state["value"] = clamped.zoom
            zoom_state["dirty"] = True
            return

        # Drawlist views (L0 tower / L2 module) are laid out centred, so the cursor
        # anchor is preserved by scrolling the container by the same ratio.
        old_zoom = max(0.01, float(state.graph_zoom))
        # Same 10 % absolute floor as the Fit/Frame camera: the diagram can never be
        # wheel-zoomed below ``DIAGRAM_MIN_ZOOM``, so a long chain fits at any zoom.
        new_value = clamp_zoom(float(new_zoom), DIAGRAM_MIN_ZOOM, MAX_ZOOM)
        ratio = new_value / old_zoom
        scroll_x, scroll_y = _canvas_scroll()
        zoom_state["pending_scroll"] = (
            max(0.0, (scroll_x + point[0]) * ratio - point[0]),
            max(0.0, (scroll_y + point[1]) * ratio - point[1]),
        )
        state.set_viewport(Viewport(new_value, 0.0, 0.0))
        zoom_state["value"] = new_value
        zoom_state["dirty"] = True

    def _pan_by(dx: float, dy: float) -> None:
        """Pan the view by a screen-space drag delta at *every* level."""
        _sync_positions_now()
        if _current_view_kind() == "graph":
            state.set_viewport(_clamp_node_editor_pan(state.viewport().panned_by(dx, dy)))
            zoom_state["dirty"] = True
            return
        # Drawlist views have no node editor: the scrolled container is the camera, so
        # the drawing is panned instead of being cropped or ignored.
        scroll_x, scroll_y = _canvas_scroll()
        _scroll_canvas_to(scroll_x - dx, scroll_y - dy)
        state.set_viewport(state.viewport().panned_by(dx, dy))
        zoom_state["value"] = state.graph_zoom
        # No re-render: the scroll itself moves the view, so dragging stays cheap.

    def _diagram_parent_size() -> tuple[float, float]:
        """Host size the L0 layout model uses (same helper as the renderer)."""
        try:
            return diagram_parent_size("canvas_container")
        except Exception:  # noqa: BLE001 - layout not ready yet
            return 878.0, 500.0

    def _diagram_design_bounds():
        """Graph-space (1:1 layout-model) bounds of the current L0 drawing.

        Read from the blueprint/layout model only: never from the rendered drawlist,
        the canvas pixel size or the current zoom.
        """
        parent_w, parent_h = _diagram_parent_size()
        try:
            return diagram_design_bounds(state, parent_w, parent_h)
        except Exception:  # noqa: BLE001 - a broken blueprint must not break the UI
            return None

    def _install_camera(
        command: str,
        camera: Viewport,
        *,
        graph_bounds=None,
        selected_bounds=None,
        min_zoom: float | None = None,
    ) -> None:
        """Install an **absolute** camera and log what changed.

        ``camera`` was computed from graph-space bounds by
        :func:`weasellm.ui.viewport.camera_for_bounds`; the current zoom/pan is only
        recorded for the debug line, never read back into the computation.

        Nothing here touches a widget size or a container scroll offset: the camera is
        ``(zoom, pan)`` only.  While it is installed the resize settle loop stands down
        (``camera_installing``) and the size the camera was computed from is recorded
        (``camera_view_size``) so a re-measure caused by our own rebuild is ignored.

        ``min_zoom`` lets Fit All honour its contract ("every node is visible"): a
        graph wider than the canvas needs a smaller zoom than the interactive 35 %
        node-editor wheel floor, so the absolute fit camera may go down to the
        library's 10 % floor.  The diagram view uses the same 10 % floor for its wheel.
        """
        view_w, view_h = _canvas_view_size()
        if _current_view_kind() == "graph":
            # Hard node-editor clamp: an interactive camera never collapses the
            # drawing below 35 % and never blows it up past 400 %.
            floor = NODE_EDITOR_MIN_ZOOM if min_zoom is None else float(min_zoom)
            camera = Viewport(
                clamp_camera_zoom(camera.zoom, floor, CAMERA_MAX_ZOOM),
                camera.pan_x,
                camera.pan_y,
            )
        zoom_state["camera_installing"] = int(zoom_state.get("camera_installing", 0)) + 1
        try:
            before = state.viewport()
            state.set_viewport(Viewport(camera.zoom, camera.pan_x, camera.pan_y))
            zoom_state["value"] = state.graph_zoom
            zoom_state["camera_epoch"] = int(zoom_state.get("camera_epoch", 0)) + 1
            # Size the *camera* was computed from; the resize settle loop compares its
            # own candidates against ``last_stable_view_size`` (see handle_viewport_resize).
            zoom_state["camera_view_size"] = (view_w, view_h)
            # Let the layout settle for a couple of frames before a resize is trusted.
            zoom_state["camera_settle_skip"] = 2
            zoom_state["dirty"] = True
            log_viewport_camera(
                command,
                graph_bounds=graph_bounds,
                selected_bounds=selected_bounds,
                view_size=(view_w, view_h),
                before=before,
                after=state.viewport(),
            )
        finally:
            zoom_state["camera_installing"] = max(
                0, int(zoom_state.get("camera_installing", 1)) - 1
            )

    def _diagram_selection_rect() -> tuple[float, float, float, float] | None:
        """Drawlist-local box of the selected L0 layer/card, if any."""
        key = state.diagram_selected
        if not key:
            return None
        for x1, y1, x2, y2, rect_key in get_last_diagram_hit_rects():
            if rect_key == key:
                return float(x1), float(y1), float(x2), float(y2)
        return None

    def _recentre_diagram_scroll(*, selection: bool = False) -> None:
        """Re-centre the diagram *scroll* after a camera change / re-render.

        The drawlist zoom is applied by the renderer; the scroll is what brings the
        (possibly larger-than-window) drawing into view.  This never touches
        ``graph_zoom``/``pan``.  Repeated calls are idempotent because the target is a
        pure function of the last measured drawing box and the selected hit rectangle.
        """
        view_w, view_h = _canvas_view_size()
        geometry = get_last_drawlist_geometry()
        rect = _diagram_selection_rect() if selection else None
        if rect is None and geometry is None:
            _scroll_canvas_to(0.0, 0.0)
            return
        if rect is not None:
            centre_x = (rect[0] + rect[2]) / 2.0
            centre_y = (rect[1] + rect[3]) / 2.0
        else:
            centre_x = geometry.content_center_x
            centre_y = geometry.content_min_y + geometry.origin_y + geometry.content_height / 2.0
        _scroll_canvas_to(max(0.0, centre_x - view_w / 2.0), max(0.0, centre_y - view_h / 2.0))

    def _diagram_selection_bounds():
        """Design-space (1:1 layout-model) box of the selected L0 layer/repeat.

        Like :func:`_diagram_design_bounds` this reads the blueprint/layout model
        only: never the rendered drawlist and never the current zoom.  ``None`` means
        "no selection (or a selection this drawing cannot locate)", which makes ``F``
        fall back to Fit All.
        """
        key = state.diagram_selected
        if not key:
            return None
        parent_w, parent_h = _diagram_parent_size()
        try:
            return diagram_selection_design_bounds(state, key, parent_w, parent_h)
        except Exception:  # noqa: BLE001 - a broken blueprint must not break the UI
            return None

    def _invalidate_camera_keys() -> None:
        """Force the next paint to re-fit (used on preset load / project open / new)."""
        zoom_state["diagram_camera_key"] = None
        zoom_state["graph_camera_key"] = None
        # A different document has different L3 preview graphs: their edit history
        # cannot be carried over.
        _reset_preview_history()

    def _diagram_camera_key() -> tuple:
        """Identity of "which drawing is on screen" for the one-shot default camera.

        Keyed on the *session* and the navigation target, never on the blueprint object:
        editing a node handed ``recompute()`` a new blueprint instance, which changed the
        key and silently re-fitted the camera mid-edit ("adding a node resets my view").
        """
        top_lvl, top_id = state.nav_stack[-1]
        return (id(state), getattr(state, "document_epoch", 0), top_lvl, top_id, bool(state.l0_edit_mode))

    def _ensure_l0_default_camera() -> None:
        """Fit+centre the L0 overview exactly once per loaded graph (P1).

        Runs after a preset load / when the overview is (re-)entered, never on every
        refresh: the key is stored in ``zoom_state`` and only changes when the
        blueprint or the navigation level changes.  The camera itself is absolute
        (layout-model bounds only), so it cannot creep.
        """
        key = _diagram_camera_key()
        if zoom_state.get("diagram_camera_key") == key:
            return
        zoom_state["diagram_camera_key"] = key
        if _current_view_kind() != "diagram":
            return
        bounds = _diagram_design_bounds()
        if bounds is None:
            return
        view_w, view_h = _canvas_view_size()
        camera = camera_for_bounds(bounds, view_w, view_h, max_zoom=CAMERA_MAX_ZOOM)
        before = state.viewport()
        state.set_viewport(camera)
        zoom_state["value"] = state.graph_zoom
        zoom_state["recentre_after_render"] = True
        log_viewport_camera(
            "default",
            graph_bounds=bounds,
            view_size=(view_w, view_h),
            before=before,
            after=state.viewport(),
        )

    def _ensure_graph_default_camera() -> None:
        """Frame a node-editor graph exactly once per (blueprint, graph) (P1).

        The node editor fills its layout slot instead of growing with the zoomed
        drawing, so entering a graph has to install one *absolute* Fit All camera:
        without it the camera inherited from the previous level clips the right-hand
        nodes.  Keyed and absolute, so it never creeps and never re-frames a graph the
        user has already zoomed/panned.
        """
        key = _diagram_camera_key()
        if zoom_state.get("graph_camera_key") == key:
            return
        zoom_state["graph_camera_key"] = key
        if _current_view_kind() != "graph":
            return
        bounds = _current_graph_bounds()
        if bounds is None:
            return
        view_w, view_h = _canvas_view_size()
        camera = camera_for_bounds(
            bounds.expanded(4.0),
            view_w,
            view_h,
            padding=CANVAS_PADDING + 8.0,
            min_zoom=MIN_ZOOM,
            max_zoom=CAMERA_MAX_ZOOM,
        )
        _install_camera("default", camera, graph_bounds=bounds, min_zoom=MIN_ZOOM)

    def _fit_all() -> None:
        """Fit every node, container, channel and label into the visible canvas."""
        _sync_positions_now()
        view_w, view_h = _canvas_view_size()
        kind = _current_view_kind()
        if kind == "graph":
            key = _current_graph_key()
            # ``view_blueprint`` injects the derived L3 preview: reading
            # ``state.blueprint`` here made Fit All ignore every node of a preview
            # (the graph is only in the cache) and frame the two port nodes instead.
            bounds = get_canvas_content_bounds(state.view_blueprint(), key) if key is not None else None
            if bounds is None:
                return
            # A small extra margin absorbs the one-pixel rounding of node rects.
            camera = camera_for_bounds(
                bounds.expanded(4.0),
                view_w,
                view_h,
                padding=CANVAS_PADDING + 8.0,
                min_zoom=MIN_ZOOM,
                max_zoom=CAMERA_MAX_ZOOM,
            )
            _install_camera("fit", camera, graph_bounds=bounds, min_zoom=MIN_ZOOM)
            zoom_state["pending_scroll"] = None
            _scroll_canvas_to(0.0, 0.0)
            state.last_log = (
                "视图已适配全图 (Fit All)" if not is_en() else "View fitted to the whole graph (Fit All)"
            )
            return
        if kind == "module":
            # The L2 diagram is drawn 1:1 and sized to its content, so fitting it is
            # the absolute 100% camera (a constant, hence idempotent).
            _install_camera("fit", Viewport(), graph_bounds=get_last_module_bounds())
            zoom_state["pending_scroll"] = None
            _scroll_canvas_to(0.0, 0.0)
            state.last_log = (
                "视图已适配全图 (Fit All)" if not is_en() else "View fitted to the whole graph (Fit All)"
            )
            return
        # L0 overview: an absolute camera from the 1:1 layout model, exactly like every
        # other level.  ``camera_for_bounds`` reads only the design-space bounds and the
        # viewport size - never the rendered drawlist or the current zoom - so pressing
        # ``A`` any number of times is bit-identical and cannot shrink the drawing into
        # the old geometric feedback loop.
        bounds = _diagram_design_bounds()
        if bounds is None:
            _recentre_diagram_scroll(selection=False)
            return
        camera = camera_for_bounds(bounds, view_w, view_h, max_zoom=CAMERA_MAX_ZOOM)
        _install_camera("fit", camera, graph_bounds=bounds)
        zoom_state["pending_scroll"] = None
        zoom_state["recentre_after_render"] = True
        state.last_log = (
            "视图已适配全图 (Fit All)" if not is_en() else "View fitted to the whole graph (Fit All)"
        )

    def _frame_selected() -> None:
        """Frame the selected nodes; drawlist diagrams frame their selected box.

        In the node editor the camera comes from the graph-space node rects of the
        selection (``state.blueprint`` positions + measured widget sizes) and is
        installed once as an absolute ``(zoom, pan)`` - it is never derived from the
        current zoom and never resizes a panel.
        """
        _sync_positions_now()
        kind = _current_view_kind()
        view_w, view_h = _canvas_view_size()
        if kind == "diagram":
            # F is an absolute camera over the *design-space* box of the selected
            # layer / Repeat container (never over its rendered drawlist rectangle).
            bounds = _diagram_selection_bounds()
            if bounds is None:
                _fit_all()  # nothing (locatable) selected: Fit All is the fallback
                return
            camera = camera_for_bounds(bounds, view_w, view_h, max_zoom=CAMERA_MAX_ZOOM)
            _install_camera(
                "frame",
                camera,
                graph_bounds=_diagram_design_bounds(),
                selected_bounds=bounds,
            )
            zoom_state["pending_scroll"] = None
            # The zoomed drawing only exists after the next render: centre the selected
            # box (not the whole drawing) once it has been rebuilt.
            zoom_state["recentre_after_render"] = "selection"
            selected_label = state.diagram_selected
            state.last_log = (
                f"已聚焦 {selected_label}"
                if (not is_en() and selected_label)
                else (f"Framed {selected_label}" if is_en() else "已聚焦选中的图层")
            )
            return
        if kind == "module":
            _fit_all()  # the L2 diagram has no selection: the 1:1 camera is the frame
            return

        selected = get_selected_node_ids()
        key = _current_graph_key()
        if not selected or key is None:
            _fit_all()  # nothing selected: Fit All is the fallback
            return
        # Absolute camera from the **graph-space** rectangles of the selected nodes
        # (blueprint positions + measured widget sizes).  It never divides/multiplies by
        # the current zoom and never resizes a container, so pressing F is idempotent
        # and cannot shrink the workspace (the reported bug).
        bounds = get_canvas_selection_bounds(state.view_blueprint(), key, selected)
        if bounds is None:
            _fit_all()
            return
        camera = camera_for_bounds(
            bounds,
            view_w,
            view_h,
            padding=56.0,
            min_zoom=NODE_EDITOR_MIN_ZOOM,
            max_zoom=NODE_EDITOR_FRAME_MAX_ZOOM,
        )
        _install_camera(
            "frame",
            camera,
            graph_bounds=get_canvas_content_bounds(state.blueprint, key),
            selected_bounds=bounds,
        )
        state.last_log = (
            f"已聚焦选中节点 ({len(selected)} 个)" if not is_en() else f"Framed {len(selected)} selected node(s)"
        )

    def _reset_view() -> None:
        """Absolute 100% camera + centred scroll (never accumulates)."""
        _sync_positions_now()
        kind = _current_view_kind()
        if kind == "diagram":
            _install_camera("reset", Viewport(), graph_bounds=_diagram_design_bounds())
            zoom_state["pending_scroll"] = None
            # The new 100% drawing only exists after the next render: centre it then.
            zoom_state["recentre_after_render"] = True
        else:
            _install_camera(
                "reset",
                Viewport(),
                graph_bounds=get_last_module_bounds() if kind == "module" else None,
            )
            zoom_state["pending_scroll"] = None
            _scroll_canvas_to(0.0, 0.0)
            if kind == "graph":
                # Reversibility guarantee: even a workspace left in the old bug's
                # "huge canvas container" state is healed back to a full-size canvas
                # right now (the next render restores the same "fill" size).
                for _tag in ("canvas_container", "l3_editor_wrap"):
                    if dpg.does_item_exist(_tag):
                        try:
                            dpg.configure_item(_tag, width=-1, height=-1)
                        except Exception:  # noqa: BLE001 - host without explicit sizing
                            pass
        state.last_log = "视图已重置 (100%)" if not is_en() else "View reset to 100%"


    def _toggle_log_window() -> None:
        """Show/hide the system log window (the log no longer occupies a panel slot)."""
        if not dpg.does_item_exist("log_window"):
            return
        cfg = dpg.get_item_configuration("log_window")
        dpg.configure_item("log_window", show=not bool(cfg.get("show", False)))

    def _heal_stale_navigation() -> None:
        """Drop navigation entries the current blueprint cannot satisfy.

        Deleting a block, loading a blank project or restoring a session can leave the nav
        stack pointing at a subgraph that no longer exists, which used to raise ``KeyError``
        on the very first refresh (``KeyError: 'llama_block'``).
        """
        while len(state.nav_stack) > 1:
            level, target = state.nav_stack[-1]
            if level == "L1" and target not in state.blueprint.subgraphs:
                state.nav_stack.pop()
                continue
            if level == "L3" and state.active_l3_graph() is None:
                state.nav_stack.pop()
                continue
            if level == "L2":
                node_id = target[3:] if target.startswith("L2:") else target
                known = {n.id for sg in state.blueprint.subgraphs.values() for n in sg.nodes}
                if str(state.active_graph or "").startswith("L2:") and node_id not in known:
                    state.nav_stack.pop()
                    continue
            break
        level, target = state.nav_stack[-1]
        if level == "L0" and state.active_graph not in ("diagram", "root"):
            state.active_graph = "root"

    def _render_wt_results() -> None:
        """Wind Tunnel result cards.

        The labels are always visible so the panel reads as an instrument panel even
        before a run; values show ``N/A`` until a summary exists.
        """
        if not dpg.does_item_exist("wt_results_group"):
            return
        dpg.delete_item("wt_results_group", children_only=True)
        tokens = get_tokens()
        status = normalize_wt_status(getattr(state, "wt_status", WT_IDLE))
        result = state.wt_result or {}
        origin = getattr(state, "wt_result_origin", None)
        loaded_at = getattr(state, "wt_result_loaded_at", None)
        # A previous session's last_run.json is context, not the current run: label it.
        from_disk = origin == WT_RESULT_DISK and bool(result)
        if from_disk and status not in (WT_FAILED, WT_CANCELLED, WT_RUNNING):
            # The cards below are a previous run, not this session's result.
            status_text = "LAST RUN (disk)"
            status_color = tokens["accent"]
        else:
            status_text = status
            status_color = tokens["success"] if status == WT_COMPLETED else (
                tokens["error"] if status in (WT_FAILED, WT_CANCELLED) else tokens["accent"]
            )
        with dpg.group(horizontal=True, parent="wt_results_group"):
            dpg.add_text(f"STATUS: {status_text}", color=status_color)
            mode = result.get("mode")
            mode_text = ("SMOKE TEST" if mode == "synthetic" else "REAL CORPUS") if mode else "N/A"
            dpg.add_text(f"MODE: {mode_text}", color=tokens["text_primary"])
            seeds = result.get("seeds")
            dpg.add_text(f"SEEDS: {len(seeds) if seeds else 'N/A'}", color=tokens["text_secondary"])
        if from_disk:
            when = loaded_at or ("未知时间" if not is_en() else "unknown time")
            same_session = bool(getattr(state, "wt_result_from_session", False))
            if is_en():
                tail = ("previous run in this session" if same_session
                        else "no run in this session")
                label = f"LAST RUN (loaded from disk): {when} — {tail}"
            else:
                tail = ("本次会话的上一次运行，尚未产生新结果" if same_session
                        else "本次会话尚未运行")
                label = f"LAST RUN (loaded from disk): {when} — {tail}"
            dpg.add_text(
                label, parent="wt_results_group", color=tokens["accent"], wrap=380,
            )
        if status == WT_FAILED:
            # A refusal/failure must be readable even when every card is still N/A.
            dpg.add_text(
                f"FAILED: {getattr(state, 'wt_error', None) or 'see the System Log for the first bad tensor'}",
                parent="wt_results_group", color=tokens["error"], wrap=380,
            )

        # NON-CAUSAL runs are allowed (explicit opt-in) but must never read like an
        # ordinary autoregressive comparison: label the run and withhold the PPL.
        non_causal = result.get("non_causal") or {}
        non_causal_active = bool(non_causal.get("active")) or (
            result.get("non_causal_label") == "NON-CAUSAL"
        )
        if non_causal_active:
            dpg.add_text(
                "NON-CAUSAL EXPERIMENT — not an autoregressive LM comparison; "
                "the perplexity is withheld.",
                parent="wt_results_group", color=tokens["error"], wrap=380,
            )
            for item in non_causal.get("reasons") or []:
                if not isinstance(item, dict):
                    continue
                dpg.add_text(
                    f"  - {item.get('type')}.{item.get('parameter')}="
                    f"{item.get('value')!r} @{item.get('scope')}/{item.get('node')}",
                    parent="wt_results_group", color=tokens["error"], wrap=380,
                )

        models = {m.get("model"): m for m in result.get("models", [])}
        proxy = models.get("Proxy", {})
        base = models.get("LlamaBaseline", {})
        execution = result.get("execution") or {}
        device = str(execution.get("device") or result.get("device") or "N/A")
        dtype = str(execution.get("dtype") or result.get("dtype") or "N/A")
        peak = float(proxy.get("peak_vram_mb") or 0.0)
        vram_text = f"{peak:.0f} MB" if peak > 0 else ("n/a (CPU run)" if result else "N/A")
        dpg.add_text(
            f"DEVICE: {device}  |  DTYPE: {dtype}  |  PEAK VRAM: {vram_text}",
            parent="wt_results_group", color=tokens["text_secondary"],
        )
        # Honest execution report: what the run really executed, never what was asked.
        if execution:
            autocast_on = bool(execution.get("autocast"))
            scaler_on = bool(execution.get("grad_scaler"))
            auto_dtype = execution.get("autocast_dtype") or "-"
            cap = execution.get("capability") or "n/a"
            dpg.add_text(
                f"AUTOCAST: {'on' if autocast_on else 'off'} ({auto_dtype})  |  "
                f"GRAD SCALER: {'on' if scaler_on else 'off'}  |  CAPABILITY: {cap}",
                parent="wt_results_group", color=tokens["border_l1_ctrl"],
            )
            fallback = execution.get("fallback_reason")
            if fallback:
                dpg.add_text(
                    f"DTYPE FALLBACK: {fallback}",
                    parent="wt_results_group", color=tokens["error"], wrap=380,
                )
            for note in execution.get("notes") or []:
                dpg.add_text(f"NOTE: {note}", parent="wt_results_group",
                             color=tokens["error"], wrap=380)
        elif result:
            dpg.add_text(
                "AUTOCAST: not reported by this (older) run  |  GRAD SCALER: not reported",
                parent="wt_results_group", color=tokens["border_l1_ctrl"],
            )
        compare_mode = result.get("compare_mode") or state.wt_compare_mode
        compare_label = result.get("compare_label") or wind_tunnel_compare_label(compare_mode)
        equal_tokens = result.get("equal_tokens", state.wt_equal_tokens)
        tokens_n = (
            f"{int(proxy['effective_tokens']):,}"
            if proxy.get("effective_tokens") is not None
            else "N/A"
        )
        tokens_text = f"equal ({tokens_n} each)" if equal_tokens else f"unequal (proxy {tokens_n})"
        if compare_mode == "flops":
            match_error = result.get("match_error")
            if match_error is None:
                match_error = (result.get("flops_match") or {}).get("error")
            err_text = (
                f"{float(match_error) * 100.0:.1f}%"
                if isinstance(match_error, (int, float))
                else "N/A"
            )
            compare_text = f"COMPARE: flops (err {err_text})"
        else:
            compare_text = f"COMPARE: {compare_label}"
        dpg.add_text(
            f"{compare_text}  |  TOKENS: {tokens_text}",
            parent="wt_results_group", color=tokens["accent"] if result else tokens["border_l1_ctrl"],
        )
        if compare_mode == "flops":
            # Equal FLOPs is only honest with its residual and its estimator basis on screen.
            basis = result.get("flops_basis") or (
                "ledger flops_per_token (basis missing in this older run; re-export to record it)"
            )
            dpg.add_text(
                f"FLOPs BASIS: {basis}",
                parent="wt_results_group", color=tokens["text_secondary"], wrap=380,
            )

        # Mixture-of-Depths: target capacity is a schedule knob, NOT the compute ratio.
        # Show every layer's measured rate next to its target and its FLOPs effect.
        mod_block = result.get("mod") or {}
        mod_layers = mod_block.get("per_layer") or []
        if mod_layers:
            dpg.add_text(
                "MoD PER-LAYER ACTIVATION (measured; target capacity is not the compute ratio)",
                parent="wt_results_group", color=tokens["accent"], wrap=380,
            )
            for row in mod_layers:
                target = row.get("target_capacity")
                actual = row.get("actual_rate")
                target_txt = f"{float(target):.1%}" if isinstance(target, (int, float)) else "N/A"
                actual_txt = f"{float(actual):.4%}" if isinstance(actual, (int, float)) else "N/A"
                flops = row.get("actual_flops_per_token")
                flops_txt = f" | {int(flops):,} FLOPs/tok" if isinstance(flops, (int, float)) else ""
                dpg.add_text(
                    f"  {row.get('name', '?')}: target {target_txt} / measured {actual_txt}{flops_txt}",
                    parent="wt_results_group", color=tokens["text_secondary"], wrap=380,
                )
            mean_rate = mod_block.get("mean_actual_rate")
            ratio = mod_block.get("target_to_actual_ratio")
            if isinstance(mean_rate, (int, float)):
                dpg.add_text(
                    f"  mean measured {float(mean_rate):.2%}"
                    + (
                        f" | actual/target compute ratio {float(ratio):.2f}x"
                        if isinstance(ratio, (int, float))
                        else ""
                    ),
                    parent="wt_results_group", color=tokens["accent"], wrap=380,
                )
            dpg.add_text(
                "  " + str(mod_block.get("caveat") or ""),
                parent="wt_results_group", color=tokens["text_secondary"], wrap=380,
            )

        def _fmt(value, spec: str, fallback: str = "N/A") -> str:
            if value is None:
                return fallback
            try:
                return format(float(value), spec)
            except (TypeError, ValueError):
                return fallback

        def _fmt_int(value) -> str:
            if value is None:
                return "N/A"
            try:
                return f"{int(value):,}"
            except (TypeError, ValueError):
                return "N/A"

        def _kind(value, kind) -> str:
            """Three-state stat label: exact / estimated / unknown -- never a silent 0."""
            if value is None or str(kind) == "unknown":
                return "unknown"
            if str(kind) == "estimated":
                return "estimated"
            return "exact"

        cards = [
            ("VAL LOSS",
             _fmt(proxy.get("val_loss"), ".4f"),
             f"baseline {_fmt(base.get('val_loss'), '.4f')}" if base else ""),
            ("PERPLEXITY",
             "WITHHELD (NON-CAUSAL)" if non_causal_active else _fmt(proxy.get("val_ppl"), ".2f"),
             ("not comparable: non-causal proxy" if non_causal_active
              else (f"baseline {_fmt(base.get('val_ppl'), '.2f')}" if base else ""))),
            ("THROUGHPUT",
             (f"{_fmt_int(proxy.get('tokens_per_sec'))} tok/s") if proxy else "N/A", ""),
            ("EFFECTIVE TOKENS", _fmt_int(proxy.get("effective_tokens")),
             _kind(proxy.get("effective_tokens"), "exact")),
            ("BODY PARAMS",
             (f"{float(proxy.get('body_params')) / 1e6:.2f} M" if proxy.get("body_params") else "N/A"),
             _kind(proxy.get("body_params"), proxy.get("body_params_kind", "exact"))),
            ("FLOPs / TOKEN", _fmt_int(proxy.get("flops_per_token")),
             f"{_kind(proxy.get('flops_per_token'), proxy.get('flops_per_token_kind', 'unknown'))}"
             + (f" | baseline {_fmt_int(base.get('flops_per_token'))}"
                if base.get("flops_per_token") else "")),
            ("ELAPSED", (f"{_fmt(proxy.get('elapsed_s'), '.2f')} s") if proxy else "N/A", ""),
            ("VOCAB", _fmt_int(result.get("vocab_size")), ""),
        ]

        def _card(label: str, value: str, sub: str) -> None:
            with dpg.group():
                dpg.add_text(label, color=tokens["border_l1_ctrl"])
                color = tokens["accent"] if value != "N/A" else tokens["border_l1_ctrl"]
                dpg.add_text(value, color=color)
                if sub:
                    dpg.add_text(sub, color=tokens["text_secondary"])

        with dpg.table(header_row=False, parent="wt_results_group",
                       policy=dpg.mvTable_SizingStretchProp, borders_innerH=False,
                       borders_innerV=False, pad_outerX=False):
            dpg.add_table_column()
            dpg.add_table_column()
            for i in range(0, len(cards), 2):
                with dpg.table_row():
                    for label, value, sub in cards[i:i + 2]:
                        with dpg.table_cell():
                            _card(label, value, sub)

        if status == WT_CANCELLED:
            dpg.add_text(
                "CANCELLED: 本次运行已被手动停止。" if not is_en() else "CANCELLED: run stopped by the user.",
                parent="wt_results_group", color=tokens["error"], wrap=380,
            )
        if result:
            # Small-model disclaimer (bilingual, amber): a proxy-scale negative result is
            # about training efficiency *at that scale*; it is not evidence against the
            # full architecture.  The proxy/full parameter ratio makes the scale gap explicit.
            try:
                full_body = int(state.inf_full.ledger.body_params) if state.inf_full else 0
                proxy_body = int(state.inf_proxy.ledger.body_params) if state.inf_proxy else 0
                ratio = f"{100.0 * proxy_body / full_body:.1f}%" if full_body > 0 else "n/a"
            except Exception:  # noqa: BLE001 - a missing ledger must not hide the result
                ratio = "n/a"
            zh = (
                "代理规模结论：该负结果只描述训练效率在「当前代理规模」下的表现，"
                f"本身不能否定完整架构（代理/完整 body 参数量 = {ratio}）。"
            )
            en = (
                "Proxy-scale caveat: a negative result describes training efficiency at that "
                "scale and does not by itself refute the full architecture "
                f"(proxy/full body params = {ratio})."
            )
            if result.get("mode") == "synthetic":
                zh = "（合成 token 仅用于执行正确性检查）" + zh
                en = "(synthetic tokens check execution only) " + en
            dpg.add_text(zh, parent="wt_results_group", color=tokens["accent"], wrap=380)
            dpg.add_text(en, parent="wt_results_group", color=tokens["accent"], wrap=380)
        elif not result and status == WT_IDLE:
            dpg.add_text(
                "运行风洞后这里会填入本次实验的实测数据。"
                if not is_en() else "Run the Wind Tunnel to fill these cards with measured values.",
                parent="wt_results_group", color=tokens["border_l1_ctrl"], wrap=380,
            )

    def _render_wt_fidelity() -> None:
        """[05] PROXY FIDELITY: original vs proxy, each row PRESERVED or before → after."""
        if not dpg.does_item_exist("wt_fidelity_group"):
            return
        dpg.delete_item("wt_fidelity_group", children_only=True)
        tokens = get_tokens()
        try:
            report = state.proxy_fidelity_report()
        except Exception as exc:  # noqa: BLE001 - the panel must never take the UI down
            dpg.add_text(f"fidelity report unavailable: {exc}", parent="wt_fidelity_group",
                         color=tokens["error"], wrap=380)
            return
        for row in report.get("rows", []):
            preserved = row.get("status") == "PRESERVED"
            with dpg.group(horizontal=True, parent="wt_fidelity_group"):
                dpg.add_text(f"{row.get('label', '')}:", color=tokens["text_secondary"])
                dpg.add_text(
                    "PRESERVED" if preserved else row.get("display", ""),
                    color=tokens["success"] if preserved else tokens["accent"],
                )
        lock_note = report.get("lock_note")
        if lock_note:
            dpg.add_text(
                lock_note, parent="wt_fidelity_group",
                color=tokens["text_secondary"], wrap=380,
            )
        for notice in report.get("notices", []):
            dpg.add_text(f"NOTICE: {notice}", parent="wt_fidelity_group",
                         color=tokens["error"], wrap=380)
        if not report.get("notices"):
            dpg.add_text(
                "Proxy is structurally faithful on these axes.",
                parent="wt_fidelity_group", color=tokens["border_l1_ctrl"], wrap=380,
            )

    def _ensure_diagram_context_menu() -> None:
        """Right-click menu for the drawlist views, styled exactly like the node editor's.

        L0 overview and L2 used to have no right-click menu at all while L0 edit / L1 / L3
        had one, which read as "different menu styles per level".
        """
        tag = "diagram_context_menu"
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
        if not free_dangling_ui_tag(tag):
            return
        tokens = get_tokens()
        # Explicit parent= adds (never ``with dpg.window``): a failed add cannot pop
        # an enclosing container off DPG's container stack.
        try:
            dpg.add_window(
                tag=tag, popup=True, show=False, no_title_bar=True,
                no_resize=True, autosize=False, width=260,
            )
            dpg.add_menu_item(label="适配全图 (Fit All)", parent=tag, callback=lambda: _viewport_command("fit"))
            dpg.add_menu_item(label="聚焦选中 (Frame Selected)", parent=tag, callback=lambda: _viewport_command("frame"))
            dpg.add_menu_item(label="重置视图 (Reset View)", parent=tag, callback=lambda: _viewport_command("reset"))
            dpg.add_separator(parent=tag)
            dpg.add_menu_item(label="撤销 Undo", parent=tag, callback=lambda: _undo())
            dpg.add_menu_item(label="重做 Redo", parent=tag, callback=lambda: _redo())
            dpg.add_text(
                "当前为只读视图（总览 / 模块）：编辑请先进入编图模式" if not is_en()
                else "read-only view (overview / module): switch to Graph Edit to modify nodes",
                parent=tag,
                color=tokens["border_l1_ctrl"],
            )
            try:
                from weasellm.ui.theme import get_compact_panel_theme

                dpg.bind_item_theme(tag, get_compact_panel_theme())
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001 - menu failure must not break the view
            try:
                dpg.empty_container_stack()
            except Exception:  # noqa: BLE001
                pass
            return

        def _open_diagram_ctx() -> None:
            # Guard against a stale registry firing after switching back to a graph
            # view: the node editor owns right-click there, never the diagram menu.
            if _current_view_kind() == "graph":
                return
            # Right-click inside the floating Tab palette belongs to the palette.
            if _cursor_over_tab_search():
                return
            pos = dpg.get_mouse_pos(local=False)
            if pos and dpg.does_item_exist(tag):
                dpg.configure_item(tag, show=True, pos=[int(pos[0]), int(pos[1])])

        if dpg.does_item_exist("diagram_ctx_handler_reg"):
            dpg.delete_item("diagram_ctx_handler_reg")
        if free_dangling_ui_tag("diagram_ctx_handler_reg"):
            try:
                # Explicit parent: no ``with dpg.handler_registry`` stack risk.
                dpg.add_handler_registry(tag="diagram_ctx_handler_reg")
                dpg.add_mouse_click_handler(
                    button=dpg.mvMouseButton_Right,
                    callback=lambda: _open_diagram_ctx(),
                    parent="diagram_ctx_handler_reg",
                )
            except Exception:  # noqa: BLE001 - menu degrades, view lives
                try:
                    dpg.delete_item("diagram_ctx_handler_reg")
                except Exception:  # noqa: BLE001
                    pass
                free_dangling_ui_tag("diagram_ctx_handler_reg")

    def _render_active_view() -> None:
        # Every canvas rebuild closes the floating Tab palette *before* tearing down
        # widgets, so it can never survive/overlap a rebuild (and no palette window is
        # deleted/recreated while its search input has focus).
        _close_tab_search()
        # Persist the drags of the canvas that is being replaced *before* the view is
        # rebuilt.  Navigation may already name the new target, so resolve the blueprint
        # by the key the live widgets were drawn from (a derived L3 preview is not in
        # ``state.blueprint``).  An unknown/None key is a no-op.
        try:
            live_key = get_live_graph_key()
            if live_key is not None:
                sync_node_positions(state.blueprint_for_graph(live_key), live_key)
        except Exception:  # noqa: BLE001 - a stale canvas must never break a refresh
            pass
        _track_preview_edit()
        _heal_stale_navigation()
        top_lvl, top_id = state.nav_stack[-1]
        view_kind = _current_view_kind()
        # Exactly one right-click menu may be live: the node editor's in graph views,
        # the drawlist menu in L0-overview / L2.  Deleting the other handler here (not
        # only its window) prevents a stale registry from firing the wrong menu.
        if view_kind == "graph":
            _remove_ui_tag("diagram_context_menu")
            _remove_ui_tag("diagram_ctx_handler_reg")
            # The canvas rebuilds its own menu/handler; drop the old pair first so a
            # failed render cannot leave a stale menu (or handler) behind.
            _remove_ui_tag("canvas_context_menu")
            _remove_ui_tag("canvas_ctx_handler_reg")
        else:
            _remove_ui_tag("canvas_context_menu")
            _remove_ui_tag("canvas_ctx_handler_reg")
        if view_kind != "graph":
            # A floating node palette must never hover over a non-graph view.
            _close_tab_search()
        if view_kind in ("diagram", "module"):
            _ensure_diagram_context_menu()
        # P1: the L0 overview opens fitted + centred.  This is a one-shot absolute
        # camera per loaded graph (see ``_ensure_l0_default_camera``), applied before
        # the drawing is built so the very first frame is already centred.
        if top_lvl == "L0" and not state.l0_edit_mode:
            _ensure_l0_default_camera()
        elif _current_view_kind() == "graph":
            # The node editor fills its slot, so a newly entered graph gets the same
            # one-shot absolute Fit All camera (otherwise the inherited camera clips
            # the right-hand nodes).
            _ensure_graph_default_camera()
        viewport = state.viewport()
        view_size = _canvas_view_size()
        if top_lvl == "L0":
            if state.l0_edit_mode:
                sync_node_positions(state.blueprint, "root")
                render_node_canvas(
                    "canvas_container",
                    state.blueprint,
                    "root",
                    state=state,
                    on_graph_change=_refresh_ledger_only,
                    on_jump_subgraph=_dive_into_l1,
                    zoom=viewport.zoom,
                    pan=(viewport.pan_x, viewport.pan_y),
                    view_size=view_size,
                    on_add_node=_add_node,
                allowed_node_types=_node_types_for_level(state.nav_stack[-1][0]),
                    on_delete_selected=_delete_selected,
                    on_copy=_copy_selection,
                    on_paste=_paste_nodes,
                    on_paste_shared=lambda: _paste_nodes(shared=True),
                    on_duplicate=_duplicate_selection,
                    on_select_all=_select_all,
                    on_undo=_undo,
                    on_redo=_redo,
                    on_fit_all=_fit_all,
                    on_frame_selected=_frame_selected,
                    on_reset_view=_reset_view,
                )
            else:
                dpg.configure_item("canvas_container", width=-1, height=-1)
                # The overview renders a diagram, not a node graph: no graph key to sync
                # here (drags were already persisted at the top of this function).
                sync_node_positions(state.blueprint, None)
                clear_live_canvas()  # no node editor here: drop the stale editor id
                render_2d_diagram(
                    "canvas_container",
                    state,
                    zoom=viewport.zoom,
                    on_select_layer=_select_layer,
                    on_selection_changed=_diagram_selection_changed,
                )
        elif top_lvl == "L1":
            sync_node_positions(state.blueprint, top_id)
            render_node_canvas(
                "canvas_container",
                state.blueprint,
                top_id,
                state=state,
                on_graph_change=_refresh_ledger_only,
                on_jump_subgraph=_dive_into_module,
                zoom=viewport.zoom,
                pan=(viewport.pan_x, viewport.pan_y),
                view_size=view_size,
                on_add_node=_add_node,
                allowed_node_types=_node_types_for_level(state.nav_stack[-1][0]),
                on_delete_selected=_delete_selected,
                on_undo=_undo,
                on_redo=_redo,
                on_fit_all=_fit_all,
                on_frame_selected=_frame_selected,
                on_reset_view=_reset_view,
            )
        elif top_lvl == "L2":
            dpg.configure_item("canvas_container", width=-1, height=-1)
            # L2 is a module drawlist, not a node graph (drags were persisted above).
            sync_node_positions(state.blueprint, None)
            clear_live_canvas()  # the L2 drawlist replaces the node editor
            render_module_internals(
                "canvas_container",
                state,
                top_id,
                _refresh_ledger_and_view,
                on_dive_l3=_dive_into_l3,
                on_selection_changed=_diagram_selection_changed,
            )
        else:
            # ``view_blueprint`` injects the read-only L3 preview (when the module is
            # still native) into a throw-away copy; the project blueprint is untouched.
            bp_view = state.view_blueprint()
            sync_node_positions(bp_view, f"L3:{top_id}")
            # Capture the L3 node rectangles *before* the container is torn down: this
            # branch recreates ``l3_editor_wrap``, so render_node_canvas would otherwise
            # find no live node to measure and Frame Selected would centre an estimate.
            capture_live_sizes()
            dpg.delete_item("canvas_container", children_only=True)
            dpg.configure_item("canvas_container", width=-1, height=-1)
            free_dangling_ui_tag("l3_editor_wrap")
            with dpg.child_window(parent="canvas_container", tag="l3_editor_wrap", border=False):
                pass
            render_node_canvas(
                "l3_editor_wrap",
                bp_view,
                f"L3:{top_id}",
                state=state,
                on_graph_change=_refresh_ledger_only,
                zoom=viewport.zoom,
                pan=(viewport.pan_x, viewport.pan_y),
                view_size=view_size,
                on_add_node=_add_node,
                allowed_node_types=_node_types_for_level(state.nav_stack[-1][0]),
                on_delete_selected=_delete_selected,
                on_undo=_undo,
                on_redo=_redo,
                on_fit_all=_fit_all,
                on_frame_selected=_frame_selected,
                on_reset_view=_reset_view,
            )
            # Inline TensorWrangle code editor if a Wrangle node exists in this L3 graph
            l3_sg = bp_view.l3_graphs.get(top_id)
            if l3_sg is not None:
                wrangle = next((n for n in l3_sg.nodes if n.type == "TensorWrangle"), None)
                if wrangle is not None:
                    d_model = state.blueprint.global_config.d_model
                    init_val = str(wrangle.params.get("init_code", ""))
                    fwd_val = str(wrangle.params.get("forward_code", ""))
                    ok, status_msg = _check_wrangle_syntax(init_val, fwd_val)
                    with dpg.child_window(parent="canvas_container", height=150, border=True):
                        with dpg.group(horizontal=True):
                            if state.plain_mode:
                                dpg.add_text("自定义张量变换：算子 #1", color=(210, 150, 255))
                                dpg.add_text(
                                    f"  |  输入形状 [批大小, 序列长, {d_model}] → 输出形状 [批大小, 序列长, {d_model}]",
                                    color=(150, 215, 255),
                                )
                            else:
                                dpg.add_text(f"TensorWrangle 代码编辑: {wrangle.id}", color=(210, 150, 255))
                                dpg.add_text(
                                    f"  |  输入 x: [B, S, {d_model}]  →  输出 out: [B, S, {d_model}]",
                                    color=(150, 215, 255),
                                )
                            dpg.add_text(
                                f"  |  {status_msg}",
                                tag="wrangle_syntax_status",
                                color=(110, 235, 140) if ok else (255, 105, 105),
                            )
                        dpg.add_input_text(
                            label="初始化代码" if state.plain_mode else "init_code",
                            default_value=init_val,
                            width=780,
                            user_data=wrangle,
                            callback=lambda s, a, w: _update_wrangle(w, "init_code", a),
                        )
                        dpg.add_input_text(
                            label="前向计算代码" if state.plain_mode else "forward_code",
                            default_value=fwd_val,
                            multiline=True,
                            height=64,
                            width=780,
                            user_data=wrangle,
                            callback=lambda s, a, w: _update_wrangle(w, "forward_code", a),
                        )
        # A camera change that only makes sense once the new drawing exists (the L0
        # default fit / Reset View / Frame Selected) scrolls its content into the
        # middle right here.  The value is True for "centre the drawing" and
        # "selection" for "centre the selected box".
        recentre = zoom_state.pop("recentre_after_render", False)
        if recentre:
            _recentre_diagram_scroll(selection=(recentre == "selection"))
        # Cursor-anchored zoom on the drawlist views is completed once the drawing
        # exists again: the deferred scroll offset keeps the point under the mouse.
        _apply_pending_scroll()

    def _update_wrangle(node_obj, field: str, val: str) -> None:
        node_obj.params[field] = val
        ok, status_msg = _check_wrangle_syntax(
            str(node_obj.params.get("init_code", "")),
            str(node_obj.params.get("forward_code", "")),
        )
        if dpg.does_item_exist("wrangle_syntax_status"):
            dpg.set_value("wrangle_syntax_status", f"  |  {status_msg}")
            dpg.configure_item("wrangle_syntax_status", color=(110, 235, 140) if ok else (255, 105, 105))
        state.recompute()
        _refresh_ledger_only()

    def _refresh_right_headers() -> None:
        if dpg.does_item_exist("brand_bar_slot"):
            dpg.delete_item("brand_bar_slot", children_only=True)
            if get_active_theme() == "amber":
                bw = 896
                try:
                    lp_w = int(dpg.get_item_rect_size("left_panel")[0])
                    if lp_w > 300:
                        bw = lp_w - 8
                except Exception:
                    pass
                bh = 46
                bdl = dpg.add_drawlist(width=bw, height=bh, parent="brand_bar_slot")
                dpg.draw_rectangle((0, 0), (bw, bh), color=(120, 96, 43, 255), fill=(14, 16, 11, 255), parent=bdl)
                draw_ermine_emblem(bdl, 44.0, 23.0, 15.0)
                dpg.draw_text((90, 7), "WEASELLM", color=(245, 184, 46, 255), size=18, parent=bdl)
                dpg.draw_text((90, 26), "NEURAL ARCHITECTURE LABORATORY", color=(152, 128, 71, 255), size=12, parent=bdl)
                rx = max(360, bw - 226)
                dpg.draw_rectangle((rx, 15), (rx + 8, 23), color=(164, 181, 121, 255), fill=(164, 181, 121, 255), parent=bdl)
                dpg.draw_text((rx + 16, 11), "SYSTEM READY", color=(164, 181, 121, 255), size=13, parent=bdl)
                dpg.draw_text((rx + 118, 11), "ALPHA / SYS.01", color=(152, 128, 71, 255), size=13, parent=bdl)
        _hdr_w = 380
        try:
            _rp_w = int(dpg.get_item_rect_size("right_panel")[0])
            if _rp_w > 120:
                _hdr_w = _rp_w - 16
        except Exception:
            _hdr_w = 380
        tok = get_tokens()
        bp_name = state.blueprint.meta.name
        if dpg.does_item_exist("inspector_header_slot"):
            dpg.delete_item("inspector_header_slot", children_only=True)
            if get_active_theme() == "amber":
                draw_inverted_header(
                    "inspector_header_slot",
                    "[01]",
                    "模型核心参数" if not is_en() else "MODEL PARAMETERS",
                    bp_name,
                    width=_hdr_w,
                )
            else:
                dpg.add_text(
                    f"{'Blueprint' if is_en() else '当前蓝图'}: {bp_name}",
                    parent="inspector_header_slot",
                    color=(180, 220, 255),
                )
        if dpg.does_item_exist("ledger_header_slot"):
            dpg.delete_item("ledger_header_slot", children_only=True)
            if get_active_theme() == "amber":
                draw_inverted_header(
                    "ledger_header_slot",
                    "[02]",
                    "RESOURCE TELEMETRY" if is_en() else "资源遥测",
                    "STATIC EST.",
                    width=_hdr_w,
                )
            else:
                dpg.add_text(
                    t("panel.ledger"),
                    parent="ledger_header_slot",
                    color=(130, 200, 255),
                )
        if dpg.does_item_exist("plot_header_slot"):
            dpg.delete_item("plot_header_slot", children_only=True)
            if get_active_theme() == "amber":
                draw_inverted_header(
                    "plot_header_slot",
                    "[03]",
                    "WIND TUNNEL" if is_en() else "风洞实验",
                    normalize_wt_status(getattr(state, "wt_status", WT_IDLE)),
                    width=_hdr_w,
                )
            else:
                dpg.add_text(
                    t("panel.plot"),
                    parent="plot_header_slot",
                    color=tok["accent"],
                )
        if dpg.does_item_exist("log_header_slot"):
            dpg.delete_item("log_header_slot", children_only=True)
            if get_active_theme() == "amber":
                draw_inverted_header(
                    "log_header_slot",
                    "[04]",
                    "SYSTEM LOG" if is_en() else "系统日志",
                    width=_hdr_w,
                )
        if dpg.does_item_exist("log_title"):
            dpg.configure_item("log_title", show=(get_active_theme() != "amber"))
            dpg.set_value("log_title", t("panel.log"))
            dpg.configure_item("log_title", color=tok["accent"])

    def _refresh_all() -> None:
        # Preset/project/level switches and any full rebuild dismiss the palette first.
        _close_tab_search()
        if dpg.does_item_exist("menu_presets"):
            dpg.configure_item("menu_presets", label=t("menu.presets"))
        if dpg.does_item_exist("menu_edit"):
            dpg.configure_item("menu_edit", label=t("menu.edit"))
        if dpg.does_item_exist("menu_actions"):
            dpg.configure_item("menu_actions", label=t("menu.actions"))
        if dpg.does_item_exist("menu_project"):
            dpg.configure_item("menu_project", label=t("menu.project"))
        _project_refresh_panel()
        if dpg.does_item_exist("wt_plot"):
            dpg.configure_item("wt_plot", label=t("panel.plot"))
        if dpg.does_item_exist("wt_x_axis"):
            dpg.configure_item("wt_x_axis", label="")
        if dpg.does_item_exist("wt_y_axis"):
            dpg.configure_item("wt_y_axis", label="")
        tok = get_tokens()
        if dpg.does_item_exist("wt_proxy_series"):
            dpg.configure_item("wt_proxy_series", label=t("panel.series_proxy"))
            dpg.bind_item_theme("wt_proxy_series", get_plot_series_theme(primary=True))
        if dpg.does_item_exist("wt_base_series"):
            dpg.configure_item("wt_base_series", label=t("panel.series_base"))
            dpg.bind_item_theme("wt_base_series", get_plot_series_theme(primary=False))
        _refresh_right_headers()
        _render_wt_results()
        _render_wt_fidelity()
        if dpg.does_item_exist("btn_wt_stop"):
            dpg.configure_item("btn_wt_stop", enabled=state.bench_proc is not None)
        if dpg.does_item_exist("btn_wind_tunnel"):
            dpg.bind_item_theme(
                "btn_wind_tunnel",
                get_danger_red_button_theme() if state.bench_proc is not None else get_primary_button_theme(),
            )

        dpg.delete_item("graph_tabs_bar", children_only=True)
        # Breadcrumb bar
        plain_crumb_map = {
            "llama_block": t("crumb.block"),
            "moe_block": t("crumb.block"),
            "attn": t("crumb.attn"),
            "ffn": t("crumb.ffn"),
        }
        last_crumb = len(state.nav_stack) - 1
        for idx, (lvl, lbl) in enumerate(state.nav_stack):
            if idx > 0:
                dpg.add_text(">", parent="graph_tabs_bar", color=tok["text_secondary"])
            if lvl == "L0":
                disp_lbl = t("crumb.overview")
            elif state.plain_mode or is_en():
                disp_lbl = t("crumb.tensor") if lvl == "L3" else plain_crumb_map.get(lbl, lbl)
            else:
                disp_lbl = "L3 张量图" if lvl == "L3" else lbl
            if idx == last_crumb:
                # Current page: solid #F5B82E pill with #080907 text in amber mode.
                if get_active_theme() == "amber":
                    est_w = int(sum(14 if ord(ch) > 127 else 8.2 for ch in disp_lbl) + 16)
                    pill_dl = dpg.add_drawlist(width=max(76, est_w), height=22, parent="graph_tabs_bar")
                    dpg.draw_rectangle((0, 0), (max(76, est_w), 22), color=tok["accent"], fill=tok["accent"], parent=pill_dl)
                    dpg.draw_text((8, 3), disp_lbl, color=tok["text_black"], size=14, parent=pill_dl)
                else:
                    dpg.add_text(disp_lbl, parent="graph_tabs_bar", color=tok["text_primary"])
            else:
                crumb_btn = dpg.add_button(label=disp_lbl, parent="graph_tabs_bar", user_data=idx, callback=lambda s, a, u: _jump_crumb(u))
                dpg.bind_item_theme(crumb_btn, get_accent_button_theme())
                with dpg.tooltip(crumb_btn):
                    dpg.add_text(t("crumb.back"))

        # Rebuild Add Node menu strictly for current level
        top_lvl, top_id = state.nav_stack[-1]
        if dpg.does_item_exist("add_node_menu"):
            dpg.delete_item("add_node_menu", children_only=True)
            if top_lvl == "L0" and not state.l0_edit_mode:
                # The overview tower has no editable node canvas; keep the entry disabled.
                dpg.add_menu_item(
                    label="请先切换到编图模式或钻入某一层" if not is_en() else "Switch to Graph Edit or dive into a layer",
                    parent="add_node_menu",
                    enabled=False,
                )
            else:
                # One allow-list per level: L0 no longer offers operator nodes and L3 no
                # longer offers block nodes (requested after the "L0 picks other layers'
                # nodes" report).
                for nt in _node_types_for_level(top_lvl):
                    dpg.add_menu_item(
                        label=nt,
                        parent="add_node_menu",
                        user_data=nt,
                        callback=lambda s, a, u: _add_node(u),
                    )

        # L0 Overview / Graph Edit toggle
        if top_lvl == "L0":
            dpg.add_text("│", parent="graph_tabs_bar", color=(88, 102, 124))
            l0_edit_lbl = (
                ("Overview" if state.l0_edit_mode else "Graph Edit")
                if is_en()
                else ("总览视图" if state.l0_edit_mode else "编图模式")
            )
            l0_edit_btn = dpg.add_button(
                label=l0_edit_lbl,
                parent="graph_tabs_bar",
                callback=lambda: _toggle_l0_edit_mode(),
            )
            if state.l0_edit_mode:
                dpg.bind_item_theme(l0_edit_btn, get_accent_button_theme())
            with dpg.tooltip(l0_edit_btn):
                dpg.add_text(
                    "Toggle between L0 Overview and L0 Macro Graph Editor"
                    if is_en()
                    else "切换 L0 架构总览与宏观节点编图模式"
                )
            # B2: a blank project needs a valid block subgraph before Repeat can
            # point at anything, so this action sits right next to the L0 toggle.
            block_btn = dpg.add_button(
                label=t("edit.new_block"),
                parent="graph_tabs_bar",
                callback=lambda: _new_block_subgraph(),
            )
            with dpg.tooltip(block_btn):
                dpg.add_text(
                    "Create a minimal, exportable Transformer block subgraph (Repeat can select it)"
                    if is_en()
                    else "新建一个最小可用的 Transformer 模块子图，Repeat 可直接选择它"
                )

        # L3 module state: native -> derived (read-only preview) -> custom (editable)
        if top_lvl == "L3":
            dpg.add_text("│", parent="graph_tabs_bar", color=(88, 102, 124))
            try:
                _l3_state = state.l3_state_for_key(top_id)
                # B8: only offer conversion when the derived graph will be exact
                # (this also refuses unsatisfiable node-level head overrides).
                _l3_blocker = state.l3_conversion_blocker(top_id)
            except Exception:  # noqa: BLE001 - a malformed key must not break the bar
                _l3_state, _l3_blocker = "native", "无法定位该模块的 L3 定义"
            _l3_convertible = _l3_blocker is None
            if _l3_state == "custom":
                badge = dpg.add_text(
                    "已物化 · Custom" if not is_en() else "Custom graph",
                    parent="graph_tabs_bar",
                    color=(164, 181, 121),
                )
                with dpg.tooltip(badge):
                    dpg.add_text(
                        "This subgraph takes over codegen; edits are persisted"
                        if is_en()
                        else "该子图已接管 Codegen，所有编辑都会持久化"
                    )
            else:
                conv_lbl = "Convert to Editable" if is_en() else "转换为可编辑子图"
                conv_btn = dpg.add_button(
                    label=conv_lbl,
                    parent="graph_tabs_bar",
                    callback=lambda: _materialize_l3() if _l3_convertible else None,
                    enabled=_l3_convertible,
                )
                with dpg.tooltip(conv_btn):
                    if _l3_convertible:
                        dpg.add_text(
                            "Derived view is read-only and does NOT affect the exported model. "
                            "Convert to make it editable (and codegen-owned)."
                            if is_en()
                            else "派生视图是只读的，不会影响导出模型；转换为可编辑子图后才会接管 Codegen。"
                        )
                    else:
                        dpg.add_text(_l3_blocker or (
                            "Conversion is disabled: this module type would not be numerically "
                            "equivalent. Keep it native."
                            if is_en()
                            else "暂不可转换：转换后无法保证数值等价，请保持原生模块。"
                        ))

        # Loop fold/expand toggle in Level 0 Overview when root graph has Repeat
        if top_lvl == "L0" and not state.l0_edit_mode and any(n.type in ("Repeat", "Loop") for n in state.blueprint.graph.nodes):
            dpg.add_text("│", parent="graph_tabs_bar", color=(88, 102, 124))
            exp_lbl = (
                ("Fold Loops" if state.expand_loops else "Expand Loops")
                if is_en()
                else ("折叠循环" if state.expand_loops else "展开循环")
            )
            exp_btn = dpg.add_button(
                label=exp_lbl,
                parent="graph_tabs_bar",
                callback=lambda: _toggle_expand_loops(),
            )
            if state.expand_loops:
                dpg.bind_item_theme(exp_btn, get_accent_button_theme())
            with dpg.tooltip(exp_btn):
                dpg.add_text(
                    "Expand or fold Repeat loop execution instances"
                    if is_en()
                    else "展开或折叠 Repeat 循环的逐轮执行实例"
                )

        # Shared vs Unique banner in Level 1
        if top_lvl == "L1":
            dpg.add_text("│", parent="graph_tabs_bar", color=(88, 102, 124))
            unique_btn = dpg.add_button(
                label="独立定制此层" if state.plain_mode else "转为独立副本 (Make Unique)",
                parent="graph_tabs_bar",
                user_data=top_id,
                callback=lambda s, a, u: _make_unique(u),
            )
            dpg.bind_item_theme(unique_btn, get_accent_button_theme())

        dpg.add_text("│", parent="graph_tabs_bar", color=(88, 102, 124))
        mode_lbl = t("mode.beginner") if state.plain_mode else t("mode.hardcore")
        mode_btn = dpg.add_button(label=f"{'模式' if not is_en() else 'Mode'}: {mode_lbl}", parent="graph_tabs_bar", callback=lambda: _toggle_mode())
        with dpg.tooltip(mode_btn):
            dpg.add_text("切换新手 / 硬核术语" if not is_en() else "Switch between beginner and technical wording")
        tut_btn = dpg.add_button(label=t("tutorial.title"), parent="graph_tabs_bar", callback=lambda: _toggle_tutorial())
        with dpg.tooltip(tut_btn):
            dpg.add_text("展开或收起教程面板" if not is_en() else "Show / hide the tutorial panel")
        zoom_out_btn = dpg.add_button(label="-", parent="graph_tabs_bar", callback=lambda: _apply_zoom(state.graph_zoom / 1.1))
        with dpg.tooltip(zoom_out_btn):
            dpg.add_text(
                "缩小画布 (滚轮 也可以以鼠标为中心缩放)"
                if state.plain_mode
                else "Zoom out (the wheel also zooms at the cursor)"
            )
        zoom_in_btn = dpg.add_button(label="+", parent="graph_tabs_bar", callback=lambda: _apply_zoom(state.graph_zoom * 1.1))
        with dpg.tooltip(zoom_in_btn):
            dpg.add_text(
                "放大画布 (滚轮 以鼠标位置为中心缩放)"
                if state.plain_mode
                else "Zoom in (the wheel zooms around the cursor)"
            )
        fit_btn = dpg.add_button(label="Fit All [A]", parent="graph_tabs_bar", callback=lambda: _viewport_command("fit"))
        with dpg.tooltip(fit_btn):
            dpg.add_text(
                "适配全图 (A)：包含 Repeat 容器、残差旁路与文字标注"
                if state.plain_mode
                else "Fit All (A): includes Repeat containers, residual skip arcs and labels"
            )
        frame_btn = dpg.add_button(
            label="聚焦选中 [F]" if not is_en() else "Frame Sel. [F]",
            parent="graph_tabs_bar",
            callback=lambda: _viewport_command("frame"),
        )
        with dpg.tooltip(frame_btn):
            dpg.add_text(
                "聚焦选中节点 (F)；没有选中节点时等同适配全图"
                if state.plain_mode
                else "Frame the selected nodes (F); falls back to Fit All when nothing is selected"
            )
        reset_view_btn = dpg.add_button(
            label="重置视图 [Home]" if not is_en() else "Reset View [Home]",
            parent="graph_tabs_bar",
            callback=lambda: _viewport_command("reset"),
        )
        with dpg.tooltip(reset_view_btn):
            dpg.add_text("一键恢复 100% 缩放与居中视图 (Home)" if state.plain_mode else "Reset zoom to 100% and re-centre the view (Home)")
        dpg.configure_item("tutorial_container", show=state.show_tutorial)
        if state.show_tutorial:
            render_tutorial_banner("tutorial_container", state, _goto_tutorial_step, _toggle_tutorial)
        _render_active_view()
        render_inspector_panel("inspector_container", state, _refresh_ledger_and_view, show_header=False)
        render_ledger_panel("ledger_container", state, show_header=False)
        if dpg.does_item_exist("log_text"):
            dpg.set_value("log_text", state.last_log)

    def _on_mouse_wheel(sender: int | str, app_data: float) -> None:
        """Maya-style: the wheel always zooms at the cursor when it is over the canvas.

        ``Ctrl+Wheel`` remains an alias; everywhere else (panels, lists) the wheel
        keeps its normal scrolling behaviour because the handler simply returns.
        """
        try:
            if _file_dialog_open():
                return  # the modal file browser owns the wheel
            if not _mouse_over_canvas():
                return  # outside the canvas the wheel keeps scrolling normally
            anchor = _canvas_anchor()
            factor = ZOOM_STEP if float(app_data) > 0 else 1.0 / ZOOM_STEP
            _apply_zoom(state.graph_zoom * factor, anchor)
        except Exception:  # noqa: BLE001 - never let a wheel event break the UI
            return

    def _on_middle_drag(sender: int | str, app_data) -> None:
        """Alt+Middle-drag pans at *every* level (node editors and drawlist views)."""
        if _file_dialog_open():
            return  # the modal file browser owns the pointer
        if not _alt_down() or not _mouse_over_canvas():
            return
        # DearPyGui reports drag data as [button, dx, dy] where dx/dy are cumulative
        # since the drag started, so only the delta since the previous event is applied.
        try:
            values = [float(v) for v in app_data]
        except (TypeError, ValueError):
            return
        if len(values) >= 3:
            dx, dy = values[1], values[2]
        elif len(values) == 2:
            dx, dy = values[0], values[1]
        else:
            return
        last = zoom_state.get("pan_drag")
        if last is None:
            last = (0.0, 0.0)
        step_x, step_y = dx - last[0], dy - last[1]
        zoom_state["pan_drag"] = (dx, dy)
        if abs(step_x) < 1e-6 and abs(step_y) < 1e-6:
            return
        _pan_by(step_x, step_y)

    def _on_middle_click(sender: int | str, app_data) -> None:
        """Middle press starts a fresh drag sequence (Alt decides whether it pans)."""
        zoom_state["pan_drag"] = (0.0, 0.0)

    def _on_middle_release(sender: int | str, app_data) -> None:
        zoom_state["pan_drag"] = None

    def _splitter_under_mouse() -> int | None:
        for _i in range(len(SECTION_ORDER) - 1):
            _tag = f"splitter_{_i}"
            try:
                if dpg.does_item_exist(_tag) and dpg.is_item_hovered(_tag):
                    return _i
            except Exception:
                continue
        return None

    def _over_ui_popup() -> bool:
        """True when the cursor is over one of the studio's own popups.

        A left click on a popup menu must not clear the Ctrl+A logical selection
        before the menu item (copy / paste / delete) runs.
        """
        overlays = ["canvas_context_menu", "diagram_context_menu", "tab_search_popup", "log_window"]
        browser_tag = _browser_window_tag()
        if browser_tag is not None:
            overlays.append(browser_tag)
        for _tag in overlays:
            try:
                if not dpg.does_item_exist(_tag):
                    continue
                if dpg.get_item_configuration(_tag).get("show") and dpg.is_item_hovered(_tag):
                    return True
            except Exception:  # noqa: BLE001 - a torn-down popup is simply not hovered
                continue
        return False

    def _on_mouse_click(sender: int | str, app_data) -> None:
        # Any left click outside the floating palette closes it; the click then keeps
        # its normal job.  Clicks inside the palette belong to its widgets.
        _close_tab_search_if_outside()
        if _file_dialog_open():
            return  # a modal dialog keeps its own clicks
        pos = dpg.get_mouse_pos(local=False)
        if _point_in_tab_search(pos):
            return  # search box / rows own this click; never touch canvas selection
        # Second click on an already-selected node dives into its subgraph/module.
        if pos and _current_graph_key() is not None and _mouse_over_canvas():
            handle_canvas_click((float(pos[0]), float(pos[1])))
        if not _over_ui_popup():
            clear_logical_selection()
        _i = _splitter_under_mouse()
        if _i is None:
            zoom_state["split"] = None
            return
        upper = SECTION_ORDER[_i]
        lower = SECTION_ORDER[_i + 1]
        # Capture measured heights (the stretch section's stored value is -1).
        zoom_state["split"] = (
            _i,
            _section_start_height(upper),
            _section_start_height(lower),
        )

    def _on_mouse_release(sender: int | str, app_data) -> None:
        zoom_state["split"] = None
        if _file_dialog_open():
            return
        # Dropping a node on a wire inserts it between producer and consumer.  This
        # only fires when the release follows an actual node move (the position sync
        # records what moved), so plain clicks on panels or menus do nothing.
        try:
            if _current_graph_key() is not None and _drop_dragged_on_wire():
                zoom_state["refresh_all"] = True
        except Exception:  # noqa: BLE001 - a failed insert is reported, never fatal
            pass

    def _on_splitter_drag(sender: int | str, app_data) -> None:
        if _file_dialog_open():
            return
        _split = zoom_state.get("split")
        if _split is None:
            return
        _idx, _start_upper, _start_lower = _split
        _resize_sections(SECTION_ORDER[_idx], SECTION_ORDER[_idx + 1], _start_upper, _start_lower, app_data)

    def _guarded_key(callback: Callable[[], object]):
        """Wrap a global key callback so it is inert while the file dialog is open."""

        def _guarded(*_args, **_kwargs):
            if _file_dialog_open():
                return None
            return callback()

        return _guarded

    def _commit_focused_input() -> bool:
        """Commit the focused parameter input on Enter and keep the current level.

        DearPyGui's input widgets do not fire their callback on Enter unless
        ``on_enter=True`` (they commit on value change / focus loss); the Inspector
        and L2 parameter panels use the default live callbacks.  This Return handler
        invokes the focused widget's own callback with its current value, exactly as
        the GUI dispatcher would, so Enter commits the edit.  It never touches the
        navigation state, and hotkeys stay inert while a text field is being edited.
        """
        if _file_dialog_open():
            return False
        try:
            item = dpg.get_focused_item()
            if not item or not dpg.does_item_exist(item):
                return False
            kind = str(dpg.get_item_type(item) or "")
            if not any(token in kind for token in ("InputText", "InputInt", "InputFloat")):
                return False
            cfg = dpg.get_item_configuration(item) or {}
            # A widget that opted into on_enter=True already gets DPG's own Enter
            # callback; never fire it a second time.
            if cfg.get("on_enter"):
                return False
            callback = cfg.get("callback")
            if callback is None:
                return False
            value = dpg.get_value(item)
            dpg.run_callbacks([(callback, item, value, cfg.get("user_data"))])
            return True
        except Exception:  # noqa: BLE001 - Enter must never escape as a traceback
            return False

    with dpg.handler_registry():
        dpg.add_mouse_wheel_handler(callback=_on_mouse_wheel)
        dpg.add_mouse_click_handler(button=0, callback=_on_mouse_click)
        dpg.add_mouse_click_handler(
            button=dpg.mvMouseButton_Right, callback=_on_global_right_click
        )
        dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Middle, callback=_on_middle_click)
        dpg.add_mouse_release_handler(button=0, callback=_on_mouse_release)
        dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Middle, callback=_on_middle_release)
        dpg.add_mouse_drag_handler(button=0, threshold=0.0, callback=_on_splitter_drag)
        dpg.add_mouse_drag_handler(button=dpg.mvMouseButton_Middle, threshold=0.0, callback=_on_middle_drag)
        dpg.add_key_press_handler(dpg.mvKey_U, callback=_guarded_key(lambda: _hotkey("dive_up")))
        dpg.add_key_press_handler(dpg.mvKey_Back, callback=_guarded_key(lambda: _hotkey("dive_up")))
        dpg.add_key_press_handler(dpg.mvKey_Escape, callback=_guarded_key(_dismiss_tab_search))
        dpg.add_key_press_handler(dpg.mvKey_Return, callback=_guarded_key(_commit_focused_input))
        dpg.add_key_press_handler(dpg.mvKey_Delete, callback=_guarded_key(lambda: _hotkey("delete")))
        dpg.add_key_press_handler(dpg.mvKey_Z, callback=_guarded_key(lambda: _hotkey_undo()))
        dpg.add_key_press_handler(dpg.mvKey_Y, callback=_guarded_key(lambda: _hotkey_redo()))
        dpg.add_key_press_handler(dpg.mvKey_S, callback=_guarded_key(lambda: _hotkey_save()))
        dpg.add_key_press_handler(dpg.mvKey_O, callback=_guarded_key(lambda: _hotkey_open()))
        dpg.add_key_press_handler(dpg.mvKey_S, callback=_guarded_key(lambda: _hotkey_save_as()))
        dpg.add_key_press_handler(
            dpg.mvKey_L,
            callback=_guarded_key(lambda: _auto_layout("vertical" if _shift_down() else "horizontal")),
        )
        dpg.add_key_press_handler(dpg.mvKey_G, callback=_guarded_key(lambda: _auto_layout("semantic")))
        dpg.add_key_press_handler(dpg.mvKey_Tab, callback=_guarded_key(lambda: _open_tab_search()))
        # Node clipboard (modifier-gated; a focused text field keeps the keys).
        dpg.add_key_press_handler(dpg.mvKey_C, callback=_guarded_key(lambda: _hotkey("copy")))
        dpg.add_key_press_handler(dpg.mvKey_V, callback=_guarded_key(lambda: _hotkey("paste")))
        dpg.add_key_press_handler(dpg.mvKey_D, callback=_guarded_key(lambda: _hotkey("duplicate")))
        # Maya-style unified viewport keys (identical at L0 / L1 / L2 / L3).
        dpg.add_key_press_handler(dpg.mvKey_F, callback=_guarded_key(lambda: _viewport_hotkey("frame")))
        dpg.add_key_press_handler(dpg.mvKey_A, callback=_guarded_key(lambda: _hotkey_a()))
        dpg.add_key_press_handler(dpg.mvKey_Home, callback=_guarded_key(lambda: _viewport_hotkey("reset")))

    def _text_editing() -> bool:
        """True when a text/number input has keyboard focus (do not steal Ctrl+C etc.)."""
        try:
            item = dpg.get_focused_item()
            if not item or not dpg.does_item_exist(item):
                return False
            # DPG can leave focus on the palette's search input for a frame after the
            # window is hidden (or after a close requested from its own callback); a
            # hidden palette field must not keep the keyboard from the studio.
            if not _tab_search_is_open():
                try:
                    if item == "tab_search_input":
                        return False
                    if dpg.does_alias_exist("tab_search_input"):
                        if dpg.get_alias_id("tab_search_input") == item:
                            return False
                except Exception:  # noqa: BLE001
                    pass
            kind = str(dpg.get_item_type(item) or "")
        except Exception:  # noqa: BLE001 - no focused item in a fresh context
            return False
        return any(token in kind for token in ("InputText", "InputInt", "InputFloat", "Combo"))

    def _hotkey(action: str) -> bool:
        """Keyboard entry point for node editing (modifier gated, testable seam)."""
        if _file_dialog_open():
            return False
        action = str(action)
        try:
            if _text_editing():
                # The keyboard belongs to the focused inspector / parameter field:
                # typing "u" or pressing Backspace inside a value must never pop the
                # navigation stack (dive_up), and Ctrl+C/V/D/A belong to the field.
                return False
            if action == "copy":
                if _ctrl_down() and not _shift_down():
                    return _copy_selection()
            elif action == "paste":
                if _ctrl_down():
                    return _paste_nodes(shared=_shift_down())
            elif action == "duplicate":
                if _ctrl_down():
                    return _duplicate_selection()
            elif action == "select_all":
                if _ctrl_down():
                    return _select_all()
            elif action == "delete":
                _delete_selected()
                return True
            elif action == "dive_up":
                _dive_up()
                return True
        except Exception as exc:  # noqa: BLE001 - hotkeys must never crash the studio
            _refuse(f"Shortcut failed: {exc}" if is_en() else f"快捷键执行失败: {exc}")
        return False

    def _hotkey_a() -> None:
        """Ctrl+A selects all; plain A is still Fit All."""
        if _ctrl_down():
            _hotkey("select_all")
        else:
            _viewport_hotkey("fit")

    def _hotkey_undo() -> None:
        if _ctrl_down() and not _text_editing():
            _undo()

    def _hotkey_redo() -> None:
        if _ctrl_down() and not _text_editing():
            _redo()

    def _hotkey_save() -> None:
        """Ctrl+S: save in place, or open the shared browser for the first save."""
        if _ctrl_down() and not _shift_down():
            _save_loom()

    def _load_loom_path(path) -> None:
        """Load a ``.loom`` project picked in the file browser and refresh the studio."""
        target = Path(path)
        try:
            state.load_loom(target)
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            state.last_log = f"打开工程失败: {exc}"
            dpg.set_value("log_text", state.last_log)
            return
        state.project_path = target
        _reset_preview_history()
        _invalidate_camera_keys()
        zoom_state["refresh_all"] = True
        dpg.set_value("log_text", state.last_log)
        _project_refresh_panel()

    def _on_loom_selected(sender=None, app_data=None) -> None:
        """Compatibility seam for callers handing over a native-dialog payload."""
        raw = app_data.get("file_path_name") if isinstance(app_data, dict) else app_data
        if raw:
            _load_loom_path(Path(raw))

    def _accept_export_dir(folder) -> None:
        """Export target picked in the browser: remember it and run the fast export."""
        target = Path(folder)
        project, _entry = _current_project_model()
        if project is not None:
            try:
                resolved = target.resolve()
                exports_dir = project.exports_dir.resolve()
            except OSError:
                resolved = target
                exports_dir = project.exports_dir
            if resolved == exports_dir or exports_dir in resolved.parents:
                # A project's exports/ is flat-only: accepting the default export
                # folder exports the current model as <stem>.py + <stem>.json +
                # train.py instead of writing the old bundle layout into it.
                try:
                    target.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise RuntimeError(f"无法创建导出目录: {exc}") from exc
                # Same helper (and therefore the same flat files + log + state) as
                # the top-right export button and Actions -> Export Code.
                _export_current_run(verify=False, target=target)
                return
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"无法创建导出目录: {exc}") from exc
        state.export_dir = target
        _export_current_run(verify=False, target=target)

    def _current_project_model():
        """The Project and ModelEntry owning the open ``.loom``, if any."""
        if state.project_path is None:
            return None, None
        try:
            project = Project.find_for_path(state.project_path)
        except Exception:  # noqa: BLE001 - broken index must not break exporting
            project = None
        if project is None:
            return None, None
        try:
            entry = project.model_for_path(state.project_path)
        except Exception:  # noqa: BLE001
            entry = None
        if entry is None:
            return None, None
        return project, entry

    def _current_project_root() -> Path | None:
        """Project root that owns the current document or the open project."""
        if state.project_path is not None:
            try:
                project = Project.find_for_path(state.project_path)
            except Exception:  # noqa: BLE001 - a broken index must not break dialogs
                project = None
            if project is not None:
                return project.root
        if state.project_root is not None:
            try:
                return Project.open(state.project_root).root
            except Exception:  # noqa: BLE001 - stale/deleted project folder
                return None
        return None

    def _dialog_project_root() -> Path | None:
        """Project context for file dialogs: current project, else last used."""
        root = _current_project_root()
        if root is None:
            try:
                root = browser_state.last_project_root()
            except Exception:  # noqa: BLE001 - persisted state is only a convenience
                root = None
        if root is not None:
            try:
                browser_state.remember_project_root(root)
            except Exception:  # noqa: BLE001
                pass
        return root

    def _remember_project_root(root: Path) -> None:
        try:
            browser_state.remember_project_root(root)
        except Exception:  # noqa: BLE001 - never fail a project action on the state file
            pass

    def _project_dialog_dir(project_root: Path, mode: str) -> Path:
        """models/ for Open/Save, exports/ for Export; the root as a fallback."""
        if mode == "export":
            candidate = project_root / PROJECT_EXPORTS_DIR
        else:
            candidate = project_root / PROJECT_MODELS_DIR
        try:
            if candidate.is_dir():
                return candidate
        except OSError:
            pass
        return project_root

    def _open_browser(mode: str) -> FileBrowserDialog:
        """Open the studio's single in-app file browser (save / open / export)."""
        nonlocal _file_browser
        if _file_browser is not None:
            _file_browser.close()
        project_root = _dialog_project_root()
        if project_root is not None:
            project_dir = _project_dialog_dir(project_root, mode)
        elif state.project_path is not None:
            # Standalone .loom with no project context: keep the old behaviour of
            # starting next to the current document.
            project_dir = state.project_path.parent
        else:
            project_dir = None
        if mode == "open":
            dialog = FileBrowserDialog(
                mode="open",
                title="打开工程 / OPEN PROJECT" if not is_en() else "OPEN PROJECT",
                start_dir=project_dir,
                extension=".loom",
                on_accept=_load_loom_path,
            )
        elif mode == "export":
            if project_root is not None:
                export_start = project_dir
            elif state.export_dir is not None:
                export_start = Path(state.export_dir)
            else:
                export_start = Path.home() / "weasellm_exports"
            dialog = FileBrowserDialog(
                mode="directory",
                title="选择导出目录 / EXPORT TO…" if not is_en() else "EXPORT TO…",
                start_dir=export_start,
                extension="",
                on_accept=_accept_export_dir,
            )
        else:
            dialog = FileBrowserDialog(
                mode="save",
                title="保存工程 / SAVE PROJECT" if not is_en() else "SAVE PROJECT",
                start_dir=project_dir,
                # The file extension is kept in the Type field; the default model
                # name is the loom file stem.
                default_name=state.project_path.stem if state.project_path is not None else "untitled",
                extension=".loom",
                # A first save stores the whole model as a project package folder
                # (<name>/<name>.loom + full_model/ + wind_tunnel/); saving into an
                # existing project keeps the single-file default.
                package=state.project_path is None,
                on_accept=lambda path: tags["save_to_path"](path),
            )
        _file_browser = dialog
        dialog.open()
        return dialog

    def _open_loom() -> None:
        """File -> Open (Ctrl+O): the shared in-app file browser (no native dialog)."""
        _open_browser("open")

    def _set_title_from_project() -> None:
        """Window title follows the current project (untitled before the first save)."""
        try:
            dpg.set_viewport_title(project_window_title(state.project_path))
        except Exception:  # noqa: BLE001 - headless test contexts have no viewport
            pass

    def _hotkey_save_as() -> None:
        if _ctrl_down() and _shift_down():
            _save_loom_as()

    def _hotkey_open() -> None:
        if _ctrl_down():
            _open_loom()

    def _save_loom_as() -> None:
        """Ask for folder + file name in the shared browser (Ctrl+Shift+S)."""
        _open_browser("save")

    def _save_to_path(path, *, package: bool | None = None) -> None:
        """Programmatic save used by tests/automation (same code path as the browser).

        ``package`` comes from the browser's footer checkbox (``accepted_package``);
        when it is true the accepted path is already ``<name>/<name>.loom`` and the
        whole package folder is written by :meth:`AppState.save_project_package`.
        Callers may also drive this directly (tests/CLI) without a live dialog.
        """
        target = Path(path)
        if target.suffix.lower() != ".loom":
            target = target.with_suffix(".loom")
        if package is None:
            browser = tags.get("file_browser")
            dialog = browser() if callable(browser) else None
            # ``_deliver`` calls this callback before it closes the browser, so an
            # *open* browser's checkbox is the one that just accepted the path.
            package = bool(
                getattr(dialog, "accepted_package", False)
                if getattr(dialog, "is_open", False)
                else False
            )
        try:
            if package:
                # state.save_project_package() logs "已保存工程包: <dir>" itself.
                state.save_project_package(target, target.parent)
            else:
                state.save_loom(target)
                state.last_log = f"已保存: {target}"
        except Exception as exc:  # noqa: BLE001 - the footer/log must show the failure
            state.last_log = f"保存失败: {exc}"
            if dpg.does_item_exist("log_text"):
                dpg.set_value("log_text", state.last_log)
            return
        _set_title_from_project()
        _project_refresh_panel()
        if dpg.does_item_exist("log_text"):
            dpg.set_value("log_text", state.last_log)

    def _save_loom() -> None:
        """Ctrl+S: the first save asks for a folder + name, later saves are in place."""
        if state.project_path is None:
            _save_loom_as()
            return
        try:
            state.save_loom()
        except Exception as exc:  # noqa: BLE001
            state.last_log = f"保存失败: {exc}"
            dpg.set_value("log_text", state.last_log)
            return
        _set_title_from_project()
        _project_refresh_panel()
        dpg.set_value("log_text", state.last_log)

    # ------------------------------------------------------------------
    # Lightweight Project manager: several independent models, one flat exports/
    # ------------------------------------------------------------------
    project_ui: dict[str, object] = {"selected_id": None}

    def _project() -> Project | None:
        if state.project_root is None:
            return None
        try:
            project = Project.open(state.project_root)
        except Exception as exc:  # noqa: BLE001 - a bad index must not crash the studio
            _log(f"工程索引读取失败: {exc}")
            return None
        if state.project_root != project.root:
            state.project_root = project.root
        return project

    def _project_selected_entry(project: Project | None = None):
        project = project or _project()
        if project is None:
            return None
        raw = None
        if dpg.does_item_exist("project_model_list"):
            try:
                raw = dpg.get_value("project_model_list")
            except Exception:  # noqa: BLE001
                raw = None
        if raw:
            for entry in project.list_models():
                if entry.name == str(raw):
                    project_ui["selected_id"] = entry.model_id
                    return entry
        selected_id = project_ui.get("selected_id")
        if selected_id:
            try:
                return project.get_model(str(selected_id))
            except KeyError:
                project_ui["selected_id"] = None
        return project.current_model()

    def _model_params_hint(project: Project, entry) -> str:
        try:
            active = (
                project.model_for_path(state.project_path)
                if state.project_path is not None
                else None
            )
            if active is not None and active.model_id == entry.model_id and state.inf_full is not None:
                return format_params(state.inf_full.ledger.total_params)
            snapshot = project.snapshot_model(entry)
            if snapshot.get("params") is not None:
                return format_params(int(snapshot["params"]))
        except Exception:  # noqa: BLE001 - the hint is informational only
            pass
        return "—"

    def _project_refresh_detail() -> None:
        if not dpg.does_item_exist("project_model_detail"):
            return
        project = _project()
        if project is None:
            dpg.set_value("project_model_detail", "")
            return
        entry = _project_selected_entry(project)
        if entry is None:
            dpg.set_value(
                "project_model_detail",
                "（尚无模型，点击“添加当前模型到工程”）" if not is_en() else "(no models yet)",
            )
            return
        exported = (
            project.resolve_path(entry.python_path).is_file()
            and project.resolve_path(entry.config_path).is_file()
        )
        dpg.set_value(
            "project_model_detail",
            f"{entry.name}\nmodel_id: {entry.model_id}\n蓝图: {entry.path}\n"
            f"导出: {entry.python_path if exported else '未导出'}  "
            f"参数: {_model_params_hint(project, entry)}",
        )

    def _project_refresh_panel(select_id: str | None = None) -> None:
        if not dpg.does_item_exist("project_model_list"):
            return
        project = _project()
        if project is None:
            dpg.configure_item("project_model_list", items=[])
            if dpg.does_item_exist("project_path_text"):
                dpg.set_value(
                    "project_path_text",
                    "当前工程: (未打开)" if not is_en() else "Project: (none)",
                )
            project_ui["selected_id"] = None
            _project_refresh_detail()
            return
        entries = project.list_models()
        names = [entry.name for entry in entries]
        ids = {entry.model_id for entry in entries}
        target_id = select_id or project_ui.get("selected_id")
        if target_id not in ids:
            current = project.current_model()
            target_id = (
                current.model_id
                if current is not None
                else (entries[0].model_id if entries else None)
            )
        project_ui["selected_id"] = target_id
        dpg.configure_item("project_model_list", items=names)
        selected_name = next(
            (entry.name for entry in entries if entry.model_id == target_id), ""
        )
        try:
            dpg.set_value("project_model_list", selected_name)
        except Exception:  # noqa: BLE001
            pass
        if dpg.does_item_exist("project_path_text"):
            dpg.set_value("project_path_text", f"当前工程: {project.root}")
        _project_refresh_detail()

    def _project_show_window() -> None:
        if dpg.does_item_exist("project_window"):
            dpg.configure_item("project_window", show=True)
        project = _project()
        _project_refresh_panel()
        if project is None:
            _log("尚未打开工程：请先新建或打开工程（工程菜单）" if not is_en() else "No project open")

    def _project_new_dialog():
        nonlocal _file_browser
        if _file_browser is not None:
            _file_browser.close()
        dialog = FileBrowserDialog(
            mode="save",
            title="新建工程 / NEW PROJECT" if not is_en() else "NEW PROJECT",
            start_dir=Path.home(),
            default_name="weasellm_project",
            extension="",
            package=False,
            on_accept=_project_create_at,
        )
        _file_browser = dialog
        dialog.open()
        return dialog

    def _project_create_at(path) -> None:
        target = Path(path)
        try:
            project = Project.create(target)
        except Exception as exc:  # noqa: BLE001
            _log(f"新建工程失败: {exc}")
            return None
        state.project_root = project.root
        _remember_project_root(project.root)
        project_ui["selected_id"] = None
        _project_refresh_panel()
        _log(f"已创建工程: {project.root}")
        return project

    def _project_open_dialog():
        nonlocal _file_browser
        if _file_browser is not None:
            _file_browser.close()
        dialog = FileBrowserDialog(
            mode="open",
            title="打开工程 / OPEN PROJECT" if not is_en() else "OPEN PROJECT",
            start_dir=(
                state.project_root
                if state.project_root is not None
                else browser_state.last_project_root() or Path.home()
            ),
            extension=".json",
            on_accept=_project_open_at,
        )
        _file_browser = dialog
        dialog.open()
        return dialog

    def _project_open_at(path) -> None:
        candidate = Path(path)
        try:
            if candidate.is_file() and candidate.name != PROJECT_INDEX_NAME:
                project = Project.find_for_path(candidate) or Project.open(candidate.parent)
            else:
                project = Project.open(candidate.parent if candidate.is_file() else candidate)
        except Exception as exc:  # noqa: BLE001
            _log(f"打开工程失败: {exc}")
            return None
        state.project_root = project.root
        _remember_project_root(project.root)
        project_ui["selected_id"] = None
        entry = project.current_model()
        if entry is not None and project.resolve_path(entry.path).is_file():
            _load_loom_path(project.resolve_path(entry.path))
            _set_title_from_project()
            _log(f"已打开工程: {project.root}（当前模型: {entry.name}）")
        elif entry is not None:
            _log(f"已打开工程: {project.root}（模型文件缺失: {entry.path}）")
        else:
            _log(f"已打开工程: {project.root}（尚无模型）")
        _project_refresh_panel()
        return project

    def _project_add_current():
        project = _project()
        if project is None:
            _log("尚未打开工程：请先新建或打开工程" if not is_en() else "No project open")
            return None
        if state.project_path is not None and state.project_root == project.root:
            existing = project.model_for_path(state.project_path)
            if existing is not None:
                project.set_current(existing.model_id)
                project_ui["selected_id"] = existing.model_id
                _project_refresh_panel(existing.model_id)
                _log(f"当前模型已在工程中: {existing.name}")
                return existing
        name = state.project_path.stem if state.project_path is not None else "model"
        try:
            entry = project.add_model(name, state.blueprint, activate=True)
        except Exception as exc:  # noqa: BLE001
            _log(f"添加模型失败: {exc}")
            return None
        state.project_path = project.resolve_path(entry.path)
        state.project_root = project.root
        _remember_project_root(project.root)
        state.dirty = False
        project_ui["selected_id"] = entry.model_id
        _project_refresh_panel(entry.model_id)
        _set_title_from_project()
        _log(f"已添加模型到工程: {entry.name} (model_id={entry.model_id})")
        return entry

    def _project_open_selected():
        project = _project()
        if project is None:
            _log("尚未打开工程：请先新建或打开工程" if not is_en() else "No project open")
            return None
        entry = _project_selected_entry(project)
        if entry is None:
            _log("工程中还没有模型" if not is_en() else "The project has no models yet")
            return None
        path = project.resolve_path(entry.path)
        if not path.is_file():
            _log(f"模型文件不存在: {path}")
            return None
        _load_loom_path(path)
        _set_title_from_project()
        project_ui["selected_id"] = entry.model_id
        _project_refresh_panel(entry.model_id)
        return entry

    def _same_resolved(first, second) -> bool:
        try:
            return Path(first).resolve() == Path(second).resolve()
        except OSError:
            return False

    def _project_rename(new_name: str | None = None):
        project = _project()
        if project is None:
            _log("尚未打开工程：请先新建或打开工程" if not is_en() else "No project open")
            return None
        entry = _project_selected_entry(project)
        if entry is None:
            _log("工程中还没有模型" if not is_en() else "The project has no models yet")
            return None
        if new_name is None and dpg.does_item_exist("project_rename_input"):
            new_name = dpg.get_value("project_rename_input")
        name = str(new_name or "").strip()
        if not name:
            _log("请输入新的模型名称" if not is_en() else "Enter a new model name")
            return None
        old_name = entry.name
        was_open = state.project_path is not None and _same_resolved(
            state.project_path, project.resolve_path(entry.path)
        )
        try:
            renamed = project.rename_model(entry.model_id, name)
        except Exception as exc:  # noqa: BLE001
            _log(f"重命名失败: {exc}")
            return None
        if was_open:
            state.project_path = project.resolve_path(renamed.path)
            state.project_root = project.root
            _set_title_from_project()
        project_ui["selected_id"] = renamed.model_id
        _project_refresh_panel(renamed.model_id)
        if dpg.does_item_exist("project_rename_input"):
            try:
                dpg.set_value("project_rename_input", "")
            except Exception:  # noqa: BLE001
                pass
        _log(f"已重命名模型: {old_name} -> {renamed.name}")
        return renamed

    def _project_duplicate():
        project = _project()
        if project is None:
            _log("尚未打开工程：请先新建或打开工程" if not is_en() else "No project open")
            return None
        entry = _project_selected_entry(project)
        if entry is None:
            _log("工程中还没有模型" if not is_en() else "The project has no models yet")
            return None
        try:
            duplicate = project.duplicate_model(entry.model_id)
        except Exception as exc:  # noqa: BLE001
            _log(f"复制模型失败: {exc}")
            return None
        project_ui["selected_id"] = duplicate.model_id
        _project_refresh_panel(duplicate.model_id)
        _log(
            f"已复制模型: {entry.name} -> {duplicate.name} "
            f"(model_id={duplicate.model_id})"
        )
        return duplicate

    def _save_editor_to_project_model(project: Project):
        """Persist the open editor blueprint into its project model (if any)."""
        if state.project_path is None or state.project_root != project.root:
            return None
        entry = project.model_for_path(state.project_path)
        if entry is None:
            return None
        try:
            state.save_loom()
        except Exception as exc:  # noqa: BLE001
            _log(f"保存模型失败: {exc}")
            return None
        return entry

    def _project_export_current():
        project = _project()
        if project is None:
            _log("尚未打开工程：请先新建或打开工程" if not is_en() else "No project open")
            return None
        entry = _save_editor_to_project_model(project)
        if entry is None:
            entry = _project_selected_entry(project) or project.current_model()
        if entry is None:
            _log("工程中还没有模型可导出" if not is_en() else "The project has no models to export")
            return None
        try:
            result = project.export_model(entry.model_id)
        except Exception as exc:  # noqa: BLE001
            state.last_export_ok = False
            _log(f"导出当前模型失败: {exc}")
            return None
        state.last_export_ok = True
        project_ui["selected_id"] = entry.model_id
        _project_refresh_panel(entry.model_id)
        _log(
            f"已导出当前模型: {result.name} -> {result.python_path}\n"
            f"配置: {result.config_path}\n训练入口: {result.train_path}"
        )
        return result

    def _project_export_all():
        project = _project()
        if project is None:
            _log("尚未打开工程：请先新建或打开工程" if not is_en() else "No project open")
            return []
        if state.project_path is not None and state.project_root == project.root:
            _save_editor_to_project_model(project)
        try:
            results = project.export_all()
        except Exception as exc:  # noqa: BLE001
            state.last_export_ok = False
            _log(f"导出全部模型失败: {exc}")
            return []
        state.last_export_ok = True
        _project_refresh_panel()
        lines = [f"已导出全部 {len(results)} 个模型到 {project.exports_dir}"]
        lines.extend(f"- {result.name}: {result.python_path.name}" for result in results)
        _log("\n".join(lines))
        return results

    def _export_png() -> None:
        from weasellm.paths import get_exports_dir

        out_png = get_exports_dir() / "weasellm_canvas.png"
        dpg.output_frame_buffer(str(out_png))
        state.last_log = f"已导出高清画布截图: {out_png}"
        dpg.set_value("log_text", state.last_log)

    def _auto_layout(mode: str = "horizontal") -> None:
        """Auto Layout V2 entry point for menu items and the L / Shift+L / G keys."""
        if _file_dialog_open():
            return
        if _text_editing():
            return
        top_lvl = state.nav_stack[-1][0]
        if top_lvl in ("L1", "L3") or (top_lvl == "L0" and state.l0_edit_mode):
            selected = None
            if layout_options.get("selected_only"):
                selected = get_selected_node_ids() or None
            if selected is None:
                state.auto_layout_active_graph(orientation=mode)
            else:
                state.auto_layout_active_graph(orientation=mode, selected_ids=selected)
            zoom_state["refresh_all"] = True
            if layout_options.get("fit_after"):
                # Fit All already frames only the canvas left of the Inspector panel.
                _fit_all()
            dpg.set_value("log_text", state.last_log)

    def _copy_blueprint_json() -> None:
        dpg.set_clipboard_text(state.blueprint.model_dump_json(indent=2, by_alias=True))
        state.last_log = "已复制当前架构蓝图 (JSON) 到剪贴板"
        dpg.set_value("log_text", state.last_log)

    def _export_diag_zip() -> None:
        state.export_diagnostic_zip()
        dpg.set_value("log_text", state.last_log)

    # ------------------------------------------------------------------
    # RC2 node editing: messages, selection, clipboard, insert-on-wire, history
    # ------------------------------------------------------------------
    def _log(message: str) -> None:
        """Show a message in the status/log panel (never raises)."""
        state.last_log = message
        if dpg.does_item_exist("log_text"):
            try:
                dpg.set_value("log_text", message)
            except Exception:  # noqa: BLE001 - the log window may be mid-rebuild
                pass

    def _refuse(reason: str) -> None:
        """Report a refused operation with an actionable message (never a traceback)."""
        prefix = "Refused: " if is_en() else "已拒绝："
        _log(prefix + str(reason))

    def _level_editable() -> tuple[bool, str]:
        """Whether the current view has an editable node canvas (plus why not)."""
        top_lvl = state.nav_stack[-1][0]
        if top_lvl == "L0" and not state.l0_edit_mode:
            return False, (
                "L0 is the overview tower; switch to Graph Edit (编图模式) first"
                if is_en()
                else "L0 是总览视图：请先切换到编图模式，再编辑节点"
            )
        if top_lvl not in ("L0", "L1", "L3"):
            return False, (
                "This level has no editable node canvas"
                if is_en()
                else "当前层级没有可编辑的节点画布"
            )
        return True, ""

    def _edit_blueprint() -> ArchBlueprint:
        """Blueprint whose graph objects an edit must mutate (L3 preview included)."""
        return state.view_blueprint()

    # ---- derived-L3 preview history ----------------------------------
    def _preview_info() -> dict[str, str] | None:
        """Cache/canonical keys of the derived L3 preview on screen, else ``None``."""
        top = state.nav_stack[-1]
        if top[0] != "L3":
            return None
        active_graph = str(state.active_graph or "")
        raw_key = active_graph[3:] if active_graph.startswith("L3:") else str(top[1])
        try:
            if state.l3_state_for_key(raw_key) != "derived":
                return None
        except Exception:  # noqa: BLE001 - stale navigation must not raise
            return None
        scope, node_id = split_l3_key(raw_key)
        if scope is None:
            scope = state.active_subgraph_id() or None
        return {"raw": raw_key, "cache": AppState.l3_key(scope, node_id)}

    def _track_preview_edit() -> None:
        """Record one preview-history entry whenever the drawn preview changed.

        Runs on every refresh, so *any* edit path (add / delete / link / inspector
        parameter / node drag) is captured without each of them knowing about the
        preview stack.  A preview edit is exactly one entry: intermediate refreshes
        with an unchanged graph are no-ops.
        """
        info = _preview_info()
        if info is None:
            return
        try:
            graph = state.active_l3_graph()
        except Exception:  # noqa: BLE001 - stale navigation must not break a frame
            return
        if graph is None:
            return
        try:
            payload = graph.model_dump_json(by_alias=True)
        except Exception:  # noqa: BLE001 - a half-edited graph must not break a frame
            return
        cache_key = info["cache"]
        previous = preview_seen.get(cache_key)
        if previous is None:
            preview_seen[cache_key] = payload
            return
        if previous == payload:
            return
        if cache_key in preview_restoring:
            preview_restoring.discard(cache_key)
            preview_seen[cache_key] = payload
            return
        preview_history.setdefault(cache_key, PreviewUndoRedoStack()).push_json(previous)
        preview_seen[cache_key] = payload

    def _restore_preview(graph) -> None:
        """Put ``graph`` back into the live preview cache and remember it as seen."""
        info = _preview_info()
        if info is None or graph is None:
            return
        cache_key = info["cache"]
        try:
            state.l3_previews[cache_key] = (blueprint_hash(state.blueprint), graph)
            payload = graph.model_dump_json(by_alias=True)
        except Exception:  # noqa: BLE001 - never leave the canvas half restored
            return
        preview_seen[cache_key] = payload
        preview_restoring.add(cache_key)

    def _preview_undo() -> bool:
        info = _preview_info()
        if info is None:
            return False
        stack = preview_history.get(info["cache"])
        graph = state.active_l3_graph()
        if stack is None or graph is None or not stack.can_undo():
            return False
        restored = stack.undo(graph)
        if restored is None:
            return False
        _restore_preview(restored)
        _log("Undo (L3 preview)" if is_en() else "撤销（L3 预览）")
        return True

    def _preview_redo() -> bool:
        info = _preview_info()
        if info is None:
            return False
        stack = preview_history.get(info["cache"])
        graph = state.active_l3_graph()
        if stack is None or graph is None or not stack.can_redo():
            return False
        restored = stack.redo(graph)
        if restored is None:
            return False
        _restore_preview(restored)
        _log("Redo (L3 preview)" if is_en() else "重做（L3 预览）")
        return True

    def _preview_depth() -> int:
        """Undo entries in the preview history of the L3 graph on screen (0 elsewhere)."""
        info = _preview_info()
        if info is None:
            return 0
        stack = preview_history.get(info["cache"])
        return stack.undo_depth() if stack is not None else 0

    # ---- selection / clipboard ---------------------------------------
    def _unique_node_id(node_type: str, existing: set[str]) -> str:
        base = str(node_type).lower()
        idx = 1
        while f"{base}_{idx}" in existing:
            idx += 1
        return f"{base}_{idx}"

    def _selection_payload(ids: list[str]) -> dict[str, object] | None:
        """Deep-copied nodes + internal edges for the selected ids (or ``None``)."""
        key = _current_graph_key()
        if key is None:
            return None
        nodes, edges = graph_nodes_and_edges(_edit_blueprint(), key)
        wanted = set(ids)
        chosen = [n.model_copy(deep=True) for n in nodes if n.id in wanted]
        if not chosen:
            return None
        internal = [
            e.model_copy(deep=True)
            for e in edges
            if e.source.split(":", 1)[0] in wanted and e.target.split(":", 1)[0] in wanted
        ]
        anchor = (
            min(float(n.position[0]) for n in chosen),
            min(float(n.position[1]) for n in chosen),
        )
        return {"nodes": chosen, "edges": internal, "graph": key, "anchor": anchor}

    def _copy_selection() -> bool:
        try:
            ok, reason = _level_editable()
            if not ok:
                _refuse(reason)
                return False
            ids = get_selected_node_ids()
            if not ids:
                _refuse(
                    "Nothing is selected to copy: select nodes first (box-select for many, Ctrl+A for all)"
                    if is_en()
                    else "没有选中节点可复制：先在画布上选择节点（框选可多选，Ctrl+A 全选）"
                )
                return False
            payload = _selection_payload(ids)
            if payload is None:
                _refuse("The selected nodes are not in this graph" if is_en() else "选中的节点不在当前图层")
                return False
            node_clipboard.update(payload)
            copied_edges = len(payload.get("edges") or [])  # type: ignore[arg-type]
            if is_en():
                _log(
                    f"Copied {len(payload['nodes'])} node(s)"
                    + (f" with {copied_edges} internal link(s)" if copied_edges else "")
                    + " (independent parameters; Ctrl+Shift+V shares weights)"
                )
            else:
                _log(
                    f"已复制 {len(payload['nodes'])} 个节点"
                    + (f"，含 {copied_edges} 条内部连线" if copied_edges else "")
                    + "（参数独立；Ctrl+Shift+V 可共享权重）"
                )
            return True
        except Exception as exc:  # noqa: BLE001 - a clipboard failure must not kill the UI
            _refuse(f"复制失败: {exc}")
            return False

    def _paste_payload(payload: dict[str, object], anchor: tuple[float, float], shared: bool) -> bool:
        """Paste a clipboard payload with its group top-left at ``anchor``."""
        try:
            nodes_src = list(payload.get("nodes") or [])  # type: ignore[arg-type]
            edges_src = list(payload.get("edges") or [])  # type: ignore[arg-type]
            if not nodes_src:
                _refuse(
                    "The node clipboard is empty: select nodes and press Ctrl+C first"
                    if is_en()
                    else "节点剪贴板为空：先选中节点按 Ctrl+C 复制"
                )
                return False
            ok, reason = _level_editable()
            if not ok:
                _refuse(reason)
                return False
            top_lvl = state.nav_stack[-1][0]
            allowed = set(_node_types_for_level(top_lvl))
            blocked = sorted({str(n.type) for n in nodes_src if str(n.type) not in allowed})
            if blocked:
                _refuse(
                    (
                        f"Node type(s) {', '.join(blocked)} cannot exist at this level"
                        if is_en()
                        else f"当前层级不能放置 {', '.join(blocked)} 节点（复制来源是其他层级）"
                    )
                )
                return False
            key = _current_graph_key()
            if key is None:
                _refuse("No graph is on screen" if is_en() else "当前没有可粘贴的图")
                return False
            blueprint = _edit_blueprint()
            live_nodes, live_edges = graph_nodes_and_edges(blueprint, key)
            existing = {str(n.id) for n in live_nodes}
            id_map: dict[str, str] = {}
            for node in nodes_src:
                new_id = _unique_node_id(str(node.type), existing)
                existing.add(new_id)
                id_map[str(node.id)] = new_id
            source_anchor = payload.get("anchor") or (0.0, 0.0)
            offset_x = float(anchor[0]) - float(source_anchor[0])
            offset_y = float(anchor[1]) - float(source_anchor[1])
            new_nodes: list[NodeDef] = []
            shareable = 0
            can_share = shared and not str(key).startswith("L3:")
            for node in nodes_src:
                copy = node.model_copy(deep=True)
                copy.id = id_map[str(node.id)]
                copy.position = (
                    round(float(node.position[0]) + offset_x, 1),
                    round(float(node.position[1]) + offset_y, 1),
                )
                # Independent parameters by default: a copied explicit weight binding
                # would otherwise silently share weights with the *original* node.
                copy.params.pop("weight_binding", None)
                if can_share and str(node.type) in BINDABLE_NODE_TYPES:
                    copy.params["weight_binding"] = {"mode": "explicit", "bind_to": str(node.id)}
                    shareable += 1
                new_nodes.append(copy)
            all_edges = list(live_edges)
            new_edges: list[EdgeDef] = []
            for edge in edges_src:
                src_node = str(edge.source).split(":", 1)[0]
                dst_node = str(edge.target).split(":", 1)[0]
                if src_node not in id_map or dst_node not in id_map:
                    continue
                new_edge = EdgeDef(
                    id=next_edge_id(all_edges),
                    **{
                        "from": remap_endpoint(edge.source, id_map),
                        "to": remap_endpoint(edge.target, id_map),
                    },
                )
                all_edges.append(new_edge)
                new_edges.append(new_edge)
            # Exactly one history entry for this paste / duplicate action.
            if _preview_info() is None:
                state.history.push(state.blueprint)
            live_nodes.extend(new_nodes)
            live_edges.extend(new_edges)
            state.dirty = True
            state.recompute()
            # The pasted nodes become the selection (so the inspector / Delete act on
            # what was just pasted, like every professional node editor).
            set_logical_selection([n.id for n in new_nodes], key)
            zoom_state["refresh_all"] = True
            count = len(new_nodes)
            if is_en():
                if shared and shareable:
                    message = f"Pasted {count} node(s) sharing weights with their source (explicit binding)"
                elif shared:
                    message = f"Pasted {count} node(s) with independent parameters (nothing to share here)"
                else:
                    message = f"Pasted {count} node(s) with independent parameters (Ctrl+Shift+V shares weights)"
            else:
                if shared and shareable:
                    message = f"已粘贴 {count} 个节点并显式共享权重（绑定到原节点）"
                elif shared:
                    message = f"已粘贴 {count} 个节点（这些类型没有可共享权重，已使用独立参数）"
                else:
                    message = f"已粘贴 {count} 个节点（参数独立；Ctrl+Shift+V 可共享权重）"
            _log(message)
            return True
        except Exception as exc:  # noqa: BLE001 - report, never crash the studio
            _refuse(f"Paste failed: {exc}" if is_en() else f"粘贴失败: {exc}")
            return False

    def _paste_nodes(shared: bool = False) -> bool:
        """Ctrl+V: paste the node clipboard anchored at the mouse."""
        anchor_point = cursor_graph_position()
        if anchor_point is None:
            anchor_point = canvas_center_graph_position()
        if anchor_point is None:
            _refuse("Canvas is not ready, cannot place the pasted nodes" if is_en() else "画布尚未就绪，无法确定粘贴位置")
            return False
        anchor = snap_to_grid((float(anchor_point[0]), float(anchor_point[1])))
        return _paste_payload(dict(node_clipboard), anchor, shared)

    def _duplicate_selection() -> bool:
        """Ctrl+D: copy the selection and drop it a little to the right/below."""
        try:
            ok, reason = _level_editable()
            if not ok:
                _refuse(reason)
                return False
            ids = get_selected_node_ids()
            if not ids:
                _refuse(
                    "Nothing is selected to duplicate: select nodes first"
                    if is_en()
                    else "没有选中节点可复制：先在画布上选择节点"
                )
                return False
            payload = _selection_payload(ids)
            if payload is None:
                _refuse("The selected nodes are not in this graph" if is_en() else "选中的节点不在当前图层")
                return False
            base = payload["anchor"]
            anchor = snap_to_grid((float(base[0]) + 24.0, float(base[1]) + 24.0))  # type: ignore[index]
            return _paste_payload(payload, anchor, shared=False)
        except Exception as exc:  # noqa: BLE001
            _refuse(f"Duplicate failed: {exc}" if is_en() else f"原地复制失败: {exc}")
            return False

    def _select_all() -> bool:
        """Ctrl+A: select every node in the current graph (observable via copy/delete)."""
        try:
            ok, reason = _level_editable()
            if not ok:
                _refuse(reason)
                return False
            key = _current_graph_key()
            if key is None:
                _refuse("No graph is on screen" if is_en() else "当前没有可全选的图")
                return False
            nodes, _edges = graph_nodes_and_edges(_edit_blueprint(), key)
            ids = [n.id for n in nodes]
            if not ids:
                _refuse("This graph has no nodes to select" if is_en() else "当前图层没有节点可选")
                return False
            set_logical_selection(ids, key)
            if is_en():
                _log(f"Selected all {len(ids)} node(s) (Ctrl+C to copy, Delete to remove)")
            else:
                _log(f"已全选 {len(ids)} 个节点（Ctrl+C 复制 / Delete 删除）")
            return True
        except Exception as exc:  # noqa: BLE001
            _refuse(f"Select all failed: {exc}" if is_en() else f"全选失败: {exc}")
            return False

    # ---- insert on a wire --------------------------------------------
    def _insert_node_on_wire(node_id: str, point: tuple[float, float]) -> bool:
        """Splice ``node_id`` into the single wire under ``point`` (validated by shapes)."""
        try:
            key = _current_graph_key()
            if key is None:
                return False
            blueprint = _edit_blueprint()
            nodes, edges = graph_nodes_and_edges(blueprint, key)
            node = next((n for n in nodes if n.id == node_id), None)
            if node is None:
                return False
            already_wired = any(
                str(e.source).split(":", 1)[0] == node_id or str(e.target).split(":", 1)[0] == node_id
                for e in edges
            )
            if already_wired:
                # Only a *new* (unwired) node is a drop-on-wire candidate: moving an
                # already wired node near another link must not attempt a rewire.
                return False
            near = edges_near_point(blueprint, key, point, exclude_node_ids=[node_id])
            if not near:
                return False  # not dropped on a wire: a normal move, nothing to refuse
            if len(near) > 1:
                _refuse(
                    (
                        f"{len(near)} wires pass near the drop point; aim at one wire to insert"
                        if is_en()
                        else f"光标附近有 {len(near)} 条连线，无法确定要插入哪一条；请对准一条连线再放下节点"
                    )
                )
                return True
            edge_id = near[0][1]
            edge = next((e for e in edges if e.id == edge_id), None)
            plan, reason = plan_wire_insertion(blueprint, key, node_id, edge_id)
            if plan is None:
                label = f"{edge.source} → {edge.target}" if edge is not None else edge_id
                _refuse(
                    (
                        f"Cannot insert {node_id} into the wire {label}: {reason}"
                        if is_en()
                        else f"无法把 {node_id} 插入连线 {label}：{reason}"
                    )
                )
                return True
            # One history entry for the whole drop gesture (the node move itself is not
            # a separate undo step).
            if _preview_info() is None:
                state.history.push(state.blueprint)
            _nodes, edges = graph_nodes_and_edges(blueprint, key)
            edges[:] = [e for e in edges if e.id != edge_id]
            edges.append(
                EdgeDef(
                    id=next_edge_id(edges),
                    **{"from": plan["source"], "to": f"{node_id}:{plan['in_port']}"},
                )
            )
            edges.append(
                EdgeDef(
                    id=next_edge_id(edges),
                    **{"from": f"{node_id}:{plan['out_port']}", "to": plan["target"]},
                )
            )
            state.dirty = True
            state.recompute()
            if is_en():
                _log(f"Inserted {node_id} on the wire {plan['source']} -> {plan['target']} (producer -> node -> consumer)")
            else:
                _log(f"已插入 {node_id} 到连线 {plan['source']} → {plan['target']}（生产 → 新节点 → 消费）")
            return True
        except Exception as exc:  # noqa: BLE001 - never let an edit escape as a traceback
            _refuse(f"Insert on wire failed: {exc}" if is_en() else f"插入连线失败: {exc}")
            return False

    def _drop_dragged_on_wire() -> bool:
        """Mouse-release on the canvas: insert a just-dropped node if it sits on a wire."""
        if _current_view_kind() != "graph":
            return False
        _sync_positions_now()
        dragged = take_last_dragged_node_ids()
        if len(dragged) != 1:
            return False  # an ordinary click, or a multi-node drag: not an insert gesture
        key = _current_graph_key()
        if key is None:
            return False
        try:
            rects = node_graph_rects(_edit_blueprint(), key)
        except Exception:  # noqa: BLE001 - geometry not measurable yet
            return False
        rect = rects.get(dragged[0])
        if rect is None:
            return False
        handled = _insert_node_on_wire(dragged[0], (rect.cx, rect.cy))
        if handled:
            zoom_state["refresh_all"] = True
        return handled

    def _delete_selected() -> None:
        _sync_positions_now()
        ok, reason = _level_editable()
        if not ok:
            _refuse(reason)
            return
        key = _current_graph_key()
        ids = get_selected_node_ids()
        # Delete also handles selected node-editor links (DPG exposes selected link
        # ids; canvas maps them back to blueprint edges).  A selected link must not
        # lead to the old "no selected nodes" refusal.
        link_ids = get_selected_link_edge_ids()
        if key is not None:
            try:
                _live_nodes, live_edges = graph_nodes_and_edges(_edit_blueprint(), key)
                live_edge_ids = {str(e.id) for e in live_edges}
            except Exception:  # noqa: BLE001 - stale graph while switching
                live_edge_ids = set()
        else:
            live_edge_ids = set()
        link_ids = [eid for eid in link_ids if eid in live_edge_ids]
        if not ids and not link_ids:
            _refuse(
                "Nothing is selected to delete: select nodes or a link (click a link, or "
                "Ctrl+Click a link to unlink; Ctrl+A selects all nodes)"
                if is_en()
                else "没有选中节点或连线可删除：先选择节点或连线（点击连线选中，Ctrl+Click 连线也可删除；Ctrl+A 全选节点）"
            )
            return
        removed_links = 0
        try:
            # Links first: if a selected link touches a selected node, deleting it
            # first leaves node removal to drop whatever remaining edges are attached.
            for edge_id in link_ids:
                state.delete_edge(edge_id)
                removed_links += 1
        except Exception as exc:  # noqa: BLE001
            _refuse(f"Delete link failed: {exc}" if is_en() else f"删除连线失败: {exc}")
            return
        removed = 0
        if ids:
            try:
                removed = state.delete_nodes(ids)
            except Exception as exc:  # noqa: BLE001
                _refuse(f"Delete failed: {exc}" if is_en() else f"删除失败: {exc}")
                return
        clear_logical_selection()
        if removed <= 0 and removed_links <= 0:
            _refuse(
                "The selection is not in the current graph; nothing was deleted"
                if is_en()
                else "选中的节点/连线不在当前图层，未删除任何内容"
            )
            return
        if removed <= 0 and removed_links > 0:
            state.last_log = (
                (f"Unlinked {removed_links} link(s)" if removed_links != 1 else "Unlinked link")
                if is_en()
                else (f"已删除 {removed_links} 条连线" if removed_links != 1 else "已删除连线")
            )
        zoom_state["refresh_all"] = True
        _log(state.last_log)

    def _dive_up() -> None:
        _sync_positions_now()
        if state.dive_up():
            _enter_graph_view()
            _refresh_all()

    def _jump_crumb(idx) -> None:
        # A stale breadcrumb (rebuilt while the click was queued) must be ignored rather
        # than indexing the nav stack with a missing key.
        try:
            target = int(idx)
        except (TypeError, ValueError):
            return
        if target < 0 or target >= len(state.nav_stack):
            return
        # Persist node drags against the canvas that is still on screen, *then* switch
        # the target level / active_graph / nav stack, and only then ask the view to
        # render.  Rendering first made the old canvas sync against the new graph key.
        _sync_positions_now()
        state.jump_to_crumb(target)
        _enter_graph_view()
        _refresh_all()

    def _make_unique(sg_id: str) -> None:
        state.make_unique_subgraph(sg_id)
        _refresh_all()

    def _refresh_ledger_only() -> None:
        _track_preview_edit()
        render_ledger_panel("ledger_container", state, show_header=False)
        dpg.set_value("log_text", state.last_log)

    def _refresh_ledger_and_view() -> None:
        _refresh_ledger_only()
        zoom_state["dirty"] = True

    def _diagram_selection_changed() -> None:
        """A drawlist box was selected/deselected: repaint it on the next frame."""
        zoom_state["dirty"] = True

    def _switch_graph(key: str) -> None:
        _sync_positions_now()
        state.active_graph = key
        _render_active_view()

    def _toggle_mode() -> None:
        state.plain_mode = not state.plain_mode
        _refresh_all()

    def _toggle_expand_loops() -> None:
        state.expand_loops = not state.expand_loops
        _refresh_all()

    def _toggle_l0_edit_mode() -> None:
        _sync_positions_now()
        state.l0_edit_mode = not state.l0_edit_mode
        state.active_graph = "root" if state.l0_edit_mode else "diagram"
        # Turning edit mode off (or any L0 switch) must not leave the Tab palette
        # floating over the overview; the render path repeats this defensively.
        _close_tab_search()
        _enter_graph_view()
        _refresh_all()

    def _materialize_l3() -> None:
        """Explicitly convert the module being viewed into an editable L3 subgraph.

        Browsing L3 only derives a read-only preview; this is the single user action
        that persists a custom graph (and therefore takes over codegen).
        """
        info = _preview_info()
        key = state.materialize_active_l3()
        if key is None:
            state.last_log = "当前模块不可转换为可编辑子图"
        else:
            state.last_log = f"已转换为可编辑子图：{key}"
            # The preview is now the project graph: its preview history is obsolete.
            if info is not None:
                preview_history.pop(info["cache"], None)
                preview_seen.pop(info["cache"], None)
        _refresh_all()

    def _set_lang(code: str) -> None:
        set_lang(code)
        state.lang = code if code == "en" else "zh"
        _refresh_all()

    def _toggle_tutorial() -> None:
        state.show_tutorial = not state.show_tutorial
        zoom_state["refresh_all"] = True

    def _goto_tutorial_step(step_idx: int) -> None:
        step = TUTORIAL_STEPS[max(0, min(len(TUTORIAL_STEPS) - 1, step_idx))]
        state.tutorial_step = step_idx
        state.show_tutorial = True
        state.load_preset(step.preset)
        if step.target_nav[0] == "L1":
            state.dive_into("L1", step.target_nav[1])
        elif step.target_nav[0] == "L2":
            state.dive_into("L1", "llama_block")
            state.dive_into("L2", step.target_nav[1])
        elif step.target_nav[0] == "L3":
            state.dive_into("L1", "llama_block")
            state.dive_into("L2", step.target_nav[1])
            state.dive_into("L3", step.target_nav[1])
        _enter_graph_view()
        zoom_state["refresh_all"] = True

    def _undo() -> None:
        try:
            _sync_positions_now()
            if _preview_info() is not None:
                # A derived L3 graph is not part of the blueprint: its history is the
                # preview stack, never the project stack (undoing the project from a
                # read-only preview used to revert the loaded preset).
                if _preview_undo():
                    _refresh_all()
                else:
                    _refuse(
                        "The L3 preview has no edits to undo; convert it to an editable subgraph first"
                        if is_en()
                        else "这个 L3 预览没有可撤销的编辑；先点『转换为可编辑子图』，编辑才会进入工程历史"
                    )
                return
            if state.undo():
                clear_logical_selection()
                _refresh_all()
                _log(state.last_log)
            else:
                _refuse("Nothing to undo" if is_en() else "没有可撤销的操作")
        except Exception as exc:  # noqa: BLE001 - undo is a user action, not a crash
            _refuse(f"Undo failed: {exc}" if is_en() else f"撤销失败: {exc}")

    def _redo() -> None:
        try:
            _sync_positions_now()
            if _preview_info() is not None:
                if _preview_redo():
                    _refresh_all()
                else:
                    _refuse(
                        "The L3 preview has no redo history"
                        if is_en()
                        else "这个 L3 预览没有可重做的编辑"
                    )
                return
            if state.redo():
                clear_logical_selection()
                _refresh_all()
                _log(state.last_log)
            else:
                _refuse("Nothing to redo" if is_en() else "没有可重做的操作")
        except Exception as exc:  # noqa: BLE001
            _refuse(f"Redo failed: {exc}" if is_en() else f"重做失败: {exc}")

    def _add_node(node_type: NodeType, at: tuple[float, float] | None = None) -> str | None:
        """Add a node at the cursor (or the canvas centre when the cursor is off-canvas).

        ``at`` is the graph-space anchor captured when the Tab palette / right-click
        menu opened, so the node lands where the user clicked instead of under the
        menu row that finally got the click.
        """
        try:
            _sync_positions_now()
            spec = NODE_REGISTRY[node_type]
            top_lvl = state.nav_stack[-1][0]
            if top_lvl == "L0":
                if not state.l0_edit_mode:
                    # L0 overview tower has no editable node canvas.
                    _refuse(
                        "L0 is the overview - switch to Graph Edit or dive into a layer first"
                        if is_en()
                        else "模型总览层不能直接加节点：请先切换到编图模式，或点进某一层（L1）/算子图（L3）"
                    )
                    return None
                if node_type not in _node_types_for_level("L0"):
                    _refuse(
                        f"{node_type} is not a macro L0 node; dive into L1/L3 to add it"
                        if is_en()
                        else f"{node_type} 不是 L0 宏观节点，请钻入 L1/L3 后再添加"
                    )
                    return None
            if spec.category.startswith("L3_") and top_lvl != "L3":
                _refuse(
                    f"{node_type} is a Level-3 operator; dive into Level 3 to add it"
                    if is_en()
                    else f"{node_type} 是 Level 3 原子积木，请先钻入 Level 3 后再添加"
                )
                return None
            position = creation_position(at, node_type)
            node_id = state.add_node(node_type, position)
            # A freshly created node becomes the selection (the inspector shows it,
            # Delete removes it).  DearPyGui cannot set the native selection, so the
            # logical selection is used - the same mechanism Ctrl+A needs.
            set_logical_selection([node_id], _current_graph_key())
            zoom_state["refresh_all"] = True
            _log(state.last_log)
            return node_id
        except KeyError:
            _refuse(f"Unknown node type: {node_type}" if is_en() else f"未知节点类型: {node_type}")
            return None
        except Exception as exc:  # noqa: BLE001 - report, never crash on a bad add
            _refuse(f"Add node failed: {exc}" if is_en() else f"添加节点失败: {exc}")
            return None

    def _switch_preset(name: str) -> None:
        _invalidate_camera_keys()
        state.load_preset(name)
        reset_click_state()
        _refresh_all()
        dpg.set_value("log_text", state.last_log)

    def _new_blank() -> None:
        _invalidate_camera_keys()
        state.reset_blank()
        reset_click_state()
        _refresh_all()
        dpg.set_value("log_text", state.last_log)

    def _new_block_subgraph() -> None:
        """B2: create a minimal valid block subgraph from the GUI."""
        state.new_block_subgraph()
        zoom_state["refresh_all"] = True
        dpg.set_value("log_text", state.last_log)

    def _export_target() -> Path:
        """Directory that Export Code / Wind Tunnel write into (user-selectable).

        In a lightweight Project the editable model lives in ``models/`` and the
        flat exports live in ``exports/``.  The bundle required by the Wind Tunnel
        and the explicit "Export & Verify" flow is cached under the project's
        hidden ``.weasellm/export_bundle/`` folder, never inside ``exports/``.
        A standalone (non-project) document keeps the old user-selectable bundle
        target.
        """
        project, _entry = _current_project_model()
        if project is not None:
            return project.bundle_dir
        chosen = getattr(state, "export_dir", None)
        if chosen is not None:
            return Path(chosen)
        return Path.home() / "weasellm_exports"

    def _open_export_panel() -> None:
        """File -> Export to...: pick the output folder in the shared browser."""
        _open_browser("export")

    def _export_current_run(verify: bool = False, target=None) -> str | None:
        """The single implementation behind every default export control.

        * Project context: the top-right export button, Actions -> Export Code and
          ``导出到…`` accepting the default folder all flat-export the current model
          into ``<project>/exports/`` (``<stem>.py`` + ``<stem>.json`` + shared
          ``train.py``).  The Wind Tunnel and the explicit "导出并校验" keep using the
          hidden ``<project>/.weasellm/export_bundle/`` cache.
        * Standalone context: keep the old behaviour (the user-selected folder or
          ``~/weasellm_exports`` bundle target).
        """
        project, entry = _current_project_model()
        if target is None:
            if project is not None:
                # Default: flat project export.  Explicit verification always uses
                # the hidden bundle cache so the Wind Tunnel and Export & Verify
                # keep their bundle layout.
                path = project.bundle_dir if verify else project.exports_dir
            else:
                path = _export_target()
        else:
            path = Path(target)
        path = Path(path)
        flat_project = project is not None and state._path_within(path, project.exports_dir)
        if flat_project:
            # project.export_model() reads the .loom from disk: persist the current
            # editor blueprint first (same as the old project export-to path).
            saved = _save_editor_to_project_model(project)
            if saved is not None:
                entry = saved
        state.export_verify = bool(verify)
        try:
            log_text = state.export_code_subprocess(path, verify=bool(verify))
        except Exception as exc:  # noqa: BLE001 - report, never crash the UI
            state.last_dry_run_ok = False
            state.last_export_ok = False
            log_text = f"导出失败: {exc}"
        else:
            if flat_project and entry is not None:
                project_ui["selected_id"] = entry.model_id
                _project_refresh_panel(entry.model_id)
        state.last_log = log_text
        dpg.set_value("log_text", state.last_log)
        return log_text

    def _run_dry_run(verify: bool | None = None) -> None:
        """Export the code; run ``--dry-run`` only when explicitly requested.

        The old default spawned ``python full_model/model.py --dry-run`` (torch import +
        a 200 M-parameter build) and the button appeared stuck.  The default now shares
        :func:`_export_current_run` with every other default export control and returns
        immediately; verification lives behind the Actions -> "导出并校验" menu item
        (the folder browser itself never verifies).
        """
        if verify is None:
            verify = bool(getattr(state, "export_verify", False))
        _export_current_run(verify=bool(verify))

    def _stop_wind_tunnel() -> None:
        """Stop the running Wind Tunnel and record the run as CANCELLED."""
        state.stop_wind_tunnel_subprocess()
        if dpg.does_item_exist("btn_wind_tunnel"):
            dpg.configure_item("btn_wind_tunnel", label=t("action.wind_tunnel"))
            dpg.bind_item_theme("btn_wind_tunnel", get_primary_button_theme())
        if dpg.does_item_exist("log_text"):
            dpg.set_value("log_text", state.last_log)
        _refresh_all()

    def _toggle_wind_tunnel() -> None:
        _backend = detect_compute_backend()
        if not _backend.wind_tunnel_available:
            state.refuse_wind_tunnel(
                "风洞不可用：当前安装没有 PyTorch（Lite 发行版）。编辑、静态分析与导出不受影响；"
                "需要风洞请改用 Full 发行版。",
                _export_target(),
                eta="风洞不可用（Lite 发行版）",
            )
            dpg.set_value("log_text", state.last_log)
            _refresh_all()
            return
        if state.bench_proc is not None:
            _stop_wind_tunnel()
        else:
            try:
                state.start_wind_tunnel_subprocess(_export_target())
            except Exception as exc:  # noqa: BLE001 - a refusal must be visible, not a crash
                state.refuse_wind_tunnel(f"风洞启动失败：{exc}", _export_target())
                dpg.set_value("log_text", state.last_log)
                _refresh_all()
                return
            dpg.configure_item("btn_wind_tunnel", label=t("action.wind_tunnel_stop"))
            dpg.bind_item_theme("btn_wind_tunnel", get_danger_red_button_theme())
        dpg.set_value("log_text", state.last_log)
        _refresh_all()

    _refresh_all()
    tags["main_window"] = "main_window"
    tags["zoom_state"] = zoom_state  # type: ignore[assignment]
    tags["render_view"] = _render_active_view  # type: ignore[assignment]
    tags["refresh_all"] = _refresh_all  # type: ignore[assignment]
    tags["refresh_right_headers"] = _refresh_right_headers  # type: ignore[assignment]
    tags["fit_all"] = _fit_all  # type: ignore[assignment]
    tags["frame_selected"] = _frame_selected  # type: ignore[assignment]
    tags["reset_view"] = _reset_view  # type: ignore[assignment]
    tags["viewport_command"] = _viewport_command  # type: ignore[assignment]
    tags["viewport_hotkey"] = _viewport_hotkey  # type: ignore[assignment]
    tags["apply_zoom"] = _apply_zoom  # type: ignore[assignment]
    tags["pan_by"] = _pan_by  # type: ignore[assignment]
    tags["view_kind"] = _current_view_kind  # type: ignore[assignment]
    # Input plumbing is exposed so tests can fire the *registered* handlers with a
    # real viewport instead of re-implementing the guard in the test.
    tags["mouse_over_canvas"] = _mouse_over_canvas  # type: ignore[assignment]
    tags["on_mouse_wheel"] = _on_mouse_wheel  # type: ignore[assignment]
    tags["on_mouse_click"] = _on_mouse_click  # type: ignore[assignment]
    tags["on_middle_drag"] = _on_middle_drag  # type: ignore[assignment]
    # Right-panel splitter seams (the registered press/drag handlers + live heights).
    tags["section_heights"] = section_heights  # type: ignore[assignment]
    tags["resize_sections"] = _resize_sections  # type: ignore[assignment]
    tags["on_splitter_drag"] = _on_splitter_drag  # type: ignore[assignment]
    tags["splitter_under_mouse"] = _splitter_under_mouse  # type: ignore[assignment]
    tags["on_mouse_release"] = _on_mouse_release  # type: ignore[assignment]
    # Project I/O entry points (the same callbacks the File menu uses).
    tags["open_loom"] = _open_loom  # type: ignore[assignment]
    tags["set_title_from_project"] = _set_title_from_project  # type: ignore[assignment]
    tags["save_loom_as"] = _save_loom_as  # type: ignore[assignment]
    tags["save_to_path"] = _save_to_path  # type: ignore[assignment]
    tags["open_browser"] = _open_browser  # type: ignore[assignment]
    tags["file_browser"] = lambda: _file_browser  # type: ignore[assignment]
    tags["tab_search"] = _open_tab_search  # type: ignore[assignment]
    tags["close_tab_search"] = _close_tab_search  # type: ignore[assignment]
    tags["dismiss_tab_search"] = _dismiss_tab_search  # type: ignore[assignment]
    tags["tab_search_open"] = _tab_search_is_open  # type: ignore[assignment]
    tags["on_global_right_click"] = _on_global_right_click  # type: ignore[assignment]
    tags["toggle_l0_edit"] = _toggle_l0_edit_mode  # type: ignore[assignment]
    tags["export_to"] = _open_export_panel  # type: ignore[assignment]
    tags["export_target"] = _export_target  # type: ignore[assignment]
    tags["export_code"] = lambda verify=False: _run_dry_run(verify=verify)  # type: ignore[assignment]
    tags["save_loom"] = _save_loom  # type: ignore[assignment]
    tags["on_loom_selected"] = _on_loom_selected  # type: ignore[assignment]
    # Lightweight Project manager entry points (the same callbacks the Project menu
    # and the project panel's buttons use).
    tags["project"] = lambda: _project()  # type: ignore[assignment]
    tags["project_show"] = _project_show_window  # type: ignore[assignment]
    tags["project_refresh"] = _project_refresh_panel  # type: ignore[assignment]
    tags["project_new_dialog"] = _project_new_dialog  # type: ignore[assignment]
    tags["project_new"] = _project_create_at  # type: ignore[assignment]
    tags["project_open_dialog"] = _project_open_dialog  # type: ignore[assignment]
    tags["project_open"] = _project_open_at  # type: ignore[assignment]
    tags["project_add_current"] = _project_add_current  # type: ignore[assignment]
    tags["project_selected"] = lambda: _project_selected_entry()  # type: ignore[assignment]
    tags["project_open_selected"] = _project_open_selected  # type: ignore[assignment]
    tags["project_rename"] = _project_rename  # type: ignore[assignment]
    tags["project_duplicate"] = _project_duplicate  # type: ignore[assignment]
    tags["project_export_current"] = _project_export_current  # type: ignore[assignment]
    tags["project_export_all"] = _project_export_all  # type: ignore[assignment]
    # RC2 node editing entry points (the same callbacks menus / hotkeys / the canvas
    # context menu use, so tests and the dogfood driver drive the real code paths).
    tags["add_node"] = _add_node  # type: ignore[assignment]
    tags["copy_selection"] = _copy_selection  # type: ignore[assignment]
    tags["paste"] = _paste_nodes  # type: ignore[assignment]
    tags["paste_shared"] = lambda: _paste_nodes(shared=True)  # type: ignore[assignment]
    tags["duplicate"] = _duplicate_selection  # type: ignore[assignment]
    tags["select_all"] = _select_all  # type: ignore[assignment]
    tags["delete_selected"] = _delete_selected  # type: ignore[assignment]
    tags["selection"] = get_selected_node_ids  # type: ignore[assignment]
    tags["drop_on_wire"] = _drop_dragged_on_wire  # type: ignore[assignment]
    tags["insert_on_wire"] = _insert_node_on_wire  # type: ignore[assignment]
    tags["hotkey"] = _hotkey  # type: ignore[assignment]
    tags["commit_focused_input"] = _commit_focused_input  # type: ignore[assignment]
    tags["text_editing"] = _text_editing  # type: ignore[assignment]
    tags["undo"] = _undo  # type: ignore[assignment]
    tags["redo"] = _redo  # type: ignore[assignment]
    tags["history_depth"] = state.history.undo_depth  # type: ignore[assignment]
    tags["redo_depth"] = state.history.redo_depth  # type: ignore[assignment]
    tags["preview_depth"] = _preview_depth  # type: ignore[assignment]
    tags["preview_identity"] = _preview_info  # type: ignore[assignment]
    tags["auto_layout"] = _auto_layout  # type: ignore[assignment]
    tags["layout_options"] = layout_options  # type: ignore[assignment]
    tags["clear_logical_selection"] = clear_logical_selection  # type: ignore[assignment]
    return tags


def _viewport_size(default_w: int, default_h: int) -> tuple[int, int]:
    """Allow WEASELLM_VIEWPORT=1680x997 so layout can be checked at other sizes."""
    import os

    raw = os.environ.get("WEASELLM_VIEWPORT", "")
    if "x" in raw:
        try:
            w, h = raw.lower().split("x", 1)
            return max(1024, int(w)), max(600, int(h))
        except Exception:
            pass
    return default_w, default_h


def run_ui_tour(out_dir: Path) -> None:
    """Fast visual-review tour: inject simulated wind-tunnel curves and capture 5 numbered PNGs."""
    import os

    out_dir.mkdir(parents=True, exist_ok=True)
    dpg.create_context()
    state = AppState()
    # WEASELLM_LANG=en renders the tour in English for visual regression.
    if os.environ.get("WEASELLM_LANG", "").lower().startswith("en"):
        set_lang("en")
        state.lang = "en"
    tags = build_ui(state)
    refresh_all = tags["refresh_all"]

    steps = [float(i) for i in range(1, 21)]
    state.proxy_steps = steps
    state.proxy_losses = [round(8.35 - 3.6 * (1.0 - 0.86**i), 3) for i in range(1, 21)]
    state.base_steps = steps
    state.base_losses = [round(8.38 - 3.4 * (1.0 - 0.85**i), 3) for i in range(1, 21)]
    state.last_log = (
        "Simulated curves ready: current model 4.82 vs baseline 5.09"
        if is_en()
        else "风洞模拟曲线已就绪：当前模型 4.82 对比 基准模型 5.09"
    )

    _vp_w, _vp_h = _viewport_size(1360, 820)
    dpg.create_viewport(title="WeaselLM - UI Tour", width=_vp_w, height=_vp_h)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)

    dpg.set_value("wt_proxy_series", [state.proxy_steps, state.proxy_losses])
    dpg.set_value("wt_base_series", [state.base_steps, state.base_losses])
    dpg.fit_axis_data("wt_x_axis")
    dpg.fit_axis_data("wt_y_axis")
    dpg.set_value("log_text", state.last_log)

    def _pump(n: int = 6) -> None:
        for _ in range(n):
            if dpg.is_dearpygui_running():
                dpg.render_dearpygui_frame()

    def _snap(filename: str) -> None:
        refresh_all()  # type: ignore[operator]
        _pump(4)
        # Second pass: once layout is solved the header bars can stretch to the panel width.
        refresh_all()  # type: ignore[operator]
        _pump(8)
        dpg.output_frame_buffer(str(out_dir / filename))
        _pump(3)

    _snap("01_L0_overview.png")
    state.dive_into("L1", "llama_block")
    _snap("02_L1_block.png")
    state.dive_into("L2", "attn")
    _snap("03_L2_attn.png")
    state.jump_to_crumb(1)
    state.dive_into("L2", "ffn")
    _snap("04_L2_ffn.png")
    state.jump_to_crumb(1)
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    _snap("05_L3_wrangle.png")
    # YOCO macro view (KV bus) for visual regression
    state.load_preset("yoco")
    _snap("06_L0_yoco.png")

    dpg.destroy_context()


def run_dogfood_tour(out_dir: Path) -> None:
    """Headed automated tour: capture L0/L1/L2/L3 screenshots, layout.json, and dry-run log."""
    import json
    import subprocess
    import sys

    from weasellm.main import export_blueprint

    out_dir.mkdir(parents=True, exist_ok=True)
    dpg.create_context()
    state = AppState()
    tags = build_ui(state)
    refresh_all = tags["refresh_all"]

    dpg.create_viewport(title="WeaselLM - Dogfood Tour", width=1360, height=820)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)

    def _pump(n: int = 6) -> None:
        for _ in range(n):
            if dpg.is_dearpygui_running():
                dpg.render_dearpygui_frame()

    layout_report: dict[str, object] = {}

    # Run a fast synthetic wind-tunnel benchmark before screenshots so the loss curve & log are populated
    export_dir = (out_dir / "export").resolve()
    export_blueprint(state.blueprint, export_dir)
    wt_dir = export_dir / "wind_tunnel"
    bench_jsonl = wt_dir / "bench_log.jsonl"
    bench_proc = subprocess.run(
        [
            sys.executable,
            "bench.py",
            "--synthetic",
            "--seeds",
            "42",
            "--max_tokens",
            "1024",
            "--seq_len",
            "64",
            "--batch_size",
            "2",
            "--log_jsonl",
            str(bench_jsonl),
        ],
        cwd=str(wt_dir),
        capture_output=True,
        text=True,
        timeout=90,
    )
    state.bench_log_path = bench_jsonl
    state.poll_wind_tunnel(force=True)
    state.last_log = (bench_proc.stdout or bench_proc.stderr or f"Wind tunnel rc={bench_proc.returncode}").strip()
    if state.proxy_steps:
        dpg.set_value("wt_proxy_series", [state.proxy_steps, state.proxy_losses])
    if state.base_steps:
        dpg.set_value("wt_base_series", [state.base_steps, state.base_losses])
    dpg.fit_axis_data("wt_x_axis")
    dpg.fit_axis_data("wt_y_axis")
    dpg.set_value("log_text", state.last_log)

    def _snap(name: str) -> None:
        refresh_all()  # type: ignore[operator]
        _pump(8)
        png_path = out_dir / f"{name}.png"
        dpg.output_frame_buffer(str(png_path))
        _pump(3)
        top_lvl, top_id = state.nav_stack[-1]
        nodes_info = []
        if top_lvl == "L1" and top_id in state.blueprint.subgraphs:
            nodes_info = [{"id": n.id, "type": n.type, "pos": list(n.position)} for n in state.blueprint.subgraphs[top_id].nodes]
        elif top_lvl == "L3" and state.active_l3_graph() is not None:
            # The rendered L3 graph may be a read-only preview that is not persisted
            # yet, so read it through the view API instead of indexing ``l3_graphs``.
            l3_graph = state.active_l3_graph()
            nodes_info = [{"id": n.id, "type": n.type, "pos": list(n.position)} for n in l3_graph.nodes]
        layout_report[name] = {
            "nav_stack": state.nav_stack,
            "plain_mode": state.plain_mode,
            "nodes": nodes_info,
        }

    # L0 Overview
    _snap("L0_overview")
    # L1 Block
    state.dive_into("L1", "llama_block")
    _snap("L1_block")
    # L2 Attn
    state.dive_into("L2", "attn")
    _snap("L2_attn")
    # L3 Attn Wrangle
    state.dive_into("L3", "attn")
    _snap("L3_wrangle")
    # Back to L1 -> L2 FFN
    state.jump_to_crumb(1)
    state.dive_into("L2", "ffn")
    _snap("L2_ffn")

    dpg.destroy_context()

    (out_dir / "layout.json").write_text(json.dumps(layout_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export and run --dry-run
    export_dir = (out_dir / "export").resolve()
    export_blueprint(state.blueprint, export_dir)
    logs: list[str] = []
    for label, cmd, cwd in [
        ("model.py --dry-run", [sys.executable, "model.py", "--dry-run"], export_dir / "full_model"),
        ("bench.py --dry-run", [sys.executable, "bench.py", "--dry-run"], export_dir / "wind_tunnel"),
    ]:
        proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=60)
        logs.append(f"=== {label} (rc={proc.returncode}) ===\n{proc.stdout}{proc.stderr}")
    (out_dir / "run.log").write_text("\n".join(logs), encoding="utf-8")


def handle_viewport_resize(
    zoom_state: dict,
    refresh_headers,
    client_w: int,
    client_h: int,
) -> bool:
    """Adapt the stretched header bars and the canvas to a new window size (P0).

    The brand bar and the four right-panel headers are drawlists stretched to the
    measured panel width.  They used to be refreshed only while the user dragged a
    splitter, so entering fullscreen left them at their old (letterboxed) width.
    This repaints them and requests one rebuild of the current view into the new
    canvas size.  It never moves a node and never touches ``graph_zoom``/``pan``:
    a resize must not change the camera.

    It also refuses to run while an absolute camera command is being installed
    (``zoom_state["camera_installing"]``) and ignores a "new" size that is the same as
    the last stable one, so a rebuild triggered by our own layout write can never feed
    a shrunken viewport size back into the next Frame Selected / Fit All.

    Returns ``True`` when a re-measure was requested.
    """
    if zoom_state.get("camera_installing"):
        return False  # a camera command owns the viewport right now
    try:
        client_w = int(client_w)
        client_h = int(client_h)
    except (TypeError, ValueError):
        return False
    if client_w <= 100 or client_h <= 100:
        return False
    if refresh_headers is not None:
        try:
            refresh_headers()
        except Exception:  # noqa: BLE001 - never let a resize break the loop
            pass
    try:
        right_w = float(dpg.get_item_rect_size("right_panel")[0])
    except Exception:  # noqa: BLE001 - layout mid-flight
        right_w = 420.0
    if right_w < 120.0:
        right_w = 420.0
    # Keep the cached canvas area in sync (the drawlist levels have no live node the
    # canvas origin could be calibrated from).
    candidate = (
        max(360.0, float(client_w) - right_w - 12.0),
        max(240.0, float(client_h) - 96.0 - 12.0),
    )
    stable = zoom_state.get("last_stable_view_size")
    if stable is not None:
        try:
            same_size = (
                abs(candidate[0] - float(stable[0])) <= 1.0
                and abs(candidate[1] - float(stable[1])) <= 1.0
            )
        except (TypeError, ValueError, IndexError):
            same_size = False
        if same_size:
            # Nothing actually changed (or the delta came from a header rebuild / our
            # own layout write): keep the stable size so the camera keeps being
            # computed from the same viewport.
            return False
    # A camera command measured this very viewport, so this "change" is our own
    # rebuild showing up one frame later: adopt it without opening a settle loop.
    camera_size = zoom_state.get("camera_view_size")
    if camera_size is not None:
        try:
            same_as_camera = (
                abs(candidate[0] - float(camera_size[0])) <= 1.0
                and abs(candidate[1] - float(camera_size[1])) <= 1.0
            )
        except (TypeError, ValueError, IndexError):
            same_as_camera = False
        if same_as_camera:
            zoom_state["last_stable_view_size"] = candidate
            zoom_state["view_size"] = candidate
            return False
    zoom_state["last_stable_view_size"] = candidate
    zoom_state["view_size"] = candidate
    zoom_state["dirty"] = True
    return True


def launch_app() -> None:
    dpg.create_context()
    state = AppState()
    tags = build_ui(state)
    zoom_state = tags["zoom_state"]
    render_view = tags["render_view"]
    refresh_all = tags["refresh_all"]
    refresh_right_headers = tags["refresh_right_headers"]
    _vp_w, _vp_h = _viewport_size(1360, 820)
    dpg.create_viewport(title="WeaselLM - Native LLM Architecture CAD", width=_vp_w, height=_vp_h)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)
    last_sel: list[str] = []
    last_rp_w = 0
    last_client: tuple[int, int] = (0, 0)
    resize_settle = 0

    def _client_size() -> tuple[int, int]:
        """Viewport client size, or ``(0, 0)`` when DearPyGui is not ready yet."""
        try:
            return int(dpg.get_viewport_client_width()), int(dpg.get_viewport_client_height())
        except Exception:  # noqa: BLE001 - viewport not created yet
            return 0, 0

    while dpg.is_dearpygui_running():
        client_w, client_h = _client_size()
        if client_w > 100 and client_h > 100 and (
            abs(client_w - last_client[0]) > 2 or abs(client_h - last_client[1]) > 2
        ):
            last_client = (client_w, client_h)
            # The panel rects settle one or two frames after the client size changes,
            # so keep re-measuring for a few frames instead of using a stale width.
            resize_settle = 4
        if resize_settle > 0:
            # A camera command (F/A/Home) just installed an absolute (zoom, pan) and
            # measured the viewport for it: never re-measure on top of that, otherwise
            # the resize would feed a different view size back into the camera.
            camera_settling = bool(zoom_state.get("camera_installing")) or int(
                zoom_state.get("camera_settle_skip", 0)
            ) > 0
            if camera_settling:
                zoom_state["camera_settle_skip"] = max(
                    0, int(zoom_state.get("camera_settle_skip", 1)) - 1
                )
            else:
                resize_settle -= 1
                handle_viewport_resize(zoom_state, refresh_right_headers, *last_client)
        elif zoom_state.get("camera_settle_skip", 0):
            zoom_state["camera_settle_skip"] = max(
                0, int(zoom_state.get("camera_settle_skip", 1)) - 1
            )
        try:
            cur_rp_w = int(dpg.get_item_rect_size("right_panel")[0])
            if cur_rp_w > 120 and abs(cur_rp_w - last_rp_w) > 4:
                last_rp_w = cur_rp_w
                refresh_right_headers()  # type: ignore[operator]
        except Exception:
            pass
        cur_sel = get_selected_node_ids()
        if cur_sel != last_sel:
            last_sel = list(cur_sel)
            render_inspector_panel("inspector_container", state, lambda: render_ledger_panel("ledger_container", state, show_header=False), show_header=False)
        if zoom_state["refresh_all"]:  # type: ignore[index]
            zoom_state["refresh_all"] = False  # type: ignore[index]
            zoom_state["dirty"] = False  # type: ignore[index]
            refresh_all()  # type: ignore[operator]
        elif zoom_state["dirty"]:  # type: ignore[index]
            zoom_state["dirty"] = False  # type: ignore[index]
            render_view()  # type: ignore[operator]
        finished = state.poll_wind_tunnel()
        if state.proxy_steps:
            dpg.set_value("wt_proxy_series", [state.proxy_steps, state.proxy_losses])
        if state.base_steps:
            dpg.set_value("wt_base_series", [state.base_steps, state.base_losses])
        if finished:
            dpg.configure_item("btn_wind_tunnel", label=t("action.wind_tunnel"))
            dpg.bind_item_theme("btn_wind_tunnel", get_primary_button_theme())
            dpg.set_value("log_text", state.last_log)
            # B9: poll_wind_tunnel just captured the measured MoD rate; repaint the
            # ledger so ACTUAL leaves "N/A" without requiring another manual refresh.
            render_ledger_panel("ledger_container", state, show_header=False)
        elif state.bench_proc is not None and state.bench_eta_text:
            dpg.set_value("log_text", state.bench_eta_text)
        dpg.render_dearpygui_frame()
    dpg.destroy_context()
