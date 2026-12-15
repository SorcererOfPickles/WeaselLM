#!/usr/bin/env python
"""Capture the README screenshot sets from the real DearPyGui studio.

Each invocation builds a fresh :class:`AppState` / ``build_ui`` at the configured
viewport (default ``WEASELLM_VIEWPORT=1680x1000``), drives the *same* callbacks the
menu items, buttons and shortcuts use, and writes real PNGs with
``dpg.output_frame_buffer``.  Nothing is mocked or painted into the image.

Two sets are produced, one per UI language:

    python scripts/capture_readme_screenshots.py --lang zh
    python scripts/capture_readme_screenshots.py --lang en

Outputs land in ``docs/screenshots/<lang>/`` with the same base file names.  A
``capture_report.json`` with language/label evidence, image dimensions, file sizes
and the layout/run facts asserted at capture time is written next to them under
``build/readme_screenshots/<lang>/`` (git-ignored).

The script refuses to write a screenshot that is missing, tiny or a single flat
colour; the post-check needs Pillow, which is optional (without it only the PNG
signature / size checks run).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("WEASELLM_VIEWPORT", "1680x1000")

import dearpygui.dearpygui as dpg  # noqa: E402

from weasellm.presets import (  # noqa: E402
    build_llama_preset,
    build_looped_preset,
    build_photon_mod_loop_preset,
    build_selectively_tied_preset,
)
from weasellm.project import Project  # noqa: E402
from weasellm.ui.app import build_ui  # noqa: E402
from weasellm.ui.i18n import is_en, set_lang, t  # noqa: E402
from weasellm.ui.layout import layered_layout  # noqa: E402
from weasellm.ui.state import WT_COMPLETED, AppState  # noqa: E402

BUTTON = "mvAppItemType::mvButton"
SHOTS = (
    "01_l0_overview.png",
    "02_block_editor.png",
    "03_attention_l3.png",
    "04_wind_tunnel.png",
    "05_project_manager.png",
    "06_file_browser.png",
    "07_auto_layout_photon.png",
)


def _viewport_size() -> tuple[int, int]:
    raw = os.environ.get("WEASELLM_VIEWPORT", "1680x1000")
    try:
        w, h = raw.lower().split("x", 1)
        return max(1024, int(w)), max(600, int(h))
    except Exception:  # noqa: BLE001
        return 1680, 1000


def _walk(root):
    yield root
    try:
        children = dpg.get_item_children(root) or {}
    except Exception:  # noqa: BLE001
        return
    for kids in children.values():
        for kid in kids or []:
            yield from _walk(kid)


def _find(root, label: str, kind: str):
    for item in _walk(root):
        if item == root:
            continue
        with contextlib.suppress(Exception):
            if dpg.get_item_type(item) == kind:
                if (dpg.get_item_configuration(item) or {}).get("label") == label:
                    return item
    return None


def _fire(item) -> None:
    """Invoke an item's own callback the way a click does."""
    cb = (dpg.get_item_configuration(item) or {}).get("callback")
    if cb is None:
        raise RuntimeError(f"item {item} has no callback")
    dpg.run_callbacks([(cb, item, None, None)])


def _prepare_project(scratch: Path) -> Path:
    """A real project folder with several exported models, for the manager shot."""
    project_dir = scratch / "showcase_project"
    if project_dir.exists():
        shutil.rmtree(project_dir)
    project = Project.create(project_dir, name="WeaselLM Showcase")
    project.add_model("Llama", build_llama_preset(), activate=True)
    project.add_model("PHOTON MoD (selective FFN sharing)", build_photon_mod_loop_preset())
    project.add_model("Looped", build_looped_preset())
    project.add_model("Selectively Tied", build_selectively_tied_preset())
    project.export_all()
    return project_dir


def _png_info(path: Path) -> dict:
    info = {"bytes": path.stat().st_size, "sha256": None, "width": None, "height": None,
            "distinct_colours": None}
    import hashlib

    info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"{path.name}: not a PNG")
    info["width"] = int.from_bytes(raw[16:20], "big")
    info["height"] = int.from_bytes(raw[20:24], "big")
    try:
        from PIL import Image

        with Image.open(path) as im:
            rgb = im.convert("RGB")
            small = rgb.resize((160, 90))
            colours = small.getcolors(maxcolors=160 * 90) or []
            info["distinct_colours"] = len({colour for _count, colour in colours})
    except Exception as exc:  # noqa: BLE001 - Pillow is optional
        info["pixel_check"] = f"skipped: {exc}"
    if info["distinct_colours"] is not None and info["distinct_colours"] < 24:
        raise RuntimeError(f"{path.name}: looks blank ({info['distinct_colours']} colours)")
    if info["bytes"] < 10_000:
        raise RuntimeError(f"{path.name}: suspiciously small ({info['bytes']} bytes)")
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--scratch", type=Path, default=None)
    args = parser.parse_args()

    out_dir = (args.out or (ROOT / "docs" / "screenshots" / args.lang)).resolve()
    scratch = (args.scratch or (ROOT / "build" / "readme_screenshots" / args.lang)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WEASELLM_FILE_BROWSER_STATE", str(scratch / "file_browser_state.json"))

    # Build the sample project before DearPyGui exists: it is a plain folder.
    project_dir = _prepare_project(scratch)

    set_lang(args.lang)
    dpg.create_context()
    state = AppState()
    state.lang = args.lang
    tags = build_ui(state)
    zoom_state = tags["zoom_state"]
    vp_w, vp_h = _viewport_size()
    dpg.create_viewport(title=f"WeaselLM README screenshots ({args.lang})", width=vp_w, height=vp_h,
                        x_pos=40, y_pos=20)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)

    def pump(n: int = 1) -> None:
        for _ in range(max(1, int(n))):
            if not dpg.is_dearpygui_running():
                break
            if zoom_state.get("refresh_all"):
                zoom_state["refresh_all"] = False
                zoom_state["dirty"] = False
                tags["refresh_all"]()
            elif zoom_state.get("dirty"):
                zoom_state["dirty"] = False
                tags["render_view"]()
            finished = state.poll_wind_tunnel()
            if state.proxy_steps:
                dpg.set_value("wt_proxy_series", [state.proxy_steps, state.proxy_losses])
            if state.base_steps:
                dpg.set_value("wt_base_series", [state.base_steps, state.base_losses])
            if finished:
                dpg.configure_item("btn_wind_tunnel", label=t("action.wind_tunnel"))
                dpg.set_value("log_text", state.last_log)
            elif state.bench_proc is not None and state.bench_eta_text:
                dpg.set_value("log_text", state.bench_eta_text)
            dpg.render_dearpygui_frame()

    def snap(name: str) -> dict:
        tags["refresh_all"]()
        pump(8)
        path = out_dir / name
        with contextlib.suppress(Exception):
            path.unlink()
        for _attempt in range(4):
            with contextlib.suppress(Exception):
                dpg.output_frame_buffer(str(path))
            pump(3)
            if path.exists() and path.stat().st_size > 10_000:
                break
            time.sleep(0.25)
        if not path.exists():
            raise RuntimeError(f"frame buffer capture failed for {name}")
        return {"file": name, **_png_info(path)}

    report: dict = {"language": args.lang, "viewport_requested": [vp_w, vp_h], "screenshots": [],
                    "evidence": {}}
    pump(12)

    # -- language evidence: visible labels actually changed -------------------
    menu_file = (dpg.get_item_configuration("menu_file") or {}).get("label")
    btn_wt = (dpg.get_item_configuration("btn_wind_tunnel") or {}).get("label")
    expect_file = "File" if args.lang == "en" else "文件"
    expect_wt = "Start Wind Tunnel" if args.lang == "en" else "启动风洞测试"
    assert menu_file == expect_file, f"language label not applied: menu_file={menu_file!r}"
    assert btn_wt == expect_wt, f"language label not applied: btn_wind_tunnel={btn_wt!r}"
    report["evidence"]["language"] = {
        "menu_file": menu_file, "btn_wind_tunnel": btn_wt, "is_en": is_en(),
        "menu_presets": (dpg.get_item_configuration("menu_presets") or {}).get("label"),
        "menu_edit": (dpg.get_item_configuration("menu_edit") or {}).get("label"),
        "menu_actions": (dpg.get_item_configuration("menu_actions") or {}).get("label"),
    }

    # -- 01 L0 overview (llama preset) ---------------------------------------
    state.load_preset("llama")
    pump(3)
    tags["fit_all"]()
    pump(6)
    report["screenshots"].append(snap("01_l0_overview.png"))
    report["evidence"]["01_l0_overview"] = {
        "preset": "llama", "level": state.nav_stack[-1], "l0_edit_mode": state.l0_edit_mode,
        "params": state.inf_full.ledger.total_params if state.inf_full else None,
    }

    # -- 02 L1 block canvas (node editor) ------------------------------------
    state.dive_into("L1", "llama_block")
    pump(3)
    tags["auto_layout"]("horizontal")
    pump(3)
    tags["fit_all"]()
    pump(6)
    report["screenshots"].append(snap("02_block_editor.png"))
    report["evidence"]["02_block_editor"] = {
        "preset": "llama", "level": state.nav_stack[-1],
        "node_count": len(state.blueprint.subgraphs["llama_block"].nodes),
    }

    # -- 03 L3 attention derived view ----------------------------------------
    state.dive_into("L2", "attn")
    pump(3)
    state.dive_into("L3", "attn")
    pump(3)
    tags["auto_layout"]("horizontal")
    pump(3)
    tags["fit_all"]()
    pump(6)
    report["screenshots"].append(snap("03_attention_l3.png"))
    l3 = state.active_l3_graph()
    report["evidence"]["03_attention_l3"] = {
        "level": state.nav_stack[-1],
        "derived_preview": not any(k == "llama_block.attn" for k in state.blueprint.l3_graphs),
        "node_types": sorted({n.type for n in l3.nodes}) if l3 is not None else [],
    }

    # -- 04 Wind Tunnel, real completed synthetic run ------------------------
    state.load_preset("llama")
    pump(3)
    export_dir = scratch / "export_llama"
    state.export_dir = export_dir
    state.wt_synthetic = True
    state.wt_max_tokens = 1024
    state.wt_seq_len = 64
    state.wt_seeds = "42"
    state.wt_device = "auto"
    state.wt_dtype = "fp32"
    state.wt_compare_mode = "body"
    tags["refresh_all"]()
    pump(3)
    btn = _find("main_window", t("action.wind_tunnel"), BUTTON)
    if btn is None:
        raise RuntimeError("Start Wind Tunnel button not found")
    _fire(btn)
    pump(3)
    deadline = time.time() + 240
    while state.bench_proc is not None and time.time() < deadline:
        pump(1)
        time.sleep(0.05)
    if state.bench_proc is not None:
        state.stop_wind_tunnel_subprocess()
        raise RuntimeError("Wind Tunnel did not finish within 240 s")
    pump(3)
    tags["refresh_all"]()
    pump(8)
    report["screenshots"].append(snap("04_wind_tunnel.png"))
    report["evidence"]["04_wind_tunnel"] = {
        "status": state.wt_status, "completed": state.wt_status == WT_COMPLETED,
        "mode": (state.wt_result or {}).get("mode"),
        "device": (state.wt_result or {}).get("device"),
        "dtype": (state.wt_result or {}).get("dtype"),
        "steps": len(state.proxy_steps), "baseline_steps": len(state.base_steps),
        "last_log_tail": state.last_log[-400:],
        "last_run": (state.wt_result or {}).get("summary"),
    }
    if state.wt_status != WT_COMPLETED:
        raise RuntimeError(f"Wind Tunnel result was not completed: {state.wt_status}")

    # -- 05 Project manager with four exported models ------------------------
    tags["project_open"](project_dir)
    pump(4)
    tags["project_show"]()
    pump(8)
    report["screenshots"].append(snap("05_project_manager.png"))
    project = tags["project"]()
    report["evidence"]["05_project_manager"] = {
        "project_models": [e.name for e in project.list_models()] if project is not None else [],
        "current": project.current_model().name if project is not None and project.current_model() else None,
        "path": str(project.root) if project is not None else None,
    }
    dpg.configure_item("project_window", show=False)
    pump(2)

    # -- 06 shared in-app file browser (File -> Open) ------------------------
    tags["open_loom"]()
    pump(10)
    dialog = tags["file_browser"]()
    if dialog is None:
        raise RuntimeError("File browser did not open")
    report["screenshots"].append(snap("06_file_browser.png"))
    report["evidence"]["06_file_browser"] = {
        "is_open": bool(getattr(dialog, "is_open", False)),
        "mode": getattr(dialog, "mode", None),
    }
    with contextlib.suppress(Exception):
        dialog.close()
    pump(3)

    # -- 07 PHOTON MoD (selective FFN sharing) after Semantic auto layout (G) --
    state.project_root = None
    state.project_path = None
    state.load_preset("photon_mod_loop")
    state.l0_edit_mode = True
    state.active_graph = "root"
    tags["refresh_all"]()
    pump(4)
    tags["auto_layout"]("semantic")
    pump(4)
    tags["fit_all"]()
    pump(8)
    # The four semantic lanes are a tall graph; Fit All clamps at the node editor's
    # 35 % interactive floor and the live canvas reports ~60 px more height than the
    # visible viewport, so the bottom Repeat is cut off.  Use the normal zoom-out and
    # pan viewport controls (the same callbacks as the "-" button / middle drag) so
    # the README image shows every lane without changing the layout.
    view_w, view_h = dpg.get_item_rect_size("canvas_container")
    tags["apply_zoom"](state.graph_zoom * 0.85, (view_w / 2.0, view_h / 2.0))
    pump(4)
    tags["pan_by"](0, -50)
    pump(6)
    report["screenshots"].append(snap("07_auto_layout_photon.png"))
    report["evidence"]["view_adjusted"] = {
        "zoom": state.graph_zoom, "pan": [state.viewport().pan_x, state.viewport().pan_y],
    }
    graph = state.blueprint.graph
    layout = layered_layout(graph.nodes, graph.edges, mode="semantic")
    moved = all(
        abs(float(node.position[0]) - float(layout.positions[node.id][0])) <= 0.5
        and abs(float(node.position[1]) - float(layout.positions[node.id][1])) <= 0.5
        for node in graph.nodes
        if node.id in layout.positions
    )
    report["evidence"]["07_auto_layout_photon"] = {
        "preset": "photon_mod_loop", "strategy": layout.strategy,
        "features": list(layout.features), "lanes": [list(lane) for lane in layout.lanes],
        "positions_match_deterministic_layout": moved, "layout_mode": graph.layout_mode,
    }
    if layout.strategy != "semantic-u" or len(layout.lanes) != 4 or not moved:
        raise RuntimeError(f"semantic lane layout not applied: {layout.strategy}, {len(layout.lanes)} lanes")

    # -- close ---------------------------------------------------------------
    report["image_dimensions"] = {
        s["file"]: [s["width"], s["height"]] for s in report["screenshots"]
    }
    report["all_files"] = sorted(p.name for p in out_dir.glob("*.png"))
    expected = set(SHOTS)
    missing = sorted(expected - set(report["all_files"]))
    if missing:
        raise RuntimeError(f"missing screenshots: {missing}")
    (scratch / "capture_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with contextlib.suppress(Exception):
        dpg.destroy_context()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
