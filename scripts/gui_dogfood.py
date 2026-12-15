#!/usr/bin/env python
"""WeaselLM Public Alpha RC1 - GUI dogfood acceptance driver.

This script builds the *real* DearPyGui studio (``build_ui(state)``), shows a real
viewport and drives the same callbacks / tags that the buttons, menus and keyboard
shortcuts use.  Nothing here edits blueprint JSON by hand, calls a compiler
internal to fabricate a result, or patches the generated ``model.py``.

Coverage layers reported for every step (see ``docs/GUI_DOGFOOD.md``):

``State API``
    Direct ``state.*`` method call.  NOT GUI coverage.
``Callback``
    A tag/callback taken from the live UI (menu item / button / inspector widget /
    node-editor link callback / diagram click router) and invoked the way
    DearPyGui invokes it (``dpg.run_callbacks`` dispatches by arity, exactly like
    ``dearpygui.dearpygui.run_callbacks``).
``Real input``
    Injected OS mouse/keyboard events (SendInput / mouse_event).  Attempted for
    node selection and *not* used: see ``docs/GUI_DOGFOOD.md``.
``Manual``
    Only a human at the machine can confirm it.

Known harness limitations (reported, not worked around silently):

* DearPyGui 2.3.1 exposes ``get_selected_nodes``/``clear_selected_nodes`` but no
  setter, so a test process cannot put the node editor into a "node selected"
  state.  The inspector-driven steps therefore inject the selection through the
  same seam the repository's own viewport tests use
  (``monkeypatch.setattr(app_module, "get_selected_node_ids", ...)``).  The
  inspector widgets and their callbacks are the real ones; the *selection* is
  simulated.
* There is no way to click through a *native* modal file dialog headlessly.  The studio
  no longer uses one: every project I/O entry point opens the in-app
  ``FileBrowserDialog``, which this driver drives directly (navigate, set the file name,
  ``accept()``) exactly like the widgets' own callbacks.

Usage:
    python scripts/gui_dogfood.py [--out ui_dogfood] [--no-artifacts]

Exit code is non-zero when any workflow fails.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("WEASELLM_VIEWPORT", "1680x1000")

import dearpygui.dearpygui as dpg  # noqa: E402

from weasellm.compiler.weight_binding import resolve_weight_bindings  # noqa: E402
from weasellm.registry.nodes import resolve_node_ports  # noqa: E402
from weasellm.ui import app as app_module  # noqa: E402
from weasellm.ui import canvas as canvas_module  # noqa: E402
from weasellm.ui import diagram as diagram_module  # noqa: E402
from weasellm.ui import inspector as inspector_module  # noqa: E402
from weasellm.ui.app import build_ui  # noqa: E402
from weasellm.ui.i18n import t  # noqa: E402
from weasellm.ui.ledger import render_ledger_panel  # noqa: E402
from weasellm.ui.state import AppState, blueprint_hash  # noqa: E402

DEFAULT_OUT = ROOT / "ui_dogfood"
SHARED_ARTIFACTS = Path(
    r"C:\Users\Zian Xu\Documents\deepseek-harness\llm\archloom-src\rc1-artifacts"
)

TEXT = "mvAppItemType::mvText"
BUTTON = "mvAppItemType::mvButton"
MENU_ITEM = "mvAppItemType::mvMenuItem"
INPUT_INT = "mvAppItemType::mvInputInt"
INPUT_FLOAT = "mvAppItemType::mvInputFloat"
INPUT_TEXT = "mvAppItemType::mvInputText"
COMBO = "mvAppItemType::mvCombo"
CHECKBOX = "mvAppItemType::mvCheckbox"
NODE_ATTR = "mvAppItemType::mvNodeAttribute"

# DearPyGui node attribute kinds (2.3.1): Input=0, Output=1, Static=2.
ATTR_INPUT = 0
ATTR_OUTPUT = 1


# ---------------------------------------------------------------------------
# Result recording
# ---------------------------------------------------------------------------
class Recording:
    """Collects per-workflow verdicts, layer-tagged actions, checks and bugs."""

    WORKFLOW_NAMES = {
        0: "Bundle production (minimal GUI flow)",
        1: "Blank project -> L0 Graph Edit",
        2: "L0 add / connect / configure / delete + diagnostics",
        3: "L1/L2 edit: add SwiGLU, rewire, Attention params, ledger",
        4: "L3 materialisation of Attention + param edit changes code",
        5: "Selective weight sharing (FFN shared, Attention unique) + pin baseline",
        6: "PHOTON + FFN-only MoD (mod_capacity via inspector, MoD wrapper in code)",
        7: "Undo / redo / save / close / reload",
        8: "Static analysis + Wind Tunnel (real corpus) + PyTorch export",
    }

    def __init__(self) -> None:
        self.workflows: list[dict] = []
        self.bugs: list[dict] = []
        self.current: dict | None = None

    def begin(self, wid: int) -> None:
        self.current = {
            "id": wid,
            "name": self.WORKFLOW_NAMES[wid],
            "verdict": "PASS",
            "layers": [],
            "actions": [],
            "screenshots": [],
            "checks": [],
            "notes": [],
            "error": None,
        }
        self.workflows.append(self.current)

    def act(self, layer: str, action: str) -> None:
        assert self.current is not None
        if layer not in self.current["layers"]:
            self.current["layers"].append(layer)
        self.current["actions"].append({"layer": layer, "action": action})

    def shot(self, path: Path | None) -> None:
        assert self.current is not None
        if path is not None:
            self.current["screenshots"].append(path.name)

    def check(self, label: str, cond: bool, evidence: str = "") -> None:
        assert self.current is not None
        ok = bool(cond)
        self.current["checks"].append(
            {"label": label, "ok": ok, "evidence": str(evidence)[:1200]}
        )
        if not ok:
            self.current["verdict"] = "FAIL"
            raise AssertionError(f"{label} :: {evidence}")

    def note(self, text: str) -> None:
        assert self.current is not None
        self.current["notes"].append(text)

    def fail(self, exc: BaseException) -> None:
        assert self.current is not None
        self.current["verdict"] = "FAIL"
        self.current["error"] = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )[-4000:]

    def bug(self, bid: str, severity: str, title: str, evidence: str, layer: str) -> None:
        if any(b["id"] == bid for b in self.bugs):
            return
        self.bugs.append(
            {
                "id": bid,
                "severity": severity,
                "title": title,
                "evidence": str(evidence)[:1600],
                "layer": layer,
                "workflow": self.current["id"] if self.current else None,
            }
        )


# ---------------------------------------------------------------------------
# GUI driver
# ---------------------------------------------------------------------------
class Gui:
    """Owns the DearPyGui context, the AppState and the callback-plumbing helpers."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.state: AppState | None = None
        self.tags: dict | None = None
        self.log_path = out / "run.log"

    # -- logging ---------------------------------------------------------
    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}] {message}\n")

    # -- lifecycle -------------------------------------------------------
    @staticmethod
    def _viewport_size() -> tuple[int, int]:
        raw = os.environ.get("WEASELLM_VIEWPORT", "1680x1000")
        try:
            w, h = raw.lower().split("x", 1)
            return max(1024, int(w)), max(600, int(h))
        except Exception:  # noqa: BLE001
            return 1680, 1000

    def build(self, title: str = "WeaselLM - GUI Dogfood") -> None:
        dpg.create_context()
        self.state = AppState()
        self.tags = build_ui(self.state)
        w, h = self._viewport_size()
        dpg.create_viewport(title=title, width=w, height=h, x_pos=80, y_pos=40)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
        self.frame(8)

    def teardown(self) -> None:
        with contextlib.suppress(Exception):
            dpg.destroy_context()
        self.state = None
        self.tags = None

    # -- frame loop (mirrors launch_app's body) --------------------------
    def frame(self, n: int = 1) -> None:
        assert self.tags is not None and self.state is not None
        zs = self.tags["zoom_state"]
        for _ in range(max(1, int(n))):
            if zs.get("refresh_all"):
                zs["refresh_all"] = False
                zs["dirty"] = False
                self.tags["refresh_all"]()
            elif zs.get("dirty"):
                zs["dirty"] = False
                self.tags["render_view"]()
            finished = self.state.poll_wind_tunnel()
            if self.state.proxy_steps:
                dpg.set_value(
                    "wt_proxy_series", [self.state.proxy_steps, self.state.proxy_losses]
                )
            if self.state.base_steps:
                dpg.set_value(
                    "wt_base_series", [self.state.base_steps, self.state.base_losses]
                )
            if finished:
                dpg.set_value("log_text", self.state.last_log)
                # Mirror launch_app: B9's measured MoD rate must reach the ledger.
                render_ledger_panel("ledger_container", self.state, show_header=False)
            elif self.state.bench_proc is not None and self.state.bench_eta_text:
                dpg.set_value("log_text", self.state.bench_eta_text)
            dpg.render_dearpygui_frame()

    def snap(self, name: str, rec: Recording | None = None) -> Path:
        self.frame(3)
        path = self.out / f"{name}.png"
        with contextlib.suppress(Exception):
            dpg.output_frame_buffer(str(path))
        self.frame(1)
        if rec is not None:
            rec.shot(path if path.exists() else None)
        self.log(f"screenshot {path.name} ({'ok' if path.exists() else 'MISSING'})")
        return path

    # -- introspection ---------------------------------------------------
    @staticmethod
    def cfg(item) -> dict:
        try:
            return dpg.get_item_configuration(item) or {}
        except Exception:  # noqa: BLE001 - item vanished mid-walk
            return {}

    @staticmethod
    def kind(item) -> str:
        try:
            return dpg.get_item_type(item) or ""
        except Exception:  # noqa: BLE001
            return ""

    def walk(self, root):
        yield root
        try:
            children = dpg.get_item_children(root) or {}
        except Exception:  # noqa: BLE001
            return
        for kids in children.values():
            for kid in kids or []:
                yield from self.walk(kid)

    def find(
        self,
        label: str | None = None,
        *,
        parent="main_window",
        contains: bool = False,
        kinds: tuple[str, ...] | None = None,
        user_data=...,
    ):
        for item in self.walk(parent):
            if item == parent:
                continue
            k = self.kind(item)
            if kinds is not None and k not in kinds:
                continue
            cfg = self.cfg(item)
            if user_data is not ... and cfg.get("user_data") != user_data:
                continue
            if label is not None:
                got = str(cfg.get("label") or "")
                if contains:
                    if label not in got:
                        continue
                elif got != label:
                    continue
            return item
        return None

    def find_all_labels(self, parent="main_window") -> list[str]:
        labels = []
        for item in self.walk(parent):
            if item == parent:
                continue
            lbl = self.cfg(item).get("label")
            if lbl:
                labels.append(str(lbl))
        return labels

    def text_items(self, parent) -> list[str]:
        values = []
        for item in self.walk(parent):
            if item == parent:
                continue
            if self.kind(item) == TEXT:
                with contextlib.suppress(Exception):
                    values.append(str(dpg.get_value(item)))
        return values

    # -- callback firing -------------------------------------------------
    def fire(self, item, app_data=None, *, layer: str = "Callback", rec: Recording | None = None,
             describe: str | None = None) -> None:
        cfg = self.cfg(item)
        cb = cfg.get("callback")
        if cb is None:
            raise AssertionError(f"item {item!r} has no callback")
        user_data = cfg.get("user_data")
        if rec is not None:
            label = cfg.get("label") or self.kind(item)
            rec.act(layer, describe or f"fire {self.kind(item).split('::')[-1]} {label!r}")
        # DearPyGui's own dispatcher, so 0/2/3-arg callbacks are called exactly
        # like a real click would call them.
        dpg.run_callbacks([(cb, item, app_data, user_data)])

    def fire_widget(self, item, value, *, rec: Recording | None = None, describe: str | None = None):
        dpg.set_value(item, value)
        self.fire(item, value, rec=rec, describe=describe)

    def goto_l3_attn_from_l1(self, rec: Recording | None = None) -> None:
        """L1 llama_block -> L2 attn (node button) -> L3 (module button)."""
        attn_tag = canvas_module._LIVE_NODE_TAGS.get("attn")
        if attn_tag is None:
            raise AssertionError("L1 block does not render the attn node")
        btn = self.find(label="查看内部 →", parent=attn_tag[0], kinds=(BUTTON,))
        if btn is None:
            raise AssertionError(f"no L2 dive button on attn: {self.find_all_labels(attn_tag[0])}")
        self.fire(btn, rec=rec, describe="Attention node button '查看内部 →' (L1 -> L2)")
        self.frame(3)
        if self.state.nav_stack[-1] != ("L2", "attn"):
            raise AssertionError(f"expected L2:attn, got {self.state.nav_stack}")
        dive = self.find(label="查看底层算子图", parent="canvas_container", kinds=(BUTTON,))
        if dive is None:
            raise AssertionError(f"L2 panel has no L3 button: {self.find_all_labels('canvas_container')}")
        self.fire(dive, rec=rec, describe="L2 button '查看底层算子图' (L2 -> L3)")
        self.frame(3)
        if self.state.nav_stack[-1][0] != "L3":
            raise AssertionError(f"expected L3, got {self.state.nav_stack}")

    def goto_l3_attn(self, rec: Recording | None = None) -> None:
        """Fresh llama preset -> L0 overview -> L1 -> L2 attn -> L3."""
        self.menu("preset.llama", menu_tag="menu_presets", rec=rec)
        self.ensure_overview(rec=rec)
        self.enter_l1_block(rec=rec)
        self.goto_l3_attn_from_l1(rec=rec)

    def ensure_overview(self, rec: Recording | None = None) -> None:
        """Leave L0 Graph Edit so the overview tower (diagram click routing) is shown."""
        if not self.state.l0_edit_mode:
            return
        btn = self.find(label="总览视图", parent="graph_tabs_bar", kinds=(BUTTON,))
        if btn is None:
            raise AssertionError(f"no L0 overview toggle: {self.find_all_labels('graph_tabs_bar')}")
        self.fire(btn, rec=rec, describe="press '总览视图' (back to L0 Overview)")
        self.frame(3)

    def ensure_l0_edit(self, rec: Recording | None = None) -> None:
        """Enter L0 Graph Edit (the only view where root macro nodes are editable)."""
        if self.state.l0_edit_mode:
            return
        btn = self.find(label="编图模式", parent="graph_tabs_bar", kinds=(BUTTON,))
        if btn is None:
            raise AssertionError(f"no L0 edit-mode toggle: {self.find_all_labels('graph_tabs_bar')}")
        self.fire(btn, rec=rec, describe="press '编图模式' (enter L0 Graph Edit)")
        self.frame(3)

    def menu(self, key_or_label: str, *, menu_tag: str, rec: Recording | None = None):
        label = t(key_or_label) if key_or_label.startswith(("file.", "preset.", "edit.", "action.")) else key_or_label
        item = self.find(label=label, parent=menu_tag, kinds=(MENU_ITEM,))
        if item is None:
            item = self.find(label=label, parent=menu_tag, kinds=(MENU_ITEM,), contains=True)
        if item is None:
            raise AssertionError(
                f"menu item {key_or_label!r} not found under {menu_tag}; have {self.find_all_labels(menu_tag)}"
            )
        self.fire(item, rec=rec, describe=f"menu item {label!r}")
        self.frame(2)

    # -- node editor plumbing --------------------------------------------
    def editor(self):
        ed = canvas_module._LIVE_EDITOR_ID
        if not ed or not dpg.does_item_exist(ed):
            raise AssertionError("no live node editor (is the canvas in graph mode?)")
        return ed

    @staticmethod
    def attr_kind(attr) -> int:
        return int(Gui.cfg(attr).get("attribute_type", -1))

    def node_attributes(self, node_id: str) -> list:
        entry = canvas_module._LIVE_NODE_TAGS.get(node_id)
        if not entry:
            raise AssertionError(f"node {node_id!r} is not on the live canvas")
        tag = entry[0]
        kids = dpg.get_item_children(tag, 1) or []
        return [k for k in kids if self.kind(k) == NODE_ATTR]

    def active_graph_key(self) -> str:
        return str(canvas_module._LIVE_GRAPH_KEY)

    def active_ports(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        assert self.state is not None
        key = self.active_graph_key()
        if key == "root":
            g = self.state.blueprint.graph
            return tuple(g.inputs), tuple(g.outputs)
        if key.startswith("L3:"):
            l3 = self.state.active_l3_graph()
            assert l3 is not None
            return tuple(l3.inputs), tuple(l3.outputs)
        sg = self.state.blueprint.subgraphs[key]
        return tuple(sg.inputs), tuple(sg.outputs)

    def active_nodes(self) -> list:
        assert self.state is not None
        key = self.active_graph_key()
        if key == "root":
            return list(self.state.blueprint.graph.nodes)
        if key.startswith("L3:"):
            l3 = self.state.active_l3_graph()
            return list(l3.nodes) if l3 else []
        return list(self.state.blueprint.subgraphs[key].nodes)

    def attr_tag(self, endpoint: str):
        node_id, _, port = endpoint.partition(":")
        if node_id == "in":
            tag = canvas_module._LIVE_PORT_TAGS.get("__in__")
            assert tag, "input node not rendered"
            attrs = [
                k
                for k in (dpg.get_item_children(tag, 1) or [])
                if self.kind(k) == NODE_ATTR and self.attr_kind(k) == ATTR_OUTPUT
            ]
            ports, _ = self.active_ports()
            return attrs[list(ports).index(port)]
        if node_id == "out":
            tag = canvas_module._LIVE_PORT_TAGS.get("__out__")
            assert tag, "output node not rendered"
            attrs = [
                k
                for k in (dpg.get_item_children(tag, 1) or [])
                if self.kind(k) == NODE_ATTR and self.attr_kind(k) == ATTR_INPUT
            ]
            _, ports = self.active_ports()
            return attrs[list(ports).index(port)]
        attrs = self.node_attributes(node_id)
        ins = [a for a in attrs if self.attr_kind(a) == ATTR_INPUT]
        outs = [a for a in attrs if self.attr_kind(a) == ATTR_OUTPUT]
        node = next(n for n in self.active_nodes() if n.id == node_id)
        in_ports, out_ports = resolve_node_ports(node, self.state.blueprint.subgraphs)
        if port in in_ports:
            return ins[in_ports.index(port)]
        return outs[out_ports.index(port)]

    def link(self, source: str, target: str, rec: Recording | None = None) -> None:
        """Drag a link: invoke the node editor's own link callback."""
        ed = self.editor()
        cb = self.cfg(ed).get("callback")
        assert cb is not None, "node editor has no link callback"
        a = self.attr_tag(source)
        b = self.attr_tag(target)
        if rec is not None:
            rec.act("Callback", f"node-editor link callback: {source} -> {target}")
        dpg.run_callbacks([(cb, ed, (a, b), None)])
        self.frame(1)

    def select_nodes(self, node_ids: list[str]) -> None:
        """No DPG API exists to select nodes; server-side selection is simulated."""
        # (kept as a single choke point so the limitation is explicit)
        raise AssertionError(
            "DearPyGui has no set_selected_nodes; use the inspector selection seam"
        )

    @contextlib.contextmanager
    def inspector_selection(self, node_id: str):
        """Simulate "node is selected" so the real inspector renders its params.

        DearPyGui 2.3.1 can only report selection, never set it, so this uses the
        same seam as ``tests/test_viewport.py`` (patch ``get_selected_node_ids``).
        Every widget + callback used below is the real inspector one.
        """
        old_app = app_module.get_selected_node_ids
        old_insp = inspector_module.get_selected_node_ids
        app_module.get_selected_node_ids = lambda: [node_id]
        inspector_module.get_selected_node_ids = lambda: [node_id]
        try:
            self.tags["refresh_all"]()
            self.frame(1)
            yield
        finally:
            app_module.get_selected_node_ids = old_app
            inspector_module.get_selected_node_ids = old_insp

    def _inspector_node_section_start(self, items: list) -> int:
        """Index of the 'selected node' marker so node params win over $var knobs.

        The global-config knobs and the selected node's params can share a label
        (``n_heads`` exists in both), so the node-parameter widgets are only
        searched after the "选中节点参数: <id>" header the inspector prints.
        """
        for idx, item in enumerate(items):
            if self.kind(item) != TEXT:
                continue
            with contextlib.suppress(Exception):
                value = str(dpg.get_value(item))
                if "选中节点参数" in value or "Selected node" in value:
                    return idx
        return len(items)  # no node section rendered

    def inspector_widget(self, key: str, *, kinds=None):
        items = list(self.walk("inspector_container"))
        start = self._inspector_node_section_start(items)
        for item in items[start:]:
            cfg = self.cfg(item)
            if cfg.get("user_data") == key and str(cfg.get("label") or "") == key:
                if kinds is None or self.kind(item) in kinds:
                    return item
        return None

    def set_node_param(self, node_id: str, key: str, value, rec: Recording | None = None) -> None:
        with self.inspector_selection(node_id):
            widget = self.inspector_widget(key)
            if widget is None:
                raise AssertionError(
                    f"inspector has no widget for {key!r} of node {node_id!r}; "
                    f"labels={[self.cfg(i).get('label') for i in self.walk('inspector_container') if self.kind(i) in (INPUT_INT, INPUT_FLOAT, INPUT_TEXT, COMBO, CHECKBOX)]}"
                )
            self.fire_widget(
                widget,
                value,
                rec=rec,
                describe=f"inspector widget {key!r} of {node_id} := {value!r}",
            )
        self.frame(1)

    def inspector_global_widget(self, key: str):
        """A GlobalConfig knob (rendered before the selected-node section).

        Matched on ``user_data`` only: in beginner mode the visible label is the
        plain-language Chinese name ("大脑宽度" for ``d_model``).
        """
        items = list(self.walk("inspector_container"))
        mark = self._inspector_node_section_start(items)
        for item in items[:mark]:
            cfg = self.cfg(item)
            if cfg.get("user_data") == key and self.kind(item) in (
                INPUT_INT, INPUT_FLOAT, INPUT_TEXT, COMBO, CHECKBOX,
            ):
                return item
        return None

    def set_global_config(self, key: str, value, rec: Recording | None = None) -> None:
        widget = self.inspector_global_widget(key)
        if widget is None:
            raise AssertionError(
                f"inspector has no GlobalConfig widget {key!r}; labels="
                f"{[self.cfg(i).get('label') for i in self.walk('inspector_container')]}"
            )
        self.fire_widget(
            widget, value, rec=rec, describe=f"inspector GlobalConfig {key} := {value!r}"
        )
        self.frame(1)

    def weight_binding_combo(self):
        for item in self.walk("inspector_container"):
            if self.kind(item) == COMBO and str(self.cfg(item).get("label")) == "mode":
                return item
        return None

    def set_weight_binding(self, node_id: str, mode: str, rec: Recording | None = None) -> None:
        with self.inspector_selection(node_id):
            combo = self.weight_binding_combo()
            if combo is None:
                raise AssertionError("inspector has no weight-binding 'mode' combo")
            self.fire_widget(
                combo, mode, rec=rec,
                describe=f"inspector weight-binding mode of {node_id} := {mode!r}",
            )
        self.frame(1)

    # -- diagram click routing -------------------------------------------
    def diagram_double_click(self, key_prefix: str, rec: Recording | None = None) -> str:
        """Route a real click through diagram.handle_diagram_click (the click handler)."""
        rects = diagram_module.get_last_diagram_hit_rects()
        target = next((r for r in rects if str(r[4] or "").startswith(key_prefix)), None)
        if target is None:
            raise AssertionError(
                f"no diagram hit box {key_prefix!r}; have {[r[4] for r in rects]}"
            )
        cx = (float(target[0]) + float(target[2])) / 2.0
        cy = (float(target[1]) + float(target[3])) / 2.0
        if rec is not None:
            rec.act("Callback", f"diagram click router at ({cx:.0f},{cy:.0f}) -> {target[4]}")
        diagram_module.handle_diagram_click(cx, cy)  # select
        self.frame(2)
        diagram_module.handle_diagram_click(cx, cy)  # dive
        self.frame(3)
        return str(target[4])

    def enter_l1_block(self, rec: Recording | None = None) -> None:
        """Open the first transformer block from the L0 view (layer row or folded Repeat)."""
        rects = diagram_module.get_last_diagram_hit_rects()
        keys = [str(r[4] or "") for r in rects]
        if any(k.startswith("L0:layer:1") for k in keys):
            self.diagram_double_click("L0:layer:1", rec=rec)
        elif any(k.startswith("L0:repeat:") for k in keys):
            # Weight-bound presets render the topological flow: the Repeat container
            # itself is the dive target (payload = first layer).
            self.diagram_double_click("L0:repeat:", rec=rec)
        else:
            raise AssertionError(f"no L0 dive target in {keys}")

    # -- ledger / log ----------------------------------------------------
    def ledger_texts(self) -> list[str]:
        return self.text_items("ledger_container")

    def ledger_has(self, needle: str) -> bool:
        return any(needle in text for text in self.ledger_texts())

    def log_text(self) -> str:
        with contextlib.suppress(Exception):
            return str(dpg.get_value("log_text"))
        return ""

    # -- GUI actions -----------------------------------------------------
    def export_code(self, rec: Recording | None = None, verify: bool = True) -> str:
        """Export through the real UI path.

        ``verify=True`` (the default for this acceptance driver) fires the explicit
        Actions -> "导出并校验 (--dry-run)" menu item; verification is opt-in in the
        shipped UI and no longer blocks the plain export button.
        """
        if verify:
            btn = self.find(label=t("action.dry_run"), parent="menu_actions", kinds=(MENU_ITEM,))
        else:
            btn = self.find(label=t("action.export_code"), parent="main_window", kinds=(BUTTON,))
        if btn is None and not verify:
            btn = self.find(label=t("action.export_code"), parent="menu_actions", kinds=(MENU_ITEM,))
        if btn is None:
            raise AssertionError(
                f"export path not found (verify={verify}); "
                f"menu={self.find_all_labels('menu_actions')}"
            )
        self.fire(
            btn, rec=rec,
            describe="press '导出并校验 (--dry-run)'" if verify else "press '导出代码' (fast export)",
        )
        self.frame(2)
        return self.log_text()

    def start_wind_tunnel(self, rec: Recording | None = None) -> None:
        btn = self.find(label=t("action.wind_tunnel"), parent="main_window", kinds=(BUTTON,))
        if btn is None:
            raise AssertionError("Wind Tunnel button not found")
        self.fire(btn, rec=rec, describe="press '启动风洞测试' (Start Wind Tunnel)")
        self.frame(2)

    def wait_wind_tunnel(self, timeout: float = 420.0) -> bool:
        start = time.time()
        while time.time() - start < timeout:
            self.frame(1)
            if self.state.bench_proc is None and (self.state.proxy_steps or self.state.base_steps):
                return True
            time.sleep(0.05)
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=20
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_corpus(path: Path) -> Path:
    """A small local text corpus so the Wind Tunnel runs on real text, not noise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "The little fox found a quiet corner of the library and read every book about the sea.",
        "A patient engineer measured the same circuit twice, then wrote down why the numbers differed.",
        "In the old observatory the astronomer kept a notebook of every clear night and every cloud.",
        "The river carried the paper boats past the mill, the bridge, and the sleeping town.",
        "She taught the class how to fold a wing from a single sheet and how to test it in the hall.",
        "A good notebook is a machine for remembering what you would otherwise repeat.",
        "The baker opened the shop before dawn and the whole street smelled of warm bread.",
        "He repaired the clock with a wooden peg, then listened to it strike the hour twice.",
        "Every experiment begins with a question small enough to answer this afternoon.",
        "The map was wrong about the hill, so the hikers learned the valley the hard way.",
        "A quiet room, a sharp pencil, and an honest measurement are worth more than a fast guess.",
        "The gardener wrote the name of each seed on a stone and lined them along the wall.",
        "When the wind changed the sailors shortened the sails and counted the harbour lights.",
        "The student checked the arithmetic three times and still found a different answer at night.",
        "A library is a conversation between people who never met but agreed to be careful.",
        "The shopkeeper weighed the flour, wrote the number down, and only then filled the bag.",
        "Rain on the tin roof made a rhythm the children tried to copy with spoons.",
        "The machine hummed, the needle moved, and the careful observer wrote the value in ink.",
        "He kept a list of the mistakes he had made, because the list was shorter than his excuses.",
        "The teacher asked for evidence, and the room became quieter and much more interesting.",
        "At the edge of the field a small stone marked where the old wall had stood.",
        "The cook tasted the soup, added a little salt, and tasted it again before serving.",
        "A clear diagram can save an hour of argument between two reasonable people.",
        "The train waited at the signal while the station cat slept on the warm platform.",
        "She labelled every jar, so the winter cupboard became a small museum of summer.",
        "The apprentice copied the master's notes and then wrote a better explanation in the margin.",
        "A slow measurement taken twice is usually faster than a fast one taken wrong.",
        "The lighthouse keeper polished the lens and watched the horizon until the storm arrived.",
        "The committee read the report aloud and asked the one question nobody had prepared for.",
        "He built the shelf from scrap wood, measured the wall twice, and it fit on the first try.",
        "The children drew maps of the garden and argued politely about the position of the gate.",
        "A single clear sentence at the top of the page can organise a whole week of work.",
        "The fisherman mended the net in the evening light and told the same story again.",
        "The chemist rinsed every flask, because the last surprise had come from a dirty one.",
        "The notebook lay open on the bench, and the pencil marks showed where the idea had changed.",
        "Snow covered the path, but the fence posts still showed the way to the barn.",
        "The audience applauded the small mechanical bird that flapped its wings three times.",
        "He wrote the units next to every number, and the mistake became obvious at once.",
        "The old bridge held, the new one was tested, and the river kept its own counsel.",
        "A careful sketch of the whole system is often the first real test of understanding.",
        "The clockmaker counted the teeth of the gear, then counted them again with a lens.",
        "Every spring the swallows returned to the same beam and rebuilt the same neat cup of mud.",
        "The engineer drew the failure on the whiteboard and the room finally agreed on the cause.",
        "She planted a row of beans beside the wall and kept a diary of the weather.",
        "The librarian repaired the torn page with wheat paste and a very steady hand.",
        "A short walk before the difficult problem often produced the missing idea.",
        "The two neighbours shared a ladder, a harvest, and a long argument about the fence.",
        "He measured the room, drew the plan, and discovered the door would not open inward.",
        "The kettle sang, the rain stopped, and the afternoon turned into a good hour of work.",
        "The museum label said only the year, the material, and the name of the person who made it.",
        "A good question is a tool: it removes what is unnecessary and leaves the shape of the answer.",
        "The boy counted the stars until he lost the thread and started again from the brightest.",
        "The workshop smelled of oil and sawdust, and every drawer was labelled in two languages.",
        "She tested the recipe at half scale, wrote the result, and doubled it only once.",
        "The ferry crossed in the fog while the passengers listened for the bell buoy.",
        "The teacher kept a box of failed designs because each one explained a rule.",
        "At the end of the day the ledger balanced, and the shopkeeper walked home slowly.",
        "The small telescope showed four moons, and the observer forgot the cold for a moment.",
        "He sharpened the plane, checked the grain, and took a shaving thin enough to read through.",
        "The orchard was planted in rows so the light could reach every branch.",
        "A note in the margin said simply: check this again with a better instrument.",
        "The river froze, the mill stopped, and the village heard the silence and liked it.",
        "She wrote the summary last, after the evidence, and it was shorter than she expected.",
        "The old map had a coastline that no longer existed, which was itself a kind of record.",
        "Two careful people disagreed, so they designed an experiment that could settle it.",
        "The lamp flickered, the page turned, and the argument in the book became clear.",
        "He carried the sample to the lab in a box lined with cloth and a written chain of custody.",
        "The garden gate opened outward, which the plan had not shown and the carpenter had noticed.",
        "A list of assumptions at the top of the page saved everyone a long afternoon.",
        "The waves counted themselves against the pier while the gulls argued on the rail.",
        "The student rebuilt the model from the equations and found the sign error in an hour.",
        "Every tool in the shed hung in its place, and the place was written on the wall.",
        "The first draft was wrong in an interesting way, so it was kept and labelled.",
        "Winter came early, the woodpile was short, and the family learned to close one room.",
        "The printer set the type backwards, and the apprentice learned to read the mirror.",
        "A small change in the recipe changed the whole loaf, which the baker found delightful.",
        "The watch ran slow, the owner wound it daily, and the watchmaker found a worn jewel.",
        "The surveyor measured from the church tower and wrote the angles in a waterproof book.",
        "In the morning the frost drew ferns on the glass and the kitchen stayed warm.",
        "The code was short, the comments were honest, and the next reader thanked the author.",
        "They tested the bridge with carts of stone before anyone walked across it.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def ledger_summary(state: AppState) -> dict:
    lf = state.inf_full.ledger if state.inf_full is not None else None
    if lf is None:
        return {}
    return {
        "total_params": int(lf.total_params),
        "body_params": int(lf.body_params),
        "active_body_params": int(lf.active_body_params),
        "embed_head_params": int(lf.embed_head_params),
        "weights_fp16_mb": round(float(lf.weights_fp16_mb), 3),
        "weights_q4_mb": round(float(lf.weights_q4_mb), 3),
        "kv_cache_128k_gb": round(float(lf.kv_cache_128k_gb), 4),
        "flops_per_token": int(getattr(lf, "flops_per_token", 0) or 0),
    }


def diagnostics(state: AppState) -> list[dict]:
    if state.inf_full is None:
        return []
    return [
        {"level": d.level, "message": d.message, "node_id": d.node_id}
        for d in state.inf_full.diagnostics
    ]


def error_messages(state: AppState) -> list[str]:
    return [d["message"] for d in diagnostics(state) if d["level"] == "error"]


# ---------------------------------------------------------------------------
# Workflow 1 - blank project
# ---------------------------------------------------------------------------
def wf1_blank(gui: Gui, rec: Recording) -> None:
    st = gui.state
    gui.menu("file.new", menu_tag="menu_file", rec=rec)
    rec.check("new blank model is empty", st.blueprint.graph.nodes == [], f"nodes={st.blueprint.graph.nodes}")
    rec.check("blank has no edges", st.blueprint.graph.edges == [], f"edges={st.blueprint.graph.edges}")
    rec.check("blank has no subgraphs", st.blueprint.subgraphs == {}, f"subgraphs={list(st.blueprint.subgraphs)}")
    rec.check("blank has no L3 graphs", st.blueprint.l3_graphs == {}, f"l3={list(st.blueprint.l3_graphs)}")
    rec.check("L0 Graph Edit mode entered", st.l0_edit_mode is True, f"l0_edit_mode={st.l0_edit_mode}")
    rec.check("view is the node editor", gui.tags["view_kind"]() == "graph", f"view_kind={gui.tags['view_kind']()}")
    rec.check("nav stack at L0", st.nav_stack[-1][0] == "L0", f"nav={st.nav_stack}")
    # The toggle button now offers the way *back* to the overview.
    toggle = gui.find(label="总览视图", parent="graph_tabs_bar", kinds=(BUTTON,))
    rec.check("L0 edit-mode toggle shows '总览视图'", toggle is not None, "graph_tabs_bar labels missing")
    rec.check("ledger exists for the blank model", st.inf_full is not None)
    gui.snap("01_blank", rec)

    labels = gui.find_all_labels("menu_file")
    rec.check("File menu is reachable", any(t("file.save") == lb for lb in labels), f"file menu labels={labels}")
    rec.check(
        "File menu offers Open Project (.loom)",
        any(t("file.open") == lb for lb in labels),
        f"file menu labels={labels}",
    )
    # B5 FIXED: the ticket's '新建空白工程' was unified on the shipped label.
    rec.check(
        "blank-project label is the shipped '新建空白模型'",
        t("file.new") == "新建空白模型" and t("file.new") in labels,
        f"file.new={t('file.new')!r}; file menu labels={labels}",
    )
    rec.note(
        "B5 FIXED: the acceptance ticket's '新建空白工程' label was unified on the shipped "
        "'新建空白模型' (file.new); the Presets entry keeps its '从零新建空白模型' wording."
    )


# ---------------------------------------------------------------------------
# Workflow 2 - L0 nodes
# ---------------------------------------------------------------------------
def wf2_l0_nodes(gui: Gui, rec: Recording) -> None:
    st = gui.state

    # B2 FIXED: the Edit menu can create a minimal, valid block subgraph.
    edit_item = gui.find(label=t("edit.new_block"), parent="menu_edit", kinds=(MENU_ITEM,))
    if edit_item is None:
        raise AssertionError(f"Edit menu has no new-block entry: {gui.find_all_labels('menu_edit')}")
    gui.fire(edit_item, rec=rec, describe="Edit menu -> 新建模块子图")
    gui.frame(2)
    rec.check(
        "Edit menu created a block subgraph",
        set(st.blueprint.subgraphs) == {"block_1"},
        f"subgraphs={list(st.blueprint.subgraphs)}",
    )
    block = st.blueprint.subgraphs["block_1"]
    rec.check(
        "new block has the minimal valid structure",
        [n.type for n in block.nodes] == ["RMSNorm", "Attention", "Add", "RMSNorm", "SwiGLU", "Add"],
        f"types={[n.type for n in block.nodes]}",
    )
    rec.check(
        "new block exposes x -> out ports",
        block.inputs == ["x"] and block.outputs == ["out"],
        f"inputs={block.inputs} outputs={block.outputs}",
    )
    rec.check("new block ships 9 resolving edges", len(block.edges) == 9, f"edges={len(block.edges)}")

    # The L0 toolbar button next to 编图模式 does the same thing.
    bar_btn = gui.find(label=t("edit.new_block"), parent="graph_tabs_bar", kinds=(BUTTON,))
    rec.check("L0 toolbar has a new-block button", bar_btn is not None, gui.find_all_labels("graph_tabs_bar"))
    if bar_btn is not None:
        gui.fire(bar_btn, rec=rec, describe="L0 toolbar -> 新建模块子图")
        gui.frame(2)
    rec.check(
        "toolbar action created a second block",
        set(st.blueprint.subgraphs) == {"block_1", "block_2"},
        f"subgraphs={list(st.blueprint.subgraphs)}",
    )

    for node_type in ("TokenEmbedding", "Repeat", "RMSNorm", "Linear"):
        item = gui.find(label=node_type, parent="add_node_menu", kinds=(MENU_ITEM,))
        if item is None:
            raise AssertionError(
                f"Add Node menu has no {node_type!r}; labels={gui.find_all_labels('add_node_menu')}"
            )
        gui.fire(item, rec=rec, describe=f"Add Node menu -> {node_type}")
        gui.frame(1)
    ids = [n.id for n in st.blueprint.graph.nodes]
    rec.check("four L0 nodes added", len(ids) == 4, f"nodes={ids}")
    emb, rep, norm, lin = ids
    rec.check(
        "node ids match the registry naming",
        ids == ["tokenembedding_1", "repeat_1", "rmsnorm_1", "linear_1"],
        f"ids={ids}",
    )

    rep_node = next(n for n in st.blueprint.graph.nodes if n.id == rep)
    rec.check(
        "adding Repeat auto-created its referenced subgraph",
        str(rep_node.params.get("subgraph", "")) in st.blueprint.subgraphs,
        f"subgraph={rep_node.params.get('subgraph')!r} registered={list(st.blueprint.subgraphs)}",
    )
    auto_sg = st.blueprint.subgraphs[str(rep_node.params.get("subgraph", ""))]
    rec.check(
        "auto-created subgraph is a valid block (not a dangling name)",
        [n.type for n in auto_sg.nodes] == ["RMSNorm", "Attention", "Add", "RMSNorm", "SwiGLU", "Add"],
        f"types={[n.type for n in auto_sg.nodes]}",
    )

    # The Repeat inspector now offers a subgraph chooser listing every block.
    with gui.inspector_selection(rep):
        combo = gui.inspector_widget("subgraph")
        rec.check(
            "Repeat.subgraph is a chooser (not free text)",
            combo is not None and gui.kind(combo) == COMBO,
            f"widget={gui.kind(combo) if combo is not None else None}",
        )
        if combo is not None:
            items = [str(i) for i in (gui.cfg(combo).get("items") or [])]
            rec.check(
                "chooser lists every registered block subgraph",
                set(st.blueprint.subgraphs) <= set(items),
                f"items={items} subgraphs={list(st.blueprint.subgraphs)}",
            )
            gui.fire_widget(combo, "block_1", rec=rec, describe="inspector Repeat.subgraph := block_1")
    gui.frame(1)
    rec.check(
        "Repeat references the block created by the GUI action",
        str(rep_node.params.get("subgraph")) == "block_1",
        f"params={rep_node.params}",
    )

    # Connect the chain with the node-editor's own link callback (a real drag).
    for src, dst in [
        ("in:ids", f"{emb}:ids"),
        (f"{emb}:out", f"{rep}:x"),
        (f"{rep}:out", f"{norm}:x"),
        (f"{norm}:out", f"{lin}:x"),
        (f"{lin}:out", "out:logits"),
    ]:
        gui.link(src, dst, rec=rec)
    targets = {(e.source, e.target) for e in st.blueprint.graph.edges}
    rec.check(
        "chain edges wired through the GUI link callback",
        len(st.blueprint.graph.edges) == 5
        and (f"{lin}:out", "out:logits") in targets,
        f"edges={sorted(targets)}",
    )

    # Configure params through the *real* inspector widgets.
    gui.set_node_param(lin, "out_dim", "$vocab_size", rec=rec)
    rec.check(
        "inspector wrote Linear.out_dim",
        next(n for n in st.blueprint.graph.nodes if n.id == lin).params.get("out_dim") == "$vocab_size",
        f"params={next(n for n in st.blueprint.graph.nodes if n.id == lin).params}",
    )
    post_errors = error_messages(st)
    rec.check(
        "the Repeat binding is no longer an unknown-subgraph error",
        not any("unknown subgraph" in m for m in post_errors),
        f"errors={post_errors}",
    )
    rec.check("the fully wired blank project is error-free", not post_errors, f"errors={post_errors}")
    gui.menu("edit.autolayout", menu_tag="menu_edit", rec=rec)
    gui.snap("02a_l0_chain", rec)

    # Export through the GUI action: blank -> new block -> Repeat -> connect works.
    export_log = gui.export_code(rec=rec)
    rec.check(
        "blank -> new block -> Repeat -> connect exports successfully",
        st.last_dry_run_ok,
        export_log[-600:],
    )
    rec.note(
        "B2 FIXED: a blank project now grows into a transformer through the GUI alone "
        "(Edit menu/toolbar '新建模块子图', Repeat auto-creates a valid block when missing, "
        "the Repeat chooser lists it, and export --dry-run passes)."
    )

    # Delete a node and watch the diagnostics react.
    gui.frame(1)
    with gui.inspector_selection(rep):
        pass
    # deletion through the canvas context menu, which needs the selection seam
    with gui.inspector_selection(rep):
        ctx_item = None
        for item in gui.walk("canvas_context_menu"):
            if gui.kind(item) == MENU_ITEM and "删除选中" in str(gui.cfg(item).get("label") or ""):
                ctx_item = item
                break
        if ctx_item is None:
            raise AssertionError(
                f"canvas context menu has no delete entry: {gui.find_all_labels('canvas_context_menu')}"
            )
        gui.fire(ctx_item, rec=rec, describe="canvas context menu -> 删除选中节点 (Delete)")
    gui.frame(2)
    ids_after = [n.id for n in st.blueprint.graph.nodes]
    rec.check("Repeat deleted", rep not in ids_after, f"nodes={ids_after}")
    after_delete_errors = error_messages(st)
    rec.check(
        "diagnostics react to the deletion",
        any("no connection" in m for m in after_delete_errors),
        f"errors={after_delete_errors}",
    )
    gui.snap("02c_after_delete", rec)
    rec.note(
        "Node deletion went through the canvas context menu item; that menu item's callback reads "
        "get_selected_node_ids(), which this harness injects (no DPG selection setter exists)."
    )


# ---------------------------------------------------------------------------
# Workflow 3 - L1 / L2
# ---------------------------------------------------------------------------
def wf3_l1_l2(gui: Gui, rec: Recording) -> None:
    st = gui.state
    gui.menu("preset.llama", menu_tag="menu_presets", rec=rec)
    rec.check("llama preset loaded", st.blueprint.meta.name.startswith("Llama"), st.blueprint.meta.name)
    gui.ensure_overview(rec=rec)
    rec.check("L0 overview rendered", gui.tags["view_kind"]() == "diagram", gui.tags["view_kind"]())
    gui.snap("03a_L0_overview", rec)

    gui.enter_l1_block(rec=rec)
    rec.check(
        "double-click on layer 1 dives to L1 llama_block",
        st.nav_stack[-1] == ("L1", "llama_block"),
        f"nav={st.nav_stack}",
    )
    rec.check("L1 canvas is a node editor", gui.tags["view_kind"]() == "graph")
    gui.snap("03b_L1_block", rec)

    swiglu_item = gui.find(label="SwiGLU", parent="add_node_menu", kinds=(MENU_ITEM,))
    if swiglu_item is None:
        raise AssertionError(f"L1 Add Node menu missing SwiGLU: {gui.find_all_labels('add_node_menu')}")
    gui.fire(swiglu_item, rec=rec, describe="Add Node menu -> SwiGLU")
    gui.frame(2)
    sg = st.blueprint.subgraphs["llama_block"]
    new_node = next((n for n in sg.nodes if n.type == "SwiGLU" and n.id != "ffn"), None)
    rec.check("SwiGLU added inside the block", new_node is not None, f"nodes={[n.id for n in sg.nodes]}")
    sid = new_node.id

    gui.link("norm2:out", f"{sid}:x", rec=rec)
    edges_before = [(e.source, e.target) for e in sg.edges]
    # B4 FIXED: res2:b is already fed by ffn:out; the link callback must refuse it.
    gui.link(f"{sid}:out", "res2:b", rec=rec)
    edges = [(e.source, e.target) for e in sg.edges]
    rec.check(
        "SwiGLU linked into the block",
        ("norm2:out", f"{sid}:x") in edges,
        f"edges={edges}",
    )
    producers = [s for s, t in edges if t == "res2:b"]
    rec.check(
        "a second producer on one input port is rejected (blueprint unchanged)",
        edges == edges_before and len(producers) == 1,
        f"edges={edges} producers={producers}",
    )
    reject_log = st.last_log
    rec.check(
        "the rejection names the port and the existing producer",
        "res2:b" in reject_log and "ffn:out" in reject_log and "拒绝" in reject_log,
        f"last_log={reject_log!r}",
    )
    rec.check(
        "the rejection is surfaced in the log panel",
        "res2:b" in gui.log_text(),
        f"log panel={gui.log_text()!r}",
    )
    rec.note(
        "B4 FIXED: the GUI link callback now rejects a second incoming edge, names the occupied port "
        "and its existing producer in the log, and old .loom projects with such a duplicate are "
        "flagged by an 'Input port ... has N incoming links' lint error (see the new pytest)."
    )
    # The accepted export still contains the original (ffn) producer.
    model_py = Path.home() / "weasellm_exports" / "full_model" / "model.py"
    gui.export_code(rec=rec)
    exported = model_py.read_text(encoding="utf-8") if model_py.exists() else ""
    rec.check(
        "codegen still uses the surviving producer",
        st.last_dry_run_ok and "v_ffn_out" in exported,
        f"last_dry_run_ok={st.last_dry_run_ok}",
    )

    gui.menu("edit.autolayout", menu_tag="menu_edit", rec=rec)
    gui.snap("03c_L1_swiglu", rec)

    params_before = st.inf_full.ledger.total_params
    # B6 FIXED: n_heads / n_kv_heads are int widgets, not free text.
    with gui.inspector_selection("attn"):
        heads_widget = gui.inspector_widget("n_heads")
        kv_widget = gui.inspector_widget("n_kv_heads")
        rec.check(
            "inspector renders n_heads / n_kv_heads as mvInputInt",
            heads_widget is not None
            and kv_widget is not None
            and gui.kind(heads_widget) == INPUT_INT
            and gui.kind(kv_widget) == INPUT_INT,
            f"kinds={gui.kind(heads_widget) if heads_widget is not None else None} / "
            f"{gui.kind(kv_widget) if kv_widget is not None else None}",
        )
        if heads_widget is not None:
            cfg = gui.cfg(heads_widget)
            rec.check(
                "head widgets clamp their range",
                float(cfg.get("min_value", 0)) >= 1 and float(cfg.get("max_value", 0)) >= 1,
                f"n_heads min={cfg.get('min_value')} max={cfg.get('max_value')}",
            )
    gui.set_node_param("attn", "n_heads", 8, rec=rec)
    gui.set_node_param("attn", "n_kv_heads", 4, rec=rec)
    attn = next(n for n in sg.nodes if n.id == "attn")
    rec.check(
        "inspector stored the new head counts as ints",
        attn.params.get("n_heads") == 8 and attn.params.get("n_kv_heads") == 4,
        f"params={attn.params}",
    )
    params_after = st.inf_full.ledger.total_params
    rec.check(
        "ledger params changed with the Attention config",
        params_after != params_before,
        f"{params_before:,} -> {params_after:,}",
    )
    rec.check("no new error diagnostics", not error_messages(st), f"errors={error_messages(st)}")
    gui.snap("03d_attention_params", rec)

    # L2 view (module internals) of Attention, through the node's own button.
    attn_node_tag = canvas_module._LIVE_NODE_TAGS["attn"][0]
    dive_btn = gui.find(label="查看内部 →", parent=attn_node_tag, kinds=(BUTTON,))
    if dive_btn is None:
        raise AssertionError(f"Attention node has no '查看内部 →' button: {gui.find_all_labels(attn_node_tag)}")
    gui.fire(dive_btn, rec=rec, describe="Attention node button '查看内部 →' (L1 -> L2)")
    gui.frame(3)
    rec.check("L2 attention view entered", st.nav_stack[-1] == ("L2", "attn"), f"nav={st.nav_stack}")
    rec.check("L2 view is the module drawlist", gui.tags["view_kind"]() == "module", gui.tags["view_kind"]())
    l2_texts = gui.text_items("canvas_container")
    rec.check(
        "L2 attention panel shows the head counts read-only",
        any("n_heads = 8" in txt and "n_kv_heads = 4" in txt for txt in l2_texts),
        f"L2 texts={l2_texts[-6:]}",
    )
    rec.note("B6 FIXED: head counts are int widgets at L1 and visible read-only at L2.")
    gui.snap("03e_L2_attention", rec)


# ---------------------------------------------------------------------------
# Workflow 4 - L3 materialisation
# ---------------------------------------------------------------------------
def wf4_l3(gui: Gui, rec: Recording) -> None:
    st = gui.state

    # ---------------------------------------------------------------
    # 4a. Consistency probe: node-level head override + L3 convert (B8).
    #     The GlobalConfig is shrunk through the real inspector widgets so the
    #     exported model can be run for a real forward pass, not just --dry-run.
    # ---------------------------------------------------------------
    gui.menu("preset.llama", menu_tag="menu_presets", rec=rec)
    gui.ensure_overview(rec=rec)
    gui.enter_l1_block(rec=rec)
    gui.set_global_config("d_model", 256, rec=rec)
    gui.set_global_config("n_heads", 8, rec=rec)
    gui.set_global_config("n_kv_heads", 4, rec=rec)
    gui.set_global_config("n_layers", 2, rec=rec)
    # A node-level override that does NOT match GlobalConfig (8/4): 4 heads / 1 KV.
    gui.set_node_param("attn", "n_heads", 4, rec=rec)
    gui.set_node_param("attn", "n_kv_heads", 1, rec=rec)
    gui.goto_l3_attn_from_l1(rec=rec)
    convert = gui.find(label="转换为可编辑子图", parent="graph_tabs_bar", kinds=(BUTTON,))
    if convert is None:
        raise AssertionError(f"no convert button at L3: {gui.find_all_labels('graph_tabs_bar')}")
    rec.check(
        "head-override L3 conversion is offered (not silently disabled)",
        bool(gui.cfg(convert).get("enabled")),
        str(gui.cfg(convert)),
    )
    gui.fire(convert, rec=rec, describe="press '转换为可编辑子图' (Convert to Editable)")
    gui.frame(3)
    probe_log = gui.export_code(rec=rec)
    probe_key = st.nav_stack[-1][1]
    probe_graph = st.blueprint.l3_graphs.get(probe_key)
    k_out = next((n.params.get("out_dim") for n in (probe_graph.nodes if probe_graph else [])
                  if n.id == "k_proj"), None)
    v_out = next((n.params.get("out_dim") for n in (probe_graph.nodes if probe_graph else [])
                  if n.id == "v_proj"), None)
    sdpa_params = next((n.params for n in (probe_graph.nodes if probe_graph else [])
                        if n.id == "sdpa"), None) or {}
    rec.check(
        "head-override L3 export verifies (no reshape crash)",
        st.last_dry_run_ok is True and "invalid for input of size" not in probe_log,
        f"last_dry_run_ok={st.last_dry_run_ok}; log={probe_log[-400:]!r}",
    )
    rec.check(
        "K/V projections use literal widths that match SDPA_Core",
        k_out == 64 and v_out == 64,
        f"global n_heads=8/kv=4/d=256; node n_heads=4/kv=1; k_proj={k_out!r} v_proj={v_out!r}",
    )
    rec.check(
        "SDPA_Core inherits the node head counts",
        int(sdpa_params.get("n_heads", 0)) == 4
        and int(sdpa_params.get("n_kv_heads", 0)) == 1
        and int(sdpa_params.get("dim", 0)) == 256,
        f"sdpa={sdpa_params}",
    )
    # Prove the exported model really runs forward (the old one raised at reshape).
    exports = Path.home() / "weasellm_exports"
    forward_code = (
        "import torch\n"
        "from model import WeaselLMModel\n"
        "m = WeaselLMModel().eval()\n"
        "x = torch.randint(0, 16, (2, 8))\n"
        "with torch.no_grad():\n"
        "    out = m(x)\n"
        "logits = out[0] if isinstance(out, tuple) else out\n"
        "print('FORWARD OK', tuple(logits.shape))\n"
    )
    fwd = subprocess.run(
        [sys.executable, "-c", forward_code],
        cwd=str(exports / "full_model"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    fwd_out = (fwd.stdout or "") + (fwd.stderr or "")
    rec.check(
        "exported head-override model runs a real forward pass",
        fwd.returncode == 0 and "FORWARD OK" in fwd_out,
        f"rc={fwd.returncode} out={fwd_out[-500:]!r}",
    )
    rec.note(
        "B8 FIXED: _derive_attention_graph emits literal dim/kv_dim widths whenever the node-level "
        "head counts differ from GlobalConfig (or dim is literal); unsatisfiable overrides are refused "
        "with a clear log. The converted model exports and runs forward() without a reshape error."
    )
    gui.snap("04a_l3_head_override_fixed", rec)

    # ---------------------------------------------------------------
    # 4b. Clean, fully GUI-driven materialisation run.
    # ---------------------------------------------------------------
    gui.goto_l3_attn(rec=rec)
    rec.check("L3 view entered", st.nav_stack[-1][0] == "L3", f"nav={st.nav_stack}")
    key = st.nav_stack[-1][1]
    rec.check("L3 key is scoped", key == "llama_block.attn", f"key={key!r}")
    rec.check(
        "derived L3 view is read-only",
        st.l3_state_for_key(key) == "derived",
        f"l3_state={st.l3_state_for_key(key)}",
    )
    rec.check("browsing L3 wrote nothing", st.blueprint.l3_graphs == {}, f"l3_graphs={list(st.blueprint.l3_graphs)}")
    rec.check("L3 canvas renders the derived graph", gui.tags["view_kind"]() == "graph")
    derived_ids = [n.id for n in st.active_l3_graph().nodes]
    rec.check(
        "derived graph has the Attention decomposition",
        derived_ids == ["q_proj", "k_proj", "v_proj", "sdpa", "o_proj"],
        f"ids={derived_ids}",
    )
    gui.snap("04b_L3_derived", rec)

    convert = gui.find(label="转换为可编辑子图", parent="graph_tabs_bar", kinds=(BUTTON,))
    if convert is None:
        raise AssertionError(f"no convert button at L3: {gui.find_all_labels('graph_tabs_bar')}")
    rec.check("convert button is enabled", bool(gui.cfg(convert).get("enabled")), str(gui.cfg(convert)))
    gui.fire(convert, rec=rec, describe="press '转换为可编辑子图' (Convert to Editable)")
    gui.frame(3)
    rec.check("L3 graph is custom after conversion", st.l3_state_for_key(key) == "custom", st.l3_state_for_key(key))
    rec.check(
        "exactly one scoped L3 key was created",
        set(st.blueprint.l3_graphs) == {"llama_block.attn"},
        f"keys={sorted(st.blueprint.l3_graphs)}",
    )
    gui.snap("04c_L3_custom", rec)

    # Verified code change around a param edit, both exports through the GUI action.
    model_py = Path.home() / "weasellm_exports" / "full_model" / "model.py"
    gui.export_code(rec=rec)
    code_before = model_py.read_text(encoding="utf-8") if model_py.exists() else ""
    rec.check("baseline export produced model.py", bool(code_before), "model.py missing")

    gui.set_node_param("sdpa", "attn_softcap", 12.5, rec=rec)
    sdpa = next(n for n in st.blueprint.l3_graphs[key].nodes if n.id == "sdpa")
    rec.check("L3 node param stored", float(sdpa.params["attn_softcap"]) == 12.5, str(sdpa.params))
    code_log = gui.export_code(rec=rec)
    code_after = model_py.read_text(encoding="utf-8") if model_py.exists() else ""
    rec.check("export after the L3 edit succeeded", st.last_dry_run_ok, code_log[-500:])
    rec.check("emitted model code changed", code_after != code_before, "model.py identical")
    rec.check(
        "emitted code carries the edited L3 param",
        "attn_softcap=12.5" in code_after,
        "; ".join(line for line in code_after.splitlines() if "SDPA_Core(" in line)[:400],
    )
    rec.check(
        "materialised L3 graph took over codegen (no Attention module for attn)",
        "self.attn = Attention(" not in code_after and "self.q_proj" in code_after,
        "Attention module still emitted",
    )
    gui.snap("04d_L3_param_edit", rec)


# ---------------------------------------------------------------------------
# Workflow 5 - selective weight sharing
# ---------------------------------------------------------------------------
def wf5_weight_binding(gui: Gui, rec: Recording) -> None:
    st = gui.state
    gui.menu("preset.selectively_tied", menu_tag="menu_presets", rec=rec)
    rec.check("selectively_tied loaded", st.blueprint.meta.name == "Selectively Tied", st.blueprint.meta.name)
    gui.ensure_overview(rec=rec)
    gui.enter_l1_block(rec=rec)
    rec.check("inside llama_block", st.nav_stack[-1] == ("L1", "llama_block"), f"nav={st.nav_stack}")
    gui.snap("05a_selective_tied", rec)

    plan = resolve_weight_bindings(st.blueprint)
    ffn_mode = plan.get("llama_block", "ffn").mode
    attn_mode = plan.get("llama_block", "attn").mode
    rec.check("preset ships FFN shared", ffn_mode == "repeat_shared", f"ffn={ffn_mode}")
    rec.check("preset ships Attention unique", attn_mode == "unique", f"attn={attn_mode}")
    shared_params = st.inf_full.ledger.total_params

    gui.set_weight_binding("ffn", "unique", rec=rec)
    plan = resolve_weight_bindings(st.blueprint)
    unique_params = st.inf_full.ledger.total_params
    rec.check("GUI combo made the FFN unique", plan.get("llama_block", "ffn").mode == "unique", plan.get("llama_block", "ffn").mode)
    rec.check("Attention stayed unique", plan.get("llama_block", "attn").mode == "unique", plan.get("llama_block", "attn").mode)
    rec.check(
        "ledger de-duplicated params changed",
        unique_params > shared_params,
        f"shared={shared_params:,} unique={unique_params:,}",
    )

    gui.set_weight_binding("ffn", "repeat_shared", rec=rec)
    plan = resolve_weight_bindings(st.blueprint)
    rec.check("GUI combo restored FFN sharing", plan.get("llama_block", "ffn").mode == "repeat_shared", plan.get("llama_block", "ffn").mode)
    rec.check(
        "ledger returned to the shared param count",
        st.inf_full.ledger.total_params == shared_params,
        f"{st.inf_full.ledger.total_params:,} != {shared_params:,}",
    )

    pin = None
    for item in gui.walk("ledger_container"):
        if gui.kind(item) == BUTTON and ("基准" in str(gui.cfg(item).get("label") or "")
                                         or "baseline" in str(gui.cfg(item).get("label") or "").lower()):
            pin = item
            break
    if pin is None:
        raise AssertionError(f"ledger has no 锁定基准 button: {gui.find_all_labels('ledger_container')}")
    gui.fire(pin, rec=rec, describe="press '锁定基准' (Pin baseline)")
    gui.frame(2)
    rec.check(
        "baseline pinned to the current architecture",
        st.baseline_params == st.inf_full.ledger.total_params,
        f"baseline={st.baseline_params:,} ledger={st.inf_full.ledger.total_params:,}",
    )
    gui.snap("05b_weight_binding_pinned", rec)


# ---------------------------------------------------------------------------
# Workflow 6 - PHOTON + FFN-only MoD
# ---------------------------------------------------------------------------
def wf6_mod(gui: Gui, rec: Recording) -> None:
    st = gui.state
    gui.menu("preset.photon_mod_loop", menu_tag="menu_presets", rec=rec)
    rec.check(
        "photon_mod_loop loaded",
        st.blueprint.meta.name == "PHOTON MoD (selective FFN sharing)",
        st.blueprint.meta.name,
    )
    enc = next(n for n in st.blueprint.graph.nodes if n.id == "enc1")
    rec.check("preset ships mod_capacity 0.5", float(enc.params.get("mod_capacity", 1.0)) == 0.5, str(enc.params))
    rec.check("preset ships ffn_only scope", str(enc.params.get("mod_scope")) == "ffn_only", str(enc.params))

    gui.ensure_l0_edit(rec=rec)
    rec.check("L0 graph edit mode on", st.l0_edit_mode is True and gui.tags["view_kind"]() == "graph")
    gui.snap("06a_photon_l0_edit", rec)

    gui.set_node_param("enc1", "mod_capacity", 0.25, rec=rec)
    enc = next(n for n in st.blueprint.graph.nodes if n.id == "enc1")
    rec.check("inspector wrote mod_capacity", abs(float(enc.params["mod_capacity"]) - 0.25) < 1e-9, str(enc.params))
    texts = gui.ledger_texts()
    mod_line = next((ln for ln in texts if "TARGET RATE" in ln), "")
    rec.check(
        "ledger MoD TARGET reflects the new capacity",
        "TARGET RATE = 25%" in mod_line,
        f"ledger line={mod_line!r}; ledger texts={texts[-6:]}",
    )
    rec.check(
        "ledger still reports ACTUAL as unmeasured",
        "ACTUAL RATE = N/A" in mod_line or "N/A" in mod_line,
        mod_line,
    )
    gui.snap("06b_mod_capacity", rec)

    log = gui.export_code(rec=rec)
    rec.check("MoD export verified", st.last_dry_run_ok, log[-500:])
    code = (Path.home() / "weasellm_exports" / "full_model" / "model.py").read_text(encoding="utf-8")
    rec.check("emitted code contains the MoD wrapper", "MoDWrapper(" in code, "MoDWrapper( absent")
    mod_lines = [
        ln.strip() for ln in code.splitlines()
        if "MoDWrapper(" in ln and not ln.strip().startswith("class ")
    ]
    rec.check(
        "MoD wrapper carries the configured capacity",
        any("0.25" in ln for ln in mod_lines),
        f"MoDWrapper lines={mod_lines}",
    )
    rec.check(
        "MoD wrapper names the causal routing mode (never legacy)",
        mod_lines
        and all("routing_mode='causal_threshold'" in ln for ln in mod_lines)
        and not any("routing_mode='legacy'" in ln for ln in mod_lines),
        f"MoDWrapper lines={mod_lines}",
    )
    gui.snap("06c_mod_export", rec)


# ---------------------------------------------------------------------------
# Workflow 7 - undo / redo / save / reload
# ---------------------------------------------------------------------------
def wf7_undo_save_reload(gui: Gui, rec: Recording) -> None:
    st = gui.state
    gui.ensure_l0_edit(rec=rec)
    base_hash = blueprint_hash(st.blueprint)
    base_params = st.inf_full.ledger.total_params
    before_ids = {n.id for n in st.blueprint.graph.nodes}

    # Edit A: a schedule knob through the inspector.
    gui.set_node_param("enc1", "mod_capacity", 0.375, rec=rec)
    # Edit B: add a node (the linter must complain about it) ...
    add_item = gui.find(label="RMSNorm", parent="add_node_menu", kinds=(MENU_ITEM,))
    if add_item is None:
        raise AssertionError("L0 edit mode Add Node menu missing RMSNorm")
    gui.fire(add_item, rec=rec, describe="Add Node menu -> RMSNorm (transient, deleted below)")
    gui.frame(2)
    added = [n.id for n in st.blueprint.graph.nodes if n.id not in before_ids]
    rec.check("RMSNorm added for the undo test", len(added) == 1, f"added={added}")
    rec.check(
        "dangling node is diagnosed",
        any("no connection" in m for m in error_messages(st)),
        f"errors={error_messages(st)}",
    )
    # ... Edit C: delete it again through the context menu.
    with gui.inspector_selection(added[0]):
        ctx_item = None
        for item in gui.walk("canvas_context_menu"):
            if gui.kind(item) == MENU_ITEM and "删除选中" in str(gui.cfg(item).get("label") or ""):
                ctx_item = item
                break
        if ctx_item is None:
            raise AssertionError("canvas context menu has no delete entry")
        gui.fire(ctx_item, rec=rec, describe="canvas context menu -> 删除选中节点 (Delete)")
    gui.frame(2)
    rec.check("added node removed again", added[0] not in [n.id for n in st.blueprint.graph.nodes])
    rec.check("graph is valid after the add/delete pair", not error_messages(st), f"errors={error_messages(st)}")
    # Edit D: a numeric param on the final norm.
    gui.set_node_param("final_norm", "eps", 0.0001, rec=rec)
    after_hash = blueprint_hash(st.blueprint)
    rec.check("edits changed the project", after_hash != base_hash, "hash unchanged")
    gui.snap("07a_edited", rec)

    undo = gui.find(label=t("edit.undo"), parent="menu_edit", kinds=(MENU_ITEM,))
    redo = gui.find(label=t("edit.redo"), parent="menu_edit", kinds=(MENU_ITEM,))
    if undo is None or redo is None:
        raise AssertionError(f"undo/redo menu items missing: {gui.find_all_labels('menu_edit')}")
    undone = 0
    for _ in range(16):
        if blueprint_hash(st.blueprint) == base_hash:
            break
        gui.fire(undo, rec=rec if undone == 0 else None, describe="Edit menu -> 撤销 (Undo)")
        undone += 1
        gui.frame(1)
    rec.check(
        "undo returned to the pre-edit project",
        blueprint_hash(st.blueprint) == base_hash,
        f"{undone} undos, hash={blueprint_hash(st.blueprint)[:12]} vs {base_hash[:12]}",
    )
    rec.check("undo count matches the four edits", undone == 4, f"undone={undone}")
    redone = 0
    for _ in range(16):
        if blueprint_hash(st.blueprint) == after_hash:
            break
        gui.fire(redo, rec=rec if redone == 0 else None, describe="Edit menu -> 重做 (Redo)")
        redone += 1
        gui.frame(1)
    rec.check(
        "redo restored every edit",
        blueprint_hash(st.blueprint) == after_hash,
        f"{redone} redos",
    )
    rec.check("redo count matches", redone == 4, f"redone={redone}")
    gui.snap("07b_redone", rec)

    saved_hash = blueprint_hash(st.blueprint)
    saved_params = st.inf_full.ledger.total_params
    save_item = gui.find(label=t("file.save"), parent="menu_file", kinds=(MENU_ITEM,))
    if save_item is None:
        raise AssertionError(f"Save menu item missing: {gui.find_all_labels('menu_file')}")
    # The first Save opens the shared in-app file browser; drive the same widget the
    # user does: navigate to a scratch folder, name the project and press accept.
    gui.fire(save_item, rec=rec, describe="File menu -> 保存工程 (.loom)")
    dialog = gui.tags["file_browser"]()
    rec.check(
        "first save opens the in-app file browser",
        dialog is not None and dialog.is_open and dialog.mode == "save" and st.project_path is None,
        f"dialog={dialog is not None and dialog.is_open} project_path={st.project_path}",
    )
    import tempfile as _tempfile
    _save_dir = Path(_tempfile.mkdtemp(prefix="weasellm_dogfood_save_"))
    dialog.navigate(_save_dir)
    dpg.set_value(dialog.tags["name"], "dogfood_project")
    dialog.accept()
    gui.frame(1)
    gui.frame(1)
    loom = st.project_path
    rec.check("project file written", loom is not None and Path(loom).exists(), f"project_path={loom}")
    rec.check("saved file is a .loom", loom is not None and Path(loom).suffix == ".loom", str(loom))
    package_dir = Path(loom).parent if loom is not None else None
    rec.check(
        "the first save wrote a project package folder",
        package_dir is not None
        and package_dir.name == Path(loom).stem
        and (package_dir / "full_model" / "model.py").is_file()
        and (package_dir / "wind_tunnel" / "bench.py").is_file(),
        f"package={package_dir}",
    )
    rec.check(
        "the package folder became the export target",
        package_dir is not None and st.export_dir == package_dir,
        f"export_dir={st.export_dir} package={package_dir}",
    )
    rec.check("project is clean after save", st.dirty is False, f"dirty={st.dirty}")
    rec.check("the browser closed after save", not dialog.is_open, f"is_open={dialog.is_open}")
    rec.note(
        "Save uses the shared FileBrowserDialog: navigate -> name -> accept() wrote the "
        f"project package {loom} (the .loom beside full_model/ and wind_tunnel/); "
        "no direct save_to_path shortcut."
    )

    # Tear the studio down and rebuild it from scratch.
    gui.teardown()
    gui.build("WeaselLM - GUI Dogfood (rebuilt)")
    st = gui.state
    rec.check("rebuilt studio starts from the default preset", st.blueprint.meta.name.startswith("Llama"))
    # File -> Open (Ctrl+O) exists (B1 fixed) and uses the same browser.
    open_item = gui.find(label=t("file.open"), parent="menu_file", kinds=(MENU_ITEM,))
    rec.check("File menu offers Open Project", open_item is not None, gui.find_all_labels("menu_file"))
    gui.fire(open_item, rec=rec, describe="File menu -> 打开工程 (.loom)")
    open_dialog = gui.tags["file_browser"]()
    rec.check(
        "Open uses the same in-app file browser",
        open_dialog is not None and open_dialog.is_open and open_dialog.mode == "open",
        f"dialog={open_dialog is not None and open_dialog.is_open}",
    )
    open_dialog.navigate(Path(loom).parent)
    dpg.set_value(open_dialog.tags["name"], Path(loom).name)
    open_dialog.accept()
    gui.frame(3)
    rec.check(
        "restored blueprint_hash equals the saved one",
        blueprint_hash(st.blueprint) == saved_hash,
        f"{blueprint_hash(st.blueprint)[:16]} vs {saved_hash[:16]}",
    )
    rec.check(
        "restored ledger matches the saved ledger",
        st.inf_full.ledger.total_params == saved_params,
        f"{st.inf_full.ledger.total_params:,} vs {saved_params:,}",
    )
    rec.check(
        "restored project is the saved architecture",
        st.blueprint.meta.name == "PHOTON MoD (selective FFN sharing)",
        st.blueprint.meta.name,
    )
    gui.snap("07c_reloaded", rec)


# ---------------------------------------------------------------------------
# Workflow 8 - static analysis, wind tunnel, export
# ---------------------------------------------------------------------------
def wf8_analysis_windtunnel_export(gui: Gui, rec: Recording, corpus: Path) -> dict:
    st = gui.state
    expected = diagnostics(st)
    gui.tags["refresh_all"]()
    rec.act("Callback", "tags['refresh_all']() -> render_ledger_panel (static analysis / lint)")
    gui.frame(2)
    texts = gui.ledger_texts()
    diag_lines = [ln for ln in texts if ln.strip().startswith(("[ERROR]", "[WARN]"))]
    rec.check(
        "static analysis results are rendered in the ledger",
        len(diag_lines) == len(expected),
        f"rendered={len(diag_lines)} diagnostics={len(expected)}; texts={texts[-5:]}",
    )
    rec.check(
        "no error-level diagnostics on the exported architecture",
        not any(d["level"] == "error" for d in expected),
        f"errors={[d for d in expected if d['level']=='error']}",
    )
    rec.note(
        "There is no dedicated 'run static analysis' button: diagnostics are recomputed and rendered by "
        "the shared refresh path (tags['refresh_all'] -> render_ledger_panel)."
    )
    gui.snap("08a_static_analysis", rec)

    # Wind-tunnel settings through their own widgets.
    synthetic = gui.find(label="Synthetic (Smoke Test)", parent="wt_settings_header", kinds=(CHECKBOX,))
    dataset_file = gui.find(label="Dataset File", parent="wt_settings_header", kinds=(INPUT_TEXT,))
    max_tokens = gui.find(label="Max Tokens", parent="wt_settings_header", kinds=(INPUT_INT,))
    seq_len = gui.find(label="Seq Len", parent="wt_settings_header", kinds=(INPUT_INT,))
    seeds = gui.find(label="Seeds", parent="wt_settings_header", kinds=(INPUT_TEXT,))
    if None in (synthetic, dataset_file, max_tokens, seq_len, seeds):
        raise AssertionError(
            f"wind-tunnel settings widgets missing: {gui.find_all_labels('wt_settings_header')}"
        )
    gui.fire_widget(synthetic, False, rec=rec, describe="uncheck 'Synthetic (Smoke Test)'")
    gui.fire_widget(dataset_file, str(corpus), rec=rec, describe="Dataset File := local corpus")
    gui.fire_widget(max_tokens, 256, rec=rec, describe="Max Tokens := 256")
    gui.fire_widget(seq_len, 64, rec=rec, describe="Seq Len := 64")
    gui.fire_widget(seeds, "42", rec=rec, describe="Seeds := '42'")
    rec.check(
        "wind-tunnel settings applied to the app state",
        st.wt_synthetic is False and st.wt_max_tokens == 256 and st.wt_seq_len == 64,
        f"synthetic={st.wt_synthetic} max_tokens={st.wt_max_tokens} seq_len={st.wt_seq_len}",
    )

    gui.start_wind_tunnel(rec=rec)
    rec.check("wind tunnel subprocess started", st.bench_proc is not None or st.proxy_steps != [],
              f"bench_proc={st.bench_proc}")
    finished = gui.wait_wind_tunnel(420.0)
    rec.check("wind tunnel finished", finished, f"log={gui.log_text()[-500:]!r}")
    rec.check("wind tunnel produced loss points", len(st.proxy_steps) > 0, f"proxy_steps={len(st.proxy_steps)}")
    log_path = Path(st.bench_log_path) if st.bench_log_path else None
    rec.check("wind-tunnel log exists", log_path is not None and log_path.exists(), str(log_path))
    records = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rec.check("metrics were emitted", bool(records), "empty log")
    run_output = gui.log_text() + "\n" + str(st.last_log)
    lower = run_output.lower()
    rec.check(
        "val_ppl produced for both models",
        ("val_ppl" in lower or "val ppl" in lower)
        and "Proxy" in run_output
        and "LlamaBaseline" in run_output
        and any("loss" in r for r in records),
        f"run output tail={run_output[-500:]!r}; record keys={sorted(records[-1])}",
    )
    step_records = [r for r in records if r.get("event") != "summary"]
    rec.check(
        "per-step JSONL carries the training loss",
        len(step_records) >= 2 and all("loss" in r for r in step_records),
        f"records={len(records)} step_records={len(step_records)} "
        f"keys={sorted(step_records[0]) if step_records else []}",
    )
    val_records = [r for r in records if "val_loss" in r and "val_ppl" in r]
    rec.check(
        "JSONL carries measured validation metrics (one final record per run)",
        len(val_records) >= 2 and all(float(r["val_ppl"]) > 0 for r in val_records),
        f"val_records={len(val_records)} keys={sorted(records[-1]) if records else []}",
    )
    rec.note(
        "B7 FIXED: train_one_run appends a final JSONL record with the measured val_loss/val_ppl; "
        "no val fields are written when the run had no validation batch (covered by pytest)."
    )
    rec.check(
        "wind tunnel reported a measured MoD activation rate",
        "mod_active_rate=0." in run_output,
        f"run output tail={run_output[-260:]!r}",
    )
    measured_rate = st.mod_actual_rate
    rec.check(
        "state.mod_actual_rate captured the measured rate",
        measured_rate is not None and 0.0 <= float(measured_rate) <= 1.0,
        f"state.mod_actual_rate={measured_rate!r}",
    )
    measured_pct = int(round(float(measured_rate) * 100)) if measured_rate is not None else None
    rec.check(
        "wind tunnel printed per-layer MoD activation rates",
        "mod_layer_rates=" in run_output,
        f"run output tail={run_output[-400:]!r}",
    )
    rec.check(
        "state captured per-layer MoD rates (target capacity is not the compute ratio)",
        len(st.mod_layer_rates) >= 1
        and all(0.0 <= float(rate) <= 1.0 for rate in st.mod_layer_rates),
        f"state.mod_layer_rates={st.mod_layer_rates!r}",
    )
    last_run = Path(st.bench_log_path).parent / "last_run.json" if st.bench_log_path else None
    rec.check(
        "last_run.json persists the per-layer Mixture-of-Depths activation",
        last_run is not None
        and last_run.is_file()
        and bool(json.loads(last_run.read_text(encoding="utf-8")).get("mod_activation", {}).get("per_layer")),
        f"last_run={last_run}",
    )
    ledger_texts = gui.ledger_texts()
    rec.check(
        "ledger ACTUAL cell shows the measured rate",
        measured_pct is not None and any(f"ACTUAL RATE = {measured_pct}%" in txt for txt in ledger_texts),
        f"expected ACTUAL RATE = {measured_pct}%; ledger tail={ledger_texts[-4:]}",
    )
    rec.check(
        "ledger no longer reports ACTUAL as N/A",
        not any("ACTUAL RATE = N/A" in txt for txt in ledger_texts),
        f"ledger tail={ledger_texts[-4:]}",
    )
    rec.check(
        "ledger lists per-layer MoD activation (target vs measured)",
        any(("MoD per-layer activation" in txt) or ("MoD 逐层激活" in txt) for txt in ledger_texts),
        f"ledger tail={ledger_texts[-8:]}",
    )
    rec.check(
        "ledger states that target capacity is not the compute ratio",
        any(("target capacity is NOT the compute ratio" in txt) or ("目标容量不等于实际计算比例" in txt) for txt in ledger_texts),
        f"ledger tail={ledger_texts[-8:]}",
    )
    rec.note(
        "B9 FIXED: poll_wind_tunnel parses mod_active_rate=<float> into state.mod_actual_rate (and the "
        "finish path repaints the ledger); a run without MoD keeps ACTUAL = N/A."
    )
    rec.check(
        "non-synthetic run really used the local corpus",
        "[SMOKE TEST ONLY]" not in gui.log_text(),
        f"log={gui.log_text()[-300:]!r}",
    )
    dpg.set_value("log_text", st.last_log)
    gui.frame(2)
    gui.snap("08b_wind_tunnel", rec)

    export_log = gui.export_code(rec=rec)
    rec.check("export action verified the model", st.last_dry_run_ok, export_log[-600:])
    # Export Code / the Wind Tunnel write into state.export_dir when it is set; a
    # project package opened in workflow 7 points it at the package folder.
    exports = Path(st.export_dir) if st.export_dir is not None else Path.home() / "weasellm_exports"
    rec.check(
        "export target is the saved project package",
        st.export_dir is not None and Path(st.export_dir) == Path(st.project_path).parent,
        f"export_dir={st.export_dir} project_path={st.project_path}",
    )
    rec.check(
        "the package folder holds the .loom next to the export bundle",
        (exports / Path(st.project_path).name).is_file(),
        f"{exports / Path(st.project_path).name} missing",
    )
    for rel in ("full_model/model.py", "full_model/config.json", "wind_tunnel/bench.py",
                "wind_tunnel/model_proxy.py", "wind_tunnel/baseline_spec.json",
                "architecture.json"):
        rec.check(f"bundle contains {rel}", (exports / rel).exists(), f"{exports / rel} missing")
    bench = subprocess.run(
        [sys.executable, "bench.py", "--dry-run"],
        cwd=str(exports / "wind_tunnel"), capture_output=True, text=True, timeout=300,
    )
    rec.check(
        "exported bench.py --dry-run passes",
        bench.returncode == 0
        and ("DRY-RUN OK" in (bench.stdout + bench.stderr) or "--dry-run OK" in (bench.stdout + bench.stderr)),
        f"rc={bench.returncode} out={(bench.stdout + bench.stderr)[-600:]!r}",
    )
    gui.snap("08c_export", rec)
    return {"export_dir": exports, "bench_dry_run": (bench.stdout or bench.stderr).strip()}


# ---------------------------------------------------------------------------
# Cross-worker artifacts
# ---------------------------------------------------------------------------
def publish_artifacts(gui: Gui, rec: Recording, target: Path, bench_result: dict,
                      action_log: list[dict], preset_label: str = "photon_mod_loop",
                      created_by: str = "Worker E - scripts/gui_dogfood.py (GUI dogfood acceptance)",
                      usage: str = "") -> dict:
    st = gui.state
    exports = Path(bench_result["export_dir"])
    bundle = target / "bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(exports, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    save_item = gui.find(label=t("file.save"), parent="menu_file", kinds=(MENU_ITEM,))
    if save_item is None:
        raise AssertionError("Save menu item missing while publishing artifacts")
    gui.fire(save_item, rec=rec, describe="File menu -> 保存工程 (.loom) (final)")
    gui.frame(1)
    loom_src = Path(st.project_path)
    loom_dst = bundle / "model.loom"
    shutil.copyfile(loom_src, loom_dst)

    files = {}
    for path in sorted(p for p in bundle.rglob("*") if p.is_file()):
        if path == loom_dst:
            continue
        files[str(path.relative_to(bundle)).replace("\\", "/")] = sha256_file(path)
    files["model.loom"] = sha256_file(loom_dst)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": created_by,
        "git_sha": git_sha(),
        "bundle_path": str(bundle),
        "usage": usage,
        "architecture": {
            "preset_loaded_via_gui": preset_label,
            "meta_name": st.blueprint.meta.name,
            "meta_description": st.blueprint.meta.description,
            "schema_version": st.blueprint.schema_version,
            "root_nodes": [{"id": n.id, "type": n.type} for n in st.blueprint.graph.nodes],
            "subgraphs": sorted(st.blueprint.subgraphs),
            "l3_graphs": sorted(st.blueprint.l3_graphs),
            "global_config": st.blueprint.global_config.model_dump(mode="json"),
        },
        "ledger": ledger_summary(st),
        "diagnostics": diagnostics(st),
        "model_loom_sha256": files["model.loom"],
        "blueprint_hash": blueprint_hash(st.blueprint),
        "loom_source_path": str(loom_src),
        "files": files,
        "gui_action_sequence": action_log,
        "verification": {
            "export_dry_run_ok": bool(st.last_dry_run_ok),
            "bench_py_dry_run": bench_result.get("bench_dry_run", ""),
            "wind_tunnel_log": str(st.bench_log_path),
            "wind_tunnel_steps": len(st.proxy_steps),
        },
    }
    (bundle / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # MANIFEST hashes were computed before it existed; record its own hash in a
    # sidecar so consumers can self-check without a circular hash.
    (bundle / "MANIFEST.sha256").write_text(sha256_file(bundle / "MANIFEST.json") + "\n", encoding="utf-8")
    return {"bundle": str(bundle), "manifest": str(bundle / "MANIFEST.json"),
            "loom": str(loom_dst), "manifest_data": manifest}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    out = DEFAULT_OUT
    publish = False
    args = argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--out" and i + 1 < len(args):
            out = Path(args[i + 1]).resolve()
            i += 2
        elif args[i] == "--no-artifacts":
            publish = False
            i += 1
        elif args[i] == "--artifacts":
            publish = True
            i += 1
        else:
            i += 1

    out.mkdir(parents=True, exist_ok=True)
    (out / "run.log").write_text("", encoding="utf-8")
    # Scratch dir: drop screenshots from a previous run so the set always matches
    # the current verdicts.
    for stale in out.glob("*.png"):
        with contextlib.suppress(OSError):
            stale.unlink()
    rec = Recording()
    gui = Gui(out)
    corpus = make_corpus(out / "corpus.txt")
    artifact_info: dict = {}
    bench_result: dict = {}
    started = time.time()

    try:
        gui.build()
    except Exception:  # noqa: BLE001
        (out / "fatal.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return 2

    steps = [
        (1, wf1_blank),
        (2, wf2_l0_nodes),
        (3, wf3_l1_l2),
        (4, wf4_l3),
        (5, wf5_weight_binding),
        (6, wf6_mod),
        (7, wf7_undo_save_reload),
        (8, None),  # handled below (needs corpus + returns data)
    ]
    for wid, fn in steps:
        rec.begin(wid)
        gui.log(f"workflow {wid} start: {rec.WORKFLOW_NAMES[wid]}")
        try:
            if wid == 8:
                bench_result = wf8_analysis_windtunnel_export(gui, rec, corpus)
                if publish:
                    action_log = [
                        {"workflow": w["id"], "layer": a["layer"], "action": a["action"]}
                        for w in rec.workflows
                        for a in w["actions"]
                    ]
                    action_log.append(
                        {"workflow": 8, "layer": "Callback",
                         "action": "File menu -> 保存工程 (.loom) (final, for the shared bundle)"}
                    )
                    artifact_info = publish_artifacts(
                        gui, rec, SHARED_ARTIFACTS, bench_result, action_log=action_log
                    )
            else:
                fn(gui, rec)
        except Exception as exc:  # noqa: BLE001 - one failing workflow must not stop the rest
            rec.fail(exc)
            gui.log(f"workflow {wid} FAILED: {exc}")
            with contextlib.suppress(Exception):
                gui.snap(f"fail_{wid}", rec)
        gui.log(f"workflow {wid} verdict: {rec.workflows[-1]['verdict']}")

    with contextlib.suppress(Exception):
        gui.teardown()

    failures = [w for w in rec.workflows if w["verdict"] != "PASS"]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "duration_s": round(time.time() - started, 1),
        "viewport": os.environ.get("WEASELLM_VIEWPORT"),
        "workflows": rec.workflows,
        "bugs": rec.bugs,
        "artifacts": {
            "bundle": artifact_info.get("bundle"),
            "manifest": artifact_info.get("manifest"),
            "loom": artifact_info.get("loom"),
        },
        "bench_dry_run": bench_result.get("bench_dry_run"),
        "failed": [w["id"] for w in failures],
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# GUI dogfood raw results", "", f"git: `{summary['git_sha']}`  |  duration: {summary['duration_s']}s", ""]
    for wf in rec.workflows:
        lines.append(f"## {wf['id']}. {wf['name']} — **{wf['verdict']}**")
        lines.append(f"layers: {', '.join(wf['layers']) or '(none)'}")
        for chk in wf["checks"]:
            mark = "PASS" if chk["ok"] else "FAIL"
            lines.append(f"- [{mark}] {chk['label']}" + (f" — `{chk['evidence']}`" if not chk["ok"] else ""))
        if wf["error"]:
            lines.append("```")
            lines.append(wf["error"])
            lines.append("```")
        lines.append("")
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")

    with contextlib.suppress(Exception):
        sys.stderr.flush()
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
