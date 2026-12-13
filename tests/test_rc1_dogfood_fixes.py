"""RC1 dogfood fixes: B2, B4, B5, B6, B7, B8, B9.

These tests sit next to the GUI dogfood driver (``scripts/gui_dogfood.py``) and
cover the *logic* of every dogfood finding that was fixed on this branch.  The
GUI-layer tests use the same seam the driver uses: the real ``build_ui(state)``
widgets and their own callbacks (dispatched through ``dpg.run_callbacks``); node
selection is injected because DearPyGui 2.3 has no ``set_selected_nodes``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import pytest
import torch

from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset
from weasellm.schema import EdgeDef
from weasellm.ui import app as app_module
from weasellm.ui import inspector as inspector_module
from weasellm.ui.app import build_ui
from weasellm.ui.i18n import t
from weasellm.ui.ledger import _measured_activation_rate
from weasellm.ui.state import AppState

TEXT = "mvAppItemType::mvText"
BUTTON = "mvAppItemType::mvButton"
MENU_ITEM = "mvAppItemType::mvMenuItem"
INPUT_INT = "mvAppItemType::mvInputInt"
COMBO = "mvAppItemType::mvCombo"


# ---------------------------------------------------------------------------
# DearPyGui helpers (the same introspection the dogfood driver uses)
# ---------------------------------------------------------------------------
@pytest.fixture()
def ui():
    """A real (headless) studio UI plus its state."""
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


def _cfg(item) -> dict:
    try:
        return dpg.get_item_configuration(item) or {}
    except Exception:  # noqa: BLE001 - item gone mid-walk
        return {}


def _kind(item) -> str:
    try:
        return dpg.get_item_type(item) or ""
    except Exception:  # noqa: BLE001
        return ""


def _walk(root):
    yield root
    for kids in (dpg.get_item_children(root) or {}).values():
        for kid in kids or []:
            yield from _walk(kid)


def _find(parent, label: str, kinds: tuple[str, ...] | None = None):
    for item in _walk(parent):
        if item == parent:
            continue
        if kinds is not None and _kind(item) not in kinds:
            continue
        if str(_cfg(item).get("label") or "") == label:
            return item
    return None


def _fire(item, app_data=None) -> None:
    cfg = _cfg(item)
    cb = cfg.get("callback")
    assert cb is not None, f"item {item!r} has no callback"
    dpg.run_callbacks([(cb, item, app_data, cfg.get("user_data"))])


@contextlib.contextmanager
def _select_node(tags, node_id: str):
    """Inject "this node is selected" (no DPG setter exists) and refresh the UI."""
    old_app = app_module.get_selected_node_ids
    old_insp = inspector_module.get_selected_node_ids
    app_module.get_selected_node_ids = lambda: [node_id]
    inspector_module.get_selected_node_ids = lambda: [node_id]
    try:
        tags["refresh_all"]()
        yield
    finally:
        app_module.get_selected_node_ids = old_app
        inspector_module.get_selected_node_ids = old_insp


def _node_section_widget(key: str):
    """Inspector widget for a *selected node* param (skipping GlobalConfig widgets)."""
    items = list(_walk("inspector_container"))
    start = 0
    for idx, item in enumerate(items):
        if _kind(item) != TEXT:
            continue
        value = ""
        with contextlib.suppress(Exception):
            value = str(dpg.get_value(item))
        if "选中节点参数" in value or "Selected node" in value:
            start = idx
            break
    for item in items[start:]:
        cfg = _cfg(item)
        if cfg.get("user_data") == key and str(cfg.get("label") or "") == key:
            return item
    return None


# ---------------------------------------------------------------------------
# B2 - a blank project can create a block subgraph and grow into a model
# ---------------------------------------------------------------------------
def test_b2_blank_to_block_subgraph_to_repeat_to_export(ui, tmp_path: Path) -> None:
    state, tags = ui
    _fire(_find("menu_file", t("file.new"), kinds=(MENU_ITEM,)))
    tags["refresh_all"]()
    assert state.blueprint.graph.nodes == []
    assert state.blueprint.subgraphs == {}

    # Edit -> New Block Subgraph (the new GUI action).
    _fire(_find("menu_edit", t("edit.new_block"), kinds=(MENU_ITEM,)))
    tags["refresh_all"]()
    assert list(state.blueprint.subgraphs) == ["block_1"]
    block = state.blueprint.subgraphs["block_1"]
    assert [n.type for n in block.nodes] == ["RMSNorm", "Attention", "Add", "RMSNorm", "SwiGLU", "Add"]
    assert block.inputs == ["x"] and block.outputs == ["out"]
    assert len(block.edges) == 9

    # The same action is a toolbar button next to the L0 edit-mode toggle.
    assert _find("graph_tabs_bar", t("edit.new_block"), kinds=(BUTTON,)) is not None

    # Adding a Repeat auto-creates a valid block when its target is missing.
    _fire(_find("add_node_menu", "Repeat", kinds=(MENU_ITEM,)))
    tags["refresh_all"]()
    repeat = next(n for n in state.blueprint.graph.nodes if n.type == "Repeat")
    assert repeat.params["subgraph"] in state.blueprint.subgraphs
    auto_block = state.blueprint.subgraphs[str(repeat.params["subgraph"])]
    assert [n.type for n in auto_block.nodes] == ["RMSNorm", "Attention", "Add", "RMSNorm", "SwiGLU", "Add"]

    # The Repeat inspector offers a chooser that lists every registered subgraph.
    with _select_node(tags, repeat.id):
        combo = _node_section_widget("subgraph")
        assert combo is not None and _kind(combo) == COMBO
        items = [str(i) for i in (_cfg(combo).get("items") or [])]
        assert set(state.blueprint.subgraphs) <= set(items)
        dpg.set_value(combo, "block_1")
        _fire(combo, "block_1")
    tags["refresh_all"]()
    assert repeat.params["subgraph"] == "block_1"

    # Build the minimal root chain (state helper; the dogfood driver drags the
    # node-editor's own link callback for the same edges).
    for node_type in ("TokenEmbedding", "RMSNorm", "Linear"):
        _fire(_find("add_node_menu", node_type, kinds=(MENU_ITEM,)))
        tags["refresh_all"]()
    by_type = {n.type: n.id for n in state.blueprint.graph.nodes}
    emb, norm, head = by_type["TokenEmbedding"], by_type["RMSNorm"], by_type["Linear"]
    head_node = next(n for n in state.blueprint.graph.nodes if n.id == head)
    head_node.params["out_dim"] = "$vocab_size"
    for src, dst in [
        ("in:ids", f"{emb}:ids"),
        (f"{emb}:out", f"{repeat.id}:x"),
        (f"{repeat.id}:out", f"{norm}:x"),
        (f"{norm}:out", f"{head}:x"),
        (f"{head}:out", "out:logits"),
    ]:
        assert state.add_edge(src, dst) is not None
    assert not any(d.level == "error" for d in state.inf_full.diagnostics), state.inf_full.diagnostics

    # Export the GUI-built project and run it (small config keeps this fast).
    gc = state.blueprint.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers, gc.max_seq_len = 2, 32
    state.recompute()
    assert not any(d.level == "error" for d in state.inf_full.diagnostics), state.inf_full.diagnostics
    export_blueprint(state.blueprint, tmp_path / "blank_export")
    model = _load_model(tmp_path / "blank_export" / "full_model" / "model.py")
    logits = model(torch.randint(0, gc.vocab_size, (2, 8)))
    assert tuple(logits.shape) == (2, 8, gc.vocab_size)


# ---------------------------------------------------------------------------
# B4 - a second producer on one input port is refused and flagged on load
# ---------------------------------------------------------------------------
def test_b4_duplicate_input_link_rejected_and_linted(tmp_path: Path) -> None:
    state = AppState()
    state.dive_into("L1", "llama_block")
    block = state.blueprint.subgraphs["llama_block"]
    edges_before = [(e.source, e.target) for e in block.edges]

    eid = state.add_edge("norm2:out", "res2:b")  # res2:b already fed by ffn:out
    assert eid is None, "a second producer must be rejected"
    assert [(e.source, e.target) for e in block.edges] == edges_before
    assert "res2:b" in state.last_log and "ffn:out" in state.last_log

    # An old *saved* project with the duplicate is flagged instead of re-interpreted.
    legacy = state.blueprint.model_copy(deep=True)
    legacy.subgraphs["llama_block"].edges.append(
        EdgeDef(id="legacy_dup", **{"from": "norm2:out", "to": "res2:b"})
    )
    loom = tmp_path / "legacy_duplicate.loom"
    loom.write_text(legacy.model_dump_json(by_alias=True), encoding="utf-8")
    loaded = AppState()
    loaded.load_loom(loom)

    errors = [d.message for d in loaded.inf_full.diagnostics if d.level == "error"]
    assert any("res2:b" in msg and "ffn:out" in msg and "norm2:out" in msg for msg in errors), errors
    # The project itself is preserved (flagged, not silently rewritten).
    assert any(
        e.source == "norm2:out" and e.target == "res2:b"
        for e in loaded.blueprint.subgraphs["llama_block"].edges
    )


# ---------------------------------------------------------------------------
# B5 - the shipped blank-project label is the canonical one
# ---------------------------------------------------------------------------
def test_b5_blank_project_label_is_shipped_wording() -> None:
    assert t("file.new") == "新建空白模型"
    assert "工程" not in t("file.new")


# ---------------------------------------------------------------------------
# B6 - head counts are int widgets at L1 and read-only at L2
# ---------------------------------------------------------------------------
def test_b6_head_widgets_are_ints_and_l2_shows_them(ui) -> None:
    state, tags = ui
    state.dive_into("L1", "llama_block")
    with _select_node(tags, "attn"):
        heads = _node_section_widget("n_heads")
        kv_heads = _node_section_widget("n_kv_heads")
        assert heads is not None and kv_heads is not None
        assert _kind(heads) == INPUT_INT and _kind(kv_heads) == INPUT_INT
        heads_cfg, kv_cfg = _cfg(heads), _cfg(kv_heads)
        assert float(heads_cfg["min_value"]) >= 1.0
        assert float(kv_cfg["max_value"]) >= 1.0
        dpg.set_value(heads, 8)
        _fire(heads, 8)
        dpg.set_value(kv_heads, 4)
        _fire(kv_heads, 4)

    attn = next(n for n in state.blueprint.subgraphs["llama_block"].nodes if n.id == "attn")
    assert attn.params["n_heads"] == 8 and isinstance(attn.params["n_heads"], int)
    assert attn.params["n_kv_heads"] == 4 and isinstance(attn.params["n_kv_heads"], int)
    assert not any(d.level == "error" for d in state.inf_full.diagnostics)

    # Clamping: n_kv_heads can never exceed n_heads.
    with _select_node(tags, "attn"):
        kv_heads = _node_section_widget("n_kv_heads")
        dpg.set_value(kv_heads, 99)
        _fire(kv_heads, 99)
    assert attn.params["n_kv_heads"] == 8

    # L2 Attention panel exposes both head counts read-only.
    state.dive_into("L2", "attn")
    tags["refresh_all"]()
    texts = [str(dpg.get_value(i)) for i in _walk("canvas_container") if _kind(i) == TEXT]
    assert any("n_heads = 8" in txt and "n_kv_heads = 8" in txt for txt in texts), texts


# ---------------------------------------------------------------------------
# B7 - per-run validation metrics reach the JSONL (never fabricated)
# ---------------------------------------------------------------------------
def _load_bench_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    export_blueprint(build_proxy_blueprint(build_llama_preset()), tmp_path / "bundle")
    wind_tunnel = tmp_path / "bundle" / "wind_tunnel"
    monkeypatch.syspath_prepend(str(wind_tunnel))
    spec = importlib.util.spec_from_file_location("rc1_bench", wind_tunnel / "bench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    baseline = json.loads((wind_tunnel / "baseline_spec.json").read_text(encoding="utf-8"))
    return mod, int(baseline["vocab_size"])


def test_b7_jsonl_writes_val_metrics_only_when_measured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, vocab = _load_bench_module(tmp_path, monkeypatch)
    train_batches, val_batches = bench._build_batches(
        vocab_size=vocab, batch_size=2, seq_len=16, seed=42, total_steps=2, val_steps=2, synthetic=True
    )
    log = tmp_path / "bench_log.jsonl"
    bench._set_seed(42)
    res = bench.train_one_run(
        "Proxy", bench.WeaselLMModel(), 42, train_batches, val_batches, 3e-4, torch.device("cpu"), log
    )
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert records[-1].get("final") is True
    assert records[-1]["val_loss"] == pytest.approx(res["val_loss"])
    assert records[-1]["val_ppl"] == pytest.approx(res["val_ppl"])
    assert records[-1]["val_ppl"] == pytest.approx(math.exp(min(20.0, records[-1]["val_loss"])))

    # A run without a validation batch must not fabricate val fields.
    log_no_val = tmp_path / "bench_log_no_val.jsonl"
    bench._set_seed(7)
    bench.train_one_run(
        "Proxy", bench.WeaselLMModel(), 7, train_batches, [], 3e-4, torch.device("cpu"), log_no_val
    )
    no_val = [json.loads(line) for line in log_no_val.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert no_val and not any("val_loss" in rec or "val_ppl" in rec for rec in no_val)


# ---------------------------------------------------------------------------
# B8 - node-level head overrides produce a self-consistent L3 graph
# ---------------------------------------------------------------------------
def test_b8_head_override_l3_conversion_runs_forward(tmp_path: Path) -> None:
    state = AppState()
    gc = state.blueprint.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 64, 8, 4
    gc.n_layers, gc.max_seq_len = 1, 32
    attn = next(n for n in state.blueprint.subgraphs["llama_block"].nodes if n.id == "attn")
    attn.params["n_heads"] = 4
    attn.params["n_kv_heads"] = 1
    state.recompute()
    assert state.attention_l3_error(attn) is None

    key = state.materialize_l3_graph("llama_block", "attn")
    graph = state.blueprint.l3_graphs[key]
    k_proj = next(n for n in graph.nodes if n.id == "k_proj")
    v_proj = next(n for n in graph.nodes if n.id == "v_proj")
    sdpa = next(n for n in graph.nodes if n.id == "sdpa")
    assert k_proj.params["out_dim"] == 16 and v_proj.params["out_dim"] == 16
    assert sdpa.params["dim"] == 64
    assert sdpa.params["n_heads"] == 4 and sdpa.params["n_kv_heads"] == 1

    export_blueprint(state.blueprint, tmp_path / "override_export")
    model = _load_model(tmp_path / "override_export" / "full_model" / "model.py").eval()
    with torch.no_grad():
        logits = model(torch.randint(0, gc.vocab_size, (2, 8)))
    assert tuple(logits.shape) == (2, 8, gc.vocab_size)


def test_b8_unsatisfiable_head_override_is_refused() -> None:
    state = AppState()
    gc = state.blueprint.global_config
    gc.d_model, gc.n_heads, gc.n_kv_heads, gc.n_layers = 64, 8, 4, 1
    attn = next(n for n in state.blueprint.subgraphs["llama_block"].nodes if n.id == "attn")
    attn.params["n_heads"] = 3  # 64 is not divisible by 3
    attn.params["n_kv_heads"] = 1
    state.recompute()

    blocker = state.l3_conversion_blocker("llama_block.attn")
    assert blocker is not None and "不能被" in blocker
    with pytest.raises(ValueError) as excinfo:
        state.materialize_l3_graph("llama_block", "attn")
    assert "不能被" in str(excinfo.value)
    assert state.blueprint.l3_graphs == {}


# ---------------------------------------------------------------------------
# B9 - the measured MoD activation rate is wired into the state/ledger
# ---------------------------------------------------------------------------
class _FakeBenchProc:
    """Stands in for the finished wind-tunnel Popen (stdout is what matters)."""

    def __init__(self, output: str) -> None:
        self.stdout = io.StringIO(output)
        self.returncode = 0

    def poll(self):
        return self.returncode

    def terminate(self) -> None:  # pragma: no cover - never used here
        pass


def test_b9_mod_rate_is_captured_and_ledger_updates(ui) -> None:
    state, tags = ui
    state.load_preset("photon_mod_loop")
    state.mod_actual_rate = None
    state.bench_proc = _FakeBenchProc(
        "mod_routing_mode=ema_threshold mod_active_rate=0.5531\n"
        "mod_routing_mode=N/A mod_active_rate=N/A\n"
    )
    state.bench_start_time = time.perf_counter()
    state.bench_log_path = None
    assert state.poll_wind_tunnel() is True
    assert state.mod_actual_rate == pytest.approx(0.5531)
    assert _measured_activation_rate(state) == pytest.approx(0.5531)

    tags["refresh_all"]()
    ledger_texts = [str(dpg.get_value(i)) for i in _walk("ledger_container") if _kind(i) == TEXT]
    assert any("ACTUAL RATE = 55%" in text for text in ledger_texts), ledger_texts[-6:]
    assert not any("ACTUAL RATE = N/A" in text for text in ledger_texts)

    # A run with no MoD wrapper (only "N/A" printed) keeps the unmeasured state.
    assert AppState.parse_mod_active_rate("mod_routing_mode=N/A mod_active_rate=N/A") is None
    state.mod_actual_rate = None
    tags["refresh_all"]()
    ledger_texts = [str(dpg.get_value(i)) for i in _walk("ledger_container") if _kind(i) == TEXT]
    assert any("N/A" in text for text in ledger_texts)


def _load_model(model_py: Path):
    spec = importlib.util.spec_from_file_location(f"rc1_model_{time.time_ns()}", model_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.WeaselLMModel()


def test_wind_tunnel_refuses_literal_width_l3() -> None:
    """A materialized L3 graph with literal widths cannot be proxy-scaled.

    Regression for the B8 residual: the full export is exact, but the Wind Tunnel's
    scaled proxy would fail at the first matmul. The workflow must be refused with an
    actionable message instead of crashing.
    """
    from weasellm.ui.state import AppState

    st = AppState()
    st.load_preset("llama")
    assert st.wind_tunnel_blocker() is None

    st.dive_into("L1", "llama_block")
    st.dive_into("L2", "attn")
    st.dive_into("L3", "attn")
    # Derived previews are not persisted and use "$vars", so they scale fine.
    assert st.wind_tunnel_blocker() is None
    key = st.materialize_active_l3()
    assert key is not None
    assert st.wind_tunnel_blocker() is None

    # Force a node-level head override -> literal widths in the materialized graph.
    node = next(n for n in st.blueprint.subgraphs["llama_block"].nodes if n.id == "attn")
    node.params["n_heads"] = 4
    node.params["n_kv_heads"] = 1
    del st.blueprint.l3_graphs[key]
    st.l3_previews.clear()
    st.materialize_l3_graph("llama_block", "attn")

    blocker = st.wind_tunnel_blocker()
    assert blocker is not None
    assert "风洞" in blocker or "Wind Tunnel" in blocker
    assert "导出" in blocker or "export" in blocker


def test_stale_navigation_never_crashes_the_first_frame() -> None:
    """Regression for `KeyError: 'llama_block'` on startup / after a blank project.

    Reported from a real `weasellm.log`: a blank project left a stale L1 target in the nav
    stack and the very first refresh indexed `blueprint.subgraphs["llama_block"]`.
    """
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)

        # 1. diving into a block that does not exist must be refused, not queued
        state.reset_blank()
        state.dive_into("L1", "llama_block")
        assert state.nav_stack == [("L0", "⚙ 模型总览")] or state.nav_stack[-1][0] == "L0"
        assert "llama_block" not in state.active_graph
        assert state.last_log  # a message was produced for the user

        # 2. and a stale nav stack that was forced in still must not crash the render
        state.load_preset("llama")
        state.nav_stack.append(("L1", "llama_block"))
        state.active_graph = "llama_block"
        state.blueprint.subgraphs.clear()  # e.g. the block was deleted while inside it
        tags["refresh_all"]()
        assert state.nav_stack[-1][0] == "L0"
        assert state.active_graph in ("diagram", "root")
    finally:
        dpg.destroy_context()


def test_first_save_asks_for_a_folder_and_supports_save_as(tmp_path) -> None:
    """First save opens the shared file browser; later saves are in place; Save As reopens it.

    The browser replaced both the native DearPyGui dialog (it aborted the process when
    it listed a large home directory, crash_native.log) and the old hand-rolled
    ``file_panel``.  Save / Save As / Open / Export all construct the same
    :class:`FileBrowserDialog`, so this test drives that component directly.
    """
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.file_browser import FileBrowserDialog
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        state.load_preset("llama")

        # 1. first save opens the browser and writes nothing
        assert state.project_path is None
        tags["save_loom"]()
        dialog = tags["file_browser"]()
        assert isinstance(dialog, FileBrowserDialog)
        assert dialog.is_open and dialog.mode == "save"
        assert state.project_path is None
        assert dialog.current_dir.is_dir()  # a real folder is listed, not a placeholder

        # 2. accepting the browser writes the project as a package folder and
        #    appends .loom inside it (the first save's default: whole model + export).
        dialog.navigate(tmp_path)
        assert dialog.package is True and dpg.get_value(dialog.tags["package"]) is True
        dpg.set_value(dialog.tags["name"], "my_model")
        dialog.accept()
        package_dir = (tmp_path / "my_model").resolve()
        saved = package_dir / "my_model.loom"
        assert saved.is_file()
        assert (package_dir / "full_model" / "model.py").is_file()
        assert (package_dir / "wind_tunnel" / "bench.py").is_file()
        assert state.project_path == saved
        assert state.export_dir == package_dir
        assert state.dirty is False
        assert not dialog.is_open and dialog.accepted_path == saved
        assert state.last_log.startswith("已保存工程包: "), state.last_log

        # 3. a later Ctrl+S saves in place (no browser)
        tags["save_loom"]()
        assert not dialog.is_open
        assert saved.is_file()

        # 4. Save As re-opens the browser (single-file default for an existing
        #    project) and switches the current project
        tags["save_loom_as"]()
        dialog_as = tags["file_browser"]()
        assert isinstance(dialog_as, FileBrowserDialog)
        assert dialog_as is not dialog and dialog_as.is_open and dialog_as.mode == "save"
        assert dialog_as.package is False
        dialog_as.navigate(tmp_path)
        dpg.set_value(dialog_as.tags["name"], "copy.loom")
        dialog_as.accept()
        assert (tmp_path / "copy.loom").is_file()
        assert state.project_path == (tmp_path / "copy.loom").resolve()
        assert saved.is_file()  # the original package is left alone
        assert not (tmp_path / "copy" / "copy.loom").exists()
    finally:
        dpg.destroy_context()


def test_context_menu_only_offers_nodes_of_its_level() -> None:
    """Right-click must offer only the current level's node types, and never ``MoD``.

    Reported: L1 still listed Repeat/Chunk/Unchunk, and picking ``MoD`` raised a pydantic
    ``ValidationError`` because ``MoD`` is a wrapper modifier, not an emittable node type.
    """
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        state.load_preset("llama")

        def addable(tag: str) -> list[str]:
            labels: list[str] = []
            for child in dpg.get_item_children(tag, 1) or []:
                if dpg.get_item_type(child).endswith("mvMenu"):
                    labels += [dpg.get_item_configuration(i).get("label")
                               for i in dpg.get_item_children(child, 1) or []]
            return labels

        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        l0 = addable("canvas_context_menu")
        state.l0_edit_mode = False
        state.dive_into("L1", "llama_block")
        tags["refresh_all"]()
        l1 = addable("canvas_context_menu")

        assert "MoD" not in l0 and "MoD" not in l1
        assert len(l0) == len(ui_app._node_types_for_level("L0"))
        assert len(l1) == len(ui_app._node_types_for_level("L1"))
        # L1 must not offer L0-only macro nodes
        for banned in ("Repeat", "Chunk", "Unchunk", "TokenEmbedding"):
            assert banned not in l1
        # the menu width is fixed, so it cannot animate wide -> narrow on first open
        assert dpg.get_item_configuration("canvas_context_menu").get("width") == 260
    finally:
        dpg.destroy_context()


def test_active_graph_survives_a_deleted_block() -> None:
    """``_active_graph_obj`` used to raise ``KeyError: 'L2:block_2'`` for L2 keys."""
    from weasellm.ui.state import AppState

    state = AppState()
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    state.dive_into("L2", "attn")
    assert state.active_graph.startswith("L2:")
    state.blueprint.subgraphs.clear()
    graph = state._active_graph_obj()  # must not raise
    assert graph is state.blueprint.graph
    assert state.active_graph == "root"


def test_dragged_node_position_survives_pan_add_and_fit() -> None:
    """A dragged node must keep its coordinates through pan / zoom / add / Fit All.

    Reported: dragged nodes sprang back when the canvas was panned or a node was created,
    and the terminal node jumped right on every add.  Causes: (a) small graphs were laid
    out by index instead of using stored positions, (b) the drag write-back compared the
    widget against a *recomputed* expectation, so any camera change looked like a drag,
    (c) the synthetic output node was derived from the node count.

    No frame loop here: DearPyGui aborts when `render_dearpygui_frame` runs without a
    configured viewport, and the code under test does not need one.
    """
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui import canvas as canvas_mod
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        state.load_preset("llama")
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()

        node = state.blueprint.graph.nodes[1]
        tag = canvas_mod._LIVE_NODE_TAGS[node.id][0]
        x, y = dpg.get_item_pos(tag)
        dpg.set_item_pos(tag, [x + 120, y + 60])

        # graph_layout_positions must honour stored coordinates (no index-based layout)
        layout = canvas_mod.graph_layout_positions(state.blueprint, "root")
        assert layout[node.id] == (float(node.position[0]), float(node.position[1]))

        tags["refresh_all"]()
        dragged = node.position
        assert dragged != (240.0, 220.0)

        out_before = canvas_mod.graph_port_positions(
            state.blueprint, "root", canvas_mod.graph_layout_positions(state.blueprint, "root")
        )[1]

        tags["pan_by"](80, 40)
        tags["apply_zoom"](1.3)
        state.add_node("RMSNorm")
        tags["refresh_all"]()
        tags["fit_all"]()

        assert node.position == dragged
        out_after = canvas_mod.graph_port_positions(
            state.blueprint, "root", canvas_mod.graph_layout_positions(state.blueprint, "root")
        )[1]
        assert out_after == out_before  # terminal node pinned
    finally:
        dpg.destroy_context()


def test_save_browser_can_create_a_folder_and_save_into_it(tmp_path) -> None:
    """The shared save browser offers folder creation and saves into the new folder.

    The native file browser cannot be used (it aborts the process on big directories), so
    the in-app browser has its own listing plus folder creation; this keeps the coverage
    the old ``file_panel`` test had, now against :class:`FileBrowserDialog`.
    """
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.file_browser import FileBrowserDialog
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        state.load_preset("llama")
        tags["save_loom_as"]()
        dialog = tags["file_browser"]()
        assert isinstance(dialog, FileBrowserDialog)
        assert dialog.is_open and dialog.mode == "save"

        dialog.navigate(tmp_path)
        created = dialog.create_folder("nested")
        assert created == (tmp_path / "nested").resolve()
        assert created.is_dir()
        # the browser stays put and selects the new folder (Explorer/Finder behaviour)
        assert dialog.current_dir == tmp_path.resolve()
        assert dialog.selected_path == created
        assert dialog.navigate(created)

        dpg.set_value(dialog.tags["name"], "model")
        dialog.accept()
        assert (created / "model" / "model.loom").is_file()
        assert (created / "model" / "full_model" / "model.py").is_file()
        assert state.project_path == (created / "model" / "model.loom").resolve()
        assert state.export_dir == created / "model"
    finally:
        dpg.destroy_context()


def test_tab_palette_has_a_fixed_size() -> None:
    """The Tab palette must not auto-size (that caused a wide->narrow animation)."""
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        state.load_preset("llama")
        state.l0_edit_mode = True
        state.active_graph = "root"
        tags["refresh_all"]()
        tags["tab_search"]()
        cfg = dpg.get_item_configuration("tab_search_popup")
        assert cfg.get("width") == 300
        assert cfg.get("height") == 420
        assert dpg.does_item_exist("tab_search_input")
    finally:
        dpg.destroy_context()


def test_wind_tunnel_results_panel_and_log_window() -> None:
    """The log is its own window and the Wind Tunnel panel shows the run metrics."""
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        state.load_preset("llama")

        # the log no longer occupies a section slot
        assert "log" not in ui_app.SECTION_ORDER
        assert dpg.does_item_exist("log_window")
        assert not dpg.get_item_configuration("log_window")["show"]
        assert dpg.does_item_exist("log_container") and dpg.does_item_exist("log_text")

        # result cards
        state.wt_status = "completed"
        state.wt_result = {
            "event": "summary", "mode": "synthetic", "seeds": [42], "device": "cuda:0",
            "dtype": "autocast", "vocab_size": 4096,
            "models": [
                {"model": "Proxy", "body_params": 2_886_912, "flops_per_token": 28_842_496,
                 "val_loss": 8.3738, "val_ppl": 4332.1, "tokens_per_sec": 2485,
                 "effective_tokens": 4096, "peak_vram_mb": 612.0, "elapsed_s": 1.85},
                {"model": "LlamaBaseline", "val_loss": 8.362, "val_ppl": 4280.0},
            ],
        }
        tags["refresh_all"]()
        texts: list[str] = []

        def walk(tag: str) -> None:
            for child in dpg.get_item_children(tag, 1) or []:
                if dpg.get_item_type(child).endswith("mvText"):
                    try:
                        texts.append(dpg.get_value(child))
                    except Exception:  # noqa: BLE001
                        pass
                walk(child)

        walk("wt_results_group")
        joined = " | ".join(v for v in texts if v)
        for expected in ("STATUS: COMPLETED", "MODE: SMOKE TEST", "VAL LOSS", "8.3738",
                         "PERPLEXITY", "THROUGHPUT", "EFFECTIVE TOKENS", "FLOPs / TOKEN",
                         "28,842,496", "PEAK VRAM: 612 MB"):
            assert expected in joined, expected
    finally:
        dpg.destroy_context()


def test_export_dry_run_survives_a_timeout_and_relative_paths(tmp_path, monkeypatch) -> None:
    """Export verification must not crash the studio.

    Reported: ``subprocess.TimeoutExpired`` after 60 s escaped the callback and killed the
    UI; the helper also resolved a relative ``out_dir`` twice because the child runs with
    ``cwd=full_model``.
    """
    import subprocess

    from weasellm.ui import state as state_mod
    from weasellm.ui.state import AppState

    state = AppState()
    state.load_preset("llama")

    # 1) a hanging child becomes a readable message, not an exception
    class Hanging:
        returncode = None

        def __init__(self, *a, **k):
            self._first = True

        def communicate(self, timeout=None):
            # The production code calls communicate() twice on timeout: once with the
            # budget (raises) and once after kill() to drain the pipes.
            if self._first:
                self._first = False
                raise subprocess.TimeoutExpired(cmd="model.py", timeout=timeout)
            return ("", None)

        def kill(self):
            self.killed = True

    monkeypatch.setattr(state_mod.subprocess, "Popen", Hanging)
    log = state.run_dry_run_subprocess(tmp_path / "bundle")
    assert "超时" in log or "timed out" in log.lower()
    assert state.last_dry_run_ok is False

    # 2) a relative out_dir must not be joined twice
    monkeypatch.undo()
    log2 = state.run_dry_run_subprocess(tmp_path / "bundle")
    assert state.last_dry_run_ok is True, log2
    assert "DRY-RUN OK" in log2


def test_export_directory_is_selectable(tmp_path) -> None:
    """"Export Code" must say where it writes, and the folder must be selectable."""
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app
    from weasellm.ui.file_browser import FileBrowserDialog
    from weasellm.ui.state import AppState

    dpg.create_context()
    try:
        state = AppState()
        tags = ui_app.build_ui(state)
        state.load_preset("llama")

        default = tags["export_target"]()
        assert default.name == "weasellm_exports"

        tags["export_to"]()
        dialog = tags["file_browser"]()
        assert isinstance(dialog, FileBrowserDialog)
        assert dialog.is_open and dialog.mode == "directory"
        dialog.navigate(tmp_path)
        dialog.accept()

        chosen = tmp_path.resolve()
        assert state.export_dir == chosen
        assert tags["export_target"]() == chosen
        # accepting the folder runs the fast export into it (no verification)
        assert (chosen / "full_model" / "model.py").is_file()
        assert state.last_dry_run_ok is False
    finally:
        dpg.destroy_context()
