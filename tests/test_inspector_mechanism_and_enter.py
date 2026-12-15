"""GUI regressions: mechanism picker reachability + Enter never leaves the level.

Bug 1
-----
The bundled llama preset's Attention node does not materialise ``mechanism`` in its
``params`` dict, so the Inspector (which only iterated stored keys) never rendered a
mechanism picker.  The capability registry already offered ``linear``; the UI simply
hid it.  The fix merges the node type's registry defaults into the editor so the
picker exists and every registry value can be selected through the real callback.

Bug 2
-----
Editing a parameter field at L1/L2/L3 and pressing Enter must commit the value and
keep the user on the same level.  Global canvas hotkeys (notably ``U`` and Backspace
= ``dive_up``) must be inert while an Inspector input has keyboard focus, and Enter
must invoke the focused input's own callback without touching the navigation state.
"""

from __future__ import annotations

import contextlib

import dearpygui.dearpygui as dpg
import pytest

from weasellm.main import export_blueprint
from weasellm.registry.capabilities import (
    CapabilityStatus,
    selectable_values,
    validate_params,
)
from weasellm.ui import app as app_module
from weasellm.ui import canvas as canvas_module
from weasellm.ui import inspector as inspector_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState

COMBO = "mvAppItemType::mvCombo"
TEXT = "mvAppItemType::mvText"
VIEWPORT = (1680, 1000)


def _small_llama_state() -> AppState:
    state = AppState()
    state.load_preset("llama")
    gc = state.blueprint.global_config
    for field, value in {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "vocab_size": 128,
        "max_seq_len": 32,
    }.items():
        setattr(gc, field, value)
    state.recompute()
    return state


def _walk(parent):
    yield parent
    with contextlib.suppress(Exception):
        for kids in (dpg.get_item_children(parent) or {}).values():
            for kid in kids or []:
                yield from _walk(kid)


def _inspector_widget(key: str, *, kinds: tuple[str, ...] = (COMBO,)):
    """The node-parameter widget for ``key`` inside the selected-node section."""
    items = list(_walk("inspector_container"))
    start = 0
    for idx, item in enumerate(items):
        if dpg.get_item_type(item) != TEXT:
            continue
        with contextlib.suppress(Exception):
            value = str(dpg.get_value(item))
            if "选中节点参数" in value or "Selected node" in value:
                start = idx
    for item in items[start:]:
        cfg = dpg.get_item_configuration(item)
        if cfg.get("user_data") == key and str(cfg.get("label") or "") == key:
            if dpg.get_item_type(item) in kinds:
                return item
    return None


def _fire_combo(combo, label: str, parameter: str) -> None:
    callback = dpg.get_item_configuration(combo).get("callback")
    assert callback is not None, f"combo {parameter!r} has no callback"
    # DPG invokes the callback with (sender, app_data, user_data); the label table has
    # a default argument, so calling with three arguments is the live GUI signature.
    callback(combo, label, parameter)


def _key_handler(key: int):
    for item in dpg.get_all_items():
        if dpg.get_item_type(item) != "mvAppItemType::mvKeyPressHandler":
            continue
        cfg = dpg.get_item_configuration(item)
        if cfg.get("key") == key:
            return cfg.get("callback")
    return None


def _frames(tags, n: int = 3) -> None:
    zs = tags["zoom_state"]
    for _ in range(max(1, int(n))):
        if zs.get("refresh_all"):
            zs["refresh_all"] = False
            zs["dirty"] = False
            tags["refresh_all"]()
        elif zs.get("dirty"):
            zs["dirty"] = False
            tags["render_view"]()
        dpg.render_dearpygui_frame()


@pytest.fixture()
def gui_viewport(gui_available):
    if not gui_available:
        pytest.skip("GUI test skipped: no DearPyGui GL context")
    dpg.create_context()
    state = AppState()
    tags = build_ui(state)
    try:
        dpg.create_viewport(
            title="WeaselLM inspector mechanism / Enter regression",
            width=VIEWPORT[0],
            height=VIEWPORT[1],
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            dpg.destroy_context()
        pytest.skip(f"GUI test skipped: cannot create a DearPyGui viewport: {exc}")
    try:
        _frames(tags, 8)
        yield state, tags
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


# ---------------------------------------------------------------------------
# Bug 1: the registry mechanism values are reachable from the real Inspector
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("node_type", ["Attention", "SDPA_Core"])
def test_real_inspector_mechanism_callback_sets_every_value_and_exports(
    node_type, tmp_path, monkeypatch
) -> None:
    dpg.create_context()
    try:
        state = _small_llama_state()
        if node_type == "Attention":
            state.dive_into("L1", "llama_block")
            selected = "attn"
            node_id = "attn"
            # The llama preset's Attention deliberately has no ``mechanism`` key.
            target = next(
                n for n in state.blueprint.subgraphs["llama_block"].nodes if n.id == "attn"
            )
        else:
            state.dive_into("L1", "llama_block")
            state.dive_into("L2", "attn")
            state.dive_into("L3", "attn")
            state.materialize_active_l3()
            state.recompute()
            selected = "sdpa"
            node_id = "sdpa"
            target = next(
                n
                for n in state.blueprint.l3_graphs["llama_block.attn"].nodes
                if n.id == "sdpa"
            )
        assert target.type == node_type
        # Simulate an older project / custom L3 graph that never stored the key:
        # the Inspector must still offer the registry default.
        target.params.pop("mechanism", None)
        target.params["mask_type"] = "sliding_window"

        monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: [selected])
        monkeypatch.setattr(inspector_module, "get_selected_node_ids", lambda: [selected])
        tags = build_ui(state)
        tags["refresh_all"]()

        combo = _inspector_widget("mechanism")
        assert combo is not None, (
            f"{node_type} Inspector has no mechanism picker; labels="
            f"{[dpg.get_item_configuration(i).get('label') for i in _walk('inspector_container')]}"
        )
        assert dpg.get_item_type(combo) == COMBO
        items = [str(i) for i in (dpg.get_item_configuration(combo).get("items") or [])]
        for value in selectable_values(node_type, "mechanism"):
            assert value in items, (node_type, value, items)

        for value in selectable_values(node_type, "mechanism"):
            if value == "sdpa":
                # Make sure the callback actually writes: sdpa after a linear selection.
                target.params["mechanism"] = "linear"
                tags["refresh_all"]()
                combo = _inspector_widget("mechanism")
                assert combo is not None
            _fire_combo(combo, value, "mechanism")
            assert target.params["mechanism"] == value, (node_type, value)
            assert isinstance(target.params["mechanism"], str)
            issues = validate_params(node_type, target.params, node_id=node_id)
            assert not [
                issue for issue in issues if issue.status is CapabilityStatus.NOT_IMPLEMENTED
            ], (node_type, value, [issue.message for issue in issues])

        # Choosing linear with an incompatible mask switches the dependent parameter to
        # the valid causal default and shows a visible note instead of silently refusing
        # or leaving an unexportable combination.
        target.params["mask_type"] = "sliding_window"
        _fire_combo(combo, "linear", "mechanism")
        assert target.params["mechanism"] == "linear"
        assert target.params["mask_type"] == "causal"
        assert not [i for i in validate_params(node_type, target.params) if i.level == "error"]
        note_texts = []
        for item in _walk("inspector_container"):
            if dpg.get_item_type(item) == TEXT:
                with contextlib.suppress(Exception):
                    note_texts.append(str(dpg.get_value(item)))
        assert any("mask_type" in text and "linear" in text for text in note_texts), note_texts

        state.recompute()
        assert state.inf_full is not None
        assert not [
            d for d in state.inf_full.diagnostics if d.level == "error"
        ], [d.message for d in state.inf_full.diagnostics if d.level == "error"]

        out = tmp_path / f"{node_type}_mechanism_export"
        export_blueprint(state.blueprint, out)
        source = (out / "full_model" / "model.py").read_text(encoding="utf-8")
        assert "mechanism='linear'" in source
        assert "def _causal_linear_attention" in source
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()


# ---------------------------------------------------------------------------
# Bug 2: Enter commits and never pops the navigation stack, at every level
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("level", ["L1", "L2", "L3-derived", "L3-custom"])
def test_enter_commits_and_stays_at_level(level, gui_viewport, monkeypatch) -> None:
    state, tags = gui_viewport
    state.load_preset("llama")
    state.dive_into("L1", "llama_block")
    if level in ("L2", "L3-derived", "L3-custom"):
        state.dive_into("L2", "attn")
    if level in ("L3-derived", "L3-custom"):
        state.dive_into("L3", "attn")
        if level == "L3-custom":
            state.materialize_active_l3()
    state.recompute()

    if level == "L1":
        # Real selection path: the node-editor's logical selection.
        tags["refresh_all"]()
        _frames(tags, 3)
        canvas_module.set_logical_selection(["attn"], "llama_block")
        tags["refresh_all"]()
        _frames(tags, 2)
        selected, param_key, new_value = "attn", "window_size", 256
    elif level == "L2":
        monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: ["attn"])
        monkeypatch.setattr(inspector_module, "get_selected_node_ids", lambda: ["attn"])
        tags["refresh_all"]()
        _frames(tags, 3)
        selected, param_key, new_value = "attn", "window_size", 64
    else:
        monkeypatch.setattr(app_module, "get_selected_node_ids", lambda: ["sdpa"])
        monkeypatch.setattr(inspector_module, "get_selected_node_ids", lambda: ["sdpa"])
        tags["refresh_all"]()
        _frames(tags, 3)
        selected, param_key, new_value = "sdpa", "window_size", 128

    nav_before = list(state.nav_stack)
    active_before = state.active_graph
    assert nav_before[-1][0] == level.split("-")[0] or level in ("L3-derived", "L3-custom")

    widget = _inspector_widget(
        param_key,
        kinds=("mvAppItemType::mvInputInt", "mvAppItemType::mvInputFloat", "mvAppItemType::mvInputText"),
    )
    assert widget is not None, f"{level}: no Inspector input for {param_key}"
    dpg.set_value(widget, new_value)
    dpg.focus_item(widget)
    _frames(tags, 2)
    assert dpg.get_focused_item() == widget

    # Typing "u" / pressing Backspace while editing must not fire the dive_up hotkey.
    for key in (dpg.mvKey_U, dpg.mvKey_Back):
        callback = _key_handler(key)
        assert callback is not None, f"{level}: no handler for key {key}"
        dpg.run_callbacks([(callback, None, None, None)])
        _frames(tags, 1)
        assert state.nav_stack == nav_before, (level, key, state.nav_stack)
        assert state.active_graph == active_before, (level, key, state.active_graph)
    assert tags["hotkey"]("dive_up") is False

    # Press Enter through the registered studio key handler: the focused input's own
    # callback commits the value, and the navigation state is untouched.
    return_callback = _key_handler(dpg.mvKey_Return)
    assert return_callback is not None, f"{level}: no Return key handler"
    dpg.run_callbacks([(return_callback, None, None, None)])
    _frames(tags, 3)

    assert state.nav_stack == nav_before, (level, state.nav_stack)
    assert state.active_graph == active_before, (level, state.active_graph)
    node = next(n for n in state._active_graph_obj().nodes if n.id == selected)
    assert node.params.get(param_key) == new_value, (level, node.params.get(param_key))
