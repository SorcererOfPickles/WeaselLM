"""Inspector combo mapping regressions (Crash B).

The log's traceback is ``inspector.py:307`` -- ``mapping.get(str(a), str(a))`` inside a
combo callback with ``mapping is None``.  A parameter whose label table had no entry
(the new ``routing_mode`` / ``mechanism`` / ``mod_scope`` knobs, or a field an old
project still carries) turned the whole inspector refresh into an ``AttributeError``.

The fix has two halves, both covered here:

* the label -> value table is derived from the capability registry (never a
  hand-maintained dict), and every closed-set parameter gets a mapping entry;
* the callback can no longer dereference a missing table (``_combo_value``), and the
  default-selection scan coerces a ``None`` table too.

The last section loads a real RC1-era ``.loom`` project (legacy ``routing_mode`` /
``mask_type='linear_attn'`` / bare L3 keys / removed fields) and drives every combo.
"""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from weasellm.registry.capabilities import (
    CapabilityStatus,
    capabilities_for,
    closed_set_parameters,
    gui_enum_parameters,
    has_gui_enum,
    selectable_values,
)
from weasellm.registry.nodes import NODE_REGISTRY
from weasellm.schema import ArchBlueprint, GraphDef, NodeDef
from weasellm.ui import inspector as inspector_module
from weasellm.ui.state import AppState

from _legacy_loom import LEGACY_STRING_PARAM, write_legacy_loom

COMBO = "mvAppItemType::mvCombo"
INPUT_TEXT = "mvAppItemType::mvInputText"


@pytest.fixture()
def dpg_context():
    dpg.create_context()
    try:
        dpg.add_window(tag="inspector_host")
        yield
    finally:
        dpg.destroy_context()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _walk(root):
    yield root
    for children in (dpg.get_item_children(root) or {}).values():
        for child in children or []:
            yield from _walk(child)


def _render_inspector(state: AppState, node_id: str, parent: str = "inspector_host") -> None:
    dpg.delete_item(parent, children_only=True)
    original = inspector_module.get_selected_node_ids
    inspector_module.get_selected_node_ids = lambda: [node_id]
    try:
        inspector_module.render_inspector_panel(
            parent, state, on_change=lambda: None, show_header=False
        )
    finally:
        inspector_module.get_selected_node_ids = original


def _widgets(parent: str = "inspector_host") -> dict[str, tuple[int, str, dict]]:
    """``user_data -> (tag, type, configuration)`` for the node-parameter widgets."""
    found: dict[str, tuple[int, str, dict]] = {}
    for item in _walk(parent):
        if item == parent:
            continue
        config = dpg.get_item_configuration(item)
        key = config.get("user_data")
        if not key:
            continue
        found[str(key)] = (item, dpg.get_item_type(item), config)
    return found


def _single_node_state(node_type: str) -> tuple[AppState, NodeDef]:
    state = AppState()
    state.active_graph = "root"
    params = dict(NODE_REGISTRY[node_type].default_params)
    node = NodeDef(id=f"{node_type.lower()}_probe", type=node_type, params=params)
    state.blueprint.graph = GraphDef(inputs=["x"], outputs=["out"], nodes=[node], edges=[])
    return state, node


def _fire_combo(combo, label: str, parameter: str) -> None:
    callback = dpg.get_item_configuration(combo).get("callback")
    assert callback is not None, f"combo {parameter!r} has no callback"
    callback(combo, label, parameter)


def _combo_items(combo) -> list[str]:
    return [str(item) for item in (dpg.get_item_configuration(combo).get("items") or [])]


# ---------------------------------------------------------------------------
# 1. the lookup itself: never ``None.get``
# ---------------------------------------------------------------------------
def test_combo_value_falls_back_to_the_raw_label() -> None:
    assert inspector_module._combo_value(None, "linear") == "linear"
    assert inspector_module._combo_value({}, "legacy") == "legacy"
    assert inspector_module._combo_value({"legacy": "legacy"}, "legacy") == "legacy"
    assert (
        inspector_module._combo_value(
            {"bidirectional  [EXPERIMENTAL]": "bidirectional"},
            "bidirectional  [EXPERIMENTAL]",
        )
        == "bidirectional"
    )
    # A label the table does not know (an old project's value) is stored verbatim.
    assert inspector_module._combo_value({"causal": "causal"}, "linear_attn") == "linear_attn"


def test_combo_callback_survives_a_missing_label_table(dpg_context, monkeypatch) -> None:
    """The exact Crash B path: a combo whose label table is ``None``.

    On the old code this raised ``AttributeError: 'NoneType' object has no attribute
    'get'`` while the inspector was built (the default-selection scan) or when the
    combo changed (the callback).  The render must complete and the raw value must be
    written to the node instead.
    """
    state, node = _single_node_state("Attention")
    monkeypatch.setattr(
        inspector_module,
        "_combo_options",
        lambda node_type, parameter: (["causal", "sliding_window"], None),
    )
    _render_inspector(state, node.id)

    widget = _widgets()["mask_type"]
    assert widget[1] == COMBO
    _fire_combo(widget[0], "sliding_window", "mask_type")
    assert node.params["mask_type"] == "sliding_window"


# ---------------------------------------------------------------------------
# 2. every closed-set parameter has a registry-derived mapping entry
# ---------------------------------------------------------------------------
def test_every_closed_set_parameter_has_a_registry_mapping() -> None:
    closed = closed_set_parameters()
    assert len(closed) >= 20, f"the capability registry closed only {len(closed)} parameters"

    for node_type, parameter in closed:
        labels, mapping = inspector_module._combo_options(node_type, parameter)
        assert isinstance(labels, list), (node_type, parameter)
        assert isinstance(mapping, dict), (node_type, parameter)
        assert mapping is not None
        assert set(mapping) == set(labels), (node_type, parameter)
        assert len(mapping) == len(labels), (node_type, parameter, "duplicate labels")

        selectable = selectable_values(node_type, parameter)
        if selectable:
            assert mapping, f"{node_type}.{parameter} has no picker entry"
            assert set(mapping.values()) == set(selectable), (node_type, parameter)
            assert (node_type, parameter) in gui_enum_parameters()
        # NOT_IMPLEMENTED / UNEXPOSED values are never offered.
        for row in capabilities_for(node_type, parameter):
            if row.status is CapabilityStatus.NOT_IMPLEMENTED or not row.selectable:
                assert row.value not in mapping.values(), (node_type, parameter, row.value)


# ---------------------------------------------------------------------------
# 3. build the inspector for every node type and change every combo value
# ---------------------------------------------------------------------------
def test_every_node_type_combo_change_lands_in_the_node_params(dpg_context) -> None:
    changes = 0
    seen_parameters: set[tuple[str, str]] = set()
    closed_by_type: dict[str, set[str]] = {}
    for node_type, parameter in closed_set_parameters():
        closed_by_type.setdefault(node_type, set()).add(parameter)

    for node_type in NODE_REGISTRY:
        if node_type == "MoD":
            # A wrapper modifier, not an emittable NodeDef (matching app's allow-lists).
            continue
        state, node = _single_node_state(node_type)
        string_params = [name for name, value in node.params.items() if isinstance(value, str)]
        if not any(has_gui_enum(node_type, name) for name in string_params):
            continue
        _render_inspector(state, node.id)
        widgets = _widgets()

        for parameter in string_params:
            widget = widgets.get(parameter)
            if has_gui_enum(node_type, parameter):
                seen_parameters.add((node_type, parameter))
                assert widget is not None, (node_type, parameter)
                combo_tag, combo_type, _config = widget
                assert combo_type == COMBO, (node_type, parameter, combo_type)
                labels, mapping = inspector_module._combo_options(node_type, parameter)
                items = _combo_items(combo_tag)
                assert items == labels, (node_type, parameter, items, labels)
                hidden = {
                    row.value
                    for row in capabilities_for(node_type, parameter)
                    if not row.selectable
                }
                assert not (set(items) & hidden), (node_type, parameter, set(items) & hidden)

                for label in items:
                    _fire_combo(combo_tag, label, parameter)
                    assert node.params[parameter] == mapping[label], (
                        node_type,
                        parameter,
                        label,
                    )
                    changes += 1
            elif parameter in closed_by_type.get(node_type, set()):
                # Closed set with no selectable value (e.g. INEFFECTIVE legacy field):
                # it must never be a free editor that can type a NOT_IMPLEMENTED value.
                assert widget is not None, (node_type, parameter)
                assert widget[1] != COMBO, (node_type, parameter)
                assert widget[2].get("readonly") is True, (node_type, parameter)

    assert changes >= 30, f"only {changes} combo values were exercised"
    # The parameters named in the user's crash (and the other closed sets) ran.
    assert ("Attention", "mechanism") in seen_parameters
    assert ("Repeat", "mod_scope") in seen_parameters
    assert ("Repeat", "routing_mode") in seen_parameters
    assert ("SwiGLU", "routing_mode") in seen_parameters


# ---------------------------------------------------------------------------
# 4. old .loom project: legacy values, migration, read-only removed fields, save
# ---------------------------------------------------------------------------
def test_old_loom_inspector_migrates_legacy_values_and_saves_valid_parameters(
    tmp_path, dpg_context
) -> None:
    state = AppState()
    state.load_loom(write_legacy_loom(tmp_path / "old_project.loom"))

    block = state.blueprint.subgraphs["llama_block"]
    repeat = next(node for node in state.blueprint.graph.nodes if node.id == "enc1")
    ffn = next(node for node in block.nodes if node.type == "SwiGLU")
    attn = next(node for node in block.nodes if node.type == "Attention")

    # -- migration rules -------------------------------------------------
    assert repeat.params["routing_mode"] == "causal_threshold"  # missing -> causal
    assert "had no routing_mode" in state.last_log
    assert attn.params["mechanism"] == "linear"  # linear_attn alias -> mechanism
    assert attn.params["mask_type"] == "causal"
    assert "mask_type='linear_attn'" in state.last_log
    assert ffn.params["routing_mode"] == "legacy"  # explicit value kept
    assert "leaks future tokens" in state.last_log

    # -- the inspector shows the migrated / legacy value ------------------
    state.active_graph = "root"
    _render_inspector(state, repeat.id)
    assert (
        dpg.get_value(_widgets()["routing_mode"][0])
        == "causal_threshold"
    )

    state.active_graph = "llama_block"
    _render_inspector(state, ffn.id)
    assert dpg.get_value(_widgets()["routing_mode"][0]) == "legacy"

    _render_inspector(state, attn.id)
    attn_widgets = _widgets()
    assert dpg.get_value(attn_widgets["mechanism"][0]) == "linear"
    assert dpg.get_value(attn_widgets["mask_type"][0]) == "causal"

    # -- removed / renamed parameters are read-only, never edited ---------
    _legacy_tag, legacy_type, legacy_config = attn_widgets[LEGACY_STRING_PARAM]
    assert legacy_type == INPUT_TEXT
    assert legacy_config["readonly"] is True
    assert legacy_config.get("callback") is None
    assert attn.params[LEGACY_STRING_PARAM] == "linear_attn"  # value still shown

    # -- change every combo on all three node kinds ----------------------
    edited = 0
    for graph_key, node in (
        ("root", repeat),
        ("llama_block", ffn),
        ("llama_block", attn),
    ):
        state.active_graph = graph_key
        _render_inspector(state, node.id)
        for parameter, (combo_tag, combo_type, _config) in _widgets().items():
            if combo_type != COMBO or parameter == "subgraph":
                continue
            if not isinstance(node.params.get(parameter), str):
                continue
            mapping = inspector_module._combo_options(node.type, parameter)[1]
            items = _combo_items(combo_tag)
            assert items, (node.type, parameter)
            for label in items:
                _fire_combo(combo_tag, label, parameter)
                assert node.params[parameter] == mapping[label]
                edited += 1
    assert edited >= 10, f"only {edited} legacy-node combo values were exercised"

    # The fields the user asked about ended up on valid values.
    assert attn.params["mask_type"] in selectable_values("Attention", "mask_type")
    assert attn.params["mechanism"] in selectable_values("Attention", "mechanism")
    assert repeat.params["mod_scope"] in selectable_values("Repeat", "mod_scope")
    assert ffn.params["routing_mode"] in selectable_values("SwiGLU", "routing_mode")

    # -- saving back persists valid (migrated) parameters -----------------
    saved = tmp_path / "saved.loom"
    state.save_loom(saved)
    reloaded = ArchBlueprint.model_validate_json(saved.read_text(encoding="utf-8"))

    saved_block = reloaded.subgraphs["llama_block"]
    saved_repeat = next(node for node in reloaded.graph.nodes if node.id == "enc1")
    saved_ffn = next(node for node in saved_block.nodes if node.type == "SwiGLU")
    saved_attn = next(node for node in saved_block.nodes if node.type == "Attention")

    assert saved_repeat.params["routing_mode"] == repeat.params["routing_mode"]
    assert saved_ffn.params["routing_mode"] == ffn.params["routing_mode"]
    assert saved_attn.params["mechanism"] == attn.params["mechanism"]
    assert saved_attn.params["mask_type"] == attn.params["mask_type"]
    assert saved_attn.params["mask_type"] != "linear_attn"
    assert saved_attn.params[LEGACY_STRING_PARAM] == "linear_attn"  # preserved, not edited
    assert reloaded.l3_graphs  # legacy bare L3 key survived the round-trip


def test_removed_from_codegen_parameters_are_read_only(tmp_path, dpg_context) -> None:
    """``source_chunk`` / ``param_scope`` are kept for old projects but never read."""
    state = AppState()
    state.load_loom(write_legacy_loom(tmp_path / "old_project.loom"))

    state.active_graph = "root"
    _render_inspector(state, "unchunk1")
    widgets = _widgets()
    _source_tag, source_type, source_config = widgets["source_chunk"]
    assert source_type == INPUT_TEXT
    assert source_config["readonly"] is True
    assert source_config.get("callback") is None

    # Repeat's removed param_scope is only shown when a project carries it.
    repeat = next(node for node in state.blueprint.graph.nodes if node.id == "enc1")
    repeat.params["param_scope"] = "layer"
    _render_inspector(state, repeat.id)
    _scope_tag, scope_type, scope_config = _widgets()["param_scope"]
    assert scope_type == INPUT_TEXT
    assert scope_config["readonly"] is True
    assert scope_config.get("callback") is None

    # Changing a real parameter next to the legacy fields still works (no None.get).
    _fire_combo(_widgets()["routing_mode"][0], "causal_threshold", "routing_mode")
    assert repeat.params["routing_mode"] == "causal_threshold"
