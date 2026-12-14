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

import importlib.util
import json
import sys

import dearpygui.dearpygui as dpg
import pytest

from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.migration import migrate_legacy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset
from weasellm.registry.capabilities import (
    CapabilityStatus,
    capabilities_for,
    closed_set_parameters,
    gui_enum_parameters,
    has_gui_enum,
    selectable_values,
    validate_params,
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


# ---------------------------------------------------------------------------
# 5. the [EXPERIMENTAL] badge is display-only, never a parameter value
# ---------------------------------------------------------------------------
def test_display_decorations_resolve_to_bare_registry_values(dpg_context) -> None:
    """The label is presentation; every decorated form resolves to one registry value."""
    labels, mapping = inspector_module._combo_options("Repeat", "mod_scope")
    assert "ffn_only  [EXPERIMENTAL]" in labels  # the current badge is visible
    assert mapping["ffn_only  [EXPERIMENTAL]"] == "ffn_only"

    # Old/other GUI label forms: single-space badge, Chinese suffix, Chinese label.
    for decorated in (
        "ffn_only",
        "ffn_only [EXPERIMENTAL]",
        "ffn_only  [EXPERIMENTAL]",
        "ffn_only（实验性）",
        "ffn_only 实验性",
        "ffn_only [实验性]",
        "[EXPERIMENTAL] ffn_only",
        "EXPERIMENTAL: ffn_only",
    ):
        assert inspector_module._combo_value(mapping, decorated) == "ffn_only", decorated

    # A table built by an older GUI version has a differently-spaced label key.
    assert (
        inspector_module._combo_value(
            {"ffn_only  [EXPERIMENTAL]": "ffn_only"},
            "ffn_only [EXPERIMENTAL]",
        )
        == "ffn_only"
    )
    # Bare labels and unknown old values still fall back exactly as before.
    assert inspector_module._combo_value(None, "linear") == "linear"
    assert inspector_module._combo_value(None, "ffn_only [EXPERIMENTAL]") == "ffn_only"
    assert inspector_module._combo_value({"causal": "causal"}, "linear_attn") == "linear_attn"

    # The real Repeat widget callback: the node always receives the bare value.
    state, node = _single_node_state("Repeat")
    _render_inspector(state, node.id)
    combo = _widgets()["mod_scope"][0]
    assert _widgets()["mod_scope"][1] == COMBO
    for decorated in ("ffn_only [EXPERIMENTAL]", "ffn_only（实验性）", "ffn_only 实验性"):
        _fire_combo(combo, decorated, "mod_scope")
        assert node.params["mod_scope"] == "ffn_only"
        assert not [issue for issue in validate_params("Repeat", node.params) if issue.status is CapabilityStatus.NOT_IMPLEMENTED]

    # A legacy Chinese label from the L2 editor resolves through the same registry.
    state, node = _single_node_state("Attention")
    _render_inspector(state, node.id)
    _fire_combo(
        _widgets()["mask_type"][0],
        "双向注意力（非因果） [EXPERIMENTAL]",
        "mask_type",
    )
    assert node.params["mask_type"] == "bidirectional"
    _fire_combo(_widgets()["mask_type"][0], "全局因果", "mask_type")
    assert node.params["mask_type"] == "causal"
    _fire_combo(
        _widgets()["mechanism"][0],
        "线性注意力（ELU+1 分块扫描）",
        "mechanism",
    )
    assert node.params["mechanism"] == "linear"


def test_every_selectable_closed_set_value_is_bare_and_validates_through_the_widget(
    dpg_context,
) -> None:
    """Every node type x every allowed closed-set value goes through the real callback."""
    checked: set[tuple[str, str]] = set()
    changes = 0
    for node_type, parameter in closed_set_parameters():
        allowed = selectable_values(node_type, parameter)
        if not allowed:
            continue
        for value in allowed:
            state, node = _single_node_state(node_type)
            # Some registry parameters are accepted even though a fresh NodeSpec does not
            # materialise them (e.g. SDPA_Core.rope_mode); make it visible to the editor.
            if parameter not in node.params:
                node.params[parameter] = value
            _render_inspector(state, node.id)
            combo_tag, combo_type, config = _widgets()[parameter]
            assert combo_type == COMBO, (node_type, parameter)
            assert config.get("callback") is not None
            _labels, mapping = inspector_module._combo_options(node_type, parameter)
            label = next(label for label, bare in mapping.items() if bare == value)
            _fire_combo(combo_tag, label, parameter)
            assert node.params[parameter] == value, (node_type, parameter, value)
            # A decorated stored value would be rejected by the capability registry.
            issues = validate_params(node_type, node.params, node_id=node.id)
            assert not [
                issue for issue in issues if issue.status is CapabilityStatus.NOT_IMPLEMENTED
            ], (node_type, parameter, value, [issue.message for issue in issues])
            checked.add((node_type, parameter))
            changes += 1

    expected = {
        (node_type, parameter)
        for node_type, parameter in closed_set_parameters()
        if selectable_values(node_type, parameter)
    }
    assert checked == expected
    assert changes >= 30, f"only {changes} closed-set values were exercised"
    assert ("Repeat", "mod_scope") in checked
    assert ("SwiGLU", "routing_mode") in checked


# ---------------------------------------------------------------------------
# 6. old blueprints that stored a decorated value are recovered (not rejected)
# ---------------------------------------------------------------------------
def test_decorated_blueprint_migrates_with_a_warning_and_exports(tmp_path) -> None:
    blueprint = build_llama_preset()
    for field, value in {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "vocab_size": 128,
        "max_seq_len": 32,
    }.items():
        if hasattr(blueprint.global_config, field):
            setattr(blueprint.global_config, field, value)

    repeat = next(node for node in blueprint.graph.nodes if node.type == "Repeat")
    repeat.params["mod_capacity"] = 0.5
    repeat.params["mod_scope"] = "ffn_only [EXPERIMENTAL]"  # the reported broken value
    repeat.params["routing_mode"] = "causal_threshold（实验性）"

    block = blueprint.subgraphs["llama_block"]
    ffn = next(node for node in block.nodes if node.type == "SwiGLU")
    ffn.params["routing_mode"] = "causal_threshold  [EXPERIMENTAL]"
    attn = next(node for node in block.nodes if node.type == "Attention")
    attn.params["mask_type"] = "全局因果"                  # old Chinese display label
    attn.params["mechanism"] = "标准 Softmax"              # old Chinese display label
    attn.params["attn_mode"] = "自注意力"                  # old Chinese display label

    path = tmp_path / "decorated_project.loom"
    path.write_text(blueprint.model_dump_json(indent=2, by_alias=True), encoding="utf-8")

    # Direct migration: every rewrite is a warning and names the decoration.
    migrated, diagnostics = migrate_legacy_blueprint(blueprint)
    assert diagnostics and all(d.level == "warn" for d in diagnostics)
    assert any(
        "mod_scope" in d.message and "ffn_only [EXPERIMENTAL]" in d.message
        for d in diagnostics
    )
    assert any("display-only" in d.message for d in diagnostics)
    migrated_repeat = next(
        node for node in migrated.graph.nodes if node.type == "Repeat"
    )
    assert migrated_repeat.params["mod_scope"] == "ffn_only"
    assert migrated_repeat.params["routing_mode"] == "causal_threshold"
    migrated_ffn = next(
        node for node in migrated.subgraphs["llama_block"].nodes if node.type == "SwiGLU"
    )
    assert migrated_ffn.params["routing_mode"] == "causal_threshold"
    migrated_attn = next(
        node for node in migrated.subgraphs["llama_block"].nodes if node.type == "Attention"
    )
    assert migrated_attn.params["mask_type"] == "causal"
    assert migrated_attn.params["mechanism"] == "sdpa"
    assert migrated_attn.params["attn_mode"] == "self"

    # Loading through the studio runs the migration and surfaces the warning in the log.
    state = AppState()
    state.load_loom(path)
    loaded_repeat = next(
        node for node in state.blueprint.graph.nodes if node.type == "Repeat"
    )
    assert loaded_repeat.params["mod_scope"] == "ffn_only"
    assert loaded_repeat.params["routing_mode"] == "causal_threshold"
    assert "ffn_only [EXPERIMENTAL]" in state.last_log
    assert "display-only" in state.last_log
    assert "migrated" in state.last_log
    assert state.inf_full is not None
    assert not [d for d in state.inf_full.diagnostics if d.level == "error"]

    # Validation now passes and the recovered project exports a causal MoD model.
    out = tmp_path / "recovered_export"
    export_blueprint(state.blueprint, out)
    source = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "MoDWrapper(" in source
    assert "routing_mode='causal_threshold'" in source
    assert "routing_mode='legacy'" not in source
    assert "[EXPERIMENTAL]" not in source


# ---------------------------------------------------------------------------
# 7. FFN-only MoD from a blank project, built through the inspector, exports causal
# ---------------------------------------------------------------------------
def _fire_widget(widget, value, parameter: str) -> None:
    callback = dpg.get_item_configuration(widget).get("callback")
    assert callback is not None, f"widget {parameter!r} has no callback"
    callback(widget, value, parameter)


def test_ffn_only_mod_built_from_blank_through_inspector_exports_causal(
    tmp_path, dpg_context
) -> None:
    state = AppState()
    state.reset_blank()
    gc = state.blueprint.global_config
    for field, value in {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "vocab_size": 128,
        "max_seq_len": 32,
    }.items():
        if hasattr(gc, field):
            setattr(gc, field, value)

    state.active_graph = "root"
    embed = state.add_node("TokenEmbedding")
    repeat = state.add_node("Repeat")
    norm = state.add_node("RMSNorm")
    head = state.add_node("Linear")
    assert state.add_edge("in:ids", f"{embed}:ids") is not None
    assert state.add_edge(f"{embed}:out", f"{repeat}:x") is not None
    assert state.add_edge(f"{repeat}:out", f"{norm}:x") is not None
    assert state.add_edge(f"{norm}:out", f"{head}:x") is not None
    assert state.add_edge(f"{head}:out", "out:logits") is not None

    node = next(n for n in state.blueprint.graph.nodes if n.id == repeat)
    assert node.params["mod_capacity"] == 1.0
    assert node.params["mod_scope"] == "block"
    assert node.params["routing_mode"] == "causal_threshold"

    _render_inspector(state, repeat)
    widgets = _widgets()
    # mod_capacity: the real float editor.
    _fire_widget(widgets["mod_capacity"][0], 0.5, "mod_capacity")
    assert node.params["mod_capacity"] == 0.5
    # mod_scope: the real combo's decorated experimental label must store ffn_only.
    _labels, mapping = inspector_module._combo_options("Repeat", "mod_scope")
    ffn_label = next(label for label, value in mapping.items() if value == "ffn_only")
    assert "EXPERIMENTAL" in ffn_label
    _fire_combo(widgets["mod_scope"][0], ffn_label, "mod_scope")
    assert node.params["mod_scope"] == "ffn_only"
    # routing_mode: the real combo.
    _fire_combo(widgets["routing_mode"][0], "causal_threshold", "routing_mode")
    assert node.params["routing_mode"] == "causal_threshold"
    assert node.params["mod_capacity"] == 0.5

    # The node validates and the whole model has no capability errors.
    assert NODE_REGISTRY["Repeat"].validate_config(node.id, node.params, None) == []
    state.recompute()
    assert state.inf_full is not None
    assert not [d for d in state.inf_full.diagnostics if d.level == "error"]

    out = tmp_path / "ffn_only_mod"
    export_blueprint(state.blueprint, out)
    source = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    wrapper_lines = [
        line
        for line in source.splitlines()
        if "MoDWrapper(" in line and not line.strip().startswith("class ")
    ]
    assert wrapper_lines, "the FFN-only MoD export emitted no MoDWrapper"
    assert all("routing_mode='causal_threshold'" in line for line in wrapper_lines), wrapper_lines
    assert "routing_mode='legacy'" not in source

    # Load the emitted model: every real wrapper received the causal routing mode.
    model_path = out / "full_model" / "model.py"
    spec = importlib.util.spec_from_file_location("ffn_only_mod_from_blank", model_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    wrappers = [m for m in module.WeaselLMModel().modules() if type(m).__name__ == "MoDWrapper"]
    assert wrappers, "the FFN-only MoD model has no MoDWrapper"
    assert all(wrapper.routing_mode == "causal_threshold" for wrapper in wrappers)


# ---------------------------------------------------------------------------
# 8. Decorated values set directly in memory (no reload) must never reach
#    validation / export decorated
# ---------------------------------------------------------------------------
def _small_llama_state() -> tuple[AppState, NodeDef]:
    """A live AppState with a small FFN-only MoD blueprint (no file involved)."""
    state = AppState()
    state.blueprint = build_llama_preset()
    gc = state.blueprint.global_config
    for field, value in {
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "n_layers": 2,
        "vocab_size": 128,
        "max_seq_len": 32,
    }.items():
        if hasattr(gc, field):
            setattr(gc, field, value)
    repeat = next(n for n in state.blueprint.graph.nodes if n.type == "Repeat")
    repeat.params["mod_capacity"] = 0.5
    repeat.params["mod_scope"] = "ffn_only"
    repeat.params["routing_mode"] = "causal_threshold"
    state.recompute()
    return state, repeat


def _wrapper_lines(source: str) -> list[str]:
    return [
        line.strip()
        for line in source.splitlines()
        if "MoDWrapper(" in line and not line.strip().startswith("class ")
    ]


def _assert_canonical_paths(state: AppState, repeat_id: str, value: str) -> None:
    """resolve (full + proxy) and shape inference all see the bare value."""
    resolved_full = resolve_blueprint(state.blueprint, proxy=False)
    repeat = next(n for n in resolved_full.blueprint.graph.nodes if n.id == repeat_id)
    assert repeat.params["mod_scope"] == value, repeat.params
    resolved_proxy = resolve_blueprint(state.blueprint, proxy=True)
    repeat = next(n for n in resolved_proxy.blueprint.graph.nodes if n.id == repeat_id)
    assert repeat.params["mod_scope"] == value, repeat.params
    # Bypass resolve_blueprint: decorate a resolved copy again and call shape inference
    # directly, so the inference path itself must canonicalize before validating.
    patched = resolved_full.blueprint.model_copy(deep=True)
    patched_repeat = next(n for n in patched.graph.nodes if n.id == repeat_id)
    patched_repeat.params["mod_scope"] = "ffn_only [EXPERIMENTAL]"
    raw_inferred = infer_shapes_and_ledger(patched, analyze_dag(patched))
    assert not [
        d for d in raw_inferred.diagnostics if d.level == "error"
    ], [d.message for d in raw_inferred.diagnostics if d.level == "error"]
    assert not any(
        "mod_scope" in d.message and "not implemented" in d.message.lower()
        for d in raw_inferred.diagnostics
    )
    assert any(
        "mod_scope" in d.message and "migrated" in d.message
        for d in raw_inferred.diagnostics
        if d.level == "warn"
    ), [d.message for d in raw_inferred.diagnostics]


def test_in_memory_decorated_mod_scope_exports_canonical(tmp_path, capsys) -> None:
    state, repeat = _small_llama_state()
    # The exact value from the stale-build export failure, set on the live object.
    repeat.params["mod_scope"] = "ffn_only [EXPERIMENTAL]"  # no reload, no migration call

    _assert_canonical_paths(state, repeat.id, "ffn_only")

    # The WinTunnel blocker canonicalizes too (decorated value is not "not implemented").
    wt_state = AppState()
    wt_state.blueprint = build_llama_preset()
    wt_repeat = next(n for n in wt_state.blueprint.graph.nodes if n.type == "Repeat")
    wt_repeat.params["mod_capacity"] = 0.5
    wt_repeat.params["mod_scope"] = "ffn_only [EXPERIMENTAL]"
    wt_repeat.params["routing_mode"] = "causal_threshold"
    wt_state.recompute()
    assert wt_state.wind_tunnel_blocker() is None

    out = tmp_path / "in_memory_decorated"
    state.export_code_subprocess(out)
    printed = capsys.readouterr().out
    # A visible migration warning names the old decorated value and the bare value.
    assert "mod_scope='ffn_only [EXPERIMENTAL]'" in printed and "migrated" in printed
    assert "mod_scope='ffn_only [EXPERIMENTAL]'" in state.last_log
    assert "migrated" in state.last_log

    architecture = (out / "architecture.json").read_text(encoding="utf-8")
    assert '"mod_scope": "ffn_only"' in architecture
    assert "[EXPERIMENTAL]" not in architecture
    source = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    wrapper_lines = _wrapper_lines(source)
    assert wrapper_lines, "the FFN-only MoD export emitted no MoDWrapper"
    assert all("routing_mode='causal_threshold'" in line for line in wrapper_lines)


def test_in_memory_linear_attn_alias_is_migrated_before_export(tmp_path, capsys) -> None:
    state, _repeat = _small_llama_state()
    attn = next(
        n for n in state.blueprint.subgraphs["llama_block"].nodes if n.type == "Attention"
    )
    attn.params["mask_type"] = "linear_attn"  # in-memory legacy alias, no reload

    out = tmp_path / "in_memory_alias"
    state.export_code_subprocess(out)
    printed = capsys.readouterr().out
    assert "mask_type='linear_attn'" in printed and "migrated" in printed
    assert "mask_type='linear_attn'" in state.last_log
    assert "migrated" in state.last_log
    source = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "mechanism='linear'" in source
    assert "mask_type='causal'" in source
    architecture = json.loads((out / "architecture.json").read_text(encoding="utf-8"))
    block = architecture["subgraphs"]["llama_block"]["nodes"]
    migrated = next(n for n in block if n["type"] == "Attention")
    assert migrated["params"]["mechanism"] == "linear"
    assert migrated["params"]["mask_type"] == "causal"


def test_in_memory_decorated_routing_mode_exports_canonical(tmp_path, capsys) -> None:
    state, repeat = _small_llama_state()
    repeat.params["routing_mode"] = "causal_threshold  [EXPERIMENTAL]"  # no reload

    resolved = resolve_blueprint(state.blueprint, proxy=False)
    got = next(n for n in resolved.blueprint.graph.nodes if n.id == repeat.id)
    assert got.params["routing_mode"] == "causal_threshold"
    inferred = infer_shapes_and_ledger(resolved.blueprint, analyze_dag(resolved.blueprint))
    assert not [d for d in inferred.diagnostics if d.level == "error"]

    out = tmp_path / "in_memory_routing"
    state.export_code_subprocess(out)
    printed = capsys.readouterr().out
    assert "routing_mode='causal_threshold  [EXPERIMENTAL]'" in printed
    assert "migrated" in printed
    assert "migrated" in state.last_log
    source = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    wrapper_lines = _wrapper_lines(source)
    assert wrapper_lines
    assert all("routing_mode='causal_threshold'" in line for line in wrapper_lines)
    assert "[EXPERIMENTAL]" not in source
    architecture = (out / "architecture.json").read_text(encoding="utf-8")
    assert '"routing_mode": "causal_threshold"' in architecture
    assert "[EXPERIMENTAL]" not in architecture
