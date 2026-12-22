"""RC2 capability audit: no unimplemented operator configuration degrades silently.

These tests are the contract between the four consumers of
``weasellm.registry.capabilities``:

1. the **compiler** (`NODE_REGISTRY[...].validate_config` + `generate_pytorch`),
2. the **exported runtime** (every generated module validates its own enum arguments),
3. the **GUI** (unimplemented values are not selectable, experimental ones are badged),
4. the **audit report** (`docs/PARAMETER_AUDIT.md`, generated from the registry).

Everything is CPU-only: the exported classes are ``exec``-ed, never trained.
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest

from weasellm.compiler.codegen import (
    assert_exportable,
    generate_pytorch,
    render_runtime_guards,
)
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.presets import build_llama_preset
from weasellm.registry.capabilities import (
    ANY_OTHER,
    CAPABILITIES,
    INEFFECTIVE,
    NOT_IMPLEMENTED,
    SUPPORTED,
    UNEXPOSED,
    accepted_values,
    all_capabilities,
    audit_rows,
    capabilities_for,
    counts_by_status,
    has_gui_enum,
    hidden_values,
    lookup,
    non_causal_parameters,
    parameter_names,
    render_audit_markdown,
    runtime_guards,
    selectable_values,
    status_of,
    validate_params,
)
from weasellm.registry.nodes import NODE_REGISTRY
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    SubgraphDef,
)
from weasellm.ui import diagram as diagram_mod
from weasellm.ui import inspector as inspector_mod
from weasellm.ui.state import AppState

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _config() -> GlobalConfig:
    return GlobalConfig(
        d_model=32, vocab_size=64, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=16
    )


def _llama() -> ArchBlueprint:
    """The stock llama preset, resolved so every param is a concrete value."""
    preset = build_llama_preset()
    preset.global_config = _config()
    return resolve_blueprint(preset, proxy=False).blueprint


def _block_attention(blueprint: ArchBlueprint) -> NodeDef:
    for node in blueprint.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            return node
    raise AssertionError("llama_block has no Attention")


def _diagnostics(blueprint: ArchBlueprint) -> list[str]:
    dag = analyze_dag(blueprint)
    inferred = infer_shapes_and_ledger(blueprint, dag)
    return list(inferred.diagnostics)


def _generated_ns(blueprint: ArchBlueprint | None = None) -> dict:
    """``exec`` a real generated ``model.py`` and return its namespace."""
    blueprint = blueprint or _llama()
    dag = analyze_dag(blueprint)
    art = generate_pytorch(blueprint, dag)
    ns: dict = {"__name__": "generated_capability_probe"}
    exec(compile(art.model_py, "<generated_model>", "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# 1. Registry self-consistency: the table *is* the enum list
# ---------------------------------------------------------------------------
def test_every_capability_belongs_to_a_registered_node_and_parameter() -> None:
    codegen_source = (REPO_ROOT / "weasellm" / "compiler" / "codegen.py").read_text(
        encoding="utf-8"
    )
    for node_type, parameter in CAPABILITIES:
        assert node_type in NODE_REGISTRY, f"{node_type} is not a registered node type"
        defaults = NODE_REGISTRY[node_type].default_params
        # Either a registry default (so the table documents the real default), or a
        # parameter the emitter reads by name (e.g. routing_mode).
        assert parameter in defaults or parameter in codegen_source, (
            f"{node_type}.{parameter} is neither a NodeSpec default nor read by codegen"
        )


def test_every_registry_default_is_an_accepted_value() -> None:
    for node_type, parameter in CAPABILITIES:
        defaults = NODE_REGISTRY[node_type].default_params
        if parameter not in defaults:
            continue
        default = defaults[parameter]
        status = status_of(node_type, parameter, default)
        assert status is not NOT_IMPLEMENTED, (
            f"{node_type}.{parameter} defaults to {default!r}, which the registry marks "
            "NOT_IMPLEMENTED: every freshly created node would be unexportable"
        )
        if isinstance(default, str):
            assert default != ANY_OTHER


def test_experimental_rows_always_carry_a_caveat() -> None:
    for row in all_capabilities():
        if row.status is not SUPPORTED:
            assert row.reason, (row.node_type, row.parameter, row.value)
        if row.status.value == "EXPERIMENTAL":
            assert row.caveat, f"{row.node_type}.{row.parameter}={row.value} has no caveat"


def test_statuses_are_derived_not_duplicated_in_the_ui() -> None:
    """The GUI modules must not keep their own copy of an enum list."""
    ui_dir = REPO_ROOT / "weasellm" / "ui"
    offenders: list[str] = []
    for path in ui_dir.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "linear_attn" in text:
            # The value may only appear through the capability registry (never as a
            # literal in a widget's items=... list).
            offenders.append(f"{path.name}: contains 'linear_attn'")
        if "_ENUM_OPTIONS" in text:
            offenders.append(f"{path.name}: declares its own _ENUM_OPTIONS table")
    assert not offenders, offenders


def test_linear_attn_literal_lives_only_in_the_capability_registry() -> None:
    hits: list[str] = []
    for path in (REPO_ROOT / "weasellm").rglob("*.py"):
        if "linear_attn" not in path.read_text(encoding="utf-8"):
            continue
        if path.name == "capabilities.py":
            continue
        hits.append(path.relative_to(REPO_ROOT).as_posix())
    assert not hits, f"'linear_attn' is hand-written outside the registry: {hits}"


# ---------------------------------------------------------------------------
# 2. Compiler: every NOT_IMPLEMENTED value is refused, with a full message
# ---------------------------------------------------------------------------
def _not_implemented_rows():
    return [
        row
        for row in all_capabilities()
        if row.status is NOT_IMPLEMENTED and row.value != ANY_OTHER
    ]


def test_registry_has_not_implemented_rows_to_check() -> None:
    # Guard against a silently empty parametrisation below.
    explicit = _not_implemented_rows()
    assert len(explicit) >= 3, [r.value for r in explicit]
    assert counts_by_status()[NOT_IMPLEMENTED] >= 15


@pytest.mark.parametrize(
    ("node_type", "parameter", "value"),
    [(r.node_type, r.parameter, r.value) for r in _not_implemented_rows()],
    ids=[f"{r.node_type}-{r.parameter}-{r.value}" for r in _not_implemented_rows()],
)
def test_node_validator_rejects_every_not_implemented_value(
    node_type: str, parameter: str, value: str
) -> None:
    spec = NODE_REGISTRY[node_type]
    assert spec.validate_config is not None
    diags = spec.validate_config("probe", {parameter: value}, None)
    errors = [d for d in diags if d["level"] == "error"]
    assert errors, f"{node_type}.{parameter}={value!r} was accepted"
    message = errors[0]["message"]
    row = lookup(node_type, parameter, value)
    assert row is not None
    assert f"{parameter}={value!r}" in message, message
    assert "supported values are" in message, message
    assert row.reason in message, message
    for accepted in accepted_values(node_type, parameter):
        assert repr(accepted) in message, message


def _rejecting_parameters():
    """Closed sets whose catch-all row refuses the value (INEFFECTIVE sets accept it)."""
    return [
        (node_type, parameter)
        for (node_type, parameter), rows in sorted(CAPABILITIES.items())
        if any(
            row.value == ANY_OTHER and row.status is NOT_IMPLEMENTED for row in rows
        )
    ]


@pytest.mark.parametrize(
    ("node_type", "parameter"),
    _rejecting_parameters(),
    ids=[f"{n}-{p}" for n, p in _rejecting_parameters()],
)
def test_unknown_value_of_a_closed_parameter_is_rejected(node_type: str, parameter: str) -> None:
    """``ANY_OTHER`` rows close the parameter: a typo is an error, never an ``else``."""
    spec = NODE_REGISTRY[node_type]
    assert spec.validate_config is not None
    bogus = "__no_such_value__"
    diags = spec.validate_config("probe", {parameter: bogus}, None)
    assert any(d["level"] == "error" and parameter in d["message"] for d in diags), diags


def test_ineffective_parameters_accept_any_value_by_design() -> None:
    """``INEFFECTIVE`` closes the parameter the other way: everything is accepted and
    ignored, which is documented instead of being rejected with a fake value set."""
    for node_type, parameter in _ineffective_parameters():
        assert status_of(node_type, parameter, "anything at all") is INEFFECTIVE


def _ineffective_parameters():
    return [
        (node_type, parameter)
        for (node_type, parameter), rows in sorted(CAPABILITIES.items())
        if any(row.value == ANY_OTHER and row.status is INEFFECTIVE for row in rows)
    ]


@pytest.mark.parametrize(
    ("node_type", "parameter"),
    sorted(CAPABILITIES),
    ids=[f"{n}-{p}" for n, p in sorted(CAPABILITIES)],
)
def test_every_accepted_value_passes_the_validator(node_type: str, parameter: str) -> None:
    spec = NODE_REGISTRY[node_type]
    assert spec.validate_config is not None
    # Some validators need the node's structural neighbours (Repeat needs a target
    # subgraph); the *capability* check never does, which is why it runs first.
    extras = {
        "Repeat": {"subgraph": "block", "times": 2},
        "Loop": {"subgraph": "block", "times": 2},
    }.get(node_type, {})
    for value in accepted_values(node_type, parameter):
        diags = spec.validate_config("probe", {**extras, parameter: value}, None)
        errors = [d for d in diags if d["level"] == "error"]
        assert not errors, f"{node_type}.{parameter}={value!r} was refused: {errors}"


def test_emitter_refuses_an_unimplemented_value_even_directly() -> None:
    """Belt and braces: ``generate_pytorch`` refuses first, but the emitter also does."""
    from weasellm.compiler.codegen import _emit_module_init

    blueprint = _llama()
    for node, needle in (
        (NodeDef(id="c", type="Chunk", params={"chunk_size": 2, "method": "typo"}), "method='typo'"),
        (NodeDef(id="u", type="Unchunk", params={"chunk_size": 2, "method": "typo"}), "method='typo'"),
        (NodeDef(id="n", type="Norm", params={"dim": 8, "type": "batchnorm"}), "type='batchnorm'"),
        (NodeDef(id="l", type="LearnableParam", params={"shape": [2], "init": "xavier"}), "init='xavier'"),
    ):
        with pytest.raises(ValueError, match=needle):
            _emit_module_init(node, blueprint)


def test_export_refuses_attention_mask_type_linear_attn() -> None:
    blueprint = _llama()
    _block_attention(blueprint).params["mask_type"] = "linear_attn"
    with pytest.raises(ValueError, match="mask_type='linear_attn'") as excinfo:
        generate_pytorch(blueprint, analyze_dag(blueprint))
    message = str(excinfo.value)
    assert "supported values are" in message
    assert "not implemented" in message.lower()
    # The compiler must say so too (the GUI linter reads exactly these diagnostics).
    errors = [d for d in _diagnostics(blueprint) if d.level == "error"]
    assert any("mask_type='linear_attn'" in d.message for d in errors), errors


def test_export_refuses_unknown_mathop_in_an_l3_graph() -> None:
    """L3 graphs are audited too (they are not walked by the ledger traversal)."""
    blueprint = _llama()
    blueprint.l3_graphs["probe.math"] = SubgraphDef(
        inputs=["a"],
        outputs=["out"],
        nodes=[
            NodeDef(id="m", type="MathOp", params={"op": "pow"}),
            NodeDef(id="n", type="LearnableParam", params={"shape": [32], "init": "ones"}),
        ],
        edges=[EdgeDef(id="e1", **{"from": "in:a", "to": "m:a"}),
               EdgeDef(id="e2", **{"from": "in:a", "to": "m:b"}),
               EdgeDef(id="e3", **{"from": "m:out", "to": "out:out"})],
    )
    with pytest.raises(ValueError, match="op='pow'"):
        generate_pytorch(blueprint, analyze_dag(blueprint))


# ---------------------------------------------------------------------------
# 3. Exported runtime: the generated module refuses the value itself
# ---------------------------------------------------------------------------
def _constructors() -> dict[tuple[str, str], object]:
    """How to build each guarded emitted class with one enum argument overridden."""
    return {
        ("Attention", "mask_type"): lambda m, v: m["Attention"](
            dim=8, n_heads=2, n_kv_heads=1, mask_type=v
        ),
        ("Attention", "mechanism"): lambda m, v: m["Attention"](
            dim=8, n_heads=2, n_kv_heads=1, mechanism=v
        ),
        ("Attention", "attn_mode"): lambda m, v: m["Attention"](
            dim=8, n_heads=2, n_kv_heads=1, attn_mode=v
        ),
        ("Attention", "rope_mode"): lambda m, v: m["Attention"](
            dim=8, n_heads=2, n_kv_heads=1, rope_mode=v
        ),
        ("SDPA_Core", "mask_type"): lambda m, v: m["SDPA_Core"](mask_type=v),
        ("SDPA_Core", "mechanism"): lambda m, v: m["SDPA_Core"](mechanism=v),
        ("SDPA_Core", "rope_mode"): lambda m, v: m["SDPA_Core"](rope_mode=v),
        ("Chunk", "method"): lambda m, v: m["Chunk"](method=v),
        ("Unchunk", "method"): lambda m, v: m["Unchunk"](method=v),
        ("Add", "mode"): lambda m, v: m["AddComb"](mode=v),
        ("Scan_Core", "mode"): lambda m, v: m["Scan_Core"](mode=v),
        ("LearnableParam", "init"): lambda m, v: m["LearnableParamNode"](shape=[2], init=v),
        ("SwiGLU", "routing_mode"): lambda m, v: m["MoDWrapper"](
            m["nn"].Identity(), 8, 0.5, routing_mode=v
        ),
    }


@pytest.mark.parametrize(
    ("node_type", "parameter"),
    sorted({(g.node_type, g.parameter) for g in runtime_guards()}),
    ids=[f"{g.node_type}-{g.parameter}" for g in runtime_guards()],
)
def test_exported_module_raises_for_unimplemented_values(
    node_type: str, parameter: str
) -> None:
    ns = _generated_ns()
    build = _constructors()[(node_type, parameter)]
    explicit = [
        row.value
        for row in capabilities_for(node_type, parameter)
        if row.status is NOT_IMPLEMENTED and row.value != ANY_OTHER
    ]
    rejected = explicit or ["__no_such_value__"]
    # ``Add(mode='gated')`` has its own explicit NotImplementedError (kept from RC1 and
    # documented in the audit); every other refusal is a ValueError naming the set.
    expected_error = (ValueError, NotImplementedError) if node_type == "Add" else ValueError
    for value in rejected:
        with pytest.raises(expected_error) as excinfo:
            build(ns, value)
        message = str(excinfo.value)
        assert parameter in message, message
        assert repr(value) in message, message
        if isinstance(excinfo.value, ValueError):
            for accepted in accepted_values(node_type, parameter):
                assert repr(accepted) in message, message


def test_generated_preamble_declares_one_constant_per_guard() -> None:
    source = render_runtime_guards()
    for guard in runtime_guards():
        assert f"{guard.constant} = (" in source
        rendered = ", ".join(repr(v) for v in guard.values)
        # A single-value tuple keeps its trailing comma.
        rendered = rendered + "," if len(guard.values) == 1 else rendered
        assert rendered in source, (guard.constant, rendered)
        # The exported runtime names the reason, not only the supported set.
        reasons_constant = guard.constant.replace("_ALLOWED_", "_REASONS_", 1)
        assert f"{reasons_constant} = {{" in source, guard.constant
        for value, reason in guard.reasons:
            assert f"{value!r}: {reason!r}" in source, (guard.constant, value)


def test_every_guard_is_wired_into_its_emitted_init() -> None:
    """A constant nobody checks would be decoration; assert the call site exists."""
    from weasellm.compiler.codegen import _PREAMBLE

    for guard in runtime_guards():
        reasons_constant = guard.constant.replace("_ALLOWED_", "_REASONS_", 1)
        needle = (
            f'_require_supported("{guard.module}", "{guard.parameter}", '
            f"{guard.parameter}, {guard.constant}, {reasons_constant})"
        )
        assert needle in _PREAMBLE, f"missing capability guard: {needle}"


def test_emitted_init_defaults_are_accepted_by_the_registry() -> None:
    """A class default the registry rejects would make every export unusable."""
    ns = _generated_ns()
    for guard in runtime_guards():
        cls = ns[guard.module]
        parameter = inspect.signature(cls.__init__).parameters[guard.parameter]
        default = parameter.default
        assert default is not inspect.Parameter.empty, (guard.module, guard.parameter)
        assert default in guard.values, (
            f"{guard.module}.{guard.parameter} defaults to {default!r}, "
            f"which is not one of {guard.values}"
        )


def test_generated_model_validation_is_wired_into_every_module() -> None:
    """A hand-edited/older blueprint fails loudly instead of degrading."""
    ns = _generated_ns()
    with pytest.raises(ValueError, match=r"mask_type='linear_attn'"):
        ns["Attention"](dim=8, n_heads=2, n_kv_heads=1, mask_type="linear_attn")
    with pytest.raises(ValueError, match=r"rope_mode='yarn'"):
        ns["Attention"](dim=8, n_heads=2, n_kv_heads=1, rope_mode="yarn")
    with pytest.raises(ValueError, match=r"attn_mode='bidirectional'"):
        ns["Attention"](dim=8, n_heads=2, n_kv_heads=1, attn_mode="bidirectional")
    # The constructor itself names the supported set.
    with pytest.raises(ValueError) as excinfo:
        ns["SDPA_Core"](mask_type="linear_attn")
    assert "causal" in str(excinfo.value) and "sliding_window" in str(excinfo.value)


def test_attention_exposes_is_causal_for_non_causal_masks() -> None:
    ns = _generated_ns()
    causal = ns["Attention"](dim=8, n_heads=2, n_kv_heads=1, mask_type="causal")
    assert causal.is_causal is True
    bidirectional = ns["Attention"](
        dim=8, n_heads=2, n_kv_heads=1, mask_type="bidirectional"
    )
    assert bidirectional.is_causal is False


# ---------------------------------------------------------------------------
# 4. GUI: NOT_IMPLEMENTED is not selectable, EXPERIMENTAL stays selectable+badged
# ---------------------------------------------------------------------------
def test_gui_never_offers_a_not_implemented_value() -> None:
    for node_type, parameter in CAPABILITIES:
        offered = set(selectable_values(node_type, parameter))
        blocked = {
            row.value
            for row in capabilities_for(node_type, parameter)
            if row.status is NOT_IMPLEMENTED
        }
        assert not (offered & blocked), (node_type, parameter, offered & blocked)


def test_inspector_combo_hides_linear_attn_and_explains_why() -> None:
    labels, mapping = inspector_mod._combo_options("Attention", "mask_type")
    values = set(mapping.values())
    assert "linear_attn" not in values
    assert {"causal", "sliding_window"} <= values
    # EXPERIMENTAL stays selectable, badged.
    assert any("bidirectional" in label and "EXPERIMENTAL" in label for label in labels)
    tooltip, summary = inspector_mod._option_notes("Attention", "mask_type")
    assert any("linear_attn" in line and "NOT_IMPLEMENTED" in line for line in tooltip)
    assert "linear_attn" in summary


def test_inspector_combo_for_add_hides_gated() -> None:
    labels, mapping = inspector_mod._combo_options("Add", "mode")
    assert set(mapping.values()) == {"add", "weighted"}
    tooltip, _ = inspector_mod._option_notes("Add", "mode")
    assert any("gated" in line for line in tooltip)


def test_inspector_uses_the_registry_for_every_enum_widget() -> None:
    # Params that used to live in the inspector's own table and still have a widget.
    for node_type, parameter in (
        ("Attention", "mask_type"),
        ("Attention", "attn_mode"),
        ("Attention", "rope_mode"),
        ("SDPA_Core", "mask_type"),
        ("SDPA_Core", "rope_mode"),
        ("Norm", "type"),
        ("MathOp", "op"),
        ("Activation", "fn"),
        ("Linear", "quant"),
        ("Repeat", "mod_scope"),
        ("LearnableParam", "init"),
        ("Scan_Core", "mode"),
    ):
        assert has_gui_enum(node_type, parameter), (node_type, parameter)


def test_diagram_attention_picker_drops_linear_attn() -> None:
    assert "linear_attn" not in diagram_mod._mask_type_choices()
    assert diagram_mod._mask_type_choices() == list(
        selectable_values("Attention", "mask_type")
    )
    assert "linear_attn" in diagram_mod._mask_type_hidden_note()


# ---------------------------------------------------------------------------
# 5. Causality labelling
# ---------------------------------------------------------------------------
def test_non_causal_values_are_marked_in_the_registry() -> None:
    marked = {(row[0], row[1], row[2]) for row in non_causal_parameters()}
    assert ("Attention", "mask_type", "bidirectional") in marked
    assert ("SDPA_Core", "mask_type", "bidirectional") in marked


def test_compiler_warns_when_a_non_causal_module_sits_on_an_lm_path() -> None:
    blueprint = _llama()
    _block_attention(blueprint).params["mask_type"] = "bidirectional"
    diagnostics = _diagnostics(blueprint)
    assert not [d for d in diagnostics if d.level == "error"], [
        d.message for d in diagnostics if d.level == "error"
    ]
    warnings = [d for d in diagnostics if d.level == "warn" and "NON-CAUSAL" in d.message]
    assert warnings, [d.message for d in diagnostics]
    assert any("attn" in d.message for d in warnings)
    assert all(d.subgraph_id == "llama_block" for d in warnings)


def test_non_causal_module_outside_an_lm_path_is_not_warned_about() -> None:
    # embedding -> attention -> logits: no output head, so the canonical LM structure
    # the compiler derives does not apply (e.g. an encoder-only graph).
    blueprint = ArchBlueprint(
        meta=ArchMeta(name="encoder"),
        global_config=_config(),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(
                    id="emb",
                    type="TokenEmbedding",
                    params={"vocab_size": 64, "dim": 32},
                ),
                NodeDef(
                    id="attn",
                    type="Attention",
                    params={
                        "dim": 32,
                        "n_heads": 4,
                        "n_kv_heads": 2,
                        "mask_type": "bidirectional",
                    },
                ),
            ],
            edges=[
                EdgeDef(id="e1", **{"from": "in:ids", "to": "emb:ids"}),
                EdgeDef(id="e2", **{"from": "emb:out", "to": "attn:x"}),
                EdgeDef(id="e3", **{"from": "attn:out", "to": "out:logits"}),
            ],
        ),
    )
    diagnostics = _diagnostics(blueprint)
    assert not [d for d in diagnostics if "NON-CAUSAL" in d.message], [
        d.message for d in diagnostics
    ]


def test_generated_source_labels_a_non_causal_module() -> None:
    blueprint = _llama()
    _block_attention(blueprint).params["mask_type"] = "bidirectional"
    dag = analyze_dag(blueprint)
    code = generate_pytorch(blueprint, dag).model_py
    assert "# NON-CAUSAL" in code


# ---------------------------------------------------------------------------
# 6. Wind Tunnel parity
# ---------------------------------------------------------------------------
def test_proxy_preserves_the_operator_parameter() -> None:
    blueprint = _llama()
    _block_attention(blueprint).params["mask_type"] = "sliding_window"
    proxy = build_proxy_blueprint(blueprint)
    attention = [
        n for n in proxy.subgraphs["llama_block"].nodes if n.type == "Attention"
    ][0]
    assert attention.params["mask_type"] == "sliding_window"


@pytest.mark.parametrize(
    ("parameter", "value"),
    [("mask_type", "linear_attn"), ("attn_mode", "bidirectional"), ("rope_mode", "yarn")],
)
def test_not_implemented_value_fails_in_both_export_paths(parameter: str, value: str) -> None:
    blueprint = _llama()
    _block_attention(blueprint).params[parameter] = value
    proxy = build_proxy_blueprint(blueprint)

    for candidate, label in ((blueprint, "full"), (proxy, "proxy")):
        with pytest.raises(ValueError) as excinfo:
            generate_pytorch(candidate, analyze_dag(candidate))
        message = str(excinfo.value)
        assert f"{parameter}={value!r}" in message, (label, message)
        assert "supported values" in message or "not implemented" in message.lower()


def test_wind_tunnel_blocker_names_the_capability_reason() -> None:
    state = AppState()
    state.blueprint = build_llama_preset()
    assert state.unsupported_operator_configuration() is None
    assert state.wind_tunnel_blocker() is None

    state.blueprint = build_llama_preset()
    for node in state.blueprint.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params["mask_type"] = "linear_attn"
    blocker = state.wind_tunnel_blocker()
    assert blocker is not None
    assert "linear_attn" in blocker
    assert "NOT_IMPLEMENTED" in blocker
    reason = lookup("Attention", "mask_type", "linear_attn").reason
    assert reason in blocker


# ---------------------------------------------------------------------------
# 7. The audit report is generated, not hand-edited
# ---------------------------------------------------------------------------
def test_audit_report_is_generated_from_the_registry() -> None:
    doc = REPO_ROOT / "docs" / "PARAMETER_AUDIT.md"
    assert doc.exists(), "docs/PARAMETER_AUDIT.md is missing"
    assert doc.read_text(encoding="utf-8") == render_audit_markdown(), (
        "docs/PARAMETER_AUDIT.md is stale; run "
        "`python scripts/render_parameter_audit.py`"
    )


def test_audit_report_covers_every_node_and_parameter() -> None:
    rendered = render_audit_markdown()
    for node_type in NODE_REGISTRY:
        assert f"### `{node_type}`" in rendered, node_type
    for row in audit_rows():
        assert f"`{row.parameter}`" in rendered
    counts = counts_by_status()
    for status, count in counts.items():
        assert f"| `{status.value}` | {count} |" in rendered


def test_audit_row_count_matches_every_registry_parameter() -> None:
    """One row per (node, default parameter), expanded per capability value."""
    expected = 0
    for node_type in NODE_REGISTRY:
        for parameter in NODE_REGISTRY[node_type].default_params:
            caps = capabilities_for(node_type, parameter)
            expected += len(caps) if caps else 1
    for node_type, parameter in CAPABILITIES:
        if parameter not in NODE_REGISTRY[node_type].default_params:
            expected += len(capabilities_for(node_type, parameter))
    rows = audit_rows()
    assert len(rows) == expected
    # Every parameter of every node type appears at least once.
    seen = {(row.node_type, row.parameter) for row in rows}
    for node_type in NODE_REGISTRY:
        for parameter in NODE_REGISTRY[node_type].default_params:
            assert (node_type, parameter) in seen, (node_type, parameter)
    # Non-default capability params (e.g. routing_mode) are present too.
    non_default = {
        (node_type, parameter)
        for node_type, parameter in CAPABILITIES
        if parameter not in NODE_REGISTRY[node_type].default_params
    }
    assert non_default, "the table should document at least one non-default parameter"
    assert non_default <= seen


# ---------------------------------------------------------------------------
# 8. Status coverage sanity (the categories are all actually used)
# ---------------------------------------------------------------------------
def test_all_five_statuses_are_exercised() -> None:
    counts = counts_by_status()
    assert counts[SUPPORTED] > 0
    assert counts[NOT_IMPLEMENTED] > 0
    assert counts[UNEXPOSED] > 0
    assert counts[INEFFECTIVE] > 0
    assert any(row.status.value == "EXPERIMENTAL" for row in all_capabilities())


def test_hidden_rows_report_a_reason() -> None:
    for node_type, parameter in CAPABILITIES:
        for row in hidden_values(node_type, parameter):
            assert row.reason, (node_type, parameter, row.value)


def test_validate_params_levels() -> None:
    issues = validate_params("Attention", {"mask_type": "linear_attn"}, node_id="a")
    assert [(i.level, i.status) for i in issues] == [("error", NOT_IMPLEMENTED)]
    issues = validate_params("Attention", {"mask_type": "bidirectional"}, node_id="a")
    assert [(i.level, i.status) for i in issues] == [("warn", lookup("Attention", "mask_type", "bidirectional").status)]
    assert validate_params("Attention", {"mask_type": "causal"}, node_id="a") == []
    # INEFFECTIVE legacy fields are accepted silently: no warning in the diagnostics panel.
    assert validate_params("Chunk", {"pad_to_multiple": True}, node_id="c") == []
    assert validate_params("Unchunk", {"source_chunk": "stale"}, node_id="u") == []
    assert validate_params("Repeat", {"param_scope": "per_layer"}, node_id="r") == []
    assert validate_params("Unchunk", {"method": "repeat"}, node_id="u") == []
    # Unexposed values are implemented; they are not diagnostics.
    assert status_of("Chunk", "method", "mean_pool") is UNEXPOSED


def test_parameter_names_are_sorted_and_unique() -> None:
    for node_type in {n for n, _p in CAPABILITIES}:
        names = parameter_names(node_type)
        assert list(names) == sorted(set(names))


def test_no_duplicate_or_missing_other_rows_invariant() -> None:
    # A closed set must list ANY_OTHER last and exactly once; an open parameter has
    # no closed notion of "unknown", so its only rows must be non-closing.
    for (node_type, parameter), rows in CAPABILITIES.items():
        others = [row for row in rows if row.value == ANY_OTHER]
        assert len(others) <= 1, (node_type, parameter)
        if others:
            assert rows[-1] is others[0], (node_type, parameter)


def test_repo_has_no_dead_reference_to_removed_enum_values() -> None:
    """A removed option must not survive in the tutorial/docs as selectable."""
    tutorial = (REPO_ROOT / "weasellm" / "ui" / "tutorial.py").read_text(encoding="utf-8")
    assert "linear_attn" not in tutorial, (
        "the tutorial still advertises the unimplemented linear_attn mask"
    )
