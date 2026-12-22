"""Explicit migrations for legacy operator parameters.

Three migrations live here:

* display-label recovery.  Some GUI revisions stored the combo's display label instead of
  its value (``mod_scope='ffn_only [EXPERIMENTAL]'``, Chinese suffixes/labels from the L2
  editor).  A label is presentation, never a parameter value.  Every closed-set parameter
  is checked: when the decoration resolves to a real registry value the stored value is
  replaced by that bare value, with a ``warn`` diagnostic.  Unknown strings are left alone
  for the normal capability error.  The badge is display-only; the registry remains the
  only source of values.

* the legacy linear-mask alias.  Before the linear attention mechanism existed the value
  was a dangling option: it fell through to a **non-causal full attention**, i.e. it
  silently computed something else.  RC2 made it a hard error.  Since the real mechanism
  now exists, the alias is *migrated*:

  - the legacy mask value becomes ``mechanism='linear'`` + ``mask_type='causal'``;
  - every rewrite is reported as a ``warn`` diagnostic (never a silent reinterpretation),
    so the GUI log, the CLI and the compiler diagnostics all name the node, the old value
    and the replacement;
  - a raw value that bypasses this migration (e.g. a JSON injection straight into
    ``generate_pytorch``) is still refused by the capability registry, with the
    replacement named in the message.

* the Mixture-of-Depths ``routing_mode`` default.  A blueprint written before the
  parameter existed (or by a preset that merely set ``mod_capacity``) carries no
  ``routing_mode``; codegen used to fall back to ``legacy``, whose full-sequence top-k
  leaks future tokens into training.  Such a node is migrated to
  ``routing_mode='causal_threshold'`` with a ``warn`` diagnostic.  An **explicit**
  ``legacy`` value is never rewritten: it gets a warning naming the leak, and the export
  and Wind Tunnel refuse it (it stays available for labelled inference experiments).

Display-label recovery is split out in :func:`canonicalize_legacy_display_labels` and runs
at **every** analysis / validation / export entry point (``resolve_blueprint``,
``infer_shapes_and_ledger``, ``assert_exportable``, ``generate_pytorch``,
``wind_tunnel_blocker`` and the GUI's export path).  That is deliberate defence in depth:
a decorated value set on a live in-memory blueprint can never reach a capability lookup
that would report it as ``NOT_IMPLEMENTED``.  The same helper also records the
``schema_version`` migration diagnostic.

The semantic migrations (the legacy linear-mask alias and the MoD default) are applied on
a **copy** by the GUI on load (so the in-memory project is upgraded and re-saving persists
it) and by the exporter (so the *proxy* - which is generated from the same blueprint - sees
the same values).  They are deliberately **not** applied inside ``resolve_blueprint``:
analysis of a raw legacy blueprint must show the loud error, not silently analyse
something else.
"""

from __future__ import annotations

from weasellm.compiler.weight_binding import BINDABLE_NODE_TYPES
from weasellm.registry.capabilities import (
    CAUSAL_MOD_ROUTING_MODES,
    DEFAULT_MOD_ROUTING_MODE,
    LEGACY_LINEAR_MASK,
    parameter_names,
    resolve_display_label,
)
from weasellm.schema import SCHEMA_VERSION, ArchBlueprint, LintDiagnostic


def _iter_graphs(blueprint: ArchBlueprint):
    yield None, blueprint.graph
    for subgraph_id, subgraph in blueprint.subgraphs.items():
        yield subgraph_id, subgraph
    for l3_id, subgraph in blueprint.l3_graphs.items():
        yield f"L3:{l3_id}", subgraph


def _mod_capacity_active(params: dict) -> bool:
    try:
        return float(params.get("mod_capacity", 1.0)) < 1.0
    except (TypeError, ValueError):
        return False


def _schema_version_warning(old_label: str, new: str) -> LintDiagnostic:
    return LintDiagnostic(
        level="warn",
        message=(
            f"schema_version {old_label} is not the current version {new!r}; "
            f"migrated to schema_version={new!r}. All parameters were kept; save the "
            "project to persist the migration (saving always writes the current "
            "schema_version)."
        ),
    )


def missing_schema_version_diagnostic() -> LintDiagnostic:
    """Warning for a project file that carried no ``schema_version`` field at all."""
    return _schema_version_warning("<missing>", SCHEMA_VERSION)


def _emit_schema_version_migration(
    blueprint: ArchBlueprint, diagnostics: list[LintDiagnostic]
) -> None:
    """Report a coerced legacy/unknown ``schema_version`` once, naming old and new."""
    migration = getattr(blueprint, "_schema_version_migration", None)
    if migration is None:
        return
    old, new = migration
    # Consume the marker: one migration warning per load/export, not once per analysis.
    blueprint._schema_version_migration = None
    diagnostics.append(_schema_version_warning(old, new))


def _canonicalize_display_labels(
    blueprint: ArchBlueprint, diagnostics: list[LintDiagnostic]
) -> None:
    for scope, graph in _iter_graphs(blueprint):
        where = f" in graph {scope!r}" if scope is not None else ""
        for node in graph.nodes:
            # First recover values that are actually display labels: a GUI badge such as
            # ``ffn_only [EXPERIMENTAL]``, a Chinese suffix or an old Chinese label must
            # never be a stored parameter value.  This runs before any dedicated rule
            # below so a decorated ``mask_type`` carrying the legacy linear-mask alias
            # is recovered to that alias and then goes through the linear-attention
            # migration.
            for parameter in parameter_names(node.type):
                if parameter not in node.params:
                    continue
                raw = node.params[parameter]
                if not isinstance(raw, str):
                    continue
                canonical = resolve_display_label(node.type, parameter, raw)
                if canonical is None or canonical == raw:
                    continue
                node.params[parameter] = canonical
                diagnostics.append(
                    LintDiagnostic(
                        node_id=node.id,
                        subgraph_id=scope,
                        level="warn",
                        message=(
                            f"{node.type} node '{node.id}'{where}: {parameter}={raw!r} "
                            "stored a GUI display label (a badge/suffix such as "
                            "'[EXPERIMENTAL]' or an old Chinese label) instead of the bare "
                            f"registry value. The badge is display-only; migrated to "
                            f"{parameter}={canonical!r}. Save the project to persist the "
                            "migration."
                        ),
                    )
                )


def canonicalize_legacy_blueprint(blueprint: ArchBlueprint) -> tuple[ArchBlueprint, list[LintDiagnostic]]:
    """Return a copy with display decorations stripped and a schema migration recorded.

    This is the shallow (value-preserving) migration only: no parameter is reinterpreted
    semantically.  The result is safe to analyse/validate, because every closed-set value
    is now the bare registry value.
    """
    canonical = blueprint.model_copy(deep=True)
    diagnostics: list[LintDiagnostic] = []
    _emit_schema_version_migration(canonical, diagnostics)
    _canonicalize_display_labels(canonical, diagnostics)
    return canonical, diagnostics


def _migrate_legacy_repeat_loop(
    blueprint: ArchBlueprint, diagnostics: list[LintDiagnostic]
) -> None:
    """Migrate legacy Repeat loop fields into the dedicated Loop node / static stack.

    * A legacy ``Repeat(mode="loop", body_layers=K, times=T, ...)`` becomes a **Loop**
      node with the same params/subgraph and the original node id (component
      ``weight_binding`` entries are preserved).
    * Legacy ``share_weights=True, inner_layers=K, times=T`` also becomes a Loop node
      with ``body_layers=K``, ``times=T`` and every bindable body component set to
      ``weight_binding={"mode": "repeat_shared"}`` (shared across passes).
    * ``share_weights=False`` (or absent) / ``mode="stack"`` becomes a static Repeat
      stack; ``inner_layers`` was ignored and is dropped, and the obsolete ``mode``
      field is removed.
    """
    # How each body subgraph is used by legacy Repeats: a subgraph shared by a
    # share_weights=True loop and a share_weights=False stack cannot carry both sharing
    # policies, so the loop gets a private clone of the body.
    legacy_refs: dict[str, list[tuple[object, bool]]] = {}
    for _scope, graph in _iter_graphs(blueprint):
        for node in graph.nodes:
            if node.type != "Repeat":
                continue
            if (
                "share_weights" not in node.params
                and "inner_layers" not in node.params
                and str(node.params.get("mode", "")) not in ("loop", "stack")
            ):
                continue
            sg_name = str(node.params.get("subgraph", ""))
            old_sw = bool(node.params.get("share_weights", False)) or str(
                node.params.get("mode", "")
            ) == "loop"
            legacy_refs.setdefault(sg_name, []).append((node, old_sw))

    for scope, graph in _iter_graphs(blueprint):
        where = f" in graph {scope!r}" if scope is not None else ""
        for node in graph.nodes:
            if node.type != "Repeat":
                continue
            params = node.params
            has_legacy = "share_weights" in params or "inner_layers" in params
            mode_field = str(params.get("mode", ""))
            if not has_legacy and mode_field not in ("loop", "stack"):
                continue
            old_sw = bool(params.get("share_weights", False)) or mode_field == "loop"
            legacy_sw_field = "share_weights" in params
            old_inner = params.get("inner_layers", 1)
            old_times = params.get("times", 1)
            if old_sw:
                # A dedicated Loop node, keeping the original node id.
                node.type = "Loop"
                params.pop("mode", None)
                params["body_layers"] = params.get("body_layers", old_inner)
                sg_name = str(params.get("subgraph", ""))
                # If any legacy stack also uses this body subgraph, give this loop its
                # own clone so marking every component repeat_shared does not change
                # the stack's unique weights.
                others = [sw for ref, sw in legacy_refs.get(sg_name, []) if ref is not node]
                if any(not sw for sw in others) and sg_name in blueprint.subgraphs:
                    base = f"{sg_name}_loop"
                    new_sg = base
                    idx = 1
                    while new_sg in blueprint.subgraphs:
                        idx += 1
                        new_sg = f"{base}_{idx}"
                    blueprint.subgraphs[new_sg] = blueprint.subgraphs[sg_name].model_copy(
                        deep=True
                    )
                    params["subgraph"] = new_sg
                    sg_name = new_sg
                sg = blueprint.subgraphs.get(sg_name)
                if sg is not None and legacy_sw_field:
                    for sn in sg.nodes:
                        if sn.type in BINDABLE_NODE_TYPES:
                            sn.params["weight_binding"] = {"mode": "repeat_shared"}
                if legacy_sw_field:
                    message = (
                        f"Repeat node '{node.id}'{where}: legacy share_weights=True, "
                        f"inner_layers={old_inner!r}, times={old_times!r} migrated to a dedicated "
                        f"Loop node (same id): body_layers={old_inner!r} (independent blocks), "
                        f"times={old_times!r} passes; every body component (Attention/FFN/Norm/...) "
                        "was set to weight_binding={'mode': 'repeat_shared'} (weights shared across "
                        "passes, unique per body layer). Save the project to persist the migration."
                    )
                else:
                    message = (
                        f"Repeat node '{node.id}'{where}: legacy mode='loop' migrated to a dedicated "
                        f"Loop node (same id) with body_layers={params.get('body_layers', 1)!r}, "
                        f"times={old_times!r}; component weight_binding entries were preserved. "
                        "Save the project to persist the migration."
                    )
            else:
                params.pop("mode", None)
                params.pop("inner_layers", None)
                message = (
                    f"Repeat node '{node.id}'{where}: legacy loop fields "
                    f"(share_weights={params.get('share_weights', False)!r}, "
                    f"inner_layers={old_inner!r}, times={old_times!r}) migrated to a static "
                    f"Repeat stack: Repeat is no longer a loop node, times={old_times!r} expands "
                    "independent layers. inner_layers was ignored by the old stack semantics and "
                    "was dropped; existing weight_binding entries (e.g. repeat_shared FFN) are "
                    "unchanged. Save the project to persist the migration."
                )
            params.pop("share_weights", None)
            params.pop("inner_layers", None)
            diagnostics.append(
                LintDiagnostic(
                    node_id=node.id,
                    subgraph_id=scope,
                    level="warn",
                    message=message,
                )
            )


def migrate_legacy_blueprint(
    blueprint: ArchBlueprint,
) -> tuple[ArchBlueprint, list[LintDiagnostic]]:
    """Return a migrated **copy** and one ``warn`` diagnostic per rewritten node."""
    migrated = blueprint.model_copy(deep=True)
    diagnostics: list[LintDiagnostic] = []
    _emit_schema_version_migration(migrated, diagnostics)
    _canonicalize_display_labels(migrated, diagnostics)
    for scope, graph in _iter_graphs(migrated):
        where = f" in graph {scope!r}" if scope is not None else ""
        for node in graph.nodes:
            if node.type in ("Attention", "SDPA_Core"):
                if str(node.params.get("mask_type", "")) != LEGACY_LINEAR_MASK:
                    continue
                previous_mechanism = node.params.get("mechanism")
                node.params["mask_type"] = "causal"
                node.params["mechanism"] = "linear"
                diagnostics.append(
                    LintDiagnostic(
                        node_id=node.id,
                        subgraph_id=scope,
                        level="warn",
                        message=(
                            f"{node.type} node '{node.id}'{where}: mask_type="
                            f"{LEGACY_LINEAR_MASK!r} is deprecated and was migrated to "
                            "mechanism='linear' + mask_type='causal' (causal linear "
                            "attention with the ELU+1 feature map). The legacy value used to "
                            "mean a non-causal full attention; it is not reinterpreted "
                            "silently - save the project to persist the migration."
                            + (
                                f" The node's explicit mechanism={previous_mechanism!r} was "
                                "replaced by 'linear' because that is what the alias asked for."
                                if previous_mechanism not in (None, "linear")
                                else ""
                            )
                        ),
                    )
                )
                continue
            if node.type not in ("Repeat", "Loop", "SwiGLU") or not _mod_capacity_active(node.params):
                continue
            mode = node.params.get("routing_mode")
            if mode is None:
                node.params["routing_mode"] = DEFAULT_MOD_ROUTING_MODE
                diagnostics.append(
                    LintDiagnostic(
                        node_id=node.id,
                        subgraph_id=scope,
                        level="warn",
                        message=(
                            f"{node.type} node '{node.id}'{where}: mod_capacity="
                            f"{node.params.get('mod_capacity')!r} had no routing_mode. The old "
                            "default 'legacy' ranks the whole sequence, so future tokens "
                            "decided which earlier tokens were processed (training-time "
                            f"leakage). Migrated to routing_mode={DEFAULT_MOD_ROUTING_MODE!r} "
                            "(strictly causal); save the project to persist it."
                        ),
                    )
                )
            elif str(mode) not in CAUSAL_MOD_ROUTING_MODES:
                diagnostics.append(
                    LintDiagnostic(
                        node_id=node.id,
                        subgraph_id=scope,
                        level="warn",
                        message=(
                            f"{node.type} node '{node.id}'{where}: routing_mode={mode!r} "
                            "leaks future tokens during training (the top-k is computed over "
                            "the whole sequence). It was kept as-is (an explicit inference-only "
                            f"experiment), but export and the Wind Tunnel refuse it; set "
                            f"routing_mode={DEFAULT_MOD_ROUTING_MODE!r} to train."
                        ),
                    )
                )
    _migrate_legacy_repeat_loop(migrated, diagnostics)
    return migrated, diagnostics
