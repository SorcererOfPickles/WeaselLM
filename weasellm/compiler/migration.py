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
from weasellm.schema import SCHEMA_VERSION, ArchBlueprint, EdgeDef, LintDiagnostic, NodeDef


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


def _unique_name(existing: set[str], base: str) -> str:
    name = base
    idx = 1
    while name in existing:
        idx += 1
        name = f"{base}_{idx}"
    existing.add(name)
    return name


_BODY_MOVE_KEYS = (
    "mod_capacity",
    "mod_scope",
    "routing_mode",
    "param_scope",
    "scalable",
    "weight_binding",
)
_LOOP_MOVE_KEYS = (
    "loop_norm",
    "dynamic_t",
    "bptt_steps",
    "t_mean",
    "t_min",
    "t_max",
)


def _clone_subgraph_for_body(blueprint: ArchBlueprint, sg_name: str) -> str:
    base = f"{sg_name}_loop"
    new_name = base
    idx = 1
    while new_name in blueprint.subgraphs:
        idx += 1
        new_name = f"{base}_{idx}"
    blueprint.subgraphs[new_name] = blueprint.subgraphs[sg_name].model_copy(deep=True)
    return new_name


def _split_loop_into_repeat_and_loop(
    blueprint: ArchBlueprint,
    graph,
    node: NodeDef,
    scope: str | None,
    diagnostics: list[LintDiagnostic],
    *,
    from_loop_node: bool,
    legacy_share_weights: bool,
) -> None:
    """Rewrite one body-owning Loop / legacy loop-mode Repeat.

    The old node id becomes the pure **Loop** controller (so downstream edges from
    its ``out`` stay valid); a new **Repeat** node (``<id>_body``) owns the old
    subgraph and is wired as the loop body:

        <predecessor> -> Repeat_body:x        (initial, pass 0)
        Repeat_body:out -> Loop:x
        Loop:state -> Repeat_body:x           (feedback)
        Loop:out -> <old downstream>
    """
    params = node.params
    sg_name = str(params.get("subgraph", ""))
    if sg_name not in blueprint.subgraphs:
        # Nothing meaningful to split; leave the node for normal validation.
        return
    sg = blueprint.subgraphs[sg_name]
    old_id = node.id
    old_times = params.get("times", 1)
    if from_loop_node:
        body_times = params.get("body_layers", 1)
        default_loop_norm = int(body_times) > 1 if isinstance(body_times, (int, float)) and not isinstance(body_times, bool) else False
        default_loop_norm = default_loop_norm or bool(params.get("dynamic_t", False))
    else:
        body_times = params.get("body_layers", params.get("inner_layers", 1))
        default_loop_norm = int(body_times) > 1 if isinstance(body_times, (int, float)) and not isinstance(body_times, bool) else False
        default_loop_norm = default_loop_norm or bool(params.get("dynamic_t", False))

    # If another Repeat still uses the same body subgraph, clone it for the loop
    # body so changing its loop-pass sharing bindings cannot change that stack.
    body_sg_name = sg_name
    others = [
        n
        for n in graph.nodes
        if n is not node
        and n.type == "Repeat"
        and str(n.params.get("subgraph", "")) == sg_name
    ]
    if others:
        body_sg_name = _clone_subgraph_for_body(blueprint, sg_name)
        sg = blueprint.subgraphs[body_sg_name]
    if legacy_share_weights:
        for sn in sg.nodes:
            if sn.type in BINDABLE_NODE_TYPES:
                sn.params["weight_binding"] = {"mode": "repeat_shared"}

    # --- new Repeat body node -------------------------------------------------
    existing_node_ids = {n.id for n in graph.nodes}
    body_id = _unique_name(existing_node_ids, f"{old_id}_body")
    saved_loop_fields = {
        key: params[key] for key in _LOOP_MOVE_KEYS if key in params
    }
    old_loop_norm = bool(params.get("loop_norm", default_loop_norm))
    body_params: dict = {
        "subgraph": body_sg_name,
        "times": body_times,
    }
    for key in _BODY_MOVE_KEYS:
        if key in params:
            body_params[key] = params.pop(key)
    # old loop-mode fields are not Repeat-stack fields
    for key in ("loop_norm", "dynamic_t", "bptt_steps", "t_mean", "t_min", "t_max"):
        params.pop(key, None)
    body_position = (max(0.0, float(node.position[0]) - 140.0), float(node.position[1]))
    body_node = NodeDef(
        id=body_id,
        type="Repeat",
        params=body_params,
        position=body_position,
    )

    # --- convert old node into pure Loop controller ---------------------------
    node.type = "Loop"
    loop_params: dict = {
        "times": old_times,
        "loop_norm": old_loop_norm,
    }
    loop_params.update(saved_loop_fields)
    loop_params["loop_norm"] = old_loop_norm
    node.params = loop_params

    # --- rewire edges ---------------------------------------------------------
    entry_port = str(sg.inputs[0]) if sg.inputs else "x"
    body_out_port = str(sg.outputs[0]) if sg.outputs else "out"
    old_out_port = body_out_port
    existing_edge_ids = {e.id for e in graph.edges}
    new_edges: list[EdgeDef] = []
    redirected_inputs = 0
    for edge in graph.edges:
        src_node, _, _ = edge.source.partition(":")
        dst_node, _, dst_port = edge.target.partition(":")
        if src_node == old_id and edge.source == f"{old_id}:state":
            # The old body-owning Loop's state output was an alias of out.  In the new
            # controller state is reserved for the feedback edge, so old downstream
            # state consumers are rerouted to Loop:out (the same final result).
            new_edges.append(
                EdgeDef(
                    id=edge.id,
                    **{"from": f"{old_id}:out", "to": edge.target},
                )
            )
            continue
        if dst_node == old_id:
            # Redirect old loop input(s) to the new body Repeat inputs.  The old
            # body own input was x -> body subgraph's first input; legacy Repeat
            # inputs map port-for-port.
            if from_loop_node:
                new_port = entry_port
            else:
                new_port = dst_port if dst_port in sg.inputs else entry_port
            new_id = _unique_name(
                existing_edge_ids, f"{old_id}_body_in_{redirected_inputs}"
            )
            new_edges.append(
                EdgeDef(
                    id=new_id,
                    **{"from": edge.source, "to": f"{body_id}:{new_port}"},
                )
            )
            redirected_inputs += 1
            continue
        if src_node == old_id and edge.source == f"{old_id}:{old_out_port}":
            # redirect old output port to Loop:out if it was not literally "out"
            new_edges.append(
                EdgeDef(
                    id=edge.id,
                    **{"from": f"{old_id}:out", "to": edge.target},
                )
            )
            continue
        new_edges.append(edge)

    # body Repeat -> Loop:x, Loop:state -> body entry, Loop:out already preserved.
    new_edges.append(
        EdgeDef(
            id=_unique_name(existing_edge_ids, f"{old_id}_body_out"),
            **{"from": f"{body_id}:{body_out_port}", "to": f"{old_id}:x"},
        )
    )
    new_edges.append(
        EdgeDef(
            id=_unique_name(existing_edge_ids, f"{old_id}_feedback"),
            **{"from": f"{old_id}:state", "to": f"{body_id}:{entry_port}"},
        )
    )

    # Insert the body before the Loop node for readability/topological clarity.
    idx = next((i for i, n in enumerate(graph.nodes) if n.id == old_id), len(graph.nodes))
    graph.nodes.insert(idx, body_node)
    graph.edges = new_edges
    legacy_note = ""
    if legacy_share_weights:
        legacy_note = (
            " (legacy share_weights=True set every body component repeat_shared across passes)"
        )
    elif not from_loop_node:
        legacy_note = " (legacy mode='loop' fields)"
    diagnostics.append(
        LintDiagnostic(
            node_id=old_id,
            subgraph_id=scope,
            level="warn",
            message=(
                f"{'Loop' if from_loop_node else 'Repeat'} node '{old_id}': legacy body-owning "
                f"loop{legacy_note} (subgraph={sg_name!r}, body_layers={body_times!r}, "
                f"times={old_times!r}) migrated to a Repeat body node '{body_id}' "
                f"(subgraph={body_sg_name!r}, times={body_times!r}) plus the pure Loop "
                f"controller '{old_id}' (times={old_times!r}); Loop:state feeds back into "
                f"'{body_id}:{entry_port}' and Loop:out is the final result. Component "
                "weight_binding entries were preserved. Save the project to persist the migration."
            ),
        )
    )


def _migrate_legacy_repeat_loop(
    blueprint: ArchBlueprint, diagnostics: list[LintDiagnostic]
) -> None:
    """Migrate legacy loop constructs.

    * Old body-owning ``Loop`` nodes (``subgraph`` / ``body_layers`` params) become
      Repeat(body) + Loop(controller) with the feedback wiring.
    * Legacy loop-mode ``Repeat`` (``share_weights=True`` / ``mode="loop"``) becomes
      Repeat(body) + Loop(controller); ``share_weights=True`` marks every body
      component ``repeat_shared`` across loop passes.
    * Legacy static Repeat stacks lose ``mode`` / ``inner_layers`` / ``share_weights``.
    """
    root = blueprint.graph
    # Split body-owning Loop nodes first (c1b6227 form).
    for node in [n for n in root.nodes if n.type == "Loop" and ("subgraph" in n.params or "body_layers" in n.params)]:
        _split_loop_into_repeat_and_loop(
            blueprint, root, node, None, diagnostics, from_loop_node=True, legacy_share_weights=False
        )

    # Legacy loop-mode Repeat nodes (root graph).  Only the root graph can host the
    # Loop controller; subgraph legacy loops keep the old fallback semantics.
    for node in list(root.nodes):
        if node.type != "Repeat":
            continue
        p = node.params
        has_legacy = any(k in p for k in ("share_weights", "inner_layers", "mode", "body_layers"))
        if not has_legacy:
            continue
        mode_field = str(p.get("mode", ""))
        old_sw = bool(p.get("share_weights", False)) or mode_field == "loop"
        legacy_sw_field = "share_weights" in p
        if old_sw:
            _split_loop_into_repeat_and_loop(
                blueprint,
                root,
                node,
                None,
                diagnostics,
                from_loop_node=False,
                legacy_share_weights=legacy_sw_field,
            )
            node.params.pop("mode", None)
            node.params.pop("share_weights", None)
            node.params.pop("inner_layers", None)
            node.params.pop("body_layers", None)
        else:
            p.pop("mode", None)
            p.pop("inner_layers", None)
            p.pop("share_weights", None)
            p.pop("body_layers", None)
            diagnostics.append(
                LintDiagnostic(
                    node_id=node.id,
                    subgraph_id=None,
                    level="warn",
                    message=(
                        f"Repeat node '{node.id}': legacy loop/stack fields removed; legacy loop "
                        "fields (share_weights=False / static stack) migrated to a static Repeat "
                        "stack: Repeat is now only the static expanded stack (times independent "
                        "layers). inner_layers was ignored and is dropped; existing weight_binding "
                        "entries are unchanged. Save the project to persist the migration."
                    ),
                )
            )

    # Subgraph/local legacy Repeat fields: clean up static ones; loop-mode ones in
    # subgraphs keep the legacy fallback because Loop nodes are root-graph only.
    for scope, graph in _iter_graphs(blueprint):
        if scope is None:
            continue
        for node in graph.nodes:
            if node.type != "Repeat":
                continue
            p = node.params
            mode_field = str(p.get("mode", ""))
            old_sw = bool(p.get("share_weights", False)) or mode_field == "loop"
            if old_sw:
                continue
            if any(k in p for k in ("mode", "share_weights", "inner_layers", "body_layers")):
                p.pop("mode", None)
                p.pop("inner_layers", None)
                p.pop("share_weights", None)
                p.pop("body_layers", None)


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
