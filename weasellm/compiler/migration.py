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
)
_LOOP_MOVE_KEYS = (
    "loop_norm",
    "dynamic_t",
    "bptt_steps",
    "t_mean",
    "t_min",
    "t_max",
)

#: Structural nodes with no trainable component parameters (same set as the Loop
#: region analysis); they are never weight-sharing components.
_STRUCTURAL_NODE_TYPES = frozenset(
    {
        "Add",
        "Split",
        "Concat",
        "Reshape",
        "Permute",
        "MathOp",
        "Activation",
        "RoPE",
        "MTP",
        "TokenEmbedding",
        "Loop",
        "Repeat",
    }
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


def _derive_loop_sharing_from_components(
    components: list[NodeDef],
    *,
    loop_id: str,
    legacy_all_shared: bool,
    diagnostics: list[LintDiagnostic],
    body_nodes: list[NodeDef] | None = None,
) -> dict[str, bool]:
    """Map legacy body-component weight modes to Loop-owned switches and strip them.

    Old blueprints encoded across-pass sharing on each body component's
    ``weight_binding`` (``repeat_shared`` = shared across passes, ``unique`` /
    absent = per-pass).  The new Loop owns ``share_attention`` / ``share_ffn`` /
    ``share_norm``; grouping is per component type.  Repeat layers become
    independent.  Mixed modes inside a group and non-group components are reported
    explicitly, never silently reinterpreted.
    """
    from weasellm.compiler.loop_regions import (
        component_binding_mode,
        component_sharing_group,
    )

    groups: dict[str, list[tuple[NodeDef, str]]] = {
        "attention": [],
        "ffn": [],
        "norm": [],
        "other": [],
    }
    explicit_ids: set[str] = set()
    for sn in components:
        if sn.type in _STRUCTURAL_NODE_TYPES:
            continue
        group = component_sharing_group(sn.type)
        mode = component_binding_mode(sn)
        if "weight_binding" in sn.params and sn.params.get("weight_binding") is not None:
            explicit_ids.add(sn.id)
        groups[group].append((sn, mode))

    switches = {"attention": True, "ffn": True, "norm": True}
    if legacy_all_shared:
        # Legacy share_weights=True meant every component was shared across passes.
        for group in ("attention", "ffn", "norm"):
            entries = groups[group]
            conflicting = [
                (sn, mode)
                for sn, mode in entries
                if sn.id in explicit_ids and mode == "unique"
            ]
            if conflicting:
                detail = ", ".join(f"{sn.id}:{mode}" for sn, mode in conflicting)
                diagnostics.append(
                    LintDiagnostic(
                        node_id=loop_id,
                        level="warn",
                        message=(
                            f"Loop '{loop_id}': legacy share_weights=True ignored explicit "
                            f"unique weight_binding on ({detail}); every body component is "
                            f"shared across passes in the new model (share_{group}=True)."
                        ),
                    )
                )
    else:
        for group in ("attention", "ffn", "norm"):
            entries = groups[group]
            if not entries:
                switches[group] = True
                continue
            shared_flags = [mode != "unique" for _sn, mode in entries]
            switches[group] = all(shared_flags)
            if any(shared_flags) and not all(shared_flags):
                detail = ", ".join(f"{sn.id}:{mode}" for sn, mode in entries)
                diagnostics.append(
                    LintDiagnostic(
                        node_id=loop_id,
                        level="warn",
                        message=(
                            f"Loop '{loop_id}': mixed across-pass weight modes in the "
                            f"{group} group ({detail}); the Loop-level switch cannot "
                            f"represent per-node mixing, so share_{group}=False "
                            "(per-pass copies for the whole group). Components that were "
                            "repeat_shared in this group now have per-pass copies; save "
                            "the project to persist the migration."
                        ),
                    )
                )

    other_explicit = [
        (sn, mode)
        for sn, mode in groups["other"]
        if sn.id in explicit_ids
    ]
    if other_explicit:
        detail = ", ".join(f"{sn.id}:{mode}" for sn, mode in other_explicit)
        unique_other = any(mode == "unique" for _sn, mode in other_explicit)
        diagnostics.append(
            LintDiagnostic(
                node_id=loop_id,
                level="warn",
                message=(
                    f"Loop '{loop_id}': weight_binding on non-Attention/FFN/Norm "
                    f"component(s) ({detail}) cannot be represented by the Loop-level "
                    "switches; in the new Loop model all other components are shared "
                    "across passes"
                    + (
                        " (their unique mode is now shared; parameter count decreases)."
                        if unique_other
                        else "."
                    )
                    + " Save the project to persist the migration."
                ),
            )
        )

    # Strip across-pass weight_binding from the body so Repeat layers are independent
    # and the Loop switches are the single source of truth.
    for sn in components:
        if "weight_binding" in sn.params:
            sn.params.pop("weight_binding", None)
    for bn in body_nodes or []:
        if "weight_binding" in bn.params and bn.params.get("weight_binding") is not None:
            diagnostics.append(
                LintDiagnostic(
                    node_id=loop_id,
                    level="warn",
                    message=(
                        f"Loop '{loop_id}': chain/Repeat node '{bn.id}' carried a "
                        "weight_binding; across-pass sharing is Loop-owned and Repeat "
                        "layers are independent, so it was removed."
                    ),
                )
            )
        bn.params.pop("weight_binding", None)
    return switches


def _format_loop_switches(switches: dict[str, bool]) -> str:
    return ", ".join(
        f"{key}={bool(switches[group])}"
        for group, key in (
            ("attention", "share_attention"),
            ("ffn", "share_ffn"),
            ("norm", "share_norm"),
        )
    )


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

    # Old across-pass sharing lived on each body component's weight_binding (or
    # implicitly all-shared with legacy share_weights=True).  Move that decision to
    # the Loop controller's share_* switches and leave the Repeat layers independent.
    old_node_binding = params.get("weight_binding")
    sharing_switches = _derive_loop_sharing_from_components(
        sg.nodes,
        loop_id=old_id,
        legacy_all_shared=legacy_share_weights,
        diagnostics=diagnostics,
    )
    if old_node_binding is not None:
        diagnostics.append(
            LintDiagnostic(
                node_id=old_id,
                level="warn",
                message=(
                    f"{'Loop' if from_loop_node else 'Repeat'} node '{old_id}': "
                    "node-level weight_binding removed; across-pass sharing is controlled "
                    f"by the Loop controller switches ({_format_loop_switches(sharing_switches)})."
                ),
            )
        )
        params.pop("weight_binding", None)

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
        "share_attention": sharing_switches["attention"],
        "share_ffn": sharing_switches["ffn"],
        "share_norm": sharing_switches["norm"],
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
                f"'{body_id}:{entry_port}' and Loop:out is the final result. Across-pass "
                f"sharing migrated from body weight_binding to Loop switches "
                f"({_format_loop_switches(sharing_switches)}); body weight_binding was "
                "removed and the Repeat layers are independent. Save the project to persist "
                "the migration."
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

    _migrate_loop_controller_sharing(blueprint, diagnostics)


def _migrate_loop_controller_sharing(
    blueprint: ArchBlueprint, diagnostics: list[LintDiagnostic]
) -> None:
    """Migrate b9e9eef-style Loop controllers whose body components carry weight_binding.

    Old Loop controllers (no ``share_*`` params) encoded across-pass sharing via body
    component ``weight_binding`` (``repeat_shared`` = across passes, ``unique`` /
    absent = per-pass).  Rewrite that to Loop-owned switches, strip the body bindings
    and leave the Repeat layers independent.  New-style Loop nodes already have
    ``share_*`` params and are left untouched; explicit body bindings there are refused
    by the loop-region analysis instead of being silently reinterpreted.
    """
    from weasellm.compiler.loop_regions import (
        LOOP_SHARE_KEY_ORDER,
        analyze_loops,
        region_components,
    )

    root = blueprint.graph
    node_map = {n.id: n for n in root.nodes}
    analysis = analyze_loops(blueprint)
    for node in list(root.nodes):
        if node.type != "Loop":
            continue
        if any(key in node.params for key in LOOP_SHARE_KEY_ORDER):
            continue
        region = analysis.regions.get(node.id)
        if region is None:
            continue
        region_body = set(region.body_ids)
        # If a non-loop Repeat stack also uses a body subgraph, give the loop body a
        # private clone before stripping bindings so cross-layer sharing outside the
        # loop is untouched.
        outside_repeats = [
            n for n in root.nodes if n.type == "Repeat" and n.id not in region_body
        ]
        for bid in region.body_order:
            bn = node_map.get(bid)
            if bn is None or bn.type != "Repeat":
                continue
            sg_name = str(bn.params.get("subgraph", ""))
            if sg_name in blueprint.subgraphs and any(
                str(r.params.get("subgraph", "")) == sg_name for r in outside_repeats
            ):
                bn.params["subgraph"] = _clone_subgraph_for_body(blueprint, sg_name)
        components = [sn for _owner, sn in region_components(blueprint, region)]
        body_nodes = [
            node_map[bid]
            for bid in region.body_order
            if bid in node_map and node_map[bid].type == "Repeat"
        ]
        has_explicit = any(
            "weight_binding" in sn.params and sn.params.get("weight_binding") is not None
            for sn in [*components, *body_nodes]
        )
        if not has_explicit:
            # A binding-free old Loop has no encoded across-pass decision to migrate;
            # leave the new Loop defaults (sharing ON) in place.
            continue
        switches = _derive_loop_sharing_from_components(
            components,
            loop_id=node.id,
            legacy_all_shared=False,
            diagnostics=diagnostics,
            body_nodes=body_nodes,
        )
        node.params.update(
            {
                "share_attention": switches["attention"],
                "share_ffn": switches["ffn"],
                "share_norm": switches["norm"],
            }
        )
        diagnostics.append(
            LintDiagnostic(
                node_id=node.id,
                level="warn",
                message=(
                    f"Loop controller '{node.id}': across-pass weight sharing was encoded "
                    "on body component weight_binding; migrated to Loop-owned switches "
                    f"({_format_loop_switches(switches)}). Body weight_binding entries were "
                    "removed and the Repeat layers are independent. Save the project to "
                    "persist the migration."
                ),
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
