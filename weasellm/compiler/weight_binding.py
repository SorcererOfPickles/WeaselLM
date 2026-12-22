"""Module-level weight binding resolution and validation pass (Phase 5)."""

from __future__ import annotations

from dataclasses import dataclass, field

from weasellm.schema import ArchBlueprint, LintDiagnostic, NodeDef

BINDABLE_NODE_TYPES = frozenset({"Linear", "RMSNorm", "SwiGLU", "Attention", "Repeat", "Loop"})
VALID_BINDING_MODES = frozenset({"unique", "repeat_shared", "group_shared", "explicit"})


@dataclass(frozen=True)
class BindingTarget:
    mode: str
    canonical_key: str
    target_ref: tuple[str | None, str] | None = None
    diagnostics: list[LintDiagnostic] = field(default_factory=list)


@dataclass
class WeightBindingPlan:
    bindings: dict[tuple[str | None, str], BindingTarget] = field(default_factory=dict)
    diagnostics: list[LintDiagnostic] = field(default_factory=list)

    def get(self, subgraph_id: str | None, node_id: str) -> BindingTarget | None:
        return self.bindings.get((subgraph_id, node_id))


def _node_signature(node: NodeDef, blueprint: ArchBlueprint) -> tuple:
    p = node.params
    gc = blueprint.global_config
    d_model = int(gc.d_model)
    if node.type == "Linear":
        return (
            "Linear",
            int(p.get("in_dim", d_model)),
            int(p.get("out_dim", d_model)),
            bool(p.get("bias", False)),
        )
    if node.type == "RMSNorm":
        return ("RMSNorm", int(p.get("dim", d_model)))
    if node.type == "SwiGLU":
        return (
            "SwiGLU",
            int(p.get("dim", d_model)),
            int(p.get("hidden_dim", d_model * 4)),
        )
    if node.type == "Attention":
        return (
            "Attention",
            int(p.get("dim", d_model)),
            int(p.get("n_heads", gc.n_heads)),
            int(p.get("n_kv_heads", gc.n_kv_heads)),
        )
    if node.type in ("Repeat", "Loop"):
        return (node.type, d_model)
    return (node.type,)


def _parse_bind_to(
    bind_to: str,
    current_sg: str | None,
    node_map: dict[tuple[str | None, str], NodeDef],
) -> tuple[str | None, str] | None:
    raw = bind_to.strip()
    if not raw:
        return None
    for sep in (":", "."):
        if sep in raw:
            sg_part, nid_part = raw.split(sep, 1)
            sg_key: str | None = None if sg_part in ("", "root") else sg_part
            if (sg_key, nid_part) in node_map:
                return (sg_key, nid_part)
    if (current_sg, raw) in node_map:
        return (current_sg, raw)
    if (None, raw) in node_map:
        return (None, raw)
    return None


def resolve_weight_bindings(blueprint: ArchBlueprint) -> WeightBindingPlan:
    """Resolve and validate module-level weight bindings across root and subgraphs."""
    plan = WeightBindingPlan()
    node_map: dict[tuple[str | None, str], NodeDef] = {}
    ordered_refs: list[tuple[str | None, str]] = []

    for node in blueprint.graph.nodes:
        ref = (None, node.id)
        node_map[ref] = node
        ordered_refs.append(ref)

    for sg_id, sg in blueprint.subgraphs.items():
        for node in sg.nodes:
            ref = (sg_id, node.id)
            node_map[ref] = node
            ordered_refs.append(ref)

    # First pass: group_shared owners
    group_owners: dict[str, tuple[str | None, str]] = {}
    for ref in ordered_refs:
        node = node_map[ref]
        if node.type not in BINDABLE_NODE_TYPES:
            continue
        wb = node.params.get("weight_binding")
        if not isinstance(wb, dict):
            continue
        mode = str(wb.get("mode", "unique"))
        if mode == "group_shared":
            gid = str(wb.get("group_id", "")).strip()
            if gid and gid not in group_owners:
                group_owners[gid] = ref

    # Second pass: resolve each bindable node
    for ref in ordered_refs:
        sg_id, nid = ref
        node = node_map[ref]
        if node.type not in BINDABLE_NODE_TYPES:
            continue
        wb = node.params.get("weight_binding")
        if not isinstance(wb, dict) or not wb:
            plan.bindings[ref] = BindingTarget(
                mode="unique",
                canonical_key=f"unique:{sg_id or 'root'}:{nid}",
                target_ref=ref,
            )
            continue

        mode = str(wb.get("mode", "unique"))
        if mode not in VALID_BINDING_MODES:
            diag = LintDiagnostic(
                node_id=nid,
                subgraph_id=sg_id,
                level="error",
                message=f"Invalid weight_binding mode '{mode}'",
            )
            plan.diagnostics.append(diag)
            plan.bindings[ref] = BindingTarget(
                mode="unique",
                canonical_key=f"unique:{sg_id or 'root'}:{nid}",
                target_ref=ref,
                diagnostics=[diag],
            )
            continue

        if mode == "unique":
            plan.bindings[ref] = BindingTarget(
                mode="unique",
                canonical_key=f"unique:{sg_id or 'root'}:{nid}",
                target_ref=ref,
            )
        elif mode == "repeat_shared":
            plan.bindings[ref] = BindingTarget(
                mode="repeat_shared",
                canonical_key=f"repeat:{sg_id or 'root'}:{nid}",
                target_ref=ref,
            )
        elif mode == "group_shared":
            gid = str(wb.get("group_id", "")).strip()
            if not gid:
                diag = LintDiagnostic(
                    node_id=nid,
                    subgraph_id=sg_id,
                    level="error",
                    message="group_shared weight_binding requires a non-empty group_id",
                )
                plan.diagnostics.append(diag)
                plan.bindings[ref] = BindingTarget(
                    mode="unique",
                    canonical_key=f"unique:{sg_id or 'root'}:{nid}",
                    target_ref=ref,
                    diagnostics=[diag],
                )
                continue
            owner_ref = group_owners[gid]
            owner_node = node_map[owner_ref]
            diags: list[LintDiagnostic] = []
            if _node_signature(node, blueprint) != _node_signature(owner_node, blueprint):
                diag = LintDiagnostic(
                    node_id=nid,
                    subgraph_id=sg_id,
                    level="error",
                    message=(
                        f"group_shared '{gid}' incompatible with owner '{owner_ref[1]}': "
                        f"{_node_signature(node, blueprint)} != {_node_signature(owner_node, blueprint)}"
                    ),
                )
                diags.append(diag)
                plan.diagnostics.append(diag)
            plan.bindings[ref] = BindingTarget(
                mode="group_shared",
                canonical_key=f"group:{gid}",
                target_ref=owner_ref,
                diagnostics=diags,
            )
        elif mode == "explicit":
            bind_to = str(wb.get("bind_to", "")).strip()
            target_ref = _parse_bind_to(bind_to, sg_id, node_map)
            if target_ref is None:
                diag = LintDiagnostic(
                    node_id=nid,
                    subgraph_id=sg_id,
                    level="error",
                    message=f"explicit weight_binding target '{bind_to}' not found",
                )
                plan.diagnostics.append(diag)
                plan.bindings[ref] = BindingTarget(
                    mode="unique",
                    canonical_key=f"unique:{sg_id or 'root'}:{nid}",
                    target_ref=ref,
                    diagnostics=[diag],
                )
                continue

            # Cycle detection along explicit chains
            visited: set[tuple[str | None, str]] = {ref}
            curr = target_ref
            cycle_found = False
            while True:
                if curr in visited:
                    cycle_found = True
                    break
                visited.add(curr)
                curr_node = node_map[curr]
                curr_wb = curr_node.params.get("weight_binding")
                if isinstance(curr_wb, dict) and str(curr_wb.get("mode", "unique")) == "explicit":
                    next_ref = _parse_bind_to(str(curr_wb.get("bind_to", "")), curr[0], node_map)
                    if next_ref is None:
                        break
                    curr = next_ref
                else:
                    break

            if cycle_found:
                diag = LintDiagnostic(
                    node_id=nid,
                    subgraph_id=sg_id,
                    level="error",
                    message=f"Cycle detected in explicit weight_binding chain starting at '{nid}'",
                )
                plan.diagnostics.append(diag)
                plan.bindings[ref] = BindingTarget(
                    mode="unique",
                    canonical_key=f"unique:{sg_id or 'root'}:{nid}",
                    target_ref=ref,
                    diagnostics=[diag],
                )
                continue

            root_ref = curr
            root_node = node_map[root_ref]
            diags = []
            if _node_signature(node, blueprint) != _node_signature(root_node, blueprint):
                diag = LintDiagnostic(
                    node_id=nid,
                    subgraph_id=sg_id,
                    level="error",
                    message=(
                        f"explicit weight_binding '{nid}' -> '{root_ref[1]}' incompatible: "
                        f"{_node_signature(node, blueprint)} != {_node_signature(root_node, blueprint)}"
                    ),
                )
                diags.append(diag)
                plan.diagnostics.append(diag)

            plan.bindings[ref] = BindingTarget(
                mode="explicit",
                canonical_key=f"explicit:{root_ref[0] or 'root'}:{root_ref[1]}",
                target_ref=root_ref,
                diagnostics=diags,
            )

    return plan
