"""Structural detection of Loop-controller regions in the root graph.

A ``Loop`` node is a pure loop controller: one input ``x`` (the loop body result)
and two outputs ``out`` / ``state``.  The looped region is expressed by graph
wiring, not by a subgraph on the Loop node:

* a feedback edge ``Loop:state -> <start>:<port>``,
* an external initial edge into the same ``<start>:<port>`` (pass 0),
* the loop body runs from ``<start>`` through the region to the node feeding
  ``Loop:x``,
* ``Loop:out`` feeds downstream consumers.

The analysis accepts exactly this cycle (the feedback edge).  Every other cycle
is left to the ordinary DAG cycle check.  Nested / overlapping / ambiguous loop
regions are refused with a named diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from weasellm.compiler.weight_binding import BINDABLE_NODE_TYPES
from weasellm.schema import ArchBlueprint, EdgeDef, LintDiagnostic, NodeDef


@dataclass(frozen=True)
class LoopRegion:
    loop_id: str
    times: int
    start_id: str
    start_port: str
    end_id: str
    end_port: str
    feedback_edge_id: str
    initial_edge_id: str
    initial_source: str
    body_ids: tuple[str, ...]
    body_order: tuple[str, ...]
    #: True when at least one body component is unshared across loop passes.
    hybrid: bool = False
    #: The single body node when the body is one Repeat node (hybrid supported).
    body_repeat_id: str | None = None


@dataclass
class LoopAnalysis:
    regions: dict[str, LoopRegion] = field(default_factory=dict)
    feedback_edge_ids: frozenset[str] = frozenset()
    entry_targets: frozenset[str] = frozenset()
    diagnostics: list[LintDiagnostic] = field(default_factory=list)

    def loop_for_node(self, node_id: str) -> str | None:
        for loop_id, region in self.regions.items():
            if node_id in region.body_ids:
                return loop_id
        return None

    def region_for_node(self, node_id: str) -> LoopRegion | None:
        loop_id = self.loop_for_node(node_id)
        return self.regions.get(loop_id) if loop_id else None

    @property
    def body_node_ids(self) -> frozenset[str]:
        return frozenset(
            nid for region in self.regions.values() for nid in region.body_ids
        )


def _err(node_id: str | None, message: str) -> LintDiagnostic:
    return LintDiagnostic(node_id=node_id, level="error", message=message)


def _resolve_int(value, blueprint: ArchBlueprint, default: int = 1) -> int:
    if isinstance(value, str) and value.startswith("$"):
        name = value[1:]
        if hasattr(blueprint.global_config, name):
            value = getattr(blueprint.global_config, name)
    if isinstance(value, bool):
        return default
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return default


def loop_controller_times(params: dict, blueprint: ArchBlueprint) -> int:
    return _resolve_int(params.get("times", 1), blueprint, 1)


def _component_binding_mode(node: NodeDef) -> str:
    wb = node.params.get("weight_binding")
    if isinstance(wb, dict):
        return str(wb.get("mode", "unique"))
    return "unique"


def _repeat_components(blueprint: ArchBlueprint, repeat_id: str) -> list[NodeDef]:
    node = next((n for n in blueprint.graph.nodes if n.id == repeat_id), None)
    if node is None or node.type != "Repeat":
        return []
    sg = blueprint.subgraphs.get(str(node.params.get("subgraph", "")))
    return [sn for sn in sg.nodes if sn.type in BINDABLE_NODE_TYPES] if sg else []


def _region_components(
    blueprint: ArchBlueprint, region: LoopRegion
) -> list[tuple[str | None, NodeDef]]:
    """(maybe Repeat node id, component node) pairs inside a region."""
    node_map = {n.id: n for n in blueprint.graph.nodes}
    out: list[tuple[str | None, NodeDef]] = []
    for nid in region.body_ids:
        node = node_map.get(nid)
        if node is None:
            continue
        if node.type == "Repeat":
            for sn in _repeat_components(blueprint, nid):
                out.append((nid, sn))
        elif node.type in BINDABLE_NODE_TYPES and node.type != "Loop":
            out.append((None, node))
    return out


def _assign_sharing(blueprint: ArchBlueprint, region: LoopRegion, diagnostics: list[LintDiagnostic]) -> LoopRegion:
    components = _region_components(blueprint, region)
    single_repeat = (
        region.start_id == region.end_id
        and region.start_id in {r for r in region.body_ids}
        and len(region.body_ids) == 1
        and next((n for n in blueprint.graph.nodes if n.id == region.start_id), None) is not None
        and next(n for n in blueprint.graph.nodes if n.id == region.start_id).type == "Repeat"
    )
    body_repeat_id = region.start_id if single_repeat else None
    modes: list[tuple[str | None, NodeDef, str]] = []
    for owner, node in components:
        mode = _component_binding_mode(node)
        if mode not in ("unique", "repeat_shared"):
            diagnostics.append(
                _err(
                    region.loop_id,
                    f"Loop '{region.loop_id}': body component '{node.id}' uses "
                    f"weight_binding mode {mode!r}; inside a Loop body only "
                    "'repeat_shared' (shared across passes) and 'unique' (per-pass "
                    "independent) are supported.",
                )
            )
            return LoopRegion(**{**region.__dict__, "hybrid": False, "body_repeat_id": body_repeat_id})
        modes.append((owner, node, mode))
    unique_components = [(owner, node) for owner, node, mode in modes if mode == "unique"]
    hybrid = bool(unique_components)
    if hybrid and single_repeat:
        node = next(n for n in blueprint.graph.nodes if n.id == body_repeat_id)
        sg = blueprint.subgraphs.get(str(node.params.get("subgraph", "")))
        if sg is not None and list(sg.inputs) != ["x"]:
            diagnostics.append(
                _err(
                    region.loop_id,
                    f"Loop '{region.loop_id}': per-pass-independent weight sharing on a "
                    f"single-Repeat body requires the body subgraph to have one input 'x' "
                    f"(got {list(sg.inputs)}). Set all body components to repeat_shared "
                    "or simplify the body.",
                )
            )
            hybrid = False
    elif hybrid and not single_repeat:
        names = ", ".join(node.id for _owner, node in unique_components)
        diagnostics.append(
            _err(
                region.loop_id,
                f"Loop '{region.loop_id}': per-pass-independent components ({names}) are "
                "only supported when the loop body is a single Repeat node. Mark every "
                "body component repeat_shared (shared across passes) or use one Repeat "
                "node as the body.",
            )
        )
        hybrid = False
    return LoopRegion(
        **{**region.__dict__, "hybrid": hybrid, "body_repeat_id": body_repeat_id}
    )


def analyze_loops(blueprint: ArchBlueprint) -> LoopAnalysis:
    """Detect Loop-controller regions; report structural errors as diagnostics."""
    analysis = LoopAnalysis()
    root = blueprint.graph
    node_map = {n.id: n for n in root.nodes}
    edges = list(root.edges)

    loop_nodes = [n for n in root.nodes if n.type == "Loop"]
    for sg_id, sg in blueprint.subgraphs.items():
        for n in sg.nodes:
            if n.type == "Loop":
                analysis.diagnostics.append(
                    _err(
                        n.id,
                        f"Loop '{n.id}' in subgraph '{sg_id}': Loop nodes are only "
                        "supported in the root graph (nested loops are not supported).",
                    )
                )
    for l3_id, sg in blueprint.l3_graphs.items():
        for n in sg.nodes:
            if n.type == "Loop":
                analysis.diagnostics.append(
                    _err(
                        n.id,
                        f"Loop '{n.id}' in L3 graph '{l3_id}': Loop nodes are only "
                        "supported in the root graph.",
                    )
                )

    # First pass: feedback edge / region per Loop.
    regions: dict[str, LoopRegion] = {}
    feedback_ids: set[str] = set()
    entry_targets: set[str] = set()
    for loop in loop_nodes:
        lid = loop.id
        state_edges = [e for e in edges if e.source == f"{lid}:state"]
        if len(state_edges) != 1:
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': output 'state' must connect to exactly one feedback "
                    f"edge into the loop body entry (found {len(state_edges)}). The state "
                    "port is the re-injected feedback value; connect it to the body input.",
                )
            )
            continue
        fb = state_edges[0]
        fb_dst_node, _, fb_dst_port = fb.target.partition(":")
        if fb_dst_node not in node_map or fb_dst_node == lid:
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': feedback edge '{fb.id}' must target an input port of "
                    "a root-graph body node.",
                )
            )
            continue
        x_edges = [e for e in edges if e.target == f"{lid}:x"]
        if len(x_edges) != 1:
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': input 'x' must be fed by exactly one node (the end "
                    f"of the loop body; found {len(x_edges)}).",
                )
            )
            continue
        end_edge = x_edges[0]
        end_id, _, end_port = end_edge.source.partition(":")
        if end_id not in node_map or end_id == lid:
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': input 'x' must come from a root-graph body node, got "
                    f"'{end_edge.source}'.",
                )
            )
            continue
        start_id = fb_dst_node
        start_port = fb_dst_port
        if node_map[start_id].type == "Loop" or node_map[end_id].type == "Loop":
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': nested/adjacent Loop controllers in the body are not "
                    "supported.",
                )
            )
            continue

        initial_edges = [
            e
            for e in edges
            if e.target == fb.target and e.id != fb.id
        ]
        if len(initial_edges) != 1:
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': the body input '{fb.target}' needs exactly one "
                    "external initial edge (pass 0) in addition to the Loop:state "
                    f"feedback edge (found {len(initial_edges)} initial edges).",
                )
            )
            continue
        initial = initial_edges[0]
        initial_src_node, _, _ = initial.source.partition(":")
        if initial_src_node == lid:
            analysis.diagnostics.append(
                _err(lid, f"Loop '{lid}': the initial edge cannot come from the Loop itself.")
            )
            continue

        # Region = nodes reachable from start and able to reach end, excluding all
        # Loop nodes and all feedback edges (all Loop edges are excluded here).
        loop_ids = {n.id for n in loop_nodes}
        nonloop_edges = [
            e
            for e in edges
            if e.id not in feedback_ids
            and e.source.split(":", 1)[0] not in loop_ids
            and e.target.split(":", 1)[0] not in loop_ids
        ]
        forward: set[str] = {start_id}
        changed = True
        while changed:
            changed = False
            for e in nonloop_edges:
                s, _, _ = e.source.partition(":")
                t, _, _ = e.target.partition(":")
                if s in forward and t not in forward:
                    forward.add(t)
                    changed = True
        backward: set[str] = {end_id}
        changed = True
        while changed:
            changed = False
            for e in nonloop_edges:
                s, _, _ = e.source.partition(":")
                t, _, _ = e.target.partition(":")
                if t in backward and s not in backward:
                    backward.add(s)
                    changed = True
        body_ids = forward & backward
        if start_id not in body_ids or end_id not in body_ids:
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': no canonical body path connects the feedback target "
                    f"'{start_id}' to the node feeding Loop:x ('{end_id}').",
                )
            )
            continue

        # Every edge leaving the region may only stay in the region or feed Loop:x.
        bad_exit = False
        for e in edges:
            s_node, _, _ = e.source.partition(":")
            t_node, _, _ = e.target.partition(":")
            if s_node not in body_ids:
                continue
            if e.id == fb.id:
                continue
            if t_node == lid:
                if e.target != f"{lid}:x":
                    analysis.diagnostics.append(
                        _err(
                            lid,
                            f"Loop '{lid}': body node '{s_node}' feeds unknown/unsupported "
                            f"Loop input '{e.target}'.",
                        )
                    )
                    bad_exit = True
                continue
            if t_node in body_ids:
                continue
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': body node '{s_node}' has an edge outside the loop "
                    f"region to '{e.target}'. Route the body result through Loop:out "
                    "and keep the region self-contained.",
                )
            )
            bad_exit = True
        if bad_exit:
            continue

        # Local topological order of the body region.
        region_edges = [
            e
            for e in nonloop_edges
            if e.source.split(":", 1)[0] in body_ids
            and e.target.split(":", 1)[0] in body_ids
        ]
        indeg = {nid: 0 for nid in body_ids}
        adj: dict[str, list[str]] = {nid: [] for nid in body_ids}
        for e in region_edges:
            s, _, _ = e.source.partition(":")
            t, _, _ = e.target.partition(":")
            adj[s].append(t)
            indeg[t] += 1
        queue = [nid for nid in node_map if nid in body_ids and indeg[nid] == 0]
        body_order: list[str] = []
        while queue:
            cur = queue.pop(0)
            body_order.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
        if len(body_order) != len(body_ids):
            analysis.diagnostics.append(
                _err(
                    lid,
                    f"Loop '{lid}': the loop body contains a cycle other than the "
                    "Loop:state feedback edge; only the single feedback cycle is allowed.",
                )
            )
            continue

        region = LoopRegion(
            loop_id=lid,
            times=_resolve_int(loop.params.get("times", 1), blueprint, 1),
            start_id=start_id,
            start_port=start_port,
            end_id=end_id,
            end_port=end_port,
            feedback_edge_id=fb.id,
            initial_edge_id=initial.id,
            initial_source=initial.source,
            body_ids=tuple(sorted(body_ids)),
            body_order=tuple(body_order),
        )
        region = _assign_sharing(blueprint, region, analysis.diagnostics)
        regions[lid] = region
        feedback_ids.add(fb.id)
        entry_targets.add(fb.target)

    # A Loop in a subgraph is already an error; still avoid silently dropping it.
    # Pairwise overlap / crossing checks.
    ids = list(regions)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = regions[ids[i]], regions[ids[j]]
            if set(a.body_ids) & set(b.body_ids):
                analysis.diagnostics.append(
                    _err(
                        ids[j],
                        f"Loop '{ids[j]}' and Loop '{ids[i]}': loop regions overlap/cross "
                        "(nested or interleaved loop bodies are not supported).",
                    )
                )
    # External sources into a region may not be body nodes of another region;
    # loops can only connect through Loop:out.
    all_body_ids = {nid for r in regions.values() for nid in r.body_ids}
    for r in regions.values():
        for e in edges:
            s_node, _, _ = e.source.partition(":")
            t_node, _, _ = e.target.partition(":")
            if t_node not in r.body_ids or s_node in r.body_ids:
                continue
            if s_node in ("in", r.loop_id):
                continue
            if s_node in all_body_ids:
                analysis.diagnostics.append(
                    _err(
                        r.loop_id,
                        f"Loop '{r.loop_id}': external edge '{e.id}' reads '{e.source}' "
                        "from another loop body; read that loop's Loop:out instead "
                        "(nested/crossing loop bodies are not supported).",
                    )
                )

    analysis.regions = regions
    analysis.feedback_edge_ids = frozenset(feedback_ids)
    analysis.entry_targets = frozenset(entry_targets)
    return analysis


def edge_source_expr(source: str) -> str:
    """Generated-forward expression for an edge endpoint 'node:port' / 'in:port'."""
    from weasellm.compiler.codegen import _safe_ident

    node, _, port = source.partition(":")
    if node == "in":
        return _safe_ident(port)
    return f"v_{_safe_ident(node)}_{_safe_ident(port)}"
