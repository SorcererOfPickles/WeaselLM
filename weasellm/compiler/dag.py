"""DAG cycle detection, Kahn topological sort, and authoritative layer depth counting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from weasellm.compiler.loop_regions import LoopAnalysis, LoopRegion, analyze_loops
from weasellm.compiler.loop_semantics import node_loop_spec, repeat_spec
from weasellm.registry.nodes import resolve_node_ports
from weasellm.schema import ArchBlueprint, EdgeDef, LintDiagnostic, NodeDef


@dataclass
class CompiledDAG:
    """Topologically sorted node orders for root graph and subgraphs plus residual depth.

    Two depths, both explicit:

    * ``total_residual_layers`` -- **physical** depth: the number of distinct residual
      stages the graph owns.  A Loop controller repeats the body region but owns no
      extra stages; the body nodes count once.
    * ``execution_residual_layers`` -- **execution** depth: the number of residual
      stages actually executed per forward.  A Loop region's body counts ``times``
      times.

    A static Repeat stack owns ``times`` distinct layers; legacy loop-mode Repeat
    semantics (``share_weights``) remain readable through :func:`repeat_spec`.
    """

    root_order: list[str]
    subgraph_orders: dict[str, list[str]]
    total_residual_layers: int
    execution_residual_layers: int
    diagnostics: list[LintDiagnostic]
    loop_regions: dict[str, LoopRegion] = field(default_factory=dict)
    loop_feedback_edge_ids: frozenset[str] = frozenset()
    loop_entry_targets: frozenset[str] = frozenset()


def _kahn_sort(
    nodes: list[NodeDef],
    edges: list[EdgeDef],
    diagnostics: list[LintDiagnostic],
    subgraph_id: str | None = None,
) -> list[str]:
    node_ids = [n.id for n in nodes]
    node_set = set(node_ids)
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    indeg: dict[str, int] = {nid: 0 for nid in node_ids}

    for edge in edges:
        src_node = edge.source.split(":", 1)[0]
        dst_node = edge.target.split(":", 1)[0]
        if src_node == "in" or dst_node == "out":
            continue
        if src_node not in node_set or dst_node not in node_set:
            diagnostics.append(
                LintDiagnostic(
                    edge_id=edge.id,
                    subgraph_id=subgraph_id,
                    level="error",
                    message=f"Edge '{edge.id}' references unknown node ('{src_node}' -> '{dst_node}')",
                )
            )
            continue
        adj[src_node].append(dst_node)
        indeg[dst_node] += 1

    q: deque[str] = deque(nid for nid in node_ids if indeg[nid] == 0)
    order: list[str] = []

    while q:
        curr = q.popleft()
        order.append(curr)
        for nxt in adj[curr]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    if len(order) != len(node_ids):
        diagnostics.append(
            LintDiagnostic(
                subgraph_id=subgraph_id,
                level="error",
                message="Cycle detected in graph",
            )
        )

    return order


def _check_subgraph_cycles(blueprint: ArchBlueprint, diagnostics: list[LintDiagnostic]) -> None:
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited

    def dfs(sg_id: str) -> None:
        st = state.get(sg_id, 0)
        if st == 1:
            diagnostics.append(
                LintDiagnostic(
                    subgraph_id=sg_id,
                    level="error",
                    message=f"Recursive subgraph cycle involving '{sg_id}'",
                )
            )
            return
        if st == 2 or sg_id not in blueprint.subgraphs:
            return
        state[sg_id] = 1
        for node in blueprint.subgraphs[sg_id].nodes:
            if node.type == "Repeat":
                target_sg = str(node.params.get("subgraph", ""))
                if target_sg:
                    dfs(target_sg)
        state[sg_id] = 2

    for sg_id in blueprint.subgraphs:
        if state.get(sg_id, 0) == 0:
            dfs(sg_id)


def _numeric_int(value, default: int = 1) -> int:
    """Best-effort integer for a param that the inspector may have stored as text.

    The inspector writes free-text params as ``str``; a ``times`` value typed as "2"
    used to be read as 1 here even though codegen did ``int("2") == 2``.  That made
    the reported execution depth (and the residual-init scale derived from it) wrong
    for a hand-built project.  ``$vars`` are resolved before this runs; if one is not
    resolved, fall back to the default exactly as before.
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def _count_residual_layers(
    nodes: list[NodeDef],
    blueprint: ArchBlueprint,
    visited: set[str] | None = None,
    regions: dict[str, LoopRegion] | None = None,
    apply_regions: bool = False,
) -> int:
    if visited is None:
        visited = set()
    if regions is None:
        regions = {}
    total = 0
    root_map = {n.id: n for n in blueprint.graph.nodes}
    body_owner: dict[str, str] = {}
    if apply_regions:
        for lid, region in regions.items():
            for nid in region.body_ids:
                body_owner[nid] = lid
    for node in nodes:
        if apply_regions and node.id in body_owner:
            continue
        if node.type == "Loop":
            region = regions.get(node.id) if apply_regions else None
            if region is not None:
                body_nodes = [root_map[nid] for nid in region.body_order if nid in root_map]
                total += max(
                    1,
                    _count_residual_layers(
                        body_nodes, blueprint, visited, regions, apply_regions=False
                    ),
                )
            continue
        if node.type == "Repeat":
            sg_id = str(node.params.get("subgraph", ""))
            spec = repeat_spec(node.params, blueprint)
            phys_count = max(1, spec.physical_count)
            if sg_id in blueprint.subgraphs and sg_id not in visited:
                inner = _count_residual_layers(
                    blueprint.subgraphs[sg_id].nodes,
                    blueprint,
                    visited | {sg_id},
                    regions,
                    apply_regions=False,
                )
                total += phys_count * max(1, inner)
            else:
                total += phys_count
    return total


def _count_execution_layers(
    nodes: list[NodeDef],
    blueprint: ArchBlueprint,
    visited: set[str] | None = None,
    regions: dict[str, LoopRegion] | None = None,
    apply_regions: bool = False,
) -> int:
    """Residual stages executed per forward, with Loop regions and Repeats expanded."""
    if visited is None:
        visited = set()
    if regions is None:
        regions = {}
    total = 0
    root_map = {n.id: n for n in blueprint.graph.nodes}
    body_owner: dict[str, str] = {}
    if apply_regions:
        for lid, region in regions.items():
            for nid in region.body_ids:
                body_owner[nid] = lid
    for node in nodes:
        if apply_regions and node.id in body_owner:
            continue
        if node.type == "Loop":
            region = regions.get(node.id) if apply_regions else None
            if region is not None:
                body_nodes = [root_map[nid] for nid in region.body_order if nid in root_map]
                inner = _count_execution_layers(
                    body_nodes, blueprint, visited, regions, apply_regions=False
                )
                total += max(1, region.times) * max(1, inner)
            continue
        if node.type == "Repeat":
            sg_id = str(node.params.get("subgraph", ""))
            spec = repeat_spec(node.params, blueprint)
            exec_count = max(1, spec.execution_count)
            if sg_id in blueprint.subgraphs and sg_id not in visited:
                inner = _count_execution_layers(
                    blueprint.subgraphs[sg_id].nodes,
                    blueprint,
                    visited | {sg_id},
                    regions,
                    apply_regions=False,
                )
                total += exec_count * max(1, inner)
            else:
                total += exec_count
    return total


def _check_port_connections(blueprint: ArchBlueprint, diagnostics: list[LintDiagnostic]) -> None:
    """Flag nodes whose declared input ports (and graph outputs) have no incoming edge.

    Codegen indexes edges by ``node:port`` and would raise a bare KeyError later, so a
    half-wired graph (e.g. a node just dropped on the canvas) must fail as a lint error.

    As of RC2 this also validates the *names* of the ports an edge uses.  An edge into
    a port that does not exist on the node (``embed:zzz``) used to be accepted by the
    DAG check, then silently ignored by codegen while the genuine input port was fed
    by something else -- or crashed with an unhelpful KeyError.  It is now an explicit
    diagnostic that names the edge, the port, and the valid alternatives.
    """

    def check(
        nodes: list[NodeDef],
        edges: list[EdgeDef],
        inputs: list[str],
        outputs: list[str],
        sg_id: str | None,
    ) -> None:
        node_map = {n.id: n for n in nodes}
        for edge in edges:
            src_node, _, src_port = edge.source.partition(":")
            dst_node, _, dst_port = edge.target.partition(":")
            if not src_port or not dst_port:
                diagnostics.append(
                    LintDiagnostic(
                        edge_id=edge.id,
                        subgraph_id=sg_id,
                        level="error",
                        message=(
                            f"Edge '{edge.id}' is not a 'node:port' endpoint "
                            f"('{edge.source}' -> '{edge.target}')"
                        ),
                    )
                )
                continue
            if src_node == "in":
                if src_port not in inputs:
                    diagnostics.append(
                        LintDiagnostic(
                            edge_id=edge.id,
                            subgraph_id=sg_id,
                            level="error",
                            message=(
                                f"Edge '{edge.id}' reads unknown graph input '{src_port}' "
                                f"(valid: {', '.join(inputs) or 'none'})"
                            ),
                        )
                    )
            elif src_node in node_map:
                try:
                    _, out_ports = resolve_node_ports(node_map[src_node], blueprint.subgraphs)
                except Exception:  # noqa: BLE001 - a broken node is reported elsewhere
                    out_ports = ()
                if src_port not in out_ports:
                    diagnostics.append(
                        LintDiagnostic(
                            edge_id=edge.id,
                            node_id=src_node,
                            subgraph_id=sg_id,
                            level="error",
                            message=(
                                f"Edge '{edge.id}' reads unknown output port "
                                f"'{src_node}:{src_port}' "
                                f"(valid: {', '.join(out_ports) or 'none'})"
                            ),
                        )
                    )
            if dst_node == "out":
                if dst_port not in outputs:
                    diagnostics.append(
                        LintDiagnostic(
                            edge_id=edge.id,
                            subgraph_id=sg_id,
                            level="error",
                            message=(
                                f"Edge '{edge.id}' writes unknown graph output '{dst_port}' "
                                f"(valid: {', '.join(outputs) or 'none'})"
                            ),
                        )
                    )
            elif dst_node in node_map:
                try:
                    in_ports, _ = resolve_node_ports(node_map[dst_node], blueprint.subgraphs)
                except Exception:  # noqa: BLE001
                    in_ports = ()
                if dst_port not in in_ports:
                    diagnostics.append(
                        LintDiagnostic(
                            edge_id=edge.id,
                            node_id=dst_node,
                            subgraph_id=sg_id,
                            level="error",
                            message=(
                                f"Edge '{edge.id}' targets unknown input port "
                                f"'{dst_node}:{dst_port}' "
                                f"(valid: {', '.join(in_ports) or 'none'})"
                            ),
                        )
                    )
        # Existing completeness check: every declared input and graph output is fed.
        targets = {e.target for e in edges}
        for node in nodes:
            in_ports, _ = resolve_node_ports(node, blueprint.subgraphs)
            for port in in_ports:
                if f"{node.id}:{port}" not in targets:
                    diagnostics.append(
                        LintDiagnostic(
                            node_id=node.id,
                            subgraph_id=sg_id,
                            level="error",
                            message=(
                                f"Node '{node.id}' ({node.type}) has no connection into its "
                                f"'{port}' input port"
                            ),
                        )
                    )
        for out_port in outputs:
            if f"out:{out_port}" not in targets:
                diagnostics.append(
                    LintDiagnostic(
                        subgraph_id=sg_id,
                        level="error",
                        message=f"Graph output '{out_port}' is not connected to any node",
                    )
                )

    check(
        blueprint.graph.nodes,
        blueprint.graph.edges,
        blueprint.graph.inputs,
        blueprint.graph.outputs,
        None,
    )
    for sg_id, sg in blueprint.subgraphs.items():
        check(sg.nodes, sg.edges, sg.inputs, sg.outputs, sg_id)
    for l3_id, l3_sg in blueprint.l3_graphs.items():
        check(l3_sg.nodes, l3_sg.edges, l3_sg.inputs, l3_sg.outputs, f"L3:{l3_id}")


def analyze_dag(blueprint: ArchBlueprint) -> CompiledDAG:
    """Validate acyclicity (including Repeat subgraph calls) and compute topological order."""
    diagnostics: list[LintDiagnostic] = []
    loop_analysis: LoopAnalysis = analyze_loops(blueprint)
    diagnostics.extend(loop_analysis.diagnostics)
    _check_subgraph_cycles(blueprint, diagnostics)
    _check_port_connections(blueprint, diagnostics)

    subgraph_orders: dict[str, list[str]] = {}
    for sg_id, sg in blueprint.subgraphs.items():
        subgraph_orders[sg_id] = _kahn_sort(sg.nodes, sg.edges, diagnostics, subgraph_id=sg_id)

    # The Loop:state feedback edges are the only allowed cycle; topological order and
    # shape/codegen flow ignore them (the initial edge supplies the body input on pass 0).
    root_edges = [
        e
        for e in blueprint.graph.edges
        if e.id not in loop_analysis.feedback_edge_ids
    ]
    root_order = _kahn_sort(blueprint.graph.nodes, root_edges, diagnostics, subgraph_id=None)
    total_layers = max(
        1,
        _count_residual_layers(
            blueprint.graph.nodes, blueprint, regions=loop_analysis.regions, apply_regions=True
        ),
    )
    execution_layers = max(
        1,
        _count_execution_layers(
            blueprint.graph.nodes, blueprint, regions=loop_analysis.regions, apply_regions=True
        ),
    )

    return CompiledDAG(
        root_order=root_order,
        subgraph_orders=subgraph_orders,
        total_residual_layers=total_layers,
        execution_residual_layers=execution_layers,
        diagnostics=diagnostics,
        loop_regions=loop_analysis.regions,
        loop_feedback_edge_ids=loop_analysis.feedback_edge_ids,
        loop_entry_targets=loop_analysis.entry_targets,
    )
