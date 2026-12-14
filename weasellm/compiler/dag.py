"""DAG cycle detection, Kahn topological sort, and authoritative layer depth counting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from weasellm.registry.nodes import resolve_node_ports
from weasellm.schema import ArchBlueprint, EdgeDef, LintDiagnostic, NodeDef


@dataclass
class CompiledDAG:
    """Topologically sorted node orders for root graph and subgraphs plus residual depth.

    Two depths, both explicit:

    * ``total_residual_layers`` -- **physical** depth: the number of distinct residual
      stages the graph owns.  A fully-tied loop (1 block executed N times) is depth 1.
    * ``execution_residual_layers`` -- **execution** depth: the number of residual
      stages actually executed per forward.  The same tied loop is depth N.

    They differ exactly when a ``Repeat`` executes its subgraph more than it owns it
    (``times``/``inner_layers``).  Parameter counts follow the physical depth, FLOPs and
    the residual-init scale follow the execution depth.
    """

    root_order: list[str]
    subgraph_orders: dict[str, list[str]]
    total_residual_layers: int
    execution_residual_layers: int
    diagnostics: list[LintDiagnostic]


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
) -> int:
    if visited is None:
        visited = set()
    total = 0
    for node in nodes:
        if node.type == "Repeat":
            sg_id = str(node.params.get("subgraph", ""))
            times = _numeric_int(node.params.get("times", 1), 1)
            inner_layers = _numeric_int(node.params.get("inner_layers", 1), 1)
            # For weight-shared loops, physical unique depth is inner_layers (not loop count T)
            phys_count = max(1, inner_layers) if bool(node.params.get("share_weights", False)) else times
            if sg_id in blueprint.subgraphs and sg_id not in visited:
                inner = _count_residual_layers(
                    blueprint.subgraphs[sg_id].nodes,
                    blueprint,
                    visited | {sg_id},
                )
                total += phys_count * max(1, inner)
            else:
                total += phys_count
    return total


def _count_execution_layers(
    nodes: list[NodeDef],
    blueprint: ArchBlueprint,
    visited: set[str] | None = None,
) -> int:
    """Residual stages executed per forward, with every Repeat fully expanded.

    A ``Repeat`` executes its subgraph ``times`` times; when weights are shared and
    ``inner_layers > 1`` it executes that many distinct blocks per iteration, so the
    execution count is ``times * inner_layers``.  Nested repeats multiply the same way.
    """
    if visited is None:
        visited = set()
    total = 0
    for node in nodes:
        if node.type != "Repeat":
            continue
        sg_id = str(node.params.get("subgraph", ""))
        times = max(1, _numeric_int(node.params.get("times", 1), 1))
        inner_layers = max(1, _numeric_int(node.params.get("inner_layers", 1), 1))
        exec_count = times * (inner_layers if bool(node.params.get("share_weights", False)) else 1)
        if sg_id in blueprint.subgraphs and sg_id not in visited:
            inner = _count_execution_layers(
                blueprint.subgraphs[sg_id].nodes,
                blueprint,
                visited | {sg_id},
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
    _check_subgraph_cycles(blueprint, diagnostics)
    _check_port_connections(blueprint, diagnostics)

    subgraph_orders: dict[str, list[str]] = {}
    for sg_id, sg in blueprint.subgraphs.items():
        subgraph_orders[sg_id] = _kahn_sort(sg.nodes, sg.edges, diagnostics, subgraph_id=sg_id)

    root_order = _kahn_sort(blueprint.graph.nodes, blueprint.graph.edges, diagnostics, subgraph_id=None)
    total_layers = max(1, _count_residual_layers(blueprint.graph.nodes, blueprint))
    execution_layers = max(1, _count_execution_layers(blueprint.graph.nodes, blueprint))

    return CompiledDAG(
        root_order=root_order,
        subgraph_orders=subgraph_orders,
        total_residual_layers=total_layers,
        execution_residual_layers=execution_layers,
        diagnostics=diagnostics,
    )
