"""DAG cycle detection, Kahn topological sort, and authoritative layer depth counting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from archloom.schema import ArchBlueprint, EdgeDef, LintDiagnostic, NodeDef


@dataclass
class CompiledDAG:
    """Topologically sorted node orders for root graph and subgraphs plus residual depth."""

    root_order: list[str]
    subgraph_orders: dict[str, list[str]]
    total_residual_layers: int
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
            times_raw = node.params.get("times", 1)
            times = int(times_raw) if isinstance(times_raw, (int, float)) and not isinstance(times_raw, bool) else 1
            if sg_id in blueprint.subgraphs and sg_id not in visited:
                inner = _count_residual_layers(
                    blueprint.subgraphs[sg_id].nodes,
                    blueprint,
                    visited | {sg_id},
                )
                total += times * max(1, inner)
            else:
                total += times
    return total


def analyze_dag(blueprint: ArchBlueprint) -> CompiledDAG:
    """Validate acyclicity (including Repeat subgraph calls) and compute topological order."""
    diagnostics: list[LintDiagnostic] = []
    _check_subgraph_cycles(blueprint, diagnostics)

    subgraph_orders: dict[str, list[str]] = {}
    for sg_id, sg in blueprint.subgraphs.items():
        subgraph_orders[sg_id] = _kahn_sort(sg.nodes, sg.edges, diagnostics, subgraph_id=sg_id)

    root_order = _kahn_sort(blueprint.graph.nodes, blueprint.graph.edges, diagnostics, subgraph_id=None)
    total_layers = max(1, _count_residual_layers(blueprint.graph.nodes, blueprint))

    return CompiledDAG(
        root_order=root_order,
        subgraph_orders=subgraph_orders,
        total_residual_layers=total_layers,
        diagnostics=diagnostics,
    )
