"""Explicit migrations for legacy operator parameters.

The only migration today is the legacy linear-mask alias.  Before the linear attention
mechanism existed the value was a dangling option: it fell through to a **non-causal
full attention**, i.e. it silently computed something else.  RC2 made it a hard error.
Since the real mechanism now exists, the alias is *migrated*:

* the legacy mask value becomes ``mechanism='linear'`` + ``mask_type='causal'``;
* every rewrite is reported as a ``warn`` diagnostic (never a silent reinterpretation),
  so the GUI log, the CLI and the compiler diagnostics all name the node, the old value
  and the replacement;
* a raw value that bypasses this migration (e.g. a JSON injection straight into
  ``generate_pytorch``) is still refused by the capability registry, with the
  replacement named in the message.

The migration is applied by the GUI on load (so the in-memory project is upgraded and
re-saving persists it) and by the exporter (so the *proxy* - which is generated from the
same blueprint - sees the same mechanism).  It is deliberately **not** applied inside
``resolve_blueprint``: analysis of a raw legacy blueprint must show the loud error, not
silently analyse something else.
"""

from __future__ import annotations

from weasellm.registry.capabilities import LEGACY_LINEAR_MASK
from weasellm.schema import ArchBlueprint, LintDiagnostic


def _iter_graphs(blueprint: ArchBlueprint):
    yield None, blueprint.graph
    for subgraph_id, subgraph in blueprint.subgraphs.items():
        yield subgraph_id, subgraph
    for l3_id, subgraph in blueprint.l3_graphs.items():
        yield f"L3:{l3_id}", subgraph


def migrate_legacy_blueprint(
    blueprint: ArchBlueprint,
) -> tuple[ArchBlueprint, list[LintDiagnostic]]:
    """Return a migrated **copy** and one ``warn`` diagnostic per rewritten node."""
    migrated = blueprint.model_copy(deep=True)
    diagnostics: list[LintDiagnostic] = []
    for scope, graph in _iter_graphs(migrated):
        for node in graph.nodes:
            if node.type not in ("Attention", "SDPA_Core"):
                continue
            if str(node.params.get("mask_type", "")) != LEGACY_LINEAR_MASK:
                continue
            previous_mechanism = node.params.get("mechanism")
            node.params["mask_type"] = "causal"
            node.params["mechanism"] = "linear"
            where = f" in graph {scope!r}" if scope is not None else ""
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
    return migrated, diagnostics
