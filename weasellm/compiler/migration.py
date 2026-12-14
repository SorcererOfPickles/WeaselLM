"""Explicit migrations for legacy operator parameters.

Two migrations live here:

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

Both migrations are applied on a **copy** by the GUI on load (so the in-memory project is
upgraded and re-saving persists it) and by the exporter (so the *proxy* - which is
generated from the same blueprint - sees the same values).  They are deliberately **not**
applied inside ``resolve_blueprint``: analysis of a raw legacy blueprint must show the
loud error, not silently analyse something else.
"""

from __future__ import annotations

from weasellm.registry.capabilities import (
    CAUSAL_MOD_ROUTING_MODES,
    DEFAULT_MOD_ROUTING_MODE,
    LEGACY_LINEAR_MASK,
)
from weasellm.schema import ArchBlueprint, LintDiagnostic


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


def migrate_legacy_blueprint(
    blueprint: ArchBlueprint,
) -> tuple[ArchBlueprint, list[LintDiagnostic]]:
    """Return a migrated **copy** and one ``warn`` diagnostic per rewritten node."""
    migrated = blueprint.model_copy(deep=True)
    diagnostics: list[LintDiagnostic] = []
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
            if node.type not in ("Repeat", "SwiGLU") or not _mod_capacity_active(node.params):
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
    return migrated, diagnostics
