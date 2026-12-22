"""Variable resolution ($var) for FullConfig and ProxyConfig."""

from __future__ import annotations

from dataclasses import dataclass

from weasellm.compiler.loop_semantics import repeat_mode_from_params
from weasellm.schema import ArchBlueprint, LintDiagnostic, NodeDef, ParamValue


@dataclass
class ResolvedBlueprint:
    """Blueprint with all $var references resolved to concrete scalar values."""

    blueprint: ArchBlueprint
    diagnostics: list[LintDiagnostic]


def resolve_param(value: ParamValue, var_pool: dict[str, ParamValue]) -> ParamValue:
    """Resolve a single parameter value against the config variable pool."""
    if isinstance(value, str) and value.startswith("$"):
        key = value[1:]
        if key not in var_pool:
            raise KeyError(f"Undefined config variable: {value}")
        return var_pool[key]
    return value


def _resolve_nodes(
    nodes: list[NodeDef],
    var_pool: dict[str, ParamValue],
    diagnostics: list[LintDiagnostic],
    subgraph_id: str | None = None,
    proxy: bool = False,
    layer_ratio: float = 1.0,
) -> None:
    for node in nodes:
        resolved_params: dict[str, ParamValue] = {}
        for k, v in node.params.items():
            try:
                resolved_params[k] = resolve_param(v, var_pool)
            except KeyError as exc:
                diagnostics.append(
                    LintDiagnostic(
                        node_id=node.id,
                        subgraph_id=subgraph_id,
                        level="error",
                        message=str(exc),
                    )
                )
                resolved_params[k] = v

        if (
            proxy
            and node.type == "Repeat"
            and bool(resolved_params.get("scalable", True))
        ):
            mode = repeat_mode_from_params(resolved_params)
            if mode == "loop":
                # Legacy Repeat-as-loop: the body block count is the physical depth;
                # scale that and keep the pass count.
                body_key = "body_layers" if "body_layers" in resolved_params else "inner_layers"
                body_layers = resolved_params.get(body_key, 1)
                if isinstance(body_layers, (int, float)) and not isinstance(body_layers, bool):
                    resolved_params[body_key] = max(
                        1, round(int(body_layers) * layer_ratio)
                    )
            else:
                times = resolved_params.get("times", 1)
                if isinstance(times, (int, float)) and not isinstance(times, bool):
                    resolved_params["times"] = max(1, round(int(times) * layer_ratio))
            # A Loop controller's pass count (its `times`) is not layer depth and is
            # deliberately NOT scaled by the proxy layer ratio; the body Repeat's times
            # scales the physical/execution depth instead.

        node.params = resolved_params


def resolve_blueprint(blueprint: ArchBlueprint, proxy: bool = False) -> ResolvedBlueprint:
    """Resolve all '$var' parameter references in a blueprint (Full or Proxy mode).

    In proxy mode the effective values come from
    :func:`weasellm.compiler.proxy_scale.normalized_proxy_scale`, so
    ``ProxyScaleConfig.lock`` (and the ratio-preserving KV-head derivation) applies to
    *every* caller -- including a direct ``resolve_blueprint(bp, proxy=True)`` that did
    not go through ``build_proxy_blueprint``.
    """
    bp = blueprint.model_copy(deep=True)
    # Strip GUI display decorations (e.g. ``ffn_only [EXPERIMENTAL]``) from every
    # closed-set parameter *before* resolving/validating: a decorated value must never be
    # mistaken for an unimplemented one, even when it was set directly in memory.
    from weasellm.compiler.migration import canonicalize_legacy_blueprint

    bp, diagnostics = canonicalize_legacy_blueprint(bp)
    gc = bp.global_config
    if proxy:
        # Local import: proxy_scale imports this module at top level.
        from weasellm.compiler.proxy_scale import normalized_proxy_scale

        ps = normalized_proxy_scale(bp)
    else:
        ps = gc.proxy_scale

    var_pool: dict[str, ParamValue] = {
        "vocab_size": ps.vocab_size if proxy else gc.vocab_size,
        "d_model": ps.d_model if proxy else gc.d_model,
        "n_heads": ps.n_heads if proxy else gc.n_heads,
        "n_kv_heads": ps.n_kv_heads if proxy else gc.n_kv_heads,
        "n_layers": gc.n_layers,
        "max_seq_len": gc.max_seq_len,
        "aux_loss_coef": gc.aux_loss_coef,
    }

    if proxy:
        gc.vocab_size = ps.vocab_size
        gc.d_model = ps.d_model
        gc.n_heads = ps.n_heads
        gc.n_kv_heads = ps.n_kv_heads
        # Record the effective (locked + ratio-derived) proxy configuration on the
        # resolved copy so callers cannot accidentally read the raw auto-scale values.
        gc.proxy_scale = ps

    # Derived dims so blueprints never hardcode GQA widths
    _d = int(var_pool["d_model"])
    _h = max(1, int(var_pool["n_heads"]))
    _kvh = max(1, int(var_pool["n_kv_heads"]))
    var_pool["head_dim"] = _d // _h
    var_pool["kv_dim"] = _kvh * (_d // _h)

    for sg_id, sg in bp.subgraphs.items():
        _resolve_nodes(
            sg.nodes,
            var_pool,
            diagnostics,
            subgraph_id=sg_id,
            proxy=proxy,
            layer_ratio=ps.layer_ratio,
        )

    for l3_id, l3_sg in bp.l3_graphs.items():
        _resolve_nodes(
            l3_sg.nodes,
            var_pool,
            diagnostics,
            subgraph_id=f"L3:{l3_id}",
            proxy=proxy,
            layer_ratio=ps.layer_ratio,
        )

    _resolve_nodes(
        bp.graph.nodes,
        var_pool,
        diagnostics,
        subgraph_id=None,
        proxy=proxy,
        layer_ratio=ps.layer_ratio,
    )

    return ResolvedBlueprint(blueprint=bp, diagnostics=diagnostics)
