"""Multi-axis symbolic shape inference, split param/FLOPs ledger, and static linter."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from weasellm.compiler.dag import CompiledDAG
from weasellm.compiler.loop_regions import (
    LoopRegion,
    component_shared_for_loop,
    loop_controller_times,
)
from weasellm.compiler.loop_semantics import node_loop_spec, repeat_spec
from weasellm.compiler.weight_binding import WeightBindingPlan, resolve_weight_bindings
from weasellm.registry.capabilities import (
    CAUSAL_MOD_ROUTING_MODES,
    DEFAULT_MOD_ROUTING_MODE,
    LINEAR_ATTN_CHUNK,
    non_causal_reasons,
    validate_params,
)
from weasellm.registry.nodes import (
    EMBEDDING_ROLE,
    NODE_REGISTRY,
    ModelSemantics,
    ParamIdentity,
    ResourceContext,
    StatValue,
    derive_model_semantics,
    l3_migration_hint,
    l3_scope_owners,
    parse_wrangle_init_params,
    resolve_l3_override_key,
    resolve_node_ports,
    wrangle_param_stat,
)
from weasellm.schema import (
    ArchBlueprint,
    DimExpr,
    EdgeDef,
    GraphDef,
    LintDiagnostic,
    NodeDef,
    SubgraphDef,
    SymbolicDim,
    TensorShape,
)


@dataclass(frozen=True)
class ModuleStat:
    """One non-exact (estimated/unknown) static measurement for one module.

    ``field`` is ``"params"``, ``"flops"`` or a supplementary breakdown such as
    ``"expert_level"``.  ``module`` is the qualified module label used by the UI.
    """

    module: str
    field: str
    stat: StatValue

    def render(self) -> str:
        return f"{self.module} [{self.field}] {self.stat.format()}" + (
            f" — {self.stat.detail}" if self.stat.detail else ""
        )


@dataclass(frozen=True)
class ModLayerStat:
    """One emitted ``MoDWrapper``, reported as a *target* (schedule knob) + a FLOPs basis.

    ``target_capacity`` is what the blueprint asks for; it is **not** the activation rate
    the model will actually route (measured per layer by the Wind Tunnel, and shown in
    ``last_run.json`` / the results panel).  ``inner_params`` is the unique parameter count
    of the wrapped module when the ledger knows it exactly (``None`` for a block-scope
    wrapper, whose inner graph is counted by shape inference per instance); the bench uses
    ``2 * inner_params`` as the per-token MACs basis for the measured effect.
    """

    module: str
    target_capacity: float
    scope: str
    inner_params: int | None
    flops_dense: int
    flops_at_target: int


@dataclass
class LedgerSummary:
    """Split parameter, FLOPs, and memory ledger separating Body from Embed/Head."""

    total_params: int = 0
    body_params: int = 0
    active_body_params: int = 0
    embed_head_params: int = 0
    flops_per_token: int = 0
    weights_fp16_mb: float = 0.0
    weights_q4_mb: float = 0.0
    #: Physical residual depth (distinct block sets) and execution depth (block
    #: executions per forward, loops expanded).  Equal unless a Repeat loops.
    physical_depth: int = 0
    execution_depth: int = 0
    #: One row per emitted MoDWrapper, in graph order, at target capacity.
    mod_layers: list[ModLayerStat] = field(default_factory=list)
    # K/V cache actually allocated by the runtime: always the full context length
    # (rolled/rolling KV cache is not implemented, so sliding windows do NOT shrink it).
    kv_cache_32k_gb: float = 0.0
    kv_cache_128k_gb: float = 0.0
    # Hypothetical K/V cache if a rolling cache honoured sliding windows (informational only).
    kv_cache_effective_32k_gb: float = 0.0
    kv_cache_effective_128k_gb: float = 0.0
    # Largest bounded attention span in tokens (max window_size over sliding-window
    # attention nodes); 0 means every attention is full-context. Informational only.
    attn_window_tokens: int = 0
    # Honest accounting: every module whose static measurement is not exact is
    # listed here, so the UI/report can show Unknown instead of a silent 0.
    module_stats: list[ModuleStat] = field(default_factory=list)

    def mark(self, module: str, field_name: str, stat: StatValue) -> None:
        """Record a non-exact measurement (exact stats are implicit)."""
        if stat.is_exact:
            return
        self.module_stats.append(ModuleStat(module=module, field=field_name, stat=stat))

    def _aggregate(self, field_name: str, total: int) -> StatValue:
        # ``module_stats`` holds ``ModuleStat`` entries (module, field, stat); filter by
        # field first and then read the *inner* StatValue.  The earlier version read
        # ``.kind``/``.stat`` off the wrapper and blew up with AttributeError as soon as
        # any module was non-exact (e.g. a hand-written L3 TensorWrangle).
        entries = [ms for ms in self.module_stats if ms.field == field_name]
        unknown = [ms for ms in entries if ms.stat.value is None]
        estimated = [ms for ms in entries if ms.stat.kind == "estimated"]
        if unknown:
            return StatValue.unknown(
                f"{len(unknown)} module(s) cannot be measured statically: "
                + ", ".join(ms.module for ms in unknown[:4])
            )
        if estimated:
            return StatValue.estimated(total, f"{len(estimated)} module(s) are estimates")
        return StatValue.exact(total)

    @property
    def param_stat(self) -> StatValue:
        """Quality of ``total_params`` (exact/estimated/unknown)."""
        return self._aggregate("params", self.total_params)

    @property
    def flops_stat(self) -> StatValue:
        """Quality of ``flops_per_token`` (exact/estimated/unknown)."""
        return self._aggregate("flops", self.flops_per_token)

    def unknown_modules(self) -> list[str]:
        """Modules with at least one genuinely unknown measurement."""
        return sorted({ms.module for ms in self.module_stats if ms.stat.value is None})

    def estimated_modules(self) -> list[str]:
        """Modules with at least one estimated measurement."""
        return sorted({ms.module for ms in self.module_stats if ms.stat.kind == "estimated"})

    def non_exact_stats(self) -> list[ModuleStat]:
        return list(self.module_stats)


@dataclass
class InferenceResult:
    """Output of symbolic shape inference and static linting."""

    edge_shapes: dict[str, TensorShape] = field(default_factory=dict)
    ledger: LedgerSummary = field(default_factory=LedgerSummary)
    diagnostics: list[LintDiagnostic] = field(default_factory=list)


def _shapes_equal(a: TensorShape, b: TensorShape) -> bool:
    if len(a) != len(b):
        return False
    for da, db in zip(a, b):
        if type(da) is not type(db):
            return False
        if isinstance(da, SymbolicDim) and isinstance(db, SymbolicDim):
            if (da.axis, da.num, da.den) != (db.axis, db.num, db.den):
                return False
        elif da != db:
            return False
    return True


def _format_shape(shape: TensorShape) -> str:
    parts = [d.format_expr() if isinstance(d, SymbolicDim) else str(d) for d in shape]
    return "[" + ", ".join(parts) + "]"


def _add_shapes_compatible(a: TensorShape, b: TensorShape) -> bool:
    """True for equal shapes and the one explicitly supported Add broadcast.

    ``Add`` is a residual merge: operands must describe the same [B, T, D] signal.
    The only broadcast codegen implements on purpose is a 1-D bias vector
    ``[D]`` added to a ``[B, T, D]`` tensor (in either argument order).  Anything else
    -- notably two different symbolic sequence lengths hiding a Chunk/Unchunk bug --
    is a compile-time diagnostic, never a silent torch broadcast.
    """
    if _shapes_equal(a, b):
        return True
    if len(a) == 1 and len(b) >= 2:
        return a[0] == b[-1]
    if len(b) == 1 and len(a) >= 2:
        return b[0] == a[-1]
    return False


def _add_shape_mismatch_message(a: TensorShape, b: TensorShape) -> str:
    return (
        f"Add shape mismatch: {_format_shape(a)} vs {_format_shape(b)}. "
        "Add requires equal shapes (only the explicit [B, T, D] + [D] bias broadcast "
        "is supported); equal symbolic lengths can still hide a Chunk/Unchunk orig_len bug."
    )


# ---------------------------------------------------------------------------
# TensorWrangle (L3 escape hatch) accounting lives in the registry
# (``weasellm.registry.nodes.parse_wrangle_init_params``) so the audit report and
# the ledger share one implementation.
# ---------------------------------------------------------------------------


def _l3_override(blueprint: ArchBlueprint, node_id: str, subgraph_id: str | None) -> SubgraphDef | None:
    """Return the L3 subgraph overriding ``node_id`` in the current scope, if any."""
    key = resolve_l3_override_key(blueprint, subgraph_id, node_id)
    return blueprint.l3_graphs.get(key) if key is not None else None


def _iter_blueprint_graphs(blueprint: ArchBlueprint) -> list[tuple[str | None, GraphDef | SubgraphDef]]:
    """Every graph definition in the blueprint, exactly once (no Repeat unrolling)."""
    graphs: list[tuple[str | None, GraphDef | SubgraphDef]] = [(None, blueprint.graph)]
    graphs.extend((sg_id, sg) for sg_id, sg in blueprint.subgraphs.items())
    graphs.extend((f"L3:{l3_id}", sg) for l3_id, sg in blueprint.l3_graphs.items())
    return graphs


def _accumulate_attention_kv(
    ledger: LedgerSummary,
    *,
    node_id: str,
    subgraph_id: str | None,
    kv_dim: int,
    seq_scale: float,
    param_mult: int,
    params: dict,
    diagnostics: list[LintDiagnostic],
    emitted_diag_keys: set[str],
) -> None:
    """Charge K/V cache bytes for one attention module.

    The runtime has no rolling cache: a sliding-window attention still allocates a
    full-context K/V cache, so the legacy ``kv_cache_*_gb`` fields are unchanged.
    The lint + ``kv_cache_effective_*_gb`` fields document what a rolling cache would save.
    """
    kv_bytes_per_tok = 2 * kv_dim * 2  # K and V in fp16 (2 bytes)
    sliding = str(params.get("mask_type", "causal")) == "sliding_window"
    window = int(params.get("window_size", 0) or 0) if sliding else 0
    if sliding and window > 0:
        ledger.attn_window_tokens = max(ledger.attn_window_tokens, window)
    for context, legacy_field, effective_field in (
        (32768, "kv_cache_32k_gb", "kv_cache_effective_32k_gb"),
        (131072, "kv_cache_128k_gb", "kv_cache_effective_128k_gb"),
    ):
        # Actual allocation: always the full context length (no rolling cache).
        setattr(
            ledger,
            legacy_field,
            getattr(ledger, legacy_field) + (kv_bytes_per_tok * context * seq_scale * param_mult) / (1024**3),
        )
        # Hypothetical allocation if the window were honoured by a rolling cache.
        span = min(context, window) if window > 0 else context
        setattr(
            ledger,
            effective_field,
            getattr(ledger, effective_field) + (kv_bytes_per_tok * span * seq_scale * param_mult) / (1024**3),
        )
    if not sliding:
        return
    key = f"kv-window:{subgraph_id or 'root'}:{node_id}"
    if key in emitted_diag_keys:
        return
    emitted_diag_keys.add(key)
    if window > 0:
        message = f"{node_id}: window={window} but KV cache still allocated at full context length (no rolling cache)"
    else:
        message = (
            f"{node_id}: mask_type='sliding_window' has no positive window_size; "
            "attention falls back to full causal context"
        )
    diagnostics.append(LintDiagnostic(node_id=node_id, subgraph_id=subgraph_id, level="warn", message=message))


def _emit_capability_diagnostics(
    blueprint: ArchBlueprint,
    diagnostics: list[LintDiagnostic],
    semantics: Any = None,
) -> None:
    """One pass over **every** graph that enforces the capability registry.

    ``weasellm.registry.capabilities`` decides what each parameter value means:

    * ``NOT_IMPLEMENTED`` -> ``error`` (the export is refused: no silent substitution);
    * ``EXPERIMENTAL``    -> ``warn`` (selectable, but its caveat is surfaced);
    * ``INEFFECTIVE``     -> no diagnostic (accepted silently for legacy compatibility;
      documented in the audit report and shown read-only in the inspector).

    Coverage is by *graph*, not by the inference traversal, so a node type the
    shape/ledger path handles inline (Chunk, Unchunk, Repeat, Norm, MathOp, ...) and an
    unused subgraph or an L3 graph are audited exactly like a root Attention.  Messages
    already produced by ``NODE_REGISTRY[...].validate_config`` are not duplicated.
    """
    seen: set[tuple[str | None, str | None, str]] = {
        (d.node_id, d.subgraph_id, d.message) for d in diagnostics
    }
    #: "Autoregressive LM path" = the canonical structure the compiler derives
    #: (token embedding -> residual stack -> output head).  A non-causal module inside
    #: one is almost certainly a mistake, but an encoder/prefix module is legitimate -
    #: hence a warning, never an error.
    lm_path = bool(
        semantics is not None and semantics.embedding and semantics.head
    )
    for subgraph_id, graph in _iter_blueprint_graphs(blueprint):
        for node in graph.nodes:
            for issue in validate_params(
                node.type, node.params, node_id=node.id, subgraph_id=subgraph_id
            ):
                key = (issue.node_id, issue.subgraph_id, issue.message)
                if key in seen:
                    continue
                seen.add(key)
                diagnostics.append(LintDiagnostic(**issue.as_lint()))
            if not lm_path:
                continue
            for parameter, value, reason in non_causal_reasons(node.type, node.params):
                where = f"graph '{subgraph_id}'" if subgraph_id is not None else "the root graph"
                diagnostics.append(
                    LintDiagnostic(
                        node_id=node.id,
                        subgraph_id=subgraph_id,
                        level="warn",
                        message=(
                            f"{node.type} node '{node.id}' in {where} sets "
                            f"{parameter}={value!r}, which is intentionally NON-CAUSAL "
                            f"({reason}) and sits on an autoregressive LM path (token "
                            "embedding -> logits). Trained as a next-token predictor this "
                            "module can see future tokens. This is a diagnostic, not an "
                            "error: keep it only for an encoder / prefix module, otherwise "
                            "use mask_type='causal'."
                        ),
                    )
                )


def _count_l3_graph_params(
    override_sg: SubgraphDef,
    *,
    module: str,
    param_mult: int,
    active_scale: float,
    ledger: LedgerSummary,
    blueprint: ArchBlueprint,
    subgraph_id: str | None,
    diagnostics: list[LintDiagnostic],
    emitted_diag_keys: set[str],
) -> None:
    """Count every learnable tensor a materialized L3 graph instantiates.

    Uses the registry ``count_params`` handler of each atomic node, so a hand-written
    graph (e.g. MLA composed of Linear + Norm + RoPE + Concat + SDPA_Core) is counted
    exactly instead of being assumed equivalent to the native module it replaces.
    """
    seq_len = blueprint.global_config.max_seq_len
    vocab_size = blueprint.global_config.vocab_size
    for l3_node in override_sg.nodes:
        spec = NODE_REGISTRY.get(l3_node.type)
        l3_module = f"{module}/{l3_node.id}"
        if spec is None or spec.count_params is None:
            ledger.mark(
                l3_module,
                "params",
                StatValue.unknown(f"no static param rule for L3 node type {l3_node.type!r}"),
            )
            continue
        ctx = ResourceContext(
            d_model=blueprint.global_config.d_model,
            vocab_size=vocab_size,
            seq_len=seq_len,
            param_mult=param_mult,
            flops_mult=1.0,
            seq_scale=1.0,
            active_scale=active_scale,
            n_heads=blueprint.global_config.n_heads,
            n_kv_heads=blueprint.global_config.n_kv_heads,
        )
        body, active, embed_head = spec.count_params(l3_node.params, ctx)
        ledger.body_params += body
        ledger.active_body_params += active
        ledger.embed_head_params += embed_head
        if l3_node.type == "TensorWrangle":
            stat = wrangle_param_stat(str(l3_node.params.get("init_code", "")))
            ledger.mark(l3_module, "params", stat)
            ledger.mark(
                l3_module,
                "flops",
                StatValue.unknown("TensorWrangle forward_code is arbitrary; FLOPs cannot be measured statically"),
            )
            if stat.kind != "exact":
                key = f"wrangle-params:{subgraph_id or 'root'}:{module}:{l3_node.id}"
                if key not in emitted_diag_keys:
                    emitted_diag_keys.add(key)
                    diagnostics.append(
                        LintDiagnostic(
                            node_id=l3_node.id,
                            subgraph_id=subgraph_id,
                            level="warn",
                            message=(
                                f"TensorWrangle '{l3_node.id}' in the L3 override of '{module.rsplit('.', 1)[-1]}' "
                                f"has init_code parameters that cannot be fully resolved statically "
                                f"({stat.format()} parameters); the ledger marks it {stat.kind.upper()}."
                            ),
                        )
                    )


def _infer_graph(
    nodes: list[NodeDef],
    edges: list[EdgeDef],
    order: list[str],
    in_shapes: dict[str, TensorShape],
    blueprint: ArchBlueprint,
    dag: CompiledDAG,
    edge_shapes: dict[str, TensorShape],
    diagnostics: list[LintDiagnostic],
    ledger: LedgerSummary,
    subgraph_id: str | None = None,
    multiplier: int = 1,
    flops_mult: float = 1.0,
    active_scale: float = 1.0,
    share_weights: bool = False,
    param_registry: dict[str, ParamIdentity] | None = None,
    seen_param_ids: set[str] | None = None,
    binding_plan: WeightBindingPlan | None = None,
    seen_binding_keys: set[str] | None = None,
    emitted_diag_keys: set[str] | None = None,
    binding_scope: str = "root",
    semantics: ModelSemantics | None = None,
    loop_body: bool = False,
    loop_pass_mult: int = 1,
    loop_regions: dict[str, LoopRegion] | None = None,
    loop_region: LoopRegion | None = None,
) -> dict[str, TensorShape]:
    if param_registry is None:
        param_registry = {}
    if seen_param_ids is None:
        seen_param_ids = set()
    if seen_binding_keys is None:
        seen_binding_keys = set()
    if emitted_diag_keys is None:
        emitted_diag_keys = set()
    node_map = {n.id: n for n in nodes}
    node_to_loop: dict[str, str] = {}
    if subgraph_id is None and loop_regions:
        for _lid, _region in loop_regions.items():
            for _bid in _region.body_ids:
                node_to_loop[_bid] = _lid
    body_flops_by_loop: dict[str, int] = {}
    # Map target "node_id:port" -> source shape
    incoming_by_target: dict[str, tuple[EdgeDef, TensorShape]] = {}
    outgoing_by_src: dict[str, list[EdgeDef]] = {}

    for e in edges:
        outgoing_by_src.setdefault(e.source, []).append(e)

    # Seed from graph inputs
    for port, shp in in_shapes.items():
        src_key = f"in:{port}"
        for e in outgoing_by_src.get(src_key, []):
            edge_shapes[e.id] = shp
            incoming_by_target[e.target] = (e, shp)

    param_mult = multiplier
    eff_flops_mult = flops_mult if flops_mult > 1.0 else float(multiplier)
    seq_len = blueprint.global_config.max_seq_len
    vocab_size = blueprint.global_config.vocab_size
    has_embed = (
        bool(semantics.embedding)
        if semantics is not None
        else any(n.type == "TokenEmbedding" for n in blueprint.graph.nodes)
    )
    # Codegen wraps every SwiGLU of a subgraph reached by a ffn_only MoD Repeat in
    # MoDWrapper; mirror that here so the router parameters are counted.
    ffn_mod_cap = 1.0
    if subgraph_id is not None:
        for rn in blueprint.graph.nodes:
            if rn.type not in ("Repeat", "Loop") or str(rn.params.get("subgraph", "")) != subgraph_id:
                continue
            if str(rn.params.get("mod_scope", "block")) != "ffn_only":
                continue
            cap = float(rn.params.get("mod_capacity", 1.0))
            if cap < 1.0:
                ffn_mod_cap = cap

    def _seq_scale(edge: tuple[EdgeDef, TensorShape] | None) -> float:
        if edge is not None and len(edge[1]) >= 2 and isinstance(edge[1][1], SymbolicDim):
            return edge[1][1].num / max(1, edge[1][1].den)
        return 1.0

    def _component_param_mult(node_type: str, base: int) -> int:
        """Effective parameter multiplier for a component inside a Loop region."""
        if loop_region is None:
            return base
        if component_shared_for_loop(loop_region, node_type):
            return base
        return base * max(1, int(loop_pass_mult))

    out_port_shapes: dict[str, TensorShape] = {}

    for nid in order:
        node = node_map[nid]
        p = node.params
        out_shapes: dict[str, TensorShape] = {}
        # Canonical role of this node (derived from graph topology by ModelSemantics),
        # so the ledger's embed/head vs body split follows semantics, not node names.
        node_role = semantics.role_of(nid, subgraph_id) if semantics is not None else None
        # Param totals before this node: an L3 takeover rolls the native module's
        # contribution back and counts the materialized graph instead.
        params_before = (
            ledger.body_params,
            ledger.active_body_params,
            ledger.embed_head_params,
        )
        flops_before = ledger.flops_per_token

        # An explicit L3 override replaces this module at codegen time: the native
        # module emits no parameters, while the L3Module_* instantiates every
        # learnable tensor declared in the graph (Linear projections, SDPA_Core's
        # qk_norm/lam_v, TensorWrangle parameters, ...). The graph is counted here
        # node-by-node instead of assuming it is parameter-equivalent to the native
        # module (that assumption silently under-counted hand-written graphs).
        override_sg = _l3_override(blueprint, nid, subgraph_id)
        override_key: str | None = None
        if override_sg is not None:
            override_key = resolve_l3_override_key(blueprint, subgraph_id, nid)
            takeover_diag = f"l3-takeover:{override_key}"
            if takeover_diag not in emitted_diag_keys:
                emitted_diag_keys.add(takeover_diag)
                cls_suffix = "".join(
                    part.capitalize() for part in re.split(r"[^A-Za-z0-9]+", str(override_key)) if part
                )
                diagnostics.append(
                    LintDiagnostic(
                        node_id=nid,
                        subgraph_id=subgraph_id,
                        level="warn",
                        message=f"L3 自定义图已接管模块: {override_key}（导出将使用 L3Module_{cls_suffix}）",
                    )
                )

        if node.type in ("Linear", "RMSNorm", "Add", "SwiGLU", "MTP", "TokenEmbedding", "Attention", "SDPA_Core", "Loop"):
            spec = NODE_REGISTRY[node.type]
            eff_p = (
                {"n_heads": blueprint.global_config.n_heads, "n_kv_heads": blueprint.global_config.n_kv_heads, **p}
                if node.type == "Attention"
                else dict(p)
            )
            if node.type == "SwiGLU" and ffn_mod_cap < 1.0:
                # Codegen wraps every SwiGLU of a ffn_only MoD subgraph in MoDWrapper;
                # mirror that so the router parameters are counted too.
                eff_p["mod_capacity"] = ffn_mod_cap
            in_ports, _ = resolve_node_ports(node, blueprint.subgraphs)
            in_shapes_map: dict[str, TensorShape] = {}
            for port in in_ports:
                edge = incoming_by_target.get(f"{nid}:{port}")
                if edge is not None:
                    in_shapes_map[port] = edge[1]

            if node.type == "TokenEmbedding":
                dim_e = int(eff_p.get("dim", blueprint.global_config.d_model))
                v_size_e = int(eff_p.get("vocab_size", vocab_size))
                # Role-tagged identity: MTP tie detection finds the output embedding by
                # role, so renaming `embed` -> `zz1` cannot make the tied heads look
                # untied (the old code registered the literal key "embed").
                param_registry[nid] = ParamIdentity(
                    param_id=nid,
                    shape=(v_size_e, dim_e),
                    role=node_role or EMBEDDING_ROLE,
                )
                seen_param_ids.add(nid)

            if node.type == "Add":
                edge_a = incoming_by_target.get(f"{nid}:a")
                edge_b = incoming_by_target.get(f"{nid}:b")
                if edge_a and edge_b and not _add_shapes_compatible(edge_a[1], edge_b[1]):
                    diagnostics.append(
                        LintDiagnostic(
                            node_id=nid,
                            subgraph_id=subgraph_id,
                            level="error",
                            message=_add_shape_mismatch_message(edge_a[1], edge_b[1]),
                        )
                    )

            if node.type == "Linear" and bool(eff_p.get("tie_weights", False)):
                tie_to = str(eff_p.get("tie_to", ""))
                if tie_to:
                    in_dim_l = int(eff_p.get("in_dim", blueprint.global_config.d_model))
                    out_dim_l = int(eff_p.get("out_dim", vocab_size))
                    target_ident = param_registry.get(tie_to)
                    if target_ident is None:
                        diagnostics.append(
                            LintDiagnostic(
                                node_id=nid,
                                subgraph_id=subgraph_id,
                                level="error",
                                message=f"Linear tie_to='{tie_to}' not found in param_registry",
                            )
                        )
                    elif target_ident.shape not in ((out_dim_l, in_dim_l), (in_dim_l, out_dim_l)):
                        diagnostics.append(
                            LintDiagnostic(
                                node_id=nid,
                                subgraph_id=subgraph_id,
                                level="error",
                                message=(
                                    f"Linear tie_to='{tie_to}' shape mismatch: "
                                    f"expected ({out_dim_l}, {in_dim_l}) or ({in_dim_l}, {out_dim_l}), "
                                    f"got {target_ident.shape}"
                                ),
                            )
                        )

            seq_port = "q" if (node.type == "Attention" and str(eff_p.get("attn_mode", "self")) == "cross") else "x"
            s_scale = _seq_scale(incoming_by_target.get(f"{nid}:{seq_port}"))
            ctx = ResourceContext(
                d_model=blueprint.global_config.d_model,
                vocab_size=vocab_size,
                seq_len=seq_len,
                param_mult=param_mult,
                flops_mult=eff_flops_mult,
                seq_scale=s_scale,
                active_scale=active_scale,
                has_embed=has_embed,
                n_heads=blueprint.global_config.n_heads,
                n_kv_heads=blueprint.global_config.n_kv_heads,
                param_registry=param_registry,
                seen_param_ids=seen_param_ids,
                param_role=node_role,
            )
            if spec.validate_config is not None:
                for diag in spec.validate_config(nid, eff_p, subgraph_id):
                    diagnostics.append(LintDiagnostic(**diag))
            if spec.infer_shape is not None:
                out_shapes = spec.infer_shape(eff_p, in_shapes_map, ctx)
            if spec.count_params is not None:
                skip_count = False
                bt = binding_plan.get(subgraph_id, nid) if binding_plan is not None else None
                bindable_shared = bt is not None and bt.mode != "unique"
                base_param_mult = ctx.param_mult
                if loop_region is not None:
                    # New Loop controller region: the Loop-owned share_attention /
                    # share_ffn / share_norm switches decide across-pass sharing, NOT
                    # the body nodes' weight_binding (explicit body bindings inside a
                    # Loop are rejected by analysis; Repeat layers stay independent).
                    # Shared groups count one set per body layer (base K); a group
                    # switched OFF gets per-pass copies (base K * T).  Non-group
                    # components ("other") are always shared across passes.
                    shared = component_shared_for_loop(loop_region, node.type)
                    effective_mult = (
                        base_param_mult
                        if shared
                        else base_param_mult * max(1, int(loop_pass_mult))
                    )
                    bindable_shared = False
                elif loop_body:
                    # Legacy Repeat-as-loop semantics (migrated to Loop + Repeat):
                    # non-unique binding is shared across passes at one block set per
                    # body layer (K); unique components get K * T.
                    effective_mult = (
                        base_param_mult
                        if bindable_shared
                        else base_param_mult * max(1, int(loop_pass_mult))
                    )
                else:
                    # Static stack: repeat_shared collapses the expanded layer
                    # multiplier to one parameter set; everything else keeps it.
                    effective_mult = 1 if bindable_shared else base_param_mult
                param_ctx = ctx
                if effective_mult != ctx.param_mult:
                    param_ctx = ResourceContext(
                        d_model=ctx.d_model,
                        vocab_size=ctx.vocab_size,
                        seq_len=ctx.seq_len,
                        param_mult=effective_mult,
                        flops_mult=ctx.flops_mult,
                        seq_scale=ctx.seq_scale,
                        active_scale=ctx.active_scale,
                        has_embed=ctx.has_embed,
                        n_heads=ctx.n_heads,
                        n_kv_heads=ctx.n_kv_heads,
                        param_registry=ctx.param_registry,
                        seen_param_ids=ctx.seen_param_ids,
                        param_role=ctx.param_role,
                    )
                if bindable_shared:
                    # Bound weights are tied inside *each* Repeat invocation, so the
                    # sharing scope is the Repeat node, not the whole blueprint.
                    scoped_key = f"{bt.canonical_key}@{binding_scope}"
                    if scoped_key in seen_binding_keys:
                        skip_count = True
                    else:
                        seen_binding_keys.add(scoped_key)
                    if (
                        not skip_count
                        and not loop_body
                        and node.type == "SwiGLU"
                        and float(eff_p.get("mod_capacity", 1.0)) < 1.0
                    ):
                        # MoDWrapper wraps each Block instance separately: only the inner
                        # SwiGLU weights are tied, the routers stay per instance.
                        extra_routers = int(eff_p.get("dim", ctx.d_model)) * (ctx.param_mult - 1)
                        if extra_routers > 0:
                            ledger.body_params += extra_routers
                            ledger.active_body_params += int(round(extra_routers * ctx.active_scale))
                elif node.type == "Linear" and not bool(eff_p.get("tie_weights", False)):
                    lin_pid = f"{subgraph_id or 'root'}.{nid}.weight"
                    if lin_pid in seen_param_ids:
                        skip_count = True
                    else:
                        seen_param_ids.add(lin_pid)
                if not skip_count:
                    b_p, ab_p, eh_p = spec.count_params(eff_p, param_ctx)
                    ledger.body_params += b_p
                    ledger.active_body_params += ab_p
                    ledger.embed_head_params += eh_p
            if spec.estimate_flops is not None:
                node_flops = spec.estimate_flops(eff_p, ctx)
                ledger.flops_per_token += node_flops
                if node.type == "SwiGLU" and float(eff_p.get("mod_capacity", 1.0)) < 1.0:
                    # FFN-only MoD charges ONE router per SwiGLU instance, and its FLOPs
                    # are estimated at the *target* capacity, which is not the measured
                    # activation rate.  Record one row per emitted wrapper (the same count
                    # the runtime reports: `param_mult` wrapper instances), so the ledger
                    # and the per-layer Wind-Tunnel table line up.
                    cap = float(eff_p["mod_capacity"])
                    dim_f = int(eff_p.get("dim", blueprint.global_config.d_model))
                    d_ff = int(round(dim_f * float(eff_p.get("mult", 2.6667))))
                    ffn_params = 3 * dim_f * d_ff
                    dense_flops = int(round(2 * ffn_params * eff_flops_mult * s_scale))
                    at_target = int(round(dense_flops * ctx.active_scale * cap))
                    label = f"{subgraph_id or 'root'}.{nid}"
                    # ``param_mult`` is the number of module instances the enclosing
                    # Repeat executes/owns; it matches codegen.
                    instances = max(1, int(param_mult))
                    for index in range(instances):
                        row_label = label if instances == 1 else f"{label}[{index}]"
                        ledger.mod_layers.append(
                            ModLayerStat(
                                module=row_label,
                                target_capacity=cap,
                                scope="ffn_only",
                                inner_params=int(ffn_params),
                                flops_dense=dense_flops,
                                flops_at_target=at_target,
                            )
                        )
                    ledger.mark(
                        label,
                        "flops",
                        StatValue.estimated(
                            int(node_flops),
                            f"MoD target capacity {cap:.1%}: the FLOPs are the target, not "
                            "the measured activation rate (reported per layer by the Wind "
                            "Tunnel; actual compute = dense x measured rate)",
                        ),
                    )
            if (
                node.type in ("Attention", "SDPA_Core")
                and str(eff_p.get("mechanism", "sdpa")) == "linear"
            ):
                # The linear mechanism drops the 4*dim*max_seq_len quadratic term; the
                # number is a static estimate, and the basis is stated instead of being
                # presented as exact.
                ledger.mark(
                    f"{subgraph_id or 'root'}.{nid}",
                    "flops",
                    StatValue.estimated(
                        ledger.flops_per_token - flops_before,
                        "linear attention: per-token O(dim*head_dim) chunked scan "
                        f"(C={LINEAR_ATTN_CHUNK}); the 4*dim*max_seq_len quadratic "
                        "term is not counted",
                    ),
                )
            if node.type == "Attention":
                dim_a = int(eff_p.get("dim", blueprint.global_config.d_model))
                n_heads_a = max(1, int(eff_p.get("n_heads", blueprint.global_config.n_heads)))
                n_kv_heads_a = int(eff_p.get("n_kv_heads", blueprint.global_config.n_kv_heads))
                kv_dim_a = n_kv_heads_a * (dim_a // n_heads_a)
                _accumulate_attention_kv(
                    ledger,
                    node_id=nid,
                    subgraph_id=subgraph_id,
                    kv_dim=kv_dim_a,
                    seq_scale=s_scale,
                    param_mult=param_mult,
                    params=eff_p,
                    diagnostics=diagnostics,
                    emitted_diag_keys=emitted_diag_keys,
                )
            if (
                node.type == "Loop"
                and subgraph_id is None
                and loop_regions
                and nid in loop_regions
            ):
                # Body region nodes were inferred once in linear order.  A Loop
                # controller executes that region `times` times; charge the remaining
                # passes (params are counted once for all-shared bodies, or with the
                # hybrid per-pass copies inside the Repeat body accounting).
                region = loop_regions[nid]
                extra = max(0, region.times - 1) * body_flops_by_loop.get(nid, 0)
                if extra:
                    ledger.flops_per_token += int(extra)

        elif node.type == "TokenEmbedding":
            dim = int(p.get("dim", blueprint.global_config.d_model))
            v_size = int(p.get("vocab_size", vocab_size))
            in_edge = incoming_by_target.get(f"{nid}:ids")
            if in_edge is not None:
                in_shp = in_edge[1]
                out_shapes["out"] = [*in_shp, dim]
            else:
                out_shapes["out"] = [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]
            params = v_size * dim * param_mult
            ledger.embed_head_params += params

        elif node.type == "RMSNorm":
            dim = int(p.get("dim", blueprint.global_config.d_model))
            in_edge = incoming_by_target.get(f"{nid}:x")
            out_shapes["out"] = in_edge[1] if in_edge else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]
            params = dim * param_mult
            ledger.body_params += params
            ledger.active_body_params += params
            ledger.flops_per_token += 2 * dim * multiplier

        elif node.type == "Attention":
            dim = int(p.get("dim", blueprint.global_config.d_model))
            n_heads = int(p.get("n_heads", blueprint.global_config.n_heads))
            n_kv_heads = int(p.get("n_kv_heads", blueprint.global_config.n_kv_heads))
            attn_mode = str(p.get("attn_mode", "self"))

            if n_heads <= 0 or dim % n_heads != 0:
                diagnostics.append(
                    LintDiagnostic(
                        node_id=nid,
                        subgraph_id=subgraph_id,
                        level="error",
                        message=f"Attention dim ({dim}) must be divisible by n_heads ({n_heads})",
                    )
                )
            elif n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
                diagnostics.append(
                    LintDiagnostic(
                        node_id=nid,
                        subgraph_id=subgraph_id,
                        level="error",
                        message=f"Attention n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})",
                    )
                )

            in_port = "q" if attn_mode == "cross" else "x"
            in_edge = incoming_by_target.get(f"{nid}:{in_port}")
            out_shapes["out"] = in_edge[1] if in_edge else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]

            head_dim = dim // max(1, n_heads)
            kv_dim = n_kv_heads * head_dim
            s_scale = _seq_scale(in_edge)
            attn_params = (dim * dim + 2 * dim * kv_dim + dim * dim) + (2 * head_dim if bool(p.get("qk_norm", False)) else 0)
            if bool(p.get("value_residual", False)):
                attn_params += 1  # scalar lam_v, exactly like the emitted Attention
            ledger.body_params += attn_params * param_mult
            ledger.active_body_params += int(round(attn_params * param_mult * active_scale))
            ledger.flops_per_token += int(round((2 * attn_params + 4 * dim * seq_len * s_scale) * eff_flops_mult * s_scale * active_scale))
            _accumulate_attention_kv(
                ledger,
                node_id=nid,
                subgraph_id=subgraph_id,
                kv_dim=kv_dim,
                seq_scale=s_scale,
                param_mult=param_mult,
                params=p,
                diagnostics=diagnostics,
                emitted_diag_keys=emitted_diag_keys,
            )

        elif node.type == "MLA":
            dim = int(p.get("dim", blueprint.global_config.d_model))
            n_heads = int(p.get("n_heads", blueprint.global_config.n_heads))
            kv_rank = int(p.get("kv_lora_rank", 128))
            q_rank = int(p.get("q_lora_rank", 128))
            d_nope = int(p.get("qk_nope_head_dim", 48))
            d_rope = int(p.get("qk_rope_head_dim", 16))
            d_v = int(p.get("v_head_dim", 64))
            in_edge = incoming_by_target.get(f"{nid}:x")
            out_shapes["out"] = in_edge[1] if in_edge else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]
            s_scale = _seq_scale(in_edge)
            mla_params = (
                dim * q_rank + q_rank + q_rank * n_heads * (d_nope + d_rope)
                + dim * kv_rank + kv_rank + kv_rank * n_heads * (d_nope + d_v)
                + dim * d_rope + (n_heads * d_v) * dim
            )
            mla_mult = _component_param_mult("MLA", param_mult)
            ledger.body_params += mla_params * mla_mult
            ledger.active_body_params += int(round(mla_params * mla_mult * active_scale))
            mla_flops = int(
                round(
                    (2 * mla_params + 4 * n_heads * (d_nope + d_rope) * seq_len * s_scale)
                    * eff_flops_mult
                    * s_scale
                    * active_scale
                )
            )
            ledger.flops_per_token += mla_flops
            ledger.mark(
                f"{subgraph_id or 'root'}.{nid}",
                "flops",
                StatValue.estimated(
                    mla_flops,
                    "MLA has two equivalent compute paths (materialized SDPA vs absorbed KV cache); "
                    "the static number follows the materialized path",
                ),
            )
            # Compressed MLA KV cache: only c_kv (kv_rank) + shared k_rope (d_rope) in fp16!
            kv_bytes_per_tok = (kv_rank + d_rope) * 2
            ledger.kv_cache_32k_gb += (kv_bytes_per_tok * 32768 * s_scale * param_mult) / (1024**3)
            ledger.kv_cache_128k_gb += (kv_bytes_per_tok * 131072 * s_scale * param_mult) / (1024**3)

        elif node.type == "SwiGLU":
            dim = int(p.get("dim", blueprint.global_config.d_model))
            mult = float(p.get("mult", 2.6667))
            d_ff = int(round(dim * mult))
            in_edge = incoming_by_target.get(f"{nid}:x")
            out_shapes["out"] = in_edge[1] if in_edge else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]
            s_scale = _seq_scale(in_edge)
            ffn_params = 3 * dim * d_ff
            ffn_mod_cap = float(p.get("mod_capacity", 1.0))
            eff_act = active_scale * (ffn_mod_cap if ffn_mod_cap < 1.0 else 1.0)
            router_p = dim if ffn_mod_cap < 1.0 else 0
            ledger.body_params += (ffn_params + router_p) * param_mult
            ledger.active_body_params += int(round((ffn_params * eff_act + router_p) * param_mult))
            ledger.flops_per_token += int(round(2 * ffn_params * eff_flops_mult * s_scale * eff_act))

        elif node.type == "MoE":
            dim = int(p.get("dim", blueprint.global_config.d_model))
            num_experts = int(p.get("num_experts", 8))
            top_k = max(1, min(int(p.get("top_k", 2)), num_experts))
            mult = float(p.get("mult", 2.6667))
            d_ff = int(round(dim * mult))
            in_edge = incoming_by_target.get(f"{nid}:x")
            out_shapes["out"] = in_edge[1] if in_edge else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]
            s_scale = _seq_scale(in_edge)
            router_params = dim * num_experts
            expert_params = 3 * dim * d_ff
            shared_on = bool(p.get("shared_expert", False))
            shared_params = expert_params + (dim if bool(p.get("shared_expert_gate", True)) else 0) if shared_on else 0
            moe_mult = _component_param_mult("MoE", param_mult)
            ledger.body_params += (router_params + num_experts * expert_params + shared_params) * moe_mult
            active_p = router_params + top_k * expert_params + shared_params
            ledger.active_body_params += int(round(active_p * moe_mult * active_scale))
            ledger.flops_per_token += int(round(2 * active_p * eff_flops_mult * s_scale * active_scale))
            # Total params are exact, but *expert-level* usage is chosen at runtime.
            ledger.mark(
                f"{subgraph_id or 'root'}.{nid}",
                "expert_level",
                StatValue.unknown(
                    "expert utilisation is routing-dependent; only total capacity and the top-k bound are static"
                ),
            )

        elif node.type == "MTP":
            dim = int(p.get("dim", blueprint.global_config.d_model))
            v_size = int(p.get("vocab_size", vocab_size))
            n_extra = int(p.get("num_extra_heads", 2))
            out_shapes["aux"] = [SymbolicDim(axis="B"), SymbolicDim(axis="S"), v_size]
            # Heads are tied to the output embedding, so no extra parameters; only extra FLOPs.
            ledger.flops_per_token += 2 * n_extra * dim * v_size * multiplier

        elif node.type == "Linear":
            in_dim = int(p.get("in_dim", blueprint.global_config.d_model))
            out_dim = int(p.get("out_dim", vocab_size))
            bias = bool(p.get("bias", False))
            tie_weights = bool(p.get("tie_weights", False))
            in_edge = incoming_by_target.get(f"{nid}:x")
            if in_edge is not None:
                base_shp = list(in_edge[1])
                base_shp[-1] = out_dim
                out_shapes["out"] = base_shp
            else:
                out_shapes["out"] = [SymbolicDim(axis="B"), SymbolicDim(axis="S"), out_dim]
            if not tie_weights:
                lin_params = (in_dim * out_dim + (out_dim if bias else 0)) * param_mult
                if out_dim == vocab_size:
                    ledger.embed_head_params += lin_params
                else:
                    ledger.body_params += lin_params
                    ledger.active_body_params += lin_params
            ledger.flops_per_token += 2 * in_dim * out_dim * multiplier

        elif node.type == "Add":
            edge_a = incoming_by_target.get(f"{nid}:a")
            edge_b = incoming_by_target.get(f"{nid}:b")
            if edge_a and edge_b:
                if not _add_shapes_compatible(edge_a[1], edge_b[1]):
                    diagnostics.append(
                        LintDiagnostic(
                            node_id=nid,
                            subgraph_id=subgraph_id,
                            level="error",
                            message=_add_shape_mismatch_message(edge_a[1], edge_b[1]),
                        )
                    )
                out_shapes["out"] = edge_a[1] if len(edge_a[1]) >= len(edge_b[1]) else edge_b[1]
            elif edge_a:
                out_shapes["out"] = edge_a[1]
            elif edge_b:
                out_shapes["out"] = edge_b[1]

        elif node.type == "Repeat":
            sg_name = str(p.get("subgraph", ""))
            spec_r = repeat_spec(p, blueprint)
            times = spec_r.times
            inner_layers = spec_r.body_layers
            is_loop = spec_r.is_loop
            region_here = (
                loop_regions.get(node_to_loop.get(nid))
                if (subgraph_id is None and loop_regions)
                else None
            )
            if sg_name not in blueprint.subgraphs:
                diagnostics.append(
                    LintDiagnostic(
                        node_id=nid,
                        subgraph_id=subgraph_id,
                        level="error",
                        message=f"Repeat references unknown subgraph '{sg_name}'",
                    )
                )
            else:
                sg = blueprint.subgraphs[sg_name]
                sg_in = {}
                for port in sg.inputs:
                    lookup_port = "x" if node.type == "Loop" else port
                    e = incoming_by_target.get(f"{nid}:{lookup_port}")
                    if e is not None:
                        sg_in[port] = e[1]
                mod_cap = float(p.get("mod_capacity", 1.0))
                mod_scope = str(p.get("mod_scope", "block"))
                routing_mode = str(p.get("routing_mode", DEFAULT_MOD_ROUTING_MODE))
                dim_r = int(blueprint.global_config.d_model)
                if mod_cap < 1.0 and mod_scope == "ffn_only":
                    # The Repeat schedules every SwiGLU wrapper of this subgraph, so its
                    # routing_mode governs them.  Never override a node-level choice in
                    # silence: say so and keep the Repeat's value (codegen does the same).
                    for sn in sg.nodes:
                        if sn.type != "SwiGLU" or "routing_mode" not in sn.params:
                            continue
                        own = str(sn.params.get("routing_mode"))
                        if own != routing_mode:
                            diagnostics.append(
                                LintDiagnostic(
                                    node_id=sn.id,
                                    subgraph_id=sg_name,
                                    level="warn",
                                    message=(
                                        f"SwiGLU '{sn.id}' sets routing_mode={own!r}, but Repeat "
                                        f"'{nid}' schedules it with mod_scope='ffn_only' and "
                                        f"routing_mode={routing_mode!r}; the Repeat's value is "
                                        "what the generated wrapper receives."
                                    ),
                                )
                            )
                # A Loop owns one extra RMSNorm (``<id>_loop_norm``) per Repeat node;
                # codegen inserts it for loop_norm=True, body_layers>1 or dynamic_t.
                use_loop_norm = bool(
                    p.get(
                        "loop_norm",
                        is_loop and (inner_layers > 1 or bool(p.get("dynamic_t", False))),
                    )
                )
                if is_loop and use_loop_norm:
                    ledger.body_params += dim_r * param_mult
                    ledger.active_body_params += dim_r * param_mult
                loop_body_flag = is_loop
                if is_loop:
                    # Legacy Repeat-as-loop semantics (migrated to Loop+Repeat).
                    child_param_mult = multiplier * inner_layers
                    child_flops_mult = eff_flops_mult * (times * inner_layers)
                    loop_pass_mult = 1 if spec_r.all_shared_across_passes else times
                    loop_instances = inner_layers * loop_pass_mult
                elif region_here is not None:
                    # Repeat inside a Loop controller region: the stack's times layers
                    # are physical body layers; whether a component is shared across
                    # the controller's passes is decided at the Loop level.
                    child_param_mult = multiplier * times
                    child_flops_mult = eff_flops_mult * times
                    loop_body_flag = True
                    loop_pass_mult = (
                        region_here.times
                        if region_here.hybrid and region_here.body_repeat_id == nid
                        else 1
                    )
                    loop_instances = times * loop_pass_mult
                else:
                    child_param_mult = multiplier * times
                    child_flops_mult = eff_flops_mult * times
                    loop_pass_mult = 1
                    loop_instances = times
                child_active = active_scale * (mod_cap if (mod_cap < 1.0 and mod_scope == "block") else 1.0)
                if mod_cap < 1.0 and mod_scope == "block":
                    bt_rep = binding_plan.get(subgraph_id, nid) if binding_plan is not None else None
                    if bt_rep is not None and bt_rep.mode != "unique" and not is_loop:
                        scoped_rep_key = f"{bt_rep.canonical_key}@{binding_scope}"
                        if scoped_rep_key not in seen_binding_keys:
                            seen_binding_keys.add(scoped_rep_key)
                            ledger.body_params += dim_r
                            ledger.active_body_params += dim_r
                    else:
                        ledger.body_params += dim_r * loop_instances * multiplier
                        ledger.active_body_params += dim_r * loop_instances * multiplier
                    if any(n.type == "Attention" for n in sg.nodes):
                        diagnostics.append(
                            LintDiagnostic(
                                level="warn",
                                node_id=nid,
                                subgraph_id=subgraph_id,
                                message=(
                                    "Attention-wrapped MoD (mod_scope='block') packs selected tokens contiguously "
                                    "without original position_ids; prefer mod_scope='ffn_only' for strict RoPE position preservation."
                                ),
                            )
                        )
                sg_out = _infer_graph(
                    sg.nodes,
                    sg.edges,
                    dag.subgraph_orders.get(sg_name, []),
                    sg_in,
                    blueprint,
                    dag,
                    edge_shapes,
                    diagnostics,
                    ledger,
                    subgraph_id=sg_name,
                    multiplier=child_param_mult,
                    flops_mult=child_flops_mult,
                    active_scale=child_active,
                    share_weights=is_loop,
                    param_registry=param_registry,
                    seen_param_ids=seen_param_ids,
                    binding_plan=binding_plan,
                    seen_binding_keys=seen_binding_keys,
                    emitted_diag_keys=emitted_diag_keys,
                    binding_scope=f"{binding_scope}/{nid}" if binding_scope else nid,
                    semantics=semantics,
                    loop_body=loop_body_flag,
                    loop_pass_mult=loop_pass_mult,
                    loop_region=(
                        region_here
                        if (region_here is not None and not is_loop)
                        else None
                    ),
                )
                out_shapes.update(sg_out)
                if mod_cap < 1.0 and mod_scope == "block":
                    # One wrapper per scheduled block execution.  The ledger's FLOPs for
                    # the whole block were charged at the *target* capacity; record the
                    # dense counterpart so the measured rate can be applied per layer.
                    block_flops = int(ledger.flops_per_token - flops_before)
                    # Instance count mirrors codegen: a shared loop owns one wrapper per
                    # body block, a hybrid loop one per block per pass, a stack `times`.
                    instances = max(1, int(loop_instances)) if is_loop else max(
                        1, int(round(child_param_mult / max(1, param_mult)))
                    )
                    per_instance = int(round(block_flops / instances)) if instances else block_flops
                    dense_per_instance = (
                        int(round(per_instance / mod_cap)) if mod_cap > 0 else per_instance
                    )
                    label = f"{subgraph_id or 'root'}.{nid}"
                    for index in range(instances):
                        row_label = label if instances == 1 else f"{label}[{index}]"
                        ledger.mod_layers.append(
                            ModLayerStat(
                                module=row_label,
                                target_capacity=mod_cap,
                                scope="block",
                                inner_params=None,
                                flops_dense=dense_per_instance,
                                flops_at_target=per_instance,
                            )
                        )
                    ledger.mark(
                        label,
                        "flops",
                        StatValue.estimated(
                            block_flops,
                            f"MoD target capacity {mod_cap:.1%}: the FLOPs are the target, not "
                            "the measured activation rate (reported per layer by the Wind "
                            "Tunnel; actual compute = dense x measured rate)",
                        ),
                    )

        elif node.type == "Chunk":
            k = int(p.get("chunk_size", 4))
            in_dim = int(p.get("in_dim", blueprint.global_config.d_model))
            out_dim = int(p.get("out_dim", blueprint.global_config.d_model))
            method = str(p.get("method", "concat_proj"))
            # concat_proj flattens k tokens before projecting; mean_pool projects per token.
            proj_in = in_dim * k if method == "concat_proj" else in_dim
            chunk_params = proj_in * out_dim + in_dim  # + in_norm
            ledger.body_params += chunk_params * param_mult
            ledger.active_body_params += chunk_params * param_mult
            ledger.flops_per_token += int(round(2 * (proj_in * out_dim) * eff_flops_mult / k))
            in_edge = incoming_by_target.get(f"{nid}:x")
            if in_edge and len(in_edge[1]) >= 2:
                shp = list(in_edge[1])
                s_dim = shp[1]
                if isinstance(s_dim, SymbolicDim):
                    shp[1] = s_dim.scale(1, k)
                shp[-1] = out_dim
                out_shapes["out"] = shp

        elif node.type == "Unchunk":
            k = int(p.get("chunk_size", 4))
            in_dim = int(p.get("in_dim", blueprint.global_config.d_model))
            out_dim = int(p.get("out_dim", blueprint.global_config.d_model))
            method = str(p.get("method", "linear_split"))
            # linear_split projects to k * out_dim in one shot; repeat mode projects once.
            proj_out = out_dim * k if method == "linear_split" else out_dim
            unchunk_params = in_dim * proj_out + in_dim  # + in_norm
            if bool(p.get("intra_chunk_ar", False)):
                unchunk_params += 4 * out_dim * out_dim + out_dim  # ar_qkv + ar_o + ar_norm
            ledger.body_params += unchunk_params * param_mult
            ledger.active_body_params += unchunk_params * param_mult
            ledger.flops_per_token += int(round(2 * unchunk_params * eff_flops_mult / k))
            in_edge = incoming_by_target.get(f"{nid}:x")
            if in_edge and len(in_edge[1]) >= 2:
                shp = list(in_edge[1])
                s_dim = shp[1]
                if isinstance(s_dim, SymbolicDim):
                    shp[1] = s_dim.scale(k, 1)
                shp[-1] = out_dim
                out_shapes["out"] = shp

        elif node.type in ("Activation", "Norm", "Reshape", "Permute"):
            in_edge = incoming_by_target.get(f"{nid}:x")
            if in_edge is not None:
                out_shapes["out"] = list(in_edge[1])
            if node.type == "Norm":
                dim = int(p.get("dim", blueprint.global_config.d_model))
                ledger.body_params += dim * param_mult
                ledger.active_body_params += dim * param_mult

        elif node.type == "MathOp":
            edge_a = incoming_by_target.get(f"{nid}:a")
            edge_b = incoming_by_target.get(f"{nid}:b")
            if edge_a:
                out_shapes["out"] = list(edge_a[1])
            elif edge_b:
                out_shapes["out"] = list(edge_b[1])

        elif node.type == "Split":
            in_edge = incoming_by_target.get(f"{nid}:x")
            sizes = p.get("sizes", [2, 2])
            n_out = len(sizes) if isinstance(sizes, list) and sizes else 2
            for i in range(n_out):
                if in_edge:
                    shp = list(in_edge[1])
                    if isinstance(sizes, list) and isinstance(sizes[i], int):
                        shp[-1] = sizes[i]
                    out_shapes[f"out_{i}"] = shp

        elif node.type == "RoPE":
            in_edge = incoming_by_target.get(f"{nid}:x")
            out_shapes["out"] = in_edge[1] if in_edge else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), blueprint.global_config.d_model]
        elif node.type == "Concat":
            n_in = int(p.get("num_inputs", 2))
            first = incoming_by_target.get(f"{nid}:in_0")
            if first:
                out_shapes["out"] = list(first[1])

        elif node.type == "LearnableParam":
            shp_raw = p.get("shape", [1])
            shp_ints = [int(x) for x in shp_raw] if isinstance(shp_raw, list) else [1]
            out_shapes["out"] = list(shp_ints)
            numel = 1
            for d in shp_ints:
                numel *= max(1, d)
            ledger.body_params += numel * param_mult
            ledger.active_body_params += numel * param_mult

        elif node.type == "Scan_Core":
            u_edge = incoming_by_target.get(f"{nid}:u")
            if u_edge:
                out_shapes["out"] = list(u_edge[1])
                out_shapes["state_out"] = list(u_edge[1])

        elif node.type == "TensorWrangle":
            module = f"{subgraph_id or 'root'}.{nid}"
            if override_sg is None:
                # Custom operators are real nn.Module subclasses; their init_code may
                # declare learnable tensors that the native-module ledger never saw.
                w_params, w_uncertain = parse_wrangle_init_params(str(p.get("init_code", "")))
                stat = wrangle_param_stat(str(p.get("init_code", "")))
                ledger.body_params += w_params * param_mult
                ledger.active_body_params += int(round(w_params * param_mult * active_scale))
                ledger.mark(module, "params", stat)
                # forward_code is arbitrary Python: a FLOPs number here would be a
                # silent lie, so it is reported as Unknown instead of 0.
                ledger.mark(
                    module,
                    "flops",
                    StatValue.unknown(
                        "TensorWrangle forward_code is arbitrary; FLOPs cannot be measured statically"
                    ),
                )
                if w_uncertain or stat.kind == "unknown":
                    key = f"wrangle-params:{subgraph_id or 'root'}:{nid}"
                    if key not in emitted_diag_keys:
                        emitted_diag_keys.add(key)
                        diagnostics.append(
                            LintDiagnostic(
                                node_id=nid,
                                subgraph_id=subgraph_id,
                                level="warn",
                                message=(
                                    f"TensorWrangle '{nid}' has init_code parameters that cannot be "
                                    f"fully resolved statically ({stat.format()} parameters); counted "
                                    f"{w_params} parameter(s) (fallback: 1 per nn.Parameter) and marked "
                                    f"{stat.kind.upper()} in the ledger."
                                ),
                            )
                        )
            outs = p.get("outputs", ["out"])
            out_shape_rules = p.get("output_shapes", {})
            if isinstance(outs, list):
                for out_name in outs:
                    rule = out_shape_rules.get(out_name, "") if isinstance(out_shape_rules, dict) else ""
                    if isinstance(rule, str) and rule.startswith("same_as(") and rule.endswith(")"):
                        ref_port = rule[len("same_as(") : -1].strip()
                        ref_edge = incoming_by_target.get(f"{nid}:{ref_port}")
                        if ref_edge:
                            out_shapes[str(out_name)] = list(ref_edge[1])
                    else:
                        # Fallback to first available input shape
                        ins = p.get("inputs", ["x"])
                        if isinstance(ins, list) and ins:
                            first_e = incoming_by_target.get(f"{nid}:{ins[0]}")
                            if first_e:
                                out_shapes[str(out_name)] = list(first_e[1])

        # An L3 takeover replaces the native module: roll its parameter contribution
        # back and count the materialized graph node-by-node instead. FLOPs keep the
        # native static estimate (marked estimated) because the graph may compute
        # something entirely different.
        if override_sg is not None:
            ledger.body_params, ledger.active_body_params, ledger.embed_head_params = params_before
            module = f"{subgraph_id or 'root'}.{nid}"
            _count_l3_graph_params(
                override_sg,
                module=module,
                param_mult=param_mult,
                active_scale=active_scale,
                ledger=ledger,
                blueprint=blueprint,
                subgraph_id=subgraph_id,
                diagnostics=diagnostics,
                emitted_diag_keys=emitted_diag_keys,
            )
            ledger.mark(
                module,
                "flops",
                StatValue.estimated(
                    ledger.flops_per_token - flops_before,
                    "materialized L3 graph: FLOPs keep the native module's static estimate",
                ),
            )

        if nid in node_to_loop:
            _lid = node_to_loop[nid]
            body_flops_by_loop[_lid] = (
                body_flops_by_loop.get(_lid, 0) + (ledger.flops_per_token - flops_before)
            )

        # Propagate outgoing edges
        for port, shp in out_shapes.items():
            src_key = f"{nid}:{port}"
            for e in outgoing_by_src.get(src_key, []):
                edge_shapes[e.id] = shp
                incoming_by_target[e.target] = (e, shp)
                if e.target.startswith("out:"):
                    out_port_shapes[e.target.split(":", 1)[1]] = shp

    return out_port_shapes


def _duplicate_input_edge_diagnostics(
    blueprint: ArchBlueprint, allowed_targets: frozenset[str] = frozenset()
) -> list[LintDiagnostic]:
    """Flag input ports fed by more than one producer (old projects, RC1 B4).

    Loop body entries are the documented exception: the external initial edge and
    the Loop:state feedback edge both target the same input port.
    """
    graphs: list[tuple[str | None, list[NodeDef], list[EdgeDef]]] = [
        (None, blueprint.graph.nodes, blueprint.graph.edges)
    ]
    graphs.extend((sg_id, sg.nodes, sg.edges) for sg_id, sg in blueprint.subgraphs.items())
    graphs.extend((f"L3:{l3_id}", sg.nodes, sg.edges) for l3_id, sg in blueprint.l3_graphs.items())
    diagnostics: list[LintDiagnostic] = []
    for subgraph_id, _nodes, edges in graphs:
        by_target: dict[str, list[EdgeDef]] = {}
        for edge in edges:
            by_target.setdefault(edge.target, []).append(edge)
        for target, producers in by_target.items():
            if len(producers) < 2:
                continue
            if subgraph_id is None and target in allowed_targets:
                continue
            sources = ", ".join(f"'{e.source}'" for e in producers)
            diagnostics.append(
                LintDiagnostic(
                    node_id=target.split(":", 1)[0],
                    subgraph_id=subgraph_id,
                    level="error",
                    message=(
                        f"Input port '{target}' has {len(producers)} incoming links ({sources}); "
                        "only the last producer is used. Remove the duplicate link."
                    ),
                )
            )
    return diagnostics


def _mod_causality_diagnostics(blueprint: ArchBlueprint) -> list[LintDiagnostic]:
    """Warn about an explicit leaky MoD router (``routing_mode='legacy'``).

    The migration upgrades a *missing* routing_mode; an explicit ``legacy`` is never
    rewritten, but it must not be silent either: this warning names the node and says
    that export/Wind Tunnel refuse it.  Emitted from the static analysis every time the
    blueprint is recomputed, so the GUI ledger and the CLI both show it.
    """
    diagnostics: list[LintDiagnostic] = []
    for scope, graph in [
        (None, blueprint.graph),
        *[(sid, sg) for sid, sg in blueprint.subgraphs.items()],
        *[(f"L3:{lid}", sg) for lid, sg in blueprint.l3_graphs.items()],
    ]:
        for node in graph.nodes:
            if node.type not in ("Repeat", "Loop", "SwiGLU"):
                continue
            try:
                if float(node.params.get("mod_capacity", 1.0)) >= 1.0:
                    continue
            except (TypeError, ValueError):
                continue
            mode = str(node.params.get("routing_mode", DEFAULT_MOD_ROUTING_MODE))
            if mode in CAUSAL_MOD_ROUTING_MODES:
                continue
            diagnostics.append(
                LintDiagnostic(
                    node_id=node.id,
                    subgraph_id=scope,
                    level="warn",
                    message=(
                        f"{node.type} '{node.id}': routing_mode={mode!r} computes the MoD "
                        "top-k over the whole sequence, so future tokens decide which earlier "
                        "tokens are processed (training-time leakage). Export and the Wind "
                        "Tunnel refuse it; set routing_mode='causal_threshold' to train, or "
                        "keep 'legacy' as an explicitly labelled inference-only experiment."
                    ),
                )
            )
    return diagnostics


def infer_shapes_and_ledger(blueprint: ArchBlueprint, dag: CompiledDAG) -> InferenceResult:
    """Infer symbolic tensor shapes along topological order and compute split ledger."""
    # Defence in depth: a GUI display label stored on a live in-memory blueprint
    # (``mod_scope='ffn_only [EXPERIMENTAL]'``) is presentation, never a value.  Strip it
    # here too so the shape/ledger path and the capability validator never see it as an
    # unknown (NOT_IMPLEMENTED) value, even when the caller skipped load/export.
    from weasellm.compiler.migration import canonicalize_legacy_blueprint

    blueprint, migration_diagnostics = canonicalize_legacy_blueprint(blueprint)
    edge_shapes: dict[str, TensorShape] = {}
    diagnostics: list[LintDiagnostic] = list(dag.diagnostics)
    diagnostics.extend(migration_diagnostics)
    ledger = LedgerSummary()
    ledger.physical_depth = int(dag.total_residual_layers)
    ledger.execution_depth = int(dag.execution_residual_layers)

    root_in = {
        port: [SymbolicDim(axis="B"), SymbolicDim(axis="S")]
        for port in blueprint.graph.inputs
    }

    param_registry: dict[str, ParamIdentity] = {}
    seen_param_ids: set[str] = set()
    binding_plan = resolve_weight_bindings(blueprint)
    semantics = derive_model_semantics(
        blueprint, binding_plan=binding_plan, total_layers=dag.total_residual_layers
    )
    diagnostics.extend(binding_plan.diagnostics)
    diagnostics.extend(
        _duplicate_input_edge_diagnostics(blueprint, frozenset(dag.loop_entry_targets))
    )
    seen_binding_keys: set[str] = set()
    emitted_diag_keys: set[str] = set()

    # The Loop:state feedback edges are handled by the loop controller; shape flow
    # uses the external initial edge for the body input.
    root_edges = [
        e for e in blueprint.graph.edges if e.id not in dag.loop_feedback_edge_ids
    ]
    _infer_graph(
        blueprint.graph.nodes,
        root_edges,
        dag.root_order,
        root_in,
        blueprint,
        dag,
        edge_shapes,
        diagnostics,
        ledger,
        param_registry=param_registry,
        seen_param_ids=seen_param_ids,
        binding_plan=binding_plan,
        seen_binding_keys=seen_binding_keys,
        emitted_diag_keys=emitted_diag_keys,
        semantics=semantics,
        loop_regions=dag.loop_regions,
    )

    ledger.total_params = ledger.body_params + ledger.embed_head_params
    ledger.weights_fp16_mb = (ledger.total_params * 2) / (1024**2)
    ledger.weights_q4_mb = (ledger.total_params * 0.5) / (1024**2)

    # Parameters that no code path consumes are flagged once per blueprint definition,
    # and every enum-like value is checked against the single capability registry.
    _emit_capability_diagnostics(blueprint, diagnostics, semantics)
    diagnostics.extend(_mod_causality_diagnostics(blueprint))

    if blueprint.l3_graphs:
        # Bare (legacy) keys shared by several scopes are ignored by codegen; say so
        # instead of silently showing an override that never reaches the model.
        owners = l3_scope_owners(blueprint)
        for mod_id in blueprint.l3_graphs:
            if "." in mod_id:
                continue
            scopes = owners.get(mod_id, [])
            if len(scopes) > 1:
                diagnostics.append(
                    LintDiagnostic(
                        node_id=mod_id,
                        subgraph_id=f"L3:{mod_id}",
                        level="warn",
                        message=(
                            f"Bare L3 override key '{mod_id}' is ambiguous across scopes "
                            f"({', '.join(scopes)}) and is ignored; "
                            f"{l3_migration_hint(mod_id, scopes)}"
                        ),
                    )
                )

    return InferenceResult(
        edge_shapes=edge_shapes,
        ledger=ledger,
        diagnostics=diagnostics,
    )
