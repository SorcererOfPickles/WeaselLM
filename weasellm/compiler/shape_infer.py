"""Multi-axis symbolic shape inference, split param/FLOPs ledger, and static linter."""

from __future__ import annotations

from dataclasses import dataclass, field

from weasellm.compiler.dag import CompiledDAG
from weasellm.compiler.weight_binding import WeightBindingPlan, resolve_weight_bindings
from weasellm.registry.nodes import NODE_REGISTRY, ParamIdentity, ResourceContext, resolve_node_ports
from weasellm.schema import (
    ArchBlueprint,
    DimExpr,
    EdgeDef,
    LintDiagnostic,
    NodeDef,
    SymbolicDim,
    TensorShape,
)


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
    kv_cache_32k_gb: float = 0.0
    kv_cache_128k_gb: float = 0.0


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
) -> dict[str, TensorShape]:
    if param_registry is None:
        param_registry = {}
    if seen_param_ids is None:
        seen_param_ids = set()
    if seen_binding_keys is None:
        seen_binding_keys = set()
    node_map = {n.id: n for n in nodes}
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
    has_embed = any(n.type == "TokenEmbedding" for n in blueprint.graph.nodes)

    def _seq_scale(edge: tuple[EdgeDef, TensorShape] | None) -> float:
        if edge is not None and len(edge[1]) >= 2 and isinstance(edge[1][1], SymbolicDim):
            return edge[1][1].num / max(1, edge[1][1].den)
        return 1.0

    out_port_shapes: dict[str, TensorShape] = {}

    for nid in order:
        node = node_map[nid]
        p = node.params
        out_shapes: dict[str, TensorShape] = {}

        if node.type in ("Linear", "RMSNorm", "Add", "SwiGLU", "MTP", "TokenEmbedding", "Attention"):
            spec = NODE_REGISTRY[node.type]
            eff_p = (
                {"n_heads": blueprint.global_config.n_heads, "n_kv_heads": blueprint.global_config.n_kv_heads, **p}
                if node.type == "Attention"
                else p
            )
            in_ports, _ = resolve_node_ports(node, blueprint.subgraphs)
            in_shapes_map: dict[str, TensorShape] = {}
            for port in in_ports:
                edge = incoming_by_target.get(f"{nid}:{port}")
                if edge is not None:
                    in_shapes_map[port] = edge[1]

            if node.type == "TokenEmbedding":
                dim_e = int(eff_p.get("dim", blueprint.global_config.d_model))
                v_size_e = int(eff_p.get("vocab_size", vocab_size))
                param_registry["embed"] = ParamIdentity(param_id="embed", shape=(v_size_e, dim_e))
                param_registry[nid] = ParamIdentity(param_id=nid, shape=(v_size_e, dim_e))
                seen_param_ids.add("embed")
                seen_param_ids.add(nid)

            if node.type == "Add":
                edge_a = incoming_by_target.get(f"{nid}:a")
                edge_b = incoming_by_target.get(f"{nid}:b")
                if edge_a and edge_b and not _shapes_equal(edge_a[1], edge_b[1]):
                    diagnostics.append(
                        LintDiagnostic(
                            node_id=nid,
                            subgraph_id=subgraph_id,
                            level="error",
                            message=f"Add shape mismatch: {_format_shape(edge_a[1])} vs {_format_shape(edge_b[1])}",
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
                param_registry=param_registry,
                seen_param_ids=seen_param_ids,
            )
            if spec.validate_config is not None:
                for diag in spec.validate_config(nid, eff_p, subgraph_id):
                    diagnostics.append(LintDiagnostic(**diag))
            if spec.infer_shape is not None:
                out_shapes = spec.infer_shape(eff_p, in_shapes_map, ctx)
            if spec.count_params is not None:
                skip_count = False
                bt = binding_plan.get(subgraph_id, nid) if binding_plan is not None else None
                param_ctx = ctx
                if bt is not None and bt.mode != "unique":
                    if bt.canonical_key in seen_binding_keys:
                        skip_count = True
                    else:
                        seen_binding_keys.add(bt.canonical_key)
                        param_ctx = ResourceContext(
                            d_model=ctx.d_model,
                            vocab_size=ctx.vocab_size,
                            seq_len=ctx.seq_len,
                            param_mult=1,
                            flops_mult=ctx.flops_mult,
                            seq_scale=ctx.seq_scale,
                            active_scale=ctx.active_scale,
                            has_embed=ctx.has_embed,
                            param_registry=ctx.param_registry,
                            seen_param_ids=ctx.seen_param_ids,
                        )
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
                ledger.flops_per_token += spec.estimate_flops(eff_p, ctx)
            if node.type == "Attention":
                dim_a = int(eff_p.get("dim", blueprint.global_config.d_model))
                n_heads_a = max(1, int(eff_p.get("n_heads", blueprint.global_config.n_heads)))
                n_kv_heads_a = int(eff_p.get("n_kv_heads", blueprint.global_config.n_kv_heads))
                kv_dim_a = n_kv_heads_a * (dim_a // n_heads_a)
                kv_bytes_per_tok = 2 * kv_dim_a * 2  # K and V in fp16 (2 bytes)
                ledger.kv_cache_32k_gb += (kv_bytes_per_tok * 32768 * s_scale * param_mult) / (1024**3)
                ledger.kv_cache_128k_gb += (kv_bytes_per_tok * 131072 * s_scale * param_mult) / (1024**3)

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
            ledger.body_params += attn_params * param_mult
            ledger.active_body_params += int(round(attn_params * param_mult * active_scale))
            ledger.flops_per_token += int(round((2 * attn_params + 4 * dim * seq_len * s_scale) * eff_flops_mult * s_scale * active_scale))
            kv_bytes_per_tok = 2 * kv_dim * 2  # K and V in fp16 (2 bytes)
            ledger.kv_cache_32k_gb += (kv_bytes_per_tok * 32768 * s_scale * param_mult) / (1024**3)
            ledger.kv_cache_128k_gb += (kv_bytes_per_tok * 131072 * s_scale * param_mult) / (1024**3)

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
            ledger.body_params += mla_params * param_mult
            ledger.active_body_params += int(round(mla_params * param_mult * active_scale))
            ledger.flops_per_token += int(round((2 * mla_params + 4 * n_heads * (d_nope + d_rope) * seq_len * s_scale) * eff_flops_mult * s_scale * active_scale))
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
            ledger.body_params += (router_params + num_experts * expert_params + shared_params) * param_mult
            active_p = router_params + top_k * expert_params + shared_params
            ledger.active_body_params += int(round(active_p * param_mult * active_scale))
            ledger.flops_per_token += int(round(2 * active_p * eff_flops_mult * s_scale * active_scale))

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
                if not _shapes_equal(edge_a[1], edge_b[1]):
                    diagnostics.append(
                        LintDiagnostic(
                            node_id=nid,
                            subgraph_id=subgraph_id,
                            level="error",
                            message=f"Add shape mismatch: {_format_shape(edge_a[1])} vs {_format_shape(edge_b[1])}",
                        )
                    )
                out_shapes["out"] = edge_a[1]
            elif edge_a:
                out_shapes["out"] = edge_a[1]
            elif edge_b:
                out_shapes["out"] = edge_b[1]

        elif node.type == "Repeat":
            sg_name = str(p.get("subgraph", ""))
            times = int(p.get("times", 1))
            sw = bool(p.get("share_weights", False))
            inner_layers = max(1, int(p.get("inner_layers", 1))) if sw else 1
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
                    e = incoming_by_target.get(f"{nid}:{port}")
                    if e is not None:
                        sg_in[port] = e[1]
                mod_cap = float(p.get("mod_capacity", 1.0))
                mod_scope = str(p.get("mod_scope", "block"))
                child_param_mult = multiplier * (inner_layers if sw else times)
                child_flops_mult = eff_flops_mult * (times * inner_layers if sw else times)
                child_active = active_scale * (mod_cap if (mod_cap < 1.0 and mod_scope == "block") else 1.0)
                if mod_cap < 1.0 and mod_scope == "block":
                    dim_r = int(blueprint.global_config.d_model)
                    bt_rep = binding_plan.get(subgraph_id, nid) if binding_plan is not None else None
                    if bt_rep is not None and bt_rep.mode != "unique":
                        if bt_rep.canonical_key not in seen_binding_keys:
                            seen_binding_keys.add(bt_rep.canonical_key)
                            ledger.body_params += dim_r
                            ledger.active_body_params += dim_r
                    else:
                        ledger.body_params += dim_r * child_param_mult
                        ledger.active_body_params += dim_r * child_param_mult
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
                    share_weights=share_weights or sw,
                    param_registry=param_registry,
                    seen_param_ids=seen_param_ids,
                    binding_plan=binding_plan,
                    seen_binding_keys=seen_binding_keys,
                )
                out_shapes.update(sg_out)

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

        elif node.type == "SDPA_Core":
            q_edge = incoming_by_target.get(f"{nid}:q")
            if q_edge:
                out_shapes["out"] = list(q_edge[1])

        elif node.type == "Scan_Core":
            u_edge = incoming_by_target.get(f"{nid}:u")
            if u_edge:
                out_shapes["out"] = list(u_edge[1])
                out_shapes["state_out"] = list(u_edge[1])

        elif node.type == "TensorWrangle":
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

        # Propagate outgoing edges
        for port, shp in out_shapes.items():
            src_key = f"{nid}:{port}"
            for e in outgoing_by_src.get(src_key, []):
                edge_shapes[e.id] = shp
                incoming_by_target[e.target] = (e, shp)
                if e.target.startswith("out:"):
                    out_port_shapes[e.target.split(":", 1)[1]] = shp

    return out_port_shapes


def infer_shapes_and_ledger(blueprint: ArchBlueprint, dag: CompiledDAG) -> InferenceResult:
    """Infer symbolic tensor shapes along topological order and compute split ledger."""
    edge_shapes: dict[str, TensorShape] = {}
    diagnostics: list[LintDiagnostic] = list(dag.diagnostics)
    ledger = LedgerSummary()

    root_in = {
        port: [SymbolicDim(axis="B"), SymbolicDim(axis="S")]
        for port in blueprint.graph.inputs
    }

    param_registry: dict[str, ParamIdentity] = {}
    seen_param_ids: set[str] = set()
    binding_plan = resolve_weight_bindings(blueprint)
    diagnostics.extend(binding_plan.diagnostics)
    seen_binding_keys: set[str] = set()

    _infer_graph(
        blueprint.graph.nodes,
        blueprint.graph.edges,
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
    )

    ledger.total_params = ledger.body_params + ledger.embed_head_params
    ledger.weights_fp16_mb = (ledger.total_params * 2) / (1024**2)
    ledger.weights_q4_mb = (ledger.total_params * 0.5) / (1024**2)

    if blueprint.l3_graphs:
        for mod_id in blueprint.l3_graphs:
            cls_suffix = "".join(part.capitalize() for part in mod_id.split("_") if part)
            diagnostics.append(
                LintDiagnostic(
                    node_id=mod_id,
                    subgraph_id=f"L3:{mod_id}",
                    level="warn",
                    message=f"L3 自定义图已接管模块: {mod_id}（导出将使用 L3Module_{cls_suffix}）",
                )
            )

    return InferenceResult(
        edge_shapes=edge_shapes,
        ledger=ledger,
        diagnostics=diagnostics,
    )
