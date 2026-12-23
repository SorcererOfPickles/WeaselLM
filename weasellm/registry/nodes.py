"""Metadata, default params, and dynamic port rules for the 10 v0.4 primitives."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Literal

from weasellm.schema import (
    ArchBlueprint,
    NodeDef,
    NodeType,
    ParamValue,
    SubgraphDef,
    SymbolicDim,
    TensorShape,
)

from weasellm.registry.capabilities import (
    DEFAULT_MOD_ROUTING_MODE,
    LINEAR_ATTN_CHUNK,
    NOT_IMPLEMENTED,
    validate_params as validate_capability_params,
)

if TYPE_CHECKING:  # pragma: no cover - typing only (weight_binding imports schema only)
    from weasellm.compiler.weight_binding import WeightBindingPlan


@dataclass(frozen=True)
class ParamIdentity:
    """Identity and shape metadata for a registered parameter tensor.

    ``role`` is the canonical semantic role (see :class:`ModelSemantics`); it lets
    accounting handlers classify a tensor by *meaning* instead of by the node id a
    user happened to type (``embed`` today, ``zz1`` after a rename).
    """

    param_id: str
    shape: tuple[int, ...]
    dtype: str = "fp16"
    tied_to: str | None = None
    role: str | None = None


@dataclass(frozen=True)
class ResourceContext:
    """Context passed to node resource-accounting handlers."""

    d_model: int
    vocab_size: int
    seq_len: int
    param_mult: int = 1
    flops_mult: float = 1.0
    seq_scale: float = 1.0
    active_scale: float = 1.0
    has_embed: bool = True
    n_heads: int = 1
    n_kv_heads: int = 1
    param_registry: dict[str, ParamIdentity] = field(default_factory=dict)
    seen_param_ids: set[str] = field(default_factory=set)
    #: Canonical role of the node currently being accounted (``embedding`` / ``head`` /
    #: ``body`` / ``extra_head``).  ``None`` keeps the pre-RC2 shape heuristic available
    #: for direct handler unit tests that build a bare ``ResourceContext``.
    param_role: str | None = None


# ---------------------------------------------------------------------------
# Canonical model semantics: derive roles structurally, never from node names
# ---------------------------------------------------------------------------

EMBEDDING_ROLE = "embedding"
HEAD_ROLE = "head"
BODY_ROLE = "body"
EXTRA_HEAD_ROLE = "extra_head"
PARAM_CLASSIFICATION_ROLES = (EMBEDDING_ROLE, HEAD_ROLE, BODY_ROLE, EXTRA_HEAD_ROLE)

#: Node types that act as an output projection when they terminate a graph.
_OUTPUT_PROJECTION_TYPES = frozenset({"Linear", "MTP", "TokenEmbedding"})
#: Node types that act as a (final) normalisation between the stack and the head.
_NORM_NODE_TYPES = frozenset({"RMSNorm", "Norm"})


@dataclass(frozen=True)
class ModelSemantics:
    """Canonical, name-free roles derived from a Blueprint + Node Registry.

    Every generated artifact (``model.py``, ``config.json``, ``train_example.py``,
    ``bench.py``, ``baseline_spec.json``) is produced from this object, so downstream
    scripts never hard-code ``embed`` / ``lm_head`` / ``layers`` / ``final_norm``.

    ``param_roles`` maps a *root-graph* node id to one of
    :data:`PARAM_CLASSIFICATION_ROLES`; ``subgraph_param_roles`` does the same per
    subgraph.  The tuples ``embedding``/``head``/``layers``/``final_norm``/
    ``extra_heads`` are the canonical structural roles.
    """

    embedding: tuple[str, ...] = ()
    head: tuple[str, ...] = ()
    layers: tuple[str, ...] = ()
    final_norm: tuple[str, ...] = ()
    extra_heads: tuple[str, ...] = ()
    #: Physical residual depth: distinct residual stages owned by the graph (a Loop
    #: node owns ``body_layers`` block sets -- default 1 -- no matter how many
    #: execution passes ``times`` runs; a static stack owns ``times`` layers).  This
    #: is the authoritative ``SEMANTICS["n_layers"]`` value and the exported
    #: ``config.semantics.n_layers``.
    n_layers: int = 1
    #: Design-time layer count (``global_config.n_layers``, the ``$n_layers``
    #: variable).  For a loop / short Repeat expansion this legitimately differs
    #: from ``n_layers``; it is exported as the top-level ``config.n_layers`` and
    #: compared against the model's declared design depth, never against the
    #: physical depth.
    design_n_layers: int = 1
    #: Attention head counts actually emitted by the graph.  ``None`` means the
    #: graph uses more than one distinct (n_heads, n_kv_heads) pair, so there is no
    #: single model-wide count to compare against the design-time config field.
    n_heads: int | None = None
    n_kv_heads: int | None = None
    #: Design-time head counts from ``global_config`` (the top-level config fields).
    design_n_heads: int = 0
    design_n_kv_heads: int = 0
    vocab_size: int = 0
    d_model: int = 0
    tied: bool = False
    tie_map: dict[str, str] = field(default_factory=dict)
    param_roles: dict[str, str] = field(default_factory=dict)
    subgraph_param_roles: dict[str, dict[str, str]] = field(default_factory=dict)
    shared_groups: list[list[str]] = field(default_factory=list)

    def role_of(self, node_id: str, subgraph_id: str | None = None) -> str:
        """Canonical parameter role of one node (defaults to ``body``)."""
        if subgraph_id is None:
            return self.param_roles.get(node_id, BODY_ROLE)
        return self.subgraph_param_roles.get(subgraph_id, {}).get(node_id, BODY_ROLE)

    def to_public_dict(self) -> dict[str, Any]:
        """JSON/Python-literal friendly payload emitted into generated artifacts."""
        return {
            "embedding": list(self.embedding),
            "head": list(self.head),
            "layers": list(self.layers),
            "final_norm": list(self.final_norm),
            "extra_heads": list(self.extra_heads),
            "n_layers": int(self.n_layers),
            "design_n_layers": int(self.design_n_layers),
            "n_heads": None if self.n_heads is None else int(self.n_heads),
            "n_kv_heads": None if self.n_kv_heads is None else int(self.n_kv_heads),
            "design_n_heads": int(self.design_n_heads),
            "design_n_kv_heads": int(self.design_n_kv_heads),
            "vocab_size": int(self.vocab_size),
            "d_model": int(self.d_model),
            "tied": bool(self.tied),
            "tie_map": dict(self.tie_map),
            "param_roles": dict(self.param_roles),
            "subgraph_param_roles": {
                sg_id: dict(roles) for sg_id, roles in self.subgraph_param_roles.items()
            },
            "shared_groups": [list(group) for group in self.shared_groups],
        }


def _producers_of(edges: list[Any], node_id: str) -> list[str]:
    """Node ids feeding ``node_id`` (graph inputs are not nodes and are skipped)."""
    out: list[str] = []
    for edge in edges:
        src = edge.source.split(":", 1)[0]
        if edge.target.split(":", 1)[0] == node_id and src != "in" and src not in out:
            out.append(src)
    return out


def _trace_output_projection(
    start: str,
    node_map: dict[str, NodeDef],
    edges: list[Any],
) -> str | None:
    """Nearest parameterised projection on the path from ``start`` to a graph output.

    Walks upstream through structural ops (Norm/Add/Reshape/...) and stops at a
    ``Repeat`` boundary: a module inside the repeated stack is not the graph's output
    head.  This is what makes the head role independent of the node's id.
    """
    frontier = [start]
    visited: set[str] = set()
    while frontier:
        nid = frontier.pop(0)
        if nid in visited or nid not in node_map:
            continue
        visited.add(nid)
        node = node_map[nid]
        if node.type in _OUTPUT_PROJECTION_TYPES:
            return nid
        if node.type in ("Repeat", "Loop"):
            continue
        frontier.extend(_producers_of(edges, nid))
    return None


def _final_norms(
    head_ids: tuple[str, ...],
    node_map: dict[str, NodeDef],
    edges: list[Any],
) -> tuple[str, ...]:
    """Nearest norm node(s) between the residual stack and the output head."""
    found: list[str] = []
    for head_id in head_ids:
        frontier = _producers_of(edges, head_id)
        visited: set[str] = set()
        while frontier:
            nid = frontier.pop(0)
            if nid in visited:
                continue
            visited.add(nid)
            node = node_map.get(nid)
            if node is None or node.type in ("Repeat", "Loop"):
                # The repeated stack is a module boundary: a norm inside it is the
                # block's pre-norm, not the model's final norm.
                continue
            if node.type in _NORM_NODE_TYPES:
                if nid not in found:
                    found.append(nid)
                break
            frontier.extend(_producers_of(edges, nid))
    return tuple(found)


def _roles_for_graph(
    nodes: list[NodeDef],
    edges: list[Any],
) -> tuple[
    dict[str, str],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Derive (param_roles, embedding, head, final_norm, extra_heads) for one graph."""
    node_map = {n.id: n for n in nodes}
    embedding = tuple(n.id for n in nodes if n.type == "TokenEmbedding")
    extra_heads = tuple(n.id for n in nodes if n.type == "MTP")

    output_producers: list[str] = []
    for edge in edges:
        if not edge.target.startswith("out:"):
            continue
        src = edge.source.split(":", 1)[0]
        if src in node_map and src not in output_producers:
            output_producers.append(src)

    head: list[str] = []
    for producer in output_producers:
        projection = _trace_output_projection(producer, node_map, edges)
        if projection is not None and projection in embedding:
            # A tied model can emit logits straight from the embedding: that node keeps
            # its embedding role (it is one tensor doing both jobs).
            continue
        if projection is not None and projection in extra_heads:
            # MTP-style auxiliary heads are classified as ``extra_head``, not ``head``.
            continue
        if projection is not None and projection not in head:
            head.append(projection)
    # A tied Linear is an output head even when another node terminates the graph
    # (e.g. an explicit transpose/reshape after it).
    for node in nodes:
        if (
            node.type == "Linear"
            and bool(node.params.get("tie_weights", False))
            and node.id not in head
            and node.id not in embedding
        ):
            head.append(node.id)

    roles = {n.id: BODY_ROLE for n in nodes}
    for nid in embedding:
        roles[nid] = EMBEDDING_ROLE
    for nid in head:
        roles[nid] = HEAD_ROLE
    for nid in extra_heads:
        roles[nid] = EXTRA_HEAD_ROLE

    return roles, embedding, tuple(head), _final_norms(tuple(head), node_map, edges), extra_heads


def _node_vocab_size(
    node_map: dict[str, NodeDef],
    head: tuple[str, ...],
    embedding: tuple[str, ...],
    fallback: int,
) -> int:
    """Vocabulary of the actual output projection/embedding, not of ``global_config``."""
    for nid in (*head, *embedding):
        params = node_map[nid].params
        for key in ("out_dim", "vocab_size"):
            value = params.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return int(value)
    return int(fallback)


def derive_model_semantics(
    blueprint: ArchBlueprint,
    *,
    binding_plan: "WeightBindingPlan | None" = None,
    total_layers: int | None = None,
) -> ModelSemantics:
    """Derive the canonical roles of a (resolved) blueprint.

    This is the single source of truth used by codegen, shape inference, the export
    writer and the generated Wind-Tunnel script.  Nothing here looks at node *names*:
    roles come from node types, graph topology and the weight-binding plan.
    """
    graph = blueprint.graph
    node_map = {n.id: n for n in graph.nodes}
    param_roles, embedding, head, final_norm, extra_heads = _roles_for_graph(
        graph.nodes, graph.edges
    )
    # Loop is a pure controller (no residual stages, no params beyond an optional
    # loop_norm), so only Repeat stacks are layer-owning root nodes here.
    layers = tuple(n.id for n in graph.nodes if n.type == "Repeat")

    tie_map: dict[str, str] = {}
    for head_id in head:
        node = node_map[head_id]
        if node.type == "Linear" and bool(node.params.get("tie_weights", False)):
            target = str(node.params.get("tie_to", "")).strip()
            if target:
                tie_map[head_id] = target
    # MTP extra heads share the output embedding by default (DeepSeek-V3 style).
    if embedding:
        for mtp_id in extra_heads:
            if bool(node_map[mtp_id].params.get("tie_weights", True)):
                tie_map.setdefault(mtp_id, embedding[0])
    if binding_plan is not None:
        for (sg_id, nid), target in getattr(binding_plan, "bindings", {}).items():
            if sg_id is not None or nid not in head:
                continue
            if getattr(target, "mode", "unique") != "explicit":
                continue
            target_ref = getattr(target, "target_ref", None)
            if target_ref is not None and target_ref[1] in embedding:
                tie_map.setdefault(nid, target_ref[1])

    subgraph_param_roles: dict[str, dict[str, str]] = {}
    for sg_id, sg in blueprint.subgraphs.items():
        sg_roles, _sg_embed, _sg_head, _sg_norm, _sg_extra = _roles_for_graph(
            sg.nodes, sg.edges
        )
        subgraph_param_roles[sg_id] = sg_roles

    shared_groups: list[list[str]] = []
    if binding_plan is not None:
        groups: dict[str, list[str]] = {}
        for (sg_id, nid), target in getattr(binding_plan, "bindings", {}).items():
            if getattr(target, "mode", "unique") == "unique":
                continue
            groups.setdefault(str(getattr(target, "canonical_key", "")), []).append(
                f"{sg_id or 'root'}:{nid}"
            )
        shared_groups = [sorted(members) for _key, members in sorted(groups.items()) if members]

    declared_layers = blueprint.global_config.n_layers
    n_layers = int(total_layers) if total_layers is not None else int(declared_layers)

    # The head counts that actually shape the emitted tensors.  A graph can override
    # n_heads / n_kv_heads per Attention/MLA node, so collect the concrete pairs; a
    # single pair is the model-wide semantic value, multiple pairs have no single
    # value (None) and only the design-time fields are comparable.
    head_pairs: set[tuple[int, int]] = set()
    for graph in (
        blueprint.graph,
        *blueprint.subgraphs.values(),
        *blueprint.l3_graphs.values(),
    ):
        for node in graph.nodes:
            if node.type not in ("Attention", "MLA", "SDPA_Core"):
                continue
            try:
                node_heads = int(node.params.get("n_heads", blueprint.global_config.n_heads))
            except (TypeError, ValueError):
                node_heads = int(blueprint.global_config.n_heads)
            try:
                node_kv = int(node.params.get("n_kv_heads", node_heads))
            except (TypeError, ValueError):
                node_kv = node_heads
            head_pairs.add((node_heads, node_kv))
    if len(head_pairs) == 1:
        n_heads, n_kv_heads = next(iter(head_pairs))
    elif not head_pairs:
        n_heads = int(blueprint.global_config.n_heads)
        n_kv_heads = int(blueprint.global_config.n_kv_heads)
    else:
        n_heads = n_kv_heads = None

    return ModelSemantics(
        embedding=embedding,
        head=head,
        layers=layers,
        final_norm=final_norm,
        extra_heads=extra_heads,
        n_layers=max(1, n_layers),
        design_n_layers=int(declared_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        design_n_heads=int(blueprint.global_config.n_heads),
        design_n_kv_heads=int(blueprint.global_config.n_kv_heads),
        vocab_size=_node_vocab_size(
            node_map, head, embedding, blueprint.global_config.vocab_size
        ),
        d_model=int(blueprint.global_config.d_model),
        tied=bool(tie_map),
        tie_map=tie_map,
        param_roles=param_roles,
        subgraph_param_roles=subgraph_param_roles,
        shared_groups=shared_groups,
    )


# ---------------------------------------------------------------------------
# Honest statistics accounting ("no silent zeros")
# ---------------------------------------------------------------------------

StatKind = Literal["exact", "estimated", "unknown"]

_COVERAGE_STATES = frozenset({"exact", "estimated", "unknown"})
CoverageState = Literal["exact", "estimated", "unknown"]


@dataclass(frozen=True)
class StatValue:
    """A measurement that is explicitly exact, estimated, or unknown.

    Static analysis cannot always resolve a parameter/FLOPs contribution (freely
    written :class:`TensorWrangle` code is the canonical example).  Collapsing such
    a contribution to ``0`` silently under-reports the model, so every measurable
    site carries its quality explicitly.  ``unknown`` values carry no number at all;
    callers must display :meth:`format` (``Unknown``) instead of a numeric field.
    """

    value: float | None = None
    kind: StatKind = "exact"
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _COVERAGE_STATES:
            raise ValueError(f"invalid StatValue kind: {self.kind!r}")
        if self.kind == "unknown" and self.value is not None:
            raise ValueError("unknown StatValue must not carry a numeric value")
        if self.kind != "unknown" and self.value is None:
            raise ValueError(f"{self.kind} StatValue requires a numeric value")

    @classmethod
    def exact(cls, value: float, detail: str = "") -> "StatValue":
        return cls(value=float(value), kind="exact", detail=detail)

    @classmethod
    def estimated(cls, value: float, detail: str = "") -> "StatValue":
        return cls(value=float(value), kind="estimated", detail=detail)

    @classmethod
    def unknown(cls, detail: str = "") -> "StatValue":
        return cls(value=None, kind="unknown", detail=detail)

    @property
    def is_exact(self) -> bool:
        return self.kind == "exact"

    @property
    def is_known(self) -> bool:
        return self.value is not None

    def format(self) -> str:
        """Display form: ``1,234`` / ``≈1,234`` / ``Unknown``."""
        if self.value is None:
            return "Unknown"
        rendered = f"{int(round(self.value)):,}"
        return rendered if self.kind == "exact" else f"≈{rendered}"


@dataclass(frozen=True)
class CoverageEntry:
    """Machine-checkable audit row for one registered node type.

    Each of the four handler columns is a :data:`CoverageState`:
    ``exact`` (implemented, statically exact), ``estimated`` (implemented, but a
    documented static fallback) or ``unknown`` (not statically computable - never
    reported as ``0``).  ``codegen`` tells whether ``_emit_module_init`` can emit
    the node as a module.
    """

    node_type: NodeType
    infer_shape: CoverageState
    count_params: CoverageState
    estimate_flops: CoverageState
    validate_config: CoverageState
    codegen: bool
    notes: str = ""

    def as_row(self) -> dict[str, Any]:
        """Dict form used by docs/tests (stable key order)."""
        return {
            "node_type": self.node_type,
            "infer_shape": self.infer_shape,
            "count_params": self.count_params,
            "estimate_flops": self.estimate_flops,
            "validate_config": self.validate_config,
            "codegen": self.codegen,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# TensorWrangle (L3 escape hatch) learnable-parameter static analysis
# ---------------------------------------------------------------------------

_WRANGLE_SHAPE_FUNCS = frozenset({"randn", "zeros", "ones", "empty", "full"})


def _call_name(func: Any) -> str | None:
    """Best-effort callee name for ``nn.Parameter`` / ``torch.randn`` style calls."""
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _int_literal(expr: Any) -> int | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return int(expr.value)
    return None


def _literal_tensor_numel(expr: Any) -> int | None:
    """Element count of a Python literal used as ``torch.tensor(<literal>)`` data."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
        return 1
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.USub, ast.UAdd)):
        return _literal_tensor_numel(expr.operand)
    if isinstance(expr, (ast.List, ast.Tuple)):
        if not expr.elts:
            return 0
        children = [_literal_tensor_numel(elt) for elt in expr.elts]
        if any(size is None for size in children):
            return None
        if len(set(children)) != 1:
            return None  # ragged literal: the tensor shape is ambiguous
        return len(expr.elts) * int(children[0])
    return None


def _shape_call_numel(call: Any) -> int | None:
    """Element count of ``torch.randn(...)`` / ``torch.zeros(...)`` shape calls."""
    args: list[Any] = list(call.args)
    if _call_name(call.func) == "full":
        args = args[:1]  # torch.full(shape, fill_value, ...)
    if not args:
        return None
    if len(args) == 1 and isinstance(args[0], (ast.List, ast.Tuple)):
        dims = [_int_literal(elt) for elt in args[0].elts]
    else:
        dims = [_int_literal(arg) for arg in args]
    total = 1
    for dim in dims:
        if dim is None or dim < 0:
            return None
        total *= dim
    return total


def _parameter_numel(expr: Any) -> int | None:
    """Static ``numel()`` of the tensor wrapped by a single ``nn.Parameter(...)`` call."""
    if isinstance(expr, ast.Call):
        name = _call_name(expr.func)
        if name == "tensor":
            return _literal_tensor_numel(expr.args[0]) if expr.args else None
        if name in _WRANGLE_SHAPE_FUNCS:
            return _shape_call_numel(expr)
    return None


def parse_wrangle_init_params(init_code: str) -> tuple[int, bool]:
    """Statically count learnable tensors created by a TensorWrangle ``init_code``.

    Returns ``(numel, uncertain)``. Only ``nn.Parameter(...)`` tensors are counted.
    Shape expressions that cannot be resolved statically fall back to one parameter
    per ``nn.Parameter`` occurrence and set ``uncertain`` so callers can mark the
    measurement as estimated/unknown instead of silently trusting the fallback.
    """
    src = (init_code or "").strip()
    if not src:
        return (0, False)
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError:
        fallback = src.count("nn.Parameter(")
        return (fallback, fallback > 0)

    total = 0
    occurrences = 0
    uncertain = False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _call_name(node.func) == "Parameter"):
            continue
        occurrences += 1
        numel = _parameter_numel(node.args[0]) if node.args else None
        if numel is None:
            uncertain = True
            total += 1
        else:
            total += numel
    unparsed = src.count("nn.Parameter(") - occurrences
    if unparsed > 0:
        # Dynamically assembled parameter lists: charge one each but flag the guess.
        uncertain = True
        total += unparsed
    return (total, uncertain)


def wrangle_param_stat(init_code: str) -> StatValue:
    """Honest :class:`StatValue` for a TensorWrangle's learnable tensors.

    * empty ``init_code`` -> exact zero
    * fully literal declarations -> exact
    * unresolved shapes / dynamic construction -> estimated (1 per ``nn.Parameter``)
    * unparseable Python -> unknown (the ledger keeps the syntactic lower bound as
      a legacy number, but the module is marked ``Unknown`` and never presented as 0)
    """
    src = (init_code or "").strip()
    if not src:
        return StatValue.exact(0)
    try:
        ast.parse(src, mode="exec")
    except SyntaxError:
        lower_bound = src.count("nn.Parameter(")
        return StatValue.unknown(
            f"init_code does not parse as Python; {lower_bound} nn.Parameter occurrence(s) "
            "are only a syntactic lower bound"
        )
    total, uncertain = parse_wrangle_init_params(src)
    if uncertain:
        return StatValue.estimated(
            total, "unresolved parameter shapes counted as 1 per nn.Parameter occurrence"
        )
    return StatValue.exact(total)


@dataclass(frozen=True)
class NodeSpec:
    """Static specification of an WeaselLM primitive block."""

    node_type: NodeType
    category: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    default_params: dict[str, ParamValue] = field(default_factory=dict)
    milestone: str = "M0"
    schema_version: str = "1.0"
    params_schema: dict[str, Any] = field(default_factory=dict)
    infer_shape: Callable[[dict[str, Any], dict[str, TensorShape], ResourceContext], dict[str, TensorShape]] | None = None
    count_params: Callable[[dict[str, Any], ResourceContext], tuple[int, int, int]] | None = None
    estimate_flops: Callable[[dict[str, Any], ResourceContext], int] | None = None
    validate_config: Callable[[str, dict[str, Any], str | None], list[dict[str, Any]]] | None = None
    emit_code: Any = None
    weight_binding: Any = None
    aux_loss_spec: Any = None
    runtime_state_spec: Any = None
    backend_hints: Any = None
    gui_meta: Any = None
    migrate_schema: Any = None


# ---------------------------------------------------------------------------
# V1 Node Handlers (First-Batch: Linear, RMSNorm, Add, SwiGLU, MTP)
# ---------------------------------------------------------------------------

def _rmsnorm_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    dim = int(p.get("dim", ctx.d_model))
    return {"out": in_shapes["x"] if "x" in in_shapes else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]}


def _rmsnorm_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    params = dim * ctx.param_mult
    return (params, params, 0)


def _rmsnorm_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    return int(round(2 * dim * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


def _swiglu_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    dim = int(p.get("dim", ctx.d_model))
    return {"out": in_shapes["x"] if "x" in in_shapes else [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]}


def _swiglu_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    mult = float(p.get("mult", 2.6667))
    d_ff = int(round(dim * mult))
    ffn_params = 3 * dim * d_ff
    ffn_mod_cap = float(p.get("mod_capacity", 1.0))
    eff_act = ctx.active_scale * (ffn_mod_cap if ffn_mod_cap < 1.0 else 1.0)
    router_p = dim if ffn_mod_cap < 1.0 else 0
    body = (ffn_params + router_p) * ctx.param_mult
    active_body = int(round((ffn_params * eff_act + router_p) * ctx.param_mult))
    return (body, active_body, 0)


def _swiglu_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    mult = float(p.get("mult", 2.6667))
    d_ff = int(round(dim * mult))
    ffn_params = 3 * dim * d_ff
    ffn_mod_cap = float(p.get("mod_capacity", 1.0))
    eff_act = ctx.active_scale * (ffn_mod_cap if ffn_mod_cap < 1.0 else 1.0)
    return int(round(2 * ffn_params * ctx.flops_mult * ctx.seq_scale * eff_act))


def _linear_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    out_dim = int(p.get("out_dim", ctx.vocab_size))
    if "x" in in_shapes:
        base_shp = list(in_shapes["x"])
        base_shp[-1] = out_dim
        return {"out": base_shp}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), out_dim]}


def _linear_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    if bool(p.get("tie_weights", False)):
        return (0, 0, 0)
    in_dim = int(p.get("in_dim", ctx.d_model))
    out_dim = int(p.get("out_dim", ctx.vocab_size))
    bias = bool(p.get("bias", False))
    lin_params = (in_dim * out_dim + (out_dim if bias else 0)) * ctx.param_mult
    # Classify by the canonical role derived from the graph topology.  The old
    # ``out_dim == vocab_size`` heuristic mis-billed any mid-stack projection that
    # happened to be vocabulary-wide, and broke as soon as the head was renamed or
    # resized.  ``param_role=None`` keeps that heuristic for bare unit tests only.
    if ctx.param_role is not None:
        is_head = ctx.param_role in (HEAD_ROLE, EXTRA_HEAD_ROLE)
    else:
        is_head = out_dim == ctx.vocab_size
    if is_head:
        return (0, 0, lin_params)
    return (lin_params, lin_params, 0)


def _linear_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    in_dim = int(p.get("in_dim", ctx.d_model))
    out_dim = int(p.get("out_dim", ctx.vocab_size))
    return int(round(2 * in_dim * out_dim * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


def _add_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    """Residual merge: output has the (only) non-broadcast operand's shape.

    ``Add`` supports equal shapes plus the explicit ``[B, T, D] + [D]`` bias
    broadcast; for the broadcast case the higher-rank operand is the output shape.
    """
    a = in_shapes.get("a")
    b = in_shapes.get("b")
    if a is not None and b is not None:
        return {"out": a if len(a) >= len(b) else b}
    if a is not None:
        return {"out": a}
    if b is not None:
        return {"out": b}
    return {}


def _add_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    if str(p.get("mode", "add")) == "weighted":
        params = 1 * ctx.param_mult
        return (params, params, 0)
    return (0, 0, 0)


def _add_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    return 0


def _add_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    if str(p.get("mode", "add")) == "gated":
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "Add(mode='gated') is not implemented yet",
            }
        ]
    return []


def _mtp_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    v_size = int(p.get("vocab_size", ctx.vocab_size))
    return {"aux": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), v_size]}


def _embedding_param_identity(ctx: ResourceContext) -> ParamIdentity | None:
    """The output-embedding tensor, found by *role* rather than by a fixed node id."""
    for ident in ctx.param_registry.values():
        if ident.role == EMBEDDING_ROLE:
            return ident
    # Legacy shim: ``ResourceContext`` literals built by old unit tests used the
    # canonical alias "embed" instead of a role.  shape_infer itself no longer writes
    # this key, so it can never shadow a renamed embedding node.
    return ctx.param_registry.get("embed")


def _mtp_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    tie_weights = bool(p.get("tie_weights", True))
    dim = int(p.get("dim", ctx.d_model))
    v_size = int(p.get("vocab_size", ctx.vocab_size))
    if tie_weights:
        embed_ident = _embedding_param_identity(ctx)
        if embed_ident is not None:
            if embed_ident.shape in ((v_size, dim), (dim, v_size)):
                return (0, 0, 0)
        elif ctx.has_embed:
            return (0, 0, 0)
    n_extra = int(p.get("num_extra_heads", 2))
    params = n_extra * dim * v_size * ctx.param_mult
    return (0, 0, params)


def _mtp_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    v_size = int(p.get("vocab_size", ctx.vocab_size))
    n_extra = int(p.get("num_extra_heads", 2))
    return int(round(2 * n_extra * dim * v_size * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


# ---------------------------------------------------------------------------
# V1.1 Node Handlers (TokenEmbedding, Attention, Repeat)
# ---------------------------------------------------------------------------

def _token_embedding_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    dim = int(p.get("dim", ctx.d_model))
    if "ids" in in_shapes:
        return {"out": [*in_shapes["ids"], dim]}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]}


def _token_embedding_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    v_size = int(p.get("vocab_size", ctx.vocab_size))
    params = v_size * dim * ctx.param_mult
    return (0, 0, params)


def _token_embedding_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    return 0


def _token_embedding_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    v_size = int(p.get("vocab_size", 1))
    dim = int(p.get("dim", 1))
    if v_size <= 0 or dim <= 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "TokenEmbedding vocab_size/dim must be > 0",
            }
        ]
    return []


def _attention_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    dim = int(p.get("dim", ctx.d_model))
    attn_mode = str(p.get("attn_mode", "self"))
    in_port = "q" if attn_mode == "cross" else "x"
    if in_port in in_shapes:
        return {"out": in_shapes[in_port]}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]}


def _attention_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    n_heads = max(1, int(p.get("n_heads", ctx.n_heads)))
    n_kv_heads = int(p.get("n_kv_heads", n_heads))
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    attn_params = (dim * dim + 2 * dim * kv_dim + dim * dim) + (
        2 * head_dim if bool(p.get("qk_norm", False)) else 0
    )
    # Value-residual (ResFormer) owns one scalar ``lam_v`` per attention module.
    if bool(p.get("value_residual", False)):
        attn_params += 1
    body = attn_params * ctx.param_mult
    active_body = int(round(attn_params * ctx.param_mult * ctx.active_scale))
    return (body, active_body, 0)


def _attention_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    n_heads = max(1, int(p.get("n_heads", ctx.n_heads)))
    n_kv_heads = int(p.get("n_kv_heads", n_heads))
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    attn_params = (dim * dim + 2 * dim * kv_dim + dim * dim) + (
        2 * head_dim if bool(p.get("qk_norm", False)) else 0
    )
    if str(p.get("mechanism", "sdpa")) == "linear":
        # Linear attention: the per-token cost is O(D * head_dim), not O(S * D).
        # Two D x Dv contractions per head (read the state, write the state) plus the
        # intra-chunk C x C triangle; see LINEAR_ATTN_CHUNK / FLOPS_BASIS.
        linear_term = 4 * dim * max(1, head_dim) + 2 * LINEAR_ATTN_CHUNK * dim
        return int(
            round(
                (2 * attn_params + linear_term)
                * ctx.flops_mult
                * ctx.seq_scale
                * ctx.active_scale
            )
        )
    return int(
        round(
            (2 * attn_params + 4 * dim * ctx.seq_len * ctx.seq_scale)
            * ctx.flops_mult
            * ctx.seq_scale
            * ctx.active_scale
        )
    )


def _attention_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    # The enum-like options (mask_type / attn_mode / rope_mode) are NOT enumerated here:
    # ``weasellm.registry.capabilities`` is the single source of truth and
    # ``_attach_capability_validation`` prepends its errors before this handler runs.
    dim = int(p.get("dim", 1))
    n_heads = int(p.get("n_heads", 1))
    n_kv_heads = int(p.get("n_kv_heads", n_heads))
    if n_heads <= 0 or dim % n_heads != 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": f"Attention dim ({dim}) must be divisible by n_heads ({n_heads})",
            }
        ]
    if n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": f"Attention n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})",
            }
        ]
    return []


def _repeat_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    if "x" in in_shapes:
        return {"out": in_shapes["x"]}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), ctx.d_model]}


def _repeat_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    return (0, 0, 0)


def _repeat_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    return 0


#: Upper bound on a weight-shared loop's execution depth (``Repeat.times`` and the
#: generated ``num_loops`` override).  One execution is a full sequential pass over the
#: block set, so 1024 is already far beyond a useful model; the bound exists to turn a
#: typo into a named diagnostic/error instead of a runaway job.  Documented in SPEC.md.
MAX_LOOP_DEPTH = 1024


def _validate_loop_depth(node_id: str, name: str, raw: Any, subgraph_id: str | None) -> list[dict[str, Any]]:
    """Validate a loop-depth value (``times`` or a runtime ``num_loops``).

    ``1 <= depth <= MAX_LOOP_DEPTH`` and integral is the whole contract: 0/negative would
    execute the block zero times (no logits), a non-integer would be truncated silently,
    and an unbounded value can only be a typo.
    """
    if isinstance(raw, bool):
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": f"Repeat {name} must be an integer in [1, {MAX_LOOP_DEPTH}], got {raw!r} (bool)",
            }
        ]
    if isinstance(raw, float):
        if not raw.is_integer():
            return [
                {
                    "node_id": node_id,
                    "subgraph_id": subgraph_id,
                    "level": "error",
                    "message": (
                        f"Repeat {name} must be an integer in [1, {MAX_LOOP_DEPTH}], got "
                        f"{raw!r}; a fractional loop depth would be truncated silently"
                    ),
                }
            ]
        raw = int(raw)
    if isinstance(raw, str):
        if raw.startswith("$"):
            # Unresolved ``$var``: the compiler resolves it before this runs; validating
            # the literal would report a false error on a raw blueprint.
            return []
        try:
            raw = int(raw.strip())
        except ValueError:
            return [
                {
                    "node_id": node_id,
                    "subgraph_id": subgraph_id,
                    "level": "error",
                    "message": (
                        f"Repeat {name} must be an integer in [1, {MAX_LOOP_DEPTH}], got "
                        f"{raw!r} (not an integer)"
                    ),
                }
            ]
    try:
        depth = int(raw)
    except (TypeError, ValueError):
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": (
                    f"Repeat {name} must be an integer in [1, {MAX_LOOP_DEPTH}], got {raw!r}"
                ),
            }
        ]
    if depth < 1:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": (
                    f"Repeat {name} ({depth}) must be >= 1: a loop must execute its block "
                    "at least once"
                ),
            }
        ]
    if depth > MAX_LOOP_DEPTH:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": (
                    f"Repeat {name} ({depth}) exceeds MAX_LOOP_DEPTH={MAX_LOOP_DEPTH}: each "
                    "execution is a full pass over the block set"
                ),
            }
        ]
    return []


def _repeat_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    sg_name = str(p.get("subgraph", ""))
    if not sg_name:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "Repeat subgraph must be non-empty",
            }
        ]
    if "mode" in p and str(p.get("mode")) not in ("loop", "stack"):
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": (
                    f"Repeat mode must be 'loop' or 'stack', got {p.get('mode')!r}"
                ),
            }
        ]
    for name in ("times", "body_layers", "inner_layers"):
        if name not in p:
            continue
        issues = _validate_loop_depth(node_id, name, p[name], subgraph_id)
        if issues:
            return issues
    return []


def _loop_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    """Validate a pure Loop controller node (times + loop-control knobs only)."""
    if "times" in p:
        issues = _validate_loop_depth(node_id, "times", p["times"], subgraph_id)
        if issues:
            return issues
    # Loop-owned across-pass weight-sharing switches: booleans only.  Anything
    # else would be silently coerced by codegen, so report it instead.
    for flag in ("share_attention", "share_ffn", "share_norm"):
        if flag in p and not isinstance(p[flag], bool):
            return [
                {
                    "node_id": node_id,
                    "subgraph_id": subgraph_id,
                    "level": "error",
                    "message": (
                        f"Loop {flag} must be a boolean (True = reuse the component "
                        f"across loop passes, False = per-pass copies); got {p[flag]!r}."
                    ),
                }
            ]
    return []


def _mod_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    return {"out": in_shapes["x"]}


def _mod_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    # Physical parameters are never scaled by capacity; router has `dim` weights.
    dim = int(p.get("dim", ctx.d_model))
    total = dim * ctx.param_mult
    return 0, total, total


def _mod_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    seq = max(1, int(ctx.seq_len * ctx.seq_scale))
    return int(round(2 * seq * dim * ctx.flops_mult * ctx.active_scale))


# ---------------------------------------------------------------------------
# Registry handlers for the remaining node types (audit coverage)
#
# These mirror the authoritative math in ``compiler/shape_infer.py`` so that every
# node type is describable from the registry alone (``coverage_report``), and so
# that L3 graphs - which the compiler does not traverse through ``_infer_graph`` -
# can still be counted exactly from their atomic nodes.
# ---------------------------------------------------------------------------

def _pass_through_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    for port in ("x", "a", "b", "q", "u"):
        if port in in_shapes:
            return {"out": list(in_shapes[port])}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), ctx.d_model]}


def _mla_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    return _pass_through_shape(p, in_shapes, ctx)


def _mla_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    n_heads = max(1, int(p.get("n_heads", ctx.n_heads)))
    kv_rank = int(p.get("kv_lora_rank", 128))
    q_rank = int(p.get("q_lora_rank", 128))
    d_nope = int(p.get("qk_nope_head_dim", 48))
    d_rope = int(p.get("qk_rope_head_dim", 16))
    d_v = int(p.get("v_head_dim", 64))
    mla_params = (
        dim * q_rank + q_rank + q_rank * n_heads * (d_nope + d_rope)
        + dim * kv_rank + kv_rank + kv_rank * n_heads * (d_nope + d_v)
        + dim * d_rope + (n_heads * d_v) * dim
    )
    body = mla_params * ctx.param_mult
    active_body = int(round(mla_params * ctx.param_mult * ctx.active_scale))
    return (body, active_body, 0)


def _mla_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    n_heads = max(1, int(p.get("n_heads", ctx.n_heads)))
    kv_rank = int(p.get("kv_lora_rank", 128))
    q_rank = int(p.get("q_lora_rank", 128))
    d_nope = int(p.get("qk_nope_head_dim", 48))
    d_rope = int(p.get("qk_rope_head_dim", 16))
    d_v = int(p.get("v_head_dim", 64))
    mla_params = (
        dim * q_rank + q_rank + q_rank * n_heads * (d_nope + d_rope)
        + dim * kv_rank + kv_rank + kv_rank * n_heads * (d_nope + d_v)
        + dim * d_rope + (n_heads * d_v) * dim
    )
    return int(
        round(
            (2 * mla_params + 4 * n_heads * (d_nope + d_rope) * ctx.seq_len * ctx.seq_scale)
            * ctx.flops_mult
            * ctx.seq_scale
            * ctx.active_scale
        )
    )


def _mla_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    dim = int(p.get("dim", 1))
    n_heads = int(p.get("n_heads", 1))
    if n_heads <= 0 or dim <= 0 or dim % n_heads != 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": f"MLA dim ({dim}) must be positive and divisible by n_heads ({n_heads})",
            }
        ]
    for key in ("kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
        if int(p.get(key, 1)) <= 0:
            return [
                {
                    "node_id": node_id,
                    "subgraph_id": subgraph_id,
                    "level": "error",
                    "message": f"MLA {key} must be > 0",
                }
            ]
    return []


def _moe_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    return _pass_through_shape(p, in_shapes, ctx)


def _moe_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    num_experts = int(p.get("num_experts", 8))
    top_k = max(1, min(int(p.get("top_k", 2)), num_experts))
    d_ff = int(round(dim * float(p.get("mult", 2.6667))))
    router_params = dim * num_experts
    expert_params = 3 * dim * d_ff
    shared_on = bool(p.get("shared_expert", False))
    shared_params = (
        expert_params + (dim if bool(p.get("shared_expert_gate", True)) else 0) if shared_on else 0
    )
    body = (router_params + num_experts * expert_params + shared_params) * ctx.param_mult
    active_p = router_params + top_k * expert_params + shared_params
    active_body = int(round(active_p * ctx.param_mult * ctx.active_scale))
    return (body, active_body, 0)


def _moe_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    num_experts = int(p.get("num_experts", 8))
    top_k = max(1, min(int(p.get("top_k", 2)), num_experts))
    d_ff = int(round(dim * float(p.get("mult", 2.6667))))
    router_params = dim * num_experts
    expert_params = 3 * dim * d_ff
    shared_on = bool(p.get("shared_expert", False))
    shared_params = (
        expert_params + (dim if bool(p.get("shared_expert_gate", True)) else 0) if shared_on else 0
    )
    active_p = router_params + top_k * expert_params + shared_params
    return int(round(2 * active_p * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


def _moe_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    num_experts = int(p.get("num_experts", 8))
    top_k = int(p.get("top_k", 2))
    if num_experts <= 0 or top_k <= 0 or top_k > num_experts:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": f"MoE requires 0 < top_k ({top_k}) <= num_experts ({num_experts})",
            }
        ]
    return []


def _chunk_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    k = max(1, int(p.get("chunk_size", 4)))
    out_dim = int(p.get("out_dim", ctx.d_model))
    if "x" in in_shapes and len(in_shapes["x"]) >= 2:
        shp = list(in_shapes["x"])
        s_dim = shp[1]
        if isinstance(s_dim, SymbolicDim):
            shp[1] = s_dim.scale(1, k)
        shp[-1] = out_dim
        return {"out": shp}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), out_dim]}


def _chunk_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    k = max(1, int(p.get("chunk_size", 4)))
    in_dim = int(p.get("in_dim", ctx.d_model))
    out_dim = int(p.get("out_dim", ctx.d_model))
    proj_in = in_dim * k if str(p.get("method", "concat_proj")) == "concat_proj" else in_dim
    params = proj_in * out_dim + in_dim  # + in_norm
    return (params * ctx.param_mult, params * ctx.param_mult, 0)


def _chunk_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    k = max(1, int(p.get("chunk_size", 4)))
    in_dim = int(p.get("in_dim", ctx.d_model))
    out_dim = int(p.get("out_dim", ctx.d_model))
    proj_in = in_dim * k if str(p.get("method", "concat_proj")) == "concat_proj" else in_dim
    return int(round(2 * (proj_in * out_dim) * ctx.flops_mult / k))


def _chunk_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    if int(p.get("chunk_size", 4)) <= 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "Chunk chunk_size must be > 0",
            }
        ]
    return []


def _unchunk_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    k = max(1, int(p.get("chunk_size", 4)))
    out_dim = int(p.get("out_dim", ctx.d_model))
    if "x" in in_shapes and len(in_shapes["x"]) >= 2:
        shp = list(in_shapes["x"])
        s_dim = shp[1]
        if isinstance(s_dim, SymbolicDim):
            shp[1] = s_dim.scale(k, 1)
        shp[-1] = out_dim
        return {"out": shp}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), out_dim]}


def _unchunk_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    k = max(1, int(p.get("chunk_size", 4)))
    in_dim = int(p.get("in_dim", ctx.d_model))
    out_dim = int(p.get("out_dim", ctx.d_model))
    proj_out = out_dim * k if str(p.get("method", "linear_split")) == "linear_split" else out_dim
    params = in_dim * proj_out + in_dim  # + in_norm
    if bool(p.get("intra_chunk_ar", False)):
        params += 4 * out_dim * out_dim + out_dim  # ar_qkv + ar_o + ar_norm
    return (params * ctx.param_mult, params * ctx.param_mult, 0)


def _unchunk_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    k = max(1, int(p.get("chunk_size", 4)))
    params, _, _ = _unchunk_count_params(p, ResourceContext(d_model=ctx.d_model, vocab_size=ctx.vocab_size, seq_len=ctx.seq_len))
    return int(round(2 * params * ctx.flops_mult / k))


def _unchunk_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    if int(p.get("chunk_size", 4)) <= 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "Unchunk chunk_size must be > 0",
            }
        ]
    return []


def _repeat_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    return _pass_through_shape(p, in_shapes, ctx)


def _repeat_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    """Params owned by the Repeat wrapper itself (its inner graph is counted recursively).

    * full-tie loops may own one ``loop_norm`` RMSNorm
    * block-scoped MoD owns one router per scheduled layer
    """
    from weasellm.compiler.loop_semantics import node_loop_spec

    return _loop_wrapper_count(p, ctx, "Repeat")


def _loop_wrapper_count(p: dict[str, Any], ctx: ResourceContext, node_type: str) -> tuple[int, int, int]:
    from weasellm.compiler.loop_semantics import node_loop_spec

    dim = int(ctx.d_model)
    spec = node_loop_spec(node_type, p)
    use_loop_norm = bool(
        p.get("loop_norm", spec.is_loop and (spec.body_layers > 1 or bool(p.get("dynamic_t", False))))
    )
    owned = dim if (spec.is_loop and use_loop_norm) else 0
    mod_cap = float(p.get("mod_capacity", 1.0))
    if mod_cap < 1.0 and str(p.get("mod_scope", "block")) == "block":
        owned += dim * spec.copies_per_pass
    return (owned, owned, 0)


def _loop_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    """Params owned by the Loop controller itself: only an optional loop_norm."""
    dim = int(ctx.d_model)
    use_loop_norm = bool(p.get("loop_norm", False))
    owned = dim if use_loop_norm else 0
    return (owned, owned, 0)


def _loop_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    shp = in_shapes.get("x", [SymbolicDim(axis="B"), SymbolicDim(axis="S"), ctx.d_model])
    return {"out": shp, "state": shp}


def _repeat_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    return 0


def _split_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    sizes = p.get("sizes", [2, 2])
    n_out = len(sizes) if isinstance(sizes, list) and sizes else 2
    out: dict[str, TensorShape] = {}
    for i in range(n_out):
        shp = list(in_shapes.get("x", [SymbolicDim(axis="B"), SymbolicDim(axis="S"), ctx.d_model]))
        if isinstance(sizes, list) and i < len(sizes) and isinstance(sizes[i], int):
            shp[-1] = sizes[i]
        out[f"out_{i}"] = shp
    return out


def _concat_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    for port in ("in_0", "in_1"):
        if port in in_shapes:
            return {"out": list(in_shapes[port])}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), ctx.d_model]}


def _zero_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    return (0, 0, 0)


def _zero_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    return 0


def _estimated_rope_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    # Rotary application is elementwise (not a matmul); report a small arithmetic bound.
    seq = max(1, int(ctx.seq_len * ctx.seq_scale))
    return int(round(2 * ctx.d_model * seq * ctx.flops_mult * ctx.active_scale))


def _activation_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    seq = max(1, int(ctx.seq_len * ctx.seq_scale))
    return int(round(ctx.d_model * seq * ctx.flops_mult * ctx.active_scale))


def _mathop_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    for port in ("a", "b"):
        if port in in_shapes:
            return {"out": list(in_shapes[port])}
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), ctx.d_model]}


def _norm_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    dim = int(p.get("dim", ctx.d_model))
    per_norm = 2 * dim if str(p.get("type", "rmsnorm")) == "layernorm" else dim
    body = per_norm * ctx.param_mult
    return (body, body, 0)


def _norm_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    return int(round(2 * dim * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


def _learnable_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    shp_raw = p.get("shape", [1])
    dims = [int(x) for x in shp_raw] if isinstance(shp_raw, list) else [1]
    return {"out": list(dims)}


def _learnable_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    shp_raw = p.get("shape", [1])
    dims = [int(x) for x in shp_raw] if isinstance(shp_raw, list) else [1]
    numel = 1
    for d in dims:
        numel *= max(1, d)
    body = numel * ctx.param_mult
    return (body, body, 0)


def _learnable_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    shp_raw = p.get("shape", [1])
    dims = [int(x) for x in shp_raw] if isinstance(shp_raw, list) else [1]
    if not dims or any(d <= 0 for d in dims):
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "LearnableParam shape dims must be > 0",
            }
        ]
    return []


def _sdpa_core_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    if "q" in in_shapes:
        return {"out": list(in_shapes["q"])}
    dim = int(p.get("dim", ctx.d_model))
    return {"out": [SymbolicDim(axis="B"), SymbolicDim(axis="S"), dim]}


def _sdpa_core_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    """Parameters owned by the emitted ``SDPA_Core`` module (verified against model.py).

    The emitted ``__init__`` creates only:
    * ``q_norm`` / ``k_norm``: ``RMSNorm(head_dim)`` -> ``head_dim`` weights each
      (``head_dim = dim / n_heads``; not one per KV head), when ``qk_norm`` and
      ``head_dim > 0``;
    * ``lam_v``: a single scalar ``nn.Parameter`` (0-dim, ``numel() == 1``) when
      ``value_residual`` is set - note the generated code uses one scalar, *not*
      one value per KV head.

    Projections (``q_proj``/``k_proj``/``v_proj``/``o_proj``) belong to separate
    ``Linear`` nodes in a hand-written L3 graph and are counted there.
    """
    n_heads = max(1, int(p.get("n_heads", ctx.n_heads)))
    dim = int(p.get("dim", 0) or 0)
    head_dim = dim // n_heads if dim > 0 else 0
    params = 2 * head_dim if (bool(p.get("qk_norm", False)) and head_dim > 0) else 0
    if bool(p.get("value_residual", False)):
        params += 1
    body = params * ctx.param_mult
    return (body, body, 0)


def _sdpa_core_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    dim = int(p.get("dim", ctx.d_model))
    seq = max(1, int(ctx.seq_len * ctx.seq_scale))
    if str(p.get("mechanism", "sdpa")) == "linear":
        # Same estimator as Attention.mechanism='linear': O(D * head_dim) per token.
        n_heads = max(1, int(p.get("n_heads", ctx.n_heads)))
        head_dim = (dim // n_heads) if dim > 0 else max(1, ctx.d_model // n_heads)
        per_token = 4 * dim * head_dim + 2 * LINEAR_ATTN_CHUNK * dim
        return int(round(per_token * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))
    # QK^T and AV are both [S, head_dim] x [head_dim, S] style contractions.
    return int(round(4 * dim * seq * ctx.flops_mult * ctx.seq_scale * ctx.active_scale))


def _sdpa_core_validate_config(
    node_id: str, p: dict[str, Any], subgraph_id: str | None
) -> list[dict[str, Any]]:
    # mask_type / rope_mode are validated from the capability registry (see
    # ``_attach_capability_validation``); this handler only checks the dimensions.
    dim = int(p.get("dim", 0) or 0)
    n_heads = int(p.get("n_heads", 1))
    n_kv_heads = int(p.get("n_kv_heads", n_heads))
    if n_heads <= 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": "SDPA_Core n_heads must be > 0",
            }
        ]
    if dim > 0 and dim % n_heads != 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": f"SDPA_Core dim ({dim}) must be divisible by n_heads ({n_heads})",
            }
        ]
    if n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
        return [
            {
                "node_id": node_id,
                "subgraph_id": subgraph_id,
                "level": "error",
                "message": f"SDPA_Core n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})",
            }
        ]
    return []


def _scan_core_infer_shape(
    p: dict[str, Any], in_shapes: dict[str, TensorShape], ctx: ResourceContext
) -> dict[str, TensorShape]:
    base = list(in_shapes.get("u", [SymbolicDim(axis="B"), SymbolicDim(axis="S"), ctx.d_model]))
    return {"out": base, "state_out": list(base)}


def _scan_core_estimate_flops(p: dict[str, Any], ctx: ResourceContext) -> int:
    seq = max(1, int(ctx.seq_len * ctx.seq_scale))
    return int(round(2 * ctx.d_model * seq * ctx.flops_mult * ctx.active_scale))


def _wrangle_count_params(p: dict[str, Any], ctx: ResourceContext) -> tuple[int, int, int]:
    numel, uncertain = parse_wrangle_init_params(str(p.get("init_code", "")))
    body = numel * ctx.param_mult
    active = int(round(numel * ctx.param_mult * ctx.active_scale))
    return (body, active, 0)


def _empty_validate(node_id: str, p: dict[str, Any], subgraph_id: str | None) -> list[dict[str, Any]]:
    return []


# Node types whose static measurements are intentionally not fully exact.  The
# coverage report surfaces these as "estimated"/"unknown" instead of pretending a
# silent 0 is a measurement.
_COVERAGE_OVERRIDES: dict[str, dict[str, CoverageState]] = {
    "TensorWrangle": {"count_params": "estimated", "estimate_flops": "unknown"},
    "MLA": {"estimate_flops": "estimated"},
    "Scan_Core": {"estimate_flops": "estimated"},
    "RoPE": {"estimate_flops": "estimated"},
    "Activation": {"estimate_flops": "estimated"},
    "MathOp": {"estimate_flops": "estimated"},
}

_COVERAGE_NOTES: dict[str, str] = {
    "Attention": "counts qk_norm weights (2*head_dim) and one scalar lam_v for value_residual",
    "MLA": "params exact (verified against the emitted MLA); FLOPs follow the materialized path - the absorbed KV-cache path is an alternative estimate",
    "MoE": "total params exact; per-expert/expert-usage attribution is data-dependent (routing) and is reported as Unknown in the ledger",
    "SDPA_Core": "params: q_norm/k_norm [head_dim] each + scalar lam_v; projections live in sibling Linear nodes",
    "TensorWrangle": "params estimated from AST; arbitrary forward_code means FLOPs are Unknown, never 0",
    "Scan_Core": "no parameters; FLOPs are a static arithmetic estimate",
    "RoPE": "no parameters; rotary application is elementwise (FLOPs estimated)",
    "Activation": "no parameters; activation arithmetic FLOPs are estimated",
    "MathOp": "no parameters; elementwise op (FLOPs estimated)",
    "Repeat": "static expanded stack; wrapper owns optional MoD router and counts the inner graph recursively by shape_infer",
    "Loop": "Loop node with outputs out + state; owns body_layers independent blocks x times passes (optional loop_norm + MoD router), inner graph counted recursively by shape_infer",
    "MoD": "wrapper modifier only: realised through Repeat.mod_capacity / SwiGLU mod_capacity and not part of schema.NodeType, so it cannot be declared as a node or emitted as a module",
    "Norm": "implements both rmsnorm (dim weights) and layernorm (2*dim)",
}


def coverage_report() -> list[CoverageEntry]:
    """Audit every registered node type against registry handlers + codegen.

    Returns one :class:`CoverageEntry` per node type in :data:`NODE_REGISTRY`
    (including ``MoD``, which is a wrapper modifier and therefore not directly
    emittable).  A handler that does not exist is reported as ``"unknown"`` -
    never as an implicit ``0``.
    """
    # Local import: ``codegen`` imports this module, so a top-level import would cycle.
    from weasellm.compiler.codegen import CODEGEN_NODE_TYPES

    def _state(handler: Any) -> CoverageState:
        return "exact" if handler is not None else "unknown"

    entries: list[CoverageEntry] = []
    for node_type, spec in NODE_REGISTRY.items():
        overrides = _COVERAGE_OVERRIDES.get(node_type, {})
        entries.append(
            CoverageEntry(
                node_type=node_type,
                infer_shape=overrides.get("infer_shape", _state(spec.infer_shape)),
                count_params=overrides.get("count_params", _state(spec.count_params)),
                estimate_flops=overrides.get("estimate_flops", _state(spec.estimate_flops)),
                validate_config=overrides.get("validate_config", _state(spec.validate_config)),
                codegen=node_type in CODEGEN_NODE_TYPES,
                notes=_COVERAGE_NOTES.get(node_type, ""),
            )
        )
    return entries


_RAW_NODE_REGISTRY: dict[NodeType, NodeSpec] = {
    "TokenEmbedding": NodeSpec(
        node_type="TokenEmbedding",
        category="IO",
        inputs=("ids",),
        outputs=("out",),
        default_params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        milestone="M0",
        infer_shape=_token_embedding_infer_shape,
        count_params=_token_embedding_count_params,
        estimate_flops=_token_embedding_estimate_flops,
        validate_config=_token_embedding_validate_config,
    ),
    "RMSNorm": NodeSpec(
        node_type="RMSNorm",
        category="Norm",
        inputs=("x",),
        outputs=("out",),
        default_params={"dim": "$d_model", "eps": 1e-6},
        milestone="M0",
        infer_shape=_rmsnorm_infer_shape,
        count_params=_rmsnorm_count_params,
        estimate_flops=_rmsnorm_estimate_flops,
        validate_config=lambda nid, p, sg: [],
    ),
    "Attention": NodeSpec(
        node_type="Attention",
        category="Sequence",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "dim": "$d_model",
            "n_heads": "$n_heads",
            "n_kv_heads": "$n_kv_heads",
            "attn_mode": "self",
            "rope_mode": "self",
            "mask_type": "causal",
            "mechanism": "sdpa",
            "window_size": 512,
        },
        milestone="M0",
        infer_shape=_attention_infer_shape,
        count_params=_attention_count_params,
        estimate_flops=_attention_estimate_flops,
        validate_config=_attention_validate_config,
    ),
    "MLA": NodeSpec(
        node_type="MLA",
        category="SequenceMixing",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "dim": "$d_model",
            "n_heads": "$n_heads",
            "kv_lora_rank": 128,
            "q_lora_rank": 128,
            "qk_nope_head_dim": 48,
            "qk_rope_head_dim": 16,
            "v_head_dim": 64,
            "rope_base": 10000.0,
        },
        milestone="M0",
        infer_shape=_mla_infer_shape,
        count_params=_mla_count_params,
        estimate_flops=_mla_estimate_flops,
        validate_config=_mla_validate_config,
    ),
    "SwiGLU": NodeSpec(
        node_type="SwiGLU",
        category="FFN",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "dim": "$d_model",
            "mult": 2.6667,
            # MoD wrapper knobs, exposed here so the inspector can set them on the FFN
            # itself (Repeat(mod_scope='ffn_only') propagates its own values to every
            # SwiGLU of the block).  The routing mode default is the causal one: the old
            # 'legacy' top-k leaked future tokens and was silently applied because this
            # parameter was absent from the defaults.
            "mod_capacity": 1.0,
            "routing_mode": DEFAULT_MOD_ROUTING_MODE,
        },
        milestone="M0",
        infer_shape=_swiglu_infer_shape,
        count_params=_swiglu_count_params,
        estimate_flops=_swiglu_estimate_flops,
        validate_config=lambda nid, p, sg: [],
    ),
    "MoE": NodeSpec(
        node_type="MoE",
        category="FFN",
        inputs=("x",),
        outputs=("out",),
        default_params={"dim": "$d_model", "num_experts": 8, "top_k": 2, "mult": 2.6667},
        milestone="M3",
        infer_shape=_moe_infer_shape,
        count_params=_moe_count_params,
        estimate_flops=_moe_estimate_flops,
        validate_config=_moe_validate_config,
        aux_loss_spec={"kind": "load_balance", "default_coef": 0.01},
    ),
    "Linear": NodeSpec(
        node_type="Linear",
        category="Projection",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "in_dim": "$d_model",
            "out_dim": "$vocab_size",
            "bias": False,
            "tie_weights": False,
            "tie_to": "",
            "quant": "fp16",
        },
        milestone="M0",
        infer_shape=_linear_infer_shape,
        count_params=_linear_count_params,
        estimate_flops=_linear_estimate_flops,
        validate_config=lambda nid, p, sg: (
            [{"node_id": nid, "subgraph_id": sg, "level": "error", "message": "Linear in_dim/out_dim must be > 0"}]
            if int(p.get("in_dim", 1)) <= 0 or int(p.get("out_dim", 1)) <= 0
            else []
        ),
    ),
    "Add": NodeSpec(
        node_type="Add",
        category="Combinator",
        inputs=("a", "b"),
        outputs=("out",),
        default_params={"mode": "add"},
        milestone="M0",
        infer_shape=_add_infer_shape,
        count_params=_add_count_params,
        estimate_flops=_add_estimate_flops,
        validate_config=_add_validate_config,
    ),
    "Repeat": NodeSpec(
        node_type="Repeat",
        category="Control",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "subgraph": "",
            "times": "$n_layers",
            "param_scope": "per_layer",
            "scalable": True,
            # MoD is a wrapper modifier, not a node (see the registry's "MoD" note).
            # Exposing both knobs here is what lets a project be built from the GUI:
            # the inspector only renders parameters that already exist on the node.
            "mod_capacity": 1.0,
            "mod_scope": "block",
            # Governs every MoD wrapper this Repeat schedules, including the per-SwiGLU
            # wrappers of an ffn_only subgraph.  'causal_threshold' is the only mode that
            # is safe on an autoregressive training path.
            "routing_mode": DEFAULT_MOD_ROUTING_MODE,
        },
        milestone="M0",
        infer_shape=_repeat_infer_shape,
        count_params=_repeat_count_params,
        estimate_flops=_repeat_estimate_flops,
        validate_config=_repeat_validate_config,
    ),
    "Loop": NodeSpec(
        node_type="Loop",
        category="Control",
        inputs=("x",),
        # out = final loop result; state = the re-injected loop feedback value that
        # forms the feedback edge back into the loop body.
        outputs=("out", "state"),
        default_params={
            "times": 2,
            "loop_norm": False,
            "dynamic_t": False,
            "bptt_steps": 0,
            "t_mean": 4.0,
            "t_min": 1,
            "t_max": 8,
            # Loop-owned across-pass weight sharing (default ON = reuse the same
            # Attention/FFN/Norm parameters across passes).  The Repeat body's layers
            # stay independent; non-loop Repeat cross-layer weight_binding is separate.
            "share_attention": True,
            "share_ffn": True,
            "share_norm": True,
        },
        milestone="M0",
        infer_shape=_loop_infer_shape,
        count_params=_loop_count_params,
        estimate_flops=_repeat_estimate_flops,
        validate_config=_loop_validate_config,
    ),
    "Chunk": NodeSpec(
        node_type="Chunk",
        category="Multiscale",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "chunk_size": 4,
            "method": "concat_proj",
            "in_dim": "$d_model",
            "out_dim": "$d_model",
            "pad_to_multiple": True,
        },
        milestone="M3",
        infer_shape=_chunk_infer_shape,
        count_params=_chunk_count_params,
        estimate_flops=_chunk_estimate_flops,
        validate_config=_chunk_validate_config,
    ),
    "Unchunk": NodeSpec(
        node_type="Unchunk",
        category="Multiscale",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "chunk_size": 4,
            "method": "linear_split",
            "in_dim": "$d_model",
            "out_dim": "$d_model",
            "intra_chunk_ar": False,
            "source_chunk": "",
        },
        milestone="M3",
        infer_shape=_unchunk_infer_shape,
        count_params=_unchunk_count_params,
        estimate_flops=_unchunk_estimate_flops,
        validate_config=_unchunk_validate_config,
        aux_loss_spec={"kind": "intra_chunk_ar", "default_coef": 1.0},
    ),
    # Level 3: Open Tensor Algebra Primitives (9, incl. Linear above)
    "Split": NodeSpec(
        node_type="Split",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out_0", "out_1"),
        default_params={"dim": -1, "sizes": [2, 2]},
        milestone="L3",
        infer_shape=_split_infer_shape,
        count_params=_zero_params,
        estimate_flops=_zero_flops,
        validate_config=_empty_validate,
    ),
    "Concat": NodeSpec(
        node_type="Concat",
        category="L3_Algebra",
        inputs=("in_0", "in_1"),
        outputs=("out",),
        default_params={"dim": -1, "num_inputs": 2},
        milestone="L3",
        infer_shape=_concat_infer_shape,
        count_params=_zero_params,
        estimate_flops=_zero_flops,
        validate_config=_empty_validate,
    ),
    "Reshape": NodeSpec(
        node_type="Reshape",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"shape_expr": "[B, S, n_heads, -1]"},
        milestone="L3",
        infer_shape=_pass_through_shape,
        count_params=_zero_params,
        estimate_flops=_zero_flops,
        validate_config=_empty_validate,
    ),
    "Permute": NodeSpec(
        node_type="Permute",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"dims": [0, 2, 1, 3]},
        milestone="L3",
        infer_shape=_pass_through_shape,
        count_params=_zero_params,
        estimate_flops=_zero_flops,
        validate_config=_empty_validate,
    ),
    "MathOp": NodeSpec(
        node_type="MathOp",
        category="L3_Algebra",
        inputs=("a", "b"),
        outputs=("out",),
        default_params={"op": "add"},
        milestone="L3",
        infer_shape=_mathop_infer_shape,
        count_params=_zero_params,
        estimate_flops=_zero_flops,
        validate_config=_empty_validate,
    ),
    "Activation": NodeSpec(
        node_type="Activation",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"fn": "silu"},
        milestone="L3",
        infer_shape=_pass_through_shape,
        count_params=_zero_params,
        estimate_flops=_activation_estimate_flops,
        validate_config=_empty_validate,
    ),
    "Norm": NodeSpec(
        node_type="Norm",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"type": "rmsnorm", "dim": "$d_model"},
        milestone="L3",
        infer_shape=_pass_through_shape,
        count_params=_norm_count_params,
        estimate_flops=_norm_estimate_flops,
        validate_config=_empty_validate,
    ),
    "RoPE": NodeSpec(
        node_type="RoPE",
        category="L3_Algebra",
        inputs=("x",),
        outputs=("out",),
        default_params={"n_heads": 1, "rope_base": 10000.0},
        milestone="L3",
        infer_shape=_pass_through_shape,
        count_params=_zero_params,
        estimate_flops=_estimated_rope_flops,
        validate_config=_empty_validate,
    ),
    "LearnableParam": NodeSpec(
        node_type="LearnableParam",
        category="L3_Algebra",
        inputs=(),
        outputs=("out",),
        default_params={"shape": [1], "init": "ones"},
        milestone="L3",
        infer_shape=_learnable_infer_shape,
        count_params=_learnable_count_params,
        estimate_flops=_zero_flops,
        validate_config=_learnable_validate_config,
    ),
    # Level 3: Protected Sequence Mixing Cores (2)
    "SDPA_Core": NodeSpec(
        node_type="SDPA_Core",
        category="L3_Core",
        inputs=("q", "k", "v"),
        outputs=("out",),
        default_params={
            "mask_type": "causal",
            "mechanism": "sdpa",
            "window_size": 512,
            "scale": 0.0,
        },
        milestone="L3",
        infer_shape=_sdpa_core_infer_shape,
        count_params=_sdpa_core_count_params,
        estimate_flops=_sdpa_core_estimate_flops,
        validate_config=_sdpa_core_validate_config,
    ),
    "Scan_Core": NodeSpec(
        node_type="Scan_Core",
        category="L3_Core",
        inputs=("u", "decay"),
        outputs=("out", "state_out"),
        default_params={"mode": "linear_decay"},
        milestone="L3",
        infer_shape=_scan_core_infer_shape,
        count_params=_zero_params,
        estimate_flops=_scan_core_estimate_flops,
        validate_config=_empty_validate,
    ),
    # Level 3: Ultimate Escape Hatch
    "TensorWrangle": NodeSpec(
        node_type="TensorWrangle",
        category="L3_Wrangle",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "label": "自定义张量算子 (Wrangle)",
            "inputs": ["x"],
            "outputs": ["out"],
            "init_code": "self.lam = nn.Parameter(torch.tensor(0.8))",
            "forward_code": "out = self.lam * x",
            "output_shapes": {"out": "same_as(x)"},
        },
        milestone="L3",
        infer_shape=_pass_through_shape,
        count_params=_wrangle_count_params,
        estimate_flops=_zero_flops,
        validate_config=_empty_validate,
    ),
    # Level 0: Multi-Token Prediction heads (Meta parallel style / DeepSeek-V3 aux objective)
    "MTP": NodeSpec(
        node_type="MTP",
        category="L0_Head",
        inputs=("x",),
        outputs=("aux",),
        default_params={
            "dim": "$d_model",
            "vocab_size": "$vocab_size",
            "num_extra_heads": 2,
            "weight": 0.0,
        },
        milestone="M0",
        infer_shape=_mtp_infer_shape,
        count_params=_mtp_count_params,
        estimate_flops=_mtp_estimate_flops,
        validate_config=lambda nid, p, sg: [],
        aux_loss_spec={"kind": "mtp", "default_coef": 0.3},
    ),
    "MoD": NodeSpec(
        node_type="MoD",
        category="L1_Routing",
        inputs=("x",),
        outputs=("out",),
        default_params={
            "dim": "$d_model",
            "capacity": 0.5,
            "routing_mode": DEFAULT_MOD_ROUTING_MODE,
            "residual_inner": True,
        },
        milestone="M1",
        infer_shape=_mod_infer_shape,
        count_params=_mod_count_params,
        estimate_flops=_mod_estimate_flops,
        validate_config=lambda nid, p, sg: [],
        weight_binding={"router": "dim"},
        aux_loss_spec={"kind": "capacity_rate", "default_coef": 0.01, "target_param": "capacity"},
    ),
}


def _attach_capability_validation(spec: NodeSpec) -> NodeSpec:
    """Prepend the capability-registry errors to a node's own ``validate_config``.

    Every node type gets this wrapper, including the L3-only ones, so a value the
    emitted code cannot honour is refused *before* codegen instead of falling through
    an ``else`` branch.  ``weasellm.registry.capabilities`` owns the value sets; this
    function only adapts them to the lint-diagnostic contract.  Nothing is validated
    twice: the wrapped handler is skipped while a capability error is present, exactly
    like the previous hand-written early return.
    """
    inner = spec.validate_config

    def _validate(node_id: str, p: dict[str, Any], subgraph_id: str | None) -> list[dict[str, Any]]:
        issues = validate_capability_params(
            spec.node_type, p, node_id=node_id, subgraph_id=subgraph_id
        )
        errors = [issue.as_lint() for issue in issues if issue.status is NOT_IMPLEMENTED]
        if errors:
            return errors
        return inner(node_id, p, subgraph_id) if inner is not None else []

    return replace(spec, validate_config=_validate)


NODE_REGISTRY: dict[NodeType, NodeSpec] = {
    node_type: _attach_capability_validation(spec)
    for node_type, spec in _RAW_NODE_REGISTRY.items()
}


def resolve_node_ports(
    node: NodeDef,
    subgraphs: dict[str, SubgraphDef] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return concrete (input_ports, output_ports) for dynamic nodes."""
    spec = NODE_REGISTRY[node.type]

    if node.type == "Attention":
        attn_mode = node.params.get("attn_mode", "self")
        if attn_mode == "cross":
            return (("q", "kv"), ("out",))
        return (("x",), ("out",))

    if node.type == "Loop":
        # Dedicated Loop node: one feedback input, two outputs (final result + state).
        return (("x",), ("out", "state"))

    if node.type == "Repeat":
        sg_name = str(node.params.get("subgraph", ""))
        if subgraphs and sg_name in subgraphs:
            sg = subgraphs[sg_name]
            return (tuple(sg.inputs), tuple(sg.outputs))

    if node.type == "Split":
        sizes = node.params.get("sizes", [2, 2])
        n_out = len(sizes) if isinstance(sizes, list) and len(sizes) > 0 else 2
        return (("x",), tuple(f"out_{i}" for i in range(n_out)))

    if node.type == "Concat":
        n_in = int(node.params.get("num_inputs", 2))
        return (tuple(f"in_{i}" for i in range(max(1, n_in))), ("out",))

    if node.type == "TensorWrangle":
        ins = node.params.get("inputs", ["x"])
        outs = node.params.get("outputs", ["out"])
        in_t = tuple(str(i) for i in ins) if isinstance(ins, list) else ("x",)
        out_t = tuple(str(o) for o in outs) if isinstance(outs, list) else ("out",)
        return (in_t, out_t)

    return (spec.inputs, spec.outputs)


# ---------------------------------------------------------------------------
# Scoped L3 override resolution (node identity is (graph scope, node id))
# ---------------------------------------------------------------------------

def l3_scope_owners(blueprint: ArchBlueprint) -> dict[str, list[str]]:
    """Map every node id to the graph scopes that define it (``root`` or a subgraph id).

    A node id is only unique inside its own graph: ``llama_block.attn`` and
    ``local_dec_block.attn`` are different modules that happen to share a name.
    """
    owners: dict[str, list[str]] = {}

    def register(node_id: str, scope: str) -> None:
        scopes = owners.setdefault(node_id, [])
        if scope not in scopes:
            scopes.append(scope)

    for node in blueprint.graph.nodes:
        register(node.id, "root")
    for sg_id, sg in blueprint.subgraphs.items():
        for node in sg.nodes:
            register(node.id, sg_id)
    return {node_id: sorted(scopes) for node_id, scopes in owners.items()}


def l3_migration_hint(key: str, scopes: list[str]) -> str:
    """Suggested migration for a bare (legacy) L3 key that is ambiguous across scopes.

    Shared by the codegen header warning and the ledger/lint diagnostic so both
    surfaces tell the user exactly how to qualify the key.
    """
    qualified = f'"{scopes[0]}.{key}"' if scopes else f'"<subgraph>.{key}"'
    return f'rename the key to "<subgraph>.{key}" (e.g. {qualified})'


def resolve_l3_override_key(
    blueprint: ArchBlueprint, subgraph_id: str | None, node_id: str
) -> str | None:
    """Resolve the ``l3_graphs`` key overriding one module node, scope-aware.

    Resolution order (must match codegen exactly, otherwise the ledger and the
    generated model disagree about which modules are replaced):

    1. The scoped key ``"{subgraph_id}.{node_id}"``; root-graph nodes have no prefix.
    2. The legacy bare ``node_id`` key, but only while exactly one graph scope
       defines that id. Bare keys that are ambiguous across scopes are ignored.

    Returns the key into ``blueprint.l3_graphs`` or ``None`` when the node is native.
    Never creates or mutates L3 graphs.
    """
    l3_graphs = blueprint.l3_graphs
    if not l3_graphs:
        return None
    if subgraph_id is not None:
        scoped_key = f"{subgraph_id}.{node_id}"
        if scoped_key in l3_graphs:
            return scoped_key
    if node_id not in l3_graphs:
        return None
    owners = l3_scope_owners(blueprint).get(node_id, [])
    if len(owners) == 1:
        return node_id
    return None
