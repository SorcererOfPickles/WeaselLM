"""Pydantic v2 schema and rational symbolic dimension definitions for WeaselLM (v0.4.0)."""

from __future__ import annotations

import math
from typing import Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = "0.4.0"

NodeType = Literal[
    "TokenEmbedding",
    "RMSNorm",
    "Attention",
    "MLA",
    "SwiGLU",
    "MoE",
    "Linear",
    "Add",
    "Repeat",
    "Loop",
    "Chunk",
    "Unchunk",
    # Level 3 Tensor Algebra & Protected Cores + Wrangle
    "Split",
    "Concat",
    "Reshape",
    "Permute",
    "MathOp",
    "Activation",
    "Norm",
    "RoPE",
    "LearnableParam",
    "SDPA_Core",
    "Scan_Core",
    "TensorWrangle",
    "MTP",
]

ParamValue = Union[str, int, float, bool, list[str], list[int], dict[str, str]]


class SymbolicDim(BaseModel):
    """Rational symbolic dimension (e.g. S/4 -> axis='S', num=1, den=4) normalized via gcd."""

    axis: str
    num: int = 1
    den: int = 1

    @model_validator(mode="after")
    def _normalize(self) -> "SymbolicDim":
        if self.den <= 0:
            raise ValueError(f"SymbolicDim denominator must be positive, got {self.den}")
        if self.num <= 0:
            raise ValueError(f"SymbolicDim numerator must be positive, got {self.num}")
        g = math.gcd(self.num, self.den)
        self.num //= g
        self.den //= g
        return self

    def scale(self, mul_num: int = 1, mul_den: int = 1) -> "SymbolicDim":
        """Return a new normalized SymbolicDim multiplied by mul_num / mul_den."""
        return SymbolicDim(
            axis=self.axis,
            num=self.num * mul_num,
            den=self.den * mul_den,
        )

    def format_expr(self) -> str:
        """Human-readable representation such as 'S', 'S/4', or '3*S/4'."""
        if self.num == 1 and self.den == 1:
            return self.axis
        if self.den == 1:
            return f"{self.num}*{self.axis}"
        if self.num == 1:
            return f"{self.axis}/{self.den}"
        return f"{self.num}*{self.axis}/{self.den}"


DimExpr = Union[int, SymbolicDim]
TensorShape = list[DimExpr]


class ProxyScaleLockError(ValueError):
    """A locked proxy field cannot be preserved consistently with the other proxy fields.

    Raised instead of silently rounding/regrouping a locked value: the proxy must either
    keep the requested field exactly or refuse with an actionable message.
    """


#: ``ProxyScaleConfig`` fields that ``lock`` may pin to the original model's value.
#: ``layer_ratio`` has no original counterpart: locking it means "full depth" (1.0).
PROXY_LOCKABLE_FIELDS = ("vocab_size", "d_model", "n_heads", "n_kv_heads", "layer_ratio")


class ProxyScaleConfig(BaseModel):
    """Configuration for proxy wind-tunnel downscaling and analytical baseline matching."""

    vocab_size: int = 4096
    d_model: int = 256
    n_heads: int = 4
    n_kv_heads: int = 2
    layer_ratio: float = 0.25
    aspect_ratio_tol: float = 0.35
    baseline_match: Literal["active_body_params", "total_body_params"] = "active_body_params"
    #: Proxy fields pinned to the *original* model's value instead of being auto-scaled.
    #: A locked field is never rounded: an incompatible combination raises
    #: :class:`ProxyScaleLockError` from ``weasellm.compiler.proxy_scale``.
    lock: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_lock(self) -> "ProxyScaleConfig":
        unknown = sorted({name for name in self.lock if name not in PROXY_LOCKABLE_FIELDS})
        if unknown:
            raise ValueError(
                f"proxy_scale.lock contains unknown field(s) {unknown}; lockable fields are: "
                f"{', '.join(PROXY_LOCKABLE_FIELDS)}"
            )
        duplicates = sorted({name for name in self.lock if self.lock.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"proxy_scale.lock lists field(s) more than once: {', '.join(duplicates)}"
            )
        return self


TargetProfile = Literal[
    "auto",
    "sm120_blackwell",
    "sm89_ada",
    "sm80_ampere",
    "sm75_turing",
    "sm70_volta",
    "mps_apple",
    "cpu",
]


class GlobalConfig(BaseModel):
    """Global variable pool ($var targets) and wind-tunnel defaults."""

    vocab_size: int = 32000
    d_model: int = 1024
    n_heads: int = 16
    n_kv_heads: int = 4
    n_layers: int = 16
    max_seq_len: int = 4096
    aux_loss_coef: float = 0.01
    target_profile: TargetProfile = "auto"
    proxy_scale: ProxyScaleConfig = Field(default_factory=ProxyScaleConfig)


class NodeDef(BaseModel):
    """Single coarse-grained primitive node inside a graph or subgraph."""

    id: str
    type: NodeType
    label: str | None = None
    params: dict[str, ParamValue] = Field(default_factory=dict)
    position: tuple[float, float] = (0.0, 0.0)


class EdgeDef(BaseModel):
    """Directed edge connecting two node ports ('node_id:port' or 'in:port'/'out:port')."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    source: str = Field(alias="from")
    target: str = Field(alias="to")


class SubgraphDef(BaseModel):
    """Reusable parameterized subgraph invoked by Repeat nodes."""

    inputs: list[str]
    outputs: list[str]
    nodes: list[NodeDef]
    edges: list[EdgeDef]
    #: User-dragged positions of the synthetic terminal port nodes ("__in__"/"__out__")
    #: in this graph's node-editor canvas.  Layout metadata only: never read by the
    #: compiler or codegen.
    port_positions: dict[str, tuple[float, float]] = Field(default_factory=dict)
    #: Last explicitly requested Auto Layout V2 mode for this canvas (horizontal /
    #: vertical / semantic / compact).  Per-graph layout metadata only.
    layout_mode: str = "horizontal"


class GraphDef(BaseModel):
    """Top-level model computation DAG."""

    inputs: list[str] = Field(default_factory=lambda: ["ids"])
    outputs: list[str] = Field(default_factory=lambda: ["logits"])
    nodes: list[NodeDef]
    edges: list[EdgeDef]
    #: User-dragged positions of the synthetic terminal port nodes ("__in__"/"__out__").
    port_positions: dict[str, tuple[float, float]] = Field(default_factory=dict)
    #: Last explicitly requested Auto Layout V2 mode for this canvas (layout metadata).
    layout_mode: str = "horizontal"


class ArchMeta(BaseModel):
    """Blueprint metadata."""

    name: str
    description: str = ""


class ArchBlueprint(BaseModel):
    """Root architecture.json blueprint (v0.4.0).

    ``schema_version`` is deliberately **tolerant on read**: old project files may carry
    an older semantic version string, a legacy integer (e.g. ``1``) or no field at all,
    and forward-compatible files may carry a newer unknown version.  Every input is
    coerced to the current :data:`SCHEMA_VERSION`; the original value is remembered in a
    private attribute so :func:`weasellm.compiler.migration.migrate_legacy_blueprint` can
    emit a ``warn`` diagnostic naming old vs new.  Saving always writes the current
    version (the coerced field value), never the legacy one.
    """

    schema_version: str | int | None = SCHEMA_VERSION
    meta: ArchMeta
    global_config: GlobalConfig = Field(default_factory=GlobalConfig)
    subgraphs: dict[str, SubgraphDef] = Field(default_factory=dict)
    l3_graphs: dict[str, SubgraphDef] = Field(default_factory=dict)
    graph: GraphDef

    #: ``(old_version_label, new_version)`` while the document has not been migrated yet.
    _schema_version_migration: tuple[str, str] | None = PrivateAttr(default=None)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _coerce_schema_version(cls, _value: object) -> str:
        """Accept any legacy/unknown value and always store the current schema version."""
        return SCHEMA_VERSION

    @model_validator(mode="wrap")
    @classmethod
    def _record_schema_version_migration(cls, value, handler):
        raw: object = None
        present = False
        if isinstance(value, dict):
            present = "schema_version" in value
            raw = value.get("schema_version")
        elif isinstance(value, ArchBlueprint):
            present = True
            raw = value.schema_version
        model = handler(value)
        if present and (raw is None or str(raw) != SCHEMA_VERSION):
            model._schema_version_migration = ("null" if raw is None else repr(raw), SCHEMA_VERSION)
        return model


class LintDiagnostic(BaseModel):
    """Static validation error or warning anchored to a node, edge, or subgraph."""

    node_id: str | None = None
    edge_id: str | None = None
    subgraph_id: str | None = None
    level: Literal["error", "warn"]
    message: str
