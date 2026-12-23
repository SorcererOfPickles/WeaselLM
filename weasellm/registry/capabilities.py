"""Single source of truth for every closed-set operator parameter of WeaselLM.

Why this module exists
----------------------
A node parameter that accepts a value the compiler/runtime does not implement used to
degrade *silently*: ``Attention(mask_type='linear_attn')`` ran a non-causal full
attention, ``Chunk(method='typo')`` ran the mean-pool branch, ``Scan_Core(mode=...)``
ignored ``mode`` entirely, ``MathOp(op='pow')`` became ``+``.  RC2 fixed the Attention
case at *compile* time only; the exported ``model.py`` still accepted it.

This registry states, for every ``(node type, parameter, value)`` triple, exactly what
the product does with it.  Four consumers read it and none of them keeps its own copy of
the enum lists:

* :mod:`weasellm.compiler.shape_infer` (lint diagnostics),
* :mod:`weasellm.compiler.codegen` (hard refusal + the guards injected into ``model.py``),
* :mod:`weasellm.ui.inspector` / :mod:`weasellm.ui.diagram` (which options are offered),
* ``scripts/render_parameter_audit.py`` -> ``docs/PARAMETER_AUDIT.md``.

Status meanings
---------------
``SUPPORTED``      Implemented, and changing the value provably changes the computation
                   (``tests/test_parameter_behaviour.py`` runs every one of them).
``EXPERIMENTAL``   Implemented and selectable, but the semantics or numerics may change.
                   Always carries a ``caveat``; the compiler emits a warning.
``NOT_IMPLEMENTED``No implementation exists.  The compiler refuses the blueprint, the
                   exported module raises ``ValueError`` from ``__init__``, and the GUI
                   does not offer the value.  Never substituted by another computation.
``UNEXPOSED``      Implemented and accepted (documented in ``SPEC.md``) but deliberately
                   not offered by the GUI; it can only be set by editing the project JSON.
``INEFFECTIVE``    Accepted but never read by codegen: the value has no effect on the
                   computation.  Kept silently accepted for reading compatibility (no
                   compiler warning, no inspector note); the inspector renders it
                   **read-only**, and old projects that carry it still load and run
                   unchanged.  It stays documented in the audit report.

``ANY_OTHER`` stands for "any value not explicitly listed for this parameter"; it is how
an open-ended parameter (a free-text string) is closed into a total function.

Two things are not a single-value question and are therefore checked separately:

* **cross-parameter combinations** (:func:`combination_errors`), e.g. the linear
  attention mechanism only implements the causal mask; a ``mechanism='linear'`` +
  ``mask_type='sliding_window'`` node is refused instead of silently running causal
  linear attention as if the window had been honoured;
* the **legacy alias** ``mask_type='linear_attn'``, which is migrated on load with a
  visible message rather than reinterpreted (:data:`LEGACY_LINEAR_MASK`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

#: Sentinel matching any value that is not explicitly listed for a parameter.
ANY_OTHER = "<other>"

#: The legacy ``Attention.mask_type`` value that used to mean "some linear attention".
#: It is **not** a mask any more: the loader migrates it to
#: ``mechanism='linear'`` + ``mask_type='causal'`` with a visible deprecation message,
#: and the exported runtime refuses it with the replacement in the text.  Kept in this
#: module so the literal lives in exactly one place.
LEGACY_LINEAR_MASK = "linear_attn"

#: Default chunk size ``C`` of the generated linear-attention scan (the emitted
#: ``_LINEAR_ATTN_CHUNK``).  Kept here so the FLOPs estimator and the codegen state the
#: same block size; a test asserts the two cannot drift.
LINEAR_ATTN_CHUNK = 64

#: Default Mixture-of-Depths routing mode for every generated wrapper.
#:
#: ``causal_threshold`` is the only mode that is safe on an autoregressive training
#: path: each token's gate is a function of that token alone.  The former default,
#: ``legacy``, computes the top-k over the *whole* sequence, so the scores of future
#: tokens decide which *earlier* tokens are processed -- training-time leakage.  This
#: constant is the single source of truth for the registry defaults, the generated
#: ``MoDWrapper`` default and the codegen fallback; ``legacy`` stays available only for
#: explicit, labelled inference-time experimentation and is refused by export/Wind Tunnel.
DEFAULT_MOD_ROUTING_MODE = "causal_threshold"

#: MoD routing modes that use only the current token (safe on an LM training path).
CAUSAL_MOD_ROUTING_MODES = frozenset({"causal_threshold"})

#: Suffix appended to a selectable-but-experimental picker entry.  This is **display
#: decoration only**: the value stored on a node parameter is always the bare registry
#: value returned by :func:`selectable_values` (e.g. ``ffn_only``), never this label.
EXPERIMENTAL_BADGE = "  [EXPERIMENTAL]"

#: Human-facing labels the L2 plain-language editor uses for the attention controls.
#: They are presentation strings, not parameter values: the GUI writes the registry value
#: back.  They live here so the migration that recovers old blueprints and the editor
#: share one table instead of drifting apart.
ATTN_MODE_LABELS_ZH = {"self": "自注意力", "cross": "交叉注意力"}
MASK_TYPE_LABELS_ZH = {
    "causal": "全局因果",
    "sliding_window": "局部滑窗",
    "bidirectional": "双向注意力（非因果）",
}
MECHANISM_LABELS_ZH = {
    "sdpa": "标准 Softmax",
    "linear": "线性注意力（ELU+1 分块扫描）",
}
ROPE_MODE_LABELS_ZH = {"self": "标准旋转编码", "none": "关闭位置编码"}

#: Labels that may still appear in old ``.loom`` files (the Chinese display labels above,
#: plus the old RoPE display token ``standard``).  The first matching registry value wins;
#: a label is never turned into a value unless that value is actually accepted for the
#: parameter being migrated.
_GUI_LABEL_ALIASES: dict[str, str] = {
    label: value
    for labels in (
        ATTN_MODE_LABELS_ZH,
        MASK_TYPE_LABELS_ZH,
        MECHANISM_LABELS_ZH,
        ROPE_MODE_LABELS_ZH,
    )
    for value, label in labels.items()
}
_GUI_LABEL_ALIASES["standard"] = "self"
_GUI_LABEL_ALIASES_FOLDED: dict[str, str] = {
    label.casefold(): value for label, value in _GUI_LABEL_ALIASES.items()
}

# Display decorations are stripped one unit at a time so a meaningful parenthetical inside
# a legacy label (e.g. "线性注意力（ELU+1 分块扫描）") is not mistaken for a badge before
# that full label has had a chance to resolve through the alias table.
_DISPLAY_BRACKETS = r"(?:\[[^\[\]]*\]|\([^()]*\)|（[^（）]*）|【[^【】]*】)"
_DISPLAY_WORDS = r"(?:EXPERIMENTAL|EXPERIMENT|BETA|PREVIEW|实验性|实验|预览|测试版|推荐|已弃用|弃用)"
_DECORATION_UNIT = rf"(?:{_DISPLAY_BRACKETS}|{_DISPLAY_WORDS})"
_TRAILING_DECORATION_RE = re.compile(
    rf"(?:\s*[:\-–—]?\s*){_DECORATION_UNIT}\s*$", re.IGNORECASE
)
_LEADING_DECORATION_RE = re.compile(
    rf"^\s*{_DECORATION_UNIT}(?:\s*[:\-–—]?\s*)", re.IGNORECASE
)


class CapabilityStatus(str, Enum):
    """Support status of one ``(node type, parameter, value)`` triple."""

    SUPPORTED = "SUPPORTED"
    EXPERIMENTAL = "EXPERIMENTAL"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    UNEXPOSED = "UNEXPOSED"
    INEFFECTIVE = "INEFFECTIVE"


SUPPORTED = CapabilityStatus.SUPPORTED
EXPERIMENTAL = CapabilityStatus.EXPERIMENTAL
NOT_IMPLEMENTED = CapabilityStatus.NOT_IMPLEMENTED
UNEXPOSED = CapabilityStatus.UNEXPOSED
INEFFECTIVE = CapabilityStatus.INEFFECTIVE

STATUS_ORDER: tuple[CapabilityStatus, ...] = (
    SUPPORTED,
    EXPERIMENTAL,
    NOT_IMPLEMENTED,
    UNEXPOSED,
    INEFFECTIVE,
)

#: Statuses whose values the compiler/runtime accept (everything but NOT_IMPLEMENTED).
ACCEPTED_STATUSES: frozenset[CapabilityStatus] = frozenset(
    {SUPPORTED, EXPERIMENTAL, UNEXPOSED, INEFFECTIVE}
)
#: Statuses a GUI picker may offer: implemented *and* appropriate to expose.
SELECTABLE_STATUSES: frozenset[CapabilityStatus] = frozenset({SUPPORTED, EXPERIMENTAL})


@dataclass(frozen=True)
class Capability:
    """One audited ``(node type, parameter, value)`` decision."""

    node_type: str
    parameter: str
    value: str
    status: CapabilityStatus
    reason: str
    #: Required for ``EXPERIMENTAL``: what may change or what the user must know.
    caveat: str = ""
    #: True when the implementation deliberately breaks token causality (BPTT-style
    #: prefix encoders are fine; an autoregressive LM is not - the compiler warns).
    non_causal: bool = False

    @property
    def selectable(self) -> bool:
        """True when a GUI picker may offer this value."""
        return self.status in SELECTABLE_STATUSES

    @property
    def accepted(self) -> bool:
        """True when the compiler/runtime accept this value."""
        return self.status in ACCEPTED_STATUSES

    @property
    def is_default_value(self) -> bool:
        return self.value == ANY_OTHER

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_type": self.node_type,
            "parameter": self.parameter,
            "value": self.value,
            "status": self.status.value,
            "reason": self.reason,
            "caveat": self.caveat,
            "non_causal": self.non_causal,
        }


def _row(
    node_type: str,
    parameter: str,
    value: str,
    status: CapabilityStatus,
    reason: str,
    *,
    caveat: str = "",
    non_causal: bool = False,
) -> Capability:
    if status is EXPERIMENTAL and not caveat:
        raise ValueError(f"{node_type}.{parameter}={value!r}: EXPERIMENTAL requires a caveat")
    if non_causal and status not in (EXPERIMENTAL, NOT_IMPLEMENTED):
        raise ValueError(f"{node_type}.{parameter}={value!r}: non_causal must be EXPERIMENTAL")
    return Capability(
        node_type=node_type,
        parameter=parameter,
        value=value,
        status=status,
        reason=reason,
        caveat=caveat,
        non_causal=non_causal,
    )


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------
# Every row names the concrete behaviour of the emitted code, never an aspiration.
# ``ANY_OTHER`` rows close the parameter: without one, an unknown string would fall
# through whichever ``else`` branch happens to exist.

_TABLE: tuple[Capability, ...] = (
    # -- Attention ---------------------------------------------------------
    _row(
        "Attention",
        "mask_type",
        "causal",
        SUPPORTED,
        "Prefix-causal attention: token i attends to every j <= i (is_causal=True).",
    ),
    _row(
        "Attention",
        "mask_type",
        "sliding_window",
        SUPPORTED,
        "Causal banded attention: token i attends to i-window_size <= j <= i. With a "
        "positive window it uses the O(T*W) chunked kernel, never a materialized [T, T] mask.",
    ),
    _row(
        "Attention",
        "mask_type",
        "bidirectional",
        EXPERIMENTAL,
        "Full unmasked attention: every token attends to every other token (is_causal=False).",
        caveat=(
            "Non-causal: a token can see the future. Only meaningful for an encoder or a "
            "prefix module outside the autoregressive LM path; the compiler warns when it "
            "sits on an LM path, and the emitted module exposes is_causal=False."
        ),
        non_causal=True,
    ),
    _row(
        "Attention",
        "mask_type",
        LEGACY_LINEAR_MASK,
        NOT_IMPLEMENTED,
        "Deprecated alias, not a mask. The loader migrates it to mechanism='linear' + "
        "mask_type='causal' with a visible deprecation message; a bare value that reaches "
        "codegen is refused here instead of being reinterpreted.",
    ),
    _row(
        "Attention",
        "mask_type",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only the enumerated masks are implemented; an unknown mask_type used to fall "
        "through to full (non-causal) attention.",
    ),
    _row(
        "Attention",
        "mechanism",
        "sdpa",
        SUPPORTED,
        "Default: softmax attention through torch.nn.functional.scaled_product_attention "
        "(the O(T^2) kernel, causal or banded as mask_type says).",
    ),
    _row(
        "Attention",
        "mechanism",
        "linear",
        SUPPORTED,
        "Causal linear attention with the ELU+1 feature map, computed as a chunked scan "
        "(intra-chunk via a small C x C triangle, inter-chunk via a running D x D state); "
        "per-token cost is O(D*head_dim), never O(S*D), and no S x S tensor is built.",
        caveat=(
            "Only mask_type='causal' (and attn_mode='self', attn_softcap=0) is implemented. "
            "The scan accumulates in fp32; bf16/fp16 only affect the projection matmuls. "
            "Verified on CPU (fp32/bf16/fp16), RTX 4070 sm_89 and V100 sm_70; sm_75/sm_80/"
            "sm_90/MPS and sequences longer than the tested 4096 are unverified."
        ),
    ),
    _row(
        "Attention",
        "mechanism",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'sdpa' and 'linear' exist; an unknown mechanism would otherwise fall through "
        "to whichever attention the else branch happens to implement.",
    ),
    _row(
        "Attention",
        "attn_mode",
        "self",
        SUPPORTED,
        "Query, key and value are all projected from the same tensor 'x'.",
    ),
    _row(
        "Attention",
        "attn_mode",
        "cross",
        SUPPORTED,
        "Query comes from 'q'; key and value come from a separate 'kv' input.",
    ),
    _row(
        "Attention",
        "attn_mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'self' and 'cross' wiring exists; an unknown attn_mode used to be wired as "
        "self attention without a word.",
    ),
    _row(
        "Attention",
        "rope_mode",
        "self",
        SUPPORTED,
        "Rotary position embedding is applied to Q and K with the configured rope_base.",
    ),
    _row(
        "Attention",
        "rope_mode",
        "none",
        SUPPORTED,
        "No positional rotation (a separate L3 RoPE node may apply it); the attention is "
        "otherwise unchanged.",
    ),
    _row(
        "Attention",
        "rope_mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'self' and 'none' exist; an unknown rope_mode used to disable RoPE silently.",
    ),
    # -- SDPA_Core ---------------------------------------------------------
    _row(
        "SDPA_Core",
        "mask_type",
        "causal",
        SUPPORTED,
        "Prefix-causal masked SDPA (is_causal=True).",
    ),
    _row(
        "SDPA_Core",
        "mask_type",
        "sliding_window",
        SUPPORTED,
        "Causal banded SDPA using the same O(T*W) chunked kernel as Attention.",
    ),
    _row(
        "SDPA_Core",
        "mask_type",
        "bidirectional",
        EXPERIMENTAL,
        "Full unmasked SDPA (is_causal=False).",
        caveat=(
            "Non-causal: only for encoder / prefix graphs. The compiler warns when the "
            "core is on an autoregressive LM path."
        ),
        non_causal=True,
    ),
    _row(
        "SDPA_Core",
        "mask_type",
        LEGACY_LINEAR_MASK,
        NOT_IMPLEMENTED,
        "Deprecated alias, not a mask. The loader migrates it to mechanism='linear' + "
        "mask_type='causal' with a visible deprecation message; a bare value that reaches "
        "codegen is refused here instead of being reinterpreted.",
    ),
    _row(
        "SDPA_Core",
        "mask_type",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only the enumerated masks are implemented; an unknown value used to become "
        "non-causal full attention.",
    ),
    _row(
        "SDPA_Core",
        "mechanism",
        "sdpa",
        SUPPORTED,
        "Default: softmax attention through torch.nn.functional.scaled_dot_product_attention.",
    ),
    _row(
        "SDPA_Core",
        "mechanism",
        "linear",
        SUPPORTED,
        "Causal linear attention with the ELU+1 feature map, chunked scan, O(D*head_dim) "
        "per token; q/k/v must cover the same sequence length.",
        caveat=(
            "Only mask_type='causal' (and attn_softcap=0) is implemented; the scan "
            "accumulates in fp32. Verified on CPU (fp32/bf16/fp16), RTX 4070 sm_89 and "
            "V100 sm_70; sm_75/sm_80/sm_90/MPS and sequences longer than the tested 4096 "
            "are unverified."
        ),
    ),
    _row(
        "SDPA_Core",
        "mechanism",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'sdpa' and 'linear' exist; an unknown mechanism would otherwise fall through "
        "to softmax attention silently.",
    ),
    _row(
        "SDPA_Core",
        "rope_mode",
        "none",
        SUPPORTED,
        "Default: the L3 graph applies RoPE itself (e.g. an explicit RoPE node).",
    ),
    _row(
        "SDPA_Core",
        "rope_mode",
        "self",
        SUPPORTED,
        "The core builds its own RotaryEmbedding and rotates Q/K.",
    ),
    _row(
        "SDPA_Core",
        "rope_mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'none' and 'self' exist; an unknown rope_mode used to disable RoPE silently.",
    ),
    # -- Chunk / Unchunk ---------------------------------------------------
    _row(
        "Chunk",
        "method",
        "concat_proj",
        SUPPORTED,
        "Concatenate the k token vectors of a chunk and project k*in_dim -> out_dim.",
    ),
    _row(
        "Chunk",
        "method",
        "mean_pool",
        UNEXPOSED,
        "Masked mean-pool the k token vectors, then project in_dim -> out_dim "
        "(documented in SPEC.md, but the inspector does not offer it).",
    ),
    _row(
        "Chunk",
        "method",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'concat_proj' and 'mean_pool' are implemented; any other string used to "
        "fall through to the masked mean-pool branch.",
    ),
    _row(
        "Chunk",
        "pad_to_multiple",
        ANY_OTHER,
        INEFFECTIVE,
        "The emitted Chunk always pads with F.pad to a multiple of chunk_size; the flag is "
        "never read, so False does not disable padding.",
    ),
    _row(
        "Unchunk",
        "method",
        "linear_split",
        SUPPORTED,
        "One projection in_dim -> k*out_dim, reshaped into the k slots of the chunk.",
    ),
    _row(
        "Unchunk",
        "method",
        "repeat",
        UNEXPOSED,
        "Project once in_dim -> out_dim and broadcast the same vector to every slot "
        "(documented in SPEC.md, but the inspector does not offer it).",
    ),
    _row(
        "Unchunk",
        "method",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'linear_split' and 'repeat' are implemented; any other string used to fall "
        "through to the repeat (broadcast) branch.",
    ),
    _row(
        "Unchunk",
        "source_chunk",
        ANY_OTHER,
        INEFFECTIVE,
        "Advisory only: the compiler binds each Unchunk to the Chunk it unwinds, "
        "structurally from the DAG (LIFO under nesting), never from this name.",
    ),
    # -- Norm / Add / Linear ----------------------------------------------
    _row(
        "Norm",
        "type",
        "rmsnorm",
        SUPPORTED,
        "RMSNorm (dim weights, no mean subtraction).",
    ),
    _row(
        "Norm",
        "type",
        "layernorm",
        SUPPORTED,
        "nn.LayerNorm (2*dim weights and biases, mean and variance).",
    ),
    _row(
        "Norm",
        "type",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'rmsnorm' and 'layernorm' are implemented; any other value used to emit "
        "RMSNorm silently.",
    ),
    _row(
        "Add",
        "mode",
        "add",
        SUPPORTED,
        "Plain elementwise residual add (no parameters).",
    ),
    _row(
        "Add",
        "mode",
        "weighted",
        SUPPORTED,
        "a + alpha * b with one learnable scalar alpha.",
    ),
    _row(
        "Add",
        "mode",
        "gated",
        NOT_IMPLEMENTED,
        "The emitted AddComb raises NotImplementedError and the collector emits a lint "
        "error; it is never approximated by a plain add.",
    ),
    _row(
        "Add",
        "mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'add' and 'weighted' are implemented; any other value used to become a "
        "plain add silently.",
    ),
    _row(
        "Linear",
        "quant",
        "fp16",
        SUPPORTED,
        "Plain nn.Linear; the dtype is decided by the training profile.",
    ),
    _row(
        "Linear",
        "quant",
        "int158",
        SUPPORTED,
        "BitLinear: ternary weights (+-1, 0) with a straight-through estimator "
        "(BitNet b1.58); the computation, not only the storage, changes.",
    ),
    _row(
        "Linear",
        "quant",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'fp16' and 'int158' exist; any other value used to emit a plain nn.Linear.",
    ),
    # -- L3 elementwise ops ------------------------------------------------
    _row("MathOp", "op", "add", SUPPORTED, "a + b."),
    _row("MathOp", "op", "sub", SUPPORTED, "a - b."),
    _row("MathOp", "op", "mul", SUPPORTED, "a * b."),
    _row("MathOp", "op", "div", SUPPORTED, "a / b."),
    _row(
        "MathOp",
        "op",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only add/sub/mul/div exist; an unknown op used to become '+' silently.",
    ),
    _row("Activation", "fn", "silu", SUPPORTED, "F.silu(x) (SiLU / swish)."),
    _row("Activation", "fn", "gelu", SUPPORTED, "F.gelu(x) (exact GELU)."),
    _row("Activation", "fn", "sigmoid", SUPPORTED, "F.sigmoid(x)."),
    _row("Activation", "fn", "softmax", SUPPORTED, "F.softmax(x, dim=-1)."),
    _row(
        "Activation",
        "fn",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only siLU/gelu/sigmoid/softmax are implemented; any other name emitted an "
        "F.<name> call that fails at runtime instead of being rejected.",
    ),
    _row("LearnableParam", "init", "ones", SUPPORTED, "The parameter is initialized to ones."),
    _row("LearnableParam", "init", "zeros", SUPPORTED, "The parameter is initialized to zeros."),
    _row(
        "LearnableParam",
        "init",
        "normal",
        SUPPORTED,
        "The parameter is initialized to N(0, 0.02^2).",
    ),
    _row(
        "LearnableParam",
        "init",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only ones/zeros/normal exist; any other value used to initialize to ones silently.",
    ),
    _row(
        "Scan_Core",
        "mode",
        "linear_decay",
        SUPPORTED,
        "Chunkwise fp32 causal linear scan with a sigmoid-bounded decay.",
    ),
    _row(
        "Scan_Core",
        "mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "The emitted Scan_Core.forward ignores 'mode'; only linear_decay is implemented, so "
        "any other value used to run linear_decay without a word.",
    ),
    # -- Repeat / MoD wrapper ---------------------------------------------
    _row(
        "Repeat",
        "mod_scope",
        "block",
        SUPPORTED,
        "Wrap the repeated block in MoDWrapper: token routing over attention + FFN.",
    ),
    _row(
        "Repeat",
        "mod_scope",
        "ffn_only",
        EXPERIMENTAL,
        "The capacity is propagated to every SwiGLU of the subgraph; attention stays dense.",
        caveat=(
            "Only FFN tokens are routed; the ledger charges one router per SwiGLU. Prefer "
            "this over 'block' when strict RoPE position preservation matters."
        ),
    ),
    _row(
        "Repeat",
        "mod_scope",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'block' and 'ffn_only' exist; any other value emitted no MoD wrapper at all "
        "(a silent no-op).",
    ),
    _row(
        "Repeat",
        "routing_mode",
        "legacy",
        SUPPORTED,
        "Training uses a static top-k over the whole sequence; eval uses the EMA threshold. "
        "The top-k is computed from every token's score, so future tokens decide which "
        "earlier tokens are processed: training-time leakage, refused by export/Wind Tunnel.",
        caveat=(
            "Not causal in training: the router ranks all 40 (or T) tokens before selecting, "
            "so token i's gate depends on tokens > i (measured prefix-logit error 0.412273 "
            "vs 8.05e-7 for causal_threshold). Kept only for explicit, labelled inference-time "
            "experimentation; generate_pytorch/export refuse it on a training path."
        ),
    ),
    _row(
        "Repeat",
        "routing_mode",
        "causal_threshold",
        SUPPORTED,
        "Every token whose score exceeds the causal EMA threshold is processed (no top-k). "
        "This is the default: each token's gate depends on that token only, so the MoD "
        "wrapper is strictly causal on a training path.",
    ),
    _row(
        "Repeat",
        "routing_mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'legacy' and 'causal_threshold' exist; any other value behaved as "
        "causal_threshold silently.",
    ),
    _row(
        "Repeat",
        "mode",
        "loop",
        SUPPORTED,
        "Legacy Repeat-as-loop semantics (body_layers blocks executed times passes, "
        "per-component repeat_shared/unique across passes). Migration rewrites a loop-mode "
        "Repeat into Repeat(body) + Loop(controller) with feedback wiring and moves "
        "across-pass sharing to the Loop's share_attention/share_ffn/share_norm switches "
        "(body weight_binding removed; Repeat layers independent). Direct legacy Repeat "
        "loop semantics remain readable for un-migrated projects.",
    ),
    _row(
        "Repeat",
        "mode",
        "stack",
        SUPPORTED,
        "Static expanded stack of times independent layers (non-loop); repeat_shared "
        "shares a component across the expanded layers.",
    ),
    _row(
        "Repeat",
        "mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'loop' and 'stack' exist.",
    ),
    _row(
        "Repeat",
        "param_scope",
        ANY_OTHER,
        INEFFECTIVE,
        "Codegen never reads param_scope: on a non-loop Repeat, cross-layer sharing is "
        "controlled by the subgraph nodes' weight_binding (repeat_shared/group_shared/"
        "explicit). Inside a Loop body, across-pass sharing is Loop-owned via "
        "share_attention/share_ffn/share_norm and body weight_binding is rejected "
        "(legacy b9e9eef bindings migrate to those switches).",
    ),
    _row(
        "SwiGLU",
        "routing_mode",
        "legacy",
        SUPPORTED,
        "MoD router on the FFN: static top-k over the whole sequence in training, EMA "
        "threshold in eval. Leaks future tokens during training (the top-k ranks every "
        "token, including future ones); refused by export/Wind Tunnel.",
        caveat=(
            "Not causal in training: the router ranks all T tokens before selecting, so an "
            "earlier token's gate depends on later tokens. Inference-time experimentation "
            "only; export and the Wind Tunnel refuse it with the node/param/value named."
        ),
    ),
    _row(
        "SwiGLU",
        "routing_mode",
        "causal_threshold",
        SUPPORTED,
        "MoD router on the FFN: per-token causal threshold, no top-k. Default; strictly "
        "causal on a training path.",
    ),
    _row(
        "SwiGLU",
        "routing_mode",
        ANY_OTHER,
        NOT_IMPLEMENTED,
        "Only 'legacy' and 'causal_threshold' exist; any other value behaved as "
        "causal_threshold silently.",
    ),
    # The Loop node is a pure controller: loop-count/control params only. MoD routing
    # and param_scope belong to the body nodes (Repeat / SwiGLU / Attention), not to Loop.
)


def _group(rows: Iterable[Capability]) -> dict[tuple[str, str], tuple[Capability, ...]]:
    grouped: dict[tuple[str, str], list[Capability]] = {}
    for row in rows:
        grouped.setdefault((row.node_type, row.parameter), []).append(row)
    out: dict[tuple[str, str], tuple[Capability, ...]] = {}
    for key, values in grouped.items():
        seen: set[str] = set()
        for value in values:
            if value.value in seen:
                raise ValueError(f"duplicate capability row {key} -> {value.value!r}")
            seen.add(value.value)
        # ``ANY_OTHER`` is always rendered last so "explicit values first" holds.
        out[key] = tuple(sorted(values, key=lambda r: r.value == ANY_OTHER))
    return out


#: ``(node_type, parameter) -> rows``.  This mapping **is** the enum list; nothing else
#: in the code base may declare one.
CAPABILITIES: dict[tuple[str, str], tuple[Capability, ...]] = _group(_TABLE)


# ---------------------------------------------------------------------------
# Lookup API
# ---------------------------------------------------------------------------
def capabilities_for(node_type: str, parameter: str) -> tuple[Capability, ...]:
    """All audited values of one parameter (empty when the parameter is not closed)."""
    return CAPABILITIES.get((str(node_type), str(parameter)), ())


def all_capabilities() -> tuple[Capability, ...]:
    """Every row, grouped order preserved."""
    return tuple(row for rows in CAPABILITIES.values() for row in rows)


def parameter_names(node_type: str) -> tuple[str, ...]:
    """Closed-set parameters of one node type, sorted."""
    return tuple(sorted(p for (n, p) in CAPABILITIES if n == str(node_type)))


def lookup(node_type: str, parameter: str, value: Any) -> Capability | None:
    """The row that governs ``value`` (falling back to the ``ANY_OTHER`` row).

    A GUI display label (``'ffn_only [EXPERIMENTAL]'``) is presentation, not a value:
    it is resolved to the bare registry value before the lookup, so validation can never
    report a decorated-but-valid value as ``NOT_IMPLEMENTED``.  This is the last line of
    defence behind the blueprint-level canonicalization in
    :func:`weasellm.compiler.migration.canonicalize_legacy_blueprint`.
    """
    rows = capabilities_for(node_type, parameter)
    if not rows:
        return None
    key = value if isinstance(value, str) else str(value)
    if isinstance(value, str):
        canonical = resolve_display_label(node_type, parameter, value)
        if canonical is not None:
            key = canonical
    for row in rows:
        if row.value == key:
            return row
    for row in rows:
        if row.value == ANY_OTHER:
            return row
    return None


def status_of(node_type: str, parameter: str, value: Any) -> CapabilityStatus | None:
    """Status of one value, or ``None`` when the parameter is not a closed set."""
    row = lookup(node_type, parameter, value)
    return row.status if row is not None else None


def is_closed(node_type: str, parameter: str) -> bool:
    """True when an unknown value is explicitly rejected (an ``ANY_OTHER`` row exists)."""
    return any(row.value == ANY_OTHER for row in capabilities_for(node_type, parameter))


def accepted_values(node_type: str, parameter: str) -> tuple[str, ...]:
    """Explicit values the compiler/runtime accept (``ANY_OTHER`` excluded)."""
    return tuple(
        row.value
        for row in capabilities_for(node_type, parameter)
        if row.value != ANY_OTHER and row.accepted
    )


def selectable_values(node_type: str, parameter: str) -> tuple[str, ...]:
    """Values a GUI picker may offer (``SUPPORTED`` + ``EXPERIMENTAL``)."""
    return tuple(row.value for row in capabilities_for(node_type, parameter) if row.selectable)


def hidden_values(node_type: str, parameter: str) -> tuple[Capability, ...]:
    """Explicit values that must not be selectable in the GUI."""
    return tuple(
        row
        for row in capabilities_for(node_type, parameter)
        if row.value != ANY_OTHER and not row.selectable
    )


def experimental_values(node_type: str, parameter: str) -> tuple[Capability, ...]:
    """Selectable values that carry a caveat and must be badged."""
    return tuple(row for row in capabilities_for(node_type, parameter) if row.status is EXPERIMENTAL)


def ineffective_values(node_type: str, parameter: str) -> tuple[Capability, ...]:
    return tuple(row for row in capabilities_for(node_type, parameter) if row.status is INEFFECTIVE)


def is_ineffective_parameter(node_type: str, parameter: str) -> bool:
    """True when codegen never reads this parameter (every audited value is INEFFECTIVE).

    Such a parameter is kept only for reading compatibility: old blueprints carry it,
    the exported model accepts it, and editing it never changes the computation.  The
    inspector must therefore render it read-only instead of offering an editor whose
    input is silently discarded.
    """
    rows = capabilities_for(node_type, parameter)
    return bool(rows) and all(row.status is INEFFECTIVE for row in rows)


def ineffective_parameter_reason(node_type: str, parameter: str) -> str | None:
    """Why an ``INEFFECTIVE`` parameter is not read (``None`` for an effective one)."""
    if not is_ineffective_parameter(node_type, parameter):
        return None
    rows = capabilities_for(node_type, parameter)
    return rows[0].reason if rows else None


def has_gui_enum(node_type: str, parameter: str) -> bool:
    """True when the inspector should render this parameter as a picker."""
    return bool(selectable_values(node_type, parameter))


def closed_set_parameters() -> tuple[tuple[str, str], ...]:
    """Every ``(node_type, parameter)`` whose accepted values are a closed set.

    A closed set has an ``ANY_OTHER`` row, so a value outside the table is an error
    rather than a pass-through.  Every one of these parameters must be described by a
    picker mapping derived from this registry -- never by a hand-maintained table that
    can miss a parameter added later (which is how the inspector ended up with a
    ``None`` label mapping and an ``AttributeError`` in its combo callback).
    """
    return tuple(
        (node_type, parameter)
        for (node_type, parameter) in CAPABILITIES
        if is_closed(node_type, parameter)
    )


def _display_label_candidates(label: object) -> list[str]:
    """The label, then the label with one display decoration stripped at a time."""
    current = str(label).strip()
    if not current:
        return []
    out = [current]
    seen = {current}
    for _ in range(12):
        nxt = _TRAILING_DECORATION_RE.sub("", current, count=1).strip()
        if nxt == current:
            nxt = _LEADING_DECORATION_RE.sub("", current, count=1).strip()
        if not nxt or nxt == current or nxt in seen:
            break
        out.append(nxt)
        seen.add(nxt)
        current = nxt
    return out


def strip_display_decoration(label: object) -> str:
    """Return ``label`` with its outermost display decorations removed.

    Used only when no value table/registry context is available: the result is a cleaned
    label, not a value looked up or constructed by the caller.  Callers that do have a
    closed set should use :func:`canonical_value_from_label` so the returned value is one
    of the registry's strings.
    """
    candidates = _display_label_candidates(label)
    return candidates[-1] if candidates else str(label).strip()


def canonical_value_from_label(label: object, values: Iterable[str]) -> str | None:
    """Resolve a possibly decorated GUI label to one of ``values`` (or ``None``).

    ``values`` is the closed set of registry values (normally:
    :func:`selectable_values` for a picker, or every explicit value for migration).  The
    result is always one of those strings - a parameter value is **never** assembled by
    concatenating or slicing a label.  The label may be:

    * a bare registry value (the normal case);
    * a value plus the ``[EXPERIMENTAL]`` badge (regardless of spacing);
    * a value plus any Chinese display suffix / parenthetical, e.g. ``ffn_only（实验性）``;
    * an old Chinese display label from the L2 editor (``全局因果``, ``线性注意力…``, ...);
    * that old label plus a badge.

    Unknown labels resolve to ``None`` so callers can keep their old fallback behaviour.
    """
    explicit = tuple(dict.fromkeys(str(value) for value in values if value is not None))
    if not explicit:
        return None
    folded_values: dict[str, str] = {}
    for value in explicit:
        folded_values.setdefault(value.casefold(), value)
    longest_first = sorted(explicit, key=len, reverse=True)

    for candidate in _display_label_candidates(label):
        if candidate in explicit:
            return candidate
        folded = folded_values.get(candidate.casefold())
        if folded is not None:
            return folded
        alias = _GUI_LABEL_ALIASES.get(candidate)
        if alias is None:
            alias = _GUI_LABEL_ALIASES_FOLDED.get(candidate.casefold())
        if alias is not None and alias in explicit:
            return alias
        # Catch a suffix the GUI appended in another language: the label still starts
        # (or ends) with an exact accepted value and the remainder is decoration only
        # (no ASCII word characters, so "linear_attn" can never collapse to "linear").
        for value in longest_first:
            if candidate.startswith(value):
                rest = candidate[len(value):]
            elif candidate.endswith(value):
                rest = candidate[: -len(value)]
            else:
                continue
            if rest and not any(ch.isascii() and (ch.isalnum() or ch == "_") for ch in rest):
                return value
    return None


def resolve_display_label(node_type: str, parameter: str, label: object) -> str | None:
    """Resolve a display label for one closed parameter to an explicit registry value.

    Every explicit row is considered (including ``NOT_IMPLEMENTED``/``UNEXPOSED``) so a
    decorated legacy value is first recovered verbatim and can then be handled by the
    dedicated migration rules (e.g. the ``linear_attn`` alias).
    """
    explicit = tuple(
        row.value for row in capabilities_for(node_type, parameter) if row.value != ANY_OTHER
    )
    return canonical_value_from_label(label, explicit)


def gui_label(node_type: str, parameter: str, value: str) -> str:
    """The display label for ``value``; the badge is presentation-only."""
    experimental = {row.value for row in experimental_values(node_type, parameter)}
    return f"{value}{EXPERIMENTAL_BADGE}" if value in experimental else value


def gui_enum_parameters() -> tuple[tuple[str, str], ...]:
    """Every ``(node_type, parameter)`` the inspector must render as a registry picker."""
    return tuple(
        (node_type, parameter)
        for (node_type, parameter) in CAPABILITIES
        if has_gui_enum(node_type, parameter)
    )


def non_causal_parameters() -> tuple[tuple[str, str, str], ...]:
    """``(node_type, parameter, value)`` triples that break token causality on purpose."""
    return tuple(
        (row.node_type, row.parameter, row.value)
        for row in all_capabilities()
        if row.non_causal
    )


def non_causal_reasons(node_type: str, params: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """Non-causal ``(parameter, value, reason)`` selections present in ``params``."""
    out: list[tuple[str, str, str]] = []
    for (cap_node, parameter) in CAPABILITIES:
        if cap_node != str(node_type) or parameter not in params:
            continue
        row = lookup(node_type, parameter, params[parameter])
        if row is not None and row.non_causal:
            out.append((parameter, str(params[parameter]), row.caveat or row.reason))
    return out


def counts_by_status() -> dict[CapabilityStatus, int]:
    """Number of capability rows per status (documented in the audit report)."""
    counts = {status: 0 for status in STATUS_ORDER}
    for row in all_capabilities():
        counts[row.status] += 1
    return counts


def parameter_counts_by_status(node_type: str) -> dict[CapabilityStatus, int]:
    counts = {status: 0 for status in STATUS_ORDER}
    for (cap_node, _parameter), rows in CAPABILITIES.items():
        if cap_node != str(node_type):
            continue
        for row in rows:
            counts[row.status] += 1
    return counts


# ---------------------------------------------------------------------------
# Compiler validation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamDiagnostic:
    """One compile-time capability finding (converted to ``LintDiagnostic`` by callers)."""

    node_id: str
    subgraph_id: str | None
    level: str
    message: str
    parameter: str
    value: Any
    status: CapabilityStatus

    def as_lint(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "subgraph_id": self.subgraph_id,
            "level": self.level,
            "message": self.message,
        }


def _node_label(node_type: str, node_id: str, subgraph_id: str | None) -> str:
    where = f" in graph {subgraph_id!r}" if subgraph_id is not None else ""
    return f"{node_type} node {node_id!r}{where}"


def _supported_suffix(node_type: str, parameter: str) -> str:
    values = accepted_values(node_type, parameter)
    rendered = ", ".join(repr(v) for v in values) if values else "(none)"
    return f"supported values are: {rendered}."


def render_message(row: Capability, *, node_type: str, parameter: str, value: Any, label: str) -> str:
    """Human message naming node, parameter, value, supported set and the reason."""
    actual = value if isinstance(value, str) else str(value)
    if row.status is NOT_IMPLEMENTED:
        head = f"{label}: {parameter}={actual!r} is not implemented"
        tail = f" {_supported_suffix(node_type, parameter)}"
    elif row.status is EXPERIMENTAL:
        head = f"{label}: {parameter}={actual!r} is experimental"
        tail = f" {_supported_suffix(node_type, parameter)}"
    elif row.status is INEFFECTIVE:
        # Every value is accepted *and* ignored; listing a "supported set" here would
        # suggest the parameter is a choice, which is exactly the confusion to avoid.
        head = f"{label}: {parameter}={actual!r} is accepted but has no effect"
        tail = " The parameter is never read by codegen; no value changes the computation."
    elif row.status is UNEXPOSED:
        head = f"{label}: {parameter}={actual!r} is implemented but not exposed by the editor"
        tail = ""
    else:
        head = f"{label}: {parameter}={actual!r} is supported"
        tail = ""
    text = f"{head}.{tail} Reason: {row.reason}"
    if row.caveat:
        text += f" Caveat: {row.caveat}"
    return text


def validate_params(
    node_type: str,
    params: Mapping[str, Any],
    *,
    node_id: str = "",
    subgraph_id: str | None = None,
) -> list[ParamDiagnostic]:
    """Capability findings for one node's parameters.

    ``NOT_IMPLEMENTED`` -> ``error`` (the compile must fail), ``EXPERIMENTAL`` -> ``warn``
    (documented, not silent), ``SUPPORTED`` / ``UNEXPOSED`` / ``INEFFECTIVE`` -> no
    diagnostic.  ``INEFFECTIVE`` legacy fields are accepted silently and shown read-only;
    they must not add warning noise to the diagnostics panel.  Cross-parameter combination
    errors (e.g. a linear mechanism under a mask it does not implement) are appended as
    ``error`` diagnostics too.
    """
    diagnostics: list[ParamDiagnostic] = []
    label = _node_label(node_type, node_id, subgraph_id)
    for parameter in parameter_names(node_type):
        if parameter not in params:
            continue
        value = params[parameter]
        row = lookup(node_type, parameter, value)
        if row is None:  # pragma: no cover - lookup only returns None for open params
            continue
        if row.status in (SUPPORTED, UNEXPOSED, INEFFECTIVE):
            continue
        level = "error" if row.status is NOT_IMPLEMENTED else "warn"
        diagnostics.append(
            ParamDiagnostic(
                node_id=node_id,
                subgraph_id=subgraph_id,
                level=level,
                message=render_message(
                    row, node_type=node_type, parameter=parameter, value=value, label=label
                ),
                parameter=parameter,
                value=value,
                status=row.status,
            )
        )
    diagnostics.extend(
        combination_errors(node_type, params, node_id=node_id, subgraph_id=subgraph_id)
    )
    return diagnostics


def unsupported_params(
    node_type: str, params: Mapping[str, Any]
) -> list[tuple[str, Any, Capability]]:
    """``(parameter, value, row)`` for every value the compiler must refuse."""
    out: list[tuple[str, Any, Capability]] = []
    for parameter in parameter_names(node_type):
        if parameter not in params:
            continue
        row = lookup(node_type, parameter, params[parameter])
        if row is not None and row.status is NOT_IMPLEMENTED:
            out.append((parameter, params[parameter], row))
    return out


# ---------------------------------------------------------------------------
# Cross-parameter combinations
# ---------------------------------------------------------------------------
#: The parameters that describe a *different* operator than ``mechanism='linear'``.
#: Each entry is ``(parameter, supported_value, why)``.
_LINEAR_MECHANISM_CONSTRAINTS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "Attention": (
        (
            "mask_type",
            "causal",
            "the chunked scan computes the causal prefix only (a sliding window or a "
            "bidirectional sum would be a different operator)",
        ),
        (
            "attn_mode",
            "self",
            "a causal prefix scan needs the query and key/value streams to share one "
            "position axis; cross attention has no such axis",
        ),
        (
            "attn_softcap",
            "0",
            "soft-capping is a softmax logit transform; linear attention has no logits",
        ),
    ),
    "SDPA_Core": (
        (
            "mask_type",
            "causal",
            "the chunked scan computes the causal prefix only (a sliding window or a "
            "bidirectional sum would be a different operator)",
        ),
        (
            "attn_softcap",
            "0",
            "soft-capping is a softmax logit transform; linear attention has no logits",
        ),
    ),
}


def linear_mechanism_incompatibilities(
    node_type: str, params: Mapping[str, Any]
) -> list[tuple[str, Any, Any]]:
    """``(parameter, current_value, supported_value)`` incompatible with ``mechanism='linear'``.

    The UI uses this before normalising a mechanism switch so that choosing
    ``linear`` builds a valid configuration instead of a node the compiler/exporter
    refuses.  Parameters that are absent from ``params`` are not reported: their
    documented defaults already satisfy the linear mechanism (causal mask, self
    attention, no soft-cap).
    """
    constraints = _LINEAR_MECHANISM_CONSTRAINTS.get(str(node_type))
    if not constraints:
        return []
    mechanism = str(params.get("mechanism", "sdpa"))
    if mechanism != "linear":
        return []
    out: list[tuple[str, Any, Any]] = []
    for parameter, supported, _why in constraints:
        if parameter not in params:
            continue
        raw = params[parameter]
        if parameter == "attn_softcap":
            try:
                ok = float(raw or 0.0) == 0.0
            except (TypeError, ValueError):
                ok = False
            required: Any = 0.0
        else:
            ok = str(raw) == supported
            required = supported
        if not ok:
            out.append((parameter, raw, required))
    return out


def apply_linear_mechanism_constraints(
    node_type: str, params: dict[str, Any]
) -> list[tuple[str, Any, Any]]:
    """Rewrite incompatible dependent parameters to the supported defaults.

    Returns the list of applied ``(parameter, previous_value, new_value)`` changes
    so the caller can show a visible note naming exactly what was adjusted.
    """
    fixes = linear_mechanism_incompatibilities(node_type, params)
    for parameter, _previous, required in fixes:
        params[parameter] = required
    return fixes


def combination_errors(
    node_type: str,
    params: Mapping[str, Any],
    *,
    node_id: str = "",
    subgraph_id: str | None = None,
) -> list[ParamDiagnostic]:
    """Refuse parameter *combinations* the implementation does not honour.

    A per-value registry cannot express "``mask_type='sliding_window'`` is fine for
    SDPA but not for linear attention".  These checks close that gap: each one names
    the parameter, its value, the value that would be supported and the reason, and is
    an ``error`` so the compiler, the exporter, the Wind Tunnel and the exported
    runtime all refuse instead of silently running a different operator.
    """
    constraints = _LINEAR_MECHANISM_CONSTRAINTS.get(str(node_type))
    if not constraints:
        return []
    mechanism = str(params.get("mechanism", "sdpa"))
    if mechanism != "linear":
        return []
    label = _node_label(node_type, node_id, subgraph_id)
    out: list[ParamDiagnostic] = []
    for parameter, supported, why in constraints:
        if parameter not in params:
            continue
        raw = params[parameter]
        if parameter == "attn_softcap":
            try:
                ok = float(raw or 0.0) == 0.0
            except (TypeError, ValueError):
                ok = False
        else:
            ok = str(raw) == supported
        if ok:
            continue
        out.append(
            ParamDiagnostic(
                node_id=node_id,
                subgraph_id=subgraph_id,
                level="error",
                message=(
                    f"{label}: mechanism='linear' does not implement {parameter}={raw!r}; "
                    f"the only supported value for this mechanism is {parameter}={supported!r}. "
                    f"Reason: {why}. Refusing instead of silently ignoring the setting."
                ),
                parameter=parameter,
                value=raw,
                status=NOT_IMPLEMENTED,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Generated-runtime guards
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RuntimeGuard:
    """One enum argument the emitted module validates in its own ``__init__``."""

    constant: str
    node_type: str
    parameter: str
    module: str
    module_label: str
    values: tuple[str, ...] = field(default_factory=tuple)
    #: ``(value, reason)`` for every refused value, so the runtime message names the
    #: parameter, the value, the supported set **and** why the value is refused.
    reasons: tuple[tuple[str, str], ...] = field(default_factory=tuple)


#: Emitted classes that take an enum-like argument.  The constant values are generated
#: from :data:`CAPABILITIES`, so the exported code cannot drift from the audit.
_GUARD_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("_ALLOWED_ATTENTION_MASK_TYPE", "Attention", "mask_type", "Attention", "Attention"),
    ("_ALLOWED_ATTENTION_MECHANISM", "Attention", "mechanism", "Attention", "Attention"),
    ("_ALLOWED_ATTENTION_ATTN_MODE", "Attention", "attn_mode", "Attention", "Attention"),
    ("_ALLOWED_ATTENTION_ROPE_MODE", "Attention", "rope_mode", "Attention", "Attention"),
    ("_ALLOWED_SDPA_MASK_TYPE", "SDPA_Core", "mask_type", "SDPA_Core", "SDPA_Core"),
    ("_ALLOWED_SDPA_MECHANISM", "SDPA_Core", "mechanism", "SDPA_Core", "SDPA_Core"),
    ("_ALLOWED_SDPA_ROPE_MODE", "SDPA_Core", "rope_mode", "SDPA_Core", "SDPA_Core"),
    ("_ALLOWED_CHUNK_METHOD", "Chunk", "method", "Chunk", "Chunk"),
    ("_ALLOWED_UNCHUNK_METHOD", "Unchunk", "method", "Unchunk", "Unchunk"),
    ("_ALLOWED_ADD_MODE", "Add", "mode", "AddComb", "Add"),
    ("_ALLOWED_SCAN_CORE_MODE", "Scan_Core", "mode", "Scan_Core", "Scan_Core"),
    ("_ALLOWED_LEARNABLE_INIT", "LearnableParam", "init", "LearnableParamNode", "LearnableParam"),
    ("_ALLOWED_MOD_ROUTING_MODE", "SwiGLU", "routing_mode", "MoDWrapper", "MoD"),
)


def runtime_guards() -> tuple[RuntimeGuard, ...]:
    """The guards injected into every generated ``model.py``."""
    guards: list[RuntimeGuard] = []
    for constant, node_type, parameter, module, module_label in _GUARD_SPECS:
        reasons = tuple(
            (row.value, row.reason)
            for row in capabilities_for(node_type, parameter)
            if row.status is NOT_IMPLEMENTED
        )
        guards.append(
            RuntimeGuard(
                constant=constant,
                node_type=node_type,
                parameter=parameter,
                module=module,
                module_label=module_label,
                values=accepted_values(node_type, parameter),
                reasons=reasons,
            )
        )
    return tuple(guards)


def render_runtime_guards() -> str:
    """Python source appended to the generated ``model.py`` preamble.

    The emitted constants are the *only* place the exported runtime learns which values
    it accepts, and :func:`render_runtime_guards` is generated from the same table the
    compiler and the GUI read.
    """
    lines: list[str] = [
        "# --- operator capability guards -------------------------------------------------",
        "# Generated from weasellm.registry.capabilities.  A module refuses an",
        "# argument value its implementation does not honour instead of computing",
        "# something else (e.g. Attention(mask_type='linear_attn') used to run a",
        "# non-causal full attention).",
    ]
    for guard in runtime_guards():
        rendered = ", ".join(repr(v) for v in guard.values)
        if len(guard.values) == 1:
            rendered += ","
        lines.append(f"{guard.constant} = ({rendered})")
        reasons_constant = guard.constant.replace("_ALLOWED_", "_REASONS_", 1)
        reasons_src = ", ".join(f"{value!r}: {reason!r}" for value, reason in guard.reasons)
        lines.append(f"{reasons_constant} = {{{reasons_src}}}")
    lines.extend(
        [
            "",
            "",
            "def _require_supported(",
            "    module: str, parameter: str, value, allowed: tuple, reasons: dict | None = None",
            ") -> None:",
            '    """Refuse an unsupported enum value (never silently substitute one)."""',
            "    if value in allowed:",
            "        return",
            '    rendered = ", ".join(repr(v) for v in allowed)',
            "    reason = (reasons or {}).get(str(value)) or (reasons or {}).get('<other>')",
            '    detail = f" Reason: {reason}" if reason else ""',
            "    raise ValueError(",
            '        f"{module}.{parameter}={value!r} is not supported by this generated "',
            '        f"model; supported values are: {rendered}.{detail} Regenerate the module "',
            '        f"from the blueprint, or pick one of the supported values."',
            "    )",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Static notes for node types without a closed value set
# ---------------------------------------------------------------------------
#: The audit report lists these explicitly so "no enum" is never confused with "not
#: audited".  ``MLA_Latent`` is mentioned deliberately: this build has no such node.
OPEN_PARAMETER_NOTES: dict[str, str] = {
    "TokenEmbedding": "vocab_size/dim are numeric ($vars); positivity checked.",
    "RMSNorm": "dim/eps are numeric; eps is forwarded to RMSNorm.",
    "MLA": "All parameters are dimensions/ranks (kv_lora_rank, q_lora_rank, "
    "qk_nope_head_dim, qk_rope_head_dim, v_head_dim, rope_base); _mla_validate_config "
    "checks positivity. There is no MLA_Latent node type in this build: the latent path "
    "is MLA's absorbed KV cache, not a separate operator/parameter.",
    "SwiGLU": "dim/mult/mod_capacity are numeric; routing_mode is a closed set above.",
    "Attention": "dim/n_heads/n_kv_heads/window_size/rope_base/attn_softcap/lambda_init "
    "are numeric/boolean; mask_type/mechanism/attn_mode/rope_mode are closed sets above.",
    "MoE": "Routing is data-dependent, not an enum: top_k/num_experts are numeric and "
    "_moe_validate_config enforces 0 < top_k <= num_experts; the router is the learned "
    "gate. tests/test_parameter_behaviour.py proves top_k changes the expert assignment.",
    "Linear": "in_dim/out_dim/bias/tie_weights/tie_to are numeric/boolean (validated by "
    "_linear_validate_config and the weight-binding plan); quant is a closed set above.",
    "Add": "mode is a closed set above.",
    "Repeat": "subgraph/times/loop_norm/dynamic_t/bptt_steps/t_mean/t_min/t_max are "
    "numeric or boolean; mode ('loop' | 'stack') is a legacy field kept for reading; "
    "mod_scope/routing_mode/param_scope are closed sets above. Repeat is the static "
    "expanded stack; legacy loop fields migrate to Repeat(body) + Loop(controller) with "
    "feedback wiring and Loop-owned share_* switches (or a static Repeat). Repeat "
    "weight_binding is the non-loop cross-layer mechanism, not across-pass sharing.",
    "Loop": "Pure loop controller: times/loop_norm/dynamic_t/bptt_steps/t_mean/t_min/"
    "t_max are numeric or boolean; share_attention/share_ffn/share_norm are booleans "
    "(default True = reuse the component across passes; False = per-pass copies, "
    "single-Repeat body only). The looped region is graph wiring (Loop:state feedback "
    "edge + external initial edge + body nodes feeding Loop:x); the Loop node owns no "
    "subgraph/body_layers and no MoD params. Across-pass sharing is Loop-owned; body "
    "Repeat layers stay independent and explicit body weight_binding inside a Loop is "
    "rejected (legacy bindings migrate to the Loop switches).",
    "Chunk": "chunk_size/in_dim/out_dim are numeric; method/pad_to_multiple are above.",
    "Unchunk": "chunk_size/in_dim/out_dim/intra_chunk_ar are numeric/boolean; "
    "method/source_chunk are above.",
    "Split": "dim/sizes are structural (validated by the DAG/shape inference).",
    "Concat": "dim/num_inputs/n_heads are structural.",
    "Reshape": "shape_expr is an L3 annotation; the emitted forward is a contiguous() "
    "view and the real reshape is expressed by the graph's edges.",
    "Permute": "dims is a tuple of integers applied directly.",
    "MathOp": "op is a closed set above.",
    "Activation": "fn is a closed set above.",
    "Norm": "type is a closed set above; dim is numeric.",
    "RoPE": "n_heads/rope_base are numeric.",
    "LearnableParam": "shape is numeric; init is a closed set above.",
    "SDPA_Core": "scale/n_heads/n_kv_heads/window_size/qk_norm/attn_softcap/"
    "value_residual/lambda_init/dim/rope_base are numeric/boolean; mask_type, mechanism "
    "and rope_mode are closed sets above.",
    "Scan_Core": "mode is a closed set above; chunk_size/decay_min are not exposed.",
    "TensorWrangle": "init_code/forward_code are arbitrary Python (escape hatch); "
    "inputs/outputs/output_shapes are structural. Nothing here is silently substituted: "
    "the code is emitted verbatim and any error surfaces at run time.",
    "MTP": "num_extra_heads/weight are numeric; weight <= 0 disables the heads "
    "(documented, and the emitted module is not instantiated at all).",
    "MoD": "Wrapper modifier only (not in schema.NodeType, not emittable): realised "
    "through Repeat.mod_capacity / SwiGLU.mod_capacity and mod_scope/routing_mode above.",
}


#: Deliberate non-causal escape hatches that are not enum-driven but still bypass
#: causality; listed so the audit report is complete.
OPEN_NON_CAUSAL_NOTES: tuple[str, ...] = (
    "TensorWrangle: forward_code may implement any operator, including a non-causal one; "
    "it is an explicit escape hatch and cannot be audited statically.",
)


# ---------------------------------------------------------------------------
# Audit report data (used by scripts/render_parameter_audit.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AuditRow:
    """One line of ``docs/PARAMETER_AUDIT.md``."""

    node_type: str
    parameter: str
    value: str
    status: str
    default: str
    reason: str
    caveat: str = ""
    non_causal: bool = False
    source: str = "capability"


def _format_default(value: Any, global_defaults: Mapping[str, Any]) -> str:
    if isinstance(value, str) and value.startswith("$"):
        resolved = global_defaults.get(value[1:])
        return f"`{value}` (= {resolved!r})" if resolved is not None else f"`{value}`"
    return repr(value)


def audit_rows() -> list[AuditRow]:
    """Every audited parameter, with the registry defaults resolved programmatically."""
    # Local imports: ``nodes`` imports this module (cycle), ``schema`` does not.
    from weasellm.registry.nodes import NODE_REGISTRY

    try:  # pragma: no cover - schema is always importable in practice
        from weasellm.schema import GlobalConfig

        global_defaults: Mapping[str, Any] = GlobalConfig().model_dump()
    except Exception:  # pragma: no cover
        global_defaults = {}

    rows: list[AuditRow] = []
    for node_type in NODE_REGISTRY:
        spec = NODE_REGISTRY[node_type]
        defaults = dict(spec.default_params)
        for parameter in sorted(defaults):
            default_text = _format_default(defaults[parameter], global_defaults)
            caps = capabilities_for(node_type, parameter)
            if caps:
                for row in caps:
                    rows.append(
                        AuditRow(
                            node_type=node_type,
                            parameter=parameter,
                            value="any other value" if row.value == ANY_OTHER else row.value,
                            status=row.status.value,
                            default=default_text,
                            reason=row.reason,
                            caveat=row.caveat,
                            non_causal=row.non_causal,
                        )
                    )
                continue
            rows.append(
                AuditRow(
                    node_type=node_type,
                    parameter=parameter,
                    value="(numeric/boolean)",
                    status=SUPPORTED.value,
                    default=default_text,
                    reason="Open value (number/string/boolean/structure), no closed set: "
                    "validated by this node's validate_config handler.",
                    source="default",
                )
            )
    # Capability rows for parameters that are consumed but are not registry defaults.
    for (node_type, parameter), caps in CAPABILITIES.items():
        if parameter in NODE_REGISTRY[node_type].default_params:
            continue
        for row in caps:
            rows.append(
                AuditRow(
                    node_type=node_type,
                    parameter=parameter,
                    value="any other value" if row.value == ANY_OTHER else row.value,
                    status=row.status.value,
                    default="(not a registry default)",
                    reason=row.reason,
                    caveat=row.caveat,
                    non_causal=row.non_causal,
                )
            )
    return rows


STATUS_LEGEND: dict[CapabilityStatus, str] = {
    SUPPORTED: "implemented; changing the value provably changes the computation",
    EXPERIMENTAL: "implemented and selectable, but the semantics/numerics may change",
    NOT_IMPLEMENTED: "no implementation; rejected by the compiler, the runtime and the GUI",
    UNEXPOSED: "implemented and accepted, deliberately not offered by the GUI",
    INEFFECTIVE: "accepted silently but never read by codegen (legacy compatibility; no warning)",
}


def _md(text: str) -> str:
    """Escape a cell for a Markdown table (no pipes, no line breaks)."""
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def render_audit_markdown() -> str:
    """Render ``docs/PARAMETER_AUDIT.md`` from this registry (deterministic)."""
    from weasellm.registry.nodes import NODE_REGISTRY

    rows = audit_rows()
    counts = counts_by_status()
    closed_sets = len(CAPABILITIES)
    audited_nodes = len({node for (node, _parameter) in CAPABILITIES})
    explicit = sum(1 for row in all_capabilities() if row.value != ANY_OTHER)

    lines: list[str] = [
        "# Parameter Capability Audit",
        "",
        "Every operator parameter of every node type, with the status of each value it",
        "accepts. Generated from `weasellm/registry/capabilities.py` by",
        "`scripts/render_parameter_audit.py`; `tests/test_capabilities.py` asserts that",
        "this file, the compiler, the exported runtime and the GUI cannot drift apart.",
        "",
        "The rule this table enforces: **no unimplemented, unsupported or invalid operator",
        "configuration may silently degrade into another computation.** A value the",
        "generated code does not honour is refused at compile time, refused again by the",
        "exported module's own `__init__`, and never offered by the editor.",
        "",
        "## Status summary",
        "",
        "| Status | Rows | Meaning |",
        "|---|---|---|",
    ]
    for status in STATUS_ORDER:
        lines.append(f"| `{status.value}` | {counts[status]} | {STATUS_LEGEND[status]} |")
    lines.append(
        f"| **capability rows** | **{sum(counts.values())}** | audited enum-like values |"
    )
    lines.append("")
    lines.append(
        f"Closed value sets: **{closed_sets}** `(node type, parameter)` pairs across "
        f"**{audited_nodes}** node types; {explicit} explicitly enumerated values plus the "
        "`any other value` rows that close each set. "
        f"`{len(rows)}` audit rows cover every parameter of the "
        f"{len(NODE_REGISTRY)} registered node types."
    )
    lines.extend(
        [
            "",
            "## What each status does",
            "",
            "| Status | Compiler | Exported `model.py` | Inspector |",
            "|---|---|---|---|",
            "| `SUPPORTED` | accepted | accepted | selectable |",
            "| `EXPERIMENTAL` | accepted + warning | accepted | selectable, badged `[EXPERIMENTAL]` |",
            "| `NOT_IMPLEMENTED` | **rejected** (`LintDiagnostic` error, export raises) | "
            "**`ValueError`** from `__init__` | **not selectable**, reason shown |",
            "| `UNEXPOSED` | accepted | accepted | not offered (project-JSON only) |",
            "| `INEFFECTIVE` | accepted silently (no warning) | accepted (no effect) | **read-only**, no note |",
            "",
            "## Reading compatibility (`INEFFECTIVE` parameters)",
            "",
            "`INEFFECTIVE` parameters are kept for **reading compatibility**: an older",
            "project JSON or `.loom` may carry them, and it must still load, export and run",
            "unchanged.  They are therefore *accepted silently* by the compiler (no warning",
            "in the diagnostics panel) and by the exported `model.py`, and the editor renders",
            "them **read-only** with no explanatory note, so old projects are not noisy while",
            "a user still cannot edit a value that codegen never reads.",
            "",
            "### `Chunk.pad_to_multiple`",
            "",
            "The emitted `Chunk` always pads with `F.pad` to a multiple of `chunk_size`;",
            "the flag is never read, so `False` does not disable padding.",
            "",
            "### `Unchunk.source_chunk`",
            "",
            "Advisory only.  The compiler binds every `Unchunk` to the `Chunk` it actually",
            "unwinds **structurally**, from the DAG (LIFO under nesting, isolated across",
            "parallel branches), via `codegen._bind_chunk_unchunk`.  The emitted",
            "`orig_len=_orig_len_<chunk>` argument comes from that pairing, never from the",
            "hand-typed name: `tests/test_hardening.py` sets a deliberately wrong",
            "`source_chunk` (pointing at a chunk with a different captured length) and",
            "shows that the model still binds and runs correctly.",
            "",
            "### `Repeat` / `Loop` `param_scope`",
            "",
            "Codegen never reads `param_scope`. On a non-loop Repeat, cross-layer sharing",
            "is controlled by the subgraph nodes' `weight_binding` block (`repeat_shared`",
            "= shared across expanded stack layers; `unique` = separate). Inside a Loop",
            "body the Repeat layers are independent and across-pass sharing is owned by",
            "the Loop node's `share_attention` / `share_ffn` / `share_norm` booleans",
            "(default ON; OFF = per-pass copies, single-Repeat body only). Explicit body",
            "`weight_binding` inside a Loop is rejected with a named diagnostic; old",
            "b9e9eef/legacy blueprints that encoded across-pass sharing in body",
            "`weight_binding` migrate to the Loop switches (warn) and lose the body",
            "bindings. The Loop node is a pure controller (`x` -> `out`, `state`;",
            "loop-control/sharing params only) and the looped region is graph wiring: a",
            "`Loop:state` feedback edge into the body entry, an external initial edge",
            "into that same entry, body nodes feeding `Loop:x`, and `Loop:out` downstream.",
            "Repeat is the static expanded stack. Legacy body-owning Loop nodes and legacy",
            "Repeat `share_weights` / `inner_layers` / `mode` migrate to Repeat(body) +",
            "Loop(controller) (or a static Repeat) with warnings.",
            "",
            "## Cross-parameter refusals",
            "",
            "Some combinations are not a single-value question.  They are refused with the",
            "parameter, the value, the supported value and the reason (never silently",
            "ignored):",
            "",
            "| Node type | When | Parameter | Must be | Why |",
            "|---|---|---|---|---|",
        ]
    )
    for node_type, constraints in _LINEAR_MECHANISM_CONSTRAINTS.items():
        for parameter, supported, why in constraints:
            lines.append(
                f"| `{node_type}` | `mechanism='linear'` | `{parameter}` | "
                f"`{supported}` | {_md(why)} |"
            )
    lines.extend(
        [
            "",
            "## Causality labelling",
            "",
            "A module marked `non_causal` breaks token causality on purpose. The registry",
            "marks it, the generated source labels it (`# NON-CAUSAL`), the module exposes",
            "`is_causal = False`, and the compiler emits a **warning** (not an error) when",
            "such a module sits on an autoregressive LM path (token embedding -> logits).",
            "",
            "| Node type | Parameter | Value | Caveat |",
            "|---|---|---|---|",
        ]
    )
    for row in all_capabilities():
        if not row.non_causal:
            continue
        lines.append(
            f"| `{row.node_type}` | `{row.parameter}` | `{row.value}` | {_md(row.caveat)} |"
        )
    lines.extend(
        [
            "",
            "Non-enum escape hatches that may also be non-causal:",
            "",
        ]
    )
    for note in OPEN_NON_CAUSAL_NOTES:
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Every parameter, every value",
            "",
            "`Default` is derived programmatically from `NODE_REGISTRY[type].default_params`",
            "(a `$var` is resolved against `GlobalConfig`'s default), so the table cannot",
            "drift from the registry's own defaults.",
            "",
        ]
    )

    for node_type in NODE_REGISTRY:
        lines.append(f"### `{node_type}`")
        lines.append("")
        node_rows = [row for row in rows if row.node_type == node_type]
        if not node_rows:
            lines.append("_No parameters._")
            lines.append("")
            continue
        lines.append("| Parameter | Value | Status | Default | Reason |")
        lines.append("|---|---|---|---|---|")
        for row in node_rows:
            reason = row.reason
            if row.caveat:
                reason = f"{reason} **Caveat:** {row.caveat}"
            if row.non_causal:
                reason = f"**NON-CAUSAL.** {reason}"
            lines.append(
                f"| `{row.parameter}` | `{row.value}` | `{row.status}` | {_md(row.default)} | "
                f"{_md(reason)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Node types without a closed value set",
            "",
            "Listed so that \"no enum\" is never mistaken for \"not audited\". These",
            "parameters are numbers, booleans or structural expressions and are validated",
            "by the node's own `validate_config` handler.",
            "",
            "| Node type | What is validated instead |",
            "|---|---|",
        ]
    )
    for node_type in NODE_REGISTRY:
        note = OPEN_PARAMETER_NOTES.get(node_type, "No closed value set.")
        lines.append(f"| `{node_type}` | {_md(note)} |")
    lines.append("")
    return "\n".join(lines)
