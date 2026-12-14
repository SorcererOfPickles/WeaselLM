"""Proxy scaling and closed-form analytical Llama baseline solver.

The Wind-Tunnel proxy is a *structurally faithful* downscale, not a small model that
is trained for quality.  Three knobs are deliberately rescaled, and this module is
the single place that documents why:

* **Width / depth** (``d_model``, ``layer_ratio``) shrink the body so a run fits on a
  consumer GPU.  ``layer_ratio`` is applied per scalable ``Repeat`` in ``resolve.py``.
* **Vocabulary** (``vocab_size`` 32 000 -> 4 096 by default) is a *parameter-budget*
  choice.  The vocabulary is not part of the architecture under test: a 32 k tied
  embedding+head is 65.5 M parameters (31% of the 209 M Llama preset) and would make
  the proxy's ledger dominated by a table nobody is probing.  4 096 keeps the
  embedding/head visible but small.  The fidelity report still shows the axis as
  ``CHANGED`` - the downscale is intentional and must never be mistaken for a
  preserved property.  A tokenizer used against the proxy must fit its vocabulary
  (``bench.py --tokenizer`` validates this and refuses instead of truncating ids).
* **GQA grouping** (``n_heads`` / ``n_kv_heads``) is *preserved*.  The proxy keeps
  the original ratio and scales the KV head count proportionally, with a minimum of
  one KV head.  If the ratio cannot be represented with the configured proxy head
  count, :func:`build_proxy_blueprint` raises :class:`ProxyGQARatioError` instead of
  silently changing the architecture (e.g. 6 query heads cannot express a 4:1 group).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.presets.llama import build_llama_preset
from weasellm.schema import (
    PROXY_LOCKABLE_FIELDS,
    ArchBlueprint,
    ProxyScaleConfig,
    ProxyScaleLockError,
)

#: Human-readable note used by the fidelity report / docs.  Kept in one place so the
#: code and the acceptance document cannot drift apart.
PROXY_VOCABULARY_NOTE = (
    "proxy vocabulary is deliberately downscaled to keep the embedding/head from "
    "dominating the parameter budget; it is not a preserved architectural property"
)

#: Comparison bases the analytical Llama baseline can be aligned on.  ``total`` is
#: handled by the generated ``bench.py`` (which knows the proxy's total parameter
#: count); the compiler-side solver is used for body params and equal FLOPs.
BASELINE_COMPARE_MODES = ("body", "flops")

#: Relative FLOPs residual accepted for equal-FLOPs mode.  A larger residual is a
#: refusal: the run never claims "equal FLOPs" while comparing materially unequal work.
FLOPS_MATCH_TOLERANCE = 0.05

#: Hard cap on the solved baseline depth (a target beyond this is refused, not built).
MAX_BASELINE_LAYERS = 4096

#: The estimation basis recorded in every equal-FLOPs summary / report.  It states what
#: ``weasellm.compiler.shape_infer`` actually counts, so "equal FLOPs" is never claimed
#: without saying *whose* accounting was used.  Kept as a semantic string (not a code
#: comment) because it is surfaced in the GUI, the JSON summary and the docs.
FLOPS_BASIS = (
    "ledger flops_per_token (shape_infer): 2x MACs for every matmul (Q/K/V/O, SwiGLU "
    "gate/up/down, LM head, and any auxiliary MTP head), 2xd_model per RMSNorm, plus the "
    "attention term: 4xd_model x max_seq_len per layer for mechanism='sdpa' (quadratic "
    "softmax), or 4xd_model x head_dim + 2x64xd_model per layer for mechanism='linear' "
    "(chunked causal scan, C=64: read + write of the D x Dv state and the intra-chunk "
    "triangle -- no S^2 term); the token-embedding lookup contributes no FLOPs and tied "
    "weights are counted once. The Llama baseline has no MTP head and is always plain "
    "softmax attention; structural compute differences are absorbed by the solved shape "
    "and remain visible in match_error."
)


class ProxyGQARatioError(ValueError):
    """The original GQA ratio cannot be represented by the proxy head count.

    Raised instead of silently changing the grouping: a proxy that reports GQA 2:1
    for a 4:1 model would mis-state what was measured.
    """


class BaselineSolverError(ValueError):
    """No Llama baseline reaches the requested FLOPs target within tolerance.

    Raised instead of returning a baseline with a large residual and pretending the
    comparison matched.
    """


@dataclass
class BaselineSpec:
    """Llama-style baseline solved against the proxy ledger.

    ``match_mode`` records which axis was matched (``body`` or ``flops``) and
    ``match_error`` is the *relative* miss of the integer solution.  The FLOPs value
    is always measured with the ledger estimator (see :func:`measure_llama_baseline`),
    never with a different private formula.
    """

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_mult: float
    body_params: int
    total_params: int
    flops_per_token: int
    match_mode: str = "body"
    match_error: float = 0.0
    flops_basis: str = FLOPS_BASIS


def gqa_ratio(n_heads: int, n_kv_heads: int) -> tuple[int, int]:
    """Reduced ``(query_heads, kv_heads)`` ratio (always positive, never 0:something)."""
    heads = max(1, int(n_heads))
    kv_heads = max(1, int(n_kv_heads))
    common = math.gcd(heads, kv_heads)
    return heads // common, kv_heads // common


def proxy_gqa_heads(n_heads: int, n_kv_heads: int, proxy_n_heads: int) -> tuple[int, int]:
    """Proxy head counts that keep the original GQA grouping exactly.

    Returns ``(proxy_n_heads, proxy_n_kv_heads)`` where
    ``proxy_n_heads / proxy_n_kv_heads == n_heads / n_kv_heads`` (in reduced form)
    and ``proxy_n_kv_heads >= 1``.

    Raises:
        ProxyGQARatioError: ``proxy_n_heads`` is not a multiple of the ratio's query
            term, so no integer KV-head count can preserve the grouping.
    """
    ratio_heads, ratio_kv = gqa_ratio(n_heads, n_kv_heads)
    proxy_heads = max(1, int(proxy_n_heads))
    if proxy_heads % ratio_heads != 0:
        kv_options = sorted(
            {
                max(1, proxy_heads * ratio_kv // ratio_heads),
                max(1, math.ceil(proxy_heads * ratio_kv / ratio_heads)),
                max(1, math.floor(proxy_heads * ratio_kv / ratio_heads)),
            }
        )
        raise ProxyGQARatioError(
            f"Cannot preserve GQA grouping {ratio_heads}:{ratio_kv} "
            f"(from n_heads={int(n_heads)}, n_kv_heads={int(n_kv_heads)}) with "
            f"proxy n_heads={proxy_heads}: no integer KV-head count gives that ratio "
            f"(nearest options: {', '.join(f'{proxy_heads}:{k}' for k in kv_options)}). "
            f"Set proxy_scale.n_heads to a multiple of {ratio_heads}, or change the "
            "original n_heads/n_kv_heads. Refusing instead of silently changing the "
            "architecture."
        )
    proxy_kv_heads = proxy_heads // ratio_heads * ratio_kv
    return proxy_heads, max(1, proxy_kv_heads)


def normalized_proxy_scale(blueprint: ArchBlueprint) -> ProxyScaleConfig:
    """Return ``proxy_scale`` with locked fields and a ratio-preserving ``n_kv_heads``.

    ``ProxyScaleConfig.lock`` pins selected proxy fields to the *original* model's value
    instead of auto-scaling them (``layer_ratio`` pins to 1.0: the original has no
    ratio).  A locked combination that cannot be represented exactly raises
    :class:`ProxyScaleLockError` rather than silently rounding a width or regrouping the
    heads.  The returned object is a copy; the caller's blueprint is never mutated.
    """
    gc = blueprint.global_config
    ps = gc.proxy_scale.model_copy(deep=True)
    locks = tuple(ps.lock)
    unknown = sorted({name for name in locks if name not in PROXY_LOCKABLE_FIELDS})
    if unknown:
        raise ProxyScaleLockError(
            f"proxy_scale.lock contains unknown field(s) {unknown}; lockable fields are: "
            f"{', '.join(PROXY_LOCKABLE_FIELDS)}"
        )

    # Locked fields keep the original model's values (never the downscaled default).
    if "vocab_size" in locks:
        ps.vocab_size = int(gc.vocab_size)
    if "d_model" in locks:
        ps.d_model = int(gc.d_model)
    if "n_heads" in locks:
        ps.n_heads = int(gc.n_heads)
    if "n_kv_heads" in locks:
        ps.n_kv_heads = int(gc.n_kv_heads)
    if "layer_ratio" in locks:
        ps.layer_ratio = 1.0

    # Preserve the original GQA grouping.  When n_heads is locked this derives exactly the
    # original KV count; when n_kv_heads is locked the derived value must agree (otherwise
    # the two locks contradict each other and the run is refused below).
    ps.n_heads, derived_kv = proxy_gqa_heads(gc.n_heads, gc.n_kv_heads, ps.n_heads)
    if "n_kv_heads" in locks:
        if derived_kv != int(gc.n_kv_heads):
            raise ProxyScaleLockError(
                f"proxy_scale.lock pins n_kv_heads={int(gc.n_kv_heads)} but preserving the "
                f"original GQA grouping {gqa_ratio(gc.n_heads, gc.n_kv_heads)[0]}:"
                f"{gqa_ratio(gc.n_heads, gc.n_kv_heads)[1]} with proxy n_heads={ps.n_heads} "
                f"would derive n_kv_heads={derived_kv}. Unlock n_kv_heads or set proxy "
                "n_heads to a value that gives the original grouping; refusing to regroup "
                "the proxy heads silently."
            )
        ps.n_kv_heads = int(gc.n_kv_heads)
    else:
        ps.n_kv_heads = derived_kv

    # Compatibility of the (possibly locked) tuple.  Never round a locked value.
    if ps.vocab_size <= 0:
        raise ProxyScaleLockError(
            f"proxy_scale.lock={locks!r} leaves vocab_size={ps.vocab_size}; it must be positive."
        )
    if ps.d_model <= 0 or ps.n_heads <= 0 or ps.n_kv_heads <= 0:
        raise ProxyScaleLockError(
            f"proxy_scale.lock={locks!r} leaves d_model={ps.d_model}, n_heads={ps.n_heads}, "
            f"n_kv_heads={ps.n_kv_heads}; all must be positive."
        )
    if ps.d_model % ps.n_heads != 0:
        raise ProxyScaleLockError(
            f"proxy_scale.lock={locks!r} leaves d_model={ps.d_model} and n_heads={ps.n_heads}, "
            f"but {ps.d_model} is not divisible by {ps.n_heads} "
            f"(head_dim would be {ps.d_model / ps.n_heads:.3f}). Refusing to round the proxy "
            "width; unlock d_model/n_heads or change the original architecture."
        )
    if ps.n_heads % ps.n_kv_heads != 0:
        raise ProxyScaleLockError(
            f"proxy_scale.lock={locks!r} leaves n_heads={ps.n_heads} and "
            f"n_kv_heads={ps.n_kv_heads}, but n_heads is not divisible by n_kv_heads. "
            "Refusing to regroup the proxy heads silently."
        )
    if not (0.0 < float(ps.layer_ratio) <= 1.0):
        raise ProxyScaleLockError(
            f"proxy_scale.lock={locks!r} leaves layer_ratio={ps.layer_ratio}; it must be in "
            "(0, 1]. Locking layer_ratio means full depth (1.0)."
        )
    return ps


def normalize_proxy_scale(blueprint: ArchBlueprint) -> ArchBlueprint:
    """Copy of *blueprint* whose ``proxy_scale`` records the derived GQA head counts.

    ``export_blueprint`` writes this copy as ``architecture.json`` so the exported
    ``bench.py`` computes exactly the same fidelity rows as the GUI (it reads
    ``proxy_scale`` from that file).  The user's project is untouched.
    """
    bp = blueprint.model_copy(deep=True)
    bp.global_config.proxy_scale = normalized_proxy_scale(blueprint)
    return bp


def build_proxy_blueprint(blueprint: ArchBlueprint) -> ArchBlueprint:
    """Downscale a full blueprint into a wind-tunnel proxy blueprint.

    The GQA ratio is preserved (see :func:`proxy_gqa_heads`); an impossible ratio
    raises :class:`ProxyGQARatioError` rather than returning a proxy that silently
    groups heads differently.
    """
    normalized = normalize_proxy_scale(blueprint)
    return resolve_blueprint(normalized, proxy=True).blueprint


def _llama_layer_body_params(d_model: int, n_heads: int, n_kv_heads: int, ffn_mult: float) -> int:
    head_dim = d_model // max(1, n_heads)
    kv_dim = n_kv_heads * head_dim
    attn_p = 2 * d_model * d_model + 2 * d_model * kv_dim
    d_ff = int(round(d_model * ffn_mult))
    ffn_p = 3 * d_model * d_ff
    norms_p = 2 * d_model
    return attn_p + ffn_p + norms_p


def _llama_layer_flops(
    d_model: int, n_heads: int, n_kv_heads: int, ffn_mult: float, seq_len: int
) -> int:
    """Per-layer FLOPs *exactly as* ``shape_infer`` counts them for one Llama block.

    Mirrors ``Attention`` (``2*attn_params + 4*dim*seq_len``), ``SwiGLU``
    (``2*ffn_params``) and the two RMSNorms (``2*dim`` each).  The solver's reported
    number still comes from :func:`measure_llama_baseline`; this closed form only guides
    the search, and ``tests/test_rc2_flops_compare.py`` pins the two together.
    """
    head_dim = d_model // max(1, n_heads)
    kv_dim = n_kv_heads * head_dim
    attn_p = 2 * d_model * d_model + 2 * d_model * kv_dim
    d_ff = int(round(d_model * ffn_mult))
    ffn_p = 3 * d_model * d_ff
    attn_flops = int(round(2 * attn_p + 4 * d_model * int(seq_len)))
    return attn_flops + int(round(2 * ffn_p)) + 4 * d_model


def _llama_baseline_blueprint(
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    max_seq_len: int,
) -> ArchBlueprint:
    """The *plain* Llama baseline blueprint the Wind Tunnel actually trains.

    ``build_llama_preset`` also carries an auxiliary ``MTP`` head; the analytical
    baseline model has no such head, so it is removed here and its FLOPs are never
    attributed to the baseline.
    """
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size = int(vocab_size)
    gc.d_model = int(d_model)
    gc.n_layers = int(n_layers)
    gc.n_heads = int(n_heads)
    gc.n_kv_heads = int(n_kv_heads)
    gc.max_seq_len = int(max_seq_len)
    bp.graph.nodes = [node for node in bp.graph.nodes if node.type != "MTP"]
    bp.graph.edges = [
        edge
        for edge in bp.graph.edges
        if not (edge.source.startswith("mtp:") or edge.target.startswith("mtp:"))
    ]
    return bp


def measure_llama_baseline(
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    max_seq_len: int,
    ffn_mult: float = 2.6667,
) -> tuple[int, int, int]:
    """``(active_body_params, total_params, flops_per_token)`` for a plain Llama baseline.

    This runs the real ledger (``resolve_blueprint`` -> ``analyze_dag`` ->
    ``infer_shapes_and_ledger``) on the same graph shape the benchmark builds, so the
    FLOPs comparison uses the *same estimator* as the exported ledger -- not a
    re-derived private formula.
    """
    bp = _llama_baseline_blueprint(
        vocab_size, d_model, n_layers, n_heads, n_kv_heads, max_seq_len
    )
    resolved = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(resolved.blueprint)
    inf = infer_shapes_and_ledger(resolved.blueprint, dag)
    return (
        int(inf.ledger.active_body_params),
        int(inf.ledger.total_params),
        int(inf.ledger.flops_per_token),
    )


def _baseline_candidates(
    mode: str,
    target_body: int,
    target_flops: int,
    vocab_size: int,
    seq_len: int,
    ffn_mult: float,
) -> list[tuple[float, int, int]]:
    """Cheap closed-form search over ``(d_model, n_layers)``; returns error-sorted tuples."""
    candidates: list[tuple[float, int, int]] = []
    for d_model in range(128, 1025, 32):
        n_heads = max(1, d_model // 64)
        n_kv_heads = max(1, n_heads // 2)
        if d_model % n_heads or n_heads % n_kv_heads:
            continue  # invalid head geometry: never silently round it
        per_layer = _llama_layer_body_params(d_model, n_heads, n_kv_heads, ffn_mult)
        if mode == "flops":
            # FLOPs = L*(2*per_layer + 4*d*seq) + 2*d + 2*d*vocab.
            # The fixed part is the final norm plus the tied LM-head matmul.
            fixed = 2 * d_model + 2 * d_model * vocab_size
            per_layer_flops = 2 * per_layer + 4 * d_model * seq_len
            estimate = (target_flops - fixed) / max(1, per_layer_flops)
            base = int(round(estimate))
            layer_options = sorted(
                {max(1, base - 1), max(1, base), min(MAX_BASELINE_LAYERS, base + 1)}
            )
        else:
            base = int(round(target_body / max(1, per_layer)))
            layer_options = [max(1, min(MAX_BASELINE_LAYERS, base))]
        for n_layers in layer_options:
            if n_layers < 1 or n_layers > MAX_BASELINE_LAYERS:
                continue
            body, total, flops = _closed_form_baseline_totals(
                d_model, n_layers, n_heads, n_kv_heads, ffn_mult, vocab_size, seq_len
            )
            if mode == "flops":
                err = abs(flops - target_flops) / max(1, target_flops)
            else:
                p_err = abs(body - target_body) / max(1, target_body)
                f_err = abs(flops - target_flops) / max(1, target_flops)
                err = p_err + 0.5 * f_err
            candidates.append((float(err), d_model, n_layers))
    candidates.sort(key=lambda item: item[0])
    return candidates


def _closed_form_baseline_totals(
    d_model: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    ffn_mult: float,
    vocab_size: int,
    seq_len: int,
) -> tuple[int, int, int]:
    per_layer = _llama_layer_body_params(d_model, n_heads, n_kv_heads, ffn_mult)
    body = n_layers * per_layer + d_model  # + final RMSNorm
    total = body + vocab_size * d_model  # tied embedding counted once
    flops = (
        n_layers * _llama_layer_flops(d_model, n_heads, n_kv_heads, ffn_mult, seq_len)
        + 2 * d_model  # final RMSNorm
        + 2 * d_model * vocab_size  # tied LM-head matmul (no extra parameters)
    )
    return body, total, flops


def solve_analytical_baseline(
    target_active_body_params: int,
    target_flops_per_token: int,
    proxy_blueprint: ArchBlueprint,
    mode: str = "body",
) -> BaselineSpec:
    """Solve a Llama baseline on the requested axis.

    ``mode="body"`` matches the proxy's active body parameters (with FLOPs as a
    secondary term); ``mode="flops"`` matches the proxy ledger's ``flops_per_token``
    using the *same estimator* (see :func:`measure_llama_baseline`) and records the
    residual in ``match_error``.  Equal-FLOPs mode refuses -- with
    :class:`BaselineSolverError` -- when no baseline reaches
    :data:`FLOPS_MATCH_TOLERANCE`, instead of silently comparing unequal compute.
    """
    if mode not in BASELINE_COMPARE_MODES:
        raise ValueError(
            f"unknown baseline compare mode {mode!r}; choose one of {', '.join(BASELINE_COMPARE_MODES)}"
        )
    gc = proxy_blueprint.global_config
    vocab_size = int(gc.vocab_size)
    seq_len = int(gc.max_seq_len)
    ffn_mult = 2.6667
    target_body = max(1, int(target_active_body_params))
    target_flops = max(1, int(target_flops_per_token))

    closed = _baseline_candidates(
        mode, target_body, target_flops, vocab_size, seq_len, ffn_mult
    )
    if not closed:
        raise BaselineSolverError(
            "Cannot build any valid Llama baseline candidate "
            f"(target {target_flops:,} FLOPs/token, {target_body:,} body params). "
            "Refusing instead of silently comparing unequal models."
        )

    # Verify the most promising closed-form candidates with the real ledger.  The
    # reported numbers therefore come from shape_infer's estimator, not from the mirror.
    best: tuple | None = None
    seen: set[tuple[int, int]] = set()
    for _closed_err, d_model, n_layers in closed[:8]:
        n_heads = max(1, d_model // 64)
        n_kv_heads = max(1, n_heads // 2)
        for layers in sorted(
            {max(1, n_layers - 1), n_layers, min(MAX_BASELINE_LAYERS, n_layers + 1)}
        ):
            key = (d_model, layers)
            if key in seen or layers < 1 or layers > MAX_BASELINE_LAYERS:
                continue
            seen.add(key)
            body, total, flops = measure_llama_baseline(
                vocab_size, d_model, layers, n_heads, n_kv_heads, seq_len, ffn_mult
            )
            if mode == "flops":
                err = abs(flops - target_flops) / target_flops
            else:
                err = abs(body - target_body) / target_body + 0.5 * abs(
                    flops - target_flops
                ) / target_flops
            if best is None or err < best[0]:
                best = (err, d_model, layers, n_heads, n_kv_heads, body, total, flops)

    assert best is not None  # closed is non-empty and every candidate was validated
    err, d_model, n_layers, n_heads, n_kv_heads, body, total, flops = best
    if mode == "flops" and err > FLOPS_MATCH_TOLERANCE:
        raise BaselineSolverError(
            f"Cannot match the proxy's {target_flops:,} FLOPs/token with a plain Llama "
            f"baseline within {FLOPS_MATCH_TOLERANCE:.0%}: the closest solved candidate "
            f"(d_model={d_model}, n_layers={n_layers}) measures {flops:,} FLOPs/token "
            f"({err:.2%} off). Refusing instead of silently comparing unequal compute; "
            "adjust proxy_scale or choose a parameter comparison mode."
        )
    return BaselineSpec(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        ffn_mult=ffn_mult,
        body_params=body,
        total_params=total,
        flops_per_token=flops,
        match_mode=mode,
        match_error=float(err),
    )
