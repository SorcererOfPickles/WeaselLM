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

from weasellm.compiler.resolve import resolve_blueprint
from weasellm.schema import ArchBlueprint, ProxyScaleConfig

#: Human-readable note used by the fidelity report / docs.  Kept in one place so the
#: code and the acceptance document cannot drift apart.
PROXY_VOCABULARY_NOTE = (
    "proxy vocabulary is deliberately downscaled to keep the embedding/head from "
    "dominating the parameter budget; it is not a preserved architectural property"
)


class ProxyGQARatioError(ValueError):
    """The original GQA ratio cannot be represented by the proxy head count.

    Raised instead of silently changing the grouping: a proxy that reports GQA 2:1
    for a 4:1 model would mis-state what was measured.
    """


@dataclass
class BaselineSpec:
    """Analytically solved Llama-style baseline aligned on Body Params and FLOPs/token."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_mult: float
    body_params: int
    flops_per_token: int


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
    """Return ``proxy_scale`` with a ratio-preserving ``n_kv_heads``.

    The returned object is a copy; the caller's blueprint is never mutated.
    """
    gc = blueprint.global_config
    ps = gc.proxy_scale.model_copy(deep=True)
    ps.n_heads, ps.n_kv_heads = proxy_gqa_heads(gc.n_heads, gc.n_kv_heads, ps.n_heads)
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


def solve_analytical_baseline(
    target_active_body_params: int,
    target_flops_per_token: int,
    proxy_blueprint: ArchBlueprint,
) -> BaselineSpec:
    """Analytically solve (d_model, n_layers) for a fair Llama baseline within aspect ratio band."""
    ps = proxy_blueprint.global_config.proxy_scale
    vocab_size = ps.vocab_size
    ffn_mult = 2.6667
    seq_len = proxy_blueprint.global_config.max_seq_len

    best_spec: BaselineSpec | None = None
    best_err = float("inf")

    # Search candidate d_model aligned to 64 (standard head_dim)
    for d in range(128, 1025, 64):
        n_heads = max(1, d // 64)
        n_kv_heads = max(1, n_heads // 2)
        per_layer = _llama_layer_body_params(d, n_heads, n_kv_heads, ffn_mult)
        n_layers = max(1, round(target_active_body_params / per_layer))
        body_params = n_layers * per_layer + d  # + final RMSNorm
        flops = 2 * body_params + n_layers * (4 * d * seq_len)

        p_err = abs(body_params - target_active_body_params) / max(1, target_active_body_params)
        f_err = abs(flops - target_flops_per_token) / max(1, target_flops_per_token)
        err = p_err + 0.5 * f_err
        if err < best_err:
            best_err = err
            best_spec = BaselineSpec(
                vocab_size=vocab_size,
                d_model=d,
                n_layers=n_layers,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                ffn_mult=ffn_mult,
                body_params=body_params,
                flops_per_token=flops,
            )

    assert best_spec is not None
    return best_spec
