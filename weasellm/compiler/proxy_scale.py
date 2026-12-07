"""Proxy scaling and closed-form analytical Llama baseline solver."""

from __future__ import annotations

import math
from dataclasses import dataclass

from weasellm.compiler.resolve import resolve_blueprint
from weasellm.schema import ArchBlueprint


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


def build_proxy_blueprint(blueprint: ArchBlueprint) -> ArchBlueprint:
    """Downscale a full blueprint into a wind-tunnel proxy blueprint."""
    return resolve_blueprint(blueprint, proxy=True).blueprint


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
