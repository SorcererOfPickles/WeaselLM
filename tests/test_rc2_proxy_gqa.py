"""RC2: the Wind-Tunnel proxy preserves the original GQA grouping.

The Phase B fidelity report exposed a gap: every model's proxy used
``ProxyScaleConfig(n_heads=4, n_kv_heads=2)``, so the default llama (16 query /
4 KV heads, 4:1) was measured as 4:2 = 2:1.  These tests pin the fix:

* the ratio is preserved exactly (proportional KV heads, minimum 1);
* an impossible ratio is refused with ``ProxyGQARatioError`` rather than silently
  regrouping the heads;
* the user's blueprint is not mutated (``architecture.json`` records the derived
  value only because ``export_blueprint`` writes a normalized copy).
"""

from __future__ import annotations

import pytest

from weasellm.compiler.proxy_scale import (
    PROXY_VOCABULARY_NOTE,
    ProxyGQARatioError,
    build_proxy_blueprint,
    gqa_ratio,
    normalize_proxy_scale,
    proxy_gqa_heads,
)
from weasellm.presets import build_llama_preset, build_photon_preset
from weasellm.ui.state import build_proxy_fidelity_report


def test_gqa_ratio_is_reduced() -> None:
    assert gqa_ratio(16, 4) == (4, 1)
    assert gqa_ratio(8, 2) == (4, 1)
    assert gqa_ratio(4, 2) == (2, 1)
    assert gqa_ratio(1, 1) == (1, 1)


def test_proxy_heads_preserve_the_ratio() -> None:
    assert proxy_gqa_heads(16, 4, 4) == (4, 1)
    assert proxy_gqa_heads(8, 2, 4) == (4, 1)
    assert proxy_gqa_heads(4, 2, 4) == (4, 2)
    assert proxy_gqa_heads(32, 8, 4) == (4, 1)
    # 12 proxy heads are a multiple of the 4:1 ratio's query term.
    assert proxy_gqa_heads(16, 4, 12) == (12, 3)
    # A 2:1 ratio with 4 proxy heads needs two KV heads, never one.
    assert proxy_gqa_heads(6, 3, 4) == (4, 2)


def test_impossible_ratio_is_refused_not_silently_changed() -> None:
    # 6:2 is 3:1; four query heads cannot express a 3:1 grouping with integer KV heads.
    with pytest.raises(ProxyGQARatioError) as excinfo:
        proxy_gqa_heads(6, 2, 4)
    message = str(excinfo.value)
    assert "3:1" in message and "4" in message
    assert "Refusing" in message


def test_default_llama_and_photon_proxies_report_gqa_preserved() -> None:
    for builder in (build_llama_preset, build_photon_preset):
        report = build_proxy_fidelity_report(builder())
        gqa = next(row for row in report["rows"] if row["key"] == "gqa")
        assert gqa["status"] == "PRESERVED", gqa
        assert gqa["before"] == "4:1" and gqa["after"] == "4:1"
        assert not any("GQA" in notice for notice in report["notices"])


def test_proxy_blueprint_keeps_original_blueprint_unchanged() -> None:
    bp = build_llama_preset()
    assert bp.global_config.proxy_scale.n_kv_heads == 2  # untouched user value
    proxy = build_proxy_blueprint(bp)
    assert proxy.global_config.n_heads == 4
    assert proxy.global_config.n_kv_heads == 1
    assert proxy.global_config.proxy_scale.n_kv_heads == 1  # derived, recorded
    assert bp.global_config.proxy_scale.n_kv_heads == 2

    normalized = normalize_proxy_scale(bp)
    assert normalized.global_config.proxy_scale.n_kv_heads == 1
    assert normalized.global_config.proxy_scale.n_heads == 4
    # The original object is still intact.
    assert bp.global_config.proxy_scale.n_kv_heads == 2


def test_vocabulary_scaling_is_documented() -> None:
    assert "downscaled" in PROXY_VOCABULARY_NOTE
    assert "parameter budget" in PROXY_VOCABULARY_NOTE
