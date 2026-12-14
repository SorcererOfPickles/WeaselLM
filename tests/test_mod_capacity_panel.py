"""GUI surfaces for the per-layer MoD capacity report (ledger + results panel).

Kept in its own module so the DearPyGui import can be skipped on a machine without a GL
context; the non-GUI ledger / Wind-Tunnel checks live in
``tests/test_mod_capacity_reporting.py``.
"""

from __future__ import annotations

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui")

from weasellm.compiler.resolve import resolve_blueprint  # noqa: E402
from weasellm.presets.llama import build_llama_preset  # noqa: E402
from weasellm.ui.app import build_ui  # noqa: E402
from weasellm.ui.i18n import set_lang  # noqa: E402
from weasellm.ui.state import AppState  # noqa: E402


def _ffn_mod_blueprint():
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    gc.n_layers = 4
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 4
            node.params["scalable"] = False
            node.params["mod_capacity"] = 0.5
            node.params["mod_scope"] = "ffn_only"
    return resolve_blueprint(bp).blueprint


def _walk(root):
    yield root
    for kids in (dpg.get_item_children(root) or {}).values():
        for kid in kids or []:
            yield from _walk(kid)


def _texts(root) -> list[str]:
    out = []
    for item in _walk(root):
        try:
            value = dpg.get_value(item)
        except Exception:  # noqa: BLE001 - non-value items
            continue
        if isinstance(value, str):
            out.append(value)
    return out


@pytest.fixture()
def ui():
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


def test_ledger_panel_shows_per_layer_rates_and_caveat(ui) -> None:
    state, tags = ui
    set_lang("en")
    try:
        state.blueprint = _ffn_mod_blueprint()
        state.recompute()
        state.mod_layer_rates = [0.03125, 0.5, 0.75, 0.984375]
        state.mod_layer_details = [
            {"name": f"layers[{i}].ffn", "target_capacity": 0.5, "actual_rate": rate}
            for i, rate in enumerate(state.mod_layer_rates)
        ]
        state.mod_actual_rate = sum(state.mod_layer_rates) / 4
        tags["refresh_all"]()
        joined = "\n".join(_texts("ledger_container"))
    finally:
        set_lang("zh")
    assert "MoD per-layer activation" in joined
    for rate in state.mod_layer_rates:
        assert f"{rate:.2%}" in joined or f"{rate:.4%}" in joined
    assert "target capacity is NOT the compute ratio" in joined
    assert "3.125%-98.4375%" in joined
    assert "DEPTH physical=4 block(s) | execution=4 stage(s)" in joined


def test_results_panel_shows_per_layer_rates(ui) -> None:
    state, tags = ui
    state.wt_result = {
        "event": "summary",
        "compare_mode": "body",
        "equal_tokens": True,
        "vocab_size": 256,
        "models": [
            {"model": "Proxy", "val_loss": 1.0, "val_ppl": 2.7, "tokens_per_sec": 100,
             "effective_tokens": 512, "body_params": 1000, "flops_per_token": 1000},
            {"model": "LlamaBaseline", "val_loss": 1.1, "val_ppl": 3.0, "flops_per_token": 900},
        ],
        "mod": {
            "routing_mode": "causal_threshold",
            "per_layer": [
                {"name": "layers[0].ffn", "target_capacity": 0.5, "actual_rate": 0.03125,
                 "actual_flops_per_token": 312},
                {"name": "layers[1].ffn", "target_capacity": 0.5, "actual_rate": 0.984375,
                 "actual_flops_per_token": 9843},
            ],
            "mean_actual_rate": 0.5078125,
            "target_to_actual_ratio": 1.0156,
            "caveat": "target capacity is a schedule knob, not the compute ratio",
        },
    }
    tags["refresh_all"]()
    joined = "\n".join(_texts("wt_results_group"))
    assert "MoD PER-LAYER ACTIVATION" in joined
    assert "layers[0].ffn" in joined and "3.1250%" in joined
    assert "layers[1].ffn" in joined and "98.4375%" in joined
    assert "schedule knob" in joined
