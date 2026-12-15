"""Loop settings are labelled as execution passes (执行遍数), not layer count.

The user-facing Inspector must say **执行遍数 / Execution passes** for ``Repeat.times``
(and **每遍层数 / Layers per pass** for ``inner_layers``) while the stored parameter
keys stay exactly ``times`` / ``inner_layers``.  The ledger depth line must spell out
``execution=N passes`` for a fully-tied loop model.
"""

from __future__ import annotations

import contextlib

import pytest

dpg = pytest.importorskip("dearpygui.dearpygui")

from weasellm.presets.looped import build_looped_preset  # noqa: E402
from weasellm.ui import inspector as inspector_module  # noqa: E402
from weasellm.ui.app import build_ui  # noqa: E402
from weasellm.ui.ledger import depth_summary_line  # noqa: E402
from weasellm.ui.state import AppState  # noqa: E402

HOST = "loop_label_host"


def _walk(root):
    yield root
    with contextlib.suppress(Exception):
        for kids in (dpg.get_item_children(root) or {}).values():
            for kid in kids or []:
                yield from _walk(kid)


def _widgets(parent: str = HOST) -> dict[str, tuple[int, dict]]:
    found: dict[str, tuple[int, dict]] = {}
    for item in _walk(parent):
        if item == parent:
            continue
        cfg = dpg.get_item_configuration(item)
        key = cfg.get("user_data")
        if key:
            found[str(key)] = (item, cfg)
    return found


def _texts(root: str) -> list[str]:
    out: list[str] = []
    for item in _walk(root):
        try:
            value = dpg.get_value(item)
        except Exception:  # noqa: BLE001 - non-value items
            continue
        if isinstance(value, str):
            out.append(value)
    return out


def _looped_state(times: int = 8):
    state = AppState()
    state.load_preset("looped")
    gc = state.blueprint.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    gc.n_layers = times
    repeat = next(n for n in state.blueprint.graph.nodes if n.type == "Repeat")
    repeat.params["times"] = times
    repeat.params["share_weights"] = True
    repeat.params["scalable"] = False
    state.recompute()
    return state, repeat


def _render_inspector(state: AppState, node_id: str) -> None:
    dpg.delete_item(HOST, children_only=True)
    original = inspector_module.get_selected_node_ids
    inspector_module.get_selected_node_ids = lambda: [node_id]
    try:
        inspector_module.render_inspector_panel(
            HOST, state, on_change=lambda: None, show_header=False
        )
    finally:
        inspector_module.get_selected_node_ids = original


@pytest.fixture()
def dpg_context():
    dpg.create_context()
    try:
        dpg.add_window(tag=HOST)
        yield
    finally:
        dpg.destroy_context()


def test_real_inspector_labels_times_as_execution_passes_and_keeps_key(dpg_context) -> None:
    state, repeat = _looped_state(times=8)
    _render_inspector(state, repeat.id)
    widgets = _widgets()

    # The visible label is the bilingual execution-pass wording; `user_data` (the stored
    # parameter key written by the callback) is still the raw `times`.
    assert "times" in widgets
    _, times_cfg = widgets["times"]
    label = str(times_cfg.get("label") or "")
    assert "执行" in label, label
    assert label == "执行遍数 / Execution passes", label
    assert times_cfg.get("user_data") == "times"

    # A visible bilingual hint (not only a tooltip) states the distinction from depth.
    inspector_texts = "\n".join(_texts(HOST))
    assert "不等于物理层数" in inspector_texts
    assert "NOT the physical layer count" in inspector_texts

    # Edit through the real callback: the value lands on `times`; no display-only key
    # (e.g. a Chinese label or `execution_passes`) is ever stored.
    callback = times_cfg.get("callback")
    assert callback is not None
    callback(widgets["times"][0], 6, "times")
    assert repeat.params["times"] == 6
    assert "times" in repeat.params
    assert all(not str(key).startswith("执行") for key in repeat.params)
    assert not any(
        key in repeat.params for key in ("execution_passes", "passes", "execution")
    )


def test_real_inspector_labels_other_loop_parameters_bilingual(dpg_context) -> None:
    state, repeat = _looped_state(times=4)
    _render_inspector(state, repeat.id)
    widgets = _widgets()

    assert widgets["inner_layers"][1]["label"] == "每遍层数 / Layers per pass"
    assert widgets["share_weights"][1]["label"] == "权重共享 / Share weights"
    assert widgets["inner_layers"][1]["user_data"] == "inner_layers"
    assert widgets["share_weights"][1]["user_data"] == "share_weights"

    texts = "\n".join(_texts(HOST))
    assert "share_weights=True" in texts
    assert "物理深度" in texts
    assert "physical depth" in texts


class _LedgerStub:
    physical_depth = 1
    execution_depth = 8
    total_params = 61_696
    flops_per_token = 9_211_008


def test_depth_summary_line_uses_passes_for_loop_models() -> None:
    line = depth_summary_line(_LedgerStub(), looped=True)
    assert line == (
        "DEPTH physical=1 block(s) | execution=8 passes | "
        "unique params=61,696 | execution FLOPs/token=9,211,008"
    )
    # Non-loop models keep the historical wording.
    assert "execution=8 stage(s)" in depth_summary_line(_LedgerStub(), looped=False)
    # Singular pass is grammatical.
    one = _LedgerStub()
    one.execution_depth = 1
    assert "execution=1 pass |" in depth_summary_line(one, looped=True)


def test_ledger_panel_shows_execution_passes_for_loop_model() -> None:
    dpg.create_context()
    try:
        state = AppState()
        bp = build_looped_preset()
        gc = bp.global_config
        gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
        gc.n_layers = 8
        for node in bp.graph.nodes:
            if node.type == "Repeat":
                node.params["times"] = 8
                node.params["share_weights"] = True
                node.params["scalable"] = False
        state.blueprint = bp
        state.recompute()
        tags = build_ui(state)
        tags["refresh_all"]()
        joined = "\n".join(_texts("ledger_container"))
    finally:
        with contextlib.suppress(Exception):
            dpg.destroy_context()
    assert "DEPTH physical=1 block(s) | execution=8 passes |" in joined
    assert "unique params=" in joined
    assert "execution FLOPs/token=" in joined
