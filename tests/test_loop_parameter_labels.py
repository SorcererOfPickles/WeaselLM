"""Pure Loop-controller labels and Loop-owned Weight Sharing switches.

The Loop Inspector shows loop-control params only (``times`` = **执行遍数 / Execution
passes**, no subgraph/body_layers selector).  Weight Sharing is a separate section whose
checkboxes read/write the Loop node's own ``share_attention`` / ``share_ffn`` /
``share_norm`` params (default ON); they never touch the body nodes' ``weight_binding``
(the Repeat layers stay independent).  The ledger depth line spells out
``execution=N passes`` for a Loop model.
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


def _looped_state(times: int = 8, body_layers: int | None = None):
    state = AppState()
    state.load_preset("looped")
    gc = state.blueprint.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    gc.n_layers = body_layers or 16
    loop = next(n for n in state.blueprint.graph.nodes if n.type == "Loop")
    loop.params["times"] = times
    repeat = next(n for n in state.blueprint.graph.nodes if n.type == "Repeat")
    repeat.params["times"] = body_layers if body_layers is not None else "$n_layers"
    repeat.params["scalable"] = False
    state.recompute()
    return state, loop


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


def test_real_inspector_labels_loop_body_and_sharing_controls_bilingual(dpg_context) -> None:
    state, repeat = _looped_state(times=4, body_layers=16)
    _render_inspector(state, repeat.id)
    widgets = _widgets()

    # Pure controller params only: execution passes, no subgraph/body_layers/mode
    # selector (the loop body is graph wiring, not a Loop-owned subgraph).
    assert repeat.type == "Loop"
    assert "mode" not in widgets
    assert "body_layers" not in widgets
    assert "subgraph" not in widgets
    assert widgets["times"][1]["label"] == "执行遍数 / Execution passes"
    # The Repeat body still owns its subgraph and layer count.
    body_repeat = next(n for n in state.blueprint.graph.nodes if n.type == "Repeat")
    assert body_repeat.params["subgraph"] == "llama_block"
    assert body_repeat.params["times"] == 16

    # Per-component Weight Sharing controls (not a whole-loop boolean).
    expected_labels = {
        "attention": "Attention / 注意力",
        "ffn": "FFN / 前馈",
        "norm": "Norm / 归一化",
    }
    for key in ("attention", "ffn", "norm"):
        assert f"loop_share_{key}" in widgets
        widget_id, cfg = widgets[f"loop_share_{key}"]
        assert cfg.get("label") == expected_labels[key]
        assert cfg.get("user_data") == f"loop_share_{key}"
        assert dpg.get_value(widget_id) is True, f"Looped preset shares {key} across passes"

    texts = "\n".join(_texts(HOST))
    assert "循环体" in texts
    assert "独立" in texts
    assert "权重共享（跨循环遍复用）" in texts
    assert "share_attention" in texts and "share_ffn" in texts and "share_norm" in texts
    assert "weight_binding" in texts
    # The body Repeat is binding-free: layers are independent.
    sg0 = state.blueprint.subgraphs["llama_block"]
    for sn in sg0.nodes:
        assert "weight_binding" not in sn.params, sn.id

    # Toggling Attention off writes the Loop node's own share_attention=False; the
    # body nodes' weight_binding is never touched, and FFN / Norm stay True.
    assert "share_attention" not in widgets  # rendered only by the Weight Sharing section
    attention_widget, attention_cfg = widgets["loop_share_attention"]
    callback = attention_cfg.get("callback")
    assert callback is not None
    callback(attention_widget, False, "loop_share_attention")
    assert repeat.params["share_attention"] is False
    assert repeat.params["share_ffn"] is True
    assert repeat.params["share_norm"] is True
    sg = state.blueprint.subgraphs["llama_block"]
    for sn in sg.nodes:
        assert "weight_binding" not in sn.params, sn.id
    # Re-render the Inspector (the app does this on state change): the toggled
    # Attention checkbox is now unchecked while FFN / Norm remain checked.
    _render_inspector(state, repeat.id)
    widgets = _widgets()
    assert dpg.get_value(widgets["loop_share_attention"][0]) is False
    assert dpg.get_value(widgets["loop_share_ffn"][0]) is True
    assert dpg.get_value(widgets["loop_share_norm"][0]) is True
    # The analysis sees the hybrid switch and the model takes per-pass Attention copies.
    region = state.dag_full.loop_regions["loop"]
    assert region.share_attention is False
    assert region.share_ffn is True
    assert region.share_norm is True
    assert region.hybrid is True


def test_inspector_callbacks_stay_within_dearpygui_three_arg_limit(dpg_context) -> None:
    """DearPyGui fills every callback parameter beyond the third with ``None``.

    It passes ``(sender, app_data, user_data)`` and then ``None`` for each extra
    parameter.  A closure captured through a 4th default parameter therefore
    arrives as ``None`` on a real click -- the Loop Weight Sharing checkbox used to
    raise ``TypeError: 'NoneType' object is not callable`` that way.  Every
    Inspector callback must keep the DearPyGui arity at three or fewer.
    """

    import inspect

    state, repeat = _looped_state(times=4, body_layers=16)
    _render_inspector(state, repeat.id)
    widgets = _widgets()
    assert "loop_share_attention" in widgets
    for key, (_item, cfg) in widgets.items():
        callback = cfg.get("callback")
        if callback is None:
            continue
        params = len(inspect.signature(callback).parameters)
        assert params <= 3, (
            f"Inspector widget {key!r} callback declares {params} parameters; "
            "DearPyGui would pass None for parameters 4+"
        )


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
                # Explicit single-block body: Repeat(1 layer) reused for 8 passes.
                node.params["times"] = 1
                node.params["scalable"] = False
            elif node.type == "Loop":
                node.params["times"] = 8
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
