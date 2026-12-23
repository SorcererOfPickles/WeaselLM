"""Resource-telemetry LOOP and TIE are separate indicators.

* LOOP reports only genuine repeated execution (a Loop controller with >1 pass).
* TIE reports weight sharing/tying: for a Loop, the Loop-owned share_attention /
  share_ffn / share_norm switches; for non-loop Repeats, the real body bindings.
"""

from __future__ import annotations

import pytest

from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_photon_mod_loop_preset,
    build_selectively_tied_preset,
)
from weasellm.ui import ledger
from weasellm.ui.state import AppState


@pytest.mark.parametrize("builder", [build_selectively_tied_preset, build_photon_mod_loop_preset])
def test_weight_shared_layers_are_selective_tie_not_a_loop(builder) -> None:
    bp = builder()
    assert ledger.loop_chip_status(bp) == ("LOOP: N/A", False)
    assert ledger.tie_chip_status(bp) == ("TIE: SELECTIVE", True)


def test_looped_preset_reports_real_loop_and_full_tie() -> None:
    bp = build_looped_preset()
    loop_label, loop_active = ledger.loop_chip_status(bp)
    assert loop_active is True
    # The Looped preset executes its 16 distinct layers for 2 passes.
    assert loop_label == "LOOP: FULL ×2"
    assert "SELECTIVE" not in loop_label
    assert ledger.tie_chip_status(bp) == ("TIE: FULL-TIED", True)


def test_tied_repeat_with_one_pass_is_not_a_loop() -> None:
    bp = build_looped_preset()
    for node in bp.graph.nodes:
        if node.type == "Loop":
            node.params["times"] = 1
    assert ledger.loop_chip_status(bp) == ("LOOP: N/A", False)
    assert ledger.tie_chip_status(bp) == ("TIE: FULL-TIED", True)


def test_looped_tie_chip_follows_loop_sharing_switches() -> None:
    bp = build_looped_preset()
    loop = next(n for n in bp.graph.nodes if n.type == "Loop")
    # Default: all three Loop-owned switches ON -> fully tied across passes.
    assert ledger.tie_chip_status(bp) == ("TIE: FULL-TIED", True)
    # Turning FFN off -> selective sharing (Attention/Norm still shared).
    loop.params["share_ffn"] = False
    assert ledger.tie_chip_status(bp) == ("TIE: SELECTIVE", True)
    # All groups off and no non-group sharing -> nothing tied.
    loop.params["share_attention"] = False
    loop.params["share_norm"] = False
    assert ledger.tie_chip_status(bp) == ("TIE: N/A", False)
    # The Repeat body stays independent and carries no weight_binding.
    for sn in bp.subgraphs["llama_block"].nodes:
        assert "weight_binding" not in sn.params, sn.id


def test_llama_reports_both_indicators_na() -> None:
    bp = build_llama_preset()
    assert ledger.loop_chip_status(bp) == ("LOOP: N/A", False)
    assert ledger.tie_chip_status(bp) == ("TIE: N/A", False)


def test_chip_rects_fit_the_drawlist_without_overlap() -> None:
    rects = ledger.telemetry_chip_rects()
    assert [str(r["key"]) for r in rects] == [
        "mod_target",
        "actual",
        "loop",
        "tie",
        "reserved_1",
        "reserved_2",
    ]
    for rect in rects:
        assert 0 <= rect["x0"] < rect["x1"] <= ledger.TELEMETRY_DRAWLIST_WIDTH
        assert 0 <= rect["y0"] < rect["y1"] <= ledger.TELEMETRY_DRAWLIST_HEIGHT
        if rect["text_size"] is None:
            assert rect["text_x"] is None and rect["text_y"] is None
        else:
            assert rect["x0"] < rect["text_x"] < rect["x1"]
            assert rect["y0"] <= rect["text_y"] < rect["y1"]
    # 3 columns x 2 rows: row 1 = mod/actual/loop, row 2 = tie/empty/empty.
    row1, row2 = rects[:3], rects[3:]
    assert {r["y0"] for r in row1} == {ledger.TELEMETRY_CHIP_ROWS[0][0]}
    assert {r["y0"] for r in row2} == {ledger.TELEMETRY_CHIP_ROWS[1][0]}
    assert row1[0]["y1"] < row2[0]["y0"]
    for rect in rects:
        for other in rects:
            if rect is other:
                continue
            overlap_x = min(rect["x1"], other["x1"]) - max(rect["x0"], other["x0"])
            overlap_y = min(rect["y1"], other["y1"]) - max(rect["y0"], other["y0"])
            assert not (overlap_x > 0 and overlap_y > 0), f"{rect['key']} overlaps {other['key']}"
    # The graph-validation line sits below row 2 and still inside the drawlist.
    assert row2[0]["y1"] < 151 < ledger.TELEMETRY_DRAWLIST_HEIGHT


def _render_chips(monkeypatch, preset: str):
    rects: list[tuple[tuple, tuple, dict]] = []
    texts: list[tuple[tuple, str, dict]] = []
    monkeypatch.setattr(ledger.dpg, "add_drawlist", lambda *a, **k: 1)
    monkeypatch.setattr(ledger.dpg, "draw_line", lambda *a, **k: None)
    monkeypatch.setattr(
        ledger.dpg,
        "draw_rectangle",
        lambda p1, p2, **kw: rects.append((tuple(p1), tuple(p2), kw)),
    )
    monkeypatch.setattr(
        ledger.dpg,
        "draw_text",
        lambda pos, text, **kw: texts.append((tuple(pos), text, kw)),
    )
    state = AppState()
    state.load_preset(preset)
    ledger._render_amber_telemetry("ledger_container", state, show_header=False)
    return rects, texts


def _chip_data(rects, texts):
    cells = ledger.telemetry_chip_rects()
    cell_xy = {(c["x0"], c["y0"], c["x1"], c["y1"]) for c in cells}
    chip_rects = [
        (p1, p2, kw)
        for p1, p2, kw in rects
        if (p1[0], p1[1], p2[0], p2[1]) in cell_xy
    ]
    label_positions = {
        (c["text_x"], c["text_y"])
        for c in cells
        if c["text_size"] is not None
    }
    row_texts = [
        (pos, text, kw)
        for pos, text, kw in texts
        if pos in label_positions
    ]
    assert len(chip_rects) == 6
    assert len(row_texts) == 4, "reserved cells must not carry text"
    row_texts.sort(key=lambda item: (item[0][1], item[0][0]))
    return chip_rects, row_texts


def test_rendered_chips_show_split_loop_and_tie(monkeypatch) -> None:
    tokens = ledger.get_tokens()
    rects, texts = _render_chips(monkeypatch, "photon_mod_loop")
    chip_rects, row_texts = _chip_data(rects, texts)
    labels = [text for _pos, text, _kw in row_texts]
    assert labels == [
        "MoD TARGET 50%",
        "ACTUAL N/A",
        "LOOP: N/A",
        "TIE: SELECTIVE",
    ]
    for (pos, _text, _kw), cell in zip(row_texts, [c for c in ledger.telemetry_chip_rects() if c["text_size"] is not None]):
        assert cell["x0"] < pos[0] < cell["x1"]
    # Amber target chip, inactive middle chips, green active TIE chip.
    assert chip_rects[0][2]["color"] == tokens["accent"]
    assert chip_rects[1][2]["color"] == tokens["border_structural"]
    assert chip_rects[2][2]["color"] == tokens["border_structural"]
    assert chip_rects[3][2]["color"] == tokens["success"]
    # The two placeholders are dim outlined boxes without any text.
    for _p1, _p2, kw in chip_rects[4:]:
        assert kw["color"] == tokens["border_structural"]
        assert kw["fill"] == (14, 15, 11, 255)


def test_rendered_chips_for_looped_and_llama(monkeypatch) -> None:
    tokens = ledger.get_tokens()
    rects, texts = _render_chips(monkeypatch, "looped")
    chip_rects, row_texts = _chip_data(rects, texts)
    assert [text for _pos, text, _kw in row_texts] == [
        "MoD TARGET N/A",
        "ACTUAL N/A",
        "LOOP: FULL ×2",
        "TIE: FULL-TIED",
    ]
    assert chip_rects[2][2]["color"] == tokens["success"]
    assert chip_rects[3][2]["color"] == tokens["success"]

    rects, texts = _render_chips(monkeypatch, "llama")
    chip_rects, row_texts = _chip_data(rects, texts)
    assert [text for _pos, text, _kw in row_texts] == [
        "MoD TARGET N/A",
        "ACTUAL N/A",
        "LOOP: N/A",
        "TIE: N/A",
    ]
    for _p1, _p2, kw in chip_rects:
        assert kw["color"] == tokens["border_structural"]
