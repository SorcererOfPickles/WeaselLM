"""The ``selectively_tied`` preset shares FFN weights across layers; it is not a loop.

Its layers are independent (a static ``Repeat`` stack) and only the SwiGLU/FFN
weights are shared across layers (``weight_binding.mode=repeat_shared``); nothing is
executed repeatedly.  The GUI wording must say "not a loop" without changing the stored
preset key/name used by the CLI and project files.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from weasellm.compiler.weight_binding import resolve_weight_bindings
from weasellm.presets.selectively_tied import build_selectively_tied_preset
from weasellm.ui import i18n

REPO_ROOT = Path(__file__).resolve().parents[1]


def _label(code: str) -> str:
    previous = i18n.get_lang()
    i18n.set_lang(code)
    try:
        return i18n.t("preset.selectively_tied")
    finally:
        i18n.set_lang(previous)


def test_preset_menu_label_says_not_a_loop() -> None:
    zh = _label("zh")
    en = _label("en")
    assert "Selectively Tied" in zh and "选择性权重共享" in zh and "非循环" in zh
    assert "Selectively Tied" in en and "FFN shared" in en and "not a loop" in en.lower()
    assert "selective loop" not in en.lower()
    assert "循环" not in zh.replace("非循环", "")


def test_preset_meta_says_not_a_loop_and_structure_is_unchanged() -> None:
    bp = build_selectively_tied_preset()
    # The stored preset name is intentionally unchanged.
    assert bp.meta.name == "Selectively Tied"
    description = bp.meta.description.lower()
    assert "not a loop" in description
    assert "expanded stack" in description
    assert "repeat_shared" in description

    repeats = [n for n in bp.graph.nodes if n.type == "Repeat"]
    assert len(repeats) == 1
    assert repeats[0].params["times"] == 4
    assert "mode" not in repeats[0].params
    assert "share_weights" not in repeats[0].params
    assert not any(n.type == "Loop" for n in bp.graph.nodes)
    plan = resolve_weight_bindings(bp)
    assert plan.get("llama_block", "ffn").mode == "repeat_shared"
    assert plan.get("llama_block", "attn").mode == "unique"


def test_cli_still_builds_the_selectively_tied_preset(tmp_path: Path) -> None:
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "weasellm.main", "build", "selectively_tied", "--out", str(out)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (out / "full_model" / "model.py").is_file()
