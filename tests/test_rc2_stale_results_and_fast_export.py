"""Regressions for the two reported bugs.

A. "跑完风洞还是没数据": the panel showed STATUS: IDLE / all N/A / "not reported by this
   (older) run".  The actual stale path was a leftover ``wind_tunnel/bench_log.jsonl``:
   ``poll_wind_tunnel`` re-read it even when no run was active, and every refusal path
   left ``wt_result`` untouched (the Lite path also left the status at IDLE).  A previous
   run loaded from ``last_run.json`` must be labelled, never presented as this session's
   run.

B. "导出代码要等很久": ``_run_dry_run`` always spawned ``model.py --dry-run`` (torch
   import + a 200 M-parameter build, 300 s budget).  The default export now only writes
   the bundle and returns; verification is explicit opt-in.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import pytest

from weasellm.ui import app as ui_app
from weasellm.ui import state as state_mod
from weasellm.ui.i18n import t
from weasellm.ui.state import (
    AppState,
    WT_COMPLETED,
    WT_FAILED,
    WT_RESULT_DISK,
    WT_RESULT_SESSION,
    WT_RUNNING,
)


def _walk_texts(tag: str) -> list[str]:
    texts: list[str] = []

    def walk(node: str) -> None:
        for child in dpg.get_item_children(node, 1) or []:
            if dpg.get_item_type(child).endswith("mvText"):
                try:
                    texts.append(str(dpg.get_value(child)))
                except Exception:  # noqa: BLE001 - item rebuilt mid-walk
                    pass
            walk(child)

    walk(tag)
    return texts


class _FakeProc:
    """Stands in for the exported bench.py Popen."""

    def __init__(self, cmd, **_kwargs):
        self.cmd = list(cmd)
        self.returncode = None
        self.stdout = io.StringIO("")

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


STALE_SUMMARY = {
    "event": "summary",
    "mode": "synthetic",
    "seeds": [42],
    "vocab_size": 256,
    # No "execution" block: an older schema, which used to make the panel say
    # "AUTOCAST: not reported by this (older) run" while claiming COMPLETED.
    "models": [
        {"model": "Proxy", "val_loss": 9.99, "val_ppl": 9000.0,
         "effective_tokens": 64, "body_params": 1000},
    ],
}


def _write_stale_run(out: Path) -> Path:
    """A previous session's bundle: last_run.json *and* bench_log.jsonl, old schema."""
    wt_dir = out / "wind_tunnel"
    wt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 0,
        "status": "completed",
        **STALE_SUMMARY,
        "started_at": "2020-01-01T00:00:00+00:00",
        "finished_at": "2020-01-01T00:05:00+00:00",
    }
    last_run = wt_dir / "last_run.json"
    last_run.write_text(json.dumps(payload), encoding="utf-8")
    (wt_dir / "bench_log.jsonl").write_text(
        json.dumps(STALE_SUMMARY) + "\n", encoding="utf-8"
    )
    return last_run


FRESH_SUMMARY = {
    "event": "summary",
    "mode": "synthetic",
    "seeds": [42],
    "vocab_size": 256,
    "compare_mode": "body",
    "execution": {
        "device": "cpu", "dtype": "fp32", "autocast": False,
        "autocast_dtype": None, "grad_scaler": False,
    },
    "models": [
        {"model": "Proxy", "val_loss": 1.2345, "val_ppl": 3.44,
         "effective_tokens": 512, "body_params": 1000,
         "tokens_per_sec": 100, "peak_vram_mb": None, "elapsed_s": 0.1},
        {"model": "LlamaBaseline", "val_loss": 1.5, "val_ppl": 4.48},
    ],
}


def test_stale_last_run_is_labelled_and_a_new_run_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preset an older last_run.json + bench_log, then run: the panel must show the new run."""
    out = tmp_path / "bundle"
    _write_stale_run(out)

    dpg.create_context()
    try:
        state = AppState()
        state.load_preset("llama")
        tags = ui_app.build_ui(state)
        state.export_dir = out

        # 1) The previous run is loaded, but explicitly as a previous run.
        loaded = state.load_last_wind_tunnel_results(out)
        assert loaded is not None and loaded["models"][0]["val_loss"] == 9.99
        assert state.wt_result_origin == WT_RESULT_DISK
        tags["refresh_all"]()
        panel = " | ".join(_walk_texts("wt_results_group"))
        assert "LAST RUN (loaded from disk)" in panel
        assert "本次会话尚未运行" in panel
        assert "2020-01-01T00:05:00" in panel
        assert "STATUS: COMPLETED" not in panel  # never the current run
        assert "STATUS: LAST RUN (disk)" in panel
        assert "9.9900" in panel

        # 2) Starting a new run clears it; nothing from disk survives as "current".
        monkeypatch.setattr(state_mod.subprocess, "Popen", _FakeProc)
        state.start_wind_tunnel_subprocess(out)
        assert state.wt_status == WT_RUNNING
        assert state.wt_result is None
        assert state.wt_result_origin is None
        tags["refresh_all"]()
        panel = " | ".join(_walk_texts("wt_results_group"))
        assert "STATUS: RUNNING" in panel
        assert "LAST RUN (loaded from disk)" not in panel
        assert "older) run" not in panel

        # 3) A fresh summary (with execution) wins and renders its numbers.
        assert state.bench_proc is not None
        assert state.bench_log_path is not None
        state.bench_log_path.write_text(json.dumps(FRESH_SUMMARY) + "\n", encoding="utf-8")
        state.bench_proc.stdout = io.StringIO("mod_routing_mode=N/A mod_active_rate=N/A\n")
        state.bench_proc.returncode = 0
        assert state.poll_wind_tunnel() is True
        assert state.wt_status == WT_COMPLETED
        assert state.wt_result_origin == WT_RESULT_SESSION
        tags["refresh_all"]()
        panel = " | ".join(_walk_texts("wt_results_group"))
        assert "STATUS: COMPLETED" in panel
        assert "1.2345" in panel
        assert "AUTOCAST: off" in panel
        assert "LAST RUN (loaded from disk)" not in panel
        assert "older) run" not in panel
    finally:
        dpg.destroy_context()


def test_refusal_after_a_session_run_does_not_say_never_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk record can be this session's own run; the header must say so."""
    out = tmp_path / "bundle"
    dpg.create_context()
    try:
        state = AppState()
        state.load_preset("llama")
        tags = ui_app.build_ui(state)
        state.export_dir = out
        monkeypatch.setattr(state_mod.subprocess, "Popen", _FakeProc)
        state.start_wind_tunnel_subprocess(out)
        assert state.bench_proc is not None and state.bench_log_path is not None
        state.bench_log_path.write_text(json.dumps(FRESH_SUMMARY) + "\n", encoding="utf-8")
        state.bench_proc.stdout = io.StringIO("")
        state.bench_proc.returncode = 0
        assert state.poll_wind_tunnel() is True
        assert state.wt_status == WT_COMPLETED

        # A second start is refused before it writes anything: the panel falls back to
        # the run this session already completed, labelled as such.
        state.wt_synthetic = False
        state.wt_tokenizer = ""
        state.start_wind_tunnel_subprocess(out)
        assert state.wt_status == WT_FAILED
        assert state.wt_result_from_session is True
        tags["refresh_all"]()
        panel = " | ".join(_walk_texts("wt_results_group"))
        assert "STATUS: FAILED" in panel
        assert "LAST RUN (loaded from disk)" in panel
        assert "本次会话的上一次运行" in panel
        assert "本次会话尚未运行" not in panel
    finally:
        dpg.destroy_context()


def test_refused_start_shows_reason_and_does_not_revive_a_stale_log(tmp_path: Path) -> None:
    """A refused start sets FAILED + the reason; the old log is not re-ingested as current."""
    out = tmp_path / "bundle"
    _write_stale_run(out)

    dpg.create_context()
    try:
        state = AppState()
        state.load_preset("llama")
        tags = ui_app.build_ui(state)
        state.export_dir = out
        state.wt_synthetic = False
        state.wt_tokenizer = ""

        state.start_wind_tunnel_subprocess(out)
        assert state.wt_status == WT_FAILED
        assert state.bench_proc is None
        assert "分词器" in (state.wt_error or "")
        # No active run: the leftover bench_log.jsonl must never become wt_result.
        assert state.poll_wind_tunnel() is False
        assert state.wt_result_origin == WT_RESULT_DISK
        assert state.wt_result is not None
        assert state.wt_result["models"][0]["val_loss"] == 9.99

        tags["refresh_all"]()
        panel = " | ".join(_walk_texts("wt_results_group"))
        assert "STATUS: FAILED" in panel
        assert "FAILED:" in panel and "分词器" in panel
        assert "LAST RUN (loaded from disk)" in panel
        assert "本次会话尚未运行" in panel
    finally:
        dpg.destroy_context()


class _DryProc:
    calls: list[list[str]] = []

    def __init__(self, cmd, **_kwargs):
        type(self).calls.append(list(cmd))
        self.returncode = 0

    def communicate(self, timeout=None):
        return ("DRY-RUN OK: logits shape=(2, 16, 32000)\n", None)

    def kill(self):  # pragma: no cover - only on timeout
        self.returncode = -9


class _NoSpawn:
    def __init__(self, *_a, **_k):
        raise AssertionError("default export must not spawn a subprocess")


def test_default_export_is_fast_and_never_spawns(tmp_path, monkeypatch) -> None:
    """Default export writes the bundle and returns; --dry-run is explicit opt-in."""
    state = AppState()
    state.load_preset("llama")

    monkeypatch.setattr(state_mod.subprocess, "Popen", _NoSpawn)
    started = time.perf_counter()
    log = state.export_code_subprocess(tmp_path / "fast")
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, f"fast export took {elapsed:.2f}s"
    assert "已导出到" in log
    assert "导出完成 (" in log and " s)" in log
    assert (tmp_path / "fast" / "full_model" / "model.py").is_file()
    assert state.last_export_ok is True
    assert state.last_dry_run_ok is False

    # Opt-in: the explicit verification path really runs the child.
    _DryProc.calls = []
    monkeypatch.setattr(state_mod.subprocess, "Popen", _DryProc)
    verified = state.export_code_subprocess(tmp_path / "verified", verify=True)
    assert _DryProc.calls, "verify=True must spawn model.py --dry-run"
    assert verified.splitlines()[0].startswith("已导出到")
    assert "校验通过" in verified
    assert "DRY-RUN OK" in verified
    assert state.last_dry_run_ok is True


def test_gui_default_export_is_fast_and_the_menu_opt_in_verifies(tmp_path, monkeypatch) -> None:
    """Toolbar Export Code is fast by default; Actions -> 导出并校验 opts in."""
    dpg.create_context()
    try:
        state = AppState()
        state.load_preset("llama")
        tags = ui_app.build_ui(state)
        state.export_dir = tmp_path / "fast"

        # File -> Export Code to... uses the shared folder browser and never verifies.
        tags["export_to"]()
        dialog = tags["file_browser"]()
        assert dialog is not None and dialog.is_open and dialog.mode == "directory"
        dialog.close()

        monkeypatch.setattr(state_mod.subprocess, "Popen", _NoSpawn)
        toolbar = dpg.get_item_configuration("btn_dry_run")["callback"]
        dpg.run_callbacks([(toolbar, "btn_dry_run", None, None)])
        log = str(dpg.get_value("log_text"))
        assert "已导出到" in log and "导出完成 (" in log
        assert state.last_dry_run_ok is False

        # The explicit menu item still verifies.
        _DryProc.calls = []
        monkeypatch.setattr(state_mod.subprocess, "Popen", _DryProc)
        menu_item = None
        for child in dpg.get_item_children("menu_actions", 1) or []:
            if str(dpg.get_item_configuration(child).get("label")) == t("action.dry_run"):
                menu_item = child
                break
        assert menu_item is not None
        callback = dpg.get_item_configuration(menu_item)["callback"]
        dpg.run_callbacks([(callback, menu_item, None, None)])
        assert _DryProc.calls, "menu '导出并校验' must verify"
        assert state.last_dry_run_ok is True
        assert "校验通过" in str(dpg.get_value("log_text"))
    finally:
        dpg.destroy_context()
