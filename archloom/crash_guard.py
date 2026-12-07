"""Three-layer global crash guard, native Windows alert, and subprocess cleanup."""

from __future__ import annotations

import atexit
import ctypes
import faulthandler
import logging
import sys
import threading
import traceback
from typing import Any

from archloom.paths import get_logs_dir

_ACTIVE_PROCS: list[Any] = []
_NATIVE_LOG_FH = None


def register_worker_process(proc: Any) -> None:
    _ACTIVE_PROCS.append(proc)


def cleanup_worker_processes() -> None:
    for proc in list(_ACTIVE_PROCS):
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    _ACTIVE_PROCS.clear()


def _show_native_error_box(msg: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, msg, "WeaselLM Error", 0x10)
        except Exception:
            pass


def install_crash_guard(logger: logging.Logger) -> None:
    global _NATIVE_LOG_FH
    native_log = get_logs_dir() / "crash_native.log"
    try:
        _NATIVE_LOG_FH = native_log.open("a", encoding="utf-8")
        faulthandler.enable(file=_NATIVE_LOG_FH)
    except Exception:
        pass

    atexit.register(cleanup_worker_processes)

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.error("[UI] Uncaught exception:\n%s", tb_str)
        _show_native_error_box(
            "程序遇到意外错误，日志已保存至 ~/.archloom/logs/archloom.log\n"
            "请在 Help 菜单导出诊断包提交 Issue。"
        )
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    def _threading_excepthook(args) -> None:
        _excepthook(args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook = _excepthook
    threading.excepthook = _threading_excepthook
