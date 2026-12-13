"""Runtime capability probe: which optional compute backends exist in *this* process.

The distribution split (Lite / Full / Developer) means the editor can legitimately run in
an environment without PyTorch. Nothing in the editor may crash because of that; it must
report the capability instead.

This module is deliberately dependency-free and cheap to call (``find_spec`` only, no
import), so the UI can query it on every frame if it wants to.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from functools import lru_cache

#: Editor-side capabilities that never need PyTorch.
ALWAYS_READY = ("CAD", "static_analysis", "codegen", "project_io")


@lru_cache(maxsize=1)
def torch_spec_available() -> bool:
    """True when a ``torch`` distribution is importable in this environment.

    Uses ``find_spec`` so probing costs milliseconds and never loads 500 MB of tensors
    just to draw a panel.
    """
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def torch_import_error() -> str | None:
    """Import ``torch`` for real; return the error text instead of raising."""
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - any failure means "not usable"
        return f"{type(exc).__name__}: {exc}"
    return None


@dataclass(frozen=True)
class ComputeBackend:
    """What this installation can actually do right now."""

    torch_available: bool
    torch_version: str | None
    error: str | None

    @property
    def wind_tunnel_available(self) -> bool:
        return self.torch_available

    def status_rows(self) -> list[tuple[str, str, bool]]:
        """``(row label, status text, ok)`` for the Wind Tunnel offline panel."""
        rows: list[tuple[str, str, bool]] = [
            ("ARCHITECTURE CAD", "READY", True),
            ("STATIC ANALYSIS", "READY", True),
            ("CODE GENERATOR", "READY", True),
        ]
        if self.torch_available:
            rows.append(("PYTORCH RUNTIME", f"READY ({self.torch_version})", True))
            rows.append(("WIND TUNNEL", "READY", True))
        else:
            rows.append(("PYTORCH RUNTIME", "NOT INSTALLED", False))
            rows.append(("WIND TUNNEL", "UNAVAILABLE", False))
        return rows


@lru_cache(maxsize=1)
def detect_compute_backend() -> ComputeBackend:
    """Probe once per process (the answer cannot change without a restart).

    Deliberately does **not** import torch: building the editor must stay torch-free even
    when the Full build ships PyTorch (``tests/test_ui_smoke.py`` asserts this). The
    version string comes from distribution metadata, which is cheap and import-free.
    """
    if not torch_spec_available():
        return ComputeBackend(False, None, "torch is not installed in this environment")
    version = "?"
    try:
        from importlib.metadata import version as dist_version

        version = dist_version("torch")
    except Exception:  # noqa: BLE001 - metadata missing is not a failure
        pass
    return ComputeBackend(True, version, None)


def reset_cache() -> None:
    """Test helper: forget the cached probe result."""
    detect_compute_backend.cache_clear()
    torch_spec_available.cache_clear()
