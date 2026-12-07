"""Human-readable number formatting shared by the CLI and the UI."""

from __future__ import annotations

B_THRESHOLD = 500_000_000  # from 0.5B upwards we switch from M to B


def format_params(n: int | float) -> str:
    """Format a parameter count: below 0.5B in M, at/above 0.5B in B."""
    value = float(n)
    if value >= B_THRESHOLD:
        return f"{value / 1e9:.2f} B"
    return f"{value / 1e6:.1f} M"
