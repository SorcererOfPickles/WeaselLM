"""Number formatting rules (M below 0.5B, B at/above 0.5B)."""

from weasellm.formatting import format_params


def test_format_params_thresholds() -> None:
    assert format_params(208_978_944) == "209.0 M"
    assert format_params(499_000_000) == "499.0 M"
    assert format_params(500_000_000) == "0.50 B"
    assert format_params(1_148_748_800) == "1.15 B"
    assert format_params(7_000_000_000) == "7.00 B"
