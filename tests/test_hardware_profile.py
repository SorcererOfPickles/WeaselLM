"""Tests for hardware profile detection, config.json metadata, and consumer GPU presets."""

from __future__ import annotations

import json

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.hardware import PROFILE_SPECS, detect_hardware_profile, resolve_profile
from weasellm.presets import build_llama_preset


def test_hardware_profiles_cover_consumer_and_volta() -> None:
    for pid in ("sm120_blackwell", "sm89_ada", "sm80_ampere", "sm75_turing", "sm70_volta", "mps_apple", "cpu"):
        assert pid in PROFILE_SPECS
    assert resolve_profile("sm70_volta").dtype == "fp16"
    assert resolve_profile("sm70_volta").use_enable_gqa is False
    assert resolve_profile("sm89_ada").dtype == "bf16"
    pid, _ = detect_hardware_profile()
    assert pid in PROFILE_SPECS


def test_codegen_config_includes_resolved_profile() -> None:
    bp = build_llama_preset()
    bp.global_config.target_profile = "sm70_volta"
    res = resolve_blueprint(bp).blueprint
    art = generate_pytorch(res, analyze_dag(res))
    cfg = json.loads(art.config_json)
    assert cfg["resolved_profile"] == "sm70_volta"
    assert cfg["recommended_dtype"] == "fp16"
    assert cfg["use_enable_gqa"] is False
