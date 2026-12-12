"""Hardware profile definitions and torch-free GPU detection (via nvidia-smi)."""

from __future__ import annotations

import functools
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class ProfileSpec:
    id: str
    label_zh: str
    label_en: str
    dtype: str  # "bf16" | "fp16" | "fp32"
    use_enable_gqa: bool
    note_zh: str
    note_en: str


PROFILE_SPECS: dict[str, ProfileSpec] = {
    "sm120_blackwell": ProfileSpec(
        id="sm120_blackwell",
        label_zh="RTX 50 系 / Blackwell (sm_120)",
        label_en="RTX 50xx / Blackwell (sm_120)",
        dtype="bf16",
        use_enable_gqa=True,
        note_zh="支持 bf16 / fp8 与原生 Flash/GQA",
        note_en="Supports bf16/fp8 and native Flash/GQA",
    ),
    "sm89_ada": ProfileSpec(
        id="sm89_ada",
        label_zh="RTX 40 系 / Ada (sm_89)",
        label_en="RTX 40xx / Ada (sm_89)",
        dtype="bf16",
        use_enable_gqa=True,
        note_zh="支持 bf16 与原生 Flash/GQA",
        note_en="Supports bf16 and native Flash/GQA",
    ),
    "sm80_ampere": ProfileSpec(
        id="sm80_ampere",
        label_zh="RTX 30 系 / A100 (sm_80/86)",
        label_en="RTX 30xx / A100 (sm_80/86)",
        dtype="bf16",
        use_enable_gqa=True,
        note_zh="支持 bf16 与原生 Flash/GQA",
        note_en="Supports bf16 and native Flash/GQA",
    ),
    "sm75_turing": ProfileSpec(
        id="sm75_turing",
        label_zh="RTX 20 系 / T4 (sm_75)",
        label_en="RTX 20xx / T4 (sm_75)",
        dtype="fp16",
        use_enable_gqa=False,
        note_zh="使用 fp16 + repeat_interleave 兼容路径",
        note_en="Uses fp16 + repeat_interleave",
    ),
    "sm70_volta": ProfileSpec(
        id="sm70_volta",
        label_zh="V100 / Volta (sm_70)",
        label_en="V100 / Volta (sm_70)",
        dtype="fp16",
        use_enable_gqa=False,
        note_zh="强制 fp16 + GradScaler，禁用 enable_gqa 防退回 MATH",
        note_en="Forces fp16 + GradScaler and repeat_interleave",
    ),
    "mps_apple": ProfileSpec(
        id="mps_apple",
        label_zh="Apple Silicon (MPS)",
        label_en="Apple Silicon (MPS)",
        dtype="fp16",
        use_enable_gqa=False,
        note_zh="Apple 统一内存 fp16",
        note_en="Apple Silicon fp16",
    ),
    "cpu": ProfileSpec(
        id="cpu",
        label_zh="纯 CPU 模式",
        label_en="CPU Only",
        dtype="fp32",
        use_enable_gqa=False,
        note_zh="纯 CPU fp32",
        note_en="CPU fp32",
    ),
}

_ORDERED_CUDA_CAPS = [
    (7.0, "sm70_volta"),
    (7.5, "sm75_turing"),
    (8.0, "sm80_ampere"),
    (8.9, "sm89_ada"),
    (12.0, "sm120_blackwell"),
]


@functools.lru_cache(maxsize=1)
def detect_hardware_profile() -> tuple[str, str]:
    """Detect GPU compute capability without importing torch; returns (profile_id, summary)."""
    if sys.platform == "darwin":
        return "mps_apple", "Apple Silicon (MPS)"
    try:
        run_kwargs: dict = {
            "capture_output": True,
            "text": True,
            "timeout": 3,
        }
        if sys.platform == "win32":
            run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            **run_kwargs,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            caps: list[float] = []
            names: list[str] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    names.append(parts[0])
                    try:
                        caps.append(float(parts[1]))
                    except ValueError:
                        pass
            if caps:
                # Lowest common denominator across all detected GPUs (e.g. 4070 + V100 -> sm_70)
                min_cap = min(caps)
                chosen = "sm70_volta"
                for thr, pid in _ORDERED_CUDA_CAPS:
                    if min_cap >= thr:
                        chosen = pid
                return chosen, " + ".join(names)
    except Exception:
        pass
    return "cpu", "CPU"


def resolve_profile(profile: str) -> ProfileSpec:
    if profile == "auto":
        pid, _ = detect_hardware_profile()
        return PROFILE_SPECS[pid]
    return PROFILE_SPECS.get(profile, PROFILE_SPECS["cpu"])
