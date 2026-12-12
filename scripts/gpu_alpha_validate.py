"""Ready-to-run CUDA validation script for all 4 Alpha presets."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import torch

from weasellm.main import export_blueprint
from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_photon_mod_loop_preset,
    build_selectively_tied_preset,
)

ALPHA_PRESETS = {
    "llama": build_llama_preset,
    "looped": build_looped_preset,
    "selectively_tied": build_selectively_tied_preset,
    "photon_mod_loop": build_photon_mod_loop_preset,
}


def _load_model(export_dir: Path, name: str) -> torch.nn.Module:
    mod_name = f"alpha_model_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, export_dir / "full_model" / "model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.WeaselLMModel()


def validate_preset(name: str, builder, device: torch.device, batch_size: int = 4, seq_len: int = 256, steps: int = 5) -> None:
    bp = builder()
    bp.global_config.max_seq_len = max(bp.global_config.max_seq_len, seq_len)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / name
        export_blueprint(bp, out_dir)
        model = _load_model(out_dir, name).to(device=device, dtype=torch.bfloat16)

    x = torch.randint(0, bp.global_config.vocab_size, (batch_size, seq_len), device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Warmup
    for _ in range(2):
        logits = model(x)
        loss = logits.float().mean()
        loss.backward()
        model.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        logits = model(x)
        loss = logits.float().mean()
        loss.backward()
        model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0

    tok_per_s = (batch_size * seq_len * steps) / max(dt, 1e-9)
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    # torch.compile check
    compiled_ok = False
    try:
        compiled = torch.compile(model)
        c_logits = compiled(x)
        c_logits.float().mean().backward()
        model.zero_grad(set_to_none=True)
        compiled_ok = True
    except Exception as exc:
        print(f"[{name}] torch.compile warning: {exc}")

    print(
        f"[{name}] tok/s={tok_per_s:,.1f} | peak_vram={peak_mb:.1f} MB | torch.compile={compiled_ok}"
    )


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available; running on CPU (VRAM will be 0.0 MB).")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(device)}")

    for name, builder in ALPHA_PRESETS.items():
        validate_preset(name, builder, device)


if __name__ == "__main__":
    main()
