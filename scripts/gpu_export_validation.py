"""Final GPU validation of flat-exported WeaselLM models.

Implements the reviewer's plan end to end:

1. Environment: driver / PyTorch / CUDA versions, device indices and names, and one
   CUDA matmul per device.
2. Original entry: ``train.py`` (verbatim, copied next to the models) for
   ``Photon loop ffn mod.py`` and ``Photon loop.py`` on every GPU: 10 steps FP32,
   ``batch_size=2``, ``seq_len=257``.  A second instrumented run of the same
   ``train.py`` records per-step gradient finiteness and parameter deltas.
3. Mixed precision: 9 models x GPUs x precisions.  FP16 autocast uses
   ``GradScaler``; FP16 and BF16 autocast do not convert the weights.  20 steps
   each with a fixed batch stream; records effective (non-skipped) updates,
   non-finite gradient tensors and peak VRAM.  BF16 on a device without native
   BF16 (V100, sm_70) is recorded as ``not_run_refused`` instead of being run.
   The linear-attention overflow input (Q=K=0, V=1, length 1153, head_dim 64) is
   tested on both cards, plain FP32 and under an FP16 autocast context.
4. Combined-PHOTON resume: continuous training vs save/exit/load/resume in a new
   process (model, AdamW, FP16 GradScaler, RNG states and the next batches).
   Reports next-step loss difference and max absolute parameter difference.
   Follow-up checks: the same resume experiment for ``Photon loop ffn mod.py`` on
   both cards (FP16 autocast + GradScaler), plus BF16 autocast (no scaler) on a
   BF16-native card; and a re-run of the length-1153 linear-attention case under
   FP16 autocast on both cards.

The orchestrator spawns every run in a fresh subprocess so a crash or OOM in one
combination cannot affect the others.  Raw per-run JSON and logs are kept under
``--work-dir``; the aggregate goes to ``--out`` (a JSON file).

Usage (CUDA interpreter, without the repo ``.deps`` on ``PYTHONPATH``)::

    python scripts/gpu_export_validation.py \
        --models-dir build/gpu_validation/attached \
        --work-dir build/gpu_validation/work \
        --out build/gpu_validation/report.json

or run one combination::

    python scripts/gpu_export_validation.py --mode mixed --model "Photon loop.py" \
        --device cuda:0 --precision fp16 --out build/gpu_validation/work/mixed.json
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO_ROOT = SCRIPT.parents[1]

MODELS = [
    "Photon.py",
    "Photon loop.py",
    "Photon loop ffn mod.py",
    "ffn mod.py",
    "linear.py",
    "loop.py",
    "moe.py",
    "seletive_loop.py",
    "standard.py",
]
ENTRY_MODELS = ["Photon loop ffn mod.py", "Photon loop.py"]
RESUME_MODEL = "Photon loop.py"
PRECISIONS = ["fp32", "fp16", "bf16"]
STEP_RE = re.compile(r"^step\s+(\d+)\s+\|\s+loss=(\S+)\s*$", re.MULTILINE)
RESUME_LOSS_TOL = 1e-5
RESUME_PARAM_TOL = 1e-5
LINEAR_OVERFLOW_TOL = 1e-2
BF16_REFUSAL = (
    "not run / refused: this GPU has no native bf16 (sm_70 V100; "
    "torch.cuda.is_bf16_supported(including_emulation=False) is False). "
    "The reduced-precision path for such a device is FP16 autocast."
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _slug(name: str) -> str:
    stem = Path(name).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_") or "model"


def _f(value):
    """Return a JSON-safe finite float (or None)."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _display_cmd(cmd) -> str:
    return subprocess.list2cmdline([str(c) for c in cmd])


def _device_index(device: str) -> int:
    import torch

    text = str(device)
    if ":" in text:
        return int(text.split(":", 1)[1])
    return torch.cuda.current_device()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_export(path: Path):
    """Execute one flat exported model file by path (never ``import name``)."""
    module_name = f"_gpu_export_validation_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import exported model from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _first_error(stderr: str, stdout: str) -> str:
    """First complete error line from a failed subprocess, else its last output."""
    for stream in (stderr, stdout):
        lines = [ln.strip() for ln in (stream or "").splitlines() if ln.strip()]
        for line in lines:
            if line.startswith("Traceback") or "Error" in line or "Exception" in line:
                return line
        if lines:
            return lines[-1]
    return "no output"


# ---------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------


def environment_report() -> dict:
    import torch

    driver = None
    nvidia_smi = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode == 0:
            nvidia_smi = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if nvidia_smi:
                parts = [p.strip() for p in nvidia_smi[0].split(",")]
                if len(parts) >= 3:
                    driver = parts[2]
    except Exception as exc:  # noqa: BLE001 - report, do not hide
        nvidia_smi = [f"nvidia-smi failed: {type(exc).__name__}: {exc}"]

    report = {
        "timestamp": _now(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_file": str(torch.__file__),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": torch.cuda.device_count(),
        "driver_version": driver,
        "nvidia_smi": nvidia_smi,
        "env_CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "env_PYTHONPATH": os.environ.get("PYTHONPATH"),
        "devices": [],
    }
    if not torch.cuda.is_available():
        return report
    for index in range(torch.cuda.device_count()):
        device = f"cuda:{index}"
        props = torch.cuda.get_device_properties(index)
        capability = torch.cuda.get_device_capability(index)
        with torch.cuda.device(index):
            bf16_native = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            bf16_emulated = bool(torch.cuda.is_bf16_supported(including_emulation=True))
        # One explicit CUDA matmul per device, recorded separately.
        matmul = {}
        try:
            generator = torch.Generator(device=device).manual_seed(0)
            a = torch.randn((256, 256), generator=generator, device=device)
            b = torch.randn((256, 256), generator=generator, device=device)
            c = a @ b
            torch.cuda.synchronize(device)
            matmul = {
                "shape": [256, 256],
                "finite": bool(torch.isfinite(c).all().item()),
                "sum": _f(c.float().sum().item()),
                "status": "ok",
            }
            del a, b, c
        except Exception as exc:  # noqa: BLE001
            matmul = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        report["devices"].append(
            {
                "index": index,
                "device": device,
                "name": torch.cuda.get_device_name(index),
                "compute_capability": f"sm_{capability[0]}{capability[1]}",
                "capability": list(capability),
                "sm_count": int(props.multi_processor_count),
                "total_memory_mb": round(props.total_memory / 1024**2, 1),
                "bf16_native": bf16_native,
                "bf16_emulated": bf16_emulated,
                "matmul": matmul,
            }
        )
    return report


# ---------------------------------------------------------------------------
# Shared training helpers
# ---------------------------------------------------------------------------


def _train_batches(vocab: int, steps: int, batch_size: int, seq_len: int, seed: int):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return [
        torch.randint(0, vocab, (batch_size, seq_len), generator=generator)
        for _ in range(steps)
    ]


def _autocast_dtype(precision: str):
    import torch

    return {
        "fp32": None,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[precision]


def _train_step(model, optimizer, scaler, batch, precision: str, params: list) -> dict:
    import torch

    dtype = _autocast_dtype(precision)
    optimizer.zero_grad(set_to_none=True)
    context = (
        torch.autocast(device_type="cuda", dtype=dtype)
        if dtype is not None
        else contextlib.nullcontext()
    )
    with context:
        _, loss, _ = model.FORWARD(batch, labels=batch)
    loss_value = float(loss.detach().item())
    loss_finite = math.isfinite(loss_value)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()
    grad_tensors = 0
    nonfinite_grad_tensors = 0
    for param in params:
        if param.grad is not None:
            grad_tensors += 1
            if not bool(torch.isfinite(param.grad).all().item()):
                nonfinite_grad_tensors += 1
    if scaler is not None:
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale()
        skipped = bool(scale_after < scale_before)
        effective = not skipped
    else:
        optimizer.step()
        scale_before = scale_after = None
        skipped = False
        effective = bool(loss_finite and nonfinite_grad_tensors == 0)
    return {
        "loss": _f(loss_value),
        "loss_repr": repr(loss_value),
        "loss_finite": loss_finite,
        "grad_tensors": grad_tensors,
        "nonfinite_grad_tensors": nonfinite_grad_tensors,
        "effective_update": bool(effective),
        "skipped": skipped,
        "scale_before": _f(scale_before),
        "scale_after": _f(scale_after),
    }


# ---------------------------------------------------------------------------
# 3. Mixed-precision worker
# ---------------------------------------------------------------------------


def worker_mixed(args) -> dict:
    import torch

    device = args.device
    index = _device_index(device)
    model_path = Path(args.models_dir).resolve() / args.model
    result = {
        "kind": "matrix",
        "model": args.model,
        "device": device,
        "device_index": index,
        "precision": args.precision,
        "steps_requested": int(args.steps),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "seed": int(args.seed),
        "model_sha256": _sha256(model_path),
        "status": "fail",
    }
    started = time.perf_counter()
    try:
        torch.cuda.set_device(index)
        device_name = torch.cuda.get_device_name(index)
        result["device_name"] = device_name
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            result.update(
                status="not_run_refused",
                reason=BF16_REFUSAL,
                duration_s=round(time.perf_counter() - started, 3),
            )
            return result

        module = _load_export(model_path)
        vocab = int(module.SEMANTICS["vocab_size"])
        batches = _train_batches(vocab, args.steps, args.batch_size, args.seq_len, args.seed)

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
        model = module.WeaselLMModel().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if args.precision == "fp16"
            else None
        )
        params = list(model.parameters())
        named = list(model.named_parameters())
        initial = {name: p.detach().float().cpu().clone() for name, p in named}
        batches_dev = [x.to(device) for x in batches]
        setup_peak_bytes = int(torch.cuda.max_memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)

        loss_detail = []
        losses = []
        effective_updates = 0
        skipped_updates = 0
        steps_with_nonfinite = 0
        nonfinite_grad_total = 0
        step_seconds = []
        for step_index, batch in enumerate(batches_dev, start=1):
            t0 = time.perf_counter()
            step = _train_step(model, optimizer, scaler, batch, args.precision, params)
            step_seconds.append(round(time.perf_counter() - t0, 4))
            step["step"] = step_index
            loss_detail.append(step)
            if step["loss"] is not None:
                losses.append(step["loss"])
            effective_updates += int(step["effective_update"])
            skipped_updates += int(step["skipped"])
            if step["nonfinite_grad_tensors"] > 0 or not step["loss_finite"]:
                steps_with_nonfinite += 1
            nonfinite_grad_total += int(step["nonfinite_grad_tensors"])
            del batch
        torch.cuda.synchronize(device)
        training_peak_bytes = int(torch.cuda.max_memory_allocated(device))

        final_params_finite = all(
            bool(torch.isfinite(p).all().item()) for p in params
        )
        max_delta = 0.0
        changed_params = 0
        for name, param in named:
            delta = (param.detach().float().cpu() - initial[name]).abs().max().item()
            if delta > max_delta:
                max_delta = delta
            if delta > 0.0:
                changed_params += 1
        all_losses_finite = all(s["loss_finite"] for s in loss_detail)
        passed = bool(
            all_losses_finite
            and nonfinite_grad_total == 0
            and effective_updates == args.steps
            and final_params_finite
            and max_delta > 0.0
        )
        result.update(
            status="pass" if passed else "fail",
            autocast_dtype={"fp32": "off", "fp16": "float16", "bf16": "bfloat16"}[args.precision],
            grad_scaler=bool(scaler is not None),
            param_count=int(sum(p.numel() for p in params)),
            trainable_param_count=int(sum(p.numel() for p in params if p.requires_grad)),
            steps=[
                {
                    "step": s["step"],
                    "loss": s["loss"],
                    "loss_repr": s["loss_repr"],
                    "loss_finite": s["loss_finite"],
                    "grad_tensors": s["grad_tensors"],
                    "nonfinite_grad_tensors": s["nonfinite_grad_tensors"],
                    "effective_update": s["effective_update"],
                    "skipped": s["skipped"],
                    "scale_before": s["scale_before"],
                    "scale_after": s["scale_after"],
                }
                for s in loss_detail
            ],
            effective_updates=int(effective_updates),
            skipped_updates=int(skipped_updates),
            steps_with_nonfinite_loss_or_grads=int(steps_with_nonfinite),
            nonfinite_grad_tensors=int(nonfinite_grad_total),
            first_loss=losses[0] if losses else None,
            last_loss=losses[-1] if losses else None,
            min_loss=min(losses) if losses else None,
            max_loss=max(losses) if losses else None,
            all_losses_finite=bool(all_losses_finite),
            final_params_finite=bool(final_params_finite),
            params_changed=int(changed_params),
            max_abs_param_delta=_f(max_delta),
            peak_vram_mb=round(max(setup_peak_bytes, training_peak_bytes) / 1024**2, 2),
            setup_peak_vram_mb=round(setup_peak_bytes / 1024**2, 2),
            training_peak_vram_mb=round(training_peak_bytes / 1024**2, 2),
            duration_s=round(time.perf_counter() - started, 3),
            mean_step_s=_f(sum(step_seconds) / len(step_seconds)),
            first_error=None,
        )
    except Exception as exc:  # noqa: BLE001 - record the real hardware/software error
        result.update(
            status="fail",
            duration_s=round(time.perf_counter() - started, 3),
            first_error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    finally:
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# 2. Original-entry instrumentation (runs train.py verbatim through runpy)
# ---------------------------------------------------------------------------


def worker_entry_instrumented(args) -> dict:
    import runpy

    import torch

    train_script = Path(args.train_script).resolve()
    stats = {
        "kind": "entry_instrumented",
        "train_script": str(train_script),
        "model": args.model,
        "device": args.device,
        "steps_requested": int(args.steps),
        "exit_code": None,
        "steps": [],
        "status": "fail",
    }
    original_step = torch.optim.AdamW.step

    def patched_step(self, *a, **kw):
        params = []
        seen = set()
        for group in self.param_groups:
            for param in group["params"]:
                if id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
        before = [p.detach().clone() for p in params]
        grad_tensors = 0
        grads_finite = True
        for param in params:
            if param.grad is not None:
                grad_tensors += 1
                if not bool(torch.isfinite(param.grad).all().item()):
                    grads_finite = False
        ret = original_step(self, *a, **kw)
        max_delta = 0.0
        changed = 0
        nonfinite_after = 0
        for param, prior in zip(params, before):
            delta = (param.detach().float() - prior.float()).abs().max().item()
            if delta > max_delta:
                max_delta = delta
            if delta > 0.0:
                changed += 1
            if not bool(torch.isfinite(param).all().item()):
                nonfinite_after += 1
        stats["steps"].append(
            {
                "step": len(stats["steps"]) + 1,
                "grad_tensors": grad_tensors,
                "grads_finite": bool(grads_finite),
                "max_abs_param_delta": _f(max_delta),
                "params_changed": int(changed),
                "nonfinite_params_after": int(nonfinite_after),
            }
        )
        return ret

    torch.optim.AdamW.step = patched_step
    sys.argv = [
        str(train_script),
        "--model",
        str(Path(args.model).resolve()),
        "--config",
        str(Path(args.config).resolve()),
        "--steps",
        str(args.steps),
        "--batch-size",
        str(args.batch_size),
        "--seq-len",
        str(args.seq_len),
        "--device",
        str(args.device),
        "--runs-dir",
        str(args.runs_dir),
        "--run-id",
        str(args.run_id),
    ]
    try:
        runpy.run_path(str(train_script), run_name="__main__")
        stats["exit_code"] = 0
    except SystemExit as exc:
        code = exc.code
        stats["exit_code"] = 0 if code in (None, 0) else (code if isinstance(code, int) else 1)
        if isinstance(code, str):
            stats["first_error"] = code
    except Exception as exc:  # noqa: BLE001
        stats["exit_code"] = 1
        stats["first_error"] = f"{type(exc).__name__}: {exc}"
        stats["traceback"] = traceback.format_exc()
    finally:
        torch.optim.AdamW.step = original_step
    passed = bool(
        stats["exit_code"] == 0
        and len(stats["steps"]) == args.steps
        and all(
            s["grads_finite"] and s["max_abs_param_delta"] and s["max_abs_param_delta"] > 0
            and s["nonfinite_params_after"] == 0
            for s in stats["steps"]
        )
    )
    stats["status"] = "pass" if passed else "fail"
    return stats


# ---------------------------------------------------------------------------
# 3b. Linear-attention overflow input
# ---------------------------------------------------------------------------


def _tensor_stats(t: "torch.Tensor") -> dict:
    import torch

    return {
        "min": _f(t.float().min().item()),
        "max": _f(t.float().max().item()),
        "max_abs": _f(t.float().abs().max().item()),
        "finite": bool(torch.isfinite(t).all().item()),
    }


def worker_linear(args) -> dict:
    import torch

    device = args.device
    index = _device_index(device)
    model_path = Path(args.models_dir).resolve() / "linear.py"
    result = {
        "kind": "linear_attention",
        "device": device,
        "device_index": index,
        "model": "linear.py",
        "model_sha256": _sha256(model_path),
        "seq_len": 1153,
        "head_dim": 64,
        "status": "fail",
    }
    started = time.perf_counter()
    try:
        torch.cuda.set_device(index)
        result["device_name"] = torch.cuda.get_device_name(index)
        module = _load_export(model_path)

        # --- kernel-level: Q=K=0, V=1 -----------------------------------
        kernel = module._causal_linear_attention
        kernel_cases = []
        for case_name, tensor_dtype, autocast_fp16 in (
            ("fp32", torch.float32, False),
            ("fp32_inputs_fp16_autocast", torch.float32, True),
            ("fp16_inputs_fp16_autocast", torch.float16, True),
        ):
            try:
                q = torch.zeros((1, 1, 1153, 64), device=device, dtype=tensor_dtype, requires_grad=True)
                k = torch.zeros((1, 1, 1153, 64), device=device, dtype=tensor_dtype, requires_grad=True)
                v = torch.ones((1, 1, 1153, 64), device=device, dtype=tensor_dtype, requires_grad=True)
                context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if autocast_fp16
                    else contextlib.nullcontext()
                )
                with context:
                    out = kernel(q, k, v)
                out_finite = bool(torch.isfinite(out).all().item())
                deviation = (out.float() - 1.0).abs().max().item()
                out.float().sum().backward()
                grads = {}
                grads_finite = True
                for name, tensor in (("q", q), ("k", k), ("v", v)):
                    if tensor.grad is None:
                        grads[name] = {"present": False, "max_abs": None, "finite": False}
                        grads_finite = False
                    else:
                        grads[name] = {"present": True, **_tensor_stats(tensor.grad)}
                        grads_finite = grads_finite and grads[name]["finite"]
                passed = bool(out_finite and grads_finite and deviation <= LINEAR_OVERFLOW_TOL)
                kernel_cases.append(
                    {
                        "case": case_name,
                        "input_dtype": str(tensor_dtype).replace("torch.", ""),
                        "autocast_fp16": bool(autocast_fp16),
                        "out_dtype": str(out.dtype).replace("torch.", ""),
                        "out_shape": list(out.shape),
                        "out_finite": out_finite,
                        "out_min": _f(out.float().min().item()),
                        "out_max": _f(out.float().max().item()),
                        "max_abs_output_minus_1": _f(deviation),
                        "grads_finite": bool(grads_finite),
                        "grads": grads,
                        "status": "pass" if passed else "fail",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                kernel_cases.append(
                    {
                        "case": case_name,
                        "status": "fail",
                        "first_error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                )

        # --- module-level: Attention(mechanism='linear') with q=k=0, v=1 --
        module_cases = []
        for case_name, autocast_fp16 in (("fp32", False), ("fp16_autocast", True)):
            try:
                attn = module.Attention(dim=64, n_heads=1, n_kv_heads=1, mechanism="linear").to(device)
                with torch.no_grad():
                    attn.q_proj.weight.zero_()
                    attn.k_proj.weight.zero_()
                    attn.v_proj.weight.fill_(1.0 / 64.0)
                    attn.o_proj.weight.zero_()
                    attn.o_proj.weight.copy_(torch.eye(64, device=device))
                captured = {}

                def make_hook(tag):
                    def hook(_mod, _inp, out):
                        captured[tag] = out.detach()
                    return hook

                handles = [
                    attn.q_proj.register_forward_hook(make_hook("q")),
                    attn.k_proj.register_forward_hook(make_hook("k")),
                    attn.v_proj.register_forward_hook(make_hook("v")),
                ]
                x = torch.ones((1, 1153, 64), device=device, dtype=torch.float32)
                context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if autocast_fp16
                    else contextlib.nullcontext()
                )
                with context:
                    out = attn(x)
                for handle in handles:
                    handle.remove()
                out_finite = bool(torch.isfinite(out).all().item())
                deviation = (out.float() - 1.0).abs().max().item()
                q_stats = _tensor_stats(captured["q"])
                k_stats = _tensor_stats(captured["k"])
                v_stats = _tensor_stats(captured["v"])
                out.float().sum().backward()
                grad_tensors = 0
                max_grad_abs = 0.0
                grads_finite = True
                for name, param in attn.named_parameters():
                    if param.grad is not None:
                        grad_tensors += 1
                        if not bool(torch.isfinite(param.grad).all().item()):
                            grads_finite = False
                        max_grad_abs = max(max_grad_abs, param.grad.detach().float().abs().max().item())
                qk_zero = bool(q_stats["max_abs"] == 0.0 and k_stats["max_abs"] == 0.0)
                v_one = bool(v_stats["min"] == 1.0 and v_stats["max"] == 1.0)
                passed = bool(
                    out_finite
                    and grads_finite
                    and deviation <= LINEAR_OVERFLOW_TOL
                    and qk_zero
                    and v_one
                    and grad_tensors > 0
                )
                module_cases.append(
                    {
                        "case": case_name,
                        "autocast_fp16": bool(autocast_fp16),
                        "q_proj_out": q_stats,
                        "k_proj_out": k_stats,
                        "v_proj_out": v_stats,
                        "q_and_k_zero": qk_zero,
                        "v_all_one": v_one,
                        "out_dtype": str(out.dtype).replace("torch.", ""),
                        "out_shape": list(out.shape),
                        "out_finite": out_finite,
                        "out_min": _f(out.float().min().item()),
                        "out_max": _f(out.float().max().item()),
                        "max_abs_output_minus_1": _f(deviation),
                        "all_grads_finite": bool(grads_finite),
                        "grad_tensors": int(grad_tensors),
                        "max_abs_grad": _f(max_grad_abs),
                        "status": "pass" if passed else "fail",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                module_cases.append(
                    {
                        "case": case_name,
                        "status": "fail",
                        "first_error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                )

        passed = bool(
            all(c["status"] == "pass" for c in kernel_cases)
            and all(c["status"] == "pass" for c in module_cases)
        )
        result.update(
            status="pass" if passed else "fail",
            kernel_cases=kernel_cases,
            module_cases=module_cases,
            duration_s=round(time.perf_counter() - started, 3),
        )
    except Exception as exc:  # noqa: BLE001
        result.update(
            status="fail",
            duration_s=round(time.perf_counter() - started, 3),
            first_error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    finally:
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# 4. Combined-PHOTON resume
# ---------------------------------------------------------------------------


def _resume_batches(args, total: int):
    import torch

    module = _load_export(Path(args.models_dir).resolve() / args.model_name)
    vocab = int(module.SEMANTICS["vocab_size"])
    return _train_batches(vocab, total, args.batch_size, args.seq_len, args.seed)


def _resume_precision_label(precision: str) -> str:
    return {"fp32": "fp32", "fp16": "fp16_autocast", "bf16": "bf16_autocast"}[precision]


def _normalize_precision(label: str) -> str:
    """Map both the old ``fp16_autocast`` label and raw names to ``fp16``."""
    return {"fp32": "fp32", "fp16": "fp16", "fp16_autocast": "fp16",
            "bf16": "bf16", "bf16_autocast": "bf16"}.get(str(label), str(label))


def _resume_scaler(precision: str):
    import torch

    if precision == "fp16":
        return torch.amp.GradScaler("cuda", enabled=True)
    return None


def _save_model_state(model, path: Path) -> None:
    import torch

    torch.save(
        {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        path,
    )


def worker_resume_make(args) -> dict:
    import torch

    device = args.device
    index = _device_index(device)
    model_path = Path(args.models_dir).resolve() / args.model_name
    pre_steps = int(args.pre_steps)
    post_steps = int(args.post_steps)
    precision = args.precision
    result = {
        "kind": "resume_make",
        "model": args.model_name,
        "device": device,
        "device_index": index,
        "device_name": None,
        "precision": _resume_precision_label(precision),
        "grad_scaler": bool(precision == "fp16"),
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "pre_steps": pre_steps,
        "post_steps": post_steps,
        "checkpoint": str(Path(args.out).resolve()),
        "status": "fail",
    }
    started = time.perf_counter()
    try:
        torch.cuda.set_device(index)
        result["device_name"] = torch.cuda.get_device_name(index)
        module = _load_export(model_path)
        batches = _resume_batches(args, pre_steps + post_steps)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model = module.WeaselLMModel().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scaler = _resume_scaler(precision)
        params = list(model.parameters())
        pre_losses = []
        for batch in batches[:pre_steps]:
            step = _train_step(model, optimizer, scaler, batch.to(device), precision, params)
            pre_losses.append(step["loss"])
        # Save at the boundary, before the next forward pass.
        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device),
            "python_rng": random.getstate(),
            "step": pre_steps,
            "post_batches": torch.stack(batches[pre_steps:]).cpu(),
            "meta": {
                "model": args.model_name,
                "model_sha256": _sha256(model_path),
                "device": device,
                "seed": int(args.seed),
                "batch_size": int(args.batch_size),
                "seq_len": int(args.seq_len),
                "pre_steps": pre_steps,
                "post_steps": post_steps,
                "precision": precision,
            },
        }
        try:
            import numpy as np  # optional

            ckpt["numpy_rng"] = np.random.get_state()
        except Exception:  # noqa: BLE001
            pass
        ckpt_path = Path(args.checkpoint)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, ckpt_path)
        # Continue in this same process (the "continuous" branch).
        post_losses = []
        post_steps_detail = []
        for batch in batches[pre_steps:]:
            step = _train_step(model, optimizer, scaler, batch.to(device), precision, params)
            post_losses.append(step["loss"])
            post_steps_detail.append(step)
        _save_model_state(model, Path(args.state_out))
        result.update(
            status="pass",
            pre_losses=pre_losses,
            post_losses=post_losses,
            next_step_loss=post_losses[0] if post_losses else None,
            post_steps_detail=post_steps_detail,
            checkpoint_step=int(ckpt["step"]),
            state_out=str(Path(args.state_out).resolve()),
            duration_s=round(time.perf_counter() - started, 3),
        )
    except Exception as exc:  # noqa: BLE001
        result.update(
            status="fail",
            first_error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            duration_s=round(time.perf_counter() - started, 3),
        )
    finally:
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    return result


def worker_resume_load(args) -> dict:
    import torch

    device = args.device
    index = _device_index(device)
    model_path = Path(args.models_dir).resolve() / args.model_name
    post_steps = int(args.post_steps)
    precision = args.precision
    result = {
        "kind": "resume_load",
        "model": args.model_name,
        "device": device,
        "device_index": index,
        "device_name": None,
        "precision": _resume_precision_label(precision),
        "grad_scaler": bool(precision == "fp16"),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "status": "fail",
    }
    started = time.perf_counter()
    try:
        torch.cuda.set_device(index)
        result["device_name"] = torch.cuda.get_device_name(index)
        module = _load_export(model_path)
        checkpoint = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
        checkpoint_precision = _normalize_precision(
            checkpoint.get("meta", {}).get("precision", precision)
        )
        if checkpoint_precision != precision:
            raise RuntimeError(
                f"checkpoint precision {checkpoint_precision!r} != requested {precision!r}"
            )
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model = module.WeaselLMModel().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scaler = _resume_scaler(precision)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None:
            if checkpoint.get("scaler") is None:
                raise RuntimeError("FP16 resume requested but checkpoint has no GradScaler state")
            scaler.load_state_dict(checkpoint["scaler"])
        elif checkpoint.get("scaler") is not None:
            raise RuntimeError("checkpoint has GradScaler state but resume precision is not FP16")
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        random.setstate(checkpoint["python_rng"])
        try:
            import numpy as np  # optional

            if "numpy_rng" in checkpoint:
                np.random.set_state(checkpoint["numpy_rng"])
        except Exception:  # noqa: BLE001
            pass
        if scaler is not None:
            restored_scaler_state = scaler.state_dict()
            scaler_restored_exact = all(
                restored_scaler_state.get(k) == v for k, v in checkpoint["scaler"].items()
            )
        else:
            scaler_restored_exact = True
        batches = checkpoint["post_batches"][:post_steps]
        params = list(model.parameters())
        post_losses = []
        post_steps_detail = []
        for batch in batches:
            step = _train_step(model, optimizer, scaler, batch.to(device), precision, params)
            post_losses.append(step["loss"])
            post_steps_detail.append(step)
        _save_model_state(model, Path(args.state_out))
        result.update(
            status="pass",
            post_losses=post_losses,
            next_step_loss=post_losses[0] if post_losses else None,
            post_steps_detail=post_steps_detail,
            checkpoint_step=int(checkpoint["step"]),
            scaler_restored_exact=bool(scaler_restored_exact),
            state_out=str(Path(args.state_out).resolve()),
            duration_s=round(time.perf_counter() - started, 3),
        )
    except Exception as exc:  # noqa: BLE001
        result.update(
            status="fail",
            first_error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            duration_s=round(time.perf_counter() - started, 3),
        )
    finally:
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _run_subprocess(cmd, log_path: Path, timeout=None) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [str(c) for c in cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(REPO_ROOT),
            timeout=timeout,
        )
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = -999
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = f"timeout after {timeout}s"
    log_path.write_text(
        f"$ {_display_cmd(cmd)}\n\n[exit code]\n{rc}\n\n[stdout]\n{out}\n\n[stderr]\n{err}\n",
        encoding="utf-8",
    )
    return {
        "returncode": rc,
        "stdout": out,
        "stderr": err,
        "command": _display_cmd(cmd),
        "log": str(log_path),
    }


def _parse_step_losses(text: str) -> list:
    steps = []
    for match in STEP_RE.finditer(text or ""):
        raw = match.group(2)
        try:
            value = float(raw)
        except ValueError:
            value = float("nan")
        steps.append({"step": int(match.group(1)), "raw": raw, "loss": _f(value), "finite": math.isfinite(value)})
    return steps


def _run_worker(mode: str, extra: list, log_path: Path, timeout=None) -> dict:
    return _run_subprocess(
        [sys.executable, str(SCRIPT), "--mode", mode] + [str(x) for x in extra],
        log_path,
        timeout=timeout,
    )


def _matrix_record_from_worker(
    base: dict, out_json: Path, worker: dict, log_path: Path, device_name: str
) -> dict:
    data = _read_json(out_json)
    if data is None:
        record = dict(base)
        record.update(
            status="fail",
            first_error=(
                f"worker exited with code {worker['returncode']}: "
                + _first_error(worker["stderr"], worker["stdout"])
            ),
            worker_returncode=worker["returncode"],
            worker_log=str(log_path),
        )
        return record
    record = dict(base)
    record.update(data)
    record["reproduce_command"] = worker["command"]
    record["worker_log"] = str(log_path)
    record["worker_returncode"] = worker["returncode"]
    record["device_name"] = record.get("device_name") or device_name
    if worker["returncode"] != 0 and record.get("status") == "pass":
        record["status"] = "fail"
        record["first_error"] = (
            f"worker exited with code {worker['returncode']} after writing a passing result: "
            + _first_error(worker["stderr"], worker["stdout"])
        )
    return record


def _run_entry_direct(args, models_dir: Path, train_script: Path, model_name: str, idx: int, work_dir: Path) -> dict:
    import torch

    device = f"cuda:{idx}"
    model_path = models_dir / model_name
    config_path = model_path.with_suffix(".json")
    runs_dir = work_dir / "runs" / f"entry-dev{idx}"
    run_id = f"entry-{_slug(model_name)}-{uuid.uuid4().hex[:6]}"
    cmd = [
        sys.executable,
        str(train_script),
        "--model",
        str(model_path),
        "--config",
        str(config_path),
        "--steps",
        str(args.entry_steps),
        "--batch-size",
        str(args.batch_size),
        "--seq-len",
        str(args.seq_len),
        "--device",
        device,
        "--runs-dir",
        str(runs_dir),
        "--run-id",
        run_id,
    ]
    log_path = work_dir / "logs" / f"entry_direct_{_slug(model_name)}_dev{idx}.log"
    worker = _run_subprocess(cmd, log_path, timeout=args.timeout)
    record = {
        "kind": "entry",
        "model": model_name,
        "device": device,
        "device_index": idx,
        "device_name": torch.cuda.get_device_name(idx),
        "precision": "fp32",
        "steps_requested": int(args.entry_steps),
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "command": worker["command"],
        "log": str(log_path),
        "returncode": worker["returncode"],
        "steps": _parse_step_losses(worker["stdout"]),
        "status": "fail",
        "first_error": None,
    }
    record["all_losses_finite"] = bool(
        len(record["steps"]) == args.entry_steps and all(s["finite"] for s in record["steps"])
    )
    if worker["returncode"] != 0:
        record["first_error"] = _first_error(worker["stderr"], worker["stdout"])
    # Verify the checkpoint saved by train.py.
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_id = str(config.get("model_id") or "").strip()
        if not model_id:
            model_id = "m_" + hashlib.sha256(model_path.name.encode("utf-8")).hexdigest()[:12]
        run_dir = runs_dir / model_id / run_id
        checkpoint_path = run_dir / "checkpoint.pt"
        record["run_dir"] = str(run_dir)
        record["checkpoint_path"] = str(checkpoint_path)
        record["checkpoint_exists"] = checkpoint_path.is_file()
        if checkpoint_path.is_file():
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state = checkpoint["model_state_dict"]
            finite = all(
                bool(torch.isfinite(t).all().item())
                for t in state.values()
                if torch.is_tensor(t) and t.is_floating_point()
            )
            record["checkpoint"] = {
                "keys": sorted(checkpoint.keys()),
                "steps": checkpoint.get("steps"),
                "final_loss": _f(checkpoint.get("final_loss")),
                "param_tensors": len(state),
                "param_count": int(sum(t.numel() for t in state.values())),
                "params_all_finite": bool(finite),
            }
        else:
            record["first_error"] = record["first_error"] or f"checkpoint not found: {checkpoint_path}"
    except Exception as exc:  # noqa: BLE001
        record["first_error"] = record["first_error"] or f"{type(exc).__name__}: {exc}"
    checkpoint_ok = bool(
        record.get("checkpoint_exists")
        and record.get("checkpoint", {}).get("params_all_finite")
        and record.get("checkpoint", {}).get("steps") == args.entry_steps
    )
    record["status"] = "pass" if (
        worker["returncode"] == 0 and record["all_losses_finite"] and checkpoint_ok
    ) else "fail"
    return record


def _run_resume_case(
    args,
    models_dir: Path,
    work_dir: Path,
    idx: int,
    device_name: str,
    device_bf16: dict,
    model_name: str,
    precision: str,
    resume_dir: Path,
    log_prefix: str,
) -> dict:
    """Run one continuous-vs-resume comparison (save in one process, load in a new one)."""
    import torch

    device = f"cuda:{idx}"
    precision_label = _resume_precision_label(precision)
    base = {
        "kind": "resume",
        "model": model_name,
        "device": device,
        "device_index": idx,
        "device_name": device_name,
        "precision": precision_label,
        "grad_scaler": bool(precision == "fp16"),
        "seed": int(args.seed),
        "pre_steps": int(args.pre_steps),
        "post_steps_total": int(args.post_steps),
    }
    if precision == "bf16" and not device_bf16.get(idx, False):
        base.update(status="not_run_refused", reason=BF16_REFUSAL, first_error=None)
        return base
    resume_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = resume_dir / "checkpoint.pt"
    continuous_json = resume_dir / "continuous.json"
    continuous_state = resume_dir / "continuous_state.pt"
    resumed_json = resume_dir / "resumed.json"
    resumed_state = resume_dir / "resumed_state.pt"
    make_log = work_dir / "logs" / f"{log_prefix}_make_dev{idx}.log"
    load_log = work_dir / "logs" / f"{log_prefix}_load_dev{idx}.log"
    make_worker = _run_worker(
        "resume-make",
        [
            "--models-dir", str(models_dir),
            "--model-name", model_name,
            "--device", device,
            "--precision", precision,
            "--pre-steps", args.pre_steps,
            "--post-steps", args.post_steps,
            "--batch-size", args.batch_size,
            "--seq-len", args.seq_len,
            "--seed", args.seed,
            "--checkpoint", checkpoint_path,
            "--state-out", continuous_state,
            "--out", continuous_json,
        ],
        make_log,
        timeout=args.timeout,
    )
    make = _read_json(continuous_json)
    make_ok = bool(make is not None and make.get("status") == "pass" and make_worker["returncode"] == 0)
    if make is None:
        make = {
            "kind": "resume_make",
            "status": "fail",
            "first_error": (
                f"worker exited with code {make_worker['returncode']}: "
                + _first_error(make_worker["stderr"], make_worker["stdout"])
            ),
        }
    make["command"] = make_worker["command"]
    make["log"] = str(make_log)
    load_worker = None
    load = None
    if checkpoint_path.is_file():
        load_worker = _run_worker(
            "resume-load",
            [
                "--models-dir", str(models_dir),
                "--model-name", model_name,
                "--device", device,
                "--precision", precision,
                "--post-steps", args.post_steps,
                "--batch-size", args.batch_size,
                "--seq-len", args.seq_len,
                "--seed", args.seed,
                "--checkpoint", checkpoint_path,
                "--state-out", resumed_state,
                "--out", resumed_json,
            ],
            load_log,
            timeout=args.timeout,
        )
        load = _read_json(resumed_json)
    load_ok = bool(load is not None and load.get("status") == "pass" and load_worker and load_worker["returncode"] == 0)
    if load is None:
        load = {
            "kind": "resume_load",
            "status": "fail",
            "first_error": (
                "resume-load not run or failed: "
                + (
                    f"worker exited with code {load_worker['returncode']}: "
                    + _first_error(load_worker["stderr"], load_worker["stdout"])
                    if load_worker
                    else "no checkpoint was produced"
                )
            ),
        }
    if load_worker:
        load["command"] = load_worker["command"]
        load["log"] = str(load_log)
    comparison = {"status": "fail"}
    if make_ok and load_ok and continuous_state.is_file() and resumed_state.is_file():
        try:
            continuous = torch.load(continuous_state, map_location="cpu", weights_only=False)
            resumed = torch.load(resumed_state, map_location="cpu", weights_only=False)
            keys_continuous = set(continuous)
            keys_resumed = set(resumed)
            max_param_diff = 0.0
            for key in sorted(keys_continuous & keys_resumed):
                a = continuous[key].float()
                b = resumed[key].float()
                if a.shape != b.shape:
                    max_param_diff = float("inf")
                    break
                diff = (a - b).abs().max().item() if a.numel() else 0.0
                if diff > max_param_diff:
                    max_param_diff = diff
            loss_diff = (
                abs(float(make["next_step_loss"]) - float(load["next_step_loss"]))
                if make.get("next_step_loss") is not None and load.get("next_step_loss") is not None
                else None
            )
            post_losses_equal = bool(
                len(make.get("post_losses", [])) == len(load.get("post_losses", []))
                and all(
                    (x is not None and y is not None and abs(x - y) <= 1e-9)
                    for x, y in zip(make.get("post_losses", []), load.get("post_losses", []))
                )
            )
            passed = bool(
                keys_continuous == keys_resumed
                and loss_diff is not None
                and loss_diff <= RESUME_LOSS_TOL
                and max_param_diff <= RESUME_PARAM_TOL
            )
            comparison = {
                "status": "pass" if passed else "fail",
                "keys_identical": bool(keys_continuous == keys_resumed),
                "parameter_state_tensors": len(keys_continuous),
                "next_step_loss_continuous": _f(make.get("next_step_loss")),
                "next_step_loss_resumed": _f(load.get("next_step_loss")),
                "next_step_loss_abs_diff": _f(loss_diff),
                "post_losses_continuous": make.get("post_losses"),
                "post_losses_resumed": load.get("post_losses"),
                "post_losses_equal_within_1e-9": post_losses_equal,
                "max_abs_param_diff": _f(max_param_diff),
                "tolerance_loss": RESUME_LOSS_TOL,
                "tolerance_param": RESUME_PARAM_TOL,
            }
            if not passed:
                comparison["first_error"] = (
                    f"resume mismatch: next-step loss diff={loss_diff}, "
                    f"max abs param diff={max_param_diff}"
                )
        except Exception as exc:  # noqa: BLE001
            comparison = {
                "status": "fail",
                "first_error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
    else:
        comparison["first_error"] = "continuous or resumed run failed; see make/load records"
    base.update(
        continuous_run=make,
        resume_run=load,
        comparison=comparison,
        status="pass" if (make_ok and load_ok and comparison.get("status") == "pass") else "fail",
        first_error=(
            None
            if (make_ok and load_ok and comparison.get("status") == "pass")
            else (comparison.get("first_error") or make.get("first_error") or load.get("first_error"))
        ),
        reproduce_commands=[make_worker["command"]] + ([load_worker["command"]] if load_worker else []),
        logs=[str(make_log)] + ([str(load_log)] if load_worker else []),
    )
    return base


def _run_resume_suite(args, models_dir, work_dir, devices, device_names, device_bf16, root, layout, log_prefix_base):
    records = []
    for idx in devices:
        for model_name in args.resume_models or [args.resume_model]:
            for precision in args.resume_precisions:
                if layout == "legacy":
                    resume_dir = root / f"dev{idx}"
                    log_prefix = log_prefix_base
                else:
                    resume_dir = root / _slug(model_name) / precision / f"dev{idx}"
                    log_prefix = f"{log_prefix_base}_{_slug(model_name)}_{precision}"
                record = _run_resume_case(
                    args,
                    models_dir,
                    work_dir,
                    idx,
                    device_names.get(idx),
                    device_bf16,
                    model_name,
                    precision,
                    resume_dir,
                    log_prefix,
                )
                records.append(record)
                print(
                    f"  resume {model_name} dev{idx} {precision}: {record['status']} "
                    f"loss_diff={record.get('comparison', {}).get('next_step_loss_abs_diff')} "
                    f"param_diff={record.get('comparison', {}).get('max_abs_param_diff')}",
                    flush=True,
                )
    return records


def cmd_all(args) -> int:
    import torch

    models_dir = Path(args.models_dir).resolve()
    train_script = Path(args.train_script).resolve() if args.train_script else models_dir / "train.py"
    work_dir = Path(args.work_dir).resolve()
    out_path = Path(args.out).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        _write_json(out_path, {"error": "torch.cuda.is_available() is False", "timestamp": _now()})
        print("CUDA is not available", file=sys.stderr)
        return 1
    devices = (
        [int(d) for d in args.devices]
        if args.devices
        else list(range(torch.cuda.device_count()))
    )
    report = {
        "schema_version": 1,
        "timestamp": _now(),
        "command": _display_cmd([sys.executable] + sys.argv),
        "cuda_venv_python": sys.executable,
        "models_dir": str(models_dir),
        "train_script": str(train_script),
        "parameters": {
            "entry_steps": int(args.entry_steps),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "seq_len": int(args.seq_len),
            "seed": int(args.seed),
            "pre_steps": int(args.pre_steps),
            "post_steps": int(args.post_steps),
            "devices": devices,
            "entry_models": args.entry_models,
            "resume_model": args.resume_model,
            "resume_models": args.resume_models or [args.resume_model],
            "resume_precisions": args.resume_precisions,
        },
        "inputs": {},
    }
    missing = []
    for model_name in args.models:
        model_path = models_dir / model_name
        config_path = model_path.with_suffix(".json")
        if not model_path.is_file():
            missing.append(str(model_path))
        if not config_path.is_file():
            missing.append(str(config_path))
    if missing:
        report["error"] = f"missing inputs: {missing}"
        _write_json(out_path, report)
        print(f"missing inputs: {missing}", file=sys.stderr)
        return 1
    for model_name in args.models:
        model_path = models_dir / model_name
        config_path = model_path.with_suffix(".json")
        report["inputs"][model_name] = {
            "model_sha256": _sha256(model_path),
            "config": config_path.name,
            "config_sha256": _sha256(config_path),
        }
    report["inputs"]["train.py"] = {"sha256": _sha256(train_script)}

    # 1. Environment
    print("[1/4] environment ...", flush=True)
    env = environment_report()
    report["environment"] = env
    device_names = {d["index"]: d["name"] for d in env["devices"]}
    device_bf16 = {d["index"]: d["bf16_native"] for d in env["devices"]}

    # 2. Original entry
    print("[2/4] original entry (train.py) ...", flush=True)
    entry_records = []
    for idx in devices:
        for model_name in args.entry_models:
            direct = _run_entry_direct(args, models_dir, train_script, model_name, idx, work_dir)
            stats_out = work_dir / "entry" / f"{_slug(model_name)}_dev{idx}_instrumented.json"
            instr_payload = {
                "train_script": str(train_script),
                "model": str(models_dir / model_name),
                "config": str(models_dir / Path(model_name).with_suffix(".json")),
                "device": f"cuda:{idx}",
                "runs_dir": str(work_dir / "runs" / f"entry-instr-dev{idx}"),
                "run_id": f"instr-{_slug(model_name)}-{uuid.uuid4().hex[:6]}",
                "steps": args.entry_steps,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "out": stats_out,
            }
            log_path = work_dir / "logs" / f"entry_instrumented_{_slug(model_name)}_dev{idx}.log"
            worker = _run_worker(
                "entry-instrumented",
                [
                    "--train-script", instr_payload["train_script"],
                    "--model", instr_payload["model"],
                    "--config", instr_payload["config"],
                    "--device", instr_payload["device"],
                    "--runs-dir", instr_payload["runs_dir"],
                    "--run-id", instr_payload["run_id"],
                    "--steps", instr_payload["steps"],
                    "--batch-size", instr_payload["batch_size"],
                    "--seq-len", instr_payload["seq_len"],
                    "--stats-out", stats_out,
                ],
                log_path,
                timeout=args.timeout,
            )
            instrumented = _read_json(stats_out)
            if instrumented is None:
                instrumented = {
                    "kind": "entry_instrumented",
                    "status": "fail",
                    "first_error": (
                        f"worker exited with code {worker['returncode']}: "
                        + _first_error(worker["stderr"], worker["stdout"])
                    ),
                }
            instrumented["command"] = worker["command"]
            instrumented["log"] = str(log_path)
            instrumented["instrumented_stdout_losses"] = _parse_step_losses(worker["stdout"])
            instrumented["instrumented_losses_finite"] = bool(
                len(instrumented["instrumented_stdout_losses"]) == args.entry_steps
                and all(s["finite"] for s in instrumented["instrumented_stdout_losses"])
            )
            if not instrumented["instrumented_losses_finite"] and instrumented.get("status") == "pass":
                instrumented["status"] = "fail"
                instrumented["first_error"] = "instrumented train.py losses missing or non-finite"
            record = {
                "kind": "entry",
                "model": model_name,
                "device": f"cuda:{idx}",
                "device_index": idx,
                "device_name": device_names.get(idx),
                "precision": "fp32",
                "steps": args.entry_steps,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "command": direct["command"],
                "log": direct["log"],
                "returncode": direct["returncode"],
                "step_losses": direct["steps"],
                "all_losses_finite": direct["all_losses_finite"],
                "checkpoint_exists": direct.get("checkpoint_exists", False),
                "checkpoint": direct.get("checkpoint"),
                "run_dir": direct.get("run_dir"),
                "param_update_evidence": instrumented,
                "status": "pass"
                if direct["status"] == "pass" and instrumented["status"] == "pass"
                else "fail",
                "first_error": direct.get("first_error") or instrumented.get("first_error"),
            }
            entry_records.append(record)
            print(
                f"  entry {model_name} dev{idx}: {record['status']} "
                f"direct={direct['status']} instrumented={instrumented['status']}",
                flush=True,
            )
    report["entry"] = entry_records

    # 2b. train.py config probes for other looped exports (extra, requested)
    print("[2b/4] train.py config probes ...", flush=True)
    probes = []
    for idx in devices:
        for model_name in args.config_probe_models:
            probe = _run_entry_direct(args, models_dir, train_script, model_name, idx, work_dir)
            probe["kind"] = "entry_config_probe"
            probes.append(probe)
            print(
                f"  probe {model_name} dev{idx}: {probe['status']} "
                f"rc={probe['returncode']}",
                flush=True,
            )
    report["train_py_config_probes"] = probes

    # 3. Mixed precision
    print("[3/4] precision matrix ...", flush=True)
    matrix = []
    for idx in devices:
        device = f"cuda:{idx}"
        for model_name in args.models:
            for precision in PRECISIONS:
                base = {
                    "kind": "matrix",
                    "model": model_name,
                    "device": device,
                    "device_index": idx,
                    "device_name": device_names.get(idx),
                    "precision": precision,
                    "steps_requested": int(args.steps),
                    "batch_size": int(args.batch_size),
                    "seq_len": int(args.seq_len),
                    "seed": int(args.seed),
                    "config_sha256": report["inputs"][model_name]["config_sha256"],
                }
                if precision == "bf16" and not device_bf16.get(idx, False):
                    base.update(
                        status="not_run_refused",
                        reason=BF16_REFUSAL,
                        first_error=None,
                    )
                    matrix.append(base)
                    print(f"  {model_name} dev{idx} {precision}: not_run_refused", flush=True)
                    continue
                out_json = work_dir / "matrix" / f"{_slug(model_name)}_dev{idx}_{precision}.json"
                log_path = work_dir / "logs" / f"matrix_{_slug(model_name)}_dev{idx}_{precision}.log"
                worker = _run_worker(
                    "mixed",
                    [
                        "--models-dir", str(models_dir),
                        "--model", model_name,
                        "--device", device,
                        "--precision", precision,
                        "--steps", args.steps,
                        "--batch-size", args.batch_size,
                        "--seq-len", args.seq_len,
                        "--seed", args.seed,
                        "--out", out_json,
                    ],
                    log_path,
                    timeout=args.timeout,
                )
                record = _matrix_record_from_worker(base, out_json, worker, log_path, device_names.get(idx))
                matrix.append(record)
                print(
                    f"  {model_name} dev{idx} {precision}: {record['status']} "
                    f"eff={record.get('effective_updates')}/{args.steps} "
                    f"nf_grad={record.get('nonfinite_grad_tensors')} "
                    f"peak={record.get('peak_vram_mb')}MB",
                    flush=True,
                )
    report["matrix"] = matrix

    # 3b. Linear-attention overflow input
    print("[3b/4] linear-attention overflow input ...", flush=True)
    linear = []
    for idx in devices:
        out_json = work_dir / "linear" / f"dev{idx}.json"
        log_path = work_dir / "logs" / f"linear_dev{idx}.log"
        worker = _run_worker(
            "linear",
            [
                "--models-dir", str(models_dir),
                "--device", f"cuda:{idx}",
                "--out", out_json,
            ],
            log_path,
            timeout=args.timeout,
        )
        data = _read_json(out_json)
        if data is None:
            data = {
                "kind": "linear_attention",
                "device": f"cuda:{idx}",
                "device_name": device_names.get(idx),
                "status": "fail",
                "first_error": (
                    f"worker exited with code {worker['returncode']}: "
                    + _first_error(worker["stderr"], worker["stdout"])
                ),
                "worker_log": str(log_path),
            }
        data["reproduce_command"] = worker["command"]
        data["worker_log"] = str(log_path)
        linear.append(data)
        print(f"  linear attention dev{idx}: {data['status']}", flush=True)
    report["linear_attention"] = linear

    # 4. Resume
    print("[4/4] resume ...", flush=True)
    resume_records = _run_resume_suite(
        args,
        models_dir,
        work_dir,
        devices,
        device_names,
        device_bf16,
        work_dir / "resume",
        layout="legacy",
        log_prefix_base="resume",
    )
    report["resume"] = resume_records

    report["summary"] = _summarize(report)
    report["timestamp_end"] = _now()
    _write_json(out_path, report)
    print(f"wrote {out_path}", flush=True)
    print(json.dumps(report["summary"], indent=2), flush=True)
    return 0


def _summarize(report: dict) -> dict:
    table = []
    for device in report.get("environment", {}).get("devices", []):
        idx = device["index"]
        for model_name in MODELS:
            row = {"device": f"cuda:{idx}", "device_name": device["name"], "model": model_name}
            entry = next(
                (e for e in report.get("entry", []) if e["model"] == model_name and e["device_index"] == idx),
                None,
            )
            row["fp32_entry_train_py"] = entry["status"] if entry is not None else "not run"
            for precision in ("fp32", "fp16", "bf16"):
                record = next(
                    (
                        m
                        for m in report.get("matrix", [])
                        if m["model"] == model_name and m["device_index"] == idx and m["precision"] == precision
                    ),
                    None,
                )
                row[f"{precision}_matrix"] = record["status"] if record else "not run"
            table.append(row)
    return {
        "matrix_status_counts": _counts(report.get("matrix", [])),
        "entry_status": [
            {"model": e["model"], "device": e["device"], "status": e["status"]} for e in report.get("entry", [])
        ],
        "train_py_config_probe_status": [
            {"model": e["model"], "device": e["device"], "status": e["status"]}
            for e in report.get("train_py_config_probes", [])
        ],
        "linear_attention_status": [
            {"device": e["device"], "status": e["status"]} for e in report.get("linear_attention", [])
        ],
        "resume_status": [
            {"device": e["device"], "status": e["status"]} for e in report.get("resume", [])
        ],
        "table": table,
    }


def _counts(records: list) -> dict:
    counts = {}
    for record in records:
        key = record.get("status", "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "env", "mixed", "entry-instrumented", "resume-make", "resume-load", "linear", "resume"],
    )
    parser.add_argument("--models-dir", default=str(REPO_ROOT / "build" / "gpu_validation" / "attached"))
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--train-script", default=None)
    parser.add_argument("--entry-models", nargs="+", default=ENTRY_MODELS)
    parser.add_argument("--config-probe-models", nargs="+", default=["loop.py"])
    parser.add_argument("--resume-model", default=RESUME_MODEL)
    parser.add_argument("--resume-models", nargs="+", default=None)
    parser.add_argument(
        "--resume-precisions",
        nargs="+",
        default=["fp16"],
        choices=["fp32", "fp16", "bf16"],
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", type=int, default=None)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--entry-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=257)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--pre-steps", type=int, default=4)
    parser.add_argument("--post-steps", type=int, default=3)
    parser.add_argument("--out", default=None)
    parser.add_argument("--work-dir", default=str(REPO_ROOT / "build" / "gpu_validation" / "work"))
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--run-id", default="entry")
    parser.add_argument("--stats-out", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--state-out", default=None)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)

    if args.mode == "env":
        report = environment_report()
        if args.out:
            _write_json(Path(args.out), report)
        print(json.dumps(report, indent=2))
        return 0
    if args.out is None:
        if args.mode == "all":
            args.out = str(REPO_ROOT / "build" / "gpu_validation" / "report.json")
        elif args.mode == "entry-instrumented":
            args.out = args.stats_out
        else:
            args.out = str(REPO_ROOT / "build" / "gpu_validation" / "work" / f"{args.mode}.json")
    if args.mode == "all":
        return cmd_all(args)
    if args.mode == "mixed":
        if not args.model:
            parser.error("--mode mixed requires --model")
        result = worker_mixed(args)
        _write_json(Path(args.out), result)
        print(
            f"[mixed] {args.model} {args.device} {args.precision}: {result['status']} "
            f"eff={result.get('effective_updates')}/{args.steps} "
            f"nonfinite_grads={result.get('nonfinite_grad_tensors')} "
            f"peak={result.get('peak_vram_mb')}MB"
        )
        return 0
    if args.mode == "entry-instrumented":
        missing = [k for k in ("model", "config", "runs_dir", "stats_out") if not getattr(args, k)]
        if not args.train_script:
            missing.append("train_script")
        if missing:
            parser.error(f"--mode entry-instrumented requires {missing}")
        result = worker_entry_instrumented(args)
        _write_json(Path(args.stats_out), result)
        return 0
    if args.mode == "resume-make":
        if not args.model_name:
            parser.error("--mode resume-make requires --model-name")
        result = worker_resume_make(args)
        _write_json(Path(args.out), result)
        print(f"[resume-make] {args.device}: {result['status']}")
        return 0
    if args.mode == "resume-load":
        if not args.model_name or not args.checkpoint:
            parser.error("--mode resume-load requires --model-name and --checkpoint")
        result = worker_resume_load(args)
        _write_json(Path(args.out), result)
        print(f"[resume-load] {args.device}: {result['status']}")
        return 0
    if args.mode == "linear":
        result = worker_linear(args)
        _write_json(Path(args.out), result)
        print(f"[linear] {args.device}: {result['status']}")
        return 0
    if args.mode == "resume":
        import torch

        if not torch.cuda.is_available():
            print("CUDA is not available", file=sys.stderr)
            return 1
        models_dir = Path(args.models_dir).resolve()
        work_dir = Path(args.work_dir).resolve()
        out_path = Path(args.out).resolve()
        devices = (
            [int(d) for d in args.devices]
            if args.devices
            else list(range(torch.cuda.device_count()))
        )
        env = environment_report()
        device_names = {d["index"]: d["name"] for d in env["devices"]}
        device_bf16 = {d["index"]: d["bf16_native"] for d in env["devices"]}
        records = _run_resume_suite(
            args,
            models_dir,
            work_dir,
            devices,
            device_names,
            device_bf16,
            work_dir / "resume_suite",
            layout="nested",
            log_prefix_base="resume_suite",
        )
        payload = {
            "schema_version": 1,
            "timestamp": _now(),
            "command": _display_cmd([sys.executable] + sys.argv),
            "cuda_venv_python": sys.executable,
            "models_dir": str(models_dir),
            "parameters": {
                "batch_size": int(args.batch_size),
                "seq_len": int(args.seq_len),
                "seed": int(args.seed),
                "pre_steps": int(args.pre_steps),
                "post_steps": int(args.post_steps),
                "devices": devices,
                "resume_models": args.resume_models or [args.resume_model],
                "resume_precisions": args.resume_precisions,
            },
            "environment": env,
            "resume": records,
            "summary": {
                "resume_status": [
                    {"model": e["model"], "precision": e["precision"],
                     "device": e["device"], "status": e["status"]}
                    for e in records
                ],
                "resume_status_counts": _counts(records),
            },
        }
        _write_json(out_path, payload)
        print(f"wrote {out_path}", flush=True)
        print(json.dumps(payload["summary"], indent=2), flush=True)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
