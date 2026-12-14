"""GPU spot-check for the generated causal linear-attention kernel (real hardware).

Runs the *generated* ``_causal_linear_attention`` on every visible CUDA device in fp32,
bf16 and fp16, compares outputs and gradients against an independent naive reference
(explicit prefix sums, fp32), and measures peak GPU memory for growing sequence lengths.

Usage (from the repo root, with the CUDA interpreter)::

    python scripts/gpu_linear_attention_check.py \
        --model <exported>/full_model/model.py --out gpu_linear_attention.json

The script reports what actually executed: a dtype the device cannot run (bf16 on
sm_70) is recorded as an explicit error, never as a silent fallback.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def load_model(path: Path) -> dict:
    spec = importlib.util.spec_from_file_location("gpu_linear_model", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {"kernel": module._causal_linear_attention, "chunk": module._LINEAR_ATTN_CHUNK}


def naive(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Explicit prefix-sum reference (no chunking), computed in fp32."""
    qf, kf, vf = q.float(), k.float(), v.float()
    phi_q, phi_k = F.elu(qf) + 1.0, F.elu(kf) + 1.0
    bsz, heads, seq, dim = qf.shape
    value_dim = vf.shape[-1]
    num_acc = qf.new_zeros(bsz, heads, dim, value_dim)
    den_acc = qf.new_zeros(bsz, heads, dim)
    outs = []
    for i in range(seq):
        k_i, v_i = phi_k[:, :, i], vf[:, :, i]
        num_acc = num_acc + k_i.unsqueeze(-1) * v_i.unsqueeze(-2)
        den_acc = den_acc + k_i
        q_i = phi_q[:, :, i]
        num = torch.matmul(q_i.unsqueeze(-2), num_acc).squeeze(-2)
        den = (q_i * den_acc).sum(dim=-1)
        outs.append(num / (den.unsqueeze(-1) + eps))
    return torch.stack(outs, dim=2)


def run_case(kernel, device, dtype_name: str, seed: int = 0) -> dict:
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(2, 2, 64, 16, generator=gen)
    k = torch.randn(2, 2, 64, 16, generator=gen)
    v = torch.randn(2, 2, 64, 16, generator=gen)
    w = torch.randn(2, 2, 64, 16, generator=gen)
    qd = q.to(device=device, dtype=dtype).requires_grad_()
    kd = k.to(device=device, dtype=dtype).requires_grad_()
    vd = v.to(device=device, dtype=dtype).requires_grad_()

    out = kernel(qd, kd, vd)
    finite = bool(torch.isfinite(out).all().item())
    (out.float() * w.to(device)).sum().backward()
    grad_finite = all(
        t.grad is not None and bool(torch.isfinite(t.grad).all().item()) for t in (qd, kd, vd)
    )
    result = {
        "device": str(device),
        "dtype": dtype_name,
        "executed_dtype": str(out.dtype).replace("torch.", ""),
        "finite_forward": finite,
        "finite_backward": grad_finite,
    }
    if not (finite and grad_finite):
        return result

    ref = naive(q, k, v)
    ref_out = ref
    result["max_abs_output_error_vs_fp32_reference"] = float(
        (out.detach().float().cpu() - ref_out).abs().max().item()
    )

    # Gradient reference: same objective, fp32 naive graph.
    qr = q.clone().requires_grad_()
    kr = k.clone().requires_grad_()
    vr = v.clone().requires_grad_()
    ref_graph = naive(qr, kr, vr)
    (ref_graph * w).sum().backward()
    grad_err = 0.0
    for got, tensor in ((qd.grad, qr), (kd.grad, kr), (vd.grad, vr)):
        grad_err = max(grad_err, float((got.detach().float().cpu() - tensor.grad).abs().max().item()))
    result["max_abs_grad_error_vs_fp32_reference"] = grad_err
    return result


def memory_case(kernel, device, seq_len: int) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seq_len)
    q = torch.randn(1, 2, seq_len, 32, generator=gen).to(device)
    k = torch.randn(1, 2, seq_len, 32, generator=gen).to(device)
    v = torch.randn(1, 2, seq_len, 32, generator=gen).to(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    out = kernel(q, k, v)
    peak = int(torch.cuda.max_memory_allocated(device))
    return {"seq_len": seq_len, "peak_bytes": peak, "out_shape": list(out.shape)}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv[1:])

    model = load_model(args.model)
    kernel = model["kernel"]
    report: dict = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "devices": [],
        "chunk": model["chunk"],
    }
    if not torch.cuda.is_available():
        report["error"] = "torch.cuda.is_available() is False"
        print(json.dumps(report, indent=2))
        return 1

    for index in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{index}")
        capability = torch.cuda.get_device_capability(device)
        entry = {
            "index": index,
            "name": torch.cuda.get_device_name(device),
            "capability": f"sm_{capability[0]}{capability[1]}",
            "cases": [],
        }
        for dtype_name in ("fp32", "bf16", "fp16"):
            try:
                entry["cases"].append(run_case(kernel, device, dtype_name))
            except Exception as exc:  # noqa: BLE001 - report the real hardware error
                entry["cases"].append(
                    {"device": str(device), "dtype": dtype_name, "error": f"{type(exc).__name__}: {exc}"}
                )
        try:
            with torch.no_grad():
                sizes = [256, 512, 1024]
                entry["memory"] = [memory_case(kernel, device, size) for size in sizes]
        except Exception as exc:  # noqa: BLE001
            entry["memory_error"] = f"{type(exc).__name__}: {exc}"
        report["devices"].append(entry)

    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
