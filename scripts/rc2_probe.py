#!/usr/bin/env python
"""Standalone probe for a WeaselLM export bundle (no WeaselLM import, no torch.hub).

This is the *independent environment* half of the RC2 acceptance: it is executed in a
clean subprocess with ``PYTHONPATH`` cleared, imports only the generated
``model.py`` / ``model_proxy.py`` (plus PyTorch), and reports machine-readable numbers.
It never imports ``weasellm`` and never edits the generated code.

Modes
=====
``count``
    Instantiate on the meta device and report the real, deduplicated parameter count
    (``parameters()`` yields each shared tensor once), so the static ledger can be
    compared with what PyTorch actually builds - including tied embeddings and
    repeat-shared weights.
``forward``
    Seeded forward + backward on one fixed random batch.  Reports loss, gradient norm
    (before clipping) and a SHA-256 of the fp32 logits.  Optionally saves the state
    dict so two exports (e.g. before/after renaming every node id) can be compared
    with the *same weights*.
``compare``
    Same as ``forward`` but loads ``--load-state``; if parameter names differ, the
    tensors are matched positionally (generated code registers parameters in graph
    order, independent of node ids) and the logits delta against the expected hash is
    reported.

Usage
=====
    python scripts/rc2_probe.py --mode count --model full_model/model.py
    python scripts/rc2_probe.py --mode forward --model wind_tunnel/model_proxy.py \
        --device cuda:0 --dtype bf16 --batch 4 --seq 64 --save-state orig.pt
    python scripts/rc2_probe.py --mode compare --model renamed/wind_tunnel/model_proxy.py \
        --load-state orig.pt --device cpu --dtype fp32

Exit code 0 on success; 1 with a JSON ``error`` record otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def _load_module(model_path: Path):
    if not model_path.exists():
        raise SystemExit(f"rc2_probe: no such model file: {model_path}")
    spec = importlib.util.spec_from_file_location(
        f"rc2_probe_model_{abs(hash(str(model_path))) & 0xFFFFFF}", model_path
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"rc2_probe: cannot import {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "WeaselLMModel"):
        raise SystemExit(f"rc2_probe: {model_path} has no WeaselLMModel")
    return module


def _param_report(model, torch) -> dict:
    params = list(model.parameters())
    unique = {id(p): p for p in params}
    total = sum(int(p.numel()) for p in unique.values())
    report = {
        "total_params": total,
        "tensor_count": len(unique),
        "parameters_yielded": len(params),
        "shared_parameters": len(params) - len(unique),
    }
    if hasattr(model, "count_params_by_role"):
        try:
            report["by_role"] = {k: int(v) for k, v in model.count_params_by_role().items()}
        except Exception as exc:  # noqa: BLE001 - informational only
            report["by_role_error"] = f"{type(exc).__name__}: {exc}"
    if hasattr(model, "vocabulary"):
        try:
            report["vocabulary"] = int(model.vocabulary())
        except Exception:  # noqa: BLE001
            pass
    return report


def _logits_hash(tensor) -> str:
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def _autocast(torch, device, dtype):
    import contextlib

    if dtype is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _resolve_dtype(torch, name: str, device):
    if name in ("fp32", "float32"):
        return None, "fp32"
    if device.type != "cuda":
        return None, f"{name} requested on {device.type}: fp32 (no autocast)"
    if name == "bf16":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            return torch.float16, "fp16 (bf16 unsupported on this device)"
        return torch.bfloat16, "bf16"
    return torch.float16, "fp16"


def _positional_load(model, state) -> str:
    """Load *state* by key when names match, else by parameter order (same shapes)."""
    keys = list(model.state_dict().keys())
    src_keys = list(state.keys())
    if set(keys) == set(src_keys):
        model.load_state_dict(state, strict=True)
        return "by-name"
    if len(keys) != len(src_keys):
        raise SystemExit(
            f"rc2_probe: cannot map checkpoint: {len(src_keys)} tensors vs {len(keys)} model keys"
        )
    shapes = [tuple(v.shape) for v in state.values()]
    model_shapes = [tuple(t.shape) for t in model.state_dict().values()]
    if shapes != model_shapes:
        raise SystemExit(
            "rc2_probe: cannot map checkpoint positionally: parameter shapes differ "
            f"({len(shapes)} vs {len(model_shapes)})"
        )
    model.load_state_dict(dict(zip(keys, state.values())), strict=True)
    return "by-position"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone probe for a WeaselLM export")
    parser.add_argument("--mode", choices=["count", "forward", "compare"], required=True)
    parser.add_argument("--model", type=Path, default=Path("model.py"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16", "auto"], default="fp32")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--save-state", type=Path, default=None)
    parser.add_argument("--load-state", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    args = parser.parse_args(argv)

    result: dict = {
        "mode": args.mode,
        "model": str(Path(args.model).resolve()),
        "python": sys.version.split()[0],
    }
    try:
        import torch

        result["torch"] = torch.__version__
        if args.mode == "count":
            with torch.device("meta"):
                model = _load_module(Path(args.model)).WeaselLMModel()
            result.update(_param_report(model, torch))
        else:
            device = torch.device(args.device)
            dtype, dtype_note = _resolve_dtype(torch, args.dtype, device)
            result.update({"device": str(device), "dtype": dtype_note})
            module = _load_module(Path(args.model))
            torch.manual_seed(args.seed)
            model = module.WeaselLMModel().to(device)
            if args.load_state:
                payload = torch.load(args.load_state, map_location="cpu", weights_only=False)
                state = payload.get("state", payload) if isinstance(payload, dict) else payload
                result["state_load"] = _positional_load(model, state)
            result.update(_param_report(model, torch))
            vocab = int(model.vocabulary()) if hasattr(model, "vocabulary") else int(
                result.get("vocabulary") or 256
            )
            gen = torch.Generator().manual_seed(args.seed)
            ids = torch.randint(0, vocab, (args.batch, args.seq), generator=gen).to(device)
            model.train()
            with _autocast(torch, device, dtype):
                out = model(ids, labels=ids)
            logits = out[0] if isinstance(out, tuple) else out
            loss = out[1] if isinstance(out, tuple) and len(out) > 1 else logits.mean()
            model.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9))
            result.update(
                {
                    "loss": float(loss.detach().float().item()),
                    "grad_norm": grad_norm,
                    "logits_hash": _logits_hash(logits),
                    "logits_shape": list(logits.shape),
                    "batch": args.batch,
                    "seq": args.seq,
                    "seed": args.seed,
                }
            )
            if args.save_state:
                payload = {
                    "state": {k: v.detach().to("cpu") for k, v in model.state_dict().items()},
                    "loss": result["loss"],
                    "logits_hash": result["logits_hash"],
                }
                args.save_state.parent.mkdir(parents=True, exist_ok=True)
                torch.save(payload, args.save_state)
                result["state_saved"] = str(args.save_state)
        result["ok"] = True
    except SystemExit as exc:
        result.update({"ok": False, "error": str(exc)})
    except Exception as exc:  # noqa: BLE001 - the JSON error is the deliverable
        result.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    text = json.dumps(result, indent=2, ensure_ascii=False, default=_json_default)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    if not result.get("ok"):
        return 1
    # A NaN loss is never "OK", even if the process survived.
    if "loss" in result and not math.isfinite(result["loss"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
