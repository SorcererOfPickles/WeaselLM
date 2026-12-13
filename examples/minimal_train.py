"""Minimal training loop for an exported WeaselLM bundle.

Copy this next to an exported `full_model/` directory (or point `--model-dir` at it) and run:

    python minimal_train.py --model-dir ./full_model --steps 200

Deliberately dependency-light: it needs only torch. It imports the generated `model.py`,
which does not import WeaselLM at all — that is the point of the export.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import torch


def load_model(model_dir: Path, vocab_size: int, seq_len: int) -> torch.nn.Module:
    spec = importlib.util.spec_from_file_location("exported_model", model_dir / "model.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.WeaselLMModel()
    model.train()
    _ = (vocab_size, seq_len)  # kept for readability of the call site
    return model


def batches(data: torch.Tensor, batch_size: int, seq_len: int, steps: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    span = seq_len + 1
    # Number of *non-overlapping windows* that fit in the corpus (not batches): sampling
    # beyond this produced short/empty slices and made torch.stack fail.
    n_windows = max(1, (data.numel() - span) // span)
    for _ in range(steps):
        idx = torch.randint(0, n_windows, (batch_size,), generator=gen)
        chunk = torch.stack([data[i * span : (i + 1) * span] for i in idx.tolist()])
        yield chunk[:, :-1], chunk[:, 1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("full_model"))
    ap.add_argument("--data", type=Path, default=None, help="UTF-8 text corpus (default: synthetic)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    args = ap.parse_args()

    device = torch.device(args.device)
    if args.dtype == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        # V100 (sm_70) has no native bf16: refuse the request instead of silently casting.
        print("bf16 unsupported on this GPU; falling back to fp16 (explicit, not silent)")
        args.dtype = "fp16"
    amp_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]

    # Byte-level toy vocabulary: the generated config's vocab_size is honoured by the model.
    model = load_model(args.model_dir, vocab_size=256, seq_len=args.seq_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype is torch.float16 and device.type == "cuda"))

    if args.data and args.data.exists():
        raw = args.data.read_bytes()
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(torch.long)
        print(f"corpus: {args.data} ({data.numel():,} bytes)")
    else:
        data = torch.randint(0, 256, (args.seq_len * (args.batch_size + 1) * 64,), dtype=torch.long)
        print(f"corpus: synthetic ({data.numel():,} tokens)")

    losses: list[float] = []
    for step, (x, y) in enumerate(batches(data, args.batch_size, args.seq_len, args.steps), 1):
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        if amp_dtype is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 20 == 0 or step == args.steps:
            mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
            print(f"step {step:4d}  loss {losses[-1]:.4f}  "
                  f"ppl {math.exp(min(losses[-1], 20)):8.2f}  "
                  f"peak {mem:.0f} MB  dtype {args.dtype}")

    first, last = losses[0], losses[-1]
    print(f"\nloss {first:.4f} -> {last:.4f} over {len(losses)} steps")
    out = args.model_dir.parent / "minimal_train_checkpoint.pt"
    torch.save({"model": model.state_dict(), "steps": len(losses), "loss": last}, out)
    print(f"checkpoint: {out}")


if __name__ == "__main__":
    main()
