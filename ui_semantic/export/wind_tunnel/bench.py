"""Standalone WeaselLM Wind-Tunnel Benchmark Script."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_proxy import WeaselLMModel, Attention, RMSNorm, SwiGLU


class LlamaBaseline(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int, ffn_mult: float) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": RMSNorm(d_model),
                "attn": Attention(d_model, n_heads, n_kv_heads),
                "norm2": RMSNorm(d_model),
                "ffn": SwiGLU(d_model, mult=ffn_mult),
            })
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        x = self.embed(input_ids)
        for blk in self.layers:
            x = x + blk["attn"](blk["norm1"](x))
            x = x + blk["ffn"](blk["norm2"](x))
        logits = self.head(self.norm(x))
        if labels is None:
            return logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return logits, loss, {"ce_loss": loss, "aux_loss": loss.new_zeros(())}


def _count_body_params(model: nn.Module) -> int:
    total = 0
    for name, p in model.named_parameters():
        if "embed" in name or "lm_head" in name or "head" in name:
            continue
        total += p.numel()
    return total


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_tokenizer(vocab_size: int, tokenizer_name: str | None):
    def _validate_ids(ids: list[int]) -> list[int]:
        for tid in ids:
            if not (0 <= tid < vocab_size):
                raise ValueError(f"Token ID {tid} out of range [0, {vocab_size}).")
        return ids

    if tokenizer_name:
        try:
            from transformers import AutoTokenizer  # type: ignore
        except Exception as exc:
            raise RuntimeError(f"Failed to import transformers.AutoTokenizer for --tokenizer {tokenizer_name!r}: {exc}") from exc
        tok = AutoTokenizer.from_pretrained(tokenizer_name)
        tok_vocab = int(getattr(tok, "vocab_size", len(tok)))
        if tok_vocab > vocab_size:
            raise ValueError(f"Tokenizer {tokenizer_name!r} vocab_size ({tok_vocab}) exceeds model vocab_size ({vocab_size}).")
        eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 0
        if not (0 <= eos_id < vocab_size):
            raise ValueError(f"Tokenizer {tokenizer_name!r} eos_token_id ({eos_id}) out of range [0, {vocab_size}).")
        return lambda text: _validate_ids(tok.encode(text, add_special_tokens=False)), eos_id

    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("gpt2")
        if enc.n_vocab > vocab_size:
            raise ValueError(f"tiktoken 'gpt2' vocab_size ({enc.n_vocab}) exceeds model vocab_size ({vocab_size}).")
        eos_id = int(enc.eot_token)
        if not (0 <= eos_id < vocab_size):
            raise ValueError(f"tiktoken 'gpt2' eot_token ({eos_id}) out of range [0, {vocab_size}).")
        return lambda text: _validate_ids(enc.encode_ordinary(text)), eos_id
    except ImportError:
        pass

    if vocab_size < 256:
        raise ValueError(f"UTF-8 byte fallback requires vocab_size >= 256, got {vocab_size}.")
    return lambda text: _validate_ids(list(text.encode("utf-8"))), 0


def _iter_local_corpus(dataset_file: Path):
    suffix = dataset_file.suffix.lower()
    with dataset_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if suffix == ".jsonl":
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                yield {"text": obj.get("text", "")}
            else:
                if line:
                    yield {"text": line}


def _build_batches(
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    seed: int,
    total_steps: int,
    val_steps: int,
    synthetic: bool,
    tokenizer_name: str | None = None,
    dataset_name: str = "roneneldan/TinyStories",
    dataset_file: Path | None = None,
    dataset_revision: str | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if synthetic:
        data_rng = torch.Generator().manual_seed(seed + 1000)
        val_rng = torch.Generator().manual_seed(seed + 20000)
        train_batches = [
            torch.randint(0, vocab_size, (batch_size, seq_len), generator=data_rng, dtype=torch.long)
            for _ in range(total_steps)
        ]
        val_batches = [
            torch.randint(0, vocab_size, (batch_size, seq_len), generator=val_rng, dtype=torch.long)
            for _ in range(val_steps)
        ]
        return train_batches, val_batches

    encode_fn, eos_id = _build_tokenizer(vocab_size, tokenizer_name)

    if dataset_file is not None:
        if not dataset_file.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset_file}")
        ds = _iter_local_corpus(dataset_file)
    else:
        try:
            from datasets import load_dataset  # type: ignore
        except Exception as exc:
            raise RuntimeError(f"Failed to import datasets.load_dataset in non-synthetic mode: {exc}") from exc
        try:
            ds = load_dataset(dataset_name, split="train", streaming=True, revision=dataset_revision)
        except Exception as exc:
            raise RuntimeError(f"Failed to load dataset {dataset_name!r}: {exc}") from exc

    tokens_per_step = batch_size * seq_len
    train_buf: list[int] = []
    val_buf: list[int] = []
    train_batches: list[torch.Tensor] = []
    val_batches: list[torch.Tensor] = []

    for doc_idx, row in enumerate(ds):
        text = row.get("text", "")
        ids = encode_fn(text)
        ids.append(eos_id)
        if doc_idx % 10 == 0:
            val_buf.extend(ids)
            while len(val_buf) >= tokens_per_step and len(val_batches) < val_steps:
                chunk = val_buf[:tokens_per_step]
                val_buf = val_buf[tokens_per_step:]
                val_batches.append(torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len))
        else:
            train_buf.extend(ids)
            while len(train_buf) >= tokens_per_step and len(train_batches) < total_steps:
                chunk = train_buf[:tokens_per_step]
                train_buf = train_buf[tokens_per_step:]
                train_batches.append(torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len))
        if len(train_batches) >= total_steps and len(val_batches) >= val_steps:
            break

    if len(train_batches) < total_steps:
        raise RuntimeError(f"Dataset exhausted before collecting {total_steps} train batches (got {len(train_batches)}).")
    if not val_batches:
        raise RuntimeError("Dataset exhausted without producing any validation batches.")
    return train_batches, val_batches


def _extract_ce_loss(out, fallback_loss: torch.Tensor) -> float:
    if isinstance(out, tuple) and len(out) > 2 and isinstance(out[2], dict) and "ce_loss" in out[2]:
        return float(out[2]["ce_loss"].item())
    return float(fallback_loss.item())


def _extract_aux_loss(out, total_loss: torch.Tensor, ce_loss: float) -> float:
    if isinstance(out, tuple) and len(out) > 2 and isinstance(out[2], dict) and "aux_loss" in out[2]:
        return float(out[2]["aux_loss"].item())
    return max(0.0, float(total_loss.item()) - ce_loss)


def evaluate_model(model: nn.Module, val_batches: list[torch.Tensor], device: torch.device) -> tuple[float, float]:
    model.eval()
    total_ce_loss = 0.0
    total_valid_tokens = 0

    mod_modules = [m for m in model.modules() if type(m).__name__ == "MoDWrapper"]
    mod_active_counts = [0, 0]
    hooks = []
    if mod_modules:
        def _mod_hook(mod, inputs):
            if not inputs:
                return
            x = inputs[0]
            if hasattr(mod, "router") and hasattr(mod, "ema_threshold"):
                with torch.no_grad():
                    score = torch.sigmoid(mod.router(x)).squeeze(-1)
                    mask = score >= mod.ema_threshold
                    mod_active_counts[0] += int(mask.sum().item())
                    mod_active_counts[1] += int(mask.numel())

        for m in mod_modules:
            hooks.append(m.register_forward_pre_hook(_mod_hook))

    try:
        with torch.no_grad():
            for batch in val_batches:
                b = batch.to(device)
                out = model(b, labels=b)
                logits = out[0] if isinstance(out, tuple) else out
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = b[:, 1:].contiguous()
                valid_tokens = int((shift_labels != -100).sum().item())
                if valid_tokens > 0:
                    ce_sum = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    total_ce_loss += float(ce_sum.item())
                    total_valid_tokens += valid_tokens
    finally:
        for h in hooks:
            h.remove()

    val_ce_loss = total_ce_loss / max(1, total_valid_tokens)
    val_ppl = math.exp(min(20.0, val_ce_loss))
    if mod_modules:
        mod_routing_mode = "ema_threshold"
        mod_active_rate = f"{(mod_active_counts[0] / max(1, mod_active_counts[1])):.4f}"
    else:
        mod_routing_mode = "N/A"
        mod_active_rate = "N/A"
    print(f"mod_routing_mode={mod_routing_mode} mod_active_rate={mod_active_rate}")
    return val_ce_loss, val_ppl


def train_one_run(
    name: str,
    model: nn.Module,
    seed: int,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    lr: float,
    device: torch.device,
    log_file: Path | None,
) -> dict[str, float]:
    model = model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    last_ce_loss = 0.0
    last_aux_loss = 0.0
    last_total_loss = 0.0
    effective_tokens = 0
    for step, batch in enumerate(train_batches, start=1):
        b = batch.to(device)
        effective_tokens += int(b.numel())
        opt.zero_grad(set_to_none=True)
        out = model(b, labels=b)
        loss = out[1] if isinstance(out, tuple) else out.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        # Report pure cross-entropy, aux_loss, and total_loss separately.
        last_total_loss = float(loss.item())
        last_ce_loss = _extract_ce_loss(out, loss)
        last_aux_loss = _extract_aux_loss(out, loss, last_ce_loss)

        if log_file is not None:
            rec = {
                "model": name,
                "seed": seed,
                "step": step,
                "tokens": effective_tokens,
                "loss": last_ce_loss,
                "train_ce_loss": last_ce_loss,
                "train_aux_loss": last_aux_loss,
                "train_total_loss": last_total_loss,
            }
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    tokens_per_sec = effective_tokens / elapsed_s
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    val_loss, val_ppl = evaluate_model(model, val_batches, device)
    return {
        "train_loss": last_ce_loss,
        "train_ce_loss": last_ce_loss,
        "train_aux_loss": last_aux_loss,
        "train_total_loss": last_total_loss,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "effective_tokens": float(effective_tokens),
        "elapsed_s": elapsed_s,
        "tokens_per_sec": tokens_per_sec,
        "peak_vram_mb": peak_vram_mb,
    }


def run_dry_run(device: torch.device, vocab_size: int) -> None:
    model = WeaselLMModel().to(device)
    x = torch.randint(0, vocab_size, (2, 32), device=device)
    out = model(x, labels=x)
    loss = out[1] if isinstance(out, tuple) else out.sum()
    loss.backward()
    print(f"bench.py --dry-run OK on {device}: loss={loss.item():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="WeaselLM Wind-Tunnel Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 forward+backward step")
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated random seeds")
    parser.add_argument("--max_tokens", type=int, default=50_000_000, help="Fixed token budget")
    parser.add_argument("--batch_size", type=int, default=4, help="Micro-batch size")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length (scaled to ~2*d_proxy)")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic token stream (offline/fast)")
    parser.add_argument("--tokenizer", type=str, default=None, help="Optional HuggingFace AutoTokenizer name/path")
    parser.add_argument("--dataset", type=str, default="roneneldan/TinyStories", help="HuggingFace dataset name")
    parser.add_argument("--dataset_file", type=Path, default=None, help="Optional local .txt or .jsonl corpus path")
    parser.add_argument("--dataset_revision", type=str, default=None, help="Optional HuggingFace dataset revision")
    parser.add_argument("--log_jsonl", type=Path, default=None, help="Optional JSONL log path")
    args = parser.parse_args()

    baseline_spec = json.loads(Path("baseline_spec.json").read_text(encoding="utf-8"))
    vocab_size = int(baseline_spec["vocab_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dry_run:
        run_dry_run(device, vocab_size)
        return

    if args.synthetic:
        print("[SMOKE TEST ONLY] --synthetic uses random tokens; do NOT use for model capability ranking.")

    if args.log_jsonl is not None and args.log_jsonl.exists():
        args.log_jsonl.unlink()

    tokens_per_step = args.batch_size * args.seq_len
    total_steps = max(1, args.max_tokens // tokens_per_step)
    val_steps = max(4, min(16, total_steps))

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    proxy_runs: list[dict[str, float]] = []
    base_runs: list[dict[str, float]] = []

    proxy_body = _count_body_params(WeaselLMModel())
    for seed in seeds:
        train_batches, val_batches = _build_batches(
            vocab_size=vocab_size,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=seed,
            total_steps=total_steps,
            val_steps=val_steps,
            synthetic=args.synthetic,
            tokenizer_name=args.tokenizer,
            dataset_name=args.dataset,
            dataset_file=args.dataset_file,
            dataset_revision=args.dataset_revision,
        )
        val_hash = hashlib.sha256(b"".join(b.cpu().numpy().tobytes() for b in val_batches)).hexdigest()[:16]
        print(f"seed={seed} val_hash={val_hash}")

        _set_seed(seed)
        proxy_model = WeaselLMModel()
        p_res = train_one_run(
            "Proxy", proxy_model, seed, train_batches, val_batches, args.lr, device, args.log_jsonl
        )
        proxy_runs.append(p_res)

        _set_seed(seed)
        base_model = LlamaBaseline(
            vocab_size=vocab_size,
            d_model=int(baseline_spec["d_model"]),
            n_layers=int(baseline_spec["n_layers"]),
            n_heads=int(baseline_spec["n_heads"]),
            n_kv_heads=int(baseline_spec["n_kv_heads"]),
            ffn_mult=float(baseline_spec["ffn_mult"]),
        )
        b_res = train_one_run(
            "LlamaBaseline", base_model, seed, train_batches, val_batches, args.lr, device, args.log_jsonl
        )
        base_runs.append(b_res)

    def _fmt(vals: list[float]) -> str:
        mean = statistics.mean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{mean:.4f}+-{std:.4f}"

    print("\nModel | Body Params | FLOPs/tok | Val Loss (mean+-std) | Val PPL | Peak VRAM (MB) | Throughput (tok/s) | Effective Tokens | Elapsed (s)")
    print(
        f"Proxy | {proxy_body:,} | - | "
        f"{_fmt([r['val_loss'] for r in proxy_runs])} | "
        f"{statistics.mean([r['val_ppl'] for r in proxy_runs]):.2f} | "
        f"{max([r['peak_vram_mb'] for r in proxy_runs]):.1f} | "
        f"{statistics.mean([r['tokens_per_sec'] for r in proxy_runs]):.0f} | "
        f"{int(statistics.mean([r['effective_tokens'] for r in proxy_runs])):,} | "
        f"{statistics.mean([r['elapsed_s'] for r in proxy_runs]):.2f}"
    )
    print(
        f"LlamaBaseline | {baseline_spec['body_params']:,} | {baseline_spec['flops_per_token']:,} | "
        f"{_fmt([r['val_loss'] for r in base_runs])} | "
        f"{statistics.mean([r['val_ppl'] for r in base_runs]):.2f} | "
        f"{max([r['peak_vram_mb'] for r in base_runs]):.1f} | "
        f"{statistics.mean([r['tokens_per_sec'] for r in base_runs]):.0f} | "
        f"{int(statistics.mean([r['effective_tokens'] for r in base_runs])):,} | "
        f"{statistics.mean([r['elapsed_s'] for r in base_runs]):.2f}"
    )


if __name__ == "__main__":
    main()
