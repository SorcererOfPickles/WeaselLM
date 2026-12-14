"""Real training acceptance for a WeaselLM export: train -> checkpoint -> resume -> generate.

What this script does
=====================
It drives the *exported* model, never a hand-patched one:

1. Builds one of the app presets, optionally resizing only the **wind-tunnel proxy**
   block (``proxy_scale`` in ``architecture.json``) so the run lands in a target
   parameter range.  Model math, graph and subgraphs are untouched.
2. Calls ``weasellm.main.export_blueprint`` -- the same export the UI uses -- and
   imports ``wind_tunnel/model_proxy.py`` from the bundle.
3. Tokenises a real corpus with the byte-level fallback documented in
   ``bench.py.tmpl`` (UTF-8 bytes, ``eos=256``, ``vocab_size`` must be > 256), builds
   deterministic batches, and trains with AdamW + grad-clip exactly like ``bench.py``.
4. Saves an optimizer-inclusive checkpoint mid-run, reloads it, re-measures the loss on
   the boundary batch (must match bit-for-bit), and continues.  Loss continuity is
   therefore a measurement, not a claim.
5. Optionally samples tokens autoregressively from the trained weights.

Every number needed for the acceptance report is written to ``<out>/run_report.json``,
and every step to ``<out>/train_log.jsonl``.

Usage
=====
    # train the bundle another worker exported (no re-export, no edits):
    python scripts/train_accept.py --bundle-dir rc1-artifacts/bundle \
        --corpus build/corpus/tinystories_2mb.txt --device cuda:0 --dtype bf16 \
        --steps 300 --resume-at 200 --batch-size 8 --seq-len 256 --out build/train_accept/runA

    # or export a preset here first (proxy dims only):
    python scripts/train_accept.py --preset llama --d-model 384 --n-heads 6 \
        --n-kv-heads 2 --vocab-size 512 --layer-ratio 0.25 \
        --corpus build/corpus/tinystories_2mb.txt \
        --device cuda:0 --dtype bf16 --steps 300 --resume-at 200 \
        --batch-size 8 --seq-len 256 --lr 3e-4 \
        --out build/train_accept/runA --name A-llama-4070-bf16 --generate 160

Precision policy: bf16 is used where it is *native* (sm_80+, i.e. the RTX 4070).
sm_70 (V100) has no native bf16, so ``--dtype bf16`` there is refused and downgraded to
fp16 with an explicit WARNING line -- never a silent cast.  ``--dtype auto`` picks bf16
only when native, else fp16, and says which one it chose.

CPU fallback: ``--device cpu`` runs the identical code path in fp32 (``--dtype auto``
resolves to fp32 there); peak VRAM is then reported as 0 and the report says so.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/train_accept.py`
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from weasellm.main import export_blueprint  # noqa: E402
from weasellm.presets import (  # noqa: E402
    build_llama_preset,
    build_moe_preset,
    build_photon_mod_loop_preset,
    build_photon_preset,
)
from weasellm.schema import ArchBlueprint  # noqa: E402

PRESETS = {
    "llama": build_llama_preset,
    "photon": build_photon_preset,
    "photon_mod_loop": build_photon_mod_loop_preset,
    "moe": build_moe_preset,
}

#: Byte-level tokenizer: ids 0..255 are raw UTF-8 bytes (the documented fallback in
#: ``bench.py.tmpl::_build_tokenizer``); 256 is EOS, so the vocab must be wider than 256.
EOS_ID = 256
DOC_SEP = "<|endoftext|>"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_params(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    # Role-based (never name-based): a hand-built project names its embedding
    # ``tokenembedding_1`` or anything else; the generated SEMANTICS still marks it.
    if hasattr(model, "count_params_by_role"):
        try:
            by_role = model.count_params_by_role()
            return total, int(by_role.get("body", 0))
        except Exception:  # noqa: BLE001 - fall back to the legacy name heuristic
            pass
    body = sum(
        p.numel() for n, p in model.named_parameters()
        if not any(k in n for k in ("embed", "lm_head", "head"))
    )
    return total, body


def _sm_label(device: torch.device) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm_{major}{minor}"


def _resolve_dtype(requested: str, device: torch.device) -> tuple[torch.dtype | None, str, str]:
    """Return (autocast dtype, reason, fallback note or "").

    sm_70 (V100) has no native bf16, so a bf16 request there is **refused and
    downgraded to fp16 with an explicit log line** -- never silently treated as bf16
    (or as fp16 without saying so).  The same rule applies on CPU.
    """
    if requested == "fp32":
        return None, "fp32 (no autocast, requested)", ""
    if device.type != "cuda":
        note = (
            f"{requested} requires CUDA; falling back to fp32 on CPU"
            if requested in ("bf16", "fp16") else ""
        )
        if note:
            print(f"[train_accept] WARNING: {note}")
        return None, "fp32 (CPU: no fp16/bf16 autocast)", note
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    if requested == "bf16":
        if not native_bf16:
            note = (
                f"bf16 unsupported on {_sm_label(device)} "
                f"({torch.cuda.get_device_name(device)}), falling back to fp16"
            )
            print(f"[train_accept] WARNING: {note}")
            return torch.float16, "fp16 autocast (downgraded from bf16)", note
        return torch.bfloat16, "bf16 autocast (native bf16 on this device)", ""
    if requested == "fp16":
        return torch.float16, "fp16 autocast (requested)", ""
    # auto
    if native_bf16:
        return torch.bfloat16, "bf16 autocast (auto: native bf16 available)", ""
    return (torch.float16, "fp16 autocast (auto: no native bf16 on "
            f"{_sm_label(device)}, so fp16)", "")


@contextlib.contextmanager
def _autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is not None and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=dtype):
            yield
    else:
        yield


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# Blueprint + export
# ---------------------------------------------------------------------------
def build_blueprint(args) -> ArchBlueprint:
    bp = PRESETS[args.preset]()
    ps = bp.global_config.proxy_scale
    for flag, field in (
        ("d_model", "d_model"),
        ("n_heads", "n_heads"),
        ("n_kv_heads", "n_kv_heads"),
        ("vocab_size", "vocab_size"),
        ("layer_ratio", "layer_ratio"),
    ):
        value = getattr(args, flag, None)
        if value is not None:
            setattr(ps, field, value)
    if ps.vocab_size <= EOS_ID:
        raise SystemExit(
            f"train_accept: proxy vocab_size={ps.vocab_size} <= {EOS_ID}; the byte-level "
            "tokenizer needs vocab_size > 256."
        )
    if ps.d_model % max(1, ps.n_heads) != 0:
        raise SystemExit(
            f"train_accept: d_model={ps.d_model} is not divisible by n_heads={ps.n_heads}."
        )
    if args.mod_capacity is not None:
        cap = float(args.mod_capacity)
        if not (0.0 < cap <= 1.0):
            raise SystemExit("train_accept: --mod-capacity must be in (0, 1].")
        touched = []
        for node in bp.graph.nodes:
            if node.type == "Repeat":
                node.params["mod_capacity"] = cap
                node.params["mod_scope"] = "ffn_only"
                touched.append(node.id)
        if not touched:
            raise SystemExit("train_accept: --mod-capacity found no Repeat node to wrap.")
        print(f"[train_accept] mod_capacity={cap} (ffn_only) applied to Repeat nodes: {touched}")
    return bp


def export_and_import(bp: ArchBlueprint, out_dir: Path) -> tuple[Path, str, dict]:
    """Export the bundle with the app's exporter and import its model_proxy.py."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    export_blueprint(bp, out_dir)
    model_py = out_dir / "wind_tunnel" / "model_proxy.py"
    if not model_py.exists():
        raise SystemExit(f"train_accept: exporter did not write {model_py}")
    spec = importlib.util.spec_from_file_location("weasel_export_model_proxy", model_py)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    if not hasattr(module, "WeaselLMModel"):
        raise SystemExit(f"train_accept: {model_py} has no WeaselLMModel class")
    return model_py, _sha256_bytes(model_py.read_bytes()), module


def import_model_py(model_py: Path):
    """Import a generated ``model_proxy.py`` / ``model.py`` by path and return its class."""
    model_py = Path(model_py)
    if not model_py.exists():
        raise SystemExit(f"train_accept: no such model file: {model_py}")
    spec = importlib.util.spec_from_file_location(
        f"weasel_bundle_model_{abs(hash(str(model_py))) & 0xFFFFFF}", model_py
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    if not hasattr(module, "WeaselLMModel"):
        raise SystemExit(f"train_accept: {model_py} has no WeaselLMModel class")
    return module


def resolve_bundle(bundle_dir: Path, which: str = "auto") -> dict:
    """Locate the pieces of an existing export bundle (e.g. the cross-worker artifact).

    Accepts the bundle root (with ``wind_tunnel/`` + ``full_model/``), a ``wind_tunnel``
    dir, or any dir containing ``model_proxy.py``.  ``which`` selects the *full* exported
    model (``full_model/model.py``, the architecture the blueprint really describes) or
    the *wind-tunnel proxy* (``wind_tunnel/model_proxy.py``, the downscaled one).  Every
    file is hashed and matched against the bundle's own MANIFEST -- never edited.
    """
    root = Path(bundle_dir)
    if not root.exists():
        raise SystemExit(f"train_accept: --bundle-dir {root} does not exist")
    full = [root / "full_model" / "model.py", root / "model.py"]
    proxy = [root / "wind_tunnel" / "model_proxy.py", root / "model_proxy.py"]
    order = {"full": full + proxy, "proxy": proxy + full, "auto": full + proxy}[which]
    model_py = next((p for p in order if p.exists()), None)
    if model_py is None:
        raise SystemExit(
            f"train_accept: no model_proxy.py / model.py under {root} "
            f"(looked at {[str(c) for c in full + proxy]})"
        )
    selected = "full" if "full_model" in model_py.parts or model_py.name == "model.py" else "proxy"
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        files.append({
            "path": str(path.relative_to(root)).replace("\\", "/"),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    by_path = {f["path"]: f["sha256"] for f in files}
    manifest_path = root / "MANIFEST.json"
    manifest = None
    if manifest_path.exists():
        # MANIFEST.json is UTF-8; never rely on the host locale codec here.
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared = (manifest or {}).get("files") or {}
    mismatched = [rel for rel, want in declared.items() if by_path.get(rel) != want]
    manifest_sha_file = root / "MANIFEST.sha256"
    hash_check = {
        "declared": len(declared),
        "verified": len(declared) - len(mismatched),
        "mismatched": mismatched,
        "manifest_sha256_matches": (
            manifest_sha_file.read_text(encoding="utf-8").strip() == _sha256_file(manifest_path)
            if manifest_sha_file.exists() and manifest_path.exists() else None
        ),
    }
    return {
        "root": str(root),
        "which": selected,
        "model_py": str(model_py),
        "model_py_sha256": _sha256_file(model_py),
        "files": files,
        "manifest": manifest,
        "manifest_sha256": (_sha256_file(manifest_path) if manifest_path.exists() else None),
        "hash_check": hash_check,
    }


def _canonical_blueprint_hash(arch_path: Path) -> str | None:
    """`weasellm.ui.state.blueprint_hash` of the bundle's architecture.json.

    That is the hash the GUI shows for a blueprint; the raw file SHA-256 of the same JSON
    is a different value, so the report records both.
    """
    try:
        from weasellm.schema import ArchBlueprint
        from weasellm.ui.state import blueprint_hash
        if not arch_path.exists():
            return None
        bp = ArchBlueprint.model_validate_json(arch_path.read_text(encoding="utf-8"))
        return blueprint_hash(bp)
    except Exception:  # noqa: BLE001 - provenance nice-to-have, not an acceptance gate
        return None


def bundle_proxy_scale(bundle: dict) -> dict | None:
    """Read ``proxy_scale`` out of the bundle's config.json, when the exporter wrote it."""
    root = Path(bundle["root"])
    for candidate in (root / "full_model" / "config.json", root / "config.json"):
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8")).get("proxy_scale")
            except Exception:  # noqa: BLE001 - config is context only
                return None
    return None


# ---------------------------------------------------------------------------
# Corpus + tokenizer
# ---------------------------------------------------------------------------
def read_docs(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if DOC_SEP in text:
        docs = [d.strip("\n") for d in text.split(DOC_SEP)]
    else:  # plain text: one document per blank line, else one document overall
        docs = [d for d in text.split("\n\n")] if "\n\n" in text else [text]
    return [d for d in docs if d.strip()]


def tokenise_corpus(path: Path, vocab_size: int) -> tuple[np.ndarray, int]:
    """UTF-8 byte tokens, one EOS after every document (byte-level fallback)."""
    docs = read_docs(path)
    if not docs:
        raise SystemExit(f"train_accept: corpus {path} produced no documents")
    parts: list[np.ndarray] = []
    for doc in docs:
        raw = np.frombuffer(doc.encode("utf-8"), dtype=np.uint8).astype(np.int32)
        parts.append(raw)
        parts.append(np.array([EOS_ID], dtype=np.int32))
    tokens = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
    if tokens.max(initial=0) >= vocab_size:
        raise SystemExit(
            f"train_accept: token id {int(tokens.max())} >= vocab_size {vocab_size}"
        )
    return tokens, len(docs)


class Batches:
    """Deterministic fixed batch stream: step -> [batch, seq] slice of the token stream.

    Batch order is a seeded permutation of the available non-overlapping windows, so
    the stream at step N is identical in the first run and in a resumed run (the
    checkpoint stores ``seed``/``batches`` and both are re-validated before resuming).
    """

    def __init__(self, tokens: torch.Tensor, batch_size: int, seq_len: int, seed: int) -> None:
        self.per_step = batch_size * seq_len
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.tokens = tokens
        self.n_batches = int(tokens.numel() // self.per_step)
        if self.n_batches == 0:
            raise SystemExit("train_accept: token stream is shorter than one batch")
        gen = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(self.n_batches, generator=gen)

    def get(self, step: int) -> torch.Tensor:
        idx = int(self.order[(step - 1) % self.n_batches])
        chunk = self.tokens[idx * self.per_step:(idx + 1) * self.per_step]
        return chunk.view(self.batch_size, self.seq_len)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def validate(model, val_batches: list[torch.Tensor], device: torch.device,
             dtype: torch.dtype | None) -> dict[str, float]:
    model.eval()
    total_ce, total_tokens = 0.0, 0
    vocab = int(model.vocabulary())  # role-based: never assume the embedding node is named "embed"
    with torch.no_grad(), _autocast(device, dtype):
        for batch in val_batches:
            b = batch.to(device)
            logits = model(b)
            logits = logits[0] if isinstance(logits, tuple) else logits
            ce_sum = F.cross_entropy(
                logits[:, :-1].reshape(-1, vocab), b[:, 1:].reshape(-1), reduction="sum"
            )
            total_ce += float(ce_sum)
            total_tokens += int(b[:, 1:].numel())
    model.train()
    ce = total_ce / max(1, total_tokens)
    return {"ce": ce, "ppl": math.exp(min(20.0, ce)), "tokens": total_tokens}


def probe_loss(model, batch: torch.Tensor, device: torch.device,
               dtype: torch.dtype | None) -> float:
    """Loss on one fixed batch in train mode, no grad: must be identical after resume."""
    was_training = model.training
    model.train()
    with torch.no_grad(), _autocast(device, dtype):
        b = batch.to(device)
        out = model(b, labels=b)
        loss = out[1] if isinstance(out, tuple) else out
        value = float(loss.item())
    if not was_training:
        model.eval()
    return value


def _extract(out, key: str) -> float | None:
    if isinstance(out, tuple) and len(out) > 2 and isinstance(out[2], dict):
        value = out[2].get(key)
        if isinstance(value, torch.Tensor):
            return float(value.item())
    return None


# ---------------------------------------------------------------------------
# Train / resume / generate
# ---------------------------------------------------------------------------
def train_range(
    model,
    opt,
    batches: Batches,
    device: torch.device,
    dtype: torch.dtype | None,
    start_step: int,
    end_step: int,
    lr: float,
    log_every: int,
    log_fh,
    stop_on_nonfinite: bool = True,
) -> dict:
    """Train steps start_step+1 .. end_step; returns the phase metrics."""
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    first_loss = None
    last = {}
    nonfinite = 0
    tokens_seen = 0
    gn_first = gn_max = None
    curve: list[dict] = []
    steps_run = 0
    for step in range(start_step + 1, end_step + 1):
        batch = batches.get(step).to(device)
        if int((batch[:, 1:] != -100).sum().item()) == 0:
            # No supervised next-token target: zero differentiable loss, so no
            # optimizer step and no token accounting for this batch.
            continue
        tk = int(batch.numel())
        tokens_seen += tk
        opt.zero_grad(set_to_none=True)
        with _autocast(device, dtype):
            out = model(batch, labels=batch)
        loss = out[1] if isinstance(out, tuple) else out
        ce = _extract(out, "ce_loss")
        aux = _extract(out, "aux_loss")
        total = float(loss.item())
        loss.backward()
        # clip_grad_norm_ returns the norm *before* clipping, so this is an honest
        # grad-norm measurement even though the update itself is clipped at 1.0.
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        steps_run += 1

        rec = {
            "step": step,
            "loss": total,
            "ce_loss": ce,
            "aux_loss": aux,
            "grad_norm": gn,
            "lr": lr,
            "tokens": tk,
        }
        finite = math.isfinite(total) and math.isfinite(gn)
        if first_loss is None:
            first_loss = total
            gn_first = gn
        gn_max = gn if gn_max is None else max(gn_max, gn)
        last = rec
        if log_fh is not None:
            log_fh.write(json.dumps(rec) + "\n")
        if step % log_every == 0 or step == end_step or not finite:
            curve.append({k: rec[k] for k in ("step", "ce_loss", "loss", "grad_norm")})
            print(
                f"[train_accept] step {step:4d} | ce {rec['ce_loss']:.4f} | total {total:.4f} "
                f"| grad_norm {gn:.3f}"
                if rec["ce_loss"] is not None else
                f"[train_accept] step {step:4d} | loss {total:.4f} | grad_norm {gn:.3f}"
            )
        if not finite:
            nonfinite += 1
            print(f"[train_accept] !! non-finite at step {step}: loss={total} grad_norm={gn}")
            if stop_on_nonfinite:
                # Weights are already poisoned; continuing would only burn time and
                # bury the evidence under more NaNs.
                print("[train_accept] aborting phase: non-finite loss/gradient "
                      "(--no-stop-on-nonfinite keeps going)")
                break
    _sync(device)
    elapsed = max(1e-9, time.perf_counter() - t0)
    peak = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    return {
        "start_step": start_step,
        "end_step": end_step,
        "steps_run": steps_run,
        "aborted": steps_run < (end_step - start_step),
        "first_loss": first_loss,
        "last": last,
        "first_grad_norm": gn_first,
        "max_grad_norm": gn_max,
        "nonfinite_steps": nonfinite,
        "tokens": tokens_seen,
        "elapsed_s": elapsed,
        "tokens_per_sec": tokens_seen / elapsed,
        "peak_vram_mb": peak,
        "curve": curve,
    }


def save_checkpoint(path: Path, model, opt, step: int, tokens: int, cfg: dict,
                    probe: float | None) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "tokens": tokens,
        "probe_loss_next_step": probe,
        "config": cfg,
        "saved_at": time.time(),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def generate(model, prompt: str, device: torch.device, dtype: torch.dtype | None,
             max_new_tokens: int = 160, temperature: float = 0.9, top_k: int = 40,
             seed: int = 0, eos_id: int = EOS_ID) -> dict:
    model.eval()
    vocab = int(model.vocabulary())  # role-based: never assume the embedding node is named "embed"
    ids = torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long, device=device).unsqueeze(0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out_ids: list[int] = []
    stopped = "max_new_tokens"
    for _ in range(max_new_tokens):
        with _autocast(device, dtype):
            logits = model(ids)
        logits = logits[0] if isinstance(logits, tuple) else logits
        next_logits = logits[0, -1].float()
        if temperature > 0:
            next_logits = next_logits / temperature
            if top_k and top_k < vocab:
                top_v, top_i = torch.topk(next_logits, top_k)
                probs = torch.softmax(top_v, dim=-1)
                pick = int(torch.multinomial(probs.cpu(), 1, generator=gen))
                token = int(top_i[pick])
            else:
                token = int(torch.multinomial(torch.softmax(next_logits, -1).cpu(), 1, generator=gen))
        else:
            token = int(torch.argmax(next_logits))
        out_ids.append(token)
        ids = torch.cat([ids, torch.tensor([[token]], dtype=torch.long, device=device)], dim=1)
        if token == eos_id:
            stopped = "eos"
            break
    model.train()
    text = bytes(t if 0 <= t < 256 else 63 for t in out_ids).decode("utf-8", errors="replace")
    return {
        "prompt": prompt,
        "prompt_tokens": len(prompt.encode("utf-8")),
        "new_tokens": len(out_ids),
        "token_ids_head": out_ids[:40],
        "text": text,
        "stopped": stopped,
        "temperature": temperature,
        "top_k": top_k,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="llama")
    parser.add_argument("--name", default=None, help="run label used in the report")
    parser.add_argument("--out", type=Path, required=True, help="output dir for bundle+ckpt+report")
    parser.add_argument("--bundle-dir", dest="bundle_dir", type=Path, default=None,
                        help="train an EXISTING export bundle (e.g. rc1-artifacts/bundle) instead "
                             "of exporting a preset here; proxy dims are then whatever it contains")
    parser.add_argument("--bundle-model", dest="bundle_model", choices=["auto", "full", "proxy"],
                        default="auto",
                        help="which model file of the bundle to train: 'full' = "
                             "full_model/model.py (the exported architecture), 'proxy' = "
                             "wind_tunnel/model_proxy.py (wind-tunnel downscale); "
                             "'auto' prefers full")
    # proxy dims (only the wind-tunnel proxy block is touched)
    parser.add_argument("--d-model", dest="d_model", type=int, default=None)
    parser.add_argument("--n-heads", dest="n_heads", type=int, default=None)
    parser.add_argument("--n-kv-heads", dest="n_kv_heads", type=int, default=None)
    parser.add_argument("--vocab-size", dest="vocab_size", type=int, default=None)
    parser.add_argument("--layer-ratio", dest="layer_ratio", type=float, default=None)
    parser.add_argument("--mod-capacity", dest="mod_capacity", type=float, default=None,
                        help="wrap the root Repeat(s) in MoD at this capacity (ffn_only)")
    # data / optimisation
    parser.add_argument("--corpus", type=Path, required=True, help="local .txt corpus")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--resume-at", dest="resume_at", type=int, default=0,
                        help="save a checkpoint after this many steps and resume from it")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--generate", type=int, default=0, help="max new tokens to sample")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--stop-on-nonfinite", action=argparse.BooleanOptionalAction, default=True,
                        help="stop a phase at the first non-finite loss/gradient (default: on)")
    args = parser.parse_args(argv)

    out_dir = args.out if args.out.is_absolute() else (Path.cwd() / args.out)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.resume_at and not (0 < args.resume_at < args.steps):
        raise SystemExit("train_accept: --resume-at must be in (0, steps)")
    if args.seq_len % 16 != 0:
        print(f"[train_accept] note: seq_len={args.seq_len} is not a multiple of 16 "
              "(PHOTON chunks are size 4, so multiples of 16 avoid padding)")

    device = torch.device(args.device)
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.set_device(idx)
        device = torch.device(f"cuda:{idx}")
    autocast_dtype, dtype_reason, dtype_fallback = _resolve_dtype(args.dtype, device)

    # ---- corpus ----------------------------------------------------------
    corpus = args.corpus if args.corpus.is_absolute() else (Path.cwd() / args.corpus)
    if not corpus.exists():
        raise SystemExit(f"train_accept: corpus not found: {corpus} (see scripts/fetch_corpus.py)")
    corpus_sha = _sha256_file(corpus)

    # ---- model: an existing bundle, or a preset export -------------------
    size_overrides = {
        k: getattr(args, k) for k in
        ("d_model", "n_heads", "n_kv_heads", "vocab_size", "layer_ratio", "mod_capacity")
        if getattr(args, k) is not None
    }
    bundle = None
    canonical_sha: str | None = None
    if args.bundle_dir is not None:
        if size_overrides:
            raise SystemExit(
                "train_accept: --bundle-dir trains the bundle exactly as exported; "
                f"refusing to apply proxy overrides {sorted(size_overrides)} "
                "(that would mean re-exporting / editing generated code)."
            )
        bundle = resolve_bundle(args.bundle_dir, args.bundle_model)
        model_py = Path(bundle["model_py"])
        model_py_sha = bundle["model_py_sha256"]
        module = import_model_py(model_py)
        export_s = 0.0
        proxy_scale = bundle_proxy_scale(bundle)
        blueprint_sha = next(
            (f["sha256"] for f in bundle["files"] if f["path"].endswith("architecture.json")),
            bundle["manifest_sha256"] or "",
        )
        check = bundle["hash_check"]
        print(f"[train_accept] using EXISTING bundle {model_py} ({bundle['which']} model) "
              f"sha256={model_py_sha[:16]} | {len(bundle['files'])} files, "
              f"MANIFEST hashes {check['verified']}/{check['declared']} verified"
              f"{', MANIFEST.sha256 matches' if check['manifest_sha256_matches'] else ''}")
        canonical_sha = _canonical_blueprint_hash(Path(bundle["root"]) / "architecture.json")
        if canonical_sha:
            print(f"[train_accept] canonical blueprint hash (weasellm.ui.state.blueprint_hash): "
                  f"{canonical_sha}")
    else:
        bp = build_blueprint(args)
        t_export = time.perf_counter()
        model_py, model_py_sha, module = export_and_import(bp, out_dir / "export")
        export_s = time.perf_counter() - t_export
        blueprint_sha = _sha256_bytes(
            (out_dir / "export" / "architecture.json").read_bytes()
        )
        proxy_scale = bp.global_config.proxy_scale.model_dump()
        canonical_sha = _canonical_blueprint_hash(out_dir / "export" / "architecture.json")

    torch.manual_seed(args.seed)
    model = module.WeaselLMModel().to(device)
    total_params, body_params = _count_params(model)
    vocab = int(model.vocabulary())  # role-based: never assume the embedding node is named "embed"
    cfg = {
        "preset": args.preset,
        "proxy_scale": proxy_scale,
        "vocab_size": vocab,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "lr": args.lr,
        "seed": args.seed,
        "corpus_sha256": corpus_sha,
        "model_py_sha256": model_py_sha,
        "blueprint_sha256": blueprint_sha,
        "blueprint_canonical_sha256": canonical_sha,
        # Runtime RoPE base overrides live in model state_dict metadata; keep the
        # effective per-module bases next to the rest of the checkpoint config too.
        "rope_bases": model.rope_bases() if hasattr(model, "rope_bases") else {},
    }

    # ---- tokenise + split ------------------------------------------------
    t_tok = time.perf_counter()
    tokens_np, n_docs = tokenise_corpus(corpus, vocab)
    tokenise_s = time.perf_counter() - t_tok
    tokens = torch.from_numpy(tokens_np.astype(np.int64))
    per_step = args.batch_size * args.seq_len
    val_tokens = min(max(8 * per_step, tokens.numel() // 50), 400_000)
    val_tokens = (val_tokens // per_step) * per_step
    if tokens.numel() - val_tokens < 8 * per_step:
        raise SystemExit("train_accept: corpus is too small for a train/val split")
    train_tokens = tokens[: tokens.numel() - val_tokens]
    val_stream = tokens[tokens.numel() - val_tokens:]
    batches = Batches(train_tokens, args.batch_size, args.seq_len, args.seed)
    val_batches = [
        val_stream[i * per_step:(i + 1) * per_step].view(args.batch_size, args.seq_len)
        for i in range(min(args.val_batches, val_tokens // per_step))
    ]

    print(
        f"[train_accept] {args.name or args.preset} | "
        f"{'bundle' if bundle is not None else args.preset + ' proxy'} "
        f"{total_params:,} params (body {body_params:,}) | vocab {vocab} | dtype {dtype_reason} "
        f"| corpus {corpus.name} {corpus.stat().st_size:,} B / {n_docs:,} docs / "
        f"{tokens.numel():,} tokens"
    )
    print(f"[train_accept] export {export_s:.1f}s | tokenise {tokenise_s:.1f}s | "
          f"train windows {batches.n_batches:,} | val batches {len(val_batches)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    log_path = out_dir / "train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    t0 = time.perf_counter()
    phases: list[dict] = []
    resume_evidence: dict = {"requested_at": args.resume_at or None}

    with log_path.open("a", encoding="utf-8") as log_fh:
        if args.resume_at:
            phase1 = train_range(
                model, opt, batches, device, autocast_dtype,
                0, args.resume_at, args.lr, args.log_every, log_fh,
                args.stop_on_nonfinite,
            )
            phases.append(phase1)
            boundary_probe = probe_loss(model, batches.get(args.resume_at + 1), device, autocast_dtype)
            ckpt_path = out_dir / "ckpt.pt"
            save_checkpoint(ckpt_path, model, opt, args.resume_at,
                            phase1["tokens"], cfg, boundary_probe)
            print(f"[train_accept] checkpoint saved at step {args.resume_at} -> {ckpt_path} "
                  f"({ckpt_path.stat().st_size / 1e6:.1f} MB), boundary probe loss {boundary_probe:.6f}")

            # Fresh objects: the resume path must not inherit anything from phase 1's
            # live model/optimizer, otherwise this would test nothing.
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
            payload = torch.load(ckpt_path, map_location=device, weights_only=False)
            if payload["config"]["corpus_sha256"] != corpus_sha:
                raise SystemExit("train_accept: checkpoint was trained on a different corpus")
            for key in ("batch_size", "seq_len", "vocab_size", "seed", "model_py_sha256"):
                if payload["config"][key] != cfg[key]:
                    raise SystemExit(
                        f"train_accept: checkpoint {key}={payload['config'][key]} != {cfg[key]}"
                    )
            model = module.WeaselLMModel().to(device)
            model.load_state_dict(payload["model"], strict=True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
            opt.load_state_dict(payload["optimizer"])
            probe_after = probe_loss(model, batches.get(args.resume_at + 1), device, autocast_dtype)
            resume_evidence.update({
                "checkpoint": str(ckpt_path),
                "step": args.resume_at,
                "optimizer_state_restored": True,
                "probe_before_save": boundary_probe,
                "probe_after_load": probe_after,
                "probe_abs_delta": abs(probe_after - boundary_probe),
                "probe_bit_identical": probe_after == boundary_probe,
            })
            print(f"[train_accept] resumed: probe {boundary_probe:.6f} -> {probe_after:.6f} "
                  f"(|delta| {abs(probe_after - boundary_probe):.3e})")
            phase2 = train_range(
                model, opt, batches, device, autocast_dtype,
                args.resume_at, args.steps, args.lr, args.log_every, log_fh,
                args.stop_on_nonfinite,
            )
            phases.append(phase2)
            resume_evidence.update({
                "first_loss_after_resume": phase2["first_loss"],
                "first_loss_vs_probe_delta": (
                    None if phase2["first_loss"] is None
                    else abs(phase2["first_loss"] - probe_after)
                ),
                "last_loss_before_resume": phase1["last"].get("loss"),
                "last_loss_after_resume": phase2["last"].get("loss"),
            })
            final_model = model
            final_opt = opt
            total_tokens = phase1["tokens"] + phase2["tokens"]
            elapsed = phase1["elapsed_s"] + phase2["elapsed_s"]
            peak_vram = max(phase1["peak_vram_mb"], phase2["peak_vram_mb"])
            nonfinite = phase1["nonfinite_steps"] + phase2["nonfinite_steps"]
        else:
            phase1 = train_range(
                model, opt, batches, device, autocast_dtype,
                0, args.steps, args.lr, args.log_every, log_fh,
                args.stop_on_nonfinite,
            )
            phases.append(phase1)
            save_checkpoint(out_dir / "ckpt-final.pt", model, opt, args.steps,
                            phase1["tokens"], cfg, None)
            final_model, final_opt = model, opt
            total_tokens = phase1["tokens"]
            elapsed = phase1["elapsed_s"]
            peak_vram = phase1["peak_vram_mb"]
            nonfinite = phase1["nonfinite_steps"]

    t_all = time.perf_counter() - t0
    final_ckpt = out_dir / ("ckpt.pt" if args.resume_at else "ckpt-final.pt")
    if args.resume_at:
        save_checkpoint(out_dir / "ckpt-final.pt", final_model, final_opt, args.steps,
                        total_tokens, cfg, None)
        final_ckpt = out_dir / "ckpt-final.pt"

    final_val = validate(final_model, val_batches, device, autocast_dtype)

    generation = None
    if args.generate > 0:
        generation = generate(
            final_model, args.prompt, device, autocast_dtype,
            max_new_tokens=args.generate, seed=args.seed,
        )
        print("\n[train_accept] ---- generation ----")
        print(f"[train_accept] prompt: {generation['prompt']!r}")
        print(generation["text"])
        print(f"[train_accept] ---- {generation['new_tokens']} tokens, stop={generation['stopped']} "
              f"----\n")

    curve = [c for p in phases for c in p["curve"]]
    first_loss = next((p["first_loss"] for p in phases if p["first_loss"] is not None), None)
    last = phases[-1]["last"]
    report = {
        "run": {
            "name": args.name or args.preset,
            "preset": args.preset,
            "device": str(device),
            "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda"
                            else platform.processor() or "cpu"),
            "device_capability": (list(torch.cuda.get_device_capability(device))
                                  if device.type == "cuda" else None),
            "dtype_requested": args.dtype,
            "dtype_autocast": (str(autocast_dtype).replace("torch.", "") if autocast_dtype else "fp32"),
            "dtype_reason": dtype_reason,
            "dtype_fallback": dtype_fallback or None,
            "source": ("bundle" if bundle is not None else "preset-export"),
            "steps": args.steps,
            "resume_at": args.resume_at or None,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "seed": args.seed,
            "intended_dtype": str(autocast_dtype).replace("torch.", "") if autocast_dtype else "fp32",
        },
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
            "driver": _driver(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "model": {
            "total_params": total_params,
            "body_params": body_params,
            "vocab_size": vocab,
            "proxy_scale": proxy_scale,
            "model_py_sha256": model_py_sha,
            "blueprint_sha256": blueprint_sha,
            "blueprint_canonical_sha256": canonical_sha,
            "export_seconds": export_s,
            "model_py_path": str(model_py),
            "bundle": ({k: bundle[k] for k in
                        ("root", "which", "manifest_sha256", "manifest", "hash_check")}
                       if bundle is not None else None),
            "bundle_files": (bundle["files"] if bundle is not None else None),
        },
        "corpus": {
            "path": str(corpus),
            "sha256": corpus_sha,
            "bytes": corpus.stat().st_size,
            "documents": n_docs,
            "tokens": int(tokens.numel()),
            "train_tokens": int(train_tokens.numel()),
            "val_tokens": int(val_tokens),
            "tokenizer": "utf-8 byte level, eos=256",
            "tokenise_seconds": tokenise_s,
            "train_windows": batches.n_batches,
        },
        "train": {
            "total_tokens": total_tokens,
            "elapsed_s": elapsed,
            "wall_s_including_validation_and_ckpt": t_all,
            "tokens_per_sec": total_tokens / max(1e-9, elapsed),
            "peak_vram_mb": peak_vram,
            "first_loss": first_loss,
            "last_loss": last.get("loss"),
            "last_ce_loss": last.get("ce_loss"),
            "last_aux_loss": last.get("aux_loss"),
            "min_ce_loss": min((c["ce_loss"] for c in curve if c["ce_loss"] is not None),
                               default=None),
            "max_grad_norm": max(p["max_grad_norm"] or 0.0 for p in phases),
            "first_grad_norm": phases[0]["first_grad_norm"],
            "last_grad_norm": last.get("grad_norm"),
            "nonfinite_steps": nonfinite,
            "completed": all(not p["aborted"] for p in phases),
            "loss_curve": curve,
            "phases": [{k: v for k, v in p.items() if k != "curve"} for p in phases],
            "final_val_ce": final_val["ce"],
            "final_val_ppl": final_val["ppl"],
            "val_tokens": final_val["tokens"],
        },
        "resume": resume_evidence,
        "generation": generation,
        "verdict": {
            "loss_decreased": (last.get("loss") is not None and first_loss is not None
                               and last["loss"] < first_loss),
            "no_nonfinite": nonfinite == 0,
            "resume_continuous": (
                None if not args.resume_at else (
                    resume_evidence.get("probe_abs_delta") is not None
                    and resume_evidence["probe_abs_delta"] < 1e-9
                )
            ),
        },
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
    }

    (out_dir / "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[train_accept] {args.name or args.preset}: {total_params:,} params, "
        f"{total_tokens:,} tokens in {elapsed:.1f}s ({report['train']['tokens_per_sec']:.0f} tok/s), "
        f"peak VRAM {peak_vram:.1f} MB"
    )
    print(
        f"[train_accept] loss {first_loss if first_loss is None else round(first_loss, 4)} -> "
        f"{last.get('loss')} | val ce {final_val['ce']:.4f} (ppl {final_val['ppl']:.2f}) | "
        f"nonfinite {nonfinite} | report -> {out_dir / 'run_report.json'}"
    )
    return 0 if (nonfinite == 0 and (last.get("loss") is None or math.isfinite(last["loss"]))) else 1


def _driver() -> str | None:
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
        lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
        return lines[0] if lines else None
    except Exception:  # noqa: BLE001 - driver version is context, not a check
        return None


if __name__ == "__main__":
    raise SystemExit(main())
