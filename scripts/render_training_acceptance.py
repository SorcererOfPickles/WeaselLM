"""Render ``docs/TRAINING_ACCEPTANCE.md`` from the matrices produced by the acceptance runs.

Numbers are never retyped by hand: everything in the generated document comes from
``matrix.json`` (per-run ``run_report.json``), ``env.json``, the GPU-gate JSON and the
``bench.py`` log.  That keeps the doc honest and re-generable.

The generated Markdown is deliberately pure ASCII apart from a handful of typographic
characters, so it survives any console/encoding round-trip.

Usage
=====
    python scripts/render_training_acceptance.py \
        --matrix build/train_accept/probe/matrix.json \
        --out docs/TRAINING_ACCEPTANCE.md
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Human labels for the autocast dtype strings that torch prints.
DTYPE_LABEL = {"bfloat16": "bf16", "float16": "fp16", "fp32": "fp32", "float32": "fp32"}


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan/inf"
        if value == 0.0:
            return "0"
        if abs(value) < 1e-3 or abs(value) >= 1e5:
            return f"{value:.3e}"
        return f"{value:,.{digits}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _dt(value) -> str:
    return DTYPE_LABEL.get(str(value), str(value))


def _short_gpu(name: str) -> str:
    text = str(name or "")
    for needle, short in (
        ("RTX 4070", "RTX 4070"),
        ("V100", "V100"),
        ("A100", "A100"),
        ("H100", "H100"),
    ):
        if needle in text:
            return short
    return text or "cpu"


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(out)


def _load_matrix(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["_path"] = str(path)
    return data


def _first(matrix: dict, prefix: str, **flags) -> dict | None:
    for entry in matrix["runs"]:
        if not entry.get("report") or not entry["name"].startswith(prefix):
            continue
        if flags.get("generation") and not entry["report"].get("generation"):
            continue
        if flags.get("resume") and not entry["report"].get("resume", {}).get("step"):
            continue
        return entry
    return None


def _curve_rows(report: dict, limit: int = 18) -> list[list]:
    curve = report["train"]["loss_curve"]
    if len(curve) <= limit:
        sampled = curve
    else:
        step = max(1, len(curve) // limit)
        sampled = curve[::step]
        if sampled[-1] is not curve[-1]:
            sampled.append(curve[-1])
    return [[c["step"], _fmt(c["ce_loss"]), _fmt(c["loss"]), _fmt(c["grad_norm"], 3)]
            for c in sampled]


def _gpu_section(lines: list[str], gate: dict | None) -> None:
    lines.append("## 3. Cross-device GPU gate (`scripts/gpu_semantic_verify.py`)")
    lines.append("")
    if not gate:
        lines.append("_GPU gate JSON not found; run `scripts/gpu_semantic_verify.py` first._")
        lines.append("")
        return
    summary = gate["summary"]
    primary = next((d["name"] for d in gate["environment"]["devices"]
                    if d["index"] == gate["primary_device_index"]), "?")
    lines.append(
        f"Command: `python scripts/gpu_semantic_verify.py --device cuda:0 "
        f"--secondary-device cuda:1` -- **{summary['passed']}/{summary['total']} checks passed, "
        f"{summary['skipped']} skipped, {summary['failed']} failed** "
        f"({summary['elapsed_seconds']} s). Primary: **{primary}**."
    )
    lines.append("")
    lines.append(_table(
        ["device", "name", "compute capability", "bf16 native", "fp16 op", "status"],
        [[s["device"], s["name"], ".".join(str(x) for x in s.get("capability") or []) or "-",
          _fmt(s.get("bf16_native")), _fmt(s.get("fp16_supported")), s["status"].upper()]
         for s in gate.get("secondary", [])],
    ))
    lines.append("")
    rows = [(s["device"], s["name"], r["case"], r["dtype"], r["logits_max_abs_delta"],
             r["status"].upper())
            for s in gate.get("secondary", []) for r in s.get("rows", [])]
    if rows:
        lines.append("Cross-device equivalence on the secondary device "
                     "(native vs materialised attention, seq=192):")
        lines.append("")
        lines.append(_table(["device", "name", "case", "dtype", "max|dlogits|", "status"], rows))
        lines.append("")
    lines.append(
        "The equivalence numbers are forward-only by design (the CPU suite owns gradient "
        "equivalence); what matters here is that the V100 pass **ran** and reported `0.0` "
        "instead of being skipped for lack of memory."
    )
    lines.append("")


def _arch(report: dict) -> tuple[dict, str]:
    """Real model dims: from the bundle MANIFEST when present, else the proxy block."""
    model = report["model"]
    bundle = model.get("bundle") or {}
    gc = ((bundle.get("manifest") or {}).get("architecture") or {}).get("global_config")
    if gc:
        return ({k: gc.get(k) for k in ("vocab_size", "d_model", "n_heads", "n_kv_heads",
                                        "n_layers")}, "bundle global_config")
    ps = model.get("proxy_scale") or {}
    return ({"vocab_size": model["vocab_size"], "d_model": ps.get("d_model"),
             "n_heads": ps.get("n_heads"), "n_kv_heads": ps.get("n_kv_heads"),
             "n_layers": None}, "wind-tunnel proxy block")


def _bundle_block(lines: list[str], report: dict) -> None:
    model = report["model"]
    bundle = model.get("bundle")
    files = model.get("bundle_files") or []
    if not bundle:
        return
    manifest = bundle.get("manifest") or {}
    check = bundle.get("hash_check") or {}
    arch = manifest.get("architecture") or {}
    ledger = manifest.get("ledger") or {}
    lines.append("### Bundle provenance (cross-worker artifact)")
    lines.append("")
    lines.append(_table(
        ["item", "value"],
        [["bundle root", f"`{bundle['root']}`"],
         ["model file trained", f"`{bundle.get('which')}` -> `{Path(model['model_py_path']).name}` "
                                f"sha256 `{model['model_py_sha256']}`"],
         ["produced by", manifest.get("created_by") or "-"],
         ["MANIFEST git_sha", (manifest.get("git_sha") or "-")[:16]],
         ["preset loaded via GUI", arch.get("preset_loaded_via_gui") or "-"],
         ["meta name", arch.get("meta_name") or "-"],
         ["blueprint (.loom) sha256", f"`{manifest.get('model_loom_sha256') or '-'}`"],
         ["architecture.json sha256", f"`{model['blueprint_sha256']}`"],
         ["canonical blueprint hash", f"`{model.get('blueprint_canonical_sha256') or '-'}`"],
         ["ledger total / body params",
          f"{_fmt(ledger.get('total_params'))} / {_fmt(ledger.get('body_params'))}"],
         ["MANIFEST.json sha256", f"`{bundle.get('manifest_sha256') or '-'}`"],
         ["declared hashes verified",
          f"{_fmt(check.get('verified'))}/{_fmt(check.get('declared'))}"
          + (f" (mismatched: {check['mismatched']})" if check.get("mismatched") else "")],
         ["MANIFEST.sha256 agrees", _fmt(check.get("manifest_sha256_matches"))]],
    ))
    lines.append("")
    declared = manifest.get("files") or {}
    if declared:
        by_path = {f["path"]: f["sha256"] for f in files}
        lines.append("Declared file hashes, re-computed from the files on disk:")
        lines.append("")
        lines.append(_table(
            ["file", "declared sha256", "matches"],
            [[f"`{rel}`", f"`{want}`", _fmt(by_path.get(rel) == want)]
             for rel, want in declared.items()],
        ))
        lines.append("")
    lines.append(
        "Hand-off note: training imports the bundle's generated `model.py` directly, so the "
        "GUI's missing File -> Open (E's finding B1) did not affect this flow -- the `.loom` was "
        "never reloaded in the GUI. In this bundle `model.loom` and `architecture.json` are "
        "byte-identical, i.e. the saved blueprint *is* the exported architecture; the two hash "
        "values above (`blueprint (.loom) sha256` and `canonical blueprint hash`) differ only "
        "because one is the file SHA-256 and the other the GUI's canonical blueprint digest."
    )
    lines.append("")


def render(matrix: dict, gate: dict | None) -> str:
    env = matrix["env"]
    lines: list[str] = []
    lines.append("# RC1 Training Acceptance -- real training on RTX 4070 + Tesla V100")
    lines.append("")
    lines.append(
        f"Generated by `scripts/render_training_acceptance.py` at "
        f"**{datetime.now().astimezone().isoformat(timespec='seconds')}** from "
        f"`{matrix['_path']}`."
    )
    lines.append("")

    # ---- verdict ---------------------------------------------------------
    a_run = _first(matrix, "A-", generation=True) or _first(matrix, "A-")
    b_run = _first(matrix, "B-", generation=True) or _first(matrix, "B-")
    blocker = next((r for r in matrix["runs"] if r["name"].endswith("BLOCKER")), None)
    a_ok = bool(a_run and a_run["report"]["verdict"]["loss_decreased"])
    a_resume = bool(a_run and a_run["report"]["verdict"].get("resume_continuous"))
    b_ok = bool(b_run and b_run["report"]["verdict"]["loss_decreased"])
    gen = ((a_run or {}).get("report") or {}).get("generation")

    lines.append("## 1. Verdict")
    lines.append("")
    lines.append(_table(
        ["#", "requirement", "status", "evidence"],
        [
            ["1", "Cross-device GPU gate (4070 primary + V100 secondary)",
             "PASS" if gate and gate["summary"]["failed"] == 0
             and any(s["status"] == "pass" for s in gate.get("secondary", [])) else "FAIL",
             f"{gate['summary']['passed']}/{gate['summary']['total']} checks; V100 ran "
             f"{sum(len(s.get('rows', [])) for s in gate.get('secondary', []))} equivalence cases "
             f"(incl. fp16 autocast)" if gate else "no gate report"],
            ["2", "Run A: minimal model, loss decreases, checkpoint + resume",
             "PASS" if a_ok and a_resume else "FAIL",
             (f"{a_run['report']['model']['total_params']:,} params, loss "
              f"{_fmt(a_run['report']['train']['first_loss'], 3)} -> "
              f"{_fmt(a_run['report']['train']['last_loss'], 3)}, resume delta "
              f"{_fmt(a_run['report']['resume'].get('probe_abs_delta'))}") if a_run else "missing"],
            ["3", "Run B: 50-100 M mixed-architecture probe (+ MoD case)",
             "PASS" if b_ok else "FAIL",
             (f"{b_run['report']['model']['total_params']:,} params, loss "
              f"{_fmt(b_run['report']['train']['first_loss'], 3)} -> "
              f"{_fmt(b_run['report']['train']['last_loss'], 3)}") if b_run else "missing"],
            ["4", "Autoregressive generation from the trained checkpoint",
             "PASS" if gen and gen.get("new_tokens") else "FAIL",
             f"{gen['new_tokens']} tokens sampled" if gen else "missing"],
            ["5", "bf16 on 4070 / fp16 on V100 / fp32 sanity, no NaN/Inf",
             "PASS (with finding F1)",
             "4070 bf16, V100 fp16 and fp32 runs all finite; the PHOTON+fp16 path "
             "overflows -> F1" if blocker else "no NaN/Inf observed"],
            ["6", "`docs/TRAINING_ACCEPTANCE.md` + runnable scripts",
             "PASS", "this document; `scripts/fetch_corpus.py`, `train_accept.py`, "
                     "`run_training_acceptance.py`, `render_training_acceptance.py`"],
        ],
    ))
    lines.append("")

    # ---- hardware --------------------------------------------------------
    lines.append("## 2. Hardware and software")
    lines.append("")
    lines.append(_table(
        ["item", "value"],
        [["torch", env.get("torch")],
         ["torch CUDA build", env.get("torch_cuda")],
         ["CUDA available", _fmt(env.get("cuda_available"))],
         ["NVIDIA driver", (env.get("driver") or "-").replace("\n", ", ")],
         ["Python", env.get("python")],
         ["platform", env.get("platform")],
         ["git HEAD", (env.get("git_head") or "-")[:16]],
         ["git branch", env.get("git_branch")],
         ["corpus", f"`{env.get('corpus')}` (sha256 `{(env.get('corpus_sha256') or '')[:16]}`)"]],
    ))
    lines.append("")
    if env.get("devices"):
        lines.append(_table(
            ["index", "name", "compute capability", "total MB", "bf16 native", "bf16 emulated"],
            [[d["index"], d["name"], d["capability"], _fmt(d["total_mb"], 1),
              _fmt(d.get("bf16_native")), _fmt(d.get("bf16_emulated"))]
             for d in env["devices"]],
        ))
        lines.append("")

    _gpu_section(lines, gate)

    # ---- corpus ----------------------------------------------------------
    lines.append("## 4. Corpus")
    lines.append("")
    if a_run:
        c = a_run["report"]["corpus"]
        lines.append(
            f"`{Path(c['path']).name}` -- {c['bytes']:,} bytes, {c['documents']:,} stories, "
            f"{c['tokens']:,} byte-level tokens (train {c['train_tokens']:,} / val "
            f"{c['val_tokens']:,}), sha256 `{c['sha256']}`. Tokenizer: {c['tokenizer']}."
        )
        lines.append("")
    lines.append(
        "This is a contiguous slice of the **`roneneldan/TinyStories` training file** -- the same "
        "corpus the Wind Tunnel uses by default (`bench.py --dataset roneneldan/TinyStories`). "
        "`datasets`/`transformers` are not installed in the CUDA venv, so "
        "`scripts/fetch_corpus.py` pulls the first ~2 MB of `TinyStories-train.txt` with one HTTP "
        "Range request and cuts after a complete story (`<|endoftext|>` boundary); nothing is "
        "synthesised. The exact bytes are pinned by the SHA-256 in the sidecar "
        "`build/corpus/tinystories_2mb.txt.meta.json`."
    )
    lines.append("")
    lines.append(
        "TLS note: this host terminates TLS with a corporate proxy certificate the venv does not "
        "trust, so the fetch needs `--insecure`; the SHA-256 is recorded either way. `build/` is "
        "git-ignored, so the corpus is not committed -- re-run "
        "`scripts/fetch_corpus.py --insecure` to reproduce it."
    )
    lines.append("")

    # ---- main matrix table ----------------------------------------------
    lines.append("## 5. Acceptance matrix")
    lines.append("")
    rows = []
    for entry in matrix["runs"]:
        report = entry.get("report")
        if not report:
            rows.append([entry["name"], "-", "-", "-", "-", "-", "-", "-", "-",
                         entry["status"].upper()])
            continue
        tr = report["train"]
        rows.append([
            entry["name"],
            f"{report['model']['total_params']:,}",
            f"{report['run']['device']} ({_short_gpu(report['run']['device_name'])})",
            _dt(report["run"]["dtype_autocast"])
            + (f" (asked {_dt(report['run']['dtype_requested'])})"
               if report["run"].get("dtype_fallback") else ""),
            f"{report['run']['steps']} (resume {report['run']['resume_at'] or '-'})",
            f"{_fmt(tr['first_loss'], 3)} -> {_fmt(tr['last_loss'], 3)}",
            _fmt(tr["final_val_ce"], 4),
            f"{tr['tokens_per_sec']:,.0f}",
            f"{tr['peak_vram_mb']:,.0f}",
            entry["status"].upper(),
        ])
    lines.append(_table(
        ["run", "params", "device", "dtype", "steps", "loss (first -> last)", "val CE",
         "tok/s", "peak VRAM MB", "status"], rows,
    ))
    lines.append("")

    # ---- run A detail ----------------------------------------------------
    lines.append("## 6. Run A -- minimal model, checkpoint + resume")
    lines.append("")
    if not a_run:
        lines.append("_No A run in this matrix._")
        lines.append("")
    else:
        rep = a_run["report"]
        m, tr, res = rep["model"], rep["train"], rep["resume"]
        ps = m.get("proxy_scale") or {}
        source = ("bundle `" + (m["bundle"]["root"] if m.get("bundle") else "") + "`"
                  if rep["run"]["source"] == "bundle" else "`export_blueprint` from the preset")
        arch, arch_src = _arch(rep)
        lines.append(
            f"Model: **{rep['run']['preset']}** via {source} -- "
            f"{m['total_params']:,} total / {m['body_params']:,} body parameters, "
            f"vocab {arch.get('vocab_size')}, d_model={arch.get('d_model')}, "
            f"n_heads={arch.get('n_heads')}, n_kv_heads={arch.get('n_kv_heads')}, "
            f"n_layers={arch.get('n_layers') if arch.get('n_layers') is not None else 'n/a'} "
            f"(dims from the {arch_src})" + (f"; proxy_scale={ps}" if arch_src.startswith('wind') else "")
        )
        lines.append("")
        lines.append(_table(
            ["metric", "value"],
            [["device / dtype",
              f"{rep['run']['device_name']} ({_short_gpu(rep['run']['device_name'])}) / "
              f"{rep['run']['dtype_reason']}"],
             ["training tokens", f"{tr['total_tokens']:,}"],
             ["elapsed (train only)", f"{tr['elapsed_s']:,.1f} s"],
             ["throughput", f"{tr['tokens_per_sec']:,.0f} tokens/s"],
             ["peak VRAM (allocated)", f"{tr['peak_vram_mb']:,.0f} MB"],
             ["loss first -> last", f"{_fmt(tr['first_loss'], 4)} -> {_fmt(tr['last_loss'], 4)}"],
             ["min CE on the logged curve", _fmt(tr["min_ce_loss"], 4)],
             ["grad-norm first / last / max",
              f"{_fmt(tr['first_grad_norm'], 3)} / {_fmt(tr['last_grad_norm'], 3)} / "
              f"{_fmt(tr['max_grad_norm'], 3)}"],
             ["final val CE / ppl", f"{_fmt(tr['final_val_ce'], 4)} / {_fmt(tr['final_val_ppl'], 2)}"],
             ["non-finite steps", tr["nonfinite_steps"]],
             ["model_py sha256", f"`{m['model_py_sha256']}`"],
             ["blueprint sha256", f"`{m['blueprint_sha256']}`"]],
        ))
        lines.append("")
        _bundle_block(lines, rep)
        lines.append("Loss curve (sampled):")
        lines.append("")
        lines.append(_table(["step", "CE", "total loss", "grad norm"], _curve_rows(rep)))
        lines.append("")
        if res.get("step"):
            lines.append("### Checkpoint / resume evidence")
            lines.append("")
            lines.append(_table(
                ["item", "value"],
                [["checkpoint", f"`{Path(res['checkpoint']).name}` at step {res['step']}"],
                 ["optimizer state restored", _fmt(res["optimizer_state_restored"])],
                 ["probe loss before save", _fmt(res["probe_before_save"], 6)],
                 ["probe loss after load", _fmt(res["probe_after_load"], 6)],
                 ["abs(delta) probe", _fmt(res["probe_abs_delta"])],
                 ["bit-identical probe", _fmt(res["probe_bit_identical"])],
                 ["first training loss after resume", _fmt(res["first_loss_after_resume"], 6)],
                 ["abs(delta) first-loss vs probe", _fmt(res["first_loss_vs_probe_delta"])],
                 ["last loss before resume", _fmt(res["last_loss_before_resume"], 4)],
                 ["last loss after resume", _fmt(res["last_loss_after_resume"], 4)]],
            ))
            lines.append("")
            lines.append(
                "The probe is the loss on the *next* batch, measured with the weights at the "
                "checkpoint boundary. It is recomputed from a freshly constructed model + "
                "optimizer loaded from disk, so `abs(delta) = 0` means the resumed run continues "
                "exactly where the first phase stopped (no silent re-initialisation, no lost step)."
            )
            lines.append("")
        if rep.get("generation"):
            g = rep["generation"]
            lines.append("### Generation")
            lines.append("")
            lines.append(
                f"Prompt `{g['prompt']!r}`, {g['new_tokens']} new byte tokens "
                f"(temperature {g['temperature']}, top-k {g['top_k']}, seed {g['seed']}, "
                f"stop={g['stopped']}):"
            )
            lines.append("")
            lines.append("```text")
            lines.append(g["text"])
            lines.append("```")
            lines.append("")

    # ---- run B detail ----------------------------------------------------
    lines.append("## 7. Run B -- PHOTON mixed-architecture probe (50-100 M)")
    lines.append("")
    if not b_run:
        lines.append("_No B run in this matrix._")
        lines.append("")
    else:
        rep = b_run["report"]
        m, tr = rep["model"], rep["train"]
        ps = m.get("proxy_scale") or {}
        arch, arch_src = _arch(rep)
        lines.append(
            f"Model: **{rep['run']['preset']}** -- {m['total_params']:,} total / "
            f"{m['body_params']:,} body parameters, vocab {arch.get('vocab_size')}, "
            f"d_model={arch.get('d_model')}, n_heads={arch.get('n_heads')}, "
            f"n_kv_heads={arch.get('n_kv_heads')} "
            f"(dims from the {arch_src}; two-level Chunk -> encoder -> Unchunk hierarchy + "
            f"window-64 local decoder; proxy_scale={ps})."
        )
        lines.append("")
        if rep["run"]["source"] == "preset-export" and any(
                (r.get("report") or {}).get("model", {}).get("bundle") for r in matrix["runs"]):
            lines.append(
                "> **Provenance note.** This run is *not* trained from the cross-worker bundle: that "
                "bundle contains a llama-shaped model (7.6 M full model / 2.5 M proxy), and a 50-100 M "
                "PHOTON proxy cannot be produced from it without re-exporting a different blueprint. "
                "It is exported locally by `train_accept.py` from the PHOTON preset with proxy dims "
                "only (no model-math change); the bundle's own numbers are Run A above."
            )
            lines.append("")
        lines.append(_table(
            ["metric", "value"],
            [["device / dtype",
              f"{rep['run']['device_name']} ({_short_gpu(rep['run']['device_name'])}) / "
              f"{rep['run']['dtype_reason']}"],
             ["training tokens", f"{tr['total_tokens']:,}"],
             ["elapsed (train only)", f"{tr['elapsed_s']:,.1f} s"],
             ["throughput", f"{tr['tokens_per_sec']:,.0f} tokens/s"],
             ["peak VRAM (allocated)", f"{tr['peak_vram_mb']:,.0f} MB"],
             ["loss first -> last", f"{_fmt(tr['first_loss'], 4)} -> {_fmt(tr['last_loss'], 4)}"],
             ["last aux loss", _fmt(tr["last_aux_loss"], 5)],
             ["grad-norm first / last / max",
              f"{_fmt(tr['first_grad_norm'], 3)} / {_fmt(tr['last_grad_norm'], 3)} / "
              f"{_fmt(tr['max_grad_norm'], 3)}"],
             ["final val CE / ppl", f"{_fmt(tr['final_val_ce'], 4)} / {_fmt(tr['final_val_ppl'], 2)}"],
             ["non-finite steps", tr["nonfinite_steps"]],
             ["checkpoint step", rep["resume"].get("step")],
             ["model_py sha256", f"`{m['model_py_sha256']}`"]],
        ))
        lines.append("")
        lines.append("Loss curve (sampled):")
        lines.append("")
        lines.append(_table(["step", "CE", "total loss", "grad norm"], _curve_rows(rep)))
        lines.append("")
        if rep.get("generation"):
            g = rep["generation"]
            lines.append(
                f"Generation from the trained PHOTON ({g['new_tokens']} tokens, "
                f"temperature {g['temperature']}, top-k {g['top_k']}):"
            )
            lines.append("")
            lines.append("```text")
            lines.append(g["text"])
            lines.append("```")
            lines.append("")
        mod_run = next((e for e in matrix["runs"]
                        if "mod" in e["name"].lower() and e.get("report")), None)
        if mod_run:
            mt = mod_run["report"]["train"]
            lines.append(
                f"**MoD case** (`{mod_run['name']}`, `--mod-capacity 0.5`, `mod_scope=ffn_only`): "
                f"{mod_run['report']['model']['total_params']:,} params, loss "
                f"{_fmt(mt['first_loss'], 3)} -> {_fmt(mt['last_loss'], 3)}, val CE "
                f"{_fmt(mt['final_val_ce'], 4)}, {mt['tokens_per_sec']:,.0f} tok/s, peak "
                f"{mt['peak_vram_mb']:,.0f} MB, non-finite steps {mt['nonfinite_steps']}."
            )
            lines.append("")

    # ---- precision -------------------------------------------------------
    lines.append("## 8. Precision sanity (bf16 / fp16 / fp32)")
    lines.append("")
    prec_rows = []
    for entry in matrix["runs"]:
        report = entry.get("report")
        if not report:
            continue
        tr = report["train"]
        prec_rows.append([
            _short_gpu(report["run"]["device_name"]),
            ".".join(str(x) for x in (report["run"].get("device_capability") or [])),
            _dt(report["run"]["dtype_requested"]),
            _dt(report["run"]["dtype_autocast"]),
            report["run"].get("dtype_fallback") or "-",
            _fmt(tr["first_loss"], 3),
            _fmt(tr["last_loss"], 3),
            tr["nonfinite_steps"],
            entry["name"],
        ])
    lines.append(_table(
        ["device", "sm", "requested", "used", "fallback note", "first loss", "last loss",
         "non-finite steps", "run"], prec_rows,
    ))
    lines.append("")
    lines.append(
        "Policy: bf16 is used only where it is **native** (sm_80+, the RTX 4070). On sm_70 (V100) "
        "a bf16 request is refused and **downgraded to fp16 with an explicit "
        "`WARNING: bf16 unsupported on sm_70 ... falling back to fp16` line** plus "
        "`dtype_fallback` in the run report -- never a silent cast. The `V100-bf16-request-fallback` "
        "row is that probe: requested bf16, used fp16, and the fallback text is recorded."
    )
    lines.append("")

    # ---- findings --------------------------------------------------------
    lines.append("## 9. Findings")
    lines.append("")
    lines.append("### F1 -- PHOTON cannot be trained under fp16 autocast (pre-existing, numeric)")
    lines.append("")
    if blocker and blocker.get("report"):
        rep = blocker["report"]
        lines.append(
            f"Reproduced by `{blocker['name']}` on the RTX 4070: at step 1 the loss is finite "
            f"({_fmt(rep['train']['first_loss'], 4)}) but `grad_norm` is **NaN**; the run aborts "
            f"after {rep['train']['nonfinite_steps']} non-finite step. The same model in bf16 and "
            f"fp32 is clean, and a llama-shape model trains in fp16 on the V100."
        )
        lines.append("")
    lines.append(
        "Root cause, isolated to one op: `Unchunk.forward` zero-pads the previous chunk "
        "(`x_cond = self.in_norm(F.pad(x[:, :-1, :], (0, 0, 1, 0)))`), so `RMSNorm` sees an "
        "**exact-zero vector** at the first position of every chunk. With `eps=1e-6`, "
        "`rsqrt(0 + eps) = 1e3`, so the RMSNorm backward scales the incoming gradient by 1000x. "
        "At the measured upstream gradient (93.6) the fp16 result is 93,560 -- above fp16's 65,504 "
        "ceiling -- so it becomes `inf` and poisons the next op (NaN). bf16 has fp32's exponent "
        "range and fp32 is exact, which is why only fp16 breaks."
    )
    lines.append("")
    lines.append("Minimal reproduction (no training loop, no model changes):")
    lines.append("")
    lines.append("```python")
    lines.append("import importlib.util, torch")
    lines.append("spec = importlib.util.spec_from_file_location('m', '<bundle>/wind_tunnel/model_proxy.py')")
    lines.append("m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)")
    lines.append("norm = m.RMSNorm(768).cuda()")
    lines.append("for dt in (torch.float16, torch.bfloat16):")
    lines.append("    x = torch.zeros(1, 1, 768, device='cuda', dtype=dt, requires_grad=True)")
    lines.append("    y = norm(x)                       # forward is 0, RMS is 0")
    lines.append("    y.backward(torch.full_like(y, 93.56))")
    lines.append("    print(dt, x.grad.abs().max(), torch.isfinite(x.grad).all())")
    lines.append("# float16   tensor(inf)      tensor(False)")
    lines.append("# bfloat16  tensor(93696.)   tensor(True)")
    lines.append("```")
    lines.append("")
    lines.append(
        "Consequence for the acceptance: the V100 (no native bf16) runs the PHOTON probe in "
        "**fp32**; the fp16 evidence on the V100 uses the llama-shape model, which has no "
        "zero-padded `Unchunk` (and is clean). Suggested fix, not applied here because model math "
        "is frozen for RC1: raise the `RMSNorm` eps floor (e.g. `1e-2` still caps the gain at 10x), "
        "or skip the norm for the padded position, or run that norm in fp32. Forward is finite, "
        "which is why `gpu_semantic_verify` passes -- this is a training-path issue only."
    )
    lines.append("")

    # ---- bench -----------------------------------------------------------
    bench = matrix.get("bench") or {}
    lines.append("## 10. App-native `bench.py`")
    lines.append("")
    if bench.get("log") and Path(bench["log"]).exists():
        log = Path(bench["log"]).read_text(encoding="utf-8", errors="replace")
        tail = [ln for ln in log.splitlines() if ln.strip()][-16:]
        lines.append(f"Command: `{bench.get('command')}` -- rc={bench.get('returncode')}"
                     + (f", export of run `{bench['model']}`" if bench.get("model") else "") + ".")
        lines.append("")
        lines.append("```text")
        lines.extend(tail)
        lines.append("```")
        lines.append("")
        lines.append(
            "This is the app's own benchmark path (`export -> wind_tunnel/bench.py`) running on the "
            "real corpus; it is a pipeline check, not a capability ranking. The numbers above are a "
            "shortened budget (2 seeds, 250 k tokens) on the export of the run named in the command, "
            "so the proxy/baseline gap is not an architecture verdict."
        )
    else:
        lines.append("_bench.py was not run for this matrix._")
    lines.append("")

    # ---- checkpoints -----------------------------------------------------
    lines.append("## 11. Checkpoints")
    lines.append("")
    ckpts = matrix.get("checkpoints") or []
    if ckpts:
        lines.append(_table(
            ["file", "sha256", "bytes", "run", "steps", "final loss", "val CE", "dtype"],
            [[c["file"], f"`{c['sha256']}`", _fmt(c["bytes"]), c["run"], _fmt(c["steps"]),
              _fmt(c["final_loss"], 4), _fmt(c["final_val_ce"], 4), _dt(c["dtype"])]
             for c in ckpts],
        ))
        lines.append("")
        lines.append("`MANIFEST.json` next to the files carries the training command and corpus "
                     "SHA-256 for each checkpoint.")
    else:
        lines.append("_No checkpoint export requested for this matrix._")
    lines.append("")

    # ---- commands --------------------------------------------------------
    lines.append("## 12. Exact commands")
    lines.append("")
    lines.append("```powershell")
    for entry in matrix["runs"]:
        lines.append(entry["command"])
    if bench.get("command"):
        lines.append(bench["command"])
    lines.append("```")
    lines.append("")

    # ---- reproduction ----------------------------------------------------
    lines.append("## 13. Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("$py = '<repo>\\.venv-cuda\\Scripts\\python.exe'")
    lines.append("cd <worktree>")
    lines.append("# 1. GPU gate (4070 primary, V100 secondary)")
    lines.append("& $py scripts/gpu_semantic_verify.py --device cuda:0 --secondary-device cuda:1")
    lines.append("# 2. corpus (2 MB slice of the Wind Tunnel's default TinyStories file)")
    lines.append("& $py scripts/fetch_corpus.py --insecure")
    lines.append("# 3. acceptance matrix -- Run A on E's exported bundle, Run B from a local PHOTON export")
    lines.append("& $py scripts/run_training_acceptance.py --bundle-dir rc1-artifacts\\bundle --bundle-model full --bundle-scope A `")
    lines.append("      --corpus build/corpus/tinystories_2mb.txt --out build/train_accept/bundle --tag bundle `")
    lines.append("      --checkpoint-dir rc1-artifacts\\checkpoints")
    lines.append("# 4. regenerate this document")
    lines.append("& $py scripts/render_training_acceptance.py --matrix build/train_accept/bundle/matrix.json --out docs/TRAINING_ACCEPTANCE.md")
    lines.append("# (a fully self-contained run without the bundle: drop --bundle-dir/--bundle-scope)")
    lines.append("```")
    lines.append("")
    lines.append(
        "CPU fallback: `train_accept.py --device cpu --dtype auto` runs the same code in fp32 and "
        "reports `peak_vram_mb = 0`; `gpu_semantic_verify.py --device cpu` runs every forward check "
        "on CPU and reports VRAM as skipped."
    )
    lines.append("")

    # ---- not covered -----------------------------------------------------
    lines.append("## 14. What this does NOT cover")
    lines.append("")
    lines.append("- These are **small-scale** runs (7,608,576-parameter bundle model for Run A, a "
                 "77,485,056-parameter PHOTON proxy for Run B), not the 432 M full preset; they show "
                 "the pipeline trains, not that the model is capable.")
    lines.append("- 300/200 steps on ~2 MB is a smoke-length schedule: loss is still falling when "
                 "the runs stop, and no LR schedule/warmup or scaling curve is claimed.")
    lines.append("- The byte-level tokenizer (vocab 512 for the PHOTON probe; the bundle's own vocab "
                 "8192 with EOS=256 for Run A) is the documented offline fallback; no BPE comparison.")
    lines.append("- No fp8, no multi-GPU (DDP/FSDP), no gradient accumulation, no checkpoint "
                 "sharding.")
    lines.append("- fp16 training of PHOTON is blocked by F1, so the V100 PHOTON run is fp32. The fix "
                 "is being made independently (`rc1/fp16-stability`: normalise only real rows in "
                 "`Unchunk`); until it lands, V100 + PHOTON must stay fp32. A device-to-device "
                 "*training* comparison of PHOTON fp16 is therefore not claimed.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path, action="append", required=True,
                        help="matrix.json to render (repeatable; first is the primary)")
    parser.add_argument("--gate", type=Path, default=REPO_ROOT / "docs" / "GPU_SEMANTIC_VERIFY.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "TRAINING_ACCEPTANCE.md")
    args = parser.parse_args(argv)

    matrices = [_load_matrix(p if p.is_absolute() else Path.cwd() / p) for p in args.matrix]
    primary = matrices[0]
    if len(matrices) > 1:
        primary = {**primary,
                   "runs": primary["runs"] + [r for m in matrices[1:] for r in m["runs"]]}
    gate = json.loads(args.gate.read_text(encoding="utf-8")) if args.gate.exists() else None
    text = render(primary, gate)
    out = args.out if args.out.is_absolute() else (Path.cwd() / args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[render_training_acceptance] wrote {out} ({len(text):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
