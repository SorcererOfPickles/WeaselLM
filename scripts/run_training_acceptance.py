"""Run the RC1 training-acceptance matrix and record every number in one JSON.

This is the single command behind ``docs/TRAINING_ACCEPTANCE.md``.  It shells out to
``scripts/train_accept.py`` once per run (fresh process per run, so a CUDA context /
RNG from one run can never leak into the next), keeps each stdout log, then copies the
checkpoints the report needs into ``--checkpoint-dir`` and writes a MANIFEST there.

Two modes:

* ``--bundle-dir``       train the export bundle produced by another worker (the RC1
                         cross-worker artifact).  No re-export, no generated-code edits.
* no ``--bundle-dir``    export the presets here (proxy dims only) -- used for the
                         self-contained probe matrix.

The matrix itself is data (``RUN_SPECS``), so adding a run means adding a dict.

Usage
=====
    python scripts/run_training_acceptance.py --corpus build/corpus/tinystories_2mb.txt \
        --out build/train_accept/probe --tag probe

    python scripts/run_training_acceptance.py --bundle-dir rc1-artifacts/bundle \
        --corpus build/corpus/tinystories_2mb.txt \
        --out build/train_accept/bundle --tag bundle \
        --checkpoint-dir rc1-artifacts/checkpoints
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
EXPORTS = REPO_ROOT / "build" / "train_accept" / "exports"

#: Self-contained probe sizes.  ``proxy`` only touches the wind-tunnel downscale block:
#: llama 384d/4L/vocab512 ~= 6.4 M params, photon 768d/4+4L ~= 77.5 M params.
#: RC2: the proxy GQA ratio is derived from the original 16:4 (4:1), so proxy n_heads
#: must be a multiple of 4.  The former 6/2 config was refused (it silently changed the
#: grouping to 3:1); 8/2 keeps 4:1 exactly.
LLAMA_PROXY = {"d_model": 384, "n_heads": 8, "n_kv_heads": 2, "vocab_size": 512,
               "layer_ratio": 0.25}
PHOTON_PROXY = {"d_model": 768, "n_heads": 12, "n_kv_heads": 4, "vocab_size": 512,
                "layer_ratio": 0.25}

RUN_SPECS: list[dict] = [
    {
        "name": "A-llama-4070-bf16",
        "title": "Run A -- minimal llama proxy, 4070, bf16",
        "preset": "llama", "proxy": LLAMA_PROXY, "device": "cuda:0", "dtype": "bf16",
        "steps": 300, "resume_at": 200, "batch_size": 8, "seq_len": 256, "generate": 160,
        "ckpt_boundary": "run_a_min.pt", "ckpt_final": "run_a_resumed.pt",
    },
    {
        "name": "A-llama-4070-fp32",
        "title": "Run A -- dtype control, 4070, fp32",
        "preset": "llama", "proxy": LLAMA_PROXY, "device": "cuda:0", "dtype": "fp32",
        "steps": 100, "resume_at": 0, "batch_size": 8, "seq_len": 256, "generate": 0,
    },
    {
        "name": "A-llama-V100-fp16",
        "title": "Run A -- cross-device, V100 (sm_70), fp16",
        "preset": "llama", "proxy": LLAMA_PROXY, "device": "cuda:1", "dtype": "fp16",
        "steps": 150, "resume_at": 0, "batch_size": 8, "seq_len": 256, "generate": 160,
    },
    {
        "name": "B-photon-4070-bf16",
        "title": "Run B -- PHOTON proxy (50-100 M), 4070, bf16",
        "preset": "photon", "proxy": PHOTON_PROXY, "device": "cuda:0", "dtype": "bf16",
        "steps": 200, "resume_at": 120, "batch_size": 4, "seq_len": 256, "generate": 160,
        "ckpt_final": "run_b_probe.pt",
    },
    {
        "name": "B-photon-mod-4070-bf16",
        "title": "Run B -- PHOTON + MoD (mod_capacity=0.5, ffn_only), 4070, bf16",
        "preset": "photon", "proxy": PHOTON_PROXY, "device": "cuda:0", "dtype": "bf16",
        "mod_capacity": 0.5,
        "steps": 120, "resume_at": 0, "batch_size": 4, "seq_len": 256, "generate": 120,
        "ckpt_final": "run_b_mod.pt",
    },
    {
        "name": "B-photon-V100-fp32",
        "title": "Run B -- cross-device, V100 (sm_70), fp32 (fp16 is blocked, see findings)",
        "preset": "photon", "proxy": PHOTON_PROXY, "device": "cuda:1", "dtype": "fp32",
        "steps": 100, "resume_at": 0, "batch_size": 4, "seq_len": 256, "generate": 0,
    },
    {
        "name": "B-photon-4070-fp16-BLOCKER",
        "title": "Finding repro -- PHOTON on 4070 in fp16 (expected to abort at step 1)",
        "preset": "photon", "proxy": PHOTON_PROXY, "device": "cuda:0", "dtype": "fp16",
        "steps": 4, "resume_at": 0, "batch_size": 4, "seq_len": 256, "generate": 0,
        "expect_failure": True,
    },
]

#: A second, deliberate bf16-on-sm_70 probe: it must WARN and downgrade to fp16.
DTYPE_FALLBACK_PROBE = {
    "name": "V100-bf16-request-fallback",
    "title": "Precision policy -- bf16 requested on sm_70 must warn and fall back to fp16",
    "preset": "llama", "proxy": LLAMA_PROXY, "device": "cuda:1", "dtype": "bf16",
    "steps": 20, "resume_at": 0, "batch_size": 4, "seq_len": 128, "generate": 0,
}


def _env(extra: dict) -> dict:
    import torch  # local import: this script may run without CUDA

    info = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": [],
        "repo": str(REPO_ROOT),
        "git_head": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
    }
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            torch.cuda.set_device(idx)
            info["devices"].append({
                "index": idx,
                "name": props.name,
                "capability": f"{props.major}.{props.minor}",
                "total_mb": round(props.total_memory / 1024 ** 2, 1),
                "bf16_native": bool(torch.cuda.is_bf16_supported(including_emulation=False)),
                "bf16_emulated": bool(torch.cuda.is_bf16_supported(including_emulation=True)),
            })
        info["driver"] = _nvidia("driver_version")
        info["nvidia_smi"] = _nvidia("index,name,driver_version,memory.total")
    info.update(extra)
    return info


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _nvidia(fields: str) -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _train_command(spec: dict, out_dir: Path, corpus: Path, args) -> list[str]:
    cmd = [
        sys.executable, str(SCRIPTS / "train_accept.py"),
        "--corpus", str(corpus),
        "--device", spec["device"],
        "--dtype", spec["dtype"],
        "--steps", str(spec["steps"]),
        "--resume-at", str(spec.get("resume_at", 0)),
        "--batch-size", str(spec["batch_size"]),
        "--seq-len", str(spec["seq_len"]),
        "--lr", str(spec.get("lr", 3e-4)),
        "--seed", str(spec.get("seed", 1234)),
        "--log-every", str(spec.get("log_every", 10)),
        "--out", str(out_dir / "runs" / spec["name"]),
        "--name", spec["name"],
    ]
    if spec.get("generate"):
        cmd += ["--generate", str(spec["generate"])]
    use_bundle = args.bundle_dir is not None and (
        args.bundle_scope == "all" or spec["name"].startswith("A-"))
    if use_bundle:
        cmd += ["--bundle-dir", str(args.bundle_dir),
                "--bundle-model", args.bundle_model]
    else:
        cmd += ["--preset", spec["preset"]]
        for flag, key in (("--d-model", "d_model"), ("--n-heads", "n_heads"),
                          ("--n-kv-heads", "n_kv_heads"), ("--vocab-size", "vocab_size"),
                          ("--layer-ratio", "layer_ratio")):
            if key in spec.get("proxy", {}):
                cmd += [flag, str(spec["proxy"][key])]
    if spec.get("mod_capacity") is not None:
        cmd += ["--mod-capacity", str(spec["mod_capacity"])]
    return cmd


def _bench_command(spec: dict, out_dir: Path, corpus: Path) -> tuple[list[str] | None, Path, Path | None]:
    """The app's own wind-tunnel bench.py against the export from the A run."""
    export_dir = out_dir / "runs" / spec["name"] / "export" / "wind_tunnel"
    if not (export_dir / "bench.py").exists():
        return None, out_dir / "bench.log", None
    cmd = [
        sys.executable, "bench.py",
        "--seeds", "42,43",
        "--max_tokens", "250000",
        "--batch_size", "4",
        "--seq_len", "256",
        "--dataset_file", str(corpus),
        "--log_jsonl", str(out_dir / "bench_train.jsonl"),
    ]
    return cmd, out_dir / "bench.log", export_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tag", default="probe")
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--bundle-model", choices=["auto", "full", "proxy"], default="auto",
                        help="model file inside the bundle to train (default: auto -> full)")
    parser.add_argument("--bundle-scope", choices=["all", "A"], default="all",
                        help="'all' trains every run from the bundle (dtype/device variants "
                             "only); 'A' trains the A-* runs from the bundle and lets B-* runs "
                             "export their own proxy (needed when the bundle's proxy is not in "
                             "the 50-100 M range)")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--only", default=None,
                        help="comma-separated run names (default: every spec)")
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args(argv)

    corpus = args.corpus if args.corpus.is_absolute() else (Path.cwd() / args.corpus)
    out_dir = args.out if args.out.is_absolute() else (Path.cwd() / args.out)
    out_dir = Path(out_dir)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    specs = RUN_SPECS + [DTYPE_FALLBACK_PROBE]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [s for s in specs if s["name"] in wanted]
    if args.bundle_dir is not None and args.bundle_scope == "all":
        # A bundle has a fixed architecture: the preset-specific probe sizes and the
        # MoD toggle cannot be requested without re-exporting, so only the dtype /
        # device variants of the *same* model are run.
        specs = [s for s in specs if s["name"] in {
            "A-llama-4070-bf16", "A-llama-4070-fp32", "A-llama-V100-fp16"}] or specs

    env = _env({
        "tag": args.tag,
        "corpus": str(corpus),
        "corpus_sha256": _sha256(corpus),
        "bundle_dir": str(args.bundle_dir) if args.bundle_dir else None,
        "specs": [s["name"] for s in specs],
    })
    (out_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    results: list[dict] = []
    for spec in specs:
        cmd = _train_command(spec, out_dir, corpus, args)
        log_path = out_dir / f"{spec['name']}.log"
        print(f"\n=== {spec['name']} ===\n$ {' '.join(cmd)}")
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - t0
        report_path = out_dir / "runs" / spec["name"] / "run_report.json"
        report = (json.loads(report_path.read_text(encoding="utf-8"))
                  if report_path.exists() else None)
        ok = proc.returncode == 0
        expected_fail = bool(spec.get("expect_failure"))
        entry = {
            "name": spec["name"],
            "title": spec["title"],
            "spec": spec,
            "command": " ".join(cmd),
            "returncode": proc.returncode,
            "wall_seconds": round(elapsed, 2),
            "log": str(log_path),
            "report_path": str(report_path) if report else None,
            "report": report,
            "status": ("pass" if ok and not expected_fail
                       else "expected-failure" if expected_fail and not ok
                       else "FAIL"),
        }
        if report is None:
            entry["status"] = "FAIL"
            entry["note"] = "no run_report.json (the run crashed before reporting)"
        results.append(entry)
        print(f"    -> {entry['status']} in {elapsed:.1f}s "
              f"(rc={proc.returncode}) log={log_path.name}")

        # Keep the per-run summary visible in the console without re-reading JSON by hand.
        if report:
            tr = report["train"]
            print(f"       loss {tr['first_loss']} -> {tr['last_loss']} | "
                  f"{tr['tokens_per_sec']:.0f} tok/s | peak {tr['peak_vram_mb']:.0f} MB | "
                  f"dtype {report['run']['dtype_autocast']}")

    # ---- app-native bench.py on an export from this matrix ---------------
    bench = {"command": None, "log": None, "returncode": None}
    if not args.skip_bench:
        bench_spec = next(
            (s for s in specs
             if (out_dir / "runs" / s["name"] / "export" / "wind_tunnel" / "bench.py").exists()),
            None,
        )
        if bench_spec is not None:
            cmd, log_path, bench_cwd = _bench_command(bench_spec, out_dir, corpus)
            if cmd is not None and bench_cwd is not None:
                print(f"\n=== bench.py (app-native wind tunnel) ===\n$ {' '.join(cmd)}")
                with log_path.open("w", encoding="utf-8") as fh:
                    proc = subprocess.run(cmd, cwd=str(bench_cwd),
                                          stdout=fh, stderr=subprocess.STDOUT)
                bench = {"command": " ".join(cmd), "log": str(log_path),
                         "returncode": proc.returncode, "model": bench_spec["name"]}
                print(f"    -> rc={proc.returncode} log={log_path.name}")

    matrix = {
        "tag": args.tag,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "env": env,
        "runs": results,
        "bench": bench,
        "checkpoints": [],
    }

    # ---- copy checkpoints + MANIFEST -------------------------------------
    if args.checkpoint_dir is not None:
        ckpt_dir = args.checkpoint_dir if args.checkpoint_dir.is_absolute() else (
            Path.cwd() / args.checkpoint_dir)
        ckpt_dir = Path(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for entry in results:
            report = entry.get("report")
            if not report:
                continue
            run_dir = out_dir / "runs" / entry["name"]
            for kind, key in (("boundary", "ckpt_boundary"), ("final", "ckpt_final")):
                target_name = entry["spec"].get(key)
                if not target_name:
                    continue
                src = run_dir / ("ckpt.pt" if kind == "boundary" else "ckpt-final.pt")
                if not src.exists():
                    continue
                dst = ckpt_dir / target_name
                shutil.copy2(src, dst)
                manifest.append({
                    "file": target_name,
                    "sha256": _sha256(dst),
                    "bytes": dst.stat().st_size,
                    "kind": kind,
                    "run": entry["name"],
                    "command": entry["command"],
                    "model_py_sha256": report["model"]["model_py_sha256"],
                    "blueprint_sha256": report["model"]["blueprint_sha256"],
                    "blueprint_canonical_sha256": report["model"].get(
                        "blueprint_canonical_sha256"),
                    "corpus_sha256": report["corpus"]["sha256"],
                    "steps": (report["resume"].get("step") if kind == "boundary"
                              else report["run"]["steps"]),
                    "final_loss": report["train"]["last_loss"],
                    "final_val_ce": report["train"]["final_val_ce"],
                    "dtype": report["run"]["dtype_autocast"],
                    "peak_vram_mb": round(report["train"]["peak_vram_mb"], 1),
                    "tokens_per_sec": round(report["train"]["tokens_per_sec"], 1),
                })
                print(f"    checkpoint {target_name} <- {src.name} ({dst.stat().st_size/1e6:.1f} MB)")
        manifest_doc = {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "generated_by": "scripts/run_training_acceptance.py",
            "bundle_dir": str(args.bundle_dir) if args.bundle_dir else None,
            "bundle_model_py_sha256": next(
                (e["report"]["model"]["model_py_sha256"] for e in results
                 if e.get("report")), None),
            "checkpoints": manifest,
        }
        (ckpt_dir / "MANIFEST.json").write_text(
            json.dumps(manifest_doc, indent=2), encoding="utf-8")
        matrix["checkpoints"] = manifest
        print(f"    wrote {ckpt_dir / 'MANIFEST.json'} ({len(manifest)} checkpoints)")

    (out_dir / "matrix.json").write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    bad = [r for r in results if r["status"] == "FAIL"]
    print(f"\n[run_training_acceptance] {len(results) - len(bad)}/{len(results)} runs ok "
          f"-> {out_dir / 'matrix.json'}")
    return 1 if bad else 0


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
