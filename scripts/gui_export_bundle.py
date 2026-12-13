#!/usr/bin/env python
"""Produce the cross-worker GUI bundle (D-group training / F-group independent run).

This is the minimal, complete GUI flow:

    预设/菜单 -> Llama preset           (Callback: menu item)
    GlobalConfig inspector knobs         (Callback: the real input_int widgets)
    File -> 保存工程 (.loom)            (Callback: menu item)
    导出代码 (--dry-run)                 (Callback: toolbar button)
    copy the exported tree to            rc1-artifacts/bundle/
    copy the .loom to                    rc1-artifacts/bundle/model.loom
    write                                rc1-artifacts/bundle/MANIFEST.json

Every action is recorded with its coverage layer.  The exported model is a small
(~7.6M parameter) Llama-style transformer so the training worker can actually run
it on CPU.

Usage:
    python scripts/gui_export_bundle.py [--out ui_bundle] [--target <dir>] [--keep-exports]
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gui_dogfood as gd  # noqa: E402

LAYERS = ("State API", "Callback", "Real input", "Manual")


def main(argv: list[str]) -> int:
    out = ROOT / "ui_bundle"
    target = gd.SHARED_ARTIFACTS
    keep_exports = False
    args = argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--out" and i + 1 < len(args):
            out = Path(args[i + 1]).resolve()
            i += 2
        elif args[i] == "--target" and i + 1 < len(args):
            target = Path(args[i + 1]).resolve()
            i += 2
        elif args[i] == "--keep-exports":
            keep_exports = True
            i += 1
        else:
            i += 1

    out.mkdir(parents=True, exist_ok=True)
    (out / "run.log").write_text("", encoding="utf-8")
    rec = gd.Recording()
    rec.begin(0)
    gui = gd.Gui(out)
    receipt_path = out / "bundle_receipt.json"
    exports = Path.home() / "weasellm_exports"

    def fail(exc: BaseException) -> int:
        rec.fail(exc)
        receipt_path.write_text(
            json.dumps(
                {
                    "ok": False,
                    "error": "".join(traceback.format_exception_only(type(exc), exc)),
                    "traceback": rec.current["error"],
                    "actions": rec.current["actions"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with contextlib.suppress(Exception):
            gui.teardown()
        return 3

    try:
        gui.build("WeaselLM - Bundle Export")
        st = gui.state

        gui.menu("preset.llama", menu_tag="menu_presets", rec=rec)

        # Small, trainable architecture, set through the GlobalConfig inspector.
        for key, value in [
            ("d_model", 256),
            ("n_layers", 8),
            ("n_heads", 8),
            ("n_kv_heads", 2),
            ("vocab_size", 8192),
        ]:
            gui.set_global_config(key, value, rec=rec)
            rec.check(
                f"GlobalConfig {key}={value}",
                getattr(st.blueprint.global_config, key) == value,
                f"{getattr(st.blueprint.global_config, key)!r}",
            )
        gui.frame(3)
        total = st.inf_full.ledger.total_params
        rec.check("model is small enough for CPU training", total <= 12_000_000, f"total_params={total:,}")
        rec.check("model is large enough to be meaningful", total >= 5_000_000, f"total_params={total:,}")
        rec.check("no error diagnostics", not gd.error_messages(st), str(gd.error_messages(st)))
        gui.snap("bundle_01_model", rec)

        # Output-dir hygiene only: the GUI export writes into ~/weasellm_exports, so a
        # stale tree from an earlier run must not leak into the shared bundle.
        if not keep_exports:
            shutil.rmtree(exports, ignore_errors=True)
        export_log = gui.export_code(rec=rec)
        rec.check("export --dry-run verified", st.last_dry_run_ok, export_log[-600:])
        gui.snap("bundle_02_export", rec)

        save_item = gui.find(label=gd.t("file.save"), parent="menu_file", kinds=(gd.MENU_ITEM,))
        if save_item is None:
            raise AssertionError("Save menu item missing")
        gui.fire(save_item, rec=rec, describe="File menu -> 保存工程 (.loom)")
        gui.frame(1)
        loom = Path(st.project_path)
        rec.check("project saved", loom.exists() and loom.suffix == ".loom", str(loom))

        # Verification of the produced artifact (not a GUI action; it does not alter it).
        bench = subprocess.run(
            [sys.executable, "bench.py", "--dry-run"],
            cwd=str(exports / "wind_tunnel"),
            capture_output=True,
            text=True,
            timeout=300,
        )
        bench_out = bench.stdout + bench.stderr
        rec.check(
            "exported bench.py --dry-run passes",
            bench.returncode == 0 and ("DRY-RUN OK" in bench_out or "--dry-run OK" in bench_out),
            f"rc={bench.returncode} out={bench_out[-600:]!r}",
        )
        model_dry = subprocess.run(
            [sys.executable, "model.py", "--dry-run"],
            cwd=str(exports / "full_model"),
            capture_output=True,
            text=True,
            timeout=300,
        )
        model_out = model_dry.stdout + model_dry.stderr
        rec.check(
            "exported model.py --dry-run passes",
            model_dry.returncode == 0 and "DRY-RUN OK" in model_out,
            f"rc={model_dry.returncode} out={model_out[-600:]!r}",
        )

        action_log = [
            {"workflow": 0, "layer": a["layer"], "action": a["action"]}
            for a in rec.current["actions"]
        ]
        info = gd.publish_artifacts(
            gui,
            rec,
            target,
            {"export_dir": exports, "bench_dry_run": bench_out.strip()},
            action_log=action_log,
            preset_label="llama (downscaled through the GlobalConfig inspector)",
            created_by="Worker E - scripts/gui_export_bundle.py (minimal GUI flow)",
            usage=(
                "D (training): the bundle is a standalone PyTorch model. "
                "`cd full_model && python model.py --dry-run` reproduces the smoke test; "
                "`WeaselLMModel()` in full_model/model.py is the model (vocab_size 8192, "
                "d_model 256, 8 layers, GQA 8/2, SwiGLU, RMSNorm, RoPE; tied lm_head). "
                "`full_model/train_example.py` is a 10-step AdamW example. "
                "F (independent run): `cd wind_tunnel && python bench.py --dry-run` and "
                "`python bench.py --synthetic --seeds 42 --max_tokens 2048 --seq_len 64` "
                "(bench.py needs `model_proxy.py` + `baseline_spec.json` beside it). "
                "The .loom is the exact project file; it can be loaded with "
                "`AppState().load_loom('model.loom')` (the GUI has no Open action yet, bug B1)."
            ),
        )
        manifest = json.loads(Path(info["manifest"]).read_text(encoding="utf-8"))
        receipt = {
            "ok": True,
            "bundle": info["bundle"],
            "manifest": info["manifest"],
            "loom": info["loom"],
            "total_params": manifest["ledger"]["total_params"],
            "files": sorted(manifest["files"]),
            "model_py_dry_run": model_out.strip(),
            "bench_py_dry_run": manifest["verification"]["bench_py_dry_run"],
            "layers_used": sorted({a["layer"] for a in action_log}),
            "layers_available": list(LAYERS),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        gui.snap("bundle_03_published", rec)
        gui.teardown()
        return 0
    except Exception as exc:  # noqa: BLE001
        return fail(exc)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
