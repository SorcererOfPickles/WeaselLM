"""CLI entrypoint for WeaselLM (never imports torch in this process)."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from weasellm.compiler.codegen import (
    generate_pytorch,
    non_causal_findings,
    render_bench_script,
)
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.migration import migrate_legacy_blueprint
from weasellm.compiler.proxy_scale import (
    FLOPS_BASIS,
    build_proxy_blueprint,
    normalize_proxy_scale,
    solve_analytical_baseline,
)
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.compiler.weight_binding import resolve_weight_bindings
from weasellm.formatting import format_params
from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_preset,
    build_yoco_preset,
)
from weasellm.presets.photon_mod_loop import build_photon_mod_loop_preset
from weasellm.presets.selectively_tied import build_selectively_tied_preset
from weasellm.registry.nodes import derive_model_semantics
from weasellm.schema import ArchBlueprint

TEMPLATES_DIR = Path(__file__).parent / "templates"


def generate_model_artifacts(
    blueprint: ArchBlueprint,
    *,
    allow_legacy_mod: bool = False,
    migration_log: list[str] | None = None,
):
    """Validate a blueprint and compile its full-model source + config.

    Shared by :func:`export_blueprint` (the nested bundle layout) and the
    lightweight Project flat export so both always use the exact same compiler
    path.  Returns ``(export_bp, art_full, semantics_full, dag_full, inf_full)``.
    Nothing here changes model semantics or the generated runtime.
    """
    # Legacy operator parameters are migrated *on a copy* first and every rewrite is
    # reported: an old project carrying the deprecated linear-mask alias (or an old MoD
    # node with no routing_mode) keeps working, and the proxy (generated from the same
    # blueprint) cannot disagree with the full model.
    export_bp, migrations = migrate_legacy_blueprint(blueprint)
    for diagnostic in migrations:
        print(f"[weasellm] WARNING: {diagnostic.message}")
        if migration_log is not None:
            migration_log.append(diagnostic.message)
    # Full model
    res_full = resolve_blueprint(export_bp, proxy=False)
    dag_full = analyze_dag(res_full.blueprint)
    errors = [d for d in dag_full.diagnostics if d.level == "error"]
    wb_plan = resolve_weight_bindings(res_full.blueprint)
    wb_errors = [d for d in wb_plan.diagnostics if d.level == "error"]
    if errors or wb_errors:
        msgs = [f"- {d.message}" for d in errors + wb_errors]
        raise ValueError("Cannot export an invalid blueprint:\n" + "\n".join(msgs))
    inf_full = infer_shapes_and_ledger(res_full.blueprint, dag_full)
    art_full = generate_pytorch(
        res_full.blueprint, dag_full, allow_legacy_mod=allow_legacy_mod, ledger=inf_full.ledger
    )
    semantics_full = derive_model_semantics(
        res_full.blueprint,
        binding_plan=wb_plan,
        total_layers=dag_full.total_residual_layers,
    )
    return export_bp, art_full, semantics_full, dag_full, inf_full


def export_blueprint(
    blueprint: ArchBlueprint,
    out_dir: Path,
    make_zip: bool = False,
    allow_legacy_mod: bool = False,
    *,
    migration_log: list[str] | None = None,
) -> None:
    """Compile a blueprint and write full_model + wind_tunnel artifacts to out_dir.

    ``allow_legacy_mod=True`` is the explicit **inference-only** opt-in for the leaky
    Mixture-of-Depths ``routing_mode='legacy'`` router (every wrapper is labelled in the
    generated source); the default refuses it on this training export path.

    ``migration_log`` (optional) collects the human-readable migration/warning messages so
    callers that do not show stdout (the studio's log panel) can surface them too.
    """
    export_bp, art_full, semantics_full, dag_full, inf_full = generate_model_artifacts(
        blueprint,
        allow_legacy_mod=allow_legacy_mod,
        migration_log=migration_log,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    # Record the *derived* proxy GQA configuration in the bundle: bench.py reads
    # proxy_scale from this file, so writing the raw user value would make the
    # exported fidelity report disagree with the GUI's (which uses the same
    # ratio-preserving derivation).  The user's project (.loom) is never mutated.
    (out_dir / "architecture.json").write_text(
        normalize_proxy_scale(export_bp).model_dump_json(indent=2, by_alias=True),
        encoding="utf-8",
    )

    full_dir = out_dir / "full_model"
    full_dir.mkdir(exist_ok=True)
    (full_dir / "model.py").write_text(art_full.model_py, encoding="utf-8")
    (full_dir / "config.json").write_text(art_full.config_json, encoding="utf-8")

    # Proxy model + analytical baseline
    proxy_bp = build_proxy_blueprint(export_bp)
    dag_proxy = analyze_dag(proxy_bp)
    inf_proxy = infer_shapes_and_ledger(proxy_bp, dag_proxy)
    art_proxy = generate_pytorch(
        proxy_bp, dag_proxy, allow_legacy_mod=allow_legacy_mod, ledger=inf_proxy.ledger
    )
    semantics_proxy = derive_model_semantics(
        proxy_bp,
        binding_plan=resolve_weight_bindings(proxy_bp),
        total_layers=dag_proxy.total_residual_layers,
    )
    baseline = solve_analytical_baseline(
        inf_proxy.ledger.active_body_params,
        inf_proxy.ledger.flops_per_token,
        proxy_bp,
    )

    wt_dir = out_dir / "wind_tunnel"
    wt_dir.mkdir(exist_ok=True)
    (wt_dir / "model_proxy.py").write_text(art_proxy.model_py, encoding="utf-8")
    # FLOPs/token of the *proxy* itself, so the studio can show a real number instead of
    # "-" in the Wind Tunnel results panel.
    spec_payload = dict(baseline.__dict__)
    spec_payload["proxy_flops_per_token"] = int(inf_proxy.ledger.flops_per_token)
    spec_payload["proxy_body_params"] = int(inf_proxy.ledger.active_body_params)
    spec_payload["proxy_total_params"] = int(inf_proxy.ledger.total_params)
    # Depth semantics of the *executed* model: a fully-tied loop owns one physical block
    # set but executes it `times` times, so the two depths (and the FLOPs that scale with
    # the execution depth) must travel with the bundle instead of being assumed equal.
    spec_payload["depth"] = {
        "physical_residual_layers": int(dag_proxy.total_residual_layers),
        "execution_residual_layers": int(dag_proxy.execution_residual_layers),
        "unique_params": int(inf_proxy.ledger.total_params),
        "flops_per_token": int(inf_proxy.ledger.flops_per_token),
    }
    # Equal-FLOPs runs solve their baseline against ``proxy_flops_per_token`` with the
    # same ledger estimator; ``max_seq_len`` is the context length that estimator uses
    # for the quadratic attention term, and ``flops_basis`` records the accounting.
    spec_payload["max_seq_len"] = int(proxy_bp.global_config.max_seq_len)
    spec_payload["flops_basis"] = FLOPS_BASIS
    # Deliberate non-causal operators: bench.py refuses the run unless it is explicitly
    # opted into, and every result of such a run is labelled NON-CAUSAL with the
    # autoregressive PPL withheld.
    spec_payload["non_causal"] = non_causal_findings(proxy_bp)
    # Canonical roles of the generated proxy, so tools that read the baseline spec (and
    # bench.py itself) never have to hard-code "embed"/"lm_head".
    spec_payload["semantics"] = semantics_proxy.to_public_dict()
    (wt_dir / "baseline_spec.json").write_text(
        json.dumps(spec_payload, indent=2), encoding="utf-8"
    )
    tmpl_path = TEMPLATES_DIR / "bench.py.tmpl"
    if tmpl_path.exists():
        # The shared template still classifies by name; render the role-based version
        # into every exported bench.py so a renamed node produces identical numbers.
        (wt_dir / "bench.py").write_text(
            render_bench_script(tmpl_path.read_text(encoding="utf-8")), encoding="utf-8"
        )
    (out_dir / "requirements.txt").write_text("torch>=2.2\ndatasets>=2.18\n", encoding="utf-8")
    (full_dir / "train_example.py").write_text(
        (TEMPLATES_DIR / "train_example.py.tmpl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    if make_zip:
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in out_dir.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(out_dir.parent))

    print(f"Exported WeaselLM bundle to {out_dir}")
    print(
        f"  Depth | Physical: {dag_full.total_residual_layers} block set(s) | "
        f"Execution: {dag_full.execution_residual_layers} residual stage(s) | "
        f"Unique params: {inf_full.ledger.total_params:,} | "
        f"Execution FLOPs/token: {inf_full.ledger.flops_per_token:,}"
    )
    print(
        f"  Full  | Total: {format_params(inf_full.ledger.total_params)} ({inf_full.ledger.total_params:,}) | "
        f"Body: {format_params(inf_full.ledger.body_params)} | "
        f"Embed+Head: {format_params(inf_full.ledger.embed_head_params)}"
    )
    print(
        f"  Proxy | Total: {format_params(inf_proxy.ledger.total_params)} | "
        f"Body: {format_params(inf_proxy.ledger.body_params)} | "
        f"Baseline Match: d={baseline.d_model}, L={baseline.n_layers}, "
        f"Body={format_params(baseline.body_params)}"
    )
    print(
        f"  Roles | embedding={list(semantics_full.embedding)} head={list(semantics_full.head)} "
        f"layers={list(semantics_full.layers)} final_norm={list(semantics_full.final_norm)} "
        f"extra_heads={list(semantics_full.extra_heads)} tied={semantics_full.tied}"
    )


def _require_ui(attr: str = "run_ui_tour"):
    """Import the GUI lazily and fail with an actionable message (not a traceback).

    ``dearpygui`` is an optional extra: a user who only wants the compiler should not
    see an ImportError, and a user who wants the studio should be told exactly how to
    install it.
    """
    try:
        from weasellm.ui import app as ui_app
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on the environment
        missing = getattr(exc, "name", "dearpygui") or "dearpygui"
        raise SystemExit(
            f"WeaselLM needs the optional GUI dependency '{missing}' for this command.\n"
            f"Install it with:\n"
            f"    pip install -e \".[ui]\"\n"
            f"or, if you already have a checkout:\n"
            f"    pip install dearpygui>=2.3.1\n"
            f"The compiler-only commands (build, export) work without it."
        ) from None
    return getattr(ui_app, attr)


def main() -> None:
    import multiprocessing
    import runpy
    import sys

    multiprocessing.freeze_support()

    # Handle --internal-worker BEFORE importing any UI / DearPyGui modules (for PyInstaller --onedir)
    if len(sys.argv) >= 4 and sys.argv[1] == "--internal-worker":
        mode = sys.argv[2]
        target = Path(sys.argv[3])
        if mode == "dry-run":
            sys.argv = [str(target), "--dry-run"]
            runpy.run_path(str(target), run_name="__main__")
            return
        if mode == "wind-tunnel":
            sys.argv = [str(target), *sys.argv[4:]]
            runpy.run_path(str(target), run_name="__main__")
            return

    parser = argparse.ArgumentParser(prog="weasellm", description="WeaselLM M0 Compiler CLI")
    parser.add_argument("--dogfood-tour", type=Path, default=None, help="Run automated UI tour & dry-run to output dir")
    parser.add_argument("--ui-tour", type=Path, default=None, help="Run fast 5-screenshot visual review tour")
    sub = parser.add_subparsers(dest="command")

    build_p = sub.add_parser("build", help="Compile a preset or JSON blueprint")
    build_p.add_argument("target", help="Preset name ('llama', 'looped', 'photon') or path to architecture.json")
    build_p.add_argument("--out", type=Path, default=Path("weasellm_export"), help="Output directory")
    build_p.add_argument("--zip", action="store_true", help="Also package exported directory as .zip")
    build_p.add_argument(
        "--allow-legacy-mod-inference",
        action="store_true",
        help="INFERENCE ONLY: accept the leaky Mixture-of-Depths routing_mode='legacy' "
        "router (full-sequence top-k, future-token leakage). Refused by default; the "
        "generated source labels every legacy wrapper INFERENCE-ONLY.",
    )

    sub.add_parser("ui", help="Launch DearPyGui native desktop studio")

    args = parser.parse_args()
    if args.ui_tour is not None:
        run_ui_tour = _require_ui()
        run_ui_tour(args.ui_tour)
        return
    if args.dogfood_tour is not None:
        run_dogfood_tour = _require_ui("run_dogfood_tour")
        run_dogfood_tour(args.dogfood_tour)
        return
    if args.command == "build":
        presets = {
            "llama": build_llama_preset,
            "looped": build_looped_preset,
            "moe": build_moe_preset,
            "photon": build_photon_preset,
            "yoco": build_yoco_preset,
            "selectively_tied": build_selectively_tied_preset,
            "photon_mod_loop": build_photon_mod_loop_preset,
        }
        if args.target in presets:
            bp = presets[args.target]()
        else:
            bp = ArchBlueprint.model_validate_json(Path(args.target).read_text(encoding="utf-8"))
        try:
            export_blueprint(
                bp,
                args.out,
                make_zip=args.zip,
                allow_legacy_mod=bool(args.allow_legacy_mod_inference),
            )
        except ValueError as exc:
            raise SystemExit(f"weasellm: {exc}")
    elif args.command in ("ui", None):
        from weasellm.crash_guard import install_crash_guard
        from weasellm.logging_setup import setup_logging

        launch_app = _require_ui("launch_app")

        logger = setup_logging()
        install_crash_guard(logger)
        launch_app()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
