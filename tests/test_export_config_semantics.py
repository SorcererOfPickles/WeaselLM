"""Regression: exported config semantics vs loop physical depth.

The exported config has two legitimately different notions of depth:

* top-level ``n_layers`` -- the design-time ``global_config.n_layers``
  (``$n_layers``) kept for backward compatibility;
* ``semantics.n_layers`` -- the PHYSICAL residual depth the generated model exposes
  as ``SEMANTICS["n_layers"]`` (``inner_layers`` for a fully-tied loop; 16 for the
  Looped preset);
* ``depth`` -- physical / execution layers, unique params and execution FLOPs.

The shared flat trainer must compare the authoritative ``semantics`` block (and the
``depth.physical_residual_layers`` consistency) against the model, and compare the
top-level design fields against the model's design fields -- never design ``n_layers``
against physical depth.  Real shape mismatches must still be refused.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets import (
    build_huginn_preset,
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_mod_loop_preset,
    build_photon_preset,
    build_selectively_tied_preset,
    build_yoco_preset,
)
from weasellm.project import Project


def _shrink(bp, *, n_layers: int | None = None):
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.max_seq_len = 32
    if n_layers is not None:
        gc.n_layers = n_layers
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = 64, 32, 4, 2
    return bp


def _single_block_loop(bp, *, n_layers: int):
    """Explicit old-style fully-tied loop: 1 physical block x n_layers passes.

    The Looped preset itself is now 16 distinct layers executed for 2 passes, so a
    test that needs design != physical depth must construct the single-block loop on
    purpose (Loop node, body_layers=1, times=N, all components repeat_shared).
    """
    _shrink(bp, n_layers=n_layers)
    for node in bp.graph.nodes:
        if node.type in ("Repeat", "Loop"):
            node.type = "Loop"
            node.params.pop("mode", None)
            node.params["body_layers"] = 1
            node.params["times"] = "$n_layers"
            node.params["loop_norm"] = False
            node.params.pop("share_weights", None)
            node.params.pop("inner_layers", None)
    return bp


def _load_module(path: Path):
    name = f"_cfg_semantics_{abs(hash(str(path))) & 0xFFFFFF}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _run_train(train_py: Path, model_py: Path, config_path: Path, cwd: Path):
    return subprocess.run(
        [
            sys.executable,
            str(train_py),
            "--model",
            str(model_py),
            "--config",
            str(config_path),
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--seq-len",
            "8",
            "--device",
            "cpu",
            "--no-record",
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_looped_and_photon_loop_configs_pass_trainer_compatibility(tmp_path: Path) -> None:
    """Design depth != physical depth must pass for looped and PHOTON-loop exports."""
    project = Project.create(tmp_path / "proj")
    photon_loop = _shrink(build_photon_mod_loop_preset(), n_layers=2)
    # Turn the second encoder stack into a weight-shared loop: design 2, physical 5,
    # execution 6 -- the same design/physical/execution split as the hand-built
    # "Photon loop" export that originally failed.
    for node in photon_loop.graph.nodes:
        if node.type == "Repeat" and node.id == "enc2":
            node.params["share_weights"] = True
    models = {
        "loop": _single_block_loop(build_looped_preset(), n_layers=3),
        "Photon loop": photon_loop,
    }
    entries = {name: project.add_model(name, bp) for name, bp in models.items()}
    results = {r.name: r for r in project.export_all()}

    train_module = _load_module(project.exports_dir / "train.py")
    for name, entry in entries.items():
        result = results[name]
        config = json.loads(result.config_path.read_text(encoding="utf-8"))
        model = _load_module(result.python_path)

        # The looped/PHOTON config must have design != physical depth.
        assert config["n_layers"] == config["semantics"]["design_n_layers"]
        assert config["n_layers"] != config["semantics"]["n_layers"]
        # The authoritative semantics block agrees with the model's SEMANTICS.
        assert config["semantics"]["n_layers"] == model.SEMANTICS["n_layers"]
        assert config["semantics"] == model.SEMANTICS
        assert config["n_layers"] == model.SEMANTICS["design_n_layers"]
        assert config["depth"]["physical_residual_layers"] == model.SEMANTICS["n_layers"]
        assert (
            config["depth"]["execution_residual_layers"]
            != config["depth"]["physical_residual_layers"]
        )

        # The compatibility check must not compare design n_layers with physical depth.
        train_module.check_config_compatible(
            model, result.python_path, config, result.config_path
        )
        proc = _run_train(
            project.exports_dir / "train.py",
            result.python_path,
            result.config_path,
            project.root,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "step 01" in proc.stdout
        assert f"depth: physical={model.SEMANTICS['n_layers']}" in proc.stdout

        # The manifest id still names the entry (the looped model is not skipped).
        assert entry.model_id


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda c: c.__setitem__("vocab_size", c["vocab_size"] + 1), "vocab_size differs"),
        (lambda c: c.__setitem__("d_model", c["d_model"] + 1), "d_model differs"),
        (lambda c: c.__setitem__("n_heads", c["n_heads"] + 1), "n_heads differs"),
        (lambda c: c.__setitem__("n_kv_heads", c["n_kv_heads"] + 1), "n_kv_heads differs"),
        (lambda c: c.__setitem__("n_layers", c["n_layers"] + 1), "n_layers differs"),
        (
            lambda c: c["semantics"].__setitem__("vocab_size", c["vocab_size"] + 1),
            "semantics.vocab_size differs",
        ),
        (
            lambda c: c["semantics"].__setitem__("d_model", c["d_model"] + 1),
            "semantics.d_model differs",
        ),
        (
            lambda c: c["semantics"].__setitem__(
                "n_layers", c["semantics"]["n_layers"] + 1
            ),
            "semantics.n_layers differs",
        ),
        (
            lambda c: c["semantics"].__setitem__("n_heads", c["n_heads"] + 1),
            "semantics.n_heads differs",
        ),
        (
            lambda c: c["semantics"].__setitem__("n_kv_heads", c["n_kv_heads"] + 1),
            "semantics.n_kv_heads differs",
        ),
        (
            lambda c: c["depth"].__setitem__(
                "physical_residual_layers",
                c["depth"]["physical_residual_layers"] + 1,
            ),
            "depth.physical_residual_layers differs",
        ),
        (lambda c: c.__setitem__("model_file", "another_model.py"), "incompatible config"),
    ],
)
def test_genuinely_mismatched_config_is_still_refused(tmp_path: Path, mutate, expected) -> None:
    project = Project.create(tmp_path / "proj")
    entry = project.add_model(
        "loop", _single_block_loop(build_looped_preset(), n_layers=3)
    )
    result = project.export_model(entry.model_id)
    model = _load_module(result.python_path)
    config = json.loads(result.config_path.read_text(encoding="utf-8"))
    train_module = _load_module(project.exports_dir / "train.py")

    # The untouched looped config passes (sanity check for the mutation).
    train_module.check_config_compatible(
        model, result.python_path, config, result.config_path
    )

    bad = copy.deepcopy(config)
    mutate(bad)
    with pytest.raises(SystemExit) as excinfo:
        train_module.check_config_compatible(
            model, result.python_path, bad, result.config_path
        )
    message = str(excinfo.value)
    assert "does not match" in message or "incompatible config" in message
    assert expected in message


def test_config_semantics_matches_model_semantics_for_all_presets(tmp_path: Path) -> None:
    """Every preset exports a semantics block identical to the model's SEMANTICS."""
    builders = [
        build_llama_preset,
        build_looped_preset,
        build_selectively_tied_preset,
        build_photon_preset,
        build_photon_mod_loop_preset,
        build_moe_preset,
        build_huginn_preset,
        build_yoco_preset,
    ]
    for builder in builders:
        bp = resolve_blueprint(builder()).blueprint
        dag = analyze_dag(bp)
        art = generate_pytorch(bp, dag)
        cfg = json.loads(art.config_json)
        path = tmp_path / f"{builder.__name__}_model.py"
        path.write_text(art.model_py, encoding="utf-8")
        model = _load_module(path)

        assert cfg["semantics"] == model.SEMANTICS, builder.__name__
        assert cfg["semantics"]["n_layers"] == dag.total_residual_layers, builder.__name__
        assert cfg["semantics"]["n_layers"] == model.SEMANTICS["n_layers"], builder.__name__
        assert cfg["depth"]["physical_residual_layers"] == dag.total_residual_layers
        assert cfg["depth"]["execution_residual_layers"] == dag.execution_residual_layers
        # Top-level n_layers is the design-time declared value; the model exposes the
        # same design-time value separately so the trainer can check it.
        assert cfg["n_layers"] == model.SEMANTICS["design_n_layers"], builder.__name__
        assert model.SEMANTICS["design_n_layers"] == bp.global_config.n_layers
        assert model.SEMANTICS["n_heads"] == bp.global_config.n_heads, builder.__name__
        assert model.SEMANTICS["n_kv_heads"] == bp.global_config.n_kv_heads, builder.__name__

    # The Looped preset uses a dedicated Loop node: 16 distinct layers (physical
    # depth) executed twice (execution depth 32); design n_layers is 16.
    assert any(n.type == "Loop" for n in build_looped_preset().graph.nodes)
    looped = resolve_blueprint(build_looped_preset()).blueprint
    looped_dag = analyze_dag(looped)
    assert looped_dag.total_residual_layers == 16
    assert looped_dag.execution_residual_layers == 32
    assert looped.global_config.n_layers == 16
    for name in ("photon", "selectively_tied"):
        bp = resolve_blueprint(
            build_photon_preset()
            if name == "photon"
            else build_selectively_tied_preset()
        ).blueprint
        dag = analyze_dag(bp)
        assert dag.total_residual_layers != bp.global_config.n_layers, name
