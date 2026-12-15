"""Exported train_example.py resolves the model file by path, not by module name.

Reviewer failure: in two exported packages the model file was named ``linear.py`` /
``Photon loop ffn mod.py``, and ``train_example.py`` died at line 10 with
``ModuleNotFoundError: No module named 'model'``.  The script now loads the sibling
model by file path (``model.py`` -> ``config.json['model_file']`` -> any sibling ``.py``
defining WeaselLMModel), and the export keeps ``model.py`` canonical.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset


def _small_llama():
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers, gc.max_seq_len = 1, 32
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = 64, 32, 4, 2
    return bp


def _run_train(full_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "train_example.py", *args],
        cwd=full_dir,
        capture_output=True,
        text=True,
        timeout=240,
    )


def _assert_help_and_tiny_train(full_dir: Path, model_name: str) -> None:
    help_run = _run_train(full_dir, "--help")
    assert help_run.returncode == 0, help_run.stdout + help_run.stderr
    assert "--steps" in help_run.stdout
    assert "ModuleNotFoundError" not in help_run.stderr

    train_run = _run_train(
        full_dir, "--steps", "1", "--batch-size", "1", "--seq-len", "8", "--device", "cpu"
    )
    assert train_run.returncode == 0, train_run.stdout + train_run.stderr
    assert "step 01" in train_run.stdout
    assert f"model={full_dir / model_name}" in train_run.stdout


def test_canonical_bundle_writes_model_py_and_runs(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    export_blueprint(_small_llama(), out)
    full = out / "full_model"

    assert (full / "model.py").is_file()
    cfg = json.loads((full / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_file"] == "model.py"
    assert "from model import" not in (full / "train_example.py").read_text(encoding="utf-8")

    _assert_help_and_tiny_train(full, "model.py")


@pytest.mark.parametrize(
    "new_name",
    ["linear.py", "Photon loop ffn mod.py", "光子 模型.py"],
    ids=["linear", "spaces", "chinese"],
)
def test_renamed_model_file_still_works(tmp_path: Path, new_name: str) -> None:
    out = tmp_path / "bundle"
    export_blueprint(_small_llama(), out)
    full = out / "full_model"

    (full / "model.py").rename(full / new_name)
    assert not (full / "model.py").exists()
    # config.json still records the canonical name; the sibling scan must find the
    # renamed file (spaces and Chinese names are not importable module names).
    assert json.loads((full / "config.json").read_text(encoding="utf-8"))["model_file"] == "model.py"

    _assert_help_and_tiny_train(full, new_name)


def test_config_recorded_model_file_is_used_as_fallback(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    export_blueprint(_small_llama(), out)
    full = out / "full_model"

    renamed = "custom_model.py"
    (full / "model.py").rename(full / renamed)
    cfg_path = full / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["model_file"] = renamed
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    _assert_help_and_tiny_train(full, renamed)
