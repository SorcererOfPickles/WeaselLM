"""Tests for Looped, PHOTON, MoE, and ZIP export."""

from __future__ import annotations

import ast
from pathlib import Path

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import build_looped_preset, build_photon_preset
from weasellm.schema import SymbolicDim


def test_looped_preset_shared_weights() -> None:
    bp = build_looped_preset()
    res = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(res.blueprint)
    assert not dag.diagnostics

    inf = infer_shapes_and_ledger(res.blueprint, dag)
    assert not inf.diagnostics
    # Shared weights: body_params should be ~1 layer, not 16 layers
    assert inf.ledger.body_params < 15_000_000

    art = generate_pytorch(res.blueprint, dag)
    ast.parse(art.model_py)
    assert "_n_loops_layers = int(num_loops) if num_loops is not None else 16" in art.model_py


def test_photon_preset_chunk_unchunk_and_cross_attn() -> None:
    bp = build_photon_preset()
    res = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(res.blueprint)
    assert not dag.diagnostics

    inf = infer_shapes_and_ledger(res.blueprint, dag)
    # PHOTON deliberately emits informational diagnostics (sliding-window KV cache is
    # still allocated at full context; source_chunk only wires orig_len). Only real
    # errors are fatal.
    assert [d for d in inf.diagnostics if d.level == "error"] == []
    # Verify 2-level Chunk(4) -> Chunk(4) -> Unchunk(4) -> Unchunk(4) restores S
    unchunk_edge = inf.edge_shapes["pe8"]
    assert isinstance(unchunk_edge[1], SymbolicDim)
    assert (unchunk_edge[1].num, unchunk_edge[1].den) == (1, 1)

    art = generate_pytorch(res.blueprint, dag)
    ast.parse(art.model_py)
    assert "class Chunk(nn.Module):" in art.model_py
    assert "class Unchunk(nn.Module):" in art.model_py
    assert "orig_len=_orig_len_chunk2" in art.model_py
    assert "orig_len=_orig_len_chunk1" in art.model_py


def test_export_with_zip_and_bench(tmp_path: Path) -> None:
    out_dir = tmp_path / "photon_bundle"
    export_blueprint(build_photon_preset(), out_dir, make_zip=True)
    assert (out_dir / "wind_tunnel" / "bench.py").exists()
    assert (out_dir / "requirements.txt").exists()
    assert out_dir.with_suffix(".zip").exists()
