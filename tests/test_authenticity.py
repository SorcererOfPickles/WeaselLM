"""Authenticity checks: GQA kv_dim, gated shared-expert MoE, runnable Wrangle formula."""

from __future__ import annotations

import subprocess
import sys

from weasellm.main import export_blueprint
from weasellm.presets import build_llama_preset, build_moe_preset


def _dry_run(tmp_path, bp) -> subprocess.CompletedProcess:
    out = tmp_path / "bundle"
    export_blueprint(bp, out)
    return subprocess.run(
        [sys.executable, str(out / "full_model" / "model.py"), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_l3_attention_uses_true_gqa_kv_dim() -> None:
    bp = build_llama_preset()
    from weasellm.ui.state import AppState

    state = AppState()
    state.blueprint = bp
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    l3 = state.blueprint.l3_graphs["attn"]
    k_proj = next(n for n in l3.nodes if n.id == "k_proj")
    v_proj = next(n for n in l3.nodes if n.id == "v_proj")

    from weasellm.compiler.resolve import resolve_blueprint

    resolved = resolve_blueprint(state.blueprint).blueprint.l3_graphs["attn"]
    rk = next(n for n in resolved.nodes if n.id == "k_proj")
    rv = next(n for n in resolved.nodes if n.id == "v_proj")
    # d_model=1024, n_heads=16, n_kv_heads=4 -> kv_dim = 4 * 64 = 256
    assert k_proj.params["out_dim"] == "$kv_dim"
    assert rk.params["out_dim"] == 256
    assert rv.params["out_dim"] == 256


def test_moe_shared_expert_with_sigmoid_gate_runs(tmp_path) -> None:
    bp = build_moe_preset()
    for sg in bp.subgraphs.values():
        for n in sg.nodes:
            if n.type == "MoE":
                n.params["shared_expert"] = True
                n.params["shared_expert_gate"] = True
    proc = _dry_run(tmp_path, bp)
    assert proc.returncode == 0, proc.stderr
    assert "DRY-RUN OK" in proc.stdout
    code = (tmp_path / "bundle" / "full_model" / "model.py").read_text(encoding="utf-8")
    assert "self.shared_gate = nn.Linear(dim, 1, bias=False)" in code
    assert "torch.sigmoid(self.shared_gate(x_flat)) * shared" in code


def test_wrangle_gated_formula_runs(tmp_path) -> None:
    bp = build_llama_preset()
    from weasellm.ui.state import AppState

    state = AppState()
    state.blueprint = bp
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    wr = next(n for n in state.blueprint.l3_graphs["attn"].nodes if n.type == "TensorWrangle")
    wr.params["init_code"] = "self.lam = nn.Parameter(torch.tensor(2.0))"
    wr.params["forward_code"] = "out = x * torch.sigmoid(self.lam)"

    proc = _dry_run(tmp_path, state.blueprint)
    assert proc.returncode == 0, proc.stderr
    assert "DRY-RUN OK" in proc.stdout
