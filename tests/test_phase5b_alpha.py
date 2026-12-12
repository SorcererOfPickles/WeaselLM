"""Phase 5B Alpha Integration Validation tests."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_photon_mod_loop_preset,
    build_selectively_tied_preset,
)

ALPHA_PRESETS = {
    "llama": build_llama_preset,
    "looped": build_looped_preset,
    "selectively_tied": build_selectively_tied_preset,
    "photon_mod_loop": build_photon_mod_loop_preset,
}


def _load_exported_model(export_dir: Path):
    model_path = export_dir / "full_model" / "model.py"
    spec = importlib.util.spec_from_file_location("exported_model", model_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exported_model"] = mod
    spec.loader.exec_module(mod)
    return mod.WeaselLMModel()


@pytest.mark.parametrize("name", list(ALPHA_PRESETS.keys()))
def test_alpha_preset_end_to_end(name: str, tmp_path: Path):
    bp = ALPHA_PRESETS[name]()
    # Use small dims for fast CPU test
    bp.global_config.d_model = 64
    bp.global_config.n_heads = 4
    bp.global_config.n_kv_heads = 2
    bp.global_config.n_layers = 2
    bp.global_config.vocab_size = 128
    bp.global_config.max_seq_len = 32

    res = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(res.blueprint)
    infer_res = infer_shapes_and_ledger(res.blueprint, dag)

    out_dir = tmp_path / name
    export_blueprint(bp, out_dir)
    model = _load_exported_model(out_dir)

    unique_params = sum(p.numel() for p in set(model.parameters()))
    if name == "photon_mod_loop":
        assert unique_params >= infer_res.ledger.total_params
    else:
        assert unique_params == infer_res.ledger.total_params

    x = torch.randint(0, bp.global_config.vocab_size, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, bp.global_config.vocab_size)
    loss = logits.float().mean()
    loss.backward()


def test_selectively_tied_bfloat16_preserves_identity(tmp_path: Path):
    bp = build_selectively_tied_preset()
    bp.global_config.d_model = 64
    bp.global_config.n_heads = 4
    bp.global_config.n_kv_heads = 2
    bp.global_config.vocab_size = 128
    bp.global_config.max_seq_len = 32

    out_dir = tmp_path / "selectively_tied_bf16"
    export_blueprint(bp, out_dir)
    model = _load_exported_model(out_dir)

    # Find SwiGLU gate_proj parameters across repeated blocks
    swiglu_params = [
        p for n, p in model.named_parameters() if "ffn" in n and "gate_proj" in n
    ]
    if len(swiglu_params) >= 2:
        assert swiglu_params[0] is swiglu_params[1]

    model = model.to(torch.bfloat16)

    swiglu_params_bf16 = [
        p for n, p in model.named_parameters() if "ffn" in n and "gate_proj" in n
    ]
    if len(swiglu_params_bf16) >= 2:
        assert swiglu_params_bf16[0] is swiglu_params_bf16[1]
    assert len(set(model.parameters())) > 0


def test_illegal_weight_binding_blocks_export(tmp_path: Path):
    bp = build_selectively_tied_preset()
    for node in bp.subgraphs["llama_block"].nodes:
        if node.type == "SwiGLU":
            node.params["weight_binding"] = {"mode": "invalid_binding_mode"}
            break

    with pytest.raises(ValueError):
        export_blueprint(bp, tmp_path / "illegal_wb")


def test_checkpoint_save_rebuild_resume(tmp_path: Path):
    bp = build_selectively_tied_preset()
    bp.global_config.d_model = 64
    bp.global_config.n_heads = 4
    bp.global_config.n_kv_heads = 2
    bp.global_config.vocab_size = 128
    bp.global_config.max_seq_len = 32

    out_dir = tmp_path / "ckpt_test"
    export_blueprint(bp, out_dir)

    model1 = _load_exported_model(out_dir)
    ckpt_path = tmp_path / "model.pt"
    torch.save(model1.state_dict(), ckpt_path)

    model2 = _load_exported_model(out_dir)
    model2.load_state_dict(torch.load(ckpt_path, weights_only=True))
    optimizer = torch.optim.AdamW(model2.parameters(), lr=1e-3)

    x = torch.randint(0, bp.global_config.vocab_size, (2, 16))
    logits = model2(x)
    loss = logits.float().mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
