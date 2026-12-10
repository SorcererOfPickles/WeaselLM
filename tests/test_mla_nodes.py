"""Verify full DeepSeek-style MLA built purely from L3 atomic nodes (Linear + Norm + RoPE + Concat + SDPA_Core)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets import build_llama_preset
from weasellm.schema import EdgeDef, NodeDef, SubgraphDef


def test_mla_multi_node_l3_graph_runs_and_is_causal(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_llama_preset())
    d = bp.global_config.d_model  # 256
    h = bp.global_config.n_heads  # 4
    d_nope = 48
    d_rope = 16
    # Build DeepSeek MLA in L3: c_Q + c_KV + Norm + decoupled RoPE + per-head Concat + SDPA_Core(rope_mode="none")
    bp.l3_graphs["llama_block.attn"] = SubgraphDef(
        inputs=["x"],
        outputs=["out"],
        nodes=[
            NodeDef(id="c_q", type="Linear", params={"in_dim": d, "out_dim": 64, "bias": False}),
            NodeDef(id="q_norm", type="RMSNorm", params={"dim": 64}),
            NodeDef(id="q_c", type="Linear", params={"in_dim": 64, "out_dim": h * d_nope, "bias": False}),
            NodeDef(id="q_r_proj", type="Linear", params={"in_dim": 64, "out_dim": h * d_rope, "bias": False}),
            NodeDef(id="q_r", type="RoPE", params={"n_heads": h, "rope_base": 10000.0}),
            NodeDef(id="q_cat", type="Concat", params={"dim": -1, "num_inputs": 2, "n_heads": h}),
            NodeDef(id="c_kv", type="Linear", params={"in_dim": d, "out_dim": 64, "bias": False}),
            NodeDef(id="kv_norm", type="RMSNorm", params={"dim": 64}),
            NodeDef(id="k_c", type="Linear", params={"in_dim": 64, "out_dim": h * d_nope, "bias": False}),
            NodeDef(id="k_r_proj", type="Linear", params={"in_dim": d, "out_dim": d_rope, "bias": False}),
            NodeDef(id="k_r", type="RoPE", params={"n_heads": 1, "rope_base": 10000.0}),
            NodeDef(id="k_cat", type="Concat", params={"dim": -1, "num_inputs": 2, "n_heads": h}),
            NodeDef(id="v_proj", type="Linear", params={"in_dim": 64, "out_dim": d, "bias": False}),
            NodeDef(id="sdpa", type="SDPA_Core", params={"n_heads": h, "n_kv_heads": h, "rope_mode": "none", "mask_type": "causal"}),
            NodeDef(id="o_proj", type="Linear", params={"in_dim": d, "out_dim": d, "bias": False}),
        ],
        edges=[
            EdgeDef(id="m1", **{"from": "in:x", "to": "c_q:x"}),
            EdgeDef(id="m2", **{"from": "c_q:out", "to": "q_norm:x"}),
            EdgeDef(id="m3", **{"from": "q_norm:out", "to": "q_c:x"}),
            EdgeDef(id="m4", **{"from": "q_norm:out", "to": "q_r_proj:x"}),
            EdgeDef(id="m5", **{"from": "q_r_proj:out", "to": "q_r:x"}),
            EdgeDef(id="m6", **{"from": "q_c:out", "to": "q_cat:in_0"}),
            EdgeDef(id="m7", **{"from": "q_r:out", "to": "q_cat:in_1"}),
            EdgeDef(id="m8", **{"from": "in:x", "to": "c_kv:x"}),
            EdgeDef(id="m9", **{"from": "c_kv:out", "to": "kv_norm:x"}),
            EdgeDef(id="m10", **{"from": "kv_norm:out", "to": "k_c:x"}),
            EdgeDef(id="m11", **{"from": "in:x", "to": "k_r_proj:x"}),
            EdgeDef(id="m12", **{"from": "k_r_proj:out", "to": "k_r:x"}),
            EdgeDef(id="m13", **{"from": "k_c:out", "to": "k_cat:in_0"}),
            EdgeDef(id="m14", **{"from": "k_r:out", "to": "k_cat:in_1"}),
            EdgeDef(id="m15", **{"from": "kv_norm:out", "to": "v_proj:x"}),
            EdgeDef(id="m16", **{"from": "q_cat:out", "to": "sdpa:q"}),
            EdgeDef(id="m17", **{"from": "k_cat:out", "to": "sdpa:k"}),
            EdgeDef(id="m18", **{"from": "v_proj:out", "to": "sdpa:v"}),
            EdgeDef(id="m19", **{"from": "sdpa:out", "to": "o_proj:x"}),
            EdgeDef(id="m20", **{"from": "o_proj:out", "to": "out:out"}),
        ],
    )
    res = resolve_blueprint(bp).blueprint
    art = generate_pytorch(res, analyze_dag(res))
    p = tmp_path / "mla_model.py"
    p.write_text(art.model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("mla_model", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.WeaselLMModel()
    x1 = torch.randint(0, bp.global_config.vocab_size, (1, 16))
    x2 = x1.clone()
    x2[0, -1] = (x2[0, -1] + 1) % bp.global_config.vocab_size

    model.train()
    _, loss, _ = model(x1, labels=x1)
    loss.backward()
    assert torch.isfinite(loss)

    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x1)[:, :-1], model(x2)[:, :-1], atol=1e-5, rtol=1e-5)


def test_native_mla_matrix_absorption_exact_equivalence(tmp_path: Path) -> None:
    """Verify native MLA training path vs matrix-absorbed incremental KV cache path are mathematically identical."""
    bp = build_proxy_blueprint(build_llama_preset())
    for n in bp.subgraphs["llama_block"].nodes:
        if n.type == "Attention":
            n.type = "MLA"
            n.params = {
                "dim": "$d_model",
                "n_heads": "$n_heads",
                "kv_lora_rank": 64,
                "q_lora_rank": 64,
                "qk_nope_head_dim": 48,
                "qk_rope_head_dim": 16,
                "v_head_dim": 64,
                "rope_base": 10000.0,
            }
    res = resolve_blueprint(bp).blueprint
    art = generate_pytorch(res, analyze_dag(res))
    p = tmp_path / "native_mla.py"
    p.write_text(art.model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("native_mla", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mla = mod.MLA(dim=256, n_heads=4, kv_lora_rank=64, q_lora_rank=64, qk_nope_head_dim=48, qk_rope_head_dim=16, v_head_dim=64)
    mla.eval()
    x = torch.randn(2, 12, 256)
    with torch.no_grad():
        # 1. Standard training path (SDPA)
        y_train = mla(x, use_cache=False)
        # 2. Matrix-absorbed full prefill path
        y_prefill, cache_full = mla(x, use_cache=True)
        assert cache_full[0].shape == (2, 12, 64)   # compressed c_kv only
        assert cache_full[1].shape == (2, 1, 12, 16)  # shared k_rope only
        assert torch.allclose(y_train, y_prefill, atol=1e-4, rtol=1e-4)

        # 3. Matrix-absorbed incremental token-by-token decoding
        cache = None
        ys = []
        for t in range(12):
            yt, cache = mla(x[:, t : t + 1, :], kv_cache=cache, use_cache=True)
            ys.append(yt)
        y_inc = torch.cat(ys, dim=1)
        assert torch.allclose(y_train, y_inc, atol=1e-4, rtol=1e-4)
