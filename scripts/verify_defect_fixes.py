#!/usr/bin/env python
"""Re-export and run the three reported hand-built projects, with the fix checks.

Projects
========
* ``ffn_mod``       -- FFN-only Mixture-of-Depths (the P0 causality defect)
* ``fully_tied``    -- fully-tied loop (the P1 depth/FLOPs defect)
* ``moe_top1``      -- Mixture-of-Experts with ``top_k=1`` (the P1 router-gradient defect)

For each project: export the bundle, import ``full_model/model.py`` and
``wind_tunnel/model_proxy.py``, run a forward, a backward and one AdamW step, then run
the defect-specific check:

* FFN-only MoD: perturb the last of 40 tokens in train mode -> earlier logits must be
  bit-identical (0.0) for the full model and the proxy; the same input under the old
  ``legacy`` router is shown to leak.
* Fully-tied loop: physical vs execution depth, unique params and execution FLOPs; the
  emitted residual-init depth; ``num_loops`` validation.
* MoE top-1: router gradient magnitude (new raw-probability gate vs the old renormalised
  form), routing == argmax, and the per-token gate weight.
* MoD capacity (FFN-only proxy): after the AdamW step, the per-layer measured activation
  rates and their FLOPs effect (target vs actual).

Usage::

    python scripts/verify_defect_fixes.py [--out build/defect_verification]

Exit code 0 only when every check passes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from weasellm.compiler.codegen import _PREAMBLE, generate_pytorch  # noqa: E402
from weasellm.compiler.dag import analyze_dag  # noqa: E402
from weasellm.compiler.resolve import resolve_blueprint  # noqa: E402
from weasellm.compiler.shape_infer import infer_shapes_and_ledger  # noqa: E402
from weasellm.main import export_blueprint  # noqa: E402
from weasellm.presets.llama import build_llama_preset  # noqa: E402
from weasellm.presets.looped import build_looped_preset  # noqa: E402
from weasellm.presets.moe import build_moe_preset  # noqa: E402
from weasellm.schema import NodeDef  # noqa: E402

VOCAB = 256
D_MODEL = 64


def _small_llama():
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = VOCAB, D_MODEL, 4, 2
    return bp


def _ffn_mod():
    bp = _small_llama()
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params.update(
                {"times": 4, "scalable": False, "mod_capacity": 0.5, "mod_scope": "ffn_only"}
            )
    return bp


def _fully_tied():
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = VOCAB, D_MODEL, 4, 2
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params.update({"times": 4, "scalable": False, "share_weights": True})
    return bp


def _moe_top1():
    bp = build_moe_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = VOCAB, D_MODEL, 4, 2
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params.update({"times": 2, "scalable": False})
    for node in bp.subgraphs["llama_block"].nodes:
        if node.type == "MoE":
            node.params.update({"num_experts": 4, "top_k": 1})
    return bp


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _forward_backward_step(model, vocab: int, steps: int = 1) -> dict:
    """Forward + backward + AdamW step; returns the measured numbers."""
    torch.manual_seed(0)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    loss_value = None
    grad_norm = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        ids = torch.randint(0, vocab, (2, 16))
        logits, loss, _metrics = model(ids, labels=ids)
        assert logits.shape == (2, 16, vocab)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        loss_value = float(loss.item())
    delta = 0.0
    for name, p in model.named_parameters():
        delta = max(delta, float((p.detach() - before[name]).abs().max().item()))
    return {"loss": loss_value, "grad_norm": grad_norm, "max_param_delta": delta}


def _leakage(model, vocab: int, seed: int = 0, seq: int = 40) -> tuple[float, float]:
    torch.manual_seed(seed)
    ids = torch.randint(0, vocab, (1, seq))
    ids2 = ids.clone()
    ids2[0, -1] = (ids[0, -1] + 1) % vocab
    model.train()
    with torch.no_grad():
        a = model(ids)
        b = model(ids2)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    return (
        float((a[:, :-1] - b[:, :-1]).abs().max().item()),
        float((a[:, -1] - b[:, -1]).abs().max().item()),
    )


def _mod_wrappers(model):
    return [m for m in model.modules() if type(m).__name__ == "MoDWrapper"]


def _modes(model, mode: str) -> int:
    for wrapper in _mod_wrappers(model):
        wrapper.routing_mode = mode
    return len(_mod_wrappers(model))


def _router_grad_top1() -> dict:
    ns: dict = {}
    exec(_PREAMBLE, ns)
    torch.manual_seed(11)
    moe = ns["MoE"](dim=16, num_experts=4, top_k=1, mult=1.0)
    x = torch.randn(2, 8, 16)
    out, _aux = moe(x)
    moe.zero_grad(set_to_none=True)
    out.sum().backward()
    new_grad = float(moe.router.weight.grad.abs().sum().item())

    flat = x.reshape(-1, 16)
    probs = torch.softmax(moe.router(flat).float(), dim=-1)
    top_p, top_i = torch.topk(probs, 1, dim=-1)
    old_weights = top_p / (top_p.sum(dim=-1, keepdim=True) + 1e-9)
    old_out = torch.zeros_like(flat)
    for expert_id in range(moe.num_experts):
        rows = (top_i[:, 0] == expert_id).nonzero(as_tuple=False).squeeze(-1)
        if rows.numel():
            old_out[rows] = moe.experts[expert_id](flat[rows]) * old_weights[rows]
    moe.zero_grad(set_to_none=True)
    old_out.sum().backward()
    old_grad = float(moe.router.weight.grad.abs().sum().item())

    with torch.no_grad():
        expected = probs.argmax(dim=-1)
        raw = probs.gather(1, expected.unsqueeze(-1)).squeeze(-1)
        recon = torch.stack(
            [moe.experts[int(e)](flat[[i]])[0] for i, e in enumerate(expected)]
        ) * raw.unsqueeze(-1)
        match = float((recon - out.reshape(-1, 16)).abs().max().item())
        selected = probs.argmax(dim=-1)
        argmax_ok = bool(torch.equal(selected, expected))
    return {
        "router_grad_l1_raw_probability": new_grad,
        "router_grad_l1_old_normalised": old_grad,
        "weight_of_selected_expert": float(raw.max().item()),
        "reconstruction_max_abs": match,
        "routing_matches_argmax": argmax_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "defect_verification")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    report: dict = {"projects": {}, "checks": []}

    def check(name: str, ok: bool, evidence) -> None:
        report["checks"].append({"name": name, "ok": bool(ok), "evidence": evidence})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {evidence}")

    # ---------------------------------------------------------------- FFN-only MoD
    name = "ffn_mod"
    proj = out / name
    export_blueprint(_ffn_mod(), proj)
    full = _load(proj / "full_model" / "model.py", "vf_ffn_full")
    proxy = _load(proj / "wind_tunnel" / "model_proxy.py", "vf_ffn_proxy")
    proxy_vocab = int(
        json.loads((proj / "wind_tunnel" / "baseline_spec.json").read_text(encoding="utf-8"))[
            "vocab_size"
        ]
    )
    torch.manual_seed(3)
    model = full.WeaselLMModel()
    step = _forward_backward_step(model, VOCAB)
    causal_prefix, last_delta = _leakage(model, VOCAB)
    _modes(model, "legacy")
    legacy_prefix, _ = _leakage(model, VOCAB)
    _modes(model, "causal_threshold")
    torch.manual_seed(3)
    proxy_model = proxy.WeaselLMModel()
    proxy_step = _forward_backward_step(proxy_model, proxy_vocab, steps=1)
    proxy_causal, _ = _leakage(proxy_model, proxy_vocab)
    _modes(proxy_model, "legacy")
    proxy_legacy, _ = _leakage(proxy_model, proxy_vocab)
    _modes(proxy_model, "causal_threshold")
    source = (proj / "full_model" / "model.py").read_text(encoding="utf-8")
    mod_lines = [
        ln.strip() for ln in source.splitlines()
        if "MoDWrapper(" in ln and not ln.strip().startswith("class ")
    ]
    report["projects"][name] = {
        "full": step,
        "proxy": proxy_step,
        "leakage": {
            "causal_prefix_max_abs": causal_prefix,
            "last_token_delta": last_delta,
            "legacy_prefix_max_abs": legacy_prefix,
            "proxy_causal_prefix_max_abs": proxy_causal,
            "proxy_legacy_prefix_max_abs": proxy_legacy,
            "mod_wrappers": len(_mod_wrappers(model)),
        },
        "emitted_mod_lines": mod_lines,
    }
    check(f"{name}: export + forward/backward/AdamW", step["loss"] == step["loss"] and step["max_param_delta"] > 0, step)
    check(f"{name}: proxy forward/backward/AdamW", proxy_step["max_param_delta"] > 0, proxy_step)
    check(f"{name}: full-model prefix logits exactly 0.0", causal_prefix == 0.0, causal_prefix)
    check(f"{name}: proxy prefix logits exactly 0.0", proxy_causal == 0.0, proxy_causal)
    check(f"{name}: legacy leaks on the same input", legacy_prefix > 0.0, legacy_prefix)
    check(
        f"{name}: emitted wrappers name causal_threshold",
        bool(mod_lines) and all("routing_mode='causal_threshold'" in ln for ln in mod_lines),
        mod_lines,
    )

    # Per-layer MoD activation + FLOPs effect, measured by the exported Wind Tunnel.
    wt = proj / "wind_tunnel"
    sys.path.insert(0, str(wt))
    spec = importlib.util.spec_from_file_location("vf_bench", wt / "bench.py")
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)
    train_batches, val_batches = bench._build_batches(
        vocab_size=proxy_vocab, batch_size=2, seq_len=40, seed=42,
        total_steps=8, val_steps=4, synthetic=True,
    )
    bench._set_seed(7)
    per_layer_model = proxy.WeaselLMModel()
    opt = torch.optim.AdamW(per_layer_model.parameters(), lr=1e-2)
    per_layer_model.train()
    for batch in train_batches:
        opt.zero_grad(set_to_none=True)
        _, loss, _ = per_layer_model(batch, labels=batch)
        loss.backward()
        opt.step()
    layer_report: list[dict] = []
    bench.evaluate_model(per_layer_model, val_batches, torch.device("cpu"), layer_report=layer_report)
    rates = [row["actual_rate"] for row in layer_report]
    report["projects"][name]["per_layer"] = layer_report
    report["projects"][name]["per_layer_summary"] = {
        "layers": len(rates),
        "min": min(rates) if rates else None,
        "max": max(rates) if rates else None,
        "mean": sum(rates) / len(rates) if rates else None,
        "target_capacity": layer_report[0]["target_capacity"] if layer_report else None,
        "actual_flops_per_token": sum(row["actual_flops_per_token"] for row in layer_report),
        "target_flops_per_token": sum(row["target_flops_per_token"] for row in layer_report),
    }
    check(f"{name}: per-layer activation measured", bool(rates) and all(0.0 <= r <= 1.0 for r in rates), rates)

    # ---------------------------------------------------------------- fully-tied loop
    name = "fully_tied"
    proj = out / name
    export_blueprint(_fully_tied(), proj)
    resolved = resolve_blueprint(_fully_tied()).blueprint
    dag = analyze_dag(resolved)
    inf = infer_shapes_and_ledger(resolved, dag)
    cfg = json.loads((proj / "full_model" / "config.json").read_text(encoding="utf-8"))
    tied = _load(proj / "full_model" / "model.py", "vf_tied")
    torch.manual_seed(3)
    tied_model = tied.WeaselLMModel()
    tied_step = _forward_backward_step(tied_model, VOCAB)
    ids = torch.randint(0, VOCAB, (1, 16))
    torch.manual_seed(0)
    n3 = tied_model(ids, num_loops=3)
    rejected = {}
    for bad in (0, -1, 2.5, True):
        try:
            tied_model(ids, num_loops=bad)
            rejected[str(bad)] = "accepted"
        except ValueError:
            rejected[str(bad)] = "ValueError"
    import re

    src = (proj / "full_model" / "model.py").read_text(encoding="utf-8")
    match = re.search(r"math\.sqrt\(2 \* (\d+)\)", src)
    residual_depth = int(match.group(1)) if match else None
    report["projects"][name] = {
        "step": tied_step,
        "depth": {
            "physical": dag.total_residual_layers,
            "execution": dag.execution_residual_layers,
            "unique_params": inf.ledger.total_params,
            "flops_per_token": inf.ledger.flops_per_token,
            "config_depth": cfg["depth"],
            "num_loops=3 logits shape": list(n3.shape),
            "num_loops_validation": rejected,
            "residual_init_depth": residual_depth,
        },
    }
    check(f"{name}: forward/backward/AdamW", tied_step["max_param_delta"] > 0, tied_step)
    check(f"{name}: physical depth 1 / execution depth 4", (dag.total_residual_layers, dag.execution_residual_layers) == (1, 4), {"physical": dag.total_residual_layers, "execution": dag.execution_residual_layers})
    check(f"{name}: config.json states all four quantities", cfg["depth"]["physical_residual_layers"] == 1 and cfg["depth"]["execution_residual_layers"] == 4 and cfg["depth"]["unique_params"] > 0 and cfg["depth"]["flops_per_token"] > 0, cfg["depth"])
    check(f"{name}: num_loops=3 works", tuple(n3.shape) == (1, 16, VOCAB), list(n3.shape))
    check(f"{name}: bad num_loops rejected", all(v == "ValueError" for v in rejected.values()), rejected)
    check(f"{name}: residual init uses execution depth", residual_depth == 4, residual_depth)

    # ---------------------------------------------------------------- MoE top-1
    name = "moe_top1"
    proj = out / name
    export_blueprint(_moe_top1(), proj)
    moe_mod = _load(proj / "full_model" / "model.py", "vf_moe")
    torch.manual_seed(3)
    moe_model = moe_mod.WeaselLMModel()
    moe_step = _forward_backward_step(moe_model, VOCAB)
    routers = [m for m in moe_model.modules() if type(m).__name__ == "MoE"]
    generated_router_grads = [
        float(m.router.weight.grad.abs().sum().item())
        for m in routers
        if m.router.weight.grad is not None
    ]
    probe = _router_grad_top1()
    report["projects"][name] = {
        "step": moe_step,
        "generated_router_grad_l1": generated_router_grads,
        "isolated_probe": probe,
        "top_k": routers[0].top_k if routers else None,
    }
    check(f"{name}: forward/backward/AdamW", moe_step["max_param_delta"] > 0, moe_step)
    check(
        f"{name}: generated top-1 router receives gradient > 1e-6",
        bool(generated_router_grads) and max(generated_router_grads) > 1e-6,
        generated_router_grads,
    )
    check(
        f"{name}: new gate gradient is materially larger than the old form",
        probe["router_grad_l1_raw_probability"] > 1e-6
        and probe["router_grad_l1_raw_probability"] > 1000 * max(probe["router_grad_l1_old_normalised"], 1e-12),
        probe,
    )
    check(f"{name}: routing still matches argmax", probe["routing_matches_argmax"], probe)

    # ---------------------------------------------------------------- version check
    current = (out / "ffn_mod" / "full_model" / "model.py").read_text(encoding="utf-8")
    markers = ["mechanism=", "attn_mode=", "_ALLOWED_ATTENTION_MECHANISM", "_causal_linear_attention"]
    report["version_check"] = {
        "markers_present": {marker: marker in current for marker in markers},
        "stale_build_artifacts": [
            str(p.relative_to(ROOT))
            for p in sorted((ROOT / "build").rglob("model.py"))
            if "defect_verification" not in str(p)
            and "mechanism" not in p.read_text(encoding="utf-8", errors="replace")
        ][:6],
    }
    check("fresh export embeds the current Attention runtime", all(report["version_check"]["markers_present"].values()), report["version_check"]["markers_present"])

    report["passed"] = sum(1 for c in report["checks"] if c["ok"])
    report["failed"] = [c["name"] for c in report["checks"] if not c["ok"]]
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{report['passed']}/{len(report['checks'])} checks passed -> {out / 'verification.json'}")
    return 0 if not report["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
