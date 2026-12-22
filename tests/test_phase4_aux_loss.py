"""Phase 3.0 & Phase 4 regression tests:
- Explicit aux_loss passing (no global _AUX_LOSSES)
- Multi-instance isolation
- Gradient checkpoint recomputation safety
- Repeat(share_weights=True) aux_loss accumulation per execution
- MoDWrapper causal_threshold full-sequence vs token-by-token consistency in eval()
- NODE_REGISTRY aux_loss_spec population
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from weasellm.compiler.codegen import _PREAMBLE, generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets import build_moe_preset
from weasellm.registry.nodes import NODE_REGISTRY


def _load_mod_wrapper():
    ns: dict = {}
    exec(_PREAMBLE, ns)
    return ns["MoDWrapper"]


MoDWrapper = _load_mod_wrapper()


def _compile_moe(times: int | None = None, share_weights: bool | None = None):
    from weasellm.compiler.migration import migrate_legacy_blueprint

    bp = build_moe_preset()
    if times is not None or share_weights is not None:
        bp = copy.deepcopy(bp)
        for node in bp.graph.nodes:
            if node.type == "Repeat":
                if times is not None:
                    node.params["times"] = times
                    node.params["scalable"] = False
                if share_weights is not None:
                    # Legacy Repeat-as-loop: migration rewrites it to Repeat(body) +
                    # Loop(times) with feedback wiring.  A fully-tied loop is one body
                    # block executed `times` times with every component repeat_shared.
                    node.params["share_weights"] = bool(share_weights)
                    node.params["inner_layers"] = 1
                    node.params["loop_norm"] = False
        if share_weights:
            for sg in bp.subgraphs.values():
                for sn in sg.nodes:
                    if sn.type in ("Attention", "SwiGLU", "MoE", "RMSNorm"):
                        sn.params["weight_binding"] = {"mode": "repeat_shared"}
        bp, _migration_diags = migrate_legacy_blueprint(bp)
    res = resolve_blueprint(bp, proxy=True)
    dag = analyze_dag(res.blueprint)
    assert not dag.diagnostics
    art = generate_pytorch(res.blueprint, dag)
    ns: dict = {}
    exec(art.model_py, ns)
    return art, ns["WeaselLMModel"], res.blueprint.global_config.vocab_size


def test_no_global_aux_losses_and_multi_instance_isolation():
    art, ModelCls, vocab_size = _compile_moe()
    assert "_AUX_LOSSES" not in art.model_py

    torch.manual_seed(0)
    m1 = ModelCls()
    torch.manual_seed(1)
    m2 = ModelCls()

    x = torch.randint(0, vocab_size, (2, 16))
    _, _, metrics1 = m1(x, labels=x)
    _, _, metrics2 = m2(x, labels=x)

    aux1 = metrics1["aux_loss"]
    aux2 = metrics2["aux_loss"]
    assert torch.isfinite(aux1)
    assert torch.isfinite(aux2)
    assert not torch.allclose(aux1, aux2)


def test_checkpoint_recomputation_does_not_double_aux_loss():
    _, ModelCls, vocab_size = _compile_moe()
    torch.manual_seed(42)
    model = ModelCls()
    model.train()

    x = torch.randint(0, vocab_size, (2, 16))
    _, _, metrics_ref = model(x, labels=x)
    aux_ref = metrics_ref["aux_loss"].detach().clone()

    orig_forward = model.layers[0].forward
    model.layers[0].forward = lambda *args, **kwargs: cp.checkpoint(
        orig_forward, *args, use_reentrant=False, **kwargs
    )

    _, total_loss, metrics_ckpt = model(x, labels=x)
    total_loss.backward()

    assert torch.allclose(metrics_ckpt["aux_loss"].detach(), aux_ref, atol=1e-6)


def test_repeat_shared_weights_accumulates_aux_loss_per_execution():
    _, Model1, vocab_size = _compile_moe(times=1, share_weights=True)
    _, Model4, _ = _compile_moe(times=4, share_weights=True)

    torch.manual_seed(7)
    m1 = Model1()
    m4 = Model4()
    m4.load_state_dict(m1.state_dict())

    m1.eval()
    m4.eval()
    x = torch.randint(0, vocab_size, (2, 16))
    with torch.no_grad():
        _, _, metrics1 = m1(x, labels=x)
        _, _, metrics4 = m4(x, labels=x)
        aux1 = metrics1["aux_loss"].item()
        aux4 = metrics4["aux_loss"].item()

    assert aux1 > 0.0
    assert aux4 > 1.5 * aux1


def test_mod_causal_threshold_full_vs_token_by_token_eval():
    torch.manual_seed(123)
    inner = nn.Linear(32, 32, bias=False)
    mod = MoDWrapper(inner, dim=32, capacity=0.5, routing_mode="causal_threshold")
    mod.eval()

    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        y_full = mod(x)
        y_toks = torch.cat([mod(x[:, t : t + 1, :]) for t in range(8)], dim=1)

    assert torch.allclose(y_full, y_toks, atol=1e-5)

    mod.train()
    mod.ema_threshold.fill_(0.0)
    y_train = mod(x)
    y_train.sum().backward()
    assert mod.router.weight.grad is not None
    assert torch.isfinite(mod.router.weight.grad).all()


def test_registry_aux_loss_spec_populated():
    for nt in ("MoE", "MTP", "Unchunk", "MoD"):
        assert NODE_REGISTRY[nt].aux_loss_spec is not None
