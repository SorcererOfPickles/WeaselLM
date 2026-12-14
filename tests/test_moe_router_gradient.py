"""P1 regression: the MoE router must receive a gradient with ``top_k == 1``.

Before the fix, ``topk_probs = topk_probs / topk_probs.sum()`` made a single selected
gate exactly 1.0 (and algebraically constant), so ``d(loss)/d(router)`` was ~0 (the
reviewer measured 4.07e-12).  A top-1 router that cannot learn is not a mixture.

Semantics kept:
* ``top_k == 1``: the selected expert is weighted by its **raw** routing probability;
* ``top_k > 1``: the selected top-k weights are normalised to sum to 1 (unchanged).
"""

from __future__ import annotations

import torch

from weasellm.compiler.codegen import _PREAMBLE, generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.presets.moe import build_moe_preset


def _ns() -> dict:
    ns: dict = {}
    exec(_PREAMBLE, ns)
    return ns


def _isolated_router_step(dim: int = 16, experts: int = 4):
    """MoE whose loss depends only on the selected expert's output."""
    ns = _ns()
    torch.manual_seed(11)
    moe = ns["MoE"](dim=dim, num_experts=experts, top_k=1, mult=1.0)
    x = torch.randn(2, 8, dim)
    return ns, moe, x


def test_top1_router_gradient_is_materially_nonzero() -> None:
    ns, moe, x = _isolated_router_step()
    flat = x.reshape(-1, x.shape[-1])
    probs = torch.softmax(moe.router(flat).float(), dim=-1)
    expected_expert = probs.argmax(dim=-1)

    out, _aux = moe(x)
    loss = out.sum()  # only the selected expert's weighted output reaches the loss
    moe.zero_grad(set_to_none=True)
    loss.backward()
    assert moe.router.weight.grad is not None
    grad_l1 = float(moe.router.weight.grad.abs().sum().item())
    # Report the number: it must be orders of magnitude above the old ~4e-12.
    assert grad_l1 > 1e-6, f"top-1 router gradient is {grad_l1:.3e} (must be > 1e-6)"

    # The routing decision is still the argmax: each token's output is exactly
    # raw_probability * expert[argmax](token), not a mixture of anything else.
    with torch.no_grad():
        raw = probs.gather(1, expected_expert.unsqueeze(-1)).squeeze(-1)
        expert_out = torch.stack(
            [moe.experts[int(e)](flat[[i]])[0] for i, e in enumerate(expected_expert)]
        )
        reconstructed = raw.unsqueeze(-1) * expert_out
    assert torch.allclose(
        reconstructed, out.reshape(-1, out.shape[-1]), atol=1e-6
    ), "top-1 output is not raw_probability * selected_expert"
    assert not torch.allclose(
        expert_out, out.reshape(-1, out.shape[-1]), atol=1e-6
    ), "top-1 gate still behaves like a constant 1.0"


def test_old_renormalised_top1_has_no_router_gradient() -> None:
    """The pre-fix expression is algebraically constant: its router gradient is ~0."""
    _ns, moe, x = _isolated_router_step()
    flat = x.reshape(-1, x.shape[-1])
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
    # p/p is algebraically 1, so this graph carries no router signal: only float noise
    # (the reviewer measured 4.07e-12 on their model; this probe is ~1e-6 of noise).
    assert old_grad < 1e-3, f"the old expression unexpectedly trains the router ({old_grad:.3e})"

    new_out, _ = moe(x)
    moe.zero_grad(set_to_none=True)
    new_out.sum().backward()
    new_grad = float(moe.router.weight.grad.abs().sum().item())
    assert new_grad > 1e-6
    assert new_grad > 1000.0 * max(old_grad, 1e-12), (
        f"new router gradient {new_grad:.3e} is not materially larger than the old "
        f"renormalised one {old_grad:.3e}"
    )


def test_topk_greater_than_one_still_normalises_over_the_selected_set() -> None:
    ns = _ns()
    torch.manual_seed(5)
    moe = ns["MoE"](dim=8, num_experts=4, top_k=2, mult=1.0)
    x = torch.randn(2, 6, 8)
    out, _aux = moe(x)
    flat = x.reshape(-1, 8)
    probs = torch.softmax(moe.router(flat).float(), dim=-1)
    top_p, top_i = torch.topk(probs, 2, dim=-1)
    weights = top_p / (top_p.sum(dim=-1, keepdim=True) + 1e-9)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(weights.shape[0]), atol=1e-6)
    with torch.no_grad():
        recon = torch.zeros_like(flat)
        for token in range(flat.shape[0]):
            for slot in range(2):
                expert_id = int(top_i[token, slot])
                recon[token] += weights[token, slot] * moe.experts[expert_id](flat[token : token + 1])[0]
    assert torch.allclose(recon, out.reshape(-1, 8), atol=1e-6)


def test_generated_moe_model_router_receives_gradient_on_top1(tmp_path) -> None:
    """The fix must be in the emitted code, not only in a unit-level helper."""
    bp = build_moe_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["times"] = 1
            node.params["scalable"] = False
    moe_nodes = [n for n in bp.subgraphs["llama_block"].nodes if n.type == "MoE"]
    assert moe_nodes
    for node in moe_nodes:
        node.params["top_k"] = 1
    resolved = resolve_blueprint(bp)
    art = generate_pytorch(resolved.blueprint, analyze_dag(resolved.blueprint))
    source = art.model_py
    assert "if self.top_k > 1:" in source
    ns: dict = {"__name__": "generated_moe_top1"}
    exec(compile(source, "<generated_moe>", "exec"), ns)
    torch.manual_seed(0)
    model = ns["WeaselLMModel"]()
    model.train()
    ids = torch.randint(0, 256, (2, 16))
    _logits, loss, _metrics = model(ids, labels=ids)
    loss.backward()
    routers = [m for m in model.modules() if type(m).__name__ == "MoE"]
    assert routers, "generated model has no MoE module"
    grads = [
        float(m.router.weight.grad.abs().sum().item())
        for m in routers
        if m.router.weight.grad is not None
    ]
    assert grads and max(grads) > 1e-6, f"top-1 router gradients: {grads}"
