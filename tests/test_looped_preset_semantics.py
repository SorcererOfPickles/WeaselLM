"""Pure Loop controller + feedback-wired body region + per-component weight sharing.

The Loop node is a **controller only**: one input ``x`` (the body result), two outputs
``out`` (final result) and ``state`` (the feedback value re-injected into the body), and
loop-control parameters only (``times``, ``loop_norm``, dynamic-T/BPTT knobs).  The
looped region is graph wiring:

* ``Loop:state -> body-entry input`` (feedback edge),
* an external initial edge into that same input (pass 0),
* body nodes feeding ``Loop:x``,
* ``Loop:out`` feeding downstream.

The Looped preset is ``embed -> Repeat(16 layers) -> Loop(times=2) -> final_norm -> head``
with the feedback edge ``Loop:state -> Repeat:x``.  Across-pass weight sharing is
**Loop-owned**: ``share_attention`` / ``share_ffn`` / ``share_norm`` (default ON) decide
whether a component group reuses the same parameters across passes (OFF = per-pass copies,
supported for a single-Repeat body via pass-major copies).  The Repeat body is a normal
static stack of independent layers with **no** ``weight_binding``; non-loop Repeat
cross-layer sharing stays with the body nodes' ``weight_binding`` and is unchanged.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.loop_regions import analyze_loops, loop_controller_times
from weasellm.compiler.migration import migrate_legacy_blueprint
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import build_huginn_preset, build_llama_preset, build_looped_preset, build_moe_preset
from weasellm.registry.nodes import NODE_REGISTRY
from weasellm.schema import EdgeDef, NodeDef

LLAMA_UNIQUE_PARAMS = 208_978_944
LLAMA_BODY_PARAMS = 176_210_944
LLAMA_FLOPS_PER_TOKEN = 817_465_344
LOOPED_FLOPS_PER_TOKEN = 1_438_320_640
SHARED_COMPONENT_TYPES = ("Attention", "SwiGLU", "RMSNorm")


def _loop_node(bp, *, resolved: bool = False):
    if resolved:
        bp = resolve_blueprint(bp, proxy=False).blueprint
    return next(n for n in bp.graph.nodes if n.type == "Loop")


def _repeat_node(bp, *, resolved: bool = False):
    if resolved:
        bp = resolve_blueprint(bp, proxy=False).blueprint
    return next(n for n in bp.graph.nodes if n.type == "Repeat")


def _small_looped():
    """16 distinct layers at tiny width for fast runtime checks."""
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size = 64
    gc.d_model = 32
    gc.n_heads = 4
    gc.n_kv_heads = 2
    gc.max_seq_len = 16
    for node in bp.graph.nodes:
        if node.type == "Repeat":
            node.params["scalable"] = False
    return bp


def _edges(bp) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in bp.graph.edges}


def _compile(bp, name: str):
    resolved = resolve_blueprint(bp, proxy=False).blueprint
    dag = analyze_dag(resolved)
    assert not [d for d in dag.diagnostics if d.level == "error"], dag.diagnostics
    art = generate_pytorch(resolved, dag)
    ns: dict = {"__name__": name}
    exec(compile(art.model_py, f"<{name}>", "exec"), ns)
    return ns["WeaselLMModel"], art, resolved, dag


def _metrics(bp):
    resolved = resolve_blueprint(bp, proxy=False).blueprint
    dag = analyze_dag(resolved)
    inf = infer_shapes_and_ledger(resolved, dag)
    return resolved, dag, inf


def _error_messages(dag_or_inf) -> str:
    diags = dag_or_inf.diagnostics if hasattr(dag_or_inf, "diagnostics") else []
    return "\n".join(d.message for d in diags if d.level == "error")


# ---------------------------------------------------------------------------
# 1. Node contract, wiring and preset shape
# ---------------------------------------------------------------------------
def test_loop_node_is_pure_controller_with_out_state_and_no_body() -> None:
    bp = build_looped_preset()
    loop = _loop_node(bp)
    assert loop.type == "Loop"
    # Loop-control params only: no subgraph / body_layers / mode / MoD params.
    for forbidden in (
        "subgraph",
        "body_layers",
        "mode",
        "share_weights",
        "inner_layers",
        "mod_capacity",
        "mod_scope",
        "routing_mode",
        "param_scope",
    ):
        assert forbidden not in loop.params, forbidden
    assert loop.params["times"] == 2
    assert loop.params["loop_norm"] is False
    # Loop-owned across-pass sharing switches, default ON.
    assert loop.params["share_attention"] is True
    assert loop.params["share_ffn"] is True
    assert loop.params["share_norm"] is True

    # The body is the Repeat stack in the same root graph.
    repeat = _repeat_node(bp)
    assert repeat.params["subgraph"] == "llama_block"
    assert repeat.params["times"] == "$n_layers"
    assert "body_layers" not in repeat.params
    assert "mode" not in repeat.params

    # Wiring: embed -> Repeat (initial), Repeat -> Loop.x, Loop.state -> Repeat
    # (feedback), Loop.out -> final_norm; no direct Repeat -> final_norm.
    edges = _edges(bp)
    assert ("embed:out", "layers:x") in edges
    assert ("layers:out", "loop:x") in edges
    assert ("loop:state", "layers:x") in edges
    assert ("loop:out", "final_norm:x") in edges
    assert ("layers:out", "final_norm:x") not in edges

    resolved_loop = _loop_node(bp, resolved=True)
    resolved_repeat = _repeat_node(bp, resolved=True)
    assert resolved_loop.params["times"] == 2
    assert resolved_repeat.params["times"] == 16

    # The Looped preset no longer marks the Repeat body as weight-shared: the 16
    # layers are independent and carry no body weight_binding.  Across-pass sharing
    # lives on the Loop node's share_* switches (default ON).
    sg = bp.subgraphs["llama_block"]
    for node in sg.nodes:
        assert "weight_binding" not in node.params, node.id

    # Registry/schema/ports contract for the controller.
    assert "Loop" in NODE_REGISTRY
    spec_reg = NODE_REGISTRY["Loop"]
    assert spec_reg.inputs == ("x",)
    assert spec_reg.outputs == ("out", "state")
    validate = spec_reg.validate_config
    assert validate is not None
    assert validate("loop", loop.params, None) == []

    # Region detection: start = feedback target, end = node feeding Loop:x.
    analysis = analyze_loops(bp)
    region = analysis.regions["loop"]
    assert not analysis.diagnostics
    assert region.start_id == "layers"
    assert region.start_port == "x"
    assert region.end_id == "layers"
    assert region.end_port == "out"
    assert region.body_ids == ("layers",)
    assert region.times == 2
    assert region.hybrid is False
    assert region.body_repeat_id == "layers"
    assert (region.share_attention, region.share_ffn, region.share_norm) == (True, True, True)
    assert loop_controller_times(loop.params, bp) == 2


def test_looped_params_equal_llama_and_depth_is_16_physical_32_execution() -> None:
    looped_res, looped_dag, looped_inf = _metrics(build_looped_preset())
    llama_res, llama_dag, llama_inf = _metrics(build_llama_preset())
    assert looped_res is not None and llama_res is not None

    assert looped_inf.ledger.total_params == LLAMA_UNIQUE_PARAMS
    assert llama_inf.ledger.total_params == LLAMA_UNIQUE_PARAMS
    assert looped_inf.ledger.body_params == LLAMA_BODY_PARAMS
    assert looped_inf.ledger.body_params == llama_inf.ledger.body_params

    assert looped_dag.total_residual_layers == 16
    assert looped_dag.execution_residual_layers == 32
    assert looped_inf.ledger.physical_depth == 16
    assert looped_inf.ledger.execution_depth == 32
    assert not [d for d in looped_inf.diagnostics if d.level == "error"]

    assert llama_inf.ledger.flops_per_token == LLAMA_FLOPS_PER_TOKEN
    assert looped_inf.ledger.flops_per_token == LOOPED_FLOPS_PER_TOKEN
    per_block = (LOOPED_FLOPS_PER_TOKEN - LLAMA_FLOPS_PER_TOKEN) // 16
    fixed = LLAMA_FLOPS_PER_TOKEN - 16 * per_block
    assert per_block > 0 and fixed > 0
    assert LOOPED_FLOPS_PER_TOKEN == fixed + 32 * per_block


def test_export_structure_is_16_block_modulelist_run_twice() -> None:
    resolved = resolve_blueprint(build_looped_preset()).blueprint
    dag = analyze_dag(resolved)
    ledger = infer_shapes_and_ledger(resolved, dag).ledger
    art = generate_pytorch(resolved, dag, ledger=ledger)
    src = art.model_py

    assert "self.layers = nn.ModuleList([Subgraph_LlamaBlock() for _ in range(16)])" in src
    assert "self.layers = Subgraph_LlamaBlock()" not in src
    assert "_n_loops_loop = int(num_loops) if num_loops is not None else 2" in src
    assert "for _t in range(_n_loops_loop):" in src
    assert "for _block in self.layers:" in src
    # Initial external edge seeds the loop-carried state; each pass updates it from the
    # body result; Loop:out is the final result.
    assert "v_loop_state = v_embed_out" in src
    assert "v_layers_out = v_loop_state" in src
    assert "v_loop_state = v_layers_out" in src
    assert "v_loop_out = v_loop_state" in src
    assert "for _t in range(_n_loops_layers):" not in src
    # loop_norm is off: no extra RMSNorm, params equal Llama.
    assert "self.loop_loop_norm" not in src
    # Residual init uses execution depth (32).
    assert "math.sqrt(2 * 32)" in src

    cfg = json.loads(art.config_json)
    assert cfg["n_layers"] == 16
    assert cfg["semantics"]["n_layers"] == 16
    assert cfg["semantics"]["design_n_layers"] == 16
    # Loop controller is not a residual layer; its Repeat body is.
    assert cfg["semantics"]["layers"] == ["layers"]
    assert cfg["depth"]["physical_residual_layers"] == 16
    assert cfg["depth"]["execution_residual_layers"] == 32
    assert cfg["depth"]["unique_params"] == LLAMA_UNIQUE_PARAMS
    assert cfg["depth"]["flops_per_token"] == LOOPED_FLOPS_PER_TOKEN


# ---------------------------------------------------------------------------
# 2. Runtime: initial edge vs feedback state, out = final result, num_loops
# ---------------------------------------------------------------------------
def test_run_executes_16_blocks_twice_and_num_loops_overrides() -> None:
    torch.manual_seed(0)
    model_cls, _art, _resolved, _dag = _compile(_small_looped(), "looped_runtime")
    model = model_cls().eval()
    blocks = model.layers
    assert isinstance(blocks, torch.nn.ModuleList)
    assert len(blocks) == 16

    first_params = [next(iter(block.parameters())) for block in blocks]
    assert len({id(param) for param in first_params}) == 16
    all_param_ids = [id(param) for block in blocks for param in block.parameters()]
    assert len(all_param_ids) == len(set(all_param_ids))

    calls = [0] * 16
    seen_ids: list[list[int]] = [[] for _ in range(16)]

    def _hook(index):
        def _record(module, _inputs, _output):
            calls[index] += 1
            seen_ids[index].append(id(module))

        return _record

    for index, block in enumerate(blocks):
        block.register_forward_hook(_hook(index))

    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        out = model(ids)
    assert calls == [2] * 16, calls
    assert out.shape == (1, 8, 64)
    # Default sharing ON: pass 0 and pass 1 reuse the same 16 layer modules (the
    # Repeat layers are independent of each other but shared across the loop passes).
    for index, block in enumerate(blocks):
        assert seen_ids[index] == [id(block), id(block)], (index, seen_ids[index])

    calls[:] = [0] * 16
    with torch.no_grad():
        out = model(ids, num_loops=3)
    assert calls == [3] * 16, calls
    assert out.shape == (1, 8, 64)


def test_initial_edge_is_pass0_and_state_feedback_reinjects_body_result() -> None:
    torch.manual_seed(11)
    model_cls, _art, _resolved, _dag = _compile(_small_looped(), "loop_state_semantics")
    model = model_cls().eval()
    blocks = model.layers
    first_inputs: list[torch.Tensor] = []
    last_outputs: list[torch.Tensor] = []
    norm_inputs: list[torch.Tensor] = []
    blocks[0].register_forward_hook(
        lambda _m, inputs, _out: first_inputs.append(inputs[0].detach().clone())
    )
    blocks[-1].register_forward_hook(
        lambda _m, _inputs, out: last_outputs.append(out.detach().clone())
    )
    model.final_norm.register_forward_hook(
        lambda _m, inputs, _out: norm_inputs.append(inputs[0].detach().clone())
    )

    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        embed = model.embed(ids)
        out = model(ids)

    # Two passes over 16 blocks.
    assert len(first_inputs) == 2
    assert len(last_outputs) == 2
    # Pass 0: the external initial edge (embed -> Repeat:x) feeds the body entry.
    assert torch.equal(first_inputs[0], embed)
    # Pass 1: Loop:state (the previous body result) feeds the same entry.
    assert torch.equal(first_inputs[1], last_outputs[0])
    # The body's final pass output is the Loop:out value consumed downstream.
    assert len(norm_inputs) == 1
    assert torch.equal(norm_inputs[0], last_outputs[-1])
    # With num_loops=3 the chain extends by exactly the same rule.
    first_inputs.clear()
    last_outputs.clear()
    norm_inputs.clear()
    with torch.no_grad():
        out = model(ids, num_loops=3)
    assert len(first_inputs) == 3 and len(last_outputs) == 3
    assert torch.equal(first_inputs[0], embed)
    assert torch.equal(first_inputs[1], last_outputs[0])
    assert torch.equal(first_inputs[2], last_outputs[1])
    assert torch.equal(norm_inputs[0], last_outputs[-1])
    assert out.shape == (2, 8, 64)


def test_runtime_unique_params_equal_ledger_and_gradients_flow() -> None:
    torch.manual_seed(1)
    bp = _small_looped()
    resolved = resolve_blueprint(bp, proxy=False).blueprint
    dag = analyze_dag(resolved)
    ledger = infer_shapes_and_ledger(resolved, dag).ledger
    model_cls, _art, _resolved, _dag = _compile(bp, "looped_grad")
    model = model_cls()

    unique = sum(p.numel() for p in set(model.parameters()))
    assert unique == ledger.total_params
    assert len(model.layers) == 16

    model.train()
    ids = torch.randint(0, 64, (2, 8))
    _logits, loss, _metrics = model(ids, labels=ids)
    assert torch.isfinite(loss)
    loss.backward()
    for index, block in enumerate(model.layers):
        grads = [p.grad for p in block.parameters() if p.grad is not None]
        assert grads, f"block {index} received no gradients"
        assert all(torch.isfinite(g).all() for g in grads), f"block {index} non-finite grad"
        assert any(g.abs().sum().item() > 0 for g in grads), f"block {index} has zero gradient"


def test_preset_exports_and_dry_runs(tmp_path: Path) -> None:
    bp = _small_looped()
    out = tmp_path / "looped_bundle"
    export_blueprint(bp, out)
    model_py = out / "full_model" / "model.py"
    assert model_py.exists()
    cfg = json.loads((out / "full_model" / "config.json").read_text(encoding="utf-8"))
    assert cfg["depth"]["physical_residual_layers"] == 16
    assert cfg["depth"]["execution_residual_layers"] == 32
    assert cfg["semantics"]["n_layers"] == 16

    proc = subprocess.run(
        [sys.executable, str(model_py), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "DRY-RUN OK" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Single-block loop, multi-node body, dynamic runtime
# ---------------------------------------------------------------------------
def test_single_block_loop_reuses_one_body_for_n_passes() -> None:
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 4
    repeat = _repeat_node(bp)
    repeat.params["times"] = 1
    repeat.params["scalable"] = False
    loop = _loop_node(bp)
    loop.params["times"] = 4
    loop.params["loop_norm"] = False

    resolved, dag, inf = _metrics(bp)
    assert dag.total_residual_layers == 1
    assert dag.execution_residual_layers == 4
    assert inf.ledger.physical_depth == 1
    assert inf.ledger.execution_depth == 4

    art = generate_pytorch(resolved, dag)
    assert "self.layers = nn.ModuleList([Subgraph_LlamaBlock() for _ in range(1)])" in art.model_py
    assert "_n_loops_loop = int(num_loops) if num_loops is not None else 4" in art.model_py
    assert "for _t in range(_n_loops_loop):" in art.model_py
    assert "for _block in self.layers:" in art.model_py
    assert "math.sqrt(2 * 4)" in art.model_py


def test_multi_node_loop_region_works_and_mixed_sharing_is_refused() -> None:
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    repeat = _repeat_node(bp)
    repeat.params["times"] = 2
    repeat.params["scalable"] = False
    loop = _loop_node(bp)
    loop.params["times"] = 2
    # Body region: Repeat -> post (RMSNorm) -> Loop.x.
    bp.graph.nodes.append(
        NodeDef(
            id="post",
            type="RMSNorm",
            params={"dim": "$d_model", "eps": 1e-6},
            position=(500.0, 320.0),
        )
    )
    for edge in bp.graph.edges:
        if edge.id == "loop_in_edge":
            edge.source = "post:out"
    bp.graph.edges.append(
        EdgeDef(id="layers_to_post", **{"from": "layers:out", "to": "post:x"})
    )

    resolved, dag, inf = _metrics(bp)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    region = dag.loop_regions["loop"]
    assert set(region.body_ids) == {"layers", "post"}
    assert region.start_id == "layers" and region.end_id == "post"
    assert region.hybrid is False
    assert (region.share_attention, region.share_ffn, region.share_norm) == (True, True, True)
    assert dag.total_residual_layers == 2
    assert dag.execution_residual_layers == 4

    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    src = art.model_py
    assert "for _t in range(_n_loops_loop):" in src
    assert "v_post_out = self.post(v_layers_out)" in src
    assert "v_loop_state = v_post_out" in src
    ns: dict = {}
    exec(src, ns)
    model = ns["WeaselLMModel"]().eval()
    with torch.no_grad():
        out = model(torch.randint(0, 64, (1, 8)))
    assert out.shape == (1, 8, 64)

    # A unique component in a multi-node region needs per-pass copies, which is only
    # implemented for a single-Repeat body: refuse visibly instead of silently sharing.
    bad = build_looped_preset()
    gc = bad.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    rep_b = _repeat_node(bad)
    rep_b.params["times"] = 2
    rep_b.params["scalable"] = False
    loop_b = _loop_node(bad)
    loop_b.params["times"] = 2
    # Turning a present group OFF in a multi-node body would need per-pass copies.
    loop_b.params["share_norm"] = False
    bad.graph.nodes.append(
        NodeDef(
            id="post",
            type="RMSNorm",
            params={"dim": "$d_model"},
            position=(500.0, 320.0),
        )
    )
    for edge in bad.graph.edges:
        if edge.id == "loop_in_edge":
            edge.source = "post:out"
    bad.graph.edges.append(
        EdgeDef(id="layers_to_post", **{"from": "layers:out", "to": "post:x"})
    )
    _res_b, dag_b, inf_b = _metrics(bad)
    msg = _error_messages(dag_b) + "\n" + _error_messages(inf_b)
    assert "only supported when the loop body is a single Repeat node" in msg
    assert any(
        d.level == "error" and d.node_id == "loop" for d in dag_b.diagnostics
    )


# ---------------------------------------------------------------------------
# 4. Per-component sharing across passes (single-Repeat body)
# ---------------------------------------------------------------------------
def _hybrid_loop(*, attention_shared: bool, ffn_shared: bool, norm_shared: bool):
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.max_seq_len = 16
    repeat = _repeat_node(bp)
    repeat.params["times"] = 2
    repeat.params["scalable"] = False
    loop = _loop_node(bp)
    loop.params["times"] = 2
    # Across-pass sharing is Loop-owned now; the Repeat body stays binding-free.
    loop.params["share_attention"] = attention_shared
    loop.params["share_ffn"] = ffn_shared
    loop.params["share_norm"] = norm_shared
    for sn in bp.subgraphs["llama_block"].nodes:
        assert "weight_binding" not in sn.params
    return bp


def test_per_component_sharing_attention_shared_but_ffn_and_norm_unique() -> None:
    torch.manual_seed(3)
    bp = _hybrid_loop(attention_shared=True, ffn_shared=False, norm_shared=False)
    resolved, dag, inf = _metrics(bp)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    assert (dag.total_residual_layers, dag.execution_residual_layers) == (2, 4)
    assert dag.loop_regions["loop"].hybrid is True
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    blocks = model.layers
    assert len(blocks) == 4  # pass-major: index = pass*K + body layer
    for k in range(2):
        pass0, pass1 = blocks[k], blocks[2 + k]
        assert pass0.attn.q_proj.weight is pass1.attn.q_proj.weight
        assert pass0.attn.k_proj.weight is pass1.attn.k_proj.weight
        assert pass0.attn.v_proj.weight is pass1.attn.v_proj.weight
        assert pass0.attn.o_proj.weight is pass1.attn.o_proj.weight
        assert pass0.ffn.gate_proj.weight is not pass1.ffn.gate_proj.weight
        assert pass0.ffn.up_proj.weight is not pass1.ffn.up_proj.weight
        assert pass0.ffn.down_proj.weight is not pass1.ffn.down_proj.weight
        assert pass0.norm1.weight is not pass1.norm1.weight
        assert pass0.norm2.weight is not pass1.norm2.weight
    # The two body layers stay independent even for shared components.
    assert blocks[0].attn.q_proj.weight is not blocks[1].attn.q_proj.weight
    assert blocks[2].attn.q_proj.weight is not blocks[3].attn.q_proj.weight

    unique = sum(p.numel() for p in set(model.parameters()))
    assert unique == inf.ledger.total_params

    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        out = model(ids)
    assert out.shape == (1, 8, 64)
    with pytest.raises(ValueError, match="exceeds the configured 2 passes"):
        with torch.no_grad():
            model(ids, num_loops=3)
    with torch.no_grad():
        assert model(ids, num_loops=1).shape == (1, 8, 64)


def test_per_component_sharing_norm_toggle() -> None:
    torch.manual_seed(4)
    bp = _hybrid_loop(attention_shared=False, ffn_shared=False, norm_shared=True)
    resolved, dag, inf = _metrics(bp)
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    blocks = model.layers
    for k in range(2):
        pass0, pass1 = blocks[k], blocks[2 + k]
        assert pass0.norm1.weight is pass1.norm1.weight
        assert pass0.norm2.weight is pass1.norm2.weight
        assert pass0.attn.q_proj.weight is not pass1.attn.q_proj.weight
        assert pass0.ffn.gate_proj.weight is not pass1.ffn.gate_proj.weight
    unique = sum(p.numel() for p in set(model.parameters()))
    assert unique == inf.ledger.total_params


@pytest.mark.parametrize(
    "attention_shared,ffn_shared,norm_shared",
    [
        (True, True, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (False, False, False),
    ],
)
def test_loop_sharing_switch_matrix(attention_shared, ffn_shared, norm_shared) -> None:
    """Every Attention/FFN/Norm ON/OFF combination: layer independence + sharing."""
    bp = _hybrid_loop(
        attention_shared=attention_shared,
        ffn_shared=ffn_shared,
        norm_shared=norm_shared,
    )
    resolved, dag, inf = _metrics(bp)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    region = dag.loop_regions["loop"]
    any_off = not (attention_shared and ffn_shared and norm_shared)
    assert region.hybrid is any_off
    assert (region.share_attention, region.share_ffn, region.share_norm) == (
        attention_shared,
        ffn_shared,
        norm_shared,
    )

    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    blocks = model.layers
    # All-shared reuses the K=2 layer modules; any OFF needs K*T=4 pass-major copies.
    assert len(blocks) == (4 if any_off else 2)
    # Repeat layers are always independent of each other.
    assert blocks[0].attn.q_proj.weight is not blocks[1].attn.q_proj.weight
    assert blocks[0].ffn.gate_proj.weight is not blocks[1].ffn.gate_proj.weight
    assert blocks[0].norm1.weight is not blocks[1].norm1.weight

    if any_off:
        for k in range(2):
            pass0, pass1 = blocks[k], blocks[2 + k]
            for shared, getter in (
                (attention_shared, lambda b: b.attn.q_proj.weight),
                (ffn_shared, lambda b: b.ffn.gate_proj.weight),
                (norm_shared, lambda b: b.norm1.weight),
            ):
                if shared:
                    assert getter(pass0) is getter(pass1)
                else:
                    assert getter(pass0) is not getter(pass1)

    unique = sum(p.numel() for p in set(model.parameters()))
    assert unique == inf.ledger.total_params

    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        assert model(ids).shape == (1, 8, 64)
    if any_off:
        with pytest.raises(ValueError, match="exceeds the configured 2 passes"):
            with torch.no_grad():
                model(ids, num_loops=3)
    else:
        # All-shared reuses the same modules for any pass count.
        with torch.no_grad():
            assert model(ids, num_loops=3).shape == (1, 8, 64)


def test_hybrid_loop_ties_all_shared_component_parameters_including_qk_norm() -> None:
    """Huginn's qk_norm attention: shared across passes even when FFN is per-pass."""
    bp = build_huginn_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.max_seq_len = 16
    for n in bp.graph.nodes:
        if n.type == "Repeat":
            n.params["times"] = 1
            n.params["scalable"] = False
        elif n.type == "Loop":
            n.params["times"] = 2
            n.params["dynamic_t"] = False
            n.params["share_ffn"] = False
    resolved, dag, inf = _metrics(bp)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    assert dag.loop_regions["loop_recurrent"].hybrid is True
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    blocks = model.recurrent  # pass-major: K*T = 2 copies of the one-block body
    assert len(blocks) == 2
    pass0, pass1 = blocks[0], blocks[1]
    # Attention is shared: projections AND qk_norm weights are the same objects.
    assert pass0.attn.q_proj.weight is pass1.attn.q_proj.weight
    assert pass0.attn.q_norm.weight is pass1.attn.q_norm.weight
    assert pass0.attn.k_norm.weight is pass1.attn.k_norm.weight
    # FFN is switched OFF: per-pass independent.
    assert pass0.ffn.gate_proj.weight is not pass1.ffn.gate_proj.weight
    assert sum(p.numel() for p in set(model.parameters())) == inf.ledger.total_params
    with torch.no_grad():
        assert model(torch.randint(0, 64, (1, 8))).shape == (1, 8, 64)


def test_moe_hybrid_loop_ledger_matches_model_and_ffn_is_per_pass() -> None:
    bp = build_moe_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    repeat = _repeat_node(bp)
    repeat.params["times"] = 2
    repeat.params["scalable"] = False
    bp.graph.nodes.append(
        NodeDef(
            id="loop",
            type="Loop",
            params={
                "times": 2,
                "loop_norm": False,
                "share_attention": True,
                "share_ffn": False,
                "share_norm": True,
            },
        )
    )
    for edge in bp.graph.edges:
        if edge.target == "final_norm:x":
            edge.source = "loop:out"
    bp.graph.edges.extend(
        [
            EdgeDef(id="moe_rep_loop", **{"from": "layers:out", "to": "loop:x"}),
            EdgeDef(id="moe_loop_fb", **{"from": "loop:state", "to": "layers:x"}),
        ]
    )
    resolved, dag, inf = _metrics(bp)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    assert dag.loop_regions["loop"].hybrid is True
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    blocks = model.layers
    assert len(blocks) == 2 * 2  # pass-major K*T
    # MoE (FFN) is per-pass unique; Attention / Norm remain shared across passes.
    assert blocks[0].ffn.router.weight is not blocks[2].ffn.router.weight
    assert blocks[0].attn.q_proj.weight is blocks[2].attn.q_proj.weight
    assert blocks[0].norm1.weight is blocks[2].norm1.weight
    assert sum(p.numel() for p in set(model.parameters())) == inf.ledger.total_params


def test_loop_sharing_defaults_on_when_switches_are_absent() -> None:
    bp = build_looped_preset()
    loop = _loop_node(bp)
    for key in ("share_attention", "share_ffn", "share_norm"):
        loop.params.pop(key, None)
    resolved, dag, inf = _metrics(bp)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    region = dag.loop_regions["loop"]
    assert (region.share_attention, region.share_ffn, region.share_norm) == (True, True, True)
    assert region.hybrid is False
    assert inf.ledger.total_params == LLAMA_UNIQUE_PARAMS
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    # Body Repeat layers stay independent; the Loop reuses the 16 modules for 2 passes.
    assert len(model.layers) == 16
    assert model.layers[0].attn.q_proj.weight is not model.layers[1].attn.q_proj.weight


def test_loop_norm_controller_parameter_lands_in_model_and_ledger() -> None:
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    repeat = _repeat_node(bp)
    repeat.params["times"] = 2
    repeat.params["scalable"] = False
    _loop_node(bp).params["loop_norm"] = True
    resolved, dag, inf = _metrics(bp)
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    assert "self.loop_loop_norm = RMSNorm(32)" in art.model_py
    assert "v_loop_state = self.loop_loop_norm(v_layers_out)" in art.model_py
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    assert sum(p.numel() for p in set(model.parameters())) == inf.ledger.total_params


def test_repeat_static_stack_and_non_loop_repeat_shared_still_work() -> None:
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 3
    repeat = _repeat_node(bp)
    repeat.params["times"] = 3
    for sn in bp.subgraphs["llama_block"].nodes:
        if sn.type == "SwiGLU":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
    resolved, dag, inf = _metrics(bp)
    assert dag.total_residual_layers == 3
    assert dag.execution_residual_layers == 3
    art = generate_pytorch(resolved, dag)
    assert "self.layers = nn.ModuleList([Subgraph_LlamaBlock() for _ in range(3)])" in art.model_py
    assert "for _t in range(_n_loops_layers):" not in art.model_py
    assert "for _block in self.layers:" in art.model_py
    assert "_rep_layers_i.ffn" in art.model_py
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    assert model.layers[0].ffn.gate_proj.weight is model.layers[2].ffn.gate_proj.weight
    assert model.layers[0].attn.q_proj.weight is not model.layers[2].attn.q_proj.weight
    assert sum(p.numel() for p in set(model.parameters())) == inf.ledger.total_params


# ---------------------------------------------------------------------------
# 5. Feedback-edge validation: the only allowed cycle
# ---------------------------------------------------------------------------
def test_missing_feedback_or_initial_edge_is_a_named_error() -> None:
    # Missing initial edge (only feedback + Loop:x remains): body entry has no pass-0 seed.
    bp = build_looped_preset()
    bp.graph.edges = [e for e in bp.graph.edges if not (e.source == "embed:out" and e.target == "layers:x")]
    dag = analyze_dag(resolve_blueprint(bp, proxy=False).blueprint)
    msg = _error_messages(dag)
    assert "needs exactly one external initial edge" in msg

    # Missing feedback edge: state must feed back into the body.
    bp2 = build_looped_preset()
    bp2.graph.edges = [e for e in bp2.graph.edges if e.source != "loop:state"]
    dag2 = analyze_dag(resolve_blueprint(bp2, proxy=False).blueprint)
    assert "output 'state' must connect to exactly one feedback edge" in _error_messages(dag2)

    # State consumed downstream instead of as the single feedback edge is refused.
    bp3 = build_looped_preset()
    bp3.graph.edges.append(
        EdgeDef(id="state_to_out", **{"from": "loop:state", "to": "final_norm:x"})
    )
    dag3 = analyze_dag(resolve_blueprint(bp3, proxy=False).blueprint)
    assert "output 'state' must connect to exactly one feedback edge" in _error_messages(dag3)


def test_arbitrary_cycles_are_still_rejected() -> None:
    bp = build_llama_preset()
    # A self-cycle on an unrelated Add node; no Loop feedback edge explains it.
    bp.graph.nodes.append(NodeDef(id="cyc", type="Add", params={"mode": "add"}))
    bp.graph.edges.append(EdgeDef(id="cyc_self", **{"from": "cyc:out", "to": "cyc:a"}))
    dag = analyze_dag(bp)
    assert "Cycle detected in graph" in _error_messages(dag)


def test_state_edges_are_not_regular_downstream_sources() -> None:
    # A state edge to a downstream input while the required feedback edge exists is
    # rejected even if the target is legitimate for Loop:out.
    bp = build_looped_preset()
    bp.graph.edges.append(
        EdgeDef(id="state_downstream", **{"from": "loop:state", "to": "lm_head:x"})
    )
    dag = analyze_dag(resolve_blueprint(bp, proxy=False).blueprint)
    assert "output 'state' must connect to exactly one feedback edge" in _error_messages(dag)


def test_explicit_body_weight_binding_inside_loop_is_refused_not_ignored() -> None:
    bp = build_looped_preset()
    for sn in bp.subgraphs["llama_block"].nodes:
        if sn.type == "Attention":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
        elif sn.type == "SwiGLU":
            sn.params["weight_binding"] = {"mode": "unique"}
    resolved = resolve_blueprint(bp, proxy=False).blueprint
    dag = analyze_dag(resolved)
    msg = _error_messages(dag)
    assert "explicit weight_binding" in msg
    assert "share_attention" in msg and "share_ffn" in msg
    assert "Repeat layers are independent" in msg
    assert any(d.level == "error" and d.node_id == "loop" for d in dag.diagnostics)


# ---------------------------------------------------------------------------
# 6. Migration: old body-owning Loop and legacy Repeat loop fields
# ---------------------------------------------------------------------------
def _legacy_loop_body():
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    node = next(n for n in bp.graph.nodes if n.type == "Repeat")
    node.type = "Loop"
    node.params = {
        "subgraph": "llama_block",
        "body_layers": 2,
        "times": 3,
        "loop_norm": False,
        "scalable": True,
    }
    for sn in bp.subgraphs["llama_block"].nodes:
        if sn.type == "Attention":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
        elif sn.type in ("SwiGLU", "RMSNorm"):
            sn.params["weight_binding"] = {"mode": "unique"}
    return bp


def test_legacy_body_owning_loop_migrates_to_repeat_body_plus_controller() -> None:
    legacy = _legacy_loop_body()
    migrated, diagnostics = migrate_legacy_blueprint(legacy)
    loop = next(n for n in migrated.graph.nodes if n.id == "layers")
    body = next(n for n in migrated.graph.nodes if n.id == "layers_body")
    assert loop.type == "Loop"
    assert body.type == "Repeat"
    assert loop.params["times"] == 3
    assert "loop_norm" in loop.params
    for gone in ("subgraph", "body_layers", "mod_capacity", "scalable"):
        assert gone not in loop.params, gone
    assert body.params["subgraph"] == "llama_block"
    assert body.params["times"] == 2
    # Old body bindings (repeat_shared Attention, unique FFN/Norm) migrate to the
    # Loop-owned switches; the Repeat layers become independent with no bindings.
    assert loop.params["share_attention"] is True
    assert loop.params["share_ffn"] is False
    assert loop.params["share_norm"] is False
    for sn in migrated.subgraphs["llama_block"].nodes:
        assert "weight_binding" not in sn.params, sn.id
    edges = _edges(migrated)
    assert ("embed:out", "layers_body:x") in edges
    assert ("layers_body:out", "layers:x") in edges
    assert ("layers:state", "layers_body:x") in edges
    assert ("layers:out", "final_norm:x") in edges
    assert any("legacy body-owning loop" in d.message for d in diagnostics if d.level == "warn")
    assert any("weight_binding was removed" in d.message for d in diagnostics if d.level == "warn")

    _res, dag, inf = _metrics(migrated)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    assert dag.total_residual_layers == 2
    assert dag.execution_residual_layers == 6
    region = dag.loop_regions["layers"]
    assert region.body_repeat_id == "layers_body"
    assert region.hybrid is True  # share_ffn/share_norm OFF need per-pass copies
    assert (region.share_attention, region.share_ffn, region.share_norm) == (True, False, False)
    art = generate_pytorch(_res, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    assert len(model.layers_body) == 2 * 3
    with torch.no_grad():
        assert model(torch.randint(0, 64, (1, 8))).shape == (1, 8, 64)


def test_old_b9e9eef_controller_body_bindings_migrate_to_loop_switches() -> None:
    """b9e9eef presets: Loop controller without share_* flags + body repeat_shared."""
    legacy = build_looped_preset()
    loop = _loop_node(legacy)
    for key in ("share_attention", "share_ffn", "share_norm"):
        loop.params.pop(key, None)
    for sn in legacy.subgraphs["llama_block"].nodes:
        if sn.type in SHARED_COMPONENT_TYPES:
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
    migrated, diagnostics = migrate_legacy_blueprint(legacy)
    mloop = _loop_node(migrated)
    assert (mloop.params["share_attention"], mloop.params["share_ffn"], mloop.params["share_norm"]) == (
        True,
        True,
        True,
    )
    for sn in migrated.subgraphs["llama_block"].nodes:
        assert "weight_binding" not in sn.params, sn.id
    assert any(
        "body component weight_binding" in d.message and "share_attention=True" in d.message
        for d in diagnostics
        if d.level == "warn"
    )
    _res, dag, inf = _metrics(migrated)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    region = dag.loop_regions["loop"]
    assert region.hybrid is False
    assert inf.ledger.total_params == LLAMA_UNIQUE_PARAMS
    assert inf.ledger.flops_per_token == LOOPED_FLOPS_PER_TOKEN
    art = generate_pytorch(_res, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    # 16 independent Repeat layers reused across the two passes.
    assert len(model.layers) == 16
    assert model.layers[0].attn.q_proj.weight is not model.layers[1].attn.q_proj.weight


def test_mixed_per_node_modes_warn_and_become_per_pass_for_that_group() -> None:
    legacy = build_looped_preset()
    loop = _loop_node(legacy)
    for key in ("share_attention", "share_ffn", "share_norm"):
        loop.params.pop(key, None)
    sg = legacy.subgraphs["llama_block"]
    for sn in sg.nodes:
        if sn.type == "Attention":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
        elif sn.type == "SwiGLU":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
        elif sn.id == "norm1":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
        elif sn.id == "norm2":
            sn.params["weight_binding"] = {"mode": "unique"}
    migrated, diagnostics = migrate_legacy_blueprint(legacy)
    loop_m = _loop_node(migrated)
    # Norm group mixes repeat_shared + unique -> not representable per node; the
    # group is treated as per-pass (share_norm=False) with an explicit warning.
    assert (loop_m.params["share_attention"], loop_m.params["share_ffn"], loop_m.params["share_norm"]) == (
        True,
        True,
        False,
    )
    assert any("mixed across-pass weight modes" in d.message for d in diagnostics if d.level == "warn")
    for sn in migrated.subgraphs["llama_block"].nodes:
        assert "weight_binding" not in sn.params, sn.id


def test_legacy_loop_state_consumers_migrate_to_loop_out() -> None:
    # Old body-owning Loop state was an alias of out; a downstream consumer of
    # loop:state must be preserved by rerouting it to the new Loop:out, while the new
    # Loop:state becomes the feedback edge only.
    legacy = _legacy_loop_body()
    for edge in legacy.graph.edges:
        if edge.source == "layers:out":
            edge.source = "layers:state"
    migrated, diagnostics = migrate_legacy_blueprint(legacy)
    edges = _edges(migrated)
    assert ("layers:out", "final_norm:x") in edges
    assert ("layers:state", "final_norm:x") not in edges
    assert ("layers:state", "layers_body:x") in edges
    assert any("legacy body-owning loop" in d.message for d in diagnostics if d.level == "warn")
    _res, dag, inf = _metrics(migrated)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    art = generate_pytorch(_res, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]().eval()
    with torch.no_grad():
        assert model(torch.randint(0, 64, (1, 8))).shape == (1, 8, 64)


def test_legacy_share_weights_true_migrates_to_loop_all_shared() -> None:
    legacy = build_llama_preset()
    gc = legacy.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    repeat = _repeat_node(legacy)
    repeat.params["share_weights"] = True
    repeat.params["inner_layers"] = 2
    repeat.params["times"] = 3
    repeat.params["loop_norm"] = False
    for sn in legacy.subgraphs["llama_block"].nodes:
        sn.params.pop("weight_binding", None)

    migrated, diagnostics = migrate_legacy_blueprint(legacy)
    loop = next(n for n in migrated.graph.nodes if n.type == "Loop")
    body = next(n for n in migrated.graph.nodes if n.type == "Repeat")
    assert loop.id == "layers" and body.id == "layers_body"
    assert loop.params["times"] == 3
    assert body.params["times"] == 2
    assert "share_weights" not in loop.params and "inner_layers" not in loop.params
    assert "mode" not in loop.params
    # Legacy all-shared migrates to Loop switches; Repeat layers are independent.
    assert (loop.params["share_attention"], loop.params["share_ffn"], loop.params["share_norm"]) == (
        True,
        True,
        True,
    )
    for sn in migrated.subgraphs["llama_block"].nodes:
        assert "weight_binding" not in sn.params, sn.id
    assert any(
        "share_weights=True" in d.message and "share_attention=True" in d.message
        for d in diagnostics
        if d.level == "warn"
    )

    _res, dag, inf = _metrics(migrated)
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics
    assert dag.total_residual_layers == 2
    assert dag.execution_residual_layers == 6
    assert dag.loop_regions["layers"].hybrid is False
    llama = build_llama_preset()
    gcl = llama.global_config
    gcl.vocab_size, gcl.d_model, gcl.n_heads, gcl.n_kv_heads = 64, 32, 4, 2
    gcl.n_layers = 2
    _lr, _ld, llama_inf = _metrics(llama)
    assert inf.ledger.total_params == llama_inf.ledger.total_params


def test_legacy_repeat_loop_fields_and_static_stack_migrate() -> None:
    # Legacy mode="loop" Repeat: Repeat(body) + Loop(controller), bindings preserved.
    legacy = build_llama_preset()
    gc = legacy.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    repeat = _repeat_node(legacy)
    repeat.params["mode"] = "loop"
    repeat.params["body_layers"] = 2
    repeat.params["times"] = 3
    repeat.params["loop_norm"] = False
    for sn in legacy.subgraphs["llama_block"].nodes:
        if sn.type == "Attention":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
        elif sn.type in ("SwiGLU", "RMSNorm"):
            sn.params["weight_binding"] = {"mode": "unique"}
    migrated, diagnostics = migrate_legacy_blueprint(legacy)
    loop = next(n for n in migrated.graph.nodes if n.id == "layers")
    body = next(n for n in migrated.graph.nodes if n.id == "layers_body")
    assert loop.type == "Loop" and body.type == "Repeat"
    assert loop.params["times"] == 3 and body.params["times"] == 2
    assert (loop.params["share_attention"], loop.params["share_ffn"], loop.params["share_norm"]) == (
        True,
        False,
        False,
    )
    for sn in migrated.subgraphs["llama_block"].nodes:
        assert "weight_binding" not in sn.params, sn.id
    assert any("legacy body-owning loop" in d.message for d in diagnostics if d.level == "warn")
    _res, dag, inf = _metrics(migrated)
    assert dag.total_residual_layers == 2 and dag.execution_residual_layers == 6
    assert not [d for d in inf.diagnostics if d.level == "error"], inf.diagnostics

    # share_weights=False -> static Repeat stack; inner_layers ignored and dropped;
    # non-loop Repeat cross-layer weight_binding (repeat_shared FFN) is preserved.
    legacy_stack = build_llama_preset()
    rep_s = _repeat_node(legacy_stack)
    rep_s.params["share_weights"] = False
    rep_s.params["inner_layers"] = 9
    rep_s.params["times"] = 4
    for sn in legacy_stack.subgraphs["llama_block"].nodes:
        if sn.type == "SwiGLU":
            sn.params["weight_binding"] = {"mode": "repeat_shared"}
        elif sn.type in ("Attention", "RMSNorm"):
            sn.params["weight_binding"] = {"mode": "unique"}
    migrated_s, diags_s = migrate_legacy_blueprint(legacy_stack)
    rs = _repeat_node(migrated_s)
    assert "mode" not in rs.params
    assert "inner_layers" not in rs.params and "share_weights" not in rs.params
    assert any("legacy loop/stack fields removed" in d.message for d in diags_s if d.level == "warn")
    # Non-loop Repeat bindings are not touched by the Loop sharing migration.
    sg_s = migrated_s.subgraphs["llama_block"]
    for sn in sg_s.nodes:
        if sn.type == "SwiGLU":
            assert sn.params["weight_binding"] == {"mode": "repeat_shared"}
        elif sn.type in ("Attention", "RMSNorm"):
            assert sn.params["weight_binding"] == {"mode": "unique"}
    assert not any(
        "across-pass weight sharing" in d.message for d in diags_s if d.level == "warn"
    )
    _sr, sd, sinf = _metrics(migrated_s)
    assert sd.total_residual_layers == 4
    assert sd.execution_residual_layers == 4
    # Cross-layer FFN sharing still works on the non-loop Repeat stack.
    art_s = generate_pytorch(_sr, sd, ledger=sinf.ledger)
    ns_s: dict = {}
    exec(art_s.model_py, ns_s)
    model_s = ns_s["WeaselLMModel"]()
    assert model_s.layers[0].ffn.gate_proj.weight is model_s.layers[3].ffn.gate_proj.weight
    assert model_s.layers[0].attn.q_proj.weight is not model_s.layers[3].attn.q_proj.weight


# ---------------------------------------------------------------------------
# 7. UI seams: palette, add node, feedback link, proxy scaling
# ---------------------------------------------------------------------------
def test_loop_node_is_first_class_in_l0_palette_and_adds_as_controller() -> None:
    from weasellm.ui.app import _node_types_for_level
    from weasellm.ui.state import AppState

    assert "Loop" in _node_types_for_level("L0")
    state = AppState()
    state.load_preset("llama")
    before_nodes = {n.id for n in state.blueprint.graph.nodes}
    before_subgraphs = set(state.blueprint.subgraphs)
    nid = state.add_node("Loop", (400.0, 400.0))
    node = next(n for n in state.blueprint.graph.nodes if n.id == nid)
    assert node.type == "Loop"
    # Loop is a pure controller: no subgraph auto-created, no subgraph param.
    assert "subgraph" not in node.params
    assert "body_layers" not in node.params
    assert node.params["times"] == 2
    assert node.params["share_attention"] is True
    assert node.params["share_ffn"] is True
    assert node.params["share_norm"] is True
    assert set(state.blueprint.subgraphs) == before_subgraphs
    assert {n.id for n in state.blueprint.graph.nodes} - before_nodes == {nid}


def test_feedback_link_is_allowed_by_the_node_editor_callback_but_duplicates_refused() -> None:
    from weasellm.ui.canvas import reset_click_state
    from weasellm.ui.state import AppState

    state = AppState()
    state.load_preset("looped")
    feedback = next(e for e in state.blueprint.graph.edges if e.source == "loop:state")
    state.delete_edge(feedback.id)
    # External initial edge embed -> Repeat:x already exists; adding the feedback edge
    # through the same callback path as the node editor must be accepted.
    eid = state.add_edge("loop:state", "layers:x")
    assert eid is not None
    assert any(e.id == eid and e.source == "loop:state" for e in state.blueprint.graph.edges)
    assert not [d for d in state.inf_full.diagnostics if d.level == "error"]
    # A second edge to the same entry (neither side Loop:state) is still rejected.
    assert state.add_edge("final_norm:out", "layers:x") is None
    assert "duplicate input link rejected" in state.last_log
    # Deleting and re-adding the initial edge in the other order also works.
    state.delete_edge(next(e.id for e in state.blueprint.graph.edges if e.target == "layers:x" and e.source == "embed:out"))
    assert state.add_edge("embed:out", "layers:x") is not None
    assert state.add_edge("loop:state", "layers:x") is None
    reset_click_state()


def test_proxy_scales_repeat_body_layers_not_loop_passes() -> None:
    proxy = build_proxy_blueprint(build_looped_preset())
    repeat = _repeat_node(proxy)
    loop = _loop_node(proxy)
    # layer_ratio=0.25 scales the 16-layer Repeat body to 4; Loop passes stay 2.
    assert repeat.params["times"] == 4
    assert loop.params["times"] == 2
    dag = analyze_dag(proxy)
    assert dag.total_residual_layers == 4
    assert dag.execution_residual_layers == 8
