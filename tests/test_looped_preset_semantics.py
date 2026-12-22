"""Loop node + per-component weight sharing.

The Looped preset uses the dedicated **Loop node** (1 input ``x``, 2 outputs
``out``/``state``) with a body of 16 independent blocks (``body_layers=16``) executed
for 2 passes (``times=2``).  Weight sharing is the separate per-component mechanism
on the body nodes' ``weight_binding``: ``repeat_shared`` reuses a component across
passes, ``unique`` gives every pass its own copy.  Legacy Repeat loop fields still
load through migration (with warnings) and as an un-migrated fallback.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.loop_semantics import node_loop_spec
from weasellm.compiler.migration import migrate_legacy_blueprint
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.compiler.weight_binding import BINDABLE_NODE_TYPES
from weasellm.main import export_blueprint
from weasellm.presets import build_llama_preset, build_looped_preset
from weasellm.registry.nodes import NODE_REGISTRY

LLAMA_UNIQUE_PARAMS = 208_978_944
LLAMA_BODY_PARAMS = 176_210_944
LLAMA_FLOPS_PER_TOKEN = 817_465_344
LOOPED_FLOPS_PER_TOKEN = 1_438_320_640
SHARED_COMPONENT_TYPES = ("Attention", "SwiGLU", "RMSNorm")


def _loop_node(bp, *, resolved: bool = False):
    if resolved:
        bp = resolve_blueprint(bp, proxy=False).blueprint
    return next(n for n in bp.graph.nodes if n.type == "Loop")


_repeat = _loop_node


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
        if node.type == "Loop":
            node.params["scalable"] = False
    return bp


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


def test_looped_node_params_are_dedicated_loop_16_bodies_2_passes_with_component_sharing() -> None:
    bp = build_looped_preset()
    loop = _repeat(bp)
    assert loop.type == "Loop"
    # A dedicated Loop node: no Repeat mode field; one input x, outputs out + state.
    assert "mode" not in loop.params
    # body_layers follows the global $n_layers (default 16).
    assert loop.params["body_layers"] == "$n_layers"
    assert loop.params["times"] == 2
    assert loop.params["loop_norm"] is False
    # share_weights is no longer baked into the Loop node.
    assert "share_weights" not in loop.params
    assert "inner_layers" not in loop.params

    resolved_loop = _repeat(bp, resolved=True)
    assert resolved_loop.type == "Loop"
    assert resolved_loop.params["body_layers"] == 16
    assert resolved_loop.params["times"] == 2

    # Weight sharing is explicit per component on the body subgraph.
    sg = bp.subgraphs["llama_block"]
    for node in sg.nodes:
        if node.type in SHARED_COMPONENT_TYPES:
            assert node.params.get("weight_binding") == {"mode": "repeat_shared"}, node.id
    spec = node_loop_spec("Loop", loop.params, bp)
    assert spec.is_loop and spec.body_layers == 16 and spec.times == 2
    assert spec.all_shared_across_passes

    # Registry/schema/ports contract for the dedicated Loop node.
    assert "Loop" in NODE_REGISTRY
    spec_reg = NODE_REGISTRY["Loop"]
    assert spec_reg.inputs == ("x",)
    assert spec_reg.outputs == ("out", "state")
    validate = spec_reg.validate_config
    assert validate is not None
    assert validate("layers", loop.params, None) == []


def test_looped_params_equal_llama_and_depth_is_16_physical_32_execution() -> None:
    looped_res, looped_dag, looped_inf = _metrics(build_looped_preset())
    llama_res, llama_dag, llama_inf = _metrics(build_llama_preset())
    assert looped_res is not None and llama_res is not None

    # Unique params (and the body) match the 16-layer Llama exactly.
    assert looped_inf.ledger.total_params == LLAMA_UNIQUE_PARAMS
    assert llama_inf.ledger.total_params == LLAMA_UNIQUE_PARAMS
    assert looped_inf.ledger.body_params == LLAMA_BODY_PARAMS
    assert looped_inf.ledger.body_params == llama_inf.ledger.body_params

    # 16 distinct physical layers, executed 32 times per forward (16 x 2).
    assert looped_dag.total_residual_layers == 16
    assert looped_dag.execution_residual_layers == 32
    assert looped_inf.ledger.physical_depth == 16
    assert looped_inf.ledger.execution_depth == 32
    assert not [d for d in looped_inf.diagnostics if d.level == "error"]

    # Execution FLOPs: the 16-layer body term doubles; the root (embedding/head/
    # MTP/final norm) is paid once, so the ledger total is 1.759x Llama, not 2x.
    assert llama_inf.ledger.flops_per_token == LLAMA_FLOPS_PER_TOKEN
    assert looped_inf.ledger.flops_per_token == LOOPED_FLOPS_PER_TOKEN
    per_block = (LOOPED_FLOPS_PER_TOKEN - LLAMA_FLOPS_PER_TOKEN) // 16
    fixed = LLAMA_FLOPS_PER_TOKEN - 16 * per_block
    assert per_block > 0 and fixed > 0
    assert LOOPED_FLOPS_PER_TOKEN == fixed + 32 * per_block
    # Body execution work is exactly twice the 16-layer Llama body work.
    assert LOOPED_FLOPS_PER_TOKEN - fixed == 2 * (LLAMA_FLOPS_PER_TOKEN - fixed)


def test_export_structure_is_16_block_modulelist_run_twice() -> None:
    resolved = resolve_blueprint(build_looped_preset()).blueprint
    dag = analyze_dag(resolved)
    ledger = infer_shapes_and_ledger(resolved, dag).ledger
    art = generate_pytorch(resolved, dag, ledger=ledger)
    src = art.model_py

    assert "self.layers = nn.ModuleList([Subgraph_LlamaBlock() for _ in range(16)])" in src
    assert "self.layers = Subgraph_LlamaBlock()" not in src
    assert "_n_loops_layers = int(num_loops) if num_loops is not None else 2" in src
    assert "for _t in range(_n_loops_layers):" in src
    assert "for _blk in self.layers:" in src
    # loop_norm is off: 16 layers, no extra RMSNorm, params equal Llama.
    assert "self.layers_loop_norm" not in src
    # Residual init uses the execution depth (32), as for any tall/looped model.
    assert "math.sqrt(2 * 32)" in src

    cfg = json.loads(art.config_json)
    assert cfg["n_layers"] == 16
    assert cfg["semantics"]["n_layers"] == 16
    assert cfg["semantics"]["design_n_layers"] == 16
    assert cfg["depth"]["physical_residual_layers"] == 16
    assert cfg["depth"]["execution_residual_layers"] == 32
    assert cfg["depth"]["unique_params"] == LLAMA_UNIQUE_PARAMS
    assert cfg["depth"]["flops_per_token"] == LOOPED_FLOPS_PER_TOKEN


def test_run_executes_16_distinct_blocks_twice_and_num_loops_overrides() -> None:
    torch.manual_seed(0)
    model_cls, _art, _resolved, _dag = _compile(_small_looped(), "looped_runtime")
    model = model_cls().eval()
    blocks = model.layers
    assert isinstance(blocks, torch.nn.ModuleList)
    assert len(blocks) == 16

    # Every one of the 16 blocks owns distinct parameter objects (unique weights).
    first_params = [next(iter(block.parameters())) for block in blocks]
    assert len({id(param) for param in first_params}) == 16
    all_param_ids = [id(param) for block in blocks for param in block.parameters()]
    assert len(all_param_ids) == len(set(all_param_ids))

    calls = [0] * 16

    def _hook(index):
        def _record(_module, _inputs, _output):
            calls[index] += 1

        return _record

    for index, block in enumerate(blocks):
        block.register_forward_hook(_hook(index))

    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        model(ids)
    assert calls == [2] * 16, calls

    # Runtime num_loops overrides the default 2 passes with 3 passes.
    calls[:] = [0] * 16
    with torch.no_grad():
        out = model(ids, num_loops=3)
    assert calls == [3] * 16, calls
    assert out.shape == (1, 8, 64)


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


def test_loop_with_one_block_all_shared_reuses_it_for_n_passes() -> None:
    """The old 1 block x N passes loop is an explicit body_layers=1 configuration."""
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 4
    repeat = _repeat(bp)
    repeat.params["body_layers"] = 1
    repeat.params["times"] = 4

    resolved, dag, inf = _metrics(bp)
    assert dag.total_residual_layers == 1
    assert dag.execution_residual_layers == 4
    assert inf.ledger.physical_depth == 1
    assert inf.ledger.execution_depth == 4

    art = generate_pytorch(resolved, dag)
    assert "self.layers = Subgraph_LlamaBlock()" in art.model_py
    assert "self.layers = nn.ModuleList" not in art.model_py
    assert "_n_loops_layers = int(num_loops) if num_loops is not None else 4" in art.model_py
    assert "for _t in range(_n_loops_layers):" in art.model_py
    assert "v_layers_out = self.layers(" in art.model_py


def test_two_block_body_three_passes_matches_two_layer_llama_params() -> None:
    """Loop body with 2 independent blocks x 3 passes: depth, params and FLOPs."""
    bp_loop = build_looped_preset()
    gc = bp_loop.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    repeat = _repeat(bp_loop)
    repeat.params["body_layers"] = 2
    repeat.params["times"] = 3
    repeat.params["scalable"] = False
    loop_res, loop_dag, loop_inf = _metrics(bp_loop)

    llama = build_llama_preset()
    gc_l = llama.global_config
    gc_l.vocab_size, gc_l.d_model, gc_l.n_heads, gc_l.n_kv_heads = 64, 32, 4, 2
    gc_l.n_layers = 2
    llama_res, llama_dag, llama_inf = _metrics(llama)
    assert llama_dag.total_residual_layers == 2

    assert loop_dag.total_residual_layers == 2
    assert loop_dag.execution_residual_layers == 6
    assert loop_inf.ledger.physical_depth == 2
    assert loop_inf.ledger.execution_depth == 6
    # All components share across passes -> unique params equal the 2-layer Llama.
    assert loop_inf.ledger.total_params == llama_inf.ledger.total_params

    # Solve fixed + times * body from the 1-pass and 3-pass loops.
    bp_one = build_looped_preset()
    gc_o = bp_one.global_config
    gc_o.vocab_size, gc_o.d_model, gc_o.n_heads, gc_o.n_kv_heads = 64, 32, 4, 2
    gc_o.n_layers = 2
    rep_o = _repeat(bp_one)
    rep_o.params["body_layers"] = 2
    rep_o.params["times"] = 1
    rep_o.params["scalable"] = False
    _ro, _do, one_inf = _metrics(bp_one)
    pass_flops = (loop_inf.ledger.flops_per_token - one_inf.ledger.flops_per_token) / 2
    fixed = one_inf.ledger.flops_per_token - pass_flops
    assert pass_flops > 0 and fixed > 0
    assert loop_inf.ledger.flops_per_token == pytest.approx(fixed + 3 * pass_flops)


def _hybrid_loop(*, attention_shared: bool, ffn_shared: bool, norm_shared: bool):
    bp = build_looped_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.max_seq_len = 16
    gc.n_layers = 2
    repeat = _repeat(bp)
    repeat.params["body_layers"] = 2
    repeat.params["times"] = 2
    repeat.params["scalable"] = False
    for sn in bp.subgraphs["llama_block"].nodes:
        mode = None
        if sn.type == "Attention":
            mode = "repeat_shared" if attention_shared else "unique"
        elif sn.type == "SwiGLU":
            mode = "repeat_shared" if ffn_shared else "unique"
        elif sn.type == "RMSNorm":
            mode = "repeat_shared" if norm_shared else "unique"
        if mode is not None:
            sn.params["weight_binding"] = {"mode": mode}
    return bp


def test_per_component_sharing_attention_shared_but_ffn_and_norm_unique() -> None:
    torch.manual_seed(3)
    bp = _hybrid_loop(attention_shared=True, ffn_shared=False, norm_shared=False)
    resolved, dag, inf = _metrics(bp)
    assert (dag.total_residual_layers, dag.execution_residual_layers) == (2, 4)
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    blocks = model.layers
    assert len(blocks) == 4  # pass-major: index = pass*K + body
    for k in range(2):
        pass0, pass1 = blocks[k], blocks[2 + k]
        # Attention is shared across passes: the same parameter objects.
        assert pass0.attn.q_proj.weight is pass1.attn.q_proj.weight
        assert pass0.attn.k_proj.weight is pass1.attn.k_proj.weight
        assert pass0.attn.v_proj.weight is pass1.attn.v_proj.weight
        assert pass0.attn.o_proj.weight is pass1.attn.o_proj.weight
        # FFN and Norm are not shared: separate tensors and values per pass.
        assert pass0.ffn.gate_proj.weight is not pass1.ffn.gate_proj.weight
        assert pass0.ffn.up_proj.weight is not pass1.ffn.up_proj.weight
        assert pass0.ffn.down_proj.weight is not pass1.ffn.down_proj.weight
        assert pass0.norm1.weight is not pass1.norm1.weight
        assert pass0.norm2.weight is not pass1.norm2.weight
    # The two body positions are independent even for shared components.
    assert blocks[0].attn.q_proj.weight is not blocks[1].attn.q_proj.weight

    unique = sum(p.numel() for p in set(model.parameters()))
    assert unique == inf.ledger.total_params

    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        out = model(ids)
    assert out.shape == (1, 8, 64)
    # Only the configured `times` pass copies exist; num_loops cannot exceed it.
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


def test_repeat_static_stack_and_non_loop_repeat_shared_still_work() -> None:
    # Repeat is the static stack: times expands independent layers; repeat_shared
    # shares SwiGLU across the expanded layers, Attention stays unique.
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 3
    repeat = next(n for n in bp.graph.nodes if n.type == "Repeat")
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
    # SwiGLU shared across the 3 expanded layers; Attention unique.
    assert "_rep_layers_i.ffn" in art.model_py
    ns: dict = {}
    exec(art.model_py, ns)
    model = ns["WeaselLMModel"]()
    assert model.layers[0].ffn.gate_proj.weight is model.layers[2].ffn.gate_proj.weight
    assert model.layers[0].attn.q_proj.weight is not model.layers[2].attn.q_proj.weight
    assert sum(p.numel() for p in set(model.parameters())) == inf.ledger.total_params


def test_legacy_repeat_mode_loop_migrates_to_dedicated_loop_node() -> None:
    # Repeat(mode="loop", body_layers=K, times=T) -> dedicated Loop node, same id,
    # same params/subgraph (component weight_binding preserved).
    legacy = build_llama_preset()
    gc = legacy.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    repeat = next(n for n in legacy.graph.nodes if n.type == "Repeat")
    original_id = repeat.id
    repeat.params.pop("share_weights", None)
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
    loop = next(n for n in migrated.graph.nodes if n.id == original_id)
    assert loop.type == "Loop"
    assert "mode" not in loop.params
    assert loop.params["body_layers"] == 2
    assert loop.params["times"] == 3
    assert not any(n.type == "Repeat" for n in migrated.graph.nodes)
    for sn in migrated.subgraphs["llama_block"].nodes:
        if sn.type == "Attention":
            assert sn.params["weight_binding"] == {"mode": "repeat_shared"}
        elif sn.type in ("SwiGLU", "RMSNorm"):
            assert sn.params["weight_binding"] == {"mode": "unique"}
    assert any("legacy mode='loop'" in d.message for d in diagnostics if d.level == "warn")
    _res, dag, inf = _metrics(migrated)
    assert dag.total_residual_layers == 2
    assert dag.execution_residual_layers == 6


def test_legacy_share_weights_inner_layers_migrate_to_loop_with_warnings() -> None:
    # Legacy share_weights=True + inner_layers=K + times=T -> Loop K blocks, T passes,
    # all components repeat_shared.
    legacy = build_llama_preset()
    gc = legacy.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers = 2
    repeat = next(n for n in legacy.graph.nodes if n.type == "Repeat")
    repeat.params["share_weights"] = True
    repeat.params["inner_layers"] = 2
    repeat.params["times"] = 3
    repeat.params["loop_norm"] = False
    for sn in legacy.subgraphs["llama_block"].nodes:
        sn.params.pop("weight_binding", None)

    migrated, diagnostics = migrate_legacy_blueprint(legacy)
    r = next(n for n in migrated.graph.nodes if n.type == "Loop")
    assert not any(n.type == "Repeat" for n in migrated.graph.nodes)
    assert r.params["body_layers"] == 2
    assert r.params["times"] == 3
    assert "share_weights" not in r.params and "inner_layers" not in r.params
    assert "mode" not in r.params
    for sn in migrated.subgraphs["llama_block"].nodes:
        if sn.type in BINDABLE_NODE_TYPES:
            assert sn.params["weight_binding"] == {"mode": "repeat_shared"}
    assert any("share_weights=True" in d.message for d in diagnostics if d.level == "warn")

    # The migrated Loop has the same unique params as the equivalent stack of 2 Llama layers.
    _res, dag, inf = _metrics(migrated)
    assert dag.total_residual_layers == 2
    assert dag.execution_residual_layers == 6
    llama = build_llama_preset()
    gcl = llama.global_config
    gcl.vocab_size, gcl.d_model, gcl.n_heads, gcl.n_kv_heads = 64, 32, 4, 2
    gcl.n_layers = 2
    _lr, _ld, llama_inf = _metrics(llama)
    assert inf.ledger.total_params == llama_inf.ledger.total_params

    # Legacy share_weights=False: static Repeat stack; inner_layers ignored and dropped.
    legacy_stack = build_llama_preset()
    rep_s = next(n for n in legacy_stack.graph.nodes if n.type == "Repeat")
    rep_s.params["share_weights"] = False
    rep_s.params["inner_layers"] = 9
    rep_s.params["times"] = 4
    migrated_s, diags_s = migrate_legacy_blueprint(legacy_stack)
    rs = next(n for n in migrated_s.graph.nodes if n.type == "Repeat")
    assert "mode" not in rs.params
    assert "inner_layers" not in rs.params and "share_weights" not in rs.params
    assert any("legacy loop fields" in d.message for d in diags_s if d.level == "warn")
    _sr, sd, sinf = _metrics(migrated_s)
    assert sd.total_residual_layers == 4
    assert sd.execution_residual_layers == 4


def test_loop_state_output_is_legal_and_equals_out_for_feedback_body() -> None:
    """Loop has outputs out + state; state is a legal downstream sink and equals out
    for a pure feedback body (x -> body -> next x)."""
    from weasellm.registry.nodes import resolve_node_ports
    from weasellm.schema import NodeDef

    torch.manual_seed(5)
    bp_out = _small_looped()
    resolved, dag, inf = _metrics(bp_out)
    loop = _repeat(resolved)
    in_ports, out_ports = resolve_node_ports(loop, resolved.subgraphs)
    assert in_ports == ("x",)
    assert out_ports == ("out", "state")
    art = generate_pytorch(resolved, dag, ledger=inf.ledger)
    assert "v_layers_state = v_layers_out" in art.model_py
    ns_out: dict = {}
    exec(art.model_py, ns_out)
    torch.manual_seed(5)
    model_out = ns_out["WeaselLMModel"]().eval()
    ids = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        logits_out = model_out(ids)

    # Route the downstream graph through loop:state instead of loop:out.
    bp_state = _small_looped()
    for edge in bp_state.graph.edges:
        if edge.target == "final_norm:x":
            edge.source = "layers:state"
    res_state, dag_state, inf_state = _metrics(bp_state)
    assert not [d for d in inf_state.diagnostics if d.level == "error"]
    assert not [d for d in dag_state.diagnostics if d.level == "error"]
    art_state = generate_pytorch(res_state, dag_state, ledger=inf_state.ledger)
    ns_state: dict = {}
    exec(art_state.model_py, ns_state)
    torch.manual_seed(5)
    model_state = ns_state["WeaselLMModel"]().eval()
    with torch.no_grad():
        logits_state = model_state(ids)
    assert torch.equal(logits_out, logits_state)


def test_loop_node_is_first_class_in_l0_palette_and_can_be_added() -> None:
    from weasellm.ui.app import _node_types_for_level
    from weasellm.ui.state import AppState

    assert "Loop" in _node_types_for_level("L0")
    state = AppState()
    state.load_preset("llama")
    before = {n.id for n in state.blueprint.graph.nodes}
    nid = state.add_node("Loop", (400.0, 400.0))
    node = next(n for n in state.blueprint.graph.nodes if n.id == nid)
    assert node.type == "Loop"
    assert node.params.get("subgraph") in state.blueprint.subgraphs
    assert {n.id for n in state.blueprint.graph.nodes} - before == {nid}


def test_proxy_scales_loop_body_layers_not_only_passes() -> None:
    proxy = build_proxy_blueprint(build_looped_preset())
    repeat = _repeat(proxy)
    # layer_ratio=0.25 scales the 16 physical body blocks to 4; passes stay 2.
    assert repeat.params["body_layers"] == 4
    assert repeat.params["times"] == 2
    dag = analyze_dag(proxy)
    assert dag.total_residual_layers == 4
    assert dag.execution_residual_layers == 8
