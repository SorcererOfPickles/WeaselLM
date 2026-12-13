"""Tests for Level 3 Tensor Algebra primitives, TensorWrangle codegen, and 4-level Dive-Inside."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.registry.nodes import NODE_REGISTRY, resolve_node_ports
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
)
from weasellm.ui.state import AppState


def test_l3_registry_and_dynamic_ports() -> None:
    expected = {
        "Linear",
        "Split",
        "Concat",
        "Reshape",
        "Permute",
        "MathOp",
        "Activation",
        "Norm",
        "LearnableParam",
        "SDPA_Core",
        "Scan_Core",
        "TensorWrangle",
    }
    assert expected.issubset(set(NODE_REGISTRY.keys()))

    wrangle = NodeDef(
        id="diff_mix",
        type="TensorWrangle",
        params={"inputs": ["attn1", "attn2"], "outputs": ["out"]},
    )
    assert resolve_node_ports(wrangle) == (("attn1", "attn2"), ("out",))

    split_n = NodeDef(id="sp", type="Split", params={"sizes": [64, 64, 64]})
    assert resolve_node_ports(split_n) == (("x",), ("out_0", "out_1", "out_2"))


def test_tensor_wrangle_codegen_and_execution(tmp_path: Path) -> None:
    bp = ArchBlueprint(
        meta=ArchMeta(name="WrangleTest"),
        global_config=GlobalConfig(vocab_size=64, d_model=32, n_heads=2, n_kv_heads=2),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding", params={"vocab_size": "$vocab_size", "dim": "$d_model"}),
                NodeDef(
                    id="diff_mix",
                    type="TensorWrangle",
                    params={
                        "inputs": ["attn1", "attn2"],
                        "outputs": ["out"],
                        "init_code": "self.lam = nn.Parameter(torch.tensor(0.5))",
                        "forward_code": "out = attn1 - self.lam * attn2",
                        "output_shapes": {"out": "same_as(attn1)"},
                    },
                ),
                NodeDef(id="head", type="Linear", params={"in_dim": "$d_model", "out_dim": "$vocab_size", "tie_weights": True, "tie_to": "emb"}),
            ],
            edges=[
                EdgeDef(id="e1", **{"from": "in:ids", "to": "emb:ids"}),
                EdgeDef(id="e2", **{"from": "emb:out", "to": "diff_mix:attn1"}),
                EdgeDef(id="e3", **{"from": "emb:out", "to": "diff_mix:attn2"}),
                EdgeDef(id="e4", **{"from": "diff_mix:out", "to": "head:x"}),
                EdgeDef(id="e5", **{"from": "head:out", "to": "out:logits"}),
            ],
        ),
    )
    res = resolve_blueprint(bp)
    dag = analyze_dag(res.blueprint)
    assert not dag.diagnostics
    inf = infer_shapes_and_ledger(res.blueprint, dag)
    assert not inf.diagnostics
    assert inf.edge_shapes["e4"][-1] == 32

    art = generate_pytorch(res.blueprint, dag)
    mod_path = tmp_path / "wrangle_model.py"
    mod_path.write_text(art.model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("wrangle_model", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.WeaselLMModel()
    x = torch.randint(0, 64, (2, 8))
    logits = model(x)
    assert logits.shape == (2, 8, 64)


def test_four_level_dive_inside_navigation() -> None:
    state = AppState()
    assert state.nav_stack == [("L0", "模型总览")]
    state.dive_into("L1", "llama_block")
    state.dive_into("L2", "attn")
    state.dive_into("L3", "attn")
    assert len(state.nav_stack) == 4
    # Browsing is read-only: the preview exists in the view but is NOT persisted.
    assert state.blueprint.l3_graphs == {}
    assert state.active_l3_graph() is not None
    assert state.l3_state("llama_block", "attn") == "derived"
    # An explicit conversion is what writes the graph.
    key = state.materialize_active_l3()
    assert key == "llama_block.attn"
    assert state.l3_state("llama_block", "attn") == "custom"
    assert state.dive_up()
    assert state.active_graph == "L2:attn"
    state.jump_to_crumb(0)
    assert state.active_graph == "diagram"
