"""Random valid DAG fuzzing -> codegen -> syntax validation."""

from __future__ import annotations

import ast
import random

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
)


def test_random_chain_dag_fuzz() -> None:
    rng = random.Random(12345)
    for trial in range(10):
        n_mid = rng.randint(1, 5)
        nodes = [
            NodeDef(id="emb", type="TokenEmbedding", params={"vocab_size": "$vocab_size", "dim": "$d_model"}),
        ]
        edges = [EdgeDef(id="e_in", **{"from": "in:ids", "to": "emb:ids"})]
        prev = "emb:out"

        for i in range(n_mid):
            nid = f"m{i}"
            choice = rng.choice(["RMSNorm", "SwiGLU", "MoE"])
            if choice == "RMSNorm":
                nodes.append(NodeDef(id=nid, type="RMSNorm", params={"dim": "$d_model"}))
            elif choice == "SwiGLU":
                nodes.append(NodeDef(id=nid, type="SwiGLU", params={"dim": "$d_model", "mult": 2.0}))
            else:
                nodes.append(NodeDef(id=nid, type="MoE", params={"dim": "$d_model", "num_experts": 4, "top_k": 2}))
            edges.append(EdgeDef(id=f"e_{i}", **{"from": prev, "to": f"{nid}:x"}))
            prev = f"{nid}:out"

        nodes.append(NodeDef(id="head", type="Linear", params={"in_dim": "$d_model", "out_dim": "$vocab_size", "tie_weights": True, "tie_to": "emb"}))
        edges.append(EdgeDef(id="e_h", **{"from": prev, "to": "head:x"}))
        edges.append(EdgeDef(id="e_out", **{"from": "head:out", "to": "out:logits"}))

        bp = ArchBlueprint(
            meta=ArchMeta(name=f"Fuzz-{trial}"),
            global_config=GlobalConfig(d_model=128, n_heads=4, n_kv_heads=2),
            graph=GraphDef(nodes=nodes, edges=edges),
        )
        res = resolve_blueprint(bp)
        dag = analyze_dag(res.blueprint)
        assert not dag.diagnostics
        inf = infer_shapes_and_ledger(res.blueprint, dag)
        assert not inf.diagnostics
        art = generate_pytorch(res.blueprint, dag)
        ast.parse(art.model_py)
