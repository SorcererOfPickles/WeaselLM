"""RC2 Phase A: canonical model semantics -- roles, never fixed node names.

Covers the single semantic interface derived from Blueprint + Node Registry +
ParamIdentity/WeightBindingPlan, and the rename invariance it guarantees for every
generated artifact (``model.py``, ``config.json``, ``train_example.py``, ``bench.py``,
``baseline_spec.json``).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import (
    build_huginn_preset,
    build_llama_preset,
    build_moe_preset,
    build_photon_preset,
    build_selectively_tied_preset,
    build_yoco_preset,
)
from weasellm.registry.nodes import (
    BODY_ROLE,
    EMBEDDING_ROLE,
    HEAD_ROLE,
    PARAM_CLASSIFICATION_ROLES,
    derive_model_semantics,
)
from weasellm.schema import ArchBlueprint, ArchMeta, EdgeDef, GlobalConfig, GraphDef, NodeDef

#: Every node id of the llama preset (root + block subgraph) gets a new, unrelated name.
RENAME = {
    "embed": "zz1",
    "lm_head": "zz2",
    "layers": "zz3",
    "final_norm": "foo",
    "mtp": "zz5",
    "norm1": "zz6",
    "attn": "zz7",
    "res1": "zz8",
    "norm2": "zz9",
    "ffn": "zz10",
    "res2": "zz11",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _small_llama() -> ArchBlueprint:
    """A tiny llama preset: fast to instantiate/export, same topology as the preset."""
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    gc.n_layers, gc.max_seq_len = 2, 64
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = 128, 64, 4, 2
    return bp


def _resolved(bp: ArchBlueprint):
    resolved = resolve_blueprint(bp)
    return resolved.blueprint, analyze_dag(resolved.blueprint)


def _load_model(model_py: str, tag: str, tmp_path: Path):
    path = tmp_path / f"{tag}_model.py"
    path.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(tag, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[tag] = module
    spec.loader.exec_module(module)
    return module


def _apply_rename(bp: ArchBlueprint, mapping: dict[str, str]) -> None:
    """Rename every node id consistently (nodes, edges, node-id params)."""

    def _rename_graph(graph) -> None:
        for node in graph.nodes:
            node.id = mapping.get(node.id, node.id)
        for edge in graph.edges:
            src, src_port = edge.source.split(":", 1)
            dst, dst_port = edge.target.split(":", 1)
            edge.source = f"{mapping.get(src, src)}:{src_port}"
            edge.target = f"{mapping.get(dst, dst)}:{dst_port}"
        for node in graph.nodes:
            for key in ("tie_to", "source_chunk"):
                value = node.params.get(key)
                if isinstance(value, str) and value in mapping:
                    node.params[key] = mapping[value]
            wb = node.params.get("weight_binding")
            if isinstance(wb, dict) and isinstance(wb.get("bind_to"), str):
                raw = wb["bind_to"]
                for sep in (":", "."):
                    if sep in raw:
                        scope, nid = raw.split(sep, 1)
                        wb["bind_to"] = f"{scope}{sep}{mapping.get(nid, nid)}"
                        break
                else:
                    if raw in mapping:
                        wb["bind_to"] = mapping[raw]

    _rename_graph(bp.graph)
    for sg in bp.subgraphs.values():
        _rename_graph(sg)
    for sg in bp.l3_graphs.values():
        _rename_graph(sg)


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _bench_body_count(wind_tunnel: Path) -> int:
    """Ask the *exported* bench.py for its Body Params number."""
    code = (
        "import bench, json; "
        "print(json.dumps(bench._count_body_params(bench.WeaselLMModel())))"
    )
    proc = _run(wind_tunnel, "-c", code)
    assert proc.returncode == 0, proc.stderr
    return int(json.loads(proc.stdout.strip().splitlines()[-1]))


def _wrangle_blueprint(init_code: str) -> ArchBlueprint:
    """A small model with a hand-written L3 TensorWrangle (unknown static params)."""
    return ArchBlueprint(
        meta=ArchMeta(name="Rc2Wrangle"),
        global_config=GlobalConfig(
            vocab_size=64, d_model=32, n_heads=2, n_kv_heads=2, n_layers=1, max_seq_len=16
        ),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding", params={"vocab_size": 64, "dim": 32}),
                NodeDef(
                    id="weird",
                    type="TensorWrangle",
                    params={
                        "inputs": ["x"],
                        "outputs": ["out"],
                        "init_code": init_code,
                        "forward_code": "out = x",
                        "output_shapes": {"out": "same_as(x)"},
                    },
                ),
                NodeDef(
                    id="head",
                    type="Linear",
                    params={"in_dim": 32, "out_dim": 64, "tie_weights": True, "tie_to": "emb"},
                ),
            ],
            edges=[
                EdgeDef(id="w1", **{"from": "in:ids", "to": "emb:ids"}),
                EdgeDef(id="w2", **{"from": "emb:out", "to": "weird:x"}),
                EdgeDef(id="w3", **{"from": "weird:out", "to": "head:x"}),
                EdgeDef(id="w4", **{"from": "head:out", "to": "out:logits"}),
            ],
        ),
    )


# ---------------------------------------------------------------------------
# 1. Roles are derived structurally, for every preset
# ---------------------------------------------------------------------------
def test_semantics_roles_are_derived_structurally_from_every_preset() -> None:
    builders = [
        build_llama_preset,
        build_huginn_preset,
        build_yoco_preset,
        build_moe_preset,
        build_photon_preset,
        build_selectively_tied_preset,
    ]
    for builder in builders:
        bp, dag = _resolved(builder())
        sem = derive_model_semantics(bp, total_layers=dag.total_residual_layers)
        nodes = {node.id: node for node in bp.graph.nodes}

        assert sem.embedding, builder.__name__
        assert all(nodes[nid].type == "TokenEmbedding" for nid in sem.embedding)
        assert sem.head, builder.__name__
        assert all(nodes[nid].type == "Linear" for nid in sem.head)
        assert sem.final_norm, builder.__name__
        assert all(nodes[nid].type in ("RMSNorm", "Norm") for nid in sem.final_norm)
        assert all(nodes[nid].type == "MTP" for nid in sem.extra_heads)
        assert all(nodes[nid].type in ("Repeat", "Loop") for nid in sem.layers)

        assert set(sem.param_roles) == set(nodes), "every root node must have exactly one role"
        assert set(sem.param_roles.values()) <= set(PARAM_CLASSIFICATION_ROLES)
        assert sem.n_layers == dag.total_residual_layers
        assert sem.vocab_size == bp.global_config.vocab_size
        assert sem.d_model == bp.global_config.d_model
        for role_ids in (sem.embedding, sem.head, sem.layers, sem.final_norm, sem.extra_heads):
            assert all(nid in nodes for nid in role_ids)

    # The canonical llama preset resolves to the documented roles.
    bp, dag = _resolved(build_llama_preset())
    sem = derive_model_semantics(bp, total_layers=dag.total_residual_layers)
    assert sem.embedding == ("embed",)
    assert sem.head == ("lm_head",)
    assert sem.layers == ("layers",)
    assert sem.final_norm == ("final_norm",)
    assert sem.extra_heads == ("mtp",)
    assert sem.tied is True
    assert sem.tie_map["lm_head"] == "embed"
    assert sem.param_roles == {
        "embed": EMBEDDING_ROLE,
        "layers": BODY_ROLE,
        "final_norm": BODY_ROLE,
        "lm_head": HEAD_ROLE,
        "mtp": "extra_head",
    }
    # Huginn stacks three Repeat stages; all of them are residual stacks.
    huginn, huginn_dag = _resolved(build_huginn_preset())
    huginn_sem = derive_model_semantics(huginn, total_layers=huginn_dag.total_residual_layers)
    assert len(huginn_sem.layers) == 3
    assert huginn_sem.head == ("lm_head",)


# ---------------------------------------------------------------------------
# 2. The generated model.py exposes the stable, documented interface
# ---------------------------------------------------------------------------
def test_generated_model_exposes_semantics_and_role_interface(tmp_path: Path) -> None:
    bp = build_proxy_blueprint(build_llama_preset())
    dag = analyze_dag(bp)
    inf = infer_shapes_and_ledger(bp, dag)
    mod = _load_model(generate_pytorch(bp, dag).model_py, "rc2_iface", tmp_path)

    sem = mod.SEMANTICS
    assert sem["embedding"] == ["embed"]
    assert sem["head"] == ["lm_head"]
    assert sem["layers"] == ["layers"]
    assert sem["final_norm"] == ["final_norm"]
    assert sem["extra_heads"] == ["mtp"]
    assert sem["tied"] is True
    assert sem["tie_map"]["lm_head"] == "embed"
    assert mod.PARAM_ROLES == sem["param_roles"]
    assert mod.WeaselLMModel.SEMANTICS == sem
    assert mod.WeaselLMModel.PARAM_ROLES == sem["param_roles"]

    model = mod.WeaselLMModel()
    counts = mod.count_params_by_role(model)
    assert counts == model.count_params_by_role()
    assert set(counts) == {"embedding", "head", "extra_head", "body"}
    # The tied head contributes no extra tensor; the numbers match the ledger exactly.
    assert counts["embedding"] == inf.ledger.embed_head_params
    assert counts["head"] == 0
    assert counts["extra_head"] == 0
    assert counts["body"] == inf.ledger.body_params
    assert sum(counts.values()) == inf.ledger.total_params

    assert model.vocabulary() == sem["vocab_size"] == bp.global_config.vocab_size

    ids = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        expected = model(ids)
        assert torch.equal(model.FORWARD(ids), expected)
        assert torch.equal(mod.FORWARD(model, ids), expected)
        _, loss, metrics = model.FORWARD(ids, labels=ids)
    assert loss.ndim == 0
    assert set(metrics) == {"ce_loss", "aux_loss", "total_loss"}


# ---------------------------------------------------------------------------
# 3. train_example.py / bench.py use the interface, not node names
# ---------------------------------------------------------------------------
def test_exported_train_and_bench_use_roles_only(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    export_blueprint(_small_llama(), out)

    train = (out / "full_model" / "train_example.py").read_text(encoding="utf-8")
    assert "model.embed" not in train
    assert "num_embeddings" not in train
    assert "SEMANTICS" in train
    assert "FORWARD" in train

    bench = (out / "wind_tunnel" / "bench.py").read_text(encoding="utf-8")
    assert 'if "embed" in name' not in bench
    assert '"lm_head"' not in bench
    assert "count_params_by_role" in bench
    # The vocabulary probe resolves the head/embedding by role, but still inspects the
    # real module attributes (never architecture.json alone).
    assert "num_embeddings" in bench
    assert "SEMANTICS" in bench

    cfg = json.loads((out / "full_model" / "config.json").read_text(encoding="utf-8"))
    assert cfg["semantics"]["embedding"] == ["embed"]
    assert cfg["semantics"]["head"] == ["lm_head"]
    assert cfg["semantics"]["param_roles"]["lm_head"] == "head"

    spec = json.loads((out / "wind_tunnel" / "baseline_spec.json").read_text(encoding="utf-8"))
    assert spec["semantics"]["embedding"] == ["embed"]
    assert spec["semantics"]["layers"] == ["layers"]

    train_run = _run(out / "full_model", "train_example.py")
    assert train_run.returncode == 0, train_run.stderr
    assert "step 10" in train_run.stdout

    bench_run = _run(out / "wind_tunnel", "bench.py", "--dry-run")
    assert bench_run.returncode == 0, bench_run.stderr
    assert "bench.py --dry-run OK" in bench_run.stdout


# ---------------------------------------------------------------------------
# 4. Rename invariance: a hand-built (renamed) model behaves exactly like the preset
# ---------------------------------------------------------------------------
def test_rename_invariance_end_to_end(tmp_path: Path) -> None:
    original = _small_llama()
    renamed = _small_llama()
    _apply_rename(renamed, RENAME)

    bp_a, dag_a = _resolved(original)
    bp_b, dag_b = _resolved(renamed)
    sem_a = derive_model_semantics(bp_a, total_layers=dag_a.total_residual_layers)
    sem_b = derive_model_semantics(bp_b, total_layers=dag_b.total_residual_layers)

    assert sem_b.embedding == ("zz1",)
    assert sem_b.head == ("zz2",)
    assert sem_b.layers == ("zz3",)
    assert sem_b.final_norm == ("foo",)
    assert sem_b.extra_heads == ("zz5",)
    assert sem_a.tied is True and sem_b.tied is True
    assert sem_b.param_roles == {
        RENAME[node_id]: role for node_id, role in sem_a.param_roles.items()
    }
    assert sem_b.subgraph_param_roles["llama_block"] == {
        RENAME[node_id]: role
        for node_id, role in sem_a.subgraph_param_roles["llama_block"].items()
    }

    inf_a = infer_shapes_and_ledger(bp_a, dag_a)
    inf_b = infer_shapes_and_ledger(bp_b, dag_b)
    for field in (
        "total_params",
        "body_params",
        "active_body_params",
        "embed_head_params",
        "flops_per_token",
    ):
        assert getattr(inf_a.ledger, field) == getattr(inf_b.ledger, field), field
    assert inf_a.ledger.param_stat.kind == inf_b.ledger.param_stat.kind

    # Same weights, same forward output, same role counts.
    mod_a = _load_model(generate_pytorch(bp_a, dag_a).model_py, "rc2_orig", tmp_path)
    mod_b = _load_model(generate_pytorch(bp_b, dag_b).model_py, "rc2_renamed", tmp_path)
    assert mod_a.SEMANTICS["embedding"] == ["embed"]
    assert mod_b.SEMANTICS["embedding"] == ["zz1"]
    assert mod_b.SEMANTICS["head"] == ["zz2"]

    torch.manual_seed(1234)
    model_a = mod_a.WeaselLMModel()
    torch.manual_seed(1234)
    model_b = mod_b.WeaselLMModel()
    remapped_state = {
        ".".join(RENAME.get(part, part) for part in key.split(".")): value
        for key, value in model_a.state_dict().items()
    }
    # strict=True: any rename that changed the module tree would fail here.
    model_b.load_state_dict(remapped_state)

    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        out_a = model_a.FORWARD(ids)
        out_b = model_b.FORWARD(ids)
    assert torch.equal(out_a, out_b)

    counts_a = mod_a.count_params_by_role(model_a)
    counts_b = mod_b.count_params_by_role(model_b)
    assert counts_a == counts_b
    assert sum(counts_a.values()) == inf_a.ledger.total_params == inf_b.ledger.total_params

    # Exported artifacts: the Wind-Tunnel Body Params number is identical by role.
    out_a_dir = tmp_path / "orig_bundle"
    out_b_dir = tmp_path / "renamed_bundle"
    export_blueprint(original, out_a_dir)
    export_blueprint(renamed, out_b_dir)

    proxy_a = build_proxy_blueprint(original)
    proxy_inf = infer_shapes_and_ledger(proxy_a, analyze_dag(proxy_a))
    body_a = _bench_body_count(out_a_dir / "wind_tunnel")
    body_b = _bench_body_count(out_b_dir / "wind_tunnel")
    assert body_a == body_b == proxy_inf.ledger.body_params

    # The renamed bundle's scripts still run against the role interface.
    renamed_train = _run(out_b_dir / "full_model", "train_example.py")
    assert renamed_train.returncode == 0, renamed_train.stderr
    renamed_bench = _run(out_b_dir / "wind_tunnel", "bench.py", "--dry-run")
    assert renamed_bench.returncode == 0, renamed_bench.stderr


# ---------------------------------------------------------------------------
# 5. Ledger classification follows roles, not vocabulary width
# ---------------------------------------------------------------------------
def test_ledger_classifies_by_role_not_by_vocab_width(tmp_path: Path) -> None:
    bp = ArchBlueprint(
        meta=ArchMeta(name="RoleLedger"),
        global_config=GlobalConfig(
            vocab_size=64, d_model=32, n_heads=2, n_kv_heads=2, n_layers=1, max_seq_len=16
        ),
        graph=GraphDef(
            inputs=["ids"],
            outputs=["logits"],
            nodes=[
                NodeDef(id="emb", type="TokenEmbedding", params={"vocab_size": 64, "dim": 32}),
                # Vocabulary-wide, but mid-stack: *body* by role, never "head".
                NodeDef(id="wide_mid", type="Linear", params={"in_dim": 32, "out_dim": 64}),
                NodeDef(id="head", type="Linear", params={"in_dim": 64, "out_dim": 64}),
            ],
            edges=[
                EdgeDef(id="e1", **{"from": "in:ids", "to": "emb:ids"}),
                EdgeDef(id="e2", **{"from": "emb:out", "to": "wide_mid:x"}),
                EdgeDef(id="e3", **{"from": "wide_mid:out", "to": "head:x"}),
                EdgeDef(id="e4", **{"from": "head:out", "to": "out:logits"}),
            ],
        ),
    )
    bp_r, dag = _resolved(bp)
    sem = derive_model_semantics(bp_r, total_layers=dag.total_residual_layers)
    assert sem.head == ("head",)
    assert sem.param_roles == {
        "emb": EMBEDDING_ROLE,
        "wide_mid": BODY_ROLE,
        "head": HEAD_ROLE,
    }

    inf = infer_shapes_and_ledger(bp_r, dag)
    assert inf.ledger.body_params == 32 * 64  # only wide_mid
    assert inf.ledger.embed_head_params == 64 * 32 + 64 * 64  # embedding + real head
    assert inf.ledger.total_params == 32 * 64 + 64 * 32 + 64 * 64

    helper = _load_model(generate_pytorch(bp_r, dag).model_py, "rc2_ledger", tmp_path)
    counts = helper.count_params_by_role(helper.WeaselLMModel())
    assert counts["body"] == inf.ledger.body_params
    assert counts["head"] == 64 * 64
    assert counts["embedding"] == 64 * 32


# ---------------------------------------------------------------------------
# 6. exact/estimated/unknown StatValue semantics survive (never zero-filled)
# ---------------------------------------------------------------------------
def test_unknown_stat_semantics_are_not_zero_filled_by_roles() -> None:
    bp_r, dag = _resolved(_wrangle_blueprint("self.lam = nn.Parameter("))
    inf = infer_shapes_and_ledger(bp_r, dag)
    assert inf.ledger.param_stat.kind == "unknown"
    assert inf.ledger.param_stat.value is None
    assert inf.ledger.param_stat.format() == "Unknown"
    assert "root.weird" in inf.ledger.unknown_modules()

    sem = derive_model_semantics(bp_r, total_layers=dag.total_residual_layers)
    assert sem.embedding == ("emb",)
    assert sem.head == ("head",)
    assert sem.param_roles["weird"] == BODY_ROLE

    renamed = _wrangle_blueprint("self.lam = nn.Parameter(")
    _apply_rename(renamed, {"emb": "zz1", "weird": "zz2", "head": "zz3"})
    renamed_bp, renamed_dag = _resolved(renamed)
    renamed_inf = infer_shapes_and_ledger(renamed_bp, renamed_dag)
    assert renamed_inf.ledger.param_stat.kind == "unknown"
    assert renamed_inf.ledger.param_stat.value is None
    assert "root.zz2" in renamed_inf.ledger.unknown_modules()
    assert renamed_inf.ledger.body_params == inf.ledger.body_params
    assert renamed_inf.ledger.embed_head_params == inf.ledger.embed_head_params

    # Deriving semantics repeatedly must never mutate the honest ledger statistics.
    derive_model_semantics(renamed_bp, total_layers=renamed_dag.total_residual_layers)
    again = infer_shapes_and_ledger(renamed_bp, renamed_dag)
    assert again.ledger.param_stat.kind == "unknown"
    assert again.ledger.param_stat.value is None
    assert any(ms.field == "params" and ms.stat.value is None for ms in again.ledger.module_stats)
