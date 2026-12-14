"""Structural Chunk/Unchunk ``orig_len`` binding, Add broadcasting, and enum guards.

The regression these tests pin down: the old codegen remembered only the *last*
Chunk it emitted and reused that variable for every later Unchunk.  In a nested
PHOTON stack (``chunk1 -> ... -> chunk2 -> ... -> unchunk2 -> ... -> unchunk1``)
the outer Unchunk then sliced to the inner Chunk's length, silently changing the
model's sequence length (dimension errors at 5/16/17/64/65 tokens, depending on
the chunk factors).

The tests build blueprints, not node-name patches, and run the exported model in a
clean subprocess so the generated code is exercised exactly as a user would run it.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.presets import build_llama_preset, build_photon_preset
from weasellm.registry.nodes import NODE_REGISTRY
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    ProxyScaleConfig,
    SubgraphDef,
)

#: The exact parameter count of the PHOTON export attached to the bug report.  The
#: blueprint rebuilt by ``_photon_equivalent`` reproduces it bit-for-bit.
ATTACHED_PARAM_COUNT = 34_609_664
#: Sequence lengths the bug report exercised.
LENGTHS = (1, 2, 3, 5, 7, 16, 17, 31, 64, 65, 127, 257, 513)


# ---------------------------------------------------------------------------
# Blueprint builders (structural, no node-name patches)
# ---------------------------------------------------------------------------

def _llama_block() -> SubgraphDef:
    """A standard pre-norm Llama block reused by every Repeat in these tests."""
    return build_llama_preset().subgraphs["llama_block"].model_copy(deep=True)


def _config(
    *,
    d_model: int = 32,
    n_heads: int = 4,
    n_kv_heads: int = 1,
    vocab_size: int = 64,
    n_layers: int = 8,
    max_seq_len: int = 1024,
) -> GlobalConfig:
    return GlobalConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_layers=n_layers,
        max_seq_len=max_seq_len,
    )


def _chunk(node_id: str, chunk_size: int = 4) -> NodeDef:
    return NodeDef(
        id=node_id,
        type="Chunk",
        params={
            "chunk_size": chunk_size,
            "method": "concat_proj",
            "in_dim": "$d_model",
            "out_dim": "$d_model",
        },
    )


def _unchunk(node_id: str, chunk_size: int = 4, source_chunk: str = "") -> NodeDef:
    return NodeDef(
        id=node_id,
        type="Unchunk",
        params={
            "chunk_size": chunk_size,
            "method": "linear_split",
            "in_dim": "$d_model",
            "out_dim": "$d_model",
            "intra_chunk_ar": False,
            "source_chunk": source_chunk,
        },
    )


def _repeat(node_id: str, times: int = 1) -> NodeDef:
    return NodeDef(
        id=node_id,
        type="Repeat",
        params={"subgraph": "block", "times": times, "share_weights": False},
    )


def _head(norm_id: str = "rmsnorm_1", head_id: str = "linear_1") -> list[NodeDef]:
    return [
        NodeDef(id=norm_id, type="RMSNorm", params={"dim": "$d_model", "eps": 1e-6}),
        NodeDef(
            id=head_id,
            type="Linear",
            params={"in_dim": "$d_model", "out_dim": "$vocab_size", "bias": False},
        ),
    ]


def _photon_equivalent(
    *,
    d_model: int = 512,
    vocab_size: int = 8192,
    n_heads: int = 8,
    n_kv_heads: int = 2,
    repeat3: int = 4,
    chunk_size: int = 4,
    source_chunk: str = "chunk_2",
) -> ArchBlueprint:
    """The attached PHOTON export, rebuilt as a structural blueprint.

    Topology matches the attached ``model.py`` exactly::

        embed -> repeat_1 -> chunk_1 -> repeat_2 -> chunk_2 -> repeat_3(×4)
              -> unchunk_1 -> add_1(repeat_2) -> repeat_4 -> unchunk_2
              -> add_2(repeat_1) -> repeat_5 -> norm -> head

    Both ``Unchunk`` nodes deliberately carry ``source_chunk='chunk_2'`` (the buggy
    hand-written bookkeeping): a correct compiler must ignore it and bind
    ``unchunk_1 -> chunk_2`` (inner) and ``unchunk_2 -> chunk_1`` (outer).
    """
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _repeat("repeat_1"),
        _chunk("chunk_1", chunk_size),
        _repeat("repeat_2"),
        _chunk("chunk_2", chunk_size),
        _repeat("repeat_3", repeat3),
        _unchunk("unchunk_1", chunk_size, source_chunk),
        NodeDef(id="add_1", type="Add", params={"mode": "add"}),
        _repeat("repeat_4"),
        _unchunk("unchunk_2", chunk_size, source_chunk),
        NodeDef(id="add_2", type="Add", params={"mode": "add"}),
        _repeat("repeat_5"),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "repeat_1:x"}),
        EdgeDef(id="e3", **{"from": "repeat_1:out", "to": "chunk_1:x"}),
        EdgeDef(id="e4", **{"from": "chunk_1:out", "to": "repeat_2:x"}),
        EdgeDef(id="e5", **{"from": "repeat_2:out", "to": "chunk_2:x"}),
        EdgeDef(id="e6", **{"from": "chunk_2:out", "to": "repeat_3:x"}),
        EdgeDef(id="e7", **{"from": "repeat_3:out", "to": "unchunk_1:x"}),
        EdgeDef(id="e8", **{"from": "repeat_2:out", "to": "add_1:a"}),
        EdgeDef(id="e9", **{"from": "unchunk_1:out", "to": "add_1:b"}),
        EdgeDef(id="e10", **{"from": "add_1:out", "to": "repeat_4:x"}),
        EdgeDef(id="e11", **{"from": "repeat_4:out", "to": "unchunk_2:x"}),
        EdgeDef(id="e12", **{"from": "repeat_1:out", "to": "add_2:a"}),
        EdgeDef(id="e13", **{"from": "unchunk_2:out", "to": "add_2:b"}),
        EdgeDef(id="e14", **{"from": "add_2:out", "to": "repeat_5:x"}),
        EdgeDef(id="e15", **{"from": "repeat_5:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e16", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e17", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="PHOTON attached-equivalent"),
        global_config=_config(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab_size,
            n_layers=8,
            max_seq_len=4096,
        ),
        subgraphs={"block": _llama_block()},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _three_level(chunk_size: int = 2) -> ArchBlueprint:
    """``chunk1 -> chunk2 -> chunk3 -> unchunk3 -> unchunk2 -> unchunk1`` (2×2×2)."""
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _chunk("chunk_1", chunk_size),
        _repeat("repeat_1"),
        _chunk("chunk_2", chunk_size),
        _repeat("repeat_2"),
        _chunk("chunk_3", chunk_size),
        _repeat("repeat_3"),
        _unchunk("unchunk_3", chunk_size),
        NodeDef(id="add_3", type="Add", params={"mode": "add"}),
        _unchunk("unchunk_2", chunk_size),
        NodeDef(id="add_2", type="Add", params={"mode": "add"}),
        _unchunk("unchunk_1", chunk_size),
        NodeDef(id="add_1", type="Add", params={"mode": "add"}),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "chunk_1:x"}),
        EdgeDef(id="e3", **{"from": "chunk_1:out", "to": "repeat_1:x"}),
        EdgeDef(id="e4", **{"from": "repeat_1:out", "to": "chunk_2:x"}),
        EdgeDef(id="e5", **{"from": "chunk_2:out", "to": "repeat_2:x"}),
        EdgeDef(id="e6", **{"from": "repeat_2:out", "to": "chunk_3:x"}),
        EdgeDef(id="e7", **{"from": "chunk_3:out", "to": "repeat_3:x"}),
        EdgeDef(id="e8", **{"from": "repeat_3:out", "to": "unchunk_3:x"}),
        EdgeDef(id="e9", **{"from": "repeat_2:out", "to": "add_3:a"}),
        EdgeDef(id="e10", **{"from": "unchunk_3:out", "to": "add_3:b"}),
        EdgeDef(id="e11", **{"from": "add_3:out", "to": "unchunk_2:x"}),
        EdgeDef(id="e12", **{"from": "repeat_1:out", "to": "add_2:a"}),
        EdgeDef(id="e13", **{"from": "unchunk_2:out", "to": "add_2:b"}),
        EdgeDef(id="e14", **{"from": "add_2:out", "to": "unchunk_1:x"}),
        EdgeDef(id="e15", **{"from": "embed:out", "to": "add_1:a"}),
        EdgeDef(id="e16", **{"from": "unchunk_1:out", "to": "add_1:b"}),
        EdgeDef(id="e17", **{"from": "add_1:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e18", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e19", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="three-level nesting"),
        global_config=_config(),
        subgraphs={"block": _llama_block()},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _branches() -> ArchBlueprint:
    """Two independent Chunk/Unchunk branches that must not share an orig_len."""
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _chunk("chunk_a", 2),
        _repeat("repeat_a"),
        _unchunk("unchunk_a", 2),
        _chunk("chunk_b", 4),
        _repeat("repeat_b"),
        _unchunk("unchunk_b", 4),
        NodeDef(id="add", type="Add", params={"mode": "add"}),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "chunk_a:x"}),
        EdgeDef(id="e3", **{"from": "chunk_a:out", "to": "repeat_a:x"}),
        EdgeDef(id="e4", **{"from": "repeat_a:out", "to": "unchunk_a:x"}),
        EdgeDef(id="e5", **{"from": "embed:out", "to": "chunk_b:x"}),
        EdgeDef(id="e6", **{"from": "chunk_b:out", "to": "repeat_b:x"}),
        EdgeDef(id="e7", **{"from": "repeat_b:out", "to": "unchunk_b:x"}),
        EdgeDef(id="e8", **{"from": "unchunk_a:out", "to": "add:a"}),
        EdgeDef(id="e9", **{"from": "unchunk_b:out", "to": "add:b"}),
        EdgeDef(id="e10", **{"from": "add:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e11", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e12", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="parallel branches"),
        global_config=_config(),
        subgraphs={"block": _llama_block()},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _fanout() -> ArchBlueprint:
    """One Chunk feeding two parallel Unchunks: both must read chunk_1."""
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _chunk("chunk_1", 4),
        _repeat("repeat_1"),
        _unchunk("unchunk_a", 4),
        _unchunk("unchunk_b", 4),
        NodeDef(id="add", type="Add", params={"mode": "add"}),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "chunk_1:x"}),
        EdgeDef(id="e3", **{"from": "chunk_1:out", "to": "repeat_1:x"}),
        EdgeDef(id="e4", **{"from": "repeat_1:out", "to": "unchunk_a:x"}),
        EdgeDef(id="e5", **{"from": "repeat_1:out", "to": "unchunk_b:x"}),
        EdgeDef(id="e6", **{"from": "unchunk_a:out", "to": "add:a"}),
        EdgeDef(id="e7", **{"from": "unchunk_b:out", "to": "add:b"}),
        EdgeDef(id="e8", **{"from": "add:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e9", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e10", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="one chunk, two unchunks"),
        global_config=_config(),
        subgraphs={"block": _llama_block()},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _compile(blueprint: ArchBlueprint):
    resolved = resolve_blueprint(blueprint, proxy=False)
    dag = analyze_dag(resolved.blueprint)
    dag_errors = [d.message for d in dag.diagnostics if d.level == "error"]
    assert dag_errors == []
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    errors = [d.message for d in inferred.diagnostics if d.level == "error"]
    assert errors == []
    return generate_pytorch(resolved.blueprint, dag), inferred


def _load_module(model_py: str, tmp_path: Path, tag: str):
    path = tmp_path / f"{tag}.py"
    path.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"binding_{tag}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BINDING_RE = re.compile(r"v_(\w+)_out = self\.\1\([^,]+, orig_len=_orig_len_(\w+)\)")


def _bindings(model_py: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _BINDING_RE.finditer(model_py)}


def _run_forward(module, lengths, *, tags=("unchunk_1", "unchunk_2"), vocab=64):
    """Small in-process forward check used by the structural tests."""
    model = module.WeaselLMModel()
    model.eval()
    for length in lengths:
        ids = torch.randint(0, vocab, (2, length))
        with torch.no_grad():
            logits = model(ids)
        assert tuple(logits.shape) == (2, length, vocab)
    return model


# ---------------------------------------------------------------------------
# 1. Attached export: exact param count + structural LIFO binding
# ---------------------------------------------------------------------------

def test_attached_equivalent_rebuilds_exact_param_count_and_binding(tmp_path: Path) -> None:
    art, _ = _compile(_photon_equivalent())
    bindings = _bindings(art.model_py)
    # The hand-typed source_chunk says "chunk_2" for both, but the DAG says inner/outer.
    assert bindings == {"unchunk_1": "chunk_2", "unchunk_2": "chunk_1"}

    # The exported class itself is unchanged; only the emitted orig_len variables differ.
    model = _load_module(art.model_py, tmp_path, "attached").WeaselLMModel()
    assert sum(p.numel() for p in set(model.parameters())) == ATTACHED_PARAM_COUNT


def test_attached_equivalent_all_lengths_clean_subprocess(tmp_path: Path) -> None:
    """The exact 13 lengths from the bug report, in a fresh Python process."""
    art, _ = _compile(_photon_equivalent(d_model=32, vocab_size=64, n_heads=4, n_kv_heads=1))
    model_path = tmp_path / "model.py"
    model_path.write_text(art.model_py, encoding="utf-8")
    script_path = tmp_path / "run_contract.py"
    script_path.write_text(
        """
import importlib.util
import json
import math
import sys

import torch

torch.set_num_threads(1)
model_path = sys.argv[1]
spec = importlib.util.spec_from_file_location("exported_model", model_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

LENGTHS = [1, 2, 3, 5, 7, 16, 17, 31, 64, 65, 127, 257, 513]
VOCAB = 64
torch.manual_seed(0)
model = module.WeaselLMModel()

seen = []
for name, sub in model.named_modules():
    if type(sub).__name__ == "Unchunk":
        def hook(_mod, _inp, out, _name=name):
            seen.append((_name, int(out.shape[1])))
        sub.register_forward_hook(hook)

report = {"lengths": {}, "params": sum(p.numel() for p in set(model.parameters()))}
for length in LENGTHS:
    ids = torch.randint(0, VOCAB, (2, length))
    labels = torch.randint(0, VOCAB, (2, length))
    logits, loss, parts = model(ids, labels=labels)
    assert tuple(logits.shape) == (2, length, VOCAB), (length, logits.shape)
    assert torch.isfinite(loss), (length, float(loss))
    loss.backward()
    bad = [
        name for name, p in model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert bad == [], (length, bad)
    assert any(p.grad is not None for p in model.parameters())
    # Inner Unchunk restores chunk_2's input length (ceil(L/4)); outer restores L.
    expected = [("unchunk_1", math.ceil(length / 4)), ("unchunk_2", length)]
    assert seen == expected, (length, seen, expected)
    seen.clear()
    model.zero_grad(set_to_none=True)
    report["lengths"][str(length)] = float(loss.detach())

# Future-token leakage: perturbing the last token may not change earlier logits.
model.eval()
leakage = {}
for length in (17, 65):
    torch.manual_seed(1234)
    x = torch.randint(0, VOCAB, (1, length))
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % VOCAB
    with torch.no_grad():
        a = model(x)
        b = model(x2)
    leakage[str(length)] = float((a[:, :-1] - b[:, :-1]).abs().max())

# Prefix consistency: a shorter prefix matches the longer run's prefix.
prefix_error = {}
for length in (17, 65):
    prefix = length // 2
    torch.manual_seed(99)
    x = torch.randint(0, VOCAB, (1, length))
    with torch.no_grad():
        full = model(x)
        short = model(x[:, :prefix])
    prefix_error[str(length)] = float((full[:, :prefix] - short).abs().max())

report["leakage"] = leakage
report["prefix_error"] = prefix_error
print("RESULT:" + json.dumps(report))
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script_path), str(model_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    result_line = next(
        line for line in proc.stdout.splitlines() if line.startswith("RESULT:")
    )
    result = json.loads(result_line[len("RESULT:") :])
    assert sorted(result["lengths"], key=int) == [str(n) for n in LENGTHS]
    assert all(math.isfinite(v) for v in result["lengths"].values())
    assert all(v == 0.0 for v in result["leakage"].values()), result["leakage"]
    assert max(result["prefix_error"].values()) <= 2e-6, result["prefix_error"]
    assert result["params"] == 106_912  # compact rebuilt equivalent


# ---------------------------------------------------------------------------
# 2. Nesting and branching structure
# ---------------------------------------------------------------------------

def test_two_level_nesting_binds_inner_and_outer_chunks() -> None:
    art, _ = _compile(_photon_equivalent(d_model=32, vocab_size=64, n_heads=4, n_kv_heads=1))
    assert _bindings(art.model_py) == {"unchunk_1": "chunk_2", "unchunk_2": "chunk_1"}


def test_three_level_2x2x2_nesting_is_lifo(tmp_path: Path) -> None:
    art, _ = _compile(_three_level(chunk_size=2))
    assert _bindings(art.model_py) == {
        "unchunk_3": "chunk_3",
        "unchunk_2": "chunk_2",
        "unchunk_1": "chunk_1",
    }
    module = _load_module(art.model_py, tmp_path, "three_level")
    _run_forward(module, [3, 5, 17, 65], vocab=64)


def test_parallel_branches_do_not_interfere(tmp_path: Path) -> None:
    art, _ = _compile(_branches())
    assert _bindings(art.model_py) == {
        "unchunk_a": "chunk_a",
        "unchunk_b": "chunk_b",
    }
    module = _load_module(art.model_py, tmp_path, "branches")
    _run_forward(module, [5, 17, 65], vocab=64)


def test_one_chunk_can_feed_two_parallel_unchunks(tmp_path: Path) -> None:
    art, _ = _compile(_fanout())
    assert _bindings(art.model_py) == {"unchunk_a": "chunk_1", "unchunk_b": "chunk_1"}
    module = _load_module(art.model_py, tmp_path, "fanout")
    _run_forward(module, [17], vocab=64)


# ---------------------------------------------------------------------------
# 3. Unmatched Chunk/Unchunk and mixed domains are compile errors
# ---------------------------------------------------------------------------

def _chunk_only() -> ArchBlueprint:
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _chunk("chunk_1"),
        _repeat("repeat_1"),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "chunk_1:x"}),
        EdgeDef(id="e3", **{"from": "chunk_1:out", "to": "repeat_1:x"}),
        EdgeDef(id="e4", **{"from": "repeat_1:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e5", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e6", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="chunk without unchunk"),
        global_config=_config(),
        subgraphs={"block": _llama_block()},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _unchunk_only() -> ArchBlueprint:
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _unchunk("unchunk_1"),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "unchunk_1:x"}),
        EdgeDef(id="e3", **{"from": "unchunk_1:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e4", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e5", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="unchunk without chunk"),
        global_config=_config(),
        subgraphs={},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _mixed_domain_add() -> ArchBlueprint:
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _chunk("chunk_1"),
        _repeat("repeat_1"),
        NodeDef(id="add", type="Add", params={"mode": "add"}),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "chunk_1:x"}),
        EdgeDef(id="e3", **{"from": "chunk_1:out", "to": "repeat_1:x"}),
        EdgeDef(id="e4", **{"from": "embed:out", "to": "add:a"}),
        EdgeDef(id="e5", **{"from": "repeat_1:out", "to": "add:b"}),
        EdgeDef(id="e6", **{"from": "add:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e7", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e8", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="mixed nesting domains"),
        global_config=_config(),
        subgraphs={"block": _llama_block()},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def test_chunk_without_unchunk_is_a_compile_error() -> None:
    resolved = resolve_blueprint(_chunk_only(), proxy=False)
    dag = analyze_dag(resolved.blueprint)
    with pytest.raises(ValueError, match="no matching Unchunk"):
        generate_pytorch(resolved.blueprint, dag)
    with pytest.raises(ValueError, match="chunk_1"):
        generate_pytorch(resolved.blueprint, dag)


def test_unchunk_without_chunk_is_a_compile_error() -> None:
    resolved = resolve_blueprint(_unchunk_only(), proxy=False)
    dag = analyze_dag(resolved.blueprint)
    with pytest.raises(ValueError, match="no matching upstream Chunk"):
        generate_pytorch(resolved.blueprint, dag)
    with pytest.raises(ValueError, match="unchunk_1"):
        generate_pytorch(resolved.blueprint, dag)


def test_node_mixing_chunk_nesting_domains_is_a_compile_error() -> None:
    resolved = resolve_blueprint(_mixed_domain_add(), proxy=False)
    dag = analyze_dag(resolved.blueprint)
    with pytest.raises(ValueError, match="different Chunk nesting levels"):
        generate_pytorch(resolved.blueprint, dag)


# ---------------------------------------------------------------------------
# 4. Add: mismatched operands are an error, [D] bias broadcast is explicit
# ---------------------------------------------------------------------------

def _add_blueprint(kind: str) -> ArchBlueprint:
    """``embed -> Add`` with either a chunked operand or a 1-D bias operand."""
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        NodeDef(id="add", type="Add", params={"mode": "add"}),
        *_head(),
    ]
    edges: list[EdgeDef] = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "add:a"}),
    ]
    if kind == "chunk":
        nodes.append(_chunk("chunk_1"))
        edges += [
            EdgeDef(id="e10", **{"from": "embed:out", "to": "chunk_1:x"}),
            EdgeDef(id="e11", **{"from": "chunk_1:out", "to": "add:b"}),
        ]
    else:
        nodes.append(
            NodeDef(id="bias", type="LearnableParam", params={"shape": [32], "init": "ones"})
        )
        edges.append(EdgeDef(id="e12", **{"from": "bias:out", "to": "add:b"}))
    edges += [
        EdgeDef(id="e4", **{"from": "add:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e5", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e6", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="add shapes"),
        global_config=_config(),
        subgraphs={},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def test_add_mismatched_shapes_is_a_diagnostic_error() -> None:
    resolved = resolve_blueprint(_add_blueprint("chunk"), proxy=False)
    dag = analyze_dag(resolved.blueprint)
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    errors = [d.message for d in inferred.diagnostics if d.level == "error"]
    assert any("Add shape mismatch" in message for message in errors), errors
    assert any("requires equal shapes" in message for message in errors), errors


def test_add_explicit_bias_broadcast_is_valid_and_still_guarded(tmp_path: Path) -> None:
    resolved = resolve_blueprint(_add_blueprint("bias"), proxy=False)
    dag = analyze_dag(resolved.blueprint)
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    assert [d.message for d in inferred.diagnostics if d.level == "error"] == []
    art = generate_pytorch(resolved.blueprint, dag)
    module = _load_module(art.model_py, tmp_path, "bias_broadcast")
    model = module.WeaselLMModel()
    model.eval()
    with torch.no_grad():
        logits = model(torch.randint(0, 64, (2, 7)))
    assert tuple(logits.shape) == (2, 7, 64)

    # Runtime guard: the only accepted broadcast is [B, T, D] + [D].
    add = module.AddComb()
    assert tuple(add(torch.zeros(2, 5, 32), torch.zeros(32)).shape) == (2, 5, 32)
    with pytest.raises(RuntimeError, match="Add operand shapes differ"):
        add(torch.zeros(2, 5, 32), torch.zeros(2, 4, 32))


def test_add_mismatch_cannot_be_hidden_by_a_broadcastable_difference() -> None:
    # [B, S, D] + [D] is the one explicit broadcast; [B, S, D] + [B, S/4, D] is not.
    resolved = resolve_blueprint(_add_blueprint("chunk"), proxy=False)
    dag = analyze_dag(resolved.blueprint)
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    assert any(
        d.level == "error" and "Add shape mismatch" in d.message
        for d in inferred.diagnostics
    )


# ---------------------------------------------------------------------------
# 5. Attention enum-like options codegen cannot implement
# ---------------------------------------------------------------------------

def _attention_blueprint(param: str, value: str) -> ArchBlueprint:
    block = _llama_block()
    for node in block.nodes:
        if node.type == "Attention":
            node.params[param] = value
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _repeat("repeat_1"),
        *_head(),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "repeat_1:x"}),
        EdgeDef(id="e3", **{"from": "repeat_1:out", "to": "rmsnorm_1:x"}),
        EdgeDef(id="e4", **{"from": "rmsnorm_1:out", "to": "linear_1:x"}),
        EdgeDef(id="e5", **{"from": "linear_1:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name=f"attention {param}"),
        global_config=_config(),
        subgraphs={"block": block},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


@pytest.mark.parametrize(
    ("param", "value", "needle"),
    [
        ("mask_type", "softmax", "mask_type='softmax'"),
        ("attn_mode", "bidirectional", "attn_mode='bidirectional'"),
        ("rope_mode", "yarn", "rope_mode='yarn'"),
    ],
)
def test_attention_rejects_unimplemented_enum_values(param: str, value: str, needle: str) -> None:
    resolved = resolve_blueprint(_attention_blueprint(param, value), proxy=False)
    dag = analyze_dag(resolved.blueprint)
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    errors = [d.message for d in inferred.diagnostics if d.level == "error"]
    assert any(needle in message for message in errors), errors
    assert any("supported values" in message for message in errors), errors


def test_legacy_linear_attn_mask_is_migrated_with_a_visible_message() -> None:
    """The legacy mask alias is migrated, never reinterpreted silently."""
    from weasellm.compiler.migration import migrate_legacy_blueprint

    blueprint = _attention_blueprint("mask_type", "linear_attn")
    migrated, diagnostics = migrate_legacy_blueprint(blueprint)
    attention = next(n for n in migrated.subgraphs["block"].nodes if n.type == "Attention")
    assert attention.params["mechanism"] == "linear"
    assert attention.params["mask_type"] == "causal"
    # The caller's blueprint is untouched: the migration happens on a copy.
    raw_attention = next(n for n in blueprint.subgraphs["block"].nodes if n.type == "Attention")
    assert raw_attention.params["mask_type"] == "linear_attn"
    assert any(
        d.level == "warn" and "linear_attn" in d.message and "migrated" in d.message
        for d in diagnostics
    ), [d.message for d in diagnostics]
    assert any("mechanism='linear'" in d.message for d in diagnostics)

    dag = analyze_dag(migrated)
    resolved = resolve_blueprint(migrated, proxy=False).blueprint
    inferred = infer_shapes_and_ledger(resolved, analyze_dag(resolved))
    assert [d.message for d in inferred.diagnostics if d.level == "error"] == []
    # The raw alias still reaches codegen as an error when it bypasses the loader.
    with pytest.raises(ValueError, match="mask_type='linear_attn'"):
        generate_pytorch(blueprint, dag)


def test_attention_accepts_only_implemented_enum_values() -> None:
    spec = NODE_REGISTRY["Attention"]
    assert spec.validate_config is not None
    for param, value in (
        ("mask_type", "causal"),
        ("mask_type", "sliding_window"),
        ("attn_mode", "self"),
        ("attn_mode", "cross"),
        ("rope_mode", "self"),
        ("rope_mode", "none"),
    ):
        params = {"dim": 32, "n_heads": 4, "n_kv_heads": 1, param: value}
        assert spec.validate_config("attn", params, None) == [], (param, value)


def test_sdpa_core_rejects_unimplemented_mask_and_rope_modes() -> None:
    spec = NODE_REGISTRY["SDPA_Core"]
    assert spec.validate_config is not None
    for params, needle in (
        ({"mask_type": "linear_attn", "dim": 16, "n_heads": 2}, "mask_type='linear_attn'"),
        ({"mask_type": "causal", "rope_mode": "yarn", "dim": 16, "n_heads": 2}, "rope_mode='yarn'"),
    ):
        diags = spec.validate_config("sdpa", params, None)
        assert any(d["level"] == "error" and needle in d["message"] for d in diags), diags
    assert spec.validate_config("sdpa", {"mask_type": "causal", "dim": 16, "n_heads": 2}, None) == []


# ---------------------------------------------------------------------------
# 6. Wind Tunnel uses the same codegen; no duplicated length bookkeeping
# ---------------------------------------------------------------------------

def test_wind_tunnel_proxy_photon_runs_at_17_and_65(tmp_path: Path) -> None:
    blueprint = build_photon_preset()
    blueprint.global_config.proxy_scale = ProxyScaleConfig(
        vocab_size=64,
        d_model=32,
        n_heads=4,
        n_kv_heads=1,
        layer_ratio=0.25,
    )
    proxy_bp = build_proxy_blueprint(blueprint)
    resolved = resolve_blueprint(proxy_bp, proxy=False)
    dag = analyze_dag(resolved.blueprint)
    assert [d.message for d in dag.diagnostics if d.level == "error"] == []
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    assert [d.message for d in inferred.diagnostics if d.level == "error"] == []
    art = generate_pytorch(resolved.blueprint, dag)
    assert _bindings(art.model_py) == {"unchunk2": "chunk2", "unchunk1": "chunk1"}

    model_path = tmp_path / "model_proxy.py"
    model_path.write_text(art.model_py, encoding="utf-8")
    script_path = tmp_path / "run_proxy.py"
    script_path.write_text(
        """
import importlib.util
import sys

import torch

torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location("proxy", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.manual_seed(0)
model = module.WeaselLMModel()
model.eval()
for length in (17, 65):
    ids = torch.randint(0, module.SEMANTICS["vocab_size"], (1, length))
    with torch.no_grad():
        logits = model(ids)
    assert tuple(logits.shape) == (1, length, module.SEMANTICS["vocab_size"])
    assert torch.isfinite(logits).all()
print("PROXY_OK")
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script_path), str(model_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"proxy failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PROXY_OK" in proc.stdout


def test_bench_and_proxy_have_no_duplicated_orig_len_bookkeeping() -> None:
    root = Path(__file__).resolve().parents[1]
    bench = (root / "weasellm" / "templates" / "bench.py.tmpl").read_text(encoding="utf-8")
    proxy = (root / "weasellm" / "compiler" / "proxy_scale.py").read_text(encoding="utf-8")
    assert "_orig_len" not in bench
    assert "_orig_len" not in proxy
