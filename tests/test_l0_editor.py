"""Acceptance tests for WeaselLM L0 Macro Architecture Graph Editor V1."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from weasellm.main import export_blueprint
from weasellm.presets import build_llama_preset
from weasellm.ui.state import AppState


def _load_exported_model(model_py: Path):
    spec = importlib.util.spec_from_file_location("weasellm_l0_test_model", model_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.WeaselLMModel()


def test_l0_build_transformer_with_chunk_skip_save_export_and_train(tmp_path: Path) -> None:
    state = AppState()
    state.new_blank()
    assert state.l0_edit_mode is True
    assert state.active_graph == "root"
    assert len(state.blueprint.graph.nodes) == 0

    # Small dimensions for fast CPU forward/backward
    gc = state.blueprint.global_config
    gc.vocab_size = 64
    gc.d_model = 32
    gc.n_layers = 2
    gc.n_heads = 4
    gc.n_kv_heads = 2
    gc.max_seq_len = 32

    # Reuse standard transformer block subgraph
    llama_bp = build_llama_preset()
    state.blueprint.subgraphs["llama_block"] = llama_bp.subgraphs["llama_block"].model_copy(deep=True)

    # 1. Add macro nodes on L0 root graph + test delete_nodes + undo/redo
    emb_id = state.add_node("TokenEmbedding", (100.0, 120.0))
    dummy_id = state.add_node("RMSNorm", (220.0, 260.0))
    assert state.delete_nodes([dummy_id]) == 1
    assert dummy_id not in {n.id for n in state.blueprint.graph.nodes}

    assert state.undo() is True
    assert dummy_id in {n.id for n in state.blueprint.graph.nodes}
    assert state.redo() is True
    assert dummy_id not in {n.id for n in state.blueprint.graph.nodes}

    # 2. Build macro topology:
    #    embed -> chunk -> repeat -> unchunk -> add(embed, unchunk) -> norm -> lm_head
    chunk_id = state.add_node("Chunk", (240.0, 120.0))
    rep_id = state.add_node("Repeat", (380.0, 120.0))
    unchunk_id = state.add_node("Unchunk", (520.0, 120.0))
    add_id = state.add_node("Add", (660.0, 120.0))
    norm_id = state.add_node("RMSNorm", (800.0, 120.0))
    head_id = state.add_node("Linear", (940.0, 120.0))

    # Configure Repeat and LM Head params
    node_map = {n.id: n for n in state.blueprint.graph.nodes}
    node_map[chunk_id].params["chunk_size"] = 2
    node_map[unchunk_id].params["chunk_size"] = 2
    node_map[rep_id].params["subgraph"] = "llama_block"
    node_map[rep_id].params["times"] = 2
    node_map[head_id].params["in_dim"] = "$d_model"
    node_map[head_id].params["out_dim"] = "$vocab_size"
    node_map[head_id].params["bias"] = False

    # Wire edges including root input/output and lateral skip from embed:out -> add:a
    state.add_edge("in:ids", f"{emb_id}:ids")
    state.add_edge(f"{emb_id}:out", f"{chunk_id}:x")
    state.add_edge(f"{chunk_id}:out", f"{rep_id}:x")
    state.add_edge(f"{rep_id}:out", f"{unchunk_id}:x")
    state.add_edge(f"{emb_id}:out", f"{add_id}:a")
    state.add_edge(f"{unchunk_id}:out", f"{add_id}:b")
    state.add_edge(f"{add_id}:out", f"{norm_id}:x")
    state.add_edge(f"{norm_id}:out", f"{head_id}:x")
    state.add_edge(f"{head_id}:out", "out:logits")

    assert state.inf_full is not None
    assert not any(d.level == "error" for d in state.inf_full.diagnostics)

    # 3. Save & reload .loom
    loom_path = tmp_path / "custom_l0.loom"
    state.save_loom(loom_path)
    reloaded = AppState()
    reloaded.load_loom(loom_path)
    assert reloaded.inf_full is not None
    assert len(reloaded.blueprint.graph.nodes) == 7
    assert reloaded.inf_full.ledger.total_params == state.inf_full.ledger.total_params

    # 4. Export PyTorch, run forward + backward, verify exact param count
    export_dir = tmp_path / "export"
    export_blueprint(reloaded.blueprint, export_dir)
    model = _load_exported_model(export_dir / "full_model" / "model.py")

    actual_params = sum(p.numel() for p in set(model.parameters()))
    assert reloaded.inf_full.ledger.total_params == actual_params

    x = torch.randint(0, gc.vocab_size, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, gc.vocab_size)
    loss = logits.float().mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_sugiyama_auto_layout_zero_overlap_on_all_alpha_presets() -> None:
    alpha_presets = ("llama", "looped", "selectively_tied", "photon_mod_loop")
    for preset_name in alpha_presets:
        state = AppState()
        state.load_preset(preset_name)
        state.active_graph = "root"
        assert state.inf_full is not None
        assert state.dag_full is not None
        params_before = state.inf_full.ledger.total_params
        dag_before = list(state.dag_full.root_order)

        for orientation in ("horizontal", "vertical"):
            state.auto_layout_active_graph(orientation=orientation)
            state.recompute()
            assert state.inf_full is not None
            assert state.dag_full is not None
            assert state.inf_full.ledger.total_params == params_before
            assert list(state.dag_full.root_order) == dag_before

            nodes = state.blueprint.graph.nodes
            for i in range(len(nodes)):
                x1, y1 = nodes[i].position
                for j in range(i + 1, len(nodes)):
                    x2, y2 = nodes[j].position
                    dx = abs(x1 - x2)
                    dy = abs(y1 - y2)
                    assert not (dx < 200.0 and dy < 120.0), (
                        f"Overlap in {preset_name} ({orientation}): "
                        f"{nodes[i].id}@{nodes[i].position} vs {nodes[j].id}@{nodes[j].position}"
                    )

