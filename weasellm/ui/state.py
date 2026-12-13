"""Application state and subprocess runner for WeaselLM UI (never imports torch)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from weasellm.compiler.dag import CompiledDAG, analyze_dag
from weasellm.compiler.proxy_scale import BaselineSpec, build_proxy_blueprint, solve_analytical_baseline
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import InferenceResult, infer_shapes_and_ledger
from weasellm.formatting import format_params
from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_mod_loop_preset,
    build_photon_preset,
    build_selectively_tied_preset,
    build_yoco_preset,
)
from weasellm.registry.nodes import NODE_REGISTRY
from weasellm.schema import ArchBlueprint, EdgeDef, NodeDef, NodeType
from weasellm.ui.history import UndoRedoStack
from weasellm.ui.viewport import Viewport


class AppState:
    def __init__(self) -> None:
        self.blueprint: ArchBlueprint = build_llama_preset()
        self.active_graph: str = "diagram"
        self.nav_stack: list[tuple[str, str]] = [("L0", "模型总览")]
        self.plain_mode: bool = True
        self.expand_loops: bool = False
        self.l0_edit_mode: bool = False
        self.lang: str = "zh"
        self.show_tutorial: bool = False
        self.tutorial_step: int = 0
        self.selected_layer: int = 1
        #: Selected drawlist box (L0 overview layer / expanded Repeat / L2 card).
        #: The first click selects and paints a #FFD166 highlight; only a second
        #: click on the same box dives in (see weasellm.ui.diagram).
        self.diagram_selected: str | None = None
        self.baseline_params: int = 208_978_944
        self.baseline_kv_gb: float = 2.00
        self.bridges: list[tuple[int, int]] = []
        self.history = UndoRedoStack()
        self.dag_full: CompiledDAG | None = None
        self.inf_full: InferenceResult | None = None
        self.inf_proxy: InferenceResult | None = None
        self.baseline: BaselineSpec | None = None
        self.last_log: str = "Ready."
        self.bench_proc: subprocess.Popen[str] | None = None
        self.bench_log_path: Path | None = None
        self.bench_start_time: float = 0.0
        self.bench_total_steps: int = 16
        self.bench_eta_text: str = ""
        self.wt_synthetic: bool = True
        self.wt_dataset: str = "roneneldan/TinyStories"
        self.wt_dataset_file: str = ""
        self.wt_tokenizer: str = ""
        self.wt_max_tokens: int = 4096
        self.wt_seq_len: int = 128
        self.wt_seeds: str = "42,43"
        self.last_dry_run_ok: bool = False
        self.project_path: Path | None = None
        self.dirty: bool = False
        # --- Viewport state (graph space is never mutated by these) ---
        # screen = (graph_pos + pan) * graph_zoom, see weasellm.ui.viewport
        self.graph_zoom: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        #: Legacy flag (Maya-style wheel: the wheel always zooms over the canvas now).
        #: Kept so older sessions and callers that read it keep loading unchanged.
        self.wheel_zoom_mode: bool = False
        #: Measured MoD activation rate from a wind-tunnel run (None = never measured).
        self.mod_actual_rate: float | None = None
        self.proxy_steps: list[float] = []
        self.proxy_losses: list[float] = []
        self.base_steps: list[float] = []
        self.base_losses: list[float] = []
        self.recompute()

    # ------------------------------------------------------------------
    # Viewport (graph <-> viewport space); never touches blueprint positions.
    # ------------------------------------------------------------------
    def viewport(self) -> Viewport:
        return Viewport(self.graph_zoom, self.pan_x, self.pan_y)

    def set_viewport(self, viewport: Viewport) -> None:
        self.graph_zoom = viewport.zoom
        self.pan_x = viewport.pan_x
        self.pan_y = viewport.pan_y

    def reset_view(self) -> None:
        """Reset both zoom and pan back to the 1:1 overview."""
        self.graph_zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def reset_pan(self) -> None:
        self.pan_x = 0.0
        self.pan_y = 0.0

    def zoom_at(self, factor: float, anchor: tuple[float, float]) -> None:
        self.set_viewport(self.viewport().zoom_by(factor, anchor))

    def pan_by(self, dx: float, dy: float) -> None:
        self.set_viewport(self.viewport().panned_by(dx, dy))

    def load_preset(self, name: str) -> None:
        presets = {
            "llama": build_llama_preset,
            "looped": build_looped_preset,
            "moe": build_moe_preset,
            "photon": build_photon_preset,
            "photon_mod_loop": build_photon_mod_loop_preset,
            "selectively_tied": build_selectively_tied_preset,
            "yoco": build_yoco_preset,
        }
        if name in presets:
            self.history.push(self.blueprint)
            self.blueprint = presets[name]()
            self.active_graph = "diagram"
            self.nav_stack = [("L0", "模型总览")]
            self.diagram_selected = None
            self.reset_view()
            self.recompute()
            self.last_log = f"Loaded preset: {name}"

    def dive_into(self, level_type: str, target_id: str) -> None:
        self.diagram_selected = None
        self.nav_stack.append((level_type, target_id))
        if level_type == "L1":
            self.active_graph = target_id
        elif level_type == "L2":
            self.active_graph = f"L2:{target_id}"
        elif level_type == "L3":
            self.ensure_l3_graph(target_id)
            self.active_graph = f"L3:{target_id}"
            self.recompute()
        self.last_log = f"Dived into {level_type}:{target_id}"

    def ensure_l3_graph(self, module_id: str) -> None:
        from weasellm.schema import SubgraphDef

        if module_id in self.blueprint.l3_graphs:
            return

        # Detect module type from current L1 subgraph
        mod_type = "Attention"
        sg_id = self.nav_stack[-2][1] if len(self.nav_stack) >= 2 else "llama_block"
        sg = self.blueprint.subgraphs.get(sg_id)
        if sg is not None:
            found = next((n for n in sg.nodes if n.id == module_id), None)
            if found is not None:
                mod_type = found.type

        if mod_type == "SwiGLU" or module_id == "ffn":
            self.blueprint.l3_graphs[module_id] = SubgraphDef(
                inputs=["x"],
                outputs=["out"],
                nodes=[
                    NodeDef(id="gate_proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False}, position=(115.0, 40.0)),
                    NodeDef(id="silu", type="Activation", params={"fn": "silu"}, position=(285.0, 40.0)),
                    NodeDef(id="up_proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False}, position=(115.0, 220.0)),
                    NodeDef(id="mul", type="MathOp", params={"op": "mul"}, position=(285.0, 220.0)),
                    NodeDef(
                        id="wrangle_1",
                        type="TensorWrangle",
                        params={
                            "label": "自定义张量算子 (Wrangle)",
                            "inputs": ["x"],
                            "outputs": ["out"],
                            "init_code": "self.lam = nn.Parameter(torch.tensor(1.0))",
                            "forward_code": "out = self.lam * x",
                            "output_shapes": {"out": "same_as(x)"},
                        },
                        position=(450.0, 140.0),
                    ),
                    NodeDef(id="down_proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False}, position=(630.0, 140.0)),
                ],
                edges=[
                    EdgeDef(id="l3_f1", **{"from": "in:x", "to": "gate_proj:x"}),
                    EdgeDef(id="l3_f2", **{"from": "gate_proj:out", "to": "silu:x"}),
                    EdgeDef(id="l3_f3", **{"from": "in:x", "to": "up_proj:x"}),
                    EdgeDef(id="l3_f4", **{"from": "silu:out", "to": "mul:a"}),
                    EdgeDef(id="l3_f5", **{"from": "up_proj:out", "to": "mul:b"}),
                    EdgeDef(id="l3_f6", **{"from": "mul:out", "to": "wrangle_1:x"}),
                    EdgeDef(id="l3_f7", **{"from": "wrangle_1:out", "to": "down_proj:x"}),
                    EdgeDef(id="l3_f8", **{"from": "down_proj:out", "to": "out:out"}),
                ],
            )
            return

        # Default L3 VOP graph for Attention (GQA + RoPE semantically equivalent to L2)
        self.blueprint.l3_graphs[module_id] = SubgraphDef(
            inputs=["x"],
            outputs=["out"],
            nodes=[
                NodeDef(id="q_proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False}, position=(135.0, 25.0)),
                NodeDef(id="k_proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$kv_dim", "bias": False}, position=(135.0, 165.0)),
                NodeDef(id="v_proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$kv_dim", "bias": False}, position=(135.0, 305.0)),
                NodeDef(
                    id="sdpa",
                    type="SDPA_Core",
                    params={
                        "mask_type": "causal",
                        "window_size": 512,
                        "scale": 0.0,
                        "n_heads": "$n_heads",
                        "n_kv_heads": "$n_kv_heads",
                        "rope_mode": "self",
                    },
                    position=(290.0, 165.0),
                ),
                NodeDef(
                    id="wrangle_1",
                    type="TensorWrangle",
                    params={
                        "label": "自定义张量算子 (Wrangle)",
                        "inputs": ["x"],
                        "outputs": ["out"],
                        "init_code": "self.lam = nn.Parameter(torch.tensor(1.0))",
                        "forward_code": "out = self.lam * x",
                        "output_shapes": {"out": "same_as(x)"},
                    },
                    position=(450.0, 165.0),
                ),
                NodeDef(id="o_proj", type="Linear", params={"in_dim": "$d_model", "out_dim": "$d_model", "bias": False}, position=(650.0, 165.0)),
            ],
            edges=[
                EdgeDef(id="l3_e1", **{"from": "in:x", "to": "q_proj:x"}),
                EdgeDef(id="l3_e2", **{"from": "in:x", "to": "k_proj:x"}),
                EdgeDef(id="l3_e3", **{"from": "in:x", "to": "v_proj:x"}),
                EdgeDef(id="l3_e4", **{"from": "q_proj:out", "to": "sdpa:q"}),
                EdgeDef(id="l3_e5", **{"from": "k_proj:out", "to": "sdpa:k"}),
                EdgeDef(id="l3_e6", **{"from": "v_proj:out", "to": "sdpa:v"}),
                EdgeDef(id="l3_e7", **{"from": "sdpa:out", "to": "wrangle_1:x"}),
                EdgeDef(id="l3_e8", **{"from": "wrangle_1:out", "to": "o_proj:x"}),
                EdgeDef(id="l3_e9", **{"from": "o_proj:out", "to": "out:out"}),
            ],
        )

    def dive_up(self) -> bool:
        if len(self.nav_stack) <= 1:
            return False
        self.diagram_selected = None
        self.nav_stack.pop()
        top_lvl, top_id = self.nav_stack[-1]
        if top_lvl == "L0":
            self.active_graph = "diagram"
        elif top_lvl == "L1":
            self.active_graph = top_id
        else:
            self.active_graph = f"{top_lvl}:{top_id}"
        return True

    def jump_to_crumb(self, idx: int) -> None:
        if 0 <= idx < len(self.nav_stack):
            self.diagram_selected = None
            self.nav_stack = self.nav_stack[: idx + 1]
            top_lvl, top_id = self.nav_stack[-1]
            if top_lvl == "L0":
                self.active_graph = "diagram"
            elif top_lvl == "L1":
                self.active_graph = top_id
            else:
                self.active_graph = f"{top_lvl}:{top_id}"

    def make_unique_subgraph(self, sg_id: str) -> str:
        if sg_id not in self.blueprint.subgraphs:
            return sg_id
        self.history.push(self.blueprint)
        new_id = f"{sg_id}_L{self.selected_layer}"
        idx = 1
        while new_id in self.blueprint.subgraphs:
            idx += 1
            new_id = f"{sg_id}_L{self.selected_layer}_{idx}"
        self.blueprint.subgraphs[new_id] = self.blueprint.subgraphs[sg_id].model_copy(deep=True)

        # Actually split the Repeat node in root graph so modifying new_id affects compiled model & ledger
        n_layers = max(1, self.blueprint.global_config.n_layers)
        start = 0
        target_node = None
        local_offset = 1
        total_times = 1
        for node in self.blueprint.graph.nodes:
            if node.type != "Repeat":
                continue
            raw = node.params.get("times", n_layers)
            times = max(1, n_layers if raw == "$n_layers" else int(raw))
            if str(node.params.get("subgraph", "")) == sg_id and start < self.selected_layer <= start + times:
                target_node = node
                local_offset = self.selected_layer - start
                total_times = times
                break
            start += times

        if target_node is not None and total_times > 1:
            tid = target_node.id
            in_edge = next((e for e in self.blueprint.graph.edges if e.target.startswith(f"{tid}:")), None)
            out_edge = next((e for e in self.blueprint.graph.edges if e.source.startswith(f"{tid}:")), None)
            if in_edge is not None and out_edge is not None:
                chain_nodes: list[NodeDef] = []
                base_params = dict(target_node.params)
                if local_offset > 1:
                    p_pre = dict(base_params)
                    p_pre["times"] = local_offset - 1
                    chain_nodes.append(NodeDef(id=f"{tid}_pre_{self.selected_layer}", type="Repeat", params=p_pre, position=target_node.position))
                p_cur = dict(base_params)
                p_cur["times"] = 1
                p_cur["subgraph"] = new_id
                p_cur["share_weights"] = False
                cur_nid = f"{tid}_u_{self.selected_layer}"
                chain_nodes.append(NodeDef(id=cur_nid, type="Repeat", params=p_cur, position=target_node.position))
                if local_offset < total_times:
                    p_post = dict(base_params)
                    p_post["times"] = total_times - local_offset
                    chain_nodes.append(NodeDef(id=f"{tid}_post_{self.selected_layer}", type="Repeat", params=p_post, position=target_node.position))

                new_nodes = []
                for n in self.blueprint.graph.nodes:
                    if n.id == tid:
                        new_nodes.extend(chain_nodes)
                    else:
                        new_nodes.append(n)
                self.blueprint.graph.nodes = new_nodes

                new_edges = [e for e in self.blueprint.graph.edges if e.id not in (in_edge.id, out_edge.id)]
                prev_src = in_edge.source
                for ci, cn in enumerate(chain_nodes):
                    new_edges.append(EdgeDef(id=f"{tid}_ue_{self.selected_layer}_{ci}", **{"from": prev_src, "to": f"{cn.id}:x"}))
                    prev_src = f"{cn.id}:out"
                new_edges.append(EdgeDef(id=out_edge.id, **{"from": prev_src, "to": out_edge.target}))
                self.blueprint.graph.edges = new_edges
        elif target_node is not None and total_times == 1:
            target_node.params["subgraph"] = new_id

        if self.nav_stack and self.nav_stack[-1][0] == "L1":
            self.nav_stack[-1] = ("L1", new_id)
            self.active_graph = new_id
        self.recompute()
        self.last_log = f"已独立定制第 {self.selected_layer} 层: {new_id}"
        return new_id

    def reset_blank(self) -> None:
        from weasellm.schema import ArchMeta, GraphDef

        self.history.push(self.blueprint)
        self.blueprint = ArchBlueprint(
            meta=ArchMeta(name="Blank Model", description="Custom architecture from scratch."),
            graph=GraphDef(nodes=[], edges=[]),
        )
        self.active_graph = "root"
        self.nav_stack = [("L0", "模型总览")]
        self.diagram_selected = None
        self.l0_edit_mode = True
        self.reset_view()
        self.recompute()
        self.last_log = "Created blank model (L0 Graph Edit Mode)"

    def new_blank(self) -> None:
        self.reset_blank()

    def toggle_bridge(self, from_layer: int, to_layer: int) -> None:
        pair = (from_layer, to_layer)
        if pair in self.bridges:
            self.bridges.remove(pair)
            self.last_log = f"Removed bridge L{from_layer} -> L{to_layer}"
        else:
            self.bridges.append(pair)
            self.last_log = f"Added Cross-Layer Bridge L{from_layer} -> L{to_layer}"

    def subgraph_for_layer(self, layer: int) -> str:
        """Map a 1-based visual layer index to the Repeat subgraph that owns it.

        A root graph may expand more than one Repeat block (e.g. YOCO's self-attention
        lower half followed by the shared-KV cross-attention upper half), so clicking
        layer 15 must open the cross block, not the first block in the graph.
        """
        n_layers = max(1, self.blueprint.global_config.n_layers)
        fallback = next(iter(self.blueprint.subgraphs.keys()), "llama_block")
        start = 0
        for node in self.blueprint.graph.nodes:
            if node.type != "Repeat":
                continue
            raw = node.params.get("times", n_layers)
            times = n_layers if raw == "$n_layers" else int(raw)
            times = max(1, times)
            if start < layer <= start + times:
                return str(node.params.get("subgraph", "")) or fallback
            start += times
        return fallback

    def set_attention_mode(self, module_id: str, mode: str) -> None:
        """Switch an Attention node between self/cross mode and keep its ports wired.

        Cross mode reads ``q`` + ``kv`` while self mode reads ``x``; rewriting the
        edges here keeps the graph exportable instead of leaving dangling ``:x``
        targets that crash codegen with a KeyError.
        """
        sg_id = self.nav_stack[-2][1] if len(self.nav_stack) >= 2 else ""
        candidates = []
        if sg_id in self.blueprint.subgraphs:
            candidates.append(self.blueprint.subgraphs[sg_id])
        candidates.extend(sg for k, sg in self.blueprint.subgraphs.items() if k != sg_id)
        target_sg = None
        node = None
        for sg in candidates:
            found = next((n for n in sg.nodes if n.id == module_id and n.type == "Attention"), None)
            if found is not None:
                target_sg, node = sg, found
                break
        if target_sg is None or node is None:
            return
        self.history.push(self.blueprint)
        node.params["attn_mode"] = mode
        if mode == "cross":
            for e in target_sg.edges:
                if e.target == f"{module_id}:x":
                    e.target = f"{module_id}:q"
            if not any(e.target == f"{module_id}:kv" for e in target_sg.edges):
                q_src = next((e.source for e in target_sg.edges if e.target == f"{module_id}:q"), None)
                if q_src is not None:
                    used = {e.id for e in target_sg.edges}
                    eid = f"e_{module_id}_kv"
                    suffix = 1
                    while eid in used:
                        suffix += 1
                        eid = f"e_{module_id}_kv{suffix}"
                    target_sg.edges.append(EdgeDef(id=eid, **{"from": q_src, "to": f"{module_id}:kv"}))
        else:
            for e in target_sg.edges:
                if e.target == f"{module_id}:q":
                    e.target = f"{module_id}:x"
            target_sg.edges = [e for e in target_sg.edges if e.target != f"{module_id}:kv"]
        self.recompute()
        self.last_log = f"Attention {module_id} switched to {mode}"

    def set_block_attention_mode(self, mask_type: str) -> None:
        self.history.push(self.blueprint)
        for sg in self.blueprint.subgraphs.values():
            for n in sg.nodes:
                if n.type == "Attention":
                    n.params["mask_type"] = mask_type
        self.recompute()
        self.last_log = f"Switched Attention to {mask_type}"

    def set_block_ffn_type(self, ffn_type: str) -> None:
        self.history.push(self.blueprint)
        for sg in self.blueprint.subgraphs.values():
            for n in sg.nodes:
                if n.id == "ffn" or n.type in ("SwiGLU", "MoE"):
                    if ffn_type == "MoE":
                        n.type = "MoE"
                        n.params = {"dim": "$d_model", "num_experts": 8, "top_k": 2, "mult": 2.6667}
                    else:
                        n.type = "SwiGLU"
                        n.params = {"dim": "$d_model", "mult": 2.6667}
        self.recompute()
        self.last_log = f"Switched FFN to {ffn_type}"

    def _active_graph_obj(self):
        if self.active_graph in ("root", "diagram"):
            return self.blueprint.graph
        if self.active_graph.startswith("L3:"):
            return self.blueprint.l3_graphs[self.active_graph[3:]]
        return self.blueprint.subgraphs[self.active_graph]

    def add_node(self, node_type: NodeType, pos: tuple[float, float] = (320.0, 240.0)) -> str:
        self.history.push(self.blueprint)
        g = self._active_graph_obj()
        existing = {n.id for n in g.nodes}
        idx = 1
        while f"{node_type.lower()}_{idx}" in existing:
            idx += 1
        nid = f"{node_type.lower()}_{idx}"
        spec = NODE_REGISTRY[node_type]
        g.nodes.append(NodeDef(id=nid, type=node_type, params=dict(spec.default_params), position=pos))
        self.recompute()
        self.last_log = f"Added node: {nid} ({node_type})"
        return nid

    def delete_nodes(self, node_ids: list[str]) -> int:
        if not node_ids:
            return 0
        self.history.push(self.blueprint)
        g = self._active_graph_obj()
        target_set = set(node_ids)
        before = len(g.nodes)
        g.nodes = [n for n in g.nodes if n.id not in target_set]
        g.edges = [
            e
            for e in g.edges
            if e.source.split(":", 1)[0] not in target_set and e.target.split(":", 1)[0] not in target_set
        ]
        removed = before - len(g.nodes)
        if removed > 0:
            self.recompute()
            self.last_log = f"已删除 {removed} 个节点" if self.plain_mode else f"Deleted {removed} node(s)"
        return removed

    def add_edge(self, source: str, target: str) -> str:
        self.history.push(self.blueprint)
        g = self._active_graph_obj()
        existing = {e.id for e in g.edges}
        idx = len(g.edges) + 1
        while f"e_{idx}" in existing:
            idx += 1
        eid = f"e_{idx}"
        g.edges.append(EdgeDef(id=eid, **{"from": source, "to": target}))
        self.recompute()
        self.last_log = f"Linked: {source} -> {target}"
        return eid

    def delete_edge(self, edge_id: str) -> None:
        self.history.push(self.blueprint)
        g = self._active_graph_obj()
        g.edges = [e for e in g.edges if e.id != edge_id]
        self.recompute()
        self.last_log = f"Unlinked edge: {edge_id}"

    def undo(self) -> bool:
        prev = self.history.undo(self.blueprint)
        if prev is None:
            return False
        self.blueprint = prev
        self.recompute()
        self.last_log = "Undo"
        return True

    def redo(self) -> bool:
        nxt = self.history.redo(self.blueprint)
        if nxt is None:
            return False
        self.blueprint = nxt
        self.recompute()
        self.last_log = "Redo"
        return True

    def save_loom(self, path: Path | None = None) -> Path:
        from weasellm.paths import get_projects_dir

        target = path or self.project_path or (get_projects_dir() / "untitled.loom")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.blueprint.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
        self.project_path = target
        self.dirty = False
        self.last_log = f"已保存工程: {target.name}"
        return target

    def load_loom(self, path: Path) -> None:
        self.history.push(self.blueprint)
        self.blueprint = ArchBlueprint.model_validate_json(path.read_text(encoding="utf-8"))
        self.project_path = path
        self.dirty = False
        self.active_graph = "diagram"
        self.nav_stack = [("L0", "模型总览")]
        self.diagram_selected = None
        self.reset_view()
        self.recompute()
        self.last_log = f"已打开工程: {path.name}"

    def auto_layout_active_graph(self, orientation: str = "horizontal") -> None:
        """Sugiyama layered DAG auto-layout with barycenter crossing reduction."""
        g = self._active_graph_obj()
        if not g.nodes:
            return
        self.history.push(self.blueprint)

        node_ids = [n.id for n in g.nodes]
        node_set = set(node_ids)
        node_order = {nid: i for i, nid in enumerate(node_ids)}
        node_map = {n.id: n for n in g.nodes}

        preds: dict[str, list[str]] = {nid: [] for nid in node_ids}
        succs: dict[str, list[str]] = {nid: [] for nid in node_ids}
        for e in g.edges:
            src = e.source.split(":", 1)[0]
            dst = e.target.split(":", 1)[0]
            if src in node_set and dst in node_set and src != dst:
                if src not in preds[dst]:
                    preds[dst].append(src)
                if dst not in succs[src]:
                    succs[src].append(dst)

        # Longest-path topological rank assignment
        in_deg = {nid: len(preds[nid]) for nid in node_ids}
        rank: dict[str, int] = {nid: 0 for nid in node_ids}
        queue = [nid for nid in node_ids if in_deg[nid] == 0]
        visited: set[str] = set()
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            visited.add(u)
            for v in succs[u]:
                if rank[v] < rank[u] + 1:
                    rank[v] = rank[u] + 1
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)

        if len(visited) < len(node_ids):
            max_r = max(rank.values(), default=0)
            for nid in node_ids:
                if nid not in visited:
                    max_r += 1
                    rank[nid] = max_r

        # Group by rank and sort within each rank by barycenter of predecessor indices
        layers: dict[int, list[str]] = {}
        for nid in node_ids:
            layers.setdefault(rank[nid], []).append(nid)

        order_in_layer: dict[str, int] = {}
        for r in sorted(layers.keys()):
            layer = layers[r]
            if r == 0:
                layer.sort(key=lambda nid: node_order[nid])
            else:
                def _barycenter(nid: str) -> tuple[float, int]:
                    ps = [order_in_layer[p] for p in preds[nid] if p in order_in_layer]
                    if not ps:
                        return (float(node_order[nid]), node_order[nid])
                    return (sum(ps) / len(ps), node_order[nid])

                layer.sort(key=_barycenter)
            for idx, nid in enumerate(layer):
                order_in_layer[nid] = idx

        x_step = 280.0
        y_step = 200.0
        x0 = 60.0
        y0 = 60.0
        vertical = orientation == "vertical"
        for r in sorted(layers.keys()):
            for idx, nid in enumerate(layers[r]):
                if vertical:
                    node_map[nid].position = (x0 + idx * x_step, y0 + r * y_step)
                else:
                    node_map[nid].position = (x0 + r * x_step, y0 + idx * y_step)

        self.dirty = True
        self.last_log = "已自动整理当前画布排版"

    def export_diagnostic_zip(self) -> Path:
        import getpass
        import zipfile
        from weasellm.paths import get_exports_dir, get_logs_dir

        out_zip = get_exports_dir() / "weasellm_diagnostic.zip"
        logs_dir = get_logs_dir()
        user_name = getpass.getuser()
        bp_json = self.blueprint.model_dump_json(indent=2, by_alias=True).replace(user_name, "<USER>")

        with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("blueprint_sanitized.loom", bp_json)
            for fname in ("weasellm.log", "crash_native.log"):
                fp = logs_dir / fname
                if fp.exists():
                    txt = fp.read_text(encoding="utf-8", errors="replace").replace(user_name, "<USER>")
                    zf.writestr(fname, txt)
            model_py = get_exports_dir() / "full_model" / "model.py"
            if model_py.exists():
                zf.writestr("model.py", model_py.read_text(encoding="utf-8", errors="replace"))
        self.last_log = f"已导出诊断包: {out_zip}"
        return out_zip

    def pin_current_as_baseline(self) -> None:
        if self.inf_full is not None:
            self.baseline_params = max(1, self.inf_full.ledger.total_params)
            self.baseline_kv_gb = max(0.01, self.inf_full.ledger.kv_cache_128k_gb)
            self.last_log = f"已锁定当前架构为对比基准 ({format_params(self.baseline_params)})"

    def recompute(self) -> None:
        res_full = resolve_blueprint(self.blueprint, proxy=False)
        self.dag_full = analyze_dag(res_full.blueprint)
        self.inf_full = infer_shapes_and_ledger(res_full.blueprint, self.dag_full)

        proxy_bp = build_proxy_blueprint(self.blueprint)
        dag_proxy = analyze_dag(proxy_bp)
        self.inf_proxy = infer_shapes_and_ledger(proxy_bp, dag_proxy)
        self.baseline = solve_analytical_baseline(
            self.inf_proxy.ledger.active_body_params,
            self.inf_proxy.ledger.flops_per_token,
            proxy_bp,
        )

    def run_dry_run_subprocess(self, out_dir: Path) -> str:
        from weasellm.main import export_blueprint

        export_blueprint(self.blueprint, out_dir)
        model_py = out_dir / "full_model" / "model.py"
        proc = subprocess.run(
            [sys.executable, str(model_py), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        self.last_dry_run_ok = proc.returncode == 0 and "DRY-RUN OK" in output
        self.last_log = output.strip() or f"Exit code: {proc.returncode}"
        return self.last_log

    def start_wind_tunnel_subprocess(self, out_dir: Path) -> None:
        import time
        from weasellm.main import export_blueprint

        export_blueprint(self.blueprint, out_dir)
        wt_dir = out_dir / "wind_tunnel"
        log_path = wt_dir / "bench_log.jsonl"
        if log_path.exists():
            log_path.unlink()
        self.bench_log_path = log_path
        self.bench_start_time = time.perf_counter()
        seeds_list = [s.strip() for s in self.wt_seeds.split(",") if s.strip()] or ["42", "43"]
        steps_per_seed = max(1, int(self.wt_max_tokens) // (4 * max(1, int(self.wt_seq_len))))
        self.bench_total_steps = len(seeds_list) * steps_per_seed
        self.bench_eta_text = "[Smoke Test] 风洞启动中，预计约 5-15 秒..." if self.wt_synthetic else "风洞启动中..."
        self.proxy_steps.clear()
        self.proxy_losses.clear()
        self.base_steps.clear()
        self.base_losses.clear()
        cmd = [
            sys.executable,
            "bench.py",
            "--seeds",
            self.wt_seeds or "42,43",
            "--max_tokens",
            str(int(self.wt_max_tokens)),
            "--seq_len",
            str(int(self.wt_seq_len)),
            "--batch_size",
            "4",
            "--log_jsonl",
            str(log_path),
        ]
        if self.wt_synthetic:
            cmd.append("--synthetic")
        if self.wt_dataset.strip():
            cmd.extend(["--dataset", self.wt_dataset.strip()])
        if self.wt_dataset_file.strip():
            cmd.extend(["--dataset_file", self.wt_dataset_file.strip()])
        if self.wt_tokenizer.strip():
            cmd.extend(["--tokenizer", self.wt_tokenizer.strip()])
        self.bench_proc = subprocess.Popen(
            cmd,
            cwd=str(wt_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.last_log = self.bench_eta_text

    def stop_wind_tunnel_subprocess(self) -> None:
        if self.bench_proc is not None:
            self.bench_proc.terminate()
            self.bench_proc = None
            self.bench_eta_text = ""
            self.last_log = "风洞测试已手动中断。"

    def poll_wind_tunnel(self) -> bool:
        import json
        import time

        if self.bench_log_path is not None and self.bench_log_path.exists():
            lines = self.bench_log_path.read_text(encoding="utf-8").splitlines()
            self.proxy_steps.clear()
            self.proxy_losses.clear()
            self.base_steps.clear()
            self.base_losses.clear()
            for ln in lines:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("model") == "Proxy":
                    self.proxy_steps.append(float(len(self.proxy_steps) + 1))
                    self.proxy_losses.append(float(rec["loss"]))
                elif rec.get("model") == "LlamaBaseline":
                    self.base_steps.append(float(len(self.base_steps) + 1))
                    self.base_losses.append(float(rec["loss"]))
            done = len(self.proxy_steps) + len(self.base_steps)
            if done > 0 and self.bench_proc is not None:
                elapsed = max(0.01, time.perf_counter() - self.bench_start_time)
                rem = max(0, self.bench_total_steps - done)
                eta = (elapsed / done) * rem
                self.bench_eta_text = f"[Smoke Test] 风洞运行中: {done}/{self.bench_total_steps} 步 | 预计剩余 {eta:.1f}s"
                self.last_log = self.bench_eta_text
        if self.bench_proc is not None and self.bench_proc.poll() is not None:
            out = self.bench_proc.stdout.read() if self.bench_proc.stdout else ""
            raw_log = out.strip() or f"Wind tunnel finished (code {self.bench_proc.returncode})"
            self.last_log = raw_log if raw_log.startswith("[Smoke Test]") else f"[Smoke Test] {raw_log}"
            self.bench_proc = None
            self.bench_eta_text = ""
            return True
        return False
