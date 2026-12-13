"""Application state and subprocess runner for WeaselLM UI (never imports torch)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Literal

from weasellm.compiler.dag import CompiledDAG, analyze_dag
from weasellm.compiler.proxy_scale import BaselineSpec, build_proxy_blueprint, solve_analytical_baseline
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import InferenceResult, infer_shapes_and_ledger
from weasellm.formatting import format_params
from weasellm.presets import (
    build_block_subgraph,
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_mod_loop_preset,
    build_photon_preset,
    build_selectively_tied_preset,
    build_yoco_preset,
)
from weasellm.registry.nodes import NODE_REGISTRY
from weasellm.schema import ArchBlueprint, EdgeDef, NodeDef, NodeType, ParamValue, SubgraphDef
from weasellm.ui.history import UndoRedoStack
from weasellm.ui.viewport import Viewport

#: Scope label used for nodes that live directly in the root graph.
ROOT_SCOPE = "root"


def blueprint_hash(blueprint: ArchBlueprint) -> str:
    """Return a stable SHA-256 fingerprint of *blueprint* (never mutates it).

    The dump is canonicalised (sorted keys, fixed separators, JSON mode) so that
    two blueprints with identical content always hash equal regardless of the
    insertion order of ``subgraphs`` / ``l3_graphs`` / ``params``.  Tests use this
    to prove that merely browsing L3 does not mutate the project.
    """
    payload = blueprint.model_dump(mode="json", by_alias=True)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def split_l3_key(key: str) -> tuple[str | None, str]:
    """Split an L3 override key into ``(subgraph_id, node_id)``.

    Fully-qualified keys (``"llama_block.attn"``) carry their scope; legacy bare
    keys (``"attn"``) have no scope and return ``None`` for the subgraph.  Keys
    are never rewritten here - old ``.loom`` projects keep their bare keys.
    """
    subgraph_id, sep, node_id = key.partition(".")
    if not sep:
        return None, key
    return subgraph_id, node_id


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
        #: Precise reason the last L3 derivation was refused (RC1 B8).  Kept
        #: separately so ``dive_into`` can surface it instead of a generic message.
        self.last_l3_error: str | None = None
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
        # Where "Export Code" and the Wind Tunnel write their bundle.  ``None`` means
        # the default (~/weasellm_exports); the studio can pick another folder.
        self.export_dir: Path | None = None
        # Bumped whenever a *new document* is loaded (preset / .loom / blank).
        # The UI keys its one-shot Fit All camera on this, so loading a project
        # re-frames the view while editing a node never does.
        self.document_epoch: int = 0
        self.dirty: bool = False
        # --- Read-only L3 previews (never serialised into the blueprint) ---
        #: ``canonical l3 key -> (blueprint hash at derivation time, preview graph)``.
        #: Browsing L3 only ever writes here; ``blueprint.l3_graphs`` is reserved for
        #: graphs the user explicitly materialised.  The hash stamps every entry so a
        #: later blueprint edit invalidates stale previews automatically.
        self.l3_previews: dict[str, tuple[str, SubgraphDef]] = {}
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
        # Wind Tunnel lifecycle + last summary, rendered by the results panel.
        self.wt_status: str = "idle"          # idle | live | completed | failed
        self.wt_result: dict | None = None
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
        self.document_epoch += 1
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
            self.l3_previews.clear()
            self.reset_view()
            self.recompute()
            self.last_log = f"Loaded preset: {name}"

    def dive_into(self, level_type: str, target_id: str) -> None:
        self.diagram_selected = None
        # A blank project has no subgraphs. A stale navigation target (breadcrumb, layered
        # click, restored session) must never reach the renderer, which indexes
        # ``blueprint.subgraphs[graph_key]`` and would raise KeyError: 'llama_block' on the
        # very first refresh.
        if level_type == "L1" and target_id not in self.blueprint.subgraphs:
            self.last_log = (
                f"没有名为 {target_id} 的模块子图（当前工程还没有块）"
                if not self.plain_mode
                else f"No block subgraph named {target_id} in this project"
            )
            return
        if level_type == "L3":
            # Browsing L3 is read-only: it may derive a *preview* but must never
            # write an override into ``blueprint.l3_graphs`` (that requires
            # materialize_l3_graph).  The nav stack carries the canonical key so
            # the canvas can resolve scoped graphs (e.g. "llama_block.attn").
            subgraph_id, node_id = self._scope_for_module(target_id)
            key = self.existing_l3_key(subgraph_id, node_id)
            if key is None:
                key = self.l3_key(subgraph_id, node_id)
                if self._l3_preview_for(subgraph_id, node_id) is None:
                    # The derivation may have refused for a precise reason (e.g. an
                    # inconsistent node-level head override, RC1 B8); report that.
                    self.last_log = self.last_l3_error or (
                        f"模块 {node_id} 没有可用的 L3 派生图" if self.plain_mode else f"No L3 graph can be derived for {node_id}"
                    )
                    return
            self.nav_stack.append(("L3", key))
            self.active_graph = f"L3:{key}"
            self.last_log = f"Dived into L3:{key}"
            return
        self.nav_stack.append((level_type, target_id))
        if level_type == "L1":
            self.active_graph = target_id
        elif level_type == "L2":
            self.active_graph = f"L2:{target_id}"
        self.last_log = f"Dived into {level_type}:{target_id}"

    # ------------------------------------------------------------------
    # L3 graph lifecycle: native module -> derived preview -> custom graph
    # ------------------------------------------------------------------
    @staticmethod
    def l3_key(subgraph_id: str | None, node_id: str) -> str:
        """Canonical L3 override key: ``"{subgraph_id}.{node_id}"``.

        Root-graph nodes have no subgraph prefix, so ``None``/``""``/``"root"``
        yield the bare node id (matching codegen, where root nodes are unscoped).
        """
        if subgraph_id in (None, "", ROOT_SCOPE):
            return node_id
        return f"{subgraph_id}.{node_id}"

    def existing_l3_key(self, subgraph_id: str | None, node_id: str) -> str | None:
        """Return the stored key of an existing L3 graph, if any.

        Prefers the scoped key and falls back to a legacy bare key written by an
        older project.  Legacy keys are deliberately *not* rewritten: the codegen
        side only honours a bare key while it is unambiguous.
        """
        canonical = self.l3_key(subgraph_id, node_id)
        if canonical in self.blueprint.l3_graphs:
            return canonical
        if canonical != node_id and node_id in self.blueprint.l3_graphs:
            return node_id
        return None

    def has_materialized_l3(self, subgraph_id: str | None, node_id: str) -> bool:
        """True when this module already owns an explicit (persisted) L3 graph."""
        return self.existing_l3_key(subgraph_id, node_id) is not None

    def l3_state(self, subgraph_id: str | None, node_id: str) -> Literal["native", "derived", "custom"]:
        """Three-state view used by the UI labels.

        ``custom``  - the user materialised an editable subgraph (takes over codegen).
        ``derived`` - a read-only preview has been derived; nothing is persisted yet.
        ``native``  - no L3 graph exists at all (the native operator is used as-is).
        """
        if self.has_materialized_l3(subgraph_id, node_id):
            return "custom"
        canonical = self.l3_key(subgraph_id, node_id)
        cached = self.l3_previews.get(canonical)
        if cached is not None and cached[0] == blueprint_hash(self.blueprint):
            return "derived"
        return "native"

    def l3_state_for_key(self, key: str) -> Literal["native", "derived", "custom"]:
        """Three-state label for a canonical/legacy L3 key (breadcrumb bar helper)."""
        subgraph_id, node_id = self._scope_for_key(key)
        return self.l3_state(subgraph_id, node_id)

    def derive_l3_preview(self, subgraph_id: str, node_id: str) -> SubgraphDef | None:
        """Build a fresh, **non-persisted** L3 graph for one module.

        The preview is a brand-new object: it is never inserted into
        ``blueprint.l3_graphs``, so browsing L3 cannot change the compiled model,
        the resource ledger or a saved project.  Every semantic parameter of the
        real module is inherited (``mask_type``, ``window_size``, ``rope_mode``,
        ``n_heads``/``n_kv_heads`` GQA widths, ``dim``, ``attn_softcap``,
        ``value_residual``, ``qk_norm``, ``rope_base``, ``lambda_init`` ...), no
        demo ``TensorWrangle`` is invented and no mask/window default is hardcoded.

        Returns ``None`` when the node cannot be decomposed (unknown id, or a
        module type that has no L3 primitive expansion yet, e.g. ``MoE``/``MLA``).
        """
        target = self._find_l3_target(subgraph_id, node_id)
        if target is None:
            return None
        _, node = target
        self.last_l3_error = None
        if node.type == "Attention":
            return self._derive_attention_graph(node)
        if node.type == "SwiGLU":
            return self._derive_swiglu_graph(node)
        return None

    def materialize_l3_graph(self, subgraph_id: str, node_id: str) -> str:
        """Explicitly convert one module into an editable custom L3 subgraph.

        This is the **only** method that writes to ``blueprint.l3_graphs`` from the
        UI side.  It pushes an undo snapshot first, stores the graph under its
        canonical scoped key and leaves every other key untouched, so user-created
        custom graphs (and old bare-key graphs) survive the conversion.  Returns
        the stored key.
        """
        existing = self.existing_l3_key(subgraph_id, node_id)
        if existing is not None:
            return existing
        key = self.l3_key(subgraph_id, node_id)
        preview = self._l3_preview_for(subgraph_id, node_id)
        if preview is None:
            raise ValueError(
                self.last_l3_error
                or f"No L3 subgraph can be derived for module {node_id!r} in subgraph {subgraph_id!r}"
            )
        self.history.push(self.blueprint)
        self.blueprint.l3_graphs[key] = preview.model_copy(deep=True)
        self.dirty = True
        self.recompute()
        self.last_log = (
            f"已转换为可编辑子图: {key}" if self.plain_mode else f"Materialised editable L3 subgraph: {key}"
        )
        return key

    def materialize_active_l3(self) -> str | None:
        """Materialise the L3 module currently on screen (``None`` when not in L3)."""
        if not self.active_graph.startswith("L3:"):
            return None
        subgraph_id, node_id = self._scope_for_key(self.active_graph[3:])
        return self.materialize_l3_graph(subgraph_id, node_id)

    def active_l3_graph(self) -> SubgraphDef | None:
        """Return the graph the L3 view should render: custom graph or live preview."""
        if not self.active_graph.startswith("L3:"):
            return None
        key = self.active_graph[3:]
        stored = self.blueprint.l3_graphs.get(key)
        if stored is not None:
            return stored
        subgraph_id, node_id = self._scope_for_key(key)
        return self._l3_preview_for(subgraph_id, node_id)

    def view_blueprint(self) -> ArchBlueprint:
        """Blueprint to hand to the renderer, with an active L3 preview injected.

        The preview is copied into a throw-away blueprint wrapper whose payload
        dicts are fresh; ``self.blueprint`` itself is never touched.  Renderers
        should use this instead of ``state.blueprint`` for the L3 canvas.
        """
        graph = self.active_l3_graph()
        if graph is None or self.active_graph[3:] in self.blueprint.l3_graphs:
            return self.blueprint
        view = self.blueprint.model_copy(deep=False)
        view.l3_graphs = {**self.blueprint.l3_graphs, self.active_graph[3:]: graph}
        return view

    def ensure_l3_graph(self, module_id: str) -> SubgraphDef | None:
        """Deprecated compatibility wrapper - prefer :meth:`derive_l3_preview`.

        It now (a) returns an already materialised graph when one exists,
        (b) otherwise derives (and caches) a read-only preview, and
        (c) **never mutates** ``blueprint``.  Use :meth:`materialize_l3_graph`
        when the user explicitly asks for an editable subgraph.
        """
        subgraph_id, node_id = self._scope_for_module(module_id)
        existing = self.existing_l3_key(subgraph_id, node_id)
        if existing is None and not subgraph_id:
            # Called outside an L1 block: accept a single unambiguous scoped key
            # (old callers only passed the bare module id).
            candidates = [k for k in self.blueprint.l3_graphs if k.endswith(f".{node_id}")]
            if len(candidates) == 1:
                existing = candidates[0]
        if existing is not None:
            return self.blueprint.l3_graphs[existing]
        return self._l3_preview_for(subgraph_id, node_id)

    # ------------------------------------------------------------------
    # L3 derivation internals (pure: never write into the blueprint)
    # ------------------------------------------------------------------
    def _scope_for_module(self, module_id: str) -> tuple[str, str]:
        """Resolve the owning subgraph of a module id, honouring qualified ids."""
        if "." in module_id:
            scope, _, node_id = module_id.partition(".")
            if scope in self.blueprint.subgraphs:
                return scope, node_id
        return self._subgraph_id_from_nav(), module_id

    def _scope_for_key(self, key: str) -> tuple[str, str]:
        """Resolve a canonical/legacy L3 key into ``(subgraph_id, node_id)``."""
        scope, node_id = split_l3_key(key)
        if scope is not None and scope in self.blueprint.subgraphs:
            return scope, node_id
        if key in self.blueprint.l3_graphs and scope is None:
            # Legacy bare key: the nav stack still knows which subgraph is open.
            return self._subgraph_id_from_nav(), key
        return scope or self._subgraph_id_from_nav(), node_id

    def _subgraph_id_from_nav(self) -> str:
        """Subgraph id of the enclosing L1 block, or ``""`` when not inside one."""
        for level, target in reversed(self.nav_stack):
            if level == "L1" and target in self.blueprint.subgraphs:
                return target
        return ""

    def active_subgraph_id(self) -> str:
        """Public helper: the L1 subgraph that owns the module currently on screen."""
        return self._subgraph_id_from_nav()

    def _find_l3_target(self, subgraph_id: str, node_id: str) -> tuple[str, NodeDef] | None:
        """Find ``node_id`` inside ``subgraph_id`` (all subgraphs when unscoped)."""
        scope = subgraph_id or ""
        if scope == ROOT_SCOPE:
            found = next((n for n in self.blueprint.graph.nodes if n.id == node_id), None)
            return (ROOT_SCOPE, found) if found is not None else None
        sg = self.blueprint.subgraphs.get(scope)
        if sg is not None:
            found = next((n for n in sg.nodes if n.id == node_id), None)
            if found is not None:
                return scope, found
            return None
        if scope == "":
            for subgraph_id_, subgraph in self.blueprint.subgraphs.items():
                found = next((n for n in subgraph.nodes if n.id == node_id), None)
                if found is not None:
                    return subgraph_id_, found
        return None

    def _l3_preview_for(self, subgraph_id: str, node_id: str) -> SubgraphDef | None:
        """Derive-or-reuse the cached preview, invalidated by blueprint content."""
        key = self.l3_key(subgraph_id, node_id)
        stamp = blueprint_hash(self.blueprint)
        cached = self.l3_previews.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        graph = self.derive_l3_preview(subgraph_id, node_id)
        if graph is None:
            self.l3_previews.pop(key, None)
            return None
        self.l3_previews[key] = (stamp, graph)
        return graph

    def _is_l3_preview_active(self) -> bool:
        """True while the active canvas is a derived (non-persisted) L3 graph."""
        return self.active_graph.startswith("L3:") and self.active_graph[3:] not in self.blueprint.l3_graphs

    @staticmethod
    def _int_param(value: ParamValue, symbolic_value: int) -> int | None:
        """Resolve a numeric param to an int (``$var`` -> the GlobalConfig value)."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            if value.startswith("$"):
                return int(symbolic_value)
            try:
                return int(value)
            except ValueError:
                return None
        if isinstance(value, float) and float(value).is_integer():
            return int(value)
        return None

    @classmethod
    def _literal_dim(cls, value: ParamValue) -> int | None:
        """The literal dimension behind ``value`` (``None`` for a ``$var``/unknown)."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str) and not value.startswith("$"):
            try:
                return int(value)
            except ValueError:
                return None
        if isinstance(value, float) and float(value).is_integer():
            return int(value)
        return None

    def _attention_head_override(self, node: NodeDef) -> bool:
        """True when the node's head counts differ from ``GlobalConfig``."""
        gc = self.blueprint.global_config
        heads = self._int_param(node.params.get("n_heads", "$n_heads"), gc.n_heads)
        kv_heads = self._int_param(node.params.get("n_kv_heads", "$n_kv_heads"), gc.n_kv_heads)
        return heads != gc.n_heads or kv_heads != gc.n_kv_heads

    def attention_l3_error(self, node: NodeDef) -> str | None:
        """Why converting this Attention to L3 is not self-consistent, else ``None``.

        RC1 B8: the derived graph copies the node's head counts while K/V kept the
        global ``$kv_dim``, so a node-level override exported a model that crashed at
        reshape.  The fix emits literal widths when the override (or a literal ``dim``)
        makes ``$kv_dim`` wrong; when those widths cannot be expressed exactly the
        conversion is refused here with an actionable reason instead of exporting a
        broken model.
        """
        if node.type != "Attention":
            return None
        gc = self.blueprint.global_config
        p = node.params
        heads = self._int_param(p.get("n_heads", "$n_heads"), gc.n_heads)
        kv_heads = self._int_param(p.get("n_kv_heads", "$n_kv_heads"), gc.n_kv_heads)
        if heads is None or kv_heads is None:
            return (
                f"无法将 Attention {node.id} 转换为底层算子图：n_heads/n_kv_heads 必须是整数"
                f"（当前 n_heads={p.get('n_heads')!r}, n_kv_heads={p.get('n_kv_heads')!r}）。"
            )
        literal_dim = self._literal_dim(p.get("dim", "$d_model"))
        if not (self._attention_head_override(node) or literal_dim is not None):
            return None  # purely symbolic + global heads: the $var pool is exact
        base_dim = literal_dim if literal_dim is not None else gc.d_model
        if heads <= 0 or base_dim % heads != 0:
            return (
                f"无法将 Attention {node.id} 转换为底层算子图：dim={base_dim} 不能被 "
                f"n_heads={heads} 整除，请先修正头数或模型宽度。"
            )
        if kv_heads <= 0 or heads % kv_heads != 0:
            return (
                f"无法将 Attention {node.id} 转换为底层算子图：n_heads={heads} 不能被 "
                f"n_kv_heads={kv_heads} 整除。"
            )
        return None

    def l3_conversion_blocker(self, key: str) -> str | None:
        """Public pre-check for the GUI convert button (``None`` = convertible)."""
        try:
            subgraph_id, node_id = self._scope_for_key(key)
            target = self._find_l3_target(subgraph_id, node_id)
        except Exception:  # noqa: BLE001 - a malformed key must simply be refused
            return "无法定位该模块的 L3 定义"
        if target is None:
            return "无法定位该模块的 L3 定义"
        _, node = target
        if node.type != "Attention":
            return (
                "暂不可转换：该模块类型转换后无法保证数值等价（FFN 宽度尚不可表达），请保持原生模块。"
            )
        return self.attention_l3_error(node)

    def _derive_attention_graph(self, node: NodeDef) -> SubgraphDef:
        """Attention -> Linear(Q/K/V) + SDPA_Core + Linear(O), inheriting all params."""
        p = node.params
        gc = self.blueprint.global_config
        dim: ParamValue = p.get("dim", "$d_model")
        n_heads: ParamValue = p.get("n_heads", "$n_heads")
        n_kv_heads: ParamValue = p.get("n_kv_heads", "$n_kv_heads")
        error = self.attention_l3_error(node)
        if error is not None:
            self.last_l3_error = error
            return None
        literal_dim = self._literal_dim(dim)
        if self._attention_head_override(node) or literal_dim is not None:
            # B8: emit literal widths that match the node's own head counts so the
            # K/V projections agree with SDPA_Core (a symbolic $kv_dim would still be
            # derived from GlobalConfig.n_heads and crash at reshape).
            heads = self._int_param(n_heads, gc.n_heads)
            kv_heads = self._int_param(n_kv_heads, gc.n_kv_heads)
            assert heads is not None and kv_heads is not None  # checked above
            base_dim = literal_dim if literal_dim is not None else gc.d_model
            head_dim = base_dim // heads
            dim = base_dim
            n_heads = heads
            n_kv_heads = kv_heads
            kv_dim: ParamValue = kv_heads * head_dim
        else:
            kv_dim = "$kv_dim"
        cross = str(p.get("attn_mode", "self")) == "cross"
        inputs = ["q", "kv"] if cross else ["x"]
        # Cross attention reads the separate KV stream; self attention reuses x.
        q_src = "in:q" if cross else "in:x"
        kv_src = "in:kv" if cross else "in:x"
        linear_params = {"bias": bool(p.get("bias", False))}

        def _linear(node_id: str, out_dim: ParamValue, pos: tuple[float, float]) -> NodeDef:
            return NodeDef(
                id=node_id,
                type="Linear",
                params={"in_dim": dim, "out_dim": out_dim, **linear_params},
                position=pos,
            )

        sdpa_params: dict[str, ParamValue] = {
            "mask_type": p.get("mask_type", "causal"),
            "window_size": p.get("window_size", 0),
            "scale": p.get("scale", 0.0),
            "dim": dim,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "rope_mode": p.get("rope_mode", "self"),
            "rope_base": p.get("rope_base", 10000.0),
            "attn_softcap": p.get("attn_softcap", 0.0),
            "qk_norm": p.get("qk_norm", False),
            "value_residual": p.get("value_residual", False),
            "lambda_init": p.get("lambda_init", 1.0),
        }
        return SubgraphDef(
            inputs=inputs,
            outputs=["out"],
            nodes=[
                _linear("q_proj", dim, (135.0, 25.0)),
                _linear("k_proj", kv_dim, (135.0, 165.0)),
                _linear("v_proj", kv_dim, (135.0, 305.0)),
                NodeDef(id="sdpa", type="SDPA_Core", params=sdpa_params, position=(330.0, 165.0)),
                _linear("o_proj", dim, (560.0, 165.0)),
            ],
            edges=[
                EdgeDef(id="l3_e1", **{"from": q_src, "to": "q_proj:x"}),
                EdgeDef(id="l3_e2", **{"from": kv_src, "to": "k_proj:x"}),
                EdgeDef(id="l3_e3", **{"from": kv_src, "to": "v_proj:x"}),
                EdgeDef(id="l3_e4", **{"from": "q_proj:out", "to": "sdpa:q"}),
                EdgeDef(id="l3_e5", **{"from": "k_proj:out", "to": "sdpa:k"}),
                EdgeDef(id="l3_e6", **{"from": "v_proj:out", "to": "sdpa:v"}),
                EdgeDef(id="l3_e7", **{"from": "sdpa:out", "to": "o_proj:x"}),
                EdgeDef(id="l3_e8", **{"from": "o_proj:out", "to": "out:out"}),
            ],
        )

    def _derive_swiglu_graph(self, node: NodeDef) -> SubgraphDef:
        """SwiGLU -> gate/up projections + SiLU + elementwise mul + down projection.

        No ``TensorWrangle`` demo node is inserted.  The hidden width
        ``dim * mult`` is only expressible when ``dim`` is a literal; the symbolic
        ``$d_model`` placeholder cannot carry the multiplier today, so the
        symbolic case keeps ``dim`` as the width (documented limitation - the
        compiler needs an ``$ffn_dim`` variable before FFN conversion can be exact).
        """
        p = node.params
        dim = p.get("dim", "$d_model")
        mult = float(p.get("mult", 2.6667))
        if isinstance(dim, int) and not isinstance(dim, bool):
            ffn_dim: ParamValue = int(round(dim * mult))
        else:
            ffn_dim = dim
        bias = bool(p.get("bias", False))
        return SubgraphDef(
            inputs=["x"],
            outputs=["out"],
            nodes=[
                NodeDef(id="gate_proj", type="Linear", params={"in_dim": dim, "out_dim": ffn_dim, "bias": bias}, position=(115.0, 40.0)),
                NodeDef(id="silu", type="Activation", params={"fn": "silu"}, position=(300.0, 40.0)),
                NodeDef(id="up_proj", type="Linear", params={"in_dim": dim, "out_dim": ffn_dim, "bias": bias}, position=(115.0, 220.0)),
                NodeDef(id="mul", type="MathOp", params={"op": "mul"}, position=(300.0, 220.0)),
                NodeDef(id="down_proj", type="Linear", params={"in_dim": ffn_dim, "out_dim": dim, "bias": bias}, position=(500.0, 130.0)),
            ],
            edges=[
                EdgeDef(id="l3_f1", **{"from": "in:x", "to": "gate_proj:x"}),
                EdgeDef(id="l3_f2", **{"from": "gate_proj:out", "to": "silu:x"}),
                EdgeDef(id="l3_f3", **{"from": "in:x", "to": "up_proj:x"}),
                EdgeDef(id="l3_f4", **{"from": "silu:out", "to": "mul:a"}),
                EdgeDef(id="l3_f5", **{"from": "up_proj:out", "to": "mul:b"}),
                EdgeDef(id="l3_f6", **{"from": "mul:out", "to": "down_proj:x"}),
                EdgeDef(id="l3_f7", **{"from": "down_proj:out", "to": "out:out"}),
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

    def _register_block_subgraph(self) -> str:
        """Create and register a minimal valid Transformer block subgraph.

        RC1 B2: a blank project had no way to obtain a block subgraph, so ``Repeat``
        could only point at a name that did not exist.  The block itself is the
        canonical Llama block (RMSNorm -> Attention -> Add -> RMSNorm -> SwiGLU ->
        Add) with ``x``/``out`` ports, so it is immediately usable and exportable.
        """
        idx = 1
        while f"block_{idx}" in self.blueprint.subgraphs:
            idx += 1
        sg_id = f"block_{idx}"
        self.blueprint.subgraphs[sg_id] = build_block_subgraph()
        self.dirty = True
        self.recompute()
        return sg_id

    def new_block_subgraph(self) -> str:
        """GUI action: create a fresh minimal block subgraph and return its id."""
        self.history.push(self.blueprint)
        sg_id = self._register_block_subgraph()
        self.last_log = f"已新建模块子图: {sg_id}"
        return sg_id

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
        self.document_epoch += 1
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
        self.l3_previews.clear()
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
            key = self.active_graph[3:]
            stored = self.blueprint.l3_graphs.get(key)
            if stored is not None:
                return stored
            # Derived view: edits land in the throw-away preview and are only kept
            # when the user explicitly materialises the subgraph.
            subgraph_id, node_id = self._scope_for_key(key)
            preview = self._l3_preview_for(subgraph_id, node_id)
            if preview is not None:
                return preview
            raise KeyError(f"L3 graph {key!r} is neither materialised nor derivable")
        # ``active_graph`` carries a level prefix for L2 ("L2:block_2"); strip it and fall
        # back instead of raising when the target no longer exists (a block deleted while
        # the inspector was showing it used to crash the next frame).
        graph_id = self.active_graph[3:] if self.active_graph.startswith("L2:") else self.active_graph
        sg = self.blueprint.subgraphs.get(graph_id)
        if sg is None:
            self.last_log = f"当前图 {self.active_graph} 不存在，已回到模型总览"
            self.active_graph = "root"
            return self.blueprint.graph
        return sg

    def add_node(self, node_type: NodeType, pos: tuple[float, float] = (320.0, 240.0)) -> str:
        if not self._is_l3_preview_active():
            self.history.push(self.blueprint)
        g = self._active_graph_obj()
        existing = {n.id for n in g.nodes}
        idx = 1
        while f"{node_type.lower()}_{idx}" in existing:
            idx += 1
        nid = f"{node_type.lower()}_{idx}"
        spec = NODE_REGISTRY[node_type]
        node = NodeDef(id=nid, type=node_type, params=dict(spec.default_params), position=pos)
        # RC1 B2: a newly added Repeat used to point at the empty/missing subgraph
        # name and could never be wired up on a blank project.  Auto-create a valid
        # block subgraph (and bind the node to it) instead of leaving it dangling.
        if node_type == "Repeat":
            target = str(node.params.get("subgraph", ""))
            if target not in self.blueprint.subgraphs:
                node.params["subgraph"] = self._register_block_subgraph()
        g.nodes.append(node)
        self.recompute()
        self.last_log = f"Added node: {nid} ({node_type})"
        return nid

    def delete_nodes(self, node_ids: list[str]) -> int:
        if not node_ids:
            return 0
        if not self._is_l3_preview_active():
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

    def add_edge(self, source: str, target: str) -> str | None:
        """Add one link, refusing a second producer for an already-fed input port.

        RC1 B4: the old helper accepted a duplicate target silently; codegen then
        kept only the last producer while the orphaned module was still built and
        counted.  A target endpoint is always an input port, so an existing edge
        with the same target is exactly the illegal case.  Returns the new edge id,
        or ``None`` (with an actionable ``last_log``) when the link was rejected.
        """
        g = self._active_graph_obj()
        existing_edge = next((e for e in g.edges if e.target == target), None)
        if existing_edge is not None:
            self.last_log = (
                f"已拒绝重复连线: 输入端口 {target} 已有来源 {existing_edge.source} "
                f"(duplicate input link rejected)"
            )
            return None
        if not self._is_l3_preview_active():
            self.history.push(self.blueprint)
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
        if not self._is_l3_preview_active():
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
        self.l3_previews.clear()
        self.recompute()
        self.last_log = "Undo"
        return True

    def redo(self) -> bool:
        nxt = self.history.redo(self.blueprint)
        if nxt is None:
            return False
        self.blueprint = nxt
        self.l3_previews.clear()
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
        """Load a ``.loom`` project.

        ``l3_graphs`` keys are part of the saved dict and are restored verbatim:
        new projects use fully-qualified keys (``"llama_block.attn"``) while old
        projects keep their legacy bare keys (``"attn"``).  Nothing is rewritten
        on load, so old checkpoints/projects stay loadable.
        """
        self.document_epoch += 1
        self.history.push(self.blueprint)
        self.blueprint = ArchBlueprint.model_validate_json(path.read_text(encoding="utf-8"))
        self.project_path = path
        self.dirty = False
        self.active_graph = "diagram"
        self.nav_stack = [("L0", "模型总览")]
        self.diagram_selected = None
        self.l3_previews.clear()
        self.reset_view()
        self.recompute()
        self.last_log = f"已打开工程: {path.name}"

    def auto_layout_active_graph(self, orientation: str = "horizontal") -> None:
        """Sugiyama layered DAG auto-layout with barycenter crossing reduction."""
        g = self._active_graph_obj()
        if not g.nodes:
            return
        is_preview = self._is_l3_preview_active()
        if not is_preview:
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

        self.dirty = self.dirty or not is_preview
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
        # absolute paths: the child runs with cwd=full_model, so a relative out_dir would
        # be resolved twice (".../full_model/build/.../model.py")
        out_dir = Path(out_dir).resolve()
        model_py = (out_dir / "full_model" / "model.py").resolve()
        # A large export legitimately needs a while to build its parameters (200 M params
        # on a cold file cache); 60 s was hit in the wild and the resulting
        # ``TimeoutExpired`` bubbled up and killed the UI.  Run it ourselves so a timeout
        # kills the child and becomes a readable log line instead of a traceback.
        timeout_s = 300
        proc = subprocess.Popen(
            [sys.executable, str(model_py), "--dry-run"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(out_dir / "full_model"),
        )
        try:
            output, _ = proc.communicate(timeout=timeout_s)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate()
            self.last_dry_run_ok = False
            self.last_log = (
                f"导出校验超时（>{timeout_s}s）：模型较大或首次加载较慢。"
                f"代码已写到 {out_dir}，可自行运行 `python full_model/model.py --dry-run` 复核。"
            )
            return self.last_log
        output = output or ""
        self.last_dry_run_ok = returncode == 0 and "DRY-RUN OK" in output
        self.last_log = output.strip() or f"Exit code: {returncode}"
        return self.last_log

    def wind_tunnel_blocker(self) -> str | None:
        """Reason the Wind Tunnel cannot run on this project, or ``None``.

        A materialized L3 graph may carry **literal** projection widths (that is what
        makes a node-level ``n_heads`` override exact for the full model).  The Wind
        Tunnel compiles a *scaled proxy*, where those literal widths do not match the
        proxy ``d_model``, so the proxy fails at the first matmul.  Rather than emit a
        confusing crash, the workflow is refused with an actionable message.
        """
        if not self.blueprint.l3_graphs:
            return None
        d_model = int(self.blueprint.global_config.d_model)
        for key, graph in self.blueprint.l3_graphs.items():
            for node in graph.nodes:
                for param in ("in_dim", "out_dim", "dim"):
                    value = node.params.get(param)
                    # Derived (parameter-equivalent) graphs use "$d_model"/"$kv_dim"
                    # strings, which scale with the proxy. A literal int cannot scale,
                    # so any literal width makes the proxy mis-shaped -> refuse.
                    if isinstance(value, int) and value > 0:
                        return (
                            f"无法运行风洞：已物化的 L3 图 `{key}` 使用了字面维度 "
                            f"{node.id}.{param}={value}（模型 d_model={d_model}）。"
                            "风洞会构建缩放代理模型，字面维度无法随之缩放，代理会在矩阵乘处失配。"
                            "请改用「导出代码」训练全尺寸模型，或删除该 L3 物化图。"
                        )
        return None

    def start_wind_tunnel_subprocess(self, out_dir: Path) -> None:
        import time
        from weasellm.main import export_blueprint

        from weasellm.runtime_caps import detect_compute_backend

        backend = detect_compute_backend()
        if not backend.wind_tunnel_available:
            # Lite build: the Wind Tunnel is an optional compute feature. Refuse clearly
            # instead of exporting and then failing to launch bench.py.
            self.last_log = (
                "风洞不可用：当前安装没有 PyTorch（Lite 发行版）。"
                + (f"原因：{backend.error}" if backend.error else "")
                + " 编辑、静态分析与导出不受影响；需要风洞请改用 Full 发行版。"
            )
            self.bench_eta_text = "风洞不可用（Lite 发行版）"
            return

        blocker = self.wind_tunnel_blocker()
        if blocker is not None:
            self.last_log = blocker
            self.bench_eta_text = "风洞未启动（见日志）"
            return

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
        # B9: a new run has not measured anything yet; never show a stale rate.
        self.mod_actual_rate = None
        self.wt_status = "live"
        self.wt_result = None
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
        self.wt_status = "idle" if self.bench_proc is None else "idle"
        if self.bench_proc is not None:
            self.bench_proc.terminate()
            self.bench_proc = None
            self.bench_eta_text = ""
            self.last_log = "风洞测试已手动中断。"

    @staticmethod
    def parse_mod_active_rate(text: str) -> float | None:
        """Extract the measured ``mod_active_rate=<float>`` from bench output.

        RC1 B9: bench.py already printed this number but nothing assigned it to
        ``state.mod_actual_rate``, so the ledger's ACTUAL cell could never leave
        "N/A".  Returns ``None`` when the run printed only ``N/A`` (no MoD wrapper).
        """
        import re

        for raw in re.findall(r"mod_active_rate=([0-9]*\.?[0-9]+)", text or ""):
            try:
                value = float(raw)
            except ValueError:
                continue
            if 0.0 <= value <= 1.0:
                return value
        return None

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
                if rec.get("event") == "summary":
                    self.wt_result = rec
                    continue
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
            # B9: capture the measured MoD activation rate so the ledger ACTUAL cell
            # reflects the run (stays None/“N/A” when the model has no MoD wrapper).
            measured = self.parse_mod_active_rate(out)
            if measured is not None:
                self.mod_actual_rate = measured
            self.last_log = raw_log if raw_log.startswith("[Smoke Test]") else f"[Smoke Test] {raw_log}"
            self.wt_status = "completed" if (self.bench_proc.returncode or 0) == 0 else "failed"
            self.bench_proc = None
            self.bench_eta_text = ""
            return True
        return False
