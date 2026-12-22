"""Application state and subprocess runner for WeaselLM UI (never imports torch)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from weasellm.compiler.dag import CompiledDAG, analyze_dag
from weasellm.compiler.proxy_scale import (
    BaselineSpec,
    ProxyGQARatioError,
    build_proxy_blueprint,
    normalized_proxy_scale,
    solve_analytical_baseline,
)
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import InferenceResult, infer_shapes_and_ledger
from weasellm.compiler.weight_binding import resolve_weight_bindings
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
from weasellm.registry.capabilities import combination_errors, unsupported_params
from weasellm.registry.nodes import NODE_REGISTRY, derive_model_semantics
from weasellm.schema import (
    ArchBlueprint,
    EdgeDef,
    NodeDef,
    NodeType,
    ParamValue,
    ProxyScaleLockError,
    SCHEMA_VERSION,
    SubgraphDef,
)
from weasellm.ui.history import UndoRedoStack
from weasellm.ui.viewport import Viewport

#: Scope label used for nodes that live directly in the root graph.
ROOT_SCOPE = "root"

# ---------------------------------------------------------------------------
# Wind-Tunnel lifecycle: a closed set of states, never a free-form string.
# ---------------------------------------------------------------------------
WT_IDLE = "IDLE"
WT_RUNNING = "RUNNING"
WT_COMPLETED = "COMPLETED"
WT_FAILED = "FAILED"
WT_CANCELLED = "CANCELLED"
WT_STATUSES = (WT_IDLE, WT_RUNNING, WT_COMPLETED, WT_FAILED, WT_CANCELLED)
#: Legacy lower-case spellings accepted on input (older sessions/tests).
WT_STATUS_ALIASES = {"idle": WT_IDLE, "live": WT_RUNNING, "completed": WT_COMPLETED, "failed": WT_FAILED, "cancelled": WT_CANCELLED}

#: Explicit execution controls (device/dtype) and comparison modes.
#: The UI never imports torch, so it offers the canonical device names and lets bench.py
#: validate the index against the devices that are really visible.
WT_DEVICE_CHOICES = ("auto", "cpu", *[f"cuda:{index}" for index in range(8)])
WT_DTYPE_CHOICES = ("fp32", "bf16", "fp16")
WT_COMPARE_MODES = ("body", "total", "flops")
WT_COMPARE_LABELS = {
    "body": "EQUAL BODY PARAMS",
    "total": "EQUAL TOTAL PARAMS",
    "flops": "EQUAL FLOPs",
}

#: Result artefacts written next to the exported bundle.
WIND_TUNNEL_LAST_RUN = "last_run.json"
WIND_TUNNEL_FIDELITY = "fidelity_report.json"

#: Provenance of ``AppState.wt_result``.  A result loaded from ``last_run.json`` is a
#: *previous* run and must never be presented as the run of this session.
WT_RESULT_DISK = "disk"
WT_RESULT_SESSION = "session"

#: Sibling folders that mark a directory as a *project package* (see
#: :meth:`AppState.save_project_package`).
PROJECT_PACKAGE_MARKERS = ("full_model", "wind_tunnel")


def project_package_dir(loom_path: Path) -> Path | None:
    """The project-package folder ``loom_path`` lives in, or ``None``.

    A package is ``<name>/<name>.loom`` beside the exported ``full_model/`` and
    ``wind_tunnel/`` folders.  Opening such a project must also point subsequent
    export / Wind-Tunnel runs at that folder, not at the default exports directory.
    """
    try:
        parent = Path(loom_path).expanduser().parent
        for marker in PROJECT_PACKAGE_MARKERS:
            if (parent / marker).is_dir():
                return parent
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def normalize_wt_status(status: str | None) -> str:
    """Map a (possibly legacy) status string onto the canonical lifecycle enum."""
    raw = str(status or "").strip()
    if raw in WT_STATUSES:
        return raw
    return WT_STATUS_ALIASES.get(raw.lower(), WT_IDLE)


def wind_tunnel_compare_label(mode: str | None) -> str:
    """Human label of the active comparison mode (shown in the panel and the JSON)."""
    return WT_COMPARE_LABELS.get(str(mode or "body"), WT_COMPARE_LABELS["body"])


def wind_tunnel_compare_mode_from_label(label: str | None) -> str:
    """Map a combo label (or raw mode name) back to a canonical compare mode.

    Accepts the exact labels above case-insensitively so a caller that fires the widget
    with ``"Equal FLOPs"`` (rather than the displayed uppercase text) still selects the
    intended mode instead of silently falling back to ``body``.
    """
    text = str(label or "").strip().lower()
    for mode, mode_label in WT_COMPARE_LABELS.items():
        if mode_label.strip().lower() == text:
            return mode
    for mode in WT_COMPARE_MODES:
        if mode == text:
            return mode
    return "body"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def wind_tunnel_failure_message(text: str | None) -> str | None:
    """The most actionable line of a failed run (names the bad tensor when present)."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for line in reversed(lines):
        low = line.lower()
        if "failed" in low or "non-finite" in low or "refused" in low or "error" in low:
            return line
    return lines[-1] if lines else None


def _ratio_text(n_heads: int, n_kv_heads: int) -> str:
    n_heads = max(1, int(n_heads))
    n_kv_heads = max(1, int(n_kv_heads))
    common = math.gcd(n_heads, n_kv_heads)
    return f"{n_heads // common}:{n_kv_heads // common}"


def _fidelity_row(key: str, label: str, before: str, after: str) -> dict:
    status = "PRESERVED" if before == after else "CHANGED"
    return {
        "key": key,
        "label": label,
        "status": status,
        "before": before,
        "after": after,
        "display": "PRESERVED" if status == "PRESERVED" else f"{before} → {after}",
    }


def _topology_signature(blueprint: ArchBlueprint) -> tuple:
    return (
        tuple(node.type for node in blueprint.graph.nodes),
        len(blueprint.graph.edges),
        tuple(
            (sg_id, tuple(node.type for node in sg.nodes), len(sg.edges))
            for sg_id, sg in sorted(blueprint.subgraphs.items())
        ),
    )


def _residual_signature(blueprint: ArchBlueprint) -> tuple[int, tuple[int, ...]]:
    root_adds = sum(1 for node in blueprint.graph.nodes if node.type == "Add")
    per_block: set[int] = set()
    for node in blueprint.graph.nodes:
        if node.type not in ("Repeat", "Loop"):
            continue
        subgraph = blueprint.subgraphs.get(str(node.params.get("subgraph", "")))
        if subgraph is not None:
            per_block.add(sum(1 for inner in subgraph.nodes if inner.type == "Add"))
    return root_adds, tuple(sorted(per_block))


def _depth_pair(blueprint: ArchBlueprint) -> tuple[int, int]:
    """``(physical, execution)`` residual depth from the compiler's own DAG analysis.

    Physical depth counts distinct block sets (a fully-tied loop is 1); execution depth
    counts block executions per forward (the same loop is ``times``).  Using
    ``analyze_dag`` here keeps the fidelity report and the ledger from disagreeing.
    """
    from weasellm.compiler.dag import analyze_dag

    dag = analyze_dag(blueprint)
    return int(dag.total_residual_layers), int(dag.execution_residual_layers)


def _binding_text(semantics) -> str:
    if not semantics.tied:
        return "unique"
    ties = sorted(f"{head}->{source}" for head, source in semantics.tie_map.items())
    return ("tied: " + ", ".join(ties)) if ties else "tied"


def build_proxy_fidelity_report(blueprint: ArchBlueprint) -> dict:
    """Compare the original architecture with the downscaled Wind-Tunnel proxy.

    Each axis is either ``PRESERVED`` or reported as ``before → after``.  Topology,
    residual wiring, head dim, GQA grouping, execution depth, vocabulary and weight
    binding are derived from the compiler's own resolved blueprints/semantics, so the
    report can never disagree with what codegen actually emits.
    """
    original = resolve_blueprint(blueprint, proxy=False).blueprint
    proxy = resolve_blueprint(build_proxy_blueprint(blueprint), proxy=False).blueprint
    original_sem = derive_model_semantics(
        original, binding_plan=resolve_weight_bindings(original)
    )
    proxy_sem = derive_model_semantics(proxy, binding_plan=resolve_weight_bindings(proxy))

    original_topology = _topology_signature(original)
    proxy_topology = _topology_signature(proxy)
    topology_before = (
        f"{len(original.graph.nodes)} root nodes / {len(original.graph.edges)} edges / "
        f"{len(original.subgraphs)} subgraphs"
    )
    topology_after = (
        f"{len(proxy.graph.nodes)} root nodes / {len(proxy.graph.edges)} edges / "
        f"{len(proxy.subgraphs)} subgraphs"
    )
    original_root_adds, original_per_block = _residual_signature(original)
    proxy_root_adds, proxy_per_block = _residual_signature(proxy)
    residual_before = f"{list(original_per_block)} per block, {original_root_adds} at root"
    residual_after = f"{list(proxy_per_block)} per block, {proxy_root_adds} at root"

    original_physical, original_execution = _depth_pair(original)
    proxy_physical, proxy_execution = _depth_pair(proxy)

    oc, pc = original.global_config, proxy.global_config
    rows = [
        _fidelity_row("topology", "Graph topology", topology_before, topology_after),
        _fidelity_row("residual", "Residual connections", residual_before, residual_after),
        _fidelity_row(
            "head_dim",
            "Head dim",
            str(int(oc.d_model) // max(1, int(oc.n_heads))),
            str(int(pc.d_model) // max(1, int(pc.n_heads))),
        ),
        _fidelity_row(
            "gqa",
            "GQA grouping",
            _ratio_text(oc.n_heads, oc.n_kv_heads),
            _ratio_text(pc.n_heads, pc.n_kv_heads),
        ),
        _fidelity_row(
            "physical_depth",
            "Physical depth",
            str(original_physical),
            str(proxy_physical),
        ),
        _fidelity_row(
            "depth",
            "Execution depth",
            str(original_execution),
            str(proxy_execution),
        ),
        _fidelity_row(
            "vocabulary", "Vocabulary", str(original_sem.vocab_size), str(proxy_sem.vocab_size)
        ),
        _fidelity_row(
            "binding", "Weight binding", _binding_text(original_sem), _binding_text(proxy_sem)
        ),
    ]
    notices: list[str] = []
    gqa_row = next(row for row in rows if row["key"] == "gqa")
    if gqa_row["status"] == "CHANGED":
        notices.append(
            f"GQA grouping changed {gqa_row['before']} → {gqa_row['after']}: the proxy shares "
            "key/value heads differently than the original architecture."
        )
    depth_row = next(row for row in rows if row["key"] == "depth")
    if depth_row["status"] == "CHANGED":
        notices.append(
            f"Execution depth changed {depth_row['before']} → {depth_row['after']}: the proxy "
            "executes fewer residual stages than the original architecture."
        )
    # ProxyScaleConfig.lock: pinned fields are reported explicitly (a locked run must never
    # look like an auto-scaled one).  With no locks the report carries a note instead of a
    # row, so the default fidelity schema is unchanged.
    locks = tuple(str(name) for name in oc.proxy_scale.lock)
    if locks:
        rows.append(
            {
                "key": "lock",
                "label": "Locked proxy fields",
                "status": "LOCKED",
                "before": "",
                "after": "",
                "display": "LOCKED: " + ", ".join(locks),
            }
        )
    report = {
        "event": "fidelity",
        "available": True,
        "generated_by": "weasellm.ui.state",
        "rows": rows,
        "notices": notices,
        "notice": " ".join(notices) if notices else None,
        "lock": list(locks),
        "lock_note": (
            None if locks else "LOCKED: none (all proxy fields auto-scaled)"
        ),
        "signatures": {
            "topology_preserved": original_topology == proxy_topology,
        },
    }
    return report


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
        #: Explicit tokenizer selection (never auto-detected).  ``bytes`` is the built-in
        #: UTF-8 byte tokenizer; any other value is a HuggingFace AutoTokenizer id/path.
        self.wt_tokenizer: str = "bytes"
        self.wt_max_tokens: int = 4096
        self.wt_seq_len: int = 128
        self.wt_seeds: str = "42,43"
        #: Explicit execution + comparison controls (the GUI passes these to bench.py).
        self.wt_device: str = "auto"
        self.wt_dtype: str = "fp32"
        self.wt_compare_mode: str = "body"
        self.wt_equal_tokens: bool = True
        #: Explicit opt-in to a deliberately non-causal project.  Defaults to False: the
        #: Wind Tunnel refuses such a project (it is not an autoregressive LM), and an
        #: opted-in run labels every result NON-CAUSAL and withholds the PPL.
        self.wt_allow_non_causal: bool = False
        self.last_dry_run_ok: bool = False
        #: Fast export is the default; ``--dry-run`` verification is explicit opt-in.
        self.export_verify: bool = False
        self.last_export_ok: bool = False
        self.project_path: Path | None = None
        #: Root of the lightweight multi-model Project that owns ``project_path``
        #: (``<root>/models/<name>.loom``).  ``None`` for a standalone ``.loom``.
        self.project_root: Path | None = None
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
        #: Per-layer measured rates (one per emitted MoDWrapper, graph order) and the
        #: full rows (target capacity + FLOPs effect) from the run's summary.
        self.mod_layer_rates: list[float] = []
        self.mod_layer_details: list[dict] = []
        # Wind Tunnel lifecycle + last summary, rendered by the results panel.
        self.wt_status: str = WT_IDLE
        self.wt_result: dict | None = None
        #: ``None`` (nothing shown), ``"session"`` (this run) or ``"disk"`` (last_run.json).
        self.wt_result_origin: str | None = None
        #: Timestamp of the previous run shown from disk (never of the current session).
        self.wt_result_loaded_at: str | None = None
        #: True when the disk record is the run this session already completed.
        self.wt_result_from_session: bool = False
        #: True once a wind-tunnel process has been started in this session.
        self.wt_session_started: bool = False
        self.wt_error: str | None = None
        self.wt_started_at: str | None = None
        self.wt_finished_at: str | None = None
        self.wt_duration_s: float | None = None
        self.wt_returncode: int | None = None
        self.wt_out_dir: Path | None = None
        self.wt_last_run_path: Path | None = None
        self._wt_started_perf: float = 0.0
        self._fidelity_cache: tuple[str, dict] | None = None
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
        active = str(self.active_graph or "")
        if not active.startswith("L3:"):
            return None
        subgraph_id, node_id = self._scope_for_key(active[3:])
        return self.materialize_l3_graph(subgraph_id, node_id)

    def active_l3_graph(self) -> SubgraphDef | None:
        """Return the graph the L3 view should render: custom graph or live preview."""
        active = str(self.active_graph or "")
        if not active.startswith("L3:"):
            return None
        key = active[3:]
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
        active = str(self.active_graph or "")
        if graph is None or active[3:] in self.blueprint.l3_graphs:
            return self.blueprint
        view = self.blueprint.model_copy(deep=False)
        view.l3_graphs = {**self.blueprint.l3_graphs, active[3:]: graph}
        return view

    def blueprint_for_graph(self, graph_key: str | None) -> ArchBlueprint:
        """Blueprint that owns ``graph_key``, injecting a derived L3 preview when needed.

        Unlike :meth:`view_blueprint` this is keyed on *the graph that was drawn*, not on
        the current ``active_graph``.  A breadcrumb jump changes navigation before the old
        canvas is persisted, so resolving by key keeps that drag sync pointed at the
        graph whose widgets are still live.  Unknown keys simply return the project
        blueprint (the caller's lookup is then a no-op).
        """
        if not isinstance(graph_key, str) or not graph_key.startswith("L3:"):
            return self.blueprint
        key = graph_key[3:]
        if key in self.blueprint.l3_graphs:
            return self.blueprint
        if graph_key == str(self.active_graph or ""):
            return self.view_blueprint()
        cached = self.l3_previews.get(key)
        if cached is None or cached[0] != blueprint_hash(self.blueprint):
            return self.blueprint
        view = self.blueprint.model_copy(deep=False)
        view.l3_graphs = {**self.blueprint.l3_graphs, key: cached[1]}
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
        active = str(self.active_graph or "")
        return active.startswith("L3:") and active[3:] not in self.blueprint.l3_graphs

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
        if str(p.get("mechanism", "sdpa")) == "linear" and str(p.get("attn_mode", "self")) == "cross":
            return (
                f"无法将 Attention {node.id} 转换为底层算子图：mechanism='linear' 只实现"
                "因果前缀扫描（自注意力），交叉注意力没有共享的位置轴。"
            )
        if str(p.get("mechanism", "sdpa")) == "linear" and float(p.get("attn_softcap", 0.0) or 0.0) != 0.0:
            return (
                f"无法将 Attention {node.id} 转换为底层算子图：mechanism='linear' 不支持"
                "attn_softcap（软截断是 softmax logits 的变换）。"
            )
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
            "mechanism": p.get("mechanism", "sdpa"),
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
                p_cur["mode"] = "stack"
                p_cur.pop("body_layers", None)
                p_cur.pop("loop_norm", None)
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
            schema_version=SCHEMA_VERSION,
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
        from weasellm.compiler.loop_semantics import node_loop_spec

        for node in self.blueprint.graph.nodes:
            if node.type == "Repeat":
                raw = node.params.get("times", n_layers)
                count = max(1, n_layers if raw == "$n_layers" else int(raw))
            else:
                # Loop controllers own no subgraph/layers; the body Repeat supplies them.
                continue
            if start < layer <= start + count:
                return str(node.params.get("subgraph", "")) or fallback
            start += count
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
        active = str(self.active_graph or "")
        if active in ("root", "diagram", ""):
            return self.blueprint.graph
        if active.startswith("L3:"):
            key = active[3:]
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
        # ``active_graph`` carries a level prefix for L2 ("L2:attn"): the suffix is the
        # *module node id*, not a subgraph id.  Looking it up directly in ``subgraphs``
        # used to miss every L2 module and reset ``active_graph`` to "root" (which also
        # broke the inspector's selected-node lookup at L2).  Resolve the module to the
        # subgraph that owns it, and only fall back when the graph really is gone
        # (e.g. the block was deleted while the inspector was showing it).
        is_l2 = active.startswith("L2:")
        graph_id = active[3:] if is_l2 else active
        sg = self.blueprint.subgraphs.get(graph_id)
        if sg is None and is_l2:
            # Prefer the enclosing L1 subgraph from the nav stack, then any subgraph
            # that contains the module node (covers a restored/legacy nav stack).
            owner_ids = [self._subgraph_id_from_nav()]
            owner_ids.extend(self.blueprint.subgraphs.keys())
            for owner_id in owner_ids:
                candidate = self.blueprint.subgraphs.get(owner_id) if owner_id else None
                if candidate is not None and any(n.id == graph_id for n in candidate.nodes):
                    sg = candidate
                    break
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
        # Loop is a pure controller: it owns no subgraph; its body is graph wiring.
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
        existing_edges = [e for e in g.edges if e.target == target]
        if existing_edges:
            # A loop body entry is the one documented two-producer input: the external
            # initial edge (pass 0) plus the Loop:state feedback edge.  Allow exactly
            # that pair; every other duplicate target is still refused.
            existing_edge = existing_edges[0]
            target_node = target.split(":", 1)[0]
            src_node = source.split(":", 1)[0]
            src_is_feedback = (
                src_node in {n.id for n in g.nodes if n.type == "Loop"}
                and source.endswith(":state")
            )
            existing_is_feedback = (
                existing_edge.source.split(":", 1)[0]
                in {n.id for n in g.nodes if n.type == "Loop"}
                and existing_edge.source.endswith(":state")
            )
            target_is_loop = any(n.id == target_node and n.type == "Loop" for n in g.nodes)
            allowed_loop_pair = (
                len(existing_edges) == 1
                and (src_is_feedback or existing_is_feedback)
                and not (src_is_feedback and existing_is_feedback)
                and not target_is_loop
            )
            if not allowed_loop_pair:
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
        # When the file lives in a lightweight Project's models/ folder, saving also
        # refreshes that model's entry in project.json (registering it if it was
        # dropped into models/ by hand).  Standalone .loom files keep working.
        try:
            from weasellm.project import Project

            project = Project.find_for_path(target)
        except Exception:  # noqa: BLE001 - a save must never fail because of the index
            project = None
        if project is not None:
            try:
                entry = project.model_for_path(target)
                if entry is None:
                    entry = project.register_model_file(target)
                else:
                    project.touch_model(entry.model_id)
                self.project_root = project.root
                self._remember_project_root(project.root)
            except Exception:  # noqa: BLE001 - keep the saved blueprint, report nothing
                self.project_root = project.root
        else:
            self.project_root = None
        self.dirty = False
        self.last_log = f"已保存工程: {target.name}"
        return target

    @staticmethod
    def _remember_project_root(root: Path) -> None:
        """Persist the last project env for the studio's file-dialog defaults."""
        try:
            from weasellm.ui import browser_state

            browser_state.remember_project_root(root)
        except Exception:  # noqa: BLE001 - a convenience, never fail save/load
            pass

    def save_project_package(self, loom_path: Path, package_dir: Path | None = None) -> Path:
        """Save the whole model as one project package folder.

        Layout written into ``package_dir`` (``<name>/`` by default)::

            <name>/<name>.loom        the editable project
            <name>/full_model/        generated model.py / config.json / trainer
            <name>/wind_tunnel/       proxy model + bench.py baseline
            <name>/architecture.json  the bundle manifest (for the exported code)
            <name>/requirements.txt

        The export is the *fast* export (``verify=False``): a save must never block
        on the 200 M-parameter ``--dry-run``.  This is the single implementation
        shared by the GUI save browser, the CLI and the tests; :meth:`save_loom`
        remains the single-file path used when the package checkbox is off.
        Returns the inner ``.loom`` path.
        """
        target = Path(loom_path)
        folder = Path(package_dir) if package_dir is not None else target.parent
        folder.mkdir(parents=True, exist_ok=True)
        if target.parent != folder:
            target = folder / target.name
        target.write_text(self.blueprint.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
        self.project_path = target
        self.export_dir = folder
        self.dirty = False
        try:
            self.export_code_subprocess(folder, verify=False)
        except Exception as exc:  # noqa: BLE001 - the .loom is saved; report the export
            self.last_log = f"已保存工程包: {folder}\n导出失败: {exc}"
            return target
        # Keep the "已保存工程包:" line first and exact; the export summary follows.
        self.last_log = f"已保存工程包: {folder}\n{self.last_log}"
        return target

    def load_loom(self, path: Path) -> None:
        """Load a ``.loom`` project.

        ``l3_graphs`` keys are part of the saved dict and are restored verbatim:
        new projects use fully-qualified keys (``"llama_block.attn"``) while old
        projects keep their legacy bare keys (``"attn"``).  Nothing is rewritten
        on load, so old checkpoints/projects stay loadable.

        When the file lives in a project package (siblings ``full_model/`` or
        ``wind_tunnel/``), ``export_dir`` follows it so later exports and Wind-Tunnel
        runs land inside the package; a plain ``.loom`` clears it back to the default.
        """
        self.document_epoch += 1
        self.history.push(self.blueprint)
        text = path.read_text(encoding="utf-8")
        payload = json.loads(text)
        raw = ArchBlueprint.model_validate_json(text)
        # Legacy operator parameters are migrated on load, with a visible message.  The
        # in-memory project is upgraded (a later save persists the migration); the file
        # on disk is never rewritten behind the user's back.
        from weasellm.compiler.migration import (
            migrate_legacy_blueprint,
            missing_schema_version_diagnostic,
        )

        self.blueprint, migrations = migrate_legacy_blueprint(raw)
        if isinstance(payload, dict) and "schema_version" not in payload:
            # Older files omitted the field entirely; the schema defaults it to the
            # current version, and the loader reports that as a migration.
            migrations.insert(0, missing_schema_version_diagnostic())
        self.project_path = path
        self.export_dir = project_package_dir(path)
        # A .loom under <project>/models/ belongs to a lightweight Project: remember
        # the project and make that model the project's current model.  A standalone
        # file clears the association again (projects are never required).
        try:
            from weasellm.project import Project

            project = Project.find_for_path(path)
        except Exception:  # noqa: BLE001 - loading a model must not fail on the index
            project = None
        if project is not None:
            try:
                entry = project.model_for_path(path)
                if entry is None:
                    entry = project.register_model_file(path)
                project.set_current(entry.model_id)
            except Exception:  # noqa: BLE001
                pass
            self.project_root = project.root
            self._remember_project_root(project.root)
        else:
            self.project_root = None
        self.dirty = False
        self.active_graph = "diagram"
        self.nav_stack = [("L0", "模型总览")]
        self.diagram_selected = None
        self.l3_previews.clear()
        self.reset_view()
        self.recompute()
        self.last_log = f"已打开工程: {path.name}" + (
            "\n迁移 / migrated:\n" + "\n".join(d.message for d in migrations)
            if migrations
            else ""
        )

    def auto_layout_active_graph(
        self,
        orientation: str = "horizontal",
        *,
        mode: str | None = None,
        selected_ids: list[str] | None = None,
    ) -> None:
        """Auto Layout V2 for the active canvas (layout metadata only).

        Modes: ``horizontal`` (L), ``vertical`` (Shift+L), ``semantic`` (G) and
        ``compact``.  Spacing comes from each node's real footprint (Repeat
        containers, label strip and measured live widget size included); long chains
        snake/wrap instead of becoming one unreadable line.  ``selected_ids`` lays
        out only the selected nodes (the rest keep their user-set positions).
        Only layout metadata (positions, per-graph layout mode, terminal port
        defaults for a full layout) changes - topology, params, weight bindings and
        execution semantics are untouched.  The whole operation is ONE undo entry.
        """
        from weasellm.ui.layout import LAYOUT_MODES, layered_layout

        wanted_mode = str(mode if mode is not None else orientation or "horizontal").strip().lower()
        if wanted_mode not in LAYOUT_MODES:
            wanted_mode = "horizontal"

        g = self._active_graph_obj()
        if not g.nodes:
            return
        selected = None if selected_ids is None else [str(nid) for nid in selected_ids]
        if selected is not None and not selected:
            return
        is_preview = self._is_l3_preview_active()

        # Real bounding boxes from the live canvas, when this graph has been painted.
        graph_key = "root" if self.active_graph in ("root", "diagram") else self.active_graph
        sizes: dict[str, tuple[float, float]] = {}
        try:
            from weasellm.ui import canvas as _canvas

            for (live_key, node_id), size in _canvas._LIVE_NODE_SIZES.items():
                if live_key == graph_key:
                    sizes[node_id] = size
        except Exception:  # noqa: BLE001 - layout must not depend on a live canvas
            sizes = {}

        result = layered_layout(
            g.nodes,
            g.edges,
            orientation=wanted_mode,
            mode=wanted_mode,
            selected_ids=selected,
            node_sizes=sizes,
        )
        if not result.positions:
            return
        if not is_preview:
            self.history.push(self.blueprint)  # exactly ONE undo entry for the layout
        for node in g.nodes:
            pos = result.positions.get(node.id)
            if pos is not None:
                node.position = (round(float(pos[0]), 1), round(float(pos[1]), 1))
        if hasattr(g, "layout_mode"):
            g.layout_mode = result.mode
        full_layout = selected is None or set(selected) >= {str(n.id) for n in g.nodes}
        if full_layout:
            # Terminal port nodes are draggable layout metadata too: let Auto Layout
            # re-frame them around the new drawing instead of stranding them far away.
            if hasattr(g, "port_positions"):
                g.port_positions = {}
            try:
                from weasellm.ui import canvas as _canvas

                _canvas._LIVE_PORT_POS.clear()
            except Exception:  # noqa: BLE001 - layout must not depend on a live canvas
                pass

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

        # A GQA ratio that cannot be represented by the proxy head count is refused
        # (never silently regrouped).  The full model stays usable; only the proxy
        # ledger / baseline are unavailable, and the reason is surfaced verbatim.
        try:
            proxy_bp = build_proxy_blueprint(self.blueprint)
        except ProxyGQARatioError as exc:
            self.inf_proxy = None
            self.baseline = None
            self.last_log = str(exc)
            return
        dag_proxy = analyze_dag(proxy_bp)
        self.inf_proxy = infer_shapes_and_ledger(proxy_bp, dag_proxy)
        self.baseline = solve_analytical_baseline(
            self.inf_proxy.ledger.active_body_params,
            self.inf_proxy.ledger.flops_per_token,
            proxy_bp,
        )

    def _project_export_context(self):
        """(Project, ModelEntry) when the open document belongs to a project."""
        if self.project_path is None:
            return None, None
        try:
            from weasellm.project import Project

            project = Project.find_for_path(self.project_path)
        except Exception:  # noqa: BLE001 - a broken index must not break exporting
            return None, None
        if project is None:
            return None, None
        try:
            entry = project.model_for_path(self.project_path)
        except Exception:  # noqa: BLE001
            entry = None
        if entry is None:
            return None, None
        return project, entry

    @staticmethod
    def _path_within(path: Path, parent: Path) -> bool:
        """True when ``path`` is ``parent`` or lives below it."""
        try:
            resolved = Path(path).resolve()
            root = Path(parent).resolve()
        except OSError:
            return False
        return resolved == root or root in resolved.parents

    def export_code_subprocess(self, out_dir: Path, verify: bool = False) -> str:
        """Export the bundle and return immediately.

        Exporting the code is cheap (well under a second for the shipped presets);
        the old default also spawned ``python full_model/model.py --dry-run`` (torch
        import + a 200 M-parameter build, up to a 300 s budget), which made the
        button feel stuck.  Verification is now explicit opt-in (``verify=True``)
        and reports its own honest timing.

        When the open document belongs to a lightweight Project, an export target
        inside ``<project>/exports/`` uses the flat project layout instead of
        writing the old bundle there; the verification bundle is cached under
        ``<project>/.weasellm/export_bundle/``.
        """
        from weasellm.main import export_blueprint

        start = time.perf_counter()
        migration_notes: list[str] = []
        project, entry = self._project_export_context()
        if project is not None and self._path_within(Path(out_dir), project.exports_dir):
            project.export_model(entry.model_id)
            export_s = time.perf_counter() - start
            self.export_dir = project.exports_dir
            self.last_export_ok = True
            self.last_dry_run_ok = False
            lines = [f"已导出到 {project.exports_dir}", f"导出完成 ({export_s:.1f} s)"]
            if verify:
                bundle_dir = project.bundle_dir
                export_blueprint(self.blueprint, bundle_dir, migration_log=migration_notes)
                lines.append(self._verify_export(bundle_dir))
            if migration_notes:
                lines.append("迁移 / migrated:")
                lines.extend(migration_notes)
            self.last_log = "\n".join(lines)
            return self.last_log
        export_blueprint(self.blueprint, out_dir, migration_log=migration_notes)
        export_s = time.perf_counter() - start
        target = Path(out_dir).resolve()
        self.last_export_ok = True
        self.last_dry_run_ok = False  # a fast export verifies nothing by default
        lines = [f"已导出到 {target}", f"导出完成 ({export_s:.1f} s)"]
        if migration_notes:
            # Surface the migration/warning text in the studio log, not only on stdout.
            lines.append("迁移 / migrated:")
            lines.extend(migration_notes)
        if verify:
            lines.append(self._verify_export(target))
        self.last_log = "\n".join(lines)
        return self.last_log

    def _verify_export(self, out_dir: Path) -> str:
        """Run the exported ``full_model/model.py --dry-run`` (explicit opt-in)."""
        out_dir = Path(out_dir).resolve()
        model_py = (out_dir / "full_model" / "model.py").resolve()
        # A large export legitimately needs a while to build its parameters (200 M params
        # on a cold file cache); 60 s was hit in the wild and the resulting
        # ``TimeoutExpired`` bubbled up and killed the UI.  Run it ourselves so a timeout
        # kills the child and becomes a readable log line instead of a traceback.
        timeout_s = 300
        start = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [sys.executable, str(model_py), "--dry-run"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(out_dir / "full_model"),
            )
        except OSError as exc:  # missing model.py / interpreter: a log line, never a crash
            self.last_dry_run_ok = False
            return f"导出校验未启动 ({time.perf_counter() - start:.1f} s): {exc}"
        try:
            output, _ = proc.communicate(timeout=timeout_s)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate()
            self.last_dry_run_ok = False
            return (
                f"导出校验超时（>{timeout_s}s）：模型较大或首次加载较慢。"
                f"代码已写到 {out_dir}，可自行运行 `python full_model/model.py --dry-run` 复核。"
            )
        verify_s = time.perf_counter() - start
        output = output or ""
        self.last_dry_run_ok = returncode == 0 and "DRY-RUN OK" in output
        verdict = "校验通过" if self.last_dry_run_ok else "校验失败"
        detail = output.strip() or f"Exit code: {returncode}"
        return f"{verdict} ({verify_s:.1f} s)\n{detail}"

    def run_dry_run_subprocess(self, out_dir: Path) -> str:
        """Export + verify (kept for callers/tests that explicitly want the dry-run)."""
        return self.export_code_subprocess(out_dir, verify=True)

    def unsupported_operator_configuration(
        self, blueprint: ArchBlueprint | None = None
    ) -> str | None:
        """Reason an operator parameter value cannot be exported, or ``None``.

        Same table the compiler uses (``weasellm.registry.capabilities``), so the GUI's
        refusal, the export refusal and the exported module's ``__init__`` guard agree
        on the parameter, the value, the supported set and the reason.  Both the full
        model and the Wind-Tunnel proxy are generated from this blueprint, so a value
        refused here is refused in both export paths.

        Display decorations are canonicalized first (``'ffn_only [EXPERIMENTAL]'`` ->
        ``'ffn_only'``), so a value set directly on a live in-memory blueprint is checked
        exactly like one recovered from a project file.
        """
        from weasellm.compiler.migration import canonicalize_legacy_blueprint

        source = self.blueprint if blueprint is None else blueprint
        source, _ = canonicalize_legacy_blueprint(source)
        graphs: list[tuple[str | None, list]] = [(None, source.graph.nodes)]
        graphs.extend((sg_id, sg.nodes) for sg_id, sg in source.subgraphs.items())
        graphs.extend(
            (f"L3:{l3_id}", sg.nodes) for l3_id, sg in source.l3_graphs.items()
        )
        problems: list[str] = []
        for scope, nodes in graphs:
            for node in nodes:
                for parameter, value, row in unsupported_params(node.type, node.params):
                    where = f"@{scope}" if scope is not None else ""
                    problems.append(
                        f"  - {node.type} `{node.id}`{where}: {parameter}={value!r} "
                        f"[{row.status.value}] Reason: {row.reason}"
                    )
                for issue in combination_errors(
                    node.type, node.params, node_id=node.id, subgraph_id=scope
                ):
                    problems.append(f"  - {issue.message}")
        if not problems:
            return None
        return (
            "无法运行风洞：算子配置未实现（导出会拒绝该配置，不会静默替换成别的算子）"
            " / Wind Tunnel refused: unimplemented operator configuration\n"
            + "\n".join(problems)
        )

    def non_causal_findings(self, blueprint: ArchBlueprint | None = None) -> list[dict[str, str]]:
        """Deliberately non-causal operator selections in the current blueprint."""
        from weasellm.compiler.codegen import non_causal_findings
        from weasellm.compiler.migration import canonicalize_legacy_blueprint

        source = self.blueprint if blueprint is None else blueprint
        source, _ = canonicalize_legacy_blueprint(source)
        return non_causal_findings(source)

    def non_causal_configuration(self, blueprint: ArchBlueprint | None = None) -> str | None:
        """Reason the project is not an autoregressive LM, or ``None`` if it is causal."""
        findings = self.non_causal_findings(blueprint)
        if not findings:
            return None
        lines = [
            f"  - {item['type']} `{item['node']}` @{item['scope']}: "
            f"{item['parameter']}={item['value']!r} — {item['reason']}"
            for item in findings
        ]
        return (
            "风洞默认拒绝非因果算子：它们不是自回归语言模型，PPL 不可比。"
            " / Wind Tunnel refused: the project contains deliberately non-causal "
            "operator(s), so an autoregressive PPL comparison is not meaningful.\n"
            + "\n".join(lines)
            + "\n启用「允许非因果实验」可显式运行：结果会标注 NON-CAUSAL 并隐藏 PPL。"
            " / Enable 'Allow non-causal experiment' to run it explicitly; every result "
            "is then labelled NON-CAUSAL and the PPL is withheld."
        )

    def wind_tunnel_blocker(self) -> str | None:
        """Reason the Wind Tunnel cannot run on this project, or ``None``.

        A materialized L3 graph may carry **literal** projection widths (that is what
        makes a node-level ``n_heads`` override exact for the full model).  The Wind
        Tunnel compiles a *scaled proxy*, where those literal widths do not match the
        proxy ``d_model``, so the proxy fails at the first matmul.  Rather than emit a
        confusing crash, the workflow is refused with an actionable message.

        The proxy also refuses to change the model's GQA grouping: if the original
        ratio cannot be expressed with the configured proxy head count, the run is
        refused here with the same diagnostic the compiler raises.

        Finally, an operator configuration the code generator cannot honour is refused
        with the capability registry's own reason: the proxy is generated by the same
        ``generate_pytorch`` as the full model, so it would fail the export too.  Saying
        so here (instead of spawning a subprocess that dies) keeps the two paths in
        agreement.
        """
        # A GUI display label set directly in memory must be canonicalized before every
        # check below (and before the export that follows), never treated as unknown.
        from weasellm.compiler.migration import canonicalize_legacy_blueprint

        blueprint, _ = canonicalize_legacy_blueprint(self.blueprint)
        unsupported = self.unsupported_operator_configuration(blueprint)
        if unsupported:
            return unsupported
        # A leaky Mixture-of-Depths router is a *training* defect, not a design choice:
        # the Wind Tunnel trains, so 'legacy' is refused here unconditionally (no opt-in).
        from weasellm.compiler.codegen import mod_causality_findings

        leaky = mod_causality_findings(blueprint)
        if leaky:
            lines = [
                f"  - {item['type']} `{item['node']}` @{item['scope']}: "
                f"{item['parameter']}={item['value']!r} — {item['reason']}"
                for item in leaky
            ]
            return (
                "无法运行风洞：Mixture-of-Depths 的 routing_mode='legacy' 会在训练中泄漏未来 token"
                " / Wind Tunnel refused: leaky Mixture-of-Depths routing\n"
                + "\n".join(lines)
                + "\n改为 routing_mode='causal_threshold'（新模型默认值）后再训练。"
                " / Use routing_mode='causal_threshold' (the default for new models) to train."
            )
        # Non-causal operators are allowed in design/export, but the Wind Tunnel is an
        # autoregressive comparison: refuse unless the experiment was explicitly opted in.
        non_causal = self.non_causal_configuration(blueprint)
        if non_causal and not self.wt_allow_non_causal:
            return non_causal
        try:
            normalized_proxy_scale(blueprint)
        except (ProxyGQARatioError, ProxyScaleLockError) as exc:
            return f"无法运行风洞：{exc}"
        if not blueprint.l3_graphs:
            return None
        d_model = int(blueprint.global_config.d_model)
        for key, graph in blueprint.l3_graphs.items():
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

    # ------------------------------------------------------------------
    # Wind Tunnel: explicit execution controls, results file, lifecycle
    # ------------------------------------------------------------------
    def proxy_fidelity_report(self) -> dict:
        """Original-vs-proxy fidelity rows for the current blueprint (cached by hash)."""
        stamp = blueprint_hash(self.blueprint)
        if self._fidelity_cache is not None and self._fidelity_cache[0] == stamp:
            return self._fidelity_cache[1]
        try:
            report = build_proxy_fidelity_report(self.blueprint)
        except ProxyGQARatioError as exc:
            report = {
                "event": "fidelity",
                "available": False,
                "generated_by": "weasellm.ui.state",
                "rows": [],
                "notices": [str(exc)],
                "notice": str(exc),
                "signatures": {},
            }
        self._fidelity_cache = (stamp, report)
        return report

    def _wind_tunnel_results_payload(self, status: str) -> dict:
        """Machine-readable Wind-Tunnel results record (status is a closed enum)."""
        summary = self.wt_result
        execution = (summary or {}).get("execution") or None
        try:
            fidelity = self.proxy_fidelity_report()
        except Exception:  # noqa: BLE001 - a report failure must not hide the run result
            fidelity = None
        mode = (summary or {}).get("mode") or ("synthetic" if self.wt_synthetic else "real_corpus")
        compare_mode = (summary or {}).get("compare_mode") or self.wt_compare_mode
        # NON-CAUSAL labelling is part of the persisted record, not only of the panel:
        # a result file must never be read as an autoregressive LM comparison later.
        summary_non_causal = (summary or {}).get("non_causal")
        if isinstance(summary_non_causal, dict):
            non_causal = dict(summary_non_causal)
        else:
            findings = self.non_causal_findings()
            non_causal = {
                "active": bool(findings),
                "label": "NON-CAUSAL" if findings else None,
                "reasons": findings,
                "val_ppl_comparable": not findings,
                "note": (
                    "The project contains a deliberately non-causal operator; the "
                    "autoregressive PPL is not comparable and is withheld."
                    if findings
                    else None
                ),
            }
        return {
            "schema_version": 1,
            "status": normalize_wt_status(status),
            "mode": mode,
            "compare_mode": compare_mode,
            "compare_label": (summary or {}).get("compare_label") or wind_tunnel_compare_label(compare_mode),
            "causal": bool((summary or {}).get("causal", not non_causal.get("active"))),
            "non_causal_label": non_causal.get("label"),
            "non_causal": non_causal,
            # Per-layer measured Mixture-of-Depths activation + its compute effect.  The
            # target capacity is kept *next to* (not instead of) the measured rate: with
            # causal_threshold a target of 50% can produce 3.125%-98.4375% per layer.
            "mod_activation": self._mod_activation_payload(summary),
            "equal_tokens": bool((summary or {}).get("equal_tokens", self.wt_equal_tokens)),
            "controls": {
                "device": self.wt_device,
                "dtype": self.wt_dtype,
                "compare_mode": self.wt_compare_mode,
                "equal_tokens": bool(self.wt_equal_tokens),
                "tokenizer": self.wt_tokenizer,
                "allow_non_causal": bool(self.wt_allow_non_causal),
            },
            "execution": execution,
            "started_at": self.wt_started_at,
            "finished_at": self.wt_finished_at,
            "duration_s": self.wt_duration_s,
            "returncode": self.wt_returncode,
            "summary": summary,
            "fidelity": fidelity,
            "error": self.wt_error,
            "log_path": str(self.bench_log_path) if self.bench_log_path is not None else None,
        }

    def _mod_activation_payload(self, summary: dict | None) -> dict:
        """Per-layer MoD activation record for ``last_run.json``.

        Source of truth is the run's own summary (written by bench.py from the model's
        measured masks).  When an older run has no ``mod`` block but this session parsed
        the per-layer stdout line, those rates are reported with ``source="stdout"``;
        a run without any MoD wrapper reports ``active: false``.
        """
        block = (summary or {}).get("mod")
        if isinstance(block, dict) and block.get("per_layer"):
            payload = dict(block)
            payload["source"] = "bench_summary"
            payload["active"] = True
            return payload
        if self.mod_layer_rates:
            return {
                "active": True,
                "source": "stdout",
                "routing_mode": None,
                "per_layer": list(self.mod_layer_details)
                or [{"name": f"layer {i + 1}", "actual_rate": r} for i, r in enumerate(self.mod_layer_rates)],
                "mean_actual_rate": sum(self.mod_layer_rates) / len(self.mod_layer_rates),
                "mean_target_capacity": None,
                "target_to_actual_ratio": None,
                "compute_effect": None,
                "caveat": (
                    "Target capacity is a schedule knob, not the compute ratio; each layer's "
                    "rate is measured independently."
                ),
            }
        return {
            "active": False,
            "source": None,
            "per_layer": [],
            "mean_actual_rate": None,
            "mean_target_capacity": None,
            "target_to_actual_ratio": None,
            "compute_effect": None,
            "caveat": (
                "No Mixture-of-Depths wrapper in this run; target capacity and measured "
                "activation are both N/A."
            ),
        }

    def write_wind_tunnel_results(self, status: str | None = None) -> Path | None:
        """Write the results file next to the bundle (``wind_tunnel/last_run.json``)."""
        if self.bench_log_path is None:
            return None
        path = self.bench_log_path.parent / WIND_TUNNEL_LAST_RUN
        payload = self._wind_tunnel_results_payload(status or self.wt_status)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - never take the UI down for a report file
            self.last_log = f"风洞结果文件写入失败: {exc}"
            return None
        self.wt_last_run_path = path
        return path

    def load_last_wind_tunnel_results(self, out_dir: Path | None = None) -> dict | None:
        """Load a *previous* run from ``wind_tunnel/last_run.json`` (never this run).

        The persisted file is the only place a previous session's numbers survive, so
        they are tagged ``WT_RESULT_DISK``: the panel must label them as "last run
        (loaded from disk)" instead of presenting them as the current run.  The
        summary may come from an older schema (no ``execution`` block); it is loaded
        as-is rather than dropped, but it can never acquire session provenance.
        """
        path: Path | None
        if out_dir is not None:
            path = Path(out_dir) / "wind_tunnel" / WIND_TUNNEL_LAST_RUN
        else:
            path = self.wt_last_run_path
        if path is None or not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - a corrupt file must not kill the panel
            self.last_log = f"无法读取上次风洞结果: {exc}"
            return None
        if not isinstance(payload, dict):
            return None
        summary = payload.get("summary")
        if not isinstance(summary, dict) or not summary:
            # Pre-RC2 files stored the summary fields at the top level; accept them but
            # only when they actually contain a result (not just a status record).
            summary = payload if any(
                key in payload for key in ("models", "execution", "val_loss", "mode")
            ) else None
        if not summary:
            return None
        self.wt_last_run_path = path
        self.wt_out_dir = path.parent.parent
        self.wt_result = summary
        self.wt_result_origin = WT_RESULT_DISK
        # Per-layer MoD numbers travel with the persisted record (never only in stdout).
        mod_block = payload.get("mod_activation")
        if isinstance(mod_block, dict) and mod_block.get("per_layer"):
            self.mod_layer_details = list(mod_block["per_layer"])
            rates = [
                float(row.get("actual_rate", 0.0))
                for row in mod_block["per_layer"]
                if isinstance(row, dict)
            ]
            if rates:
                self.mod_layer_rates = rates
                self.mod_actual_rate = sum(rates) / len(rates)
        loaded_at = payload.get("finished_at") or payload.get("started_at")
        if not loaded_at:
            try:
                loaded_at = datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).astimezone().isoformat(timespec="seconds")
            except OSError:  # pragma: no cover - file vanished between read and stat
                loaded_at = None
        self.wt_result_loaded_at = str(loaded_at) if loaded_at else None
        self.wt_result_from_session = bool(
            self.wt_session_started
            and self.wt_finished_at
            and self.wt_result_loaded_at
            and self.wt_result_loaded_at == str(self.wt_finished_at)
        )
        return summary

    def refuse_wind_tunnel(self, message: str, out_dir: Path | None = None,
                           eta: str = "风洞未启动（见日志）") -> None:
        """Record a refused start visibly: FAILED + reason, never a silent IDLE.

        Any previous result is cleared first; a stale ``last_run.json`` may then be
        loaded back **labelled as a previous run**, so the panel shows why nothing
        happened *and* which older numbers it is displaying.
        """
        self.wt_status = WT_FAILED
        self.wt_error = str(message)
        self.last_log = str(message)
        self.bench_eta_text = eta
        self.wt_result = None
        self.wt_result_origin = None
        self.wt_result_loaded_at = None
        self.wt_result_from_session = False
        if out_dir is not None:
            self.load_last_wind_tunnel_results(out_dir)

    def start_wind_tunnel_subprocess(self, out_dir: Path) -> None:
        from weasellm.main import export_blueprint

        from weasellm.runtime_caps import detect_compute_backend

        # The Wind Tunnel needs the bundle (proxy model + bench.py), but inside a
        # project it must live in the hidden cache - never in the flat exports/.
        project, _entry = self._project_export_context()
        if project is not None and self._path_within(Path(out_dir), project.exports_dir):
            out_dir = project.bundle_dir

        backend = detect_compute_backend()
        if not backend.wind_tunnel_available:
            # Lite build: the Wind Tunnel is an optional compute feature. Refuse clearly
            # instead of exporting and then failing to launch bench.py.
            self.refuse_wind_tunnel(
                "风洞不可用：当前安装没有 PyTorch（Lite 发行版）。"
                + (f"原因：{backend.error}" if backend.error else "")
                + " 编辑、静态分析与导出不受影响；需要风洞请改用 Full 发行版。",
                out_dir,
                eta="风洞不可用（Lite 发行版）",
            )
            return

        blocker = self.wind_tunnel_blocker()
        if blocker is not None:
            self.refuse_wind_tunnel(blocker, out_dir)
            return

        # Explicit tokenizer selection only: a real corpus without one is refused with
        # instructions instead of silently guessing what the machine has installed.
        tokenizer = self.wt_tokenizer.strip()
        if not self.wt_synthetic and not tokenizer:
            self.refuse_wind_tunnel(
                "风洞未启动：未选择分词器。请在 Tokenizer 字段填写显式分词器"
                "（如 bytes，或 HuggingFace AutoTokenizer 名称/路径），"
                "不会根据已安装的包自动选择。",
                out_dir,
                eta="风洞未启动（未选择分词器）",
            )
            return

        export_blueprint(self.blueprint, out_dir)
        wt_dir = out_dir / "wind_tunnel"
        bench_py = wt_dir / "bench.py"
        if not bench_py.is_file():
            self.refuse_wind_tunnel(
                f"风洞未启动：导出包缺少 bench.py（{bench_py}）。请重新导出代码后再试。",
                out_dir,
            )
            return
        log_path = wt_dir / "bench_log.jsonl"
        if log_path.exists():
            log_path.unlink()
        self.bench_log_path = log_path
        self.wt_out_dir = out_dir
        self.wt_last_run_path = wt_dir / WIND_TUNNEL_LAST_RUN
        self.bench_start_time = time.perf_counter()
        self._wt_started_perf = self.bench_start_time
        seeds_list = [s.strip() for s in self.wt_seeds.split(",") if s.strip()] or ["42", "43"]
        steps_per_seed = max(1, int(self.wt_max_tokens) // (4 * max(1, int(self.wt_seq_len))))
        self.bench_total_steps = len(seeds_list) * steps_per_seed
        self.bench_eta_text = "[Smoke Test] 风洞启动中，预计约 5-15 秒..." if self.wt_synthetic else "风洞启动中..."
        # B9: a new run has not measured anything yet; never show a stale rate.
        self.mod_actual_rate = None
        self.mod_layer_rates = []
        self.mod_layer_details = []
        self.wt_status = WT_RUNNING
        self.wt_result = None
        self.wt_result_origin = None
        self.wt_result_loaded_at = None
        self.wt_result_from_session = False
        self.wt_error = None
        self.wt_returncode = None
        self.wt_started_at = _now_iso()
        self.wt_finished_at = None
        self.wt_duration_s = None
        self.proxy_steps.clear()
        self.proxy_losses.clear()
        self.base_steps.clear()
        self.base_losses.clear()
        compare_mode = self.wt_compare_mode if self.wt_compare_mode in WT_COMPARE_MODES else "body"
        dtype = self.wt_dtype if self.wt_dtype in WT_DTYPE_CHOICES else "fp32"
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
            "--device",
            self.wt_device or "auto",
            "--dtype",
            dtype,
            "--compare-mode",
            compare_mode,
            "--fidelity-report",
            str(wt_dir / WIND_TUNNEL_FIDELITY),
        ]
        cmd.append("--equal-tokens" if self.wt_equal_tokens else "--no-equal-tokens")
        if self.wt_allow_non_causal:
            cmd.append("--allow-non-causal")
        if self.wt_synthetic:
            cmd.append("--synthetic")
        if self.wt_dataset.strip():
            cmd.extend(["--dataset", self.wt_dataset.strip()])
        if self.wt_dataset_file.strip():
            cmd.extend(["--dataset_file", self.wt_dataset_file.strip()])
        if tokenizer:
            cmd.extend(["--tokenizer", tokenizer])
        try:
            self.bench_proc = subprocess.Popen(
                cmd,
                cwd=str(wt_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except OSError as exc:
            # e.g. bench.py disappeared or the interpreter cannot be spawned: make it a
            # visible FAILED refusal instead of an exception from a button callback.
            self.bench_log_path = None
            self.refuse_wind_tunnel(f"风洞启动失败：{exc}", out_dir)
            return
        self.wt_session_started = True
        self.last_log = self.bench_eta_text
        self.write_wind_tunnel_results(WT_RUNNING)

    def stop_wind_tunnel_subprocess(self) -> None:
        """Stop the run and record it as CANCELLED (never silently as 'idle')."""
        proc = self.bench_proc
        if proc is None:
            if self.wt_status == WT_RUNNING:
                self.wt_status = WT_CANCELLED
                self.wt_finished_at = _now_iso()
                self.write_wind_tunnel_results(WT_CANCELLED)
            return
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 - already gone / terminate raced with exit
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self.bench_proc = None
        self.wt_status = WT_CANCELLED
        self.wt_error = "cancelled by user"
        self.wt_returncode = proc.returncode
        self.wt_finished_at = _now_iso()
        if self._wt_started_perf:
            self.wt_duration_s = max(0.0, time.perf_counter() - self._wt_started_perf)
        self.bench_eta_text = ""
        self.last_log = "风洞测试已手动中断 (CANCELLED)."
        self.write_wind_tunnel_results(WT_CANCELLED)

    @staticmethod
    def parse_mod_active_rate(text: str) -> float | None:
        """Extract the measured ``mod_active_rate=<float>`` from bench output.

        RC1 B9: bench.py already printed this number but nothing assigned it to
        ``state.mod_actual_rate``, so the ledger's ACTUAL cell could never leave
        "N/A".  Returns ``None`` when the run printed only ``N/A`` (no MoD wrapper).
        """
        for raw in re.findall(r"mod_active_rate=([0-9]*\.?[0-9]+)", text or ""):
            try:
                value = float(raw)
            except ValueError:
                continue
            if 0.0 <= value <= 1.0:
                return value
        return None

    @staticmethod
    def parse_mod_layer_rates(text: str) -> list[float]:
        """Per-layer measured activation rates from ``mod_layer_rates=a,b,c``.

        With ``causal_threshold`` every token is gated independently, so a single
        aggregate rate hides layers that route 3% and layers that route 98%.  The bench
        prints one rate per emitted MoDWrapper; the panel shows all of them.
        """
        match = re.search(r"mod_layer_rates=([0-9.,eE+-]+)", text or "")
        if match is None:
            return []
        rates: list[float] = []
        for raw in match.group(1).split(","):
            try:
                value = float(raw)
            except ValueError:
                continue
            if 0.0 <= value <= 1.0:
                rates.append(value)
        return rates

    def poll_wind_tunnel(self, force: bool = False) -> bool:
        # Only ingest the log while a run is actually active.  After a refusal (Lite,
        # L3 literal dims, missing tokenizer/bench.py) no run exists, so re-reading a
        # leftover ``bench_log.jsonl`` would resurrect a previous run's summary and the
        # panel would show old numbers as if they were current.  ``force`` is for a
        # driver that launched bench.py itself and wants to ingest its log.
        active = force or self.bench_proc is not None or normalize_wt_status(self.wt_status) == WT_RUNNING
        if active and self.bench_log_path is not None and self.bench_log_path.exists():
            lines = self.bench_log_path.read_text(encoding="utf-8").splitlines()
            self.proxy_steps.clear()
            self.proxy_losses.clear()
            self.base_steps.clear()
            self.base_losses.clear()
            for ln in lines:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except ValueError:
                    # A partially flushed line: never take the UI down mid-run.
                    continue
                if rec.get("event") == "summary":
                    self.wt_result = rec
                    self.wt_result_origin = WT_RESULT_SESSION
                    self.wt_result_loaded_at = None
                    self.wt_result_from_session = False
                    mod_block = rec.get("mod") or {}
                    if isinstance(mod_block, dict) and mod_block.get("per_layer"):
                        self.mod_layer_details = list(mod_block["per_layer"])
                        self.mod_layer_rates = [
                            float(row.get("actual_rate", 0.0))
                            for row in mod_block["per_layer"]
                            if isinstance(row, dict)
                        ]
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
            # reflects the run (stays None/"N/A" when the model has no MoD wrapper).
            measured = self.parse_mod_active_rate(out)
            if measured is not None:
                self.mod_actual_rate = measured
            layer_rates = self.parse_mod_layer_rates(out)
            if layer_rates:
                # Keep the per-layer numbers even when the run wrote no JSONL summary
                # (the aggregate is still shown, the breakdown is not lost).
                self.mod_layer_rates = layer_rates
                if not self.mod_layer_details:
                    self.mod_layer_details = [
                        {"name": f"layer {i + 1}", "actual_rate": rate}
                        for i, rate in enumerate(layer_rates)
                    ]
            self.last_log = raw_log if raw_log.startswith("[Smoke Test]") else f"[Smoke Test] {raw_log}"
            returncode = int(self.bench_proc.returncode or 0)
            self.wt_returncode = returncode
            self.wt_finished_at = _now_iso()
            if self._wt_started_perf:
                self.wt_duration_s = max(0.0, time.perf_counter() - self._wt_started_perf)
            if returncode == 0 and self.wt_result is not None:
                self.wt_status = WT_COMPLETED
                self.wt_error = None
            elif returncode == 0:
                self.wt_status = WT_FAILED
                self.wt_error = "bench.py exited 0 but wrote no summary record"
            else:
                self.wt_status = WT_FAILED
                self.wt_error = wind_tunnel_failure_message(out) or (
                    f"bench.py exited with code {returncode}"
                )
            self.bench_proc = None
            self.bench_eta_text = ""
            self.write_wind_tunnel_results()
            return True
        return False
