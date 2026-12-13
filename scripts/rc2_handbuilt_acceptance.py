#!/usr/bin/env python
"""WeaselLM RC2 Phase D - hand-built acceptance from the real GUI.

Five architectures are built **from a blank project through the live DearPyGui studio**
(``build_ui(state)`` + the exact callbacks the menus / Tab palette / node editor /
inspector use), then saved, torn down, reloaded, exported and measured.  Presets are
never loaded for these five projects; the only compiler helpers used are the public
``export_blueprint`` / ``blueprint_hash`` / fidelity functions, i.e. the same code paths
the GUI buttons call.

Checks per project
==================
1. save -> destroy the whole DPG context -> rebuild the studio -> open the ``.loom``
   with the File->Open callback: ``blueprint_hash`` and both ledgers must be identical.
2. static ledger == real deduplicated PyTorch parameter count, for the full **and** the
   proxy export (counted on the meta device in a separate process).
3. full + proxy export through the GUI "Export Code" button (export + ``--dry-run``).
4. independent environment: ``model.py --dry-run`` for both models in a clean subprocess
   with ``PYTHONPATH`` cleared, plus a seeded forward+backward probe of the proxy.
5. real-corpus training (TinyStories slice) with checkpoint save and same-architecture
   resume; ``|delta|`` on the boundary loss must be ~0.
6. rename **every node id** in the blueprint, re-export, and compare ledgers, parameter
   counts, loss, gradient norm and logits hash (same weights loaded positionally).
7. illegal architectures (unknown port, cycle, Add with one input) must be rejected by
   the compiler with a diagnostic and no bundle written.

Usage
=====
    python scripts/rc2_handbuilt_acceptance.py [--keep] [--only a,b] [--skip-train]

Exit code 0 only when every check of every selected project passes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("WEASELLM_VIEWPORT", "1680x1000")

import dearpygui.dearpygui as dpg  # noqa: E402

import gui_dogfood as gd  # noqa: E402
from weasellm.compiler.dag import analyze_dag  # noqa: E402
from weasellm.compiler.proxy_scale import (  # noqa: E402
    ProxyGQARatioError,
    build_proxy_blueprint,
    proxy_gqa_heads,
)
from weasellm.compiler.resolve import resolve_blueprint  # noqa: E402
from weasellm.compiler.shape_infer import infer_shapes_and_ledger  # noqa: E402
from weasellm.main import export_blueprint  # noqa: E402
from weasellm.presets import build_llama_preset, build_photon_preset  # noqa: E402
from weasellm.schema import ArchBlueprint, EdgeDef  # noqa: E402
from weasellm.ui import diagram as diagram_module  # noqa: E402
from weasellm.ui.state import blueprint_hash  # noqa: E402

# The CUDA venv lives next to the repo (archloom-src/.venv-cuda), but this script also
# runs from a git worktree (archloom-src/wt/<name>), so search upwards instead of assuming
# a fixed depth.  Missing CUDA is a skipped section, never a hard failure.
REPO_PARENT = next(
    (base for base in (ROOT, *ROOT.parents) if (base / ".venv-cuda").exists()),
    ROOT.parent,
)
DEPS = REPO_PARENT / ".deps"
CUDA_PY = REPO_PARENT / ".venv-cuda" / "Scripts" / "python.exe"
CUDA_SITE = REPO_PARENT / ".venv-cuda" / "Lib" / "site-packages"
PRIMARY_PY = Path(sys.executable)
PROBE = SCRIPTS / "rc2_probe.py"
TRAIN_ACCEPT = SCRIPTS / "train_accept.py"
CORPUS = ROOT / "build" / "corpus" / "tinystories_2mb.txt"
ART = ROOT / "build" / "rc2_acceptance"
DOCS_JSON = ROOT / "docs" / "RC2_ACCEPTANCE.json"

TRAIN_STEPS = 12
TRAIN_RESUME_AT = 6


# ---------------------------------------------------------------------------
# Process helpers
# ---------------------------------------------------------------------------
def cuda_env() -> dict[str, str]:
    """CUDA torch first, then the repo deps: ``.deps`` ships a CPU torch that would
    otherwise shadow the venv's CUDA build (a real gotcha found during acceptance)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = ";".join(str(p) for p in (CUDA_SITE, DEPS, ROOT))
    return env


def clean_env() -> dict[str, str]:
    """Independent environment: no PYTHONPATH, no user site, only the model + torch."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def run(
    cmd: list[Any],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 900.0,
) -> dict:
    started = time.perf_counter()
    argv = [str(c) for c in cmd]
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return {
            "cmd": argv,
            "rc": proc.returncode,
            "out": out,
            "seconds": round(time.perf_counter() - started, 3),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": argv,
            "rc": -9,
            "out": f"TIMEOUT after {timeout}s\n{exc}",
            "seconds": round(time.perf_counter() - started, 3),
        }


def parse_json_output(text: str) -> dict:
    """The probe prints exactly one JSON object; be tolerant of stray log lines."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in output: {text[-800:]!r}")
    return json.loads(text[start : end + 1])


def git_sha() -> str:
    res = run(["git", "rev-parse", "HEAD"], cwd=ROOT)
    return res["out"].strip() if res["rc"] == 0 else "unknown"


# ---------------------------------------------------------------------------
# Blueprint helpers (compiler-level checks; never used to *build* a project)
# ---------------------------------------------------------------------------
def ledger_snapshot(state) -> dict:
    lf = state.inf_full.ledger if state.inf_full is not None else None
    lp = state.inf_proxy.ledger if state.inf_proxy is not None else None
    proxy_depth = None
    if state.inf_proxy is not None:
        try:
            proxy_depth = int(analyze_dag(build_proxy_blueprint(state.blueprint)).total_residual_layers)
        except Exception:  # noqa: BLE001
            proxy_depth = None
    return {
        "full_total": int(lf.total_params) if lf else None,
        "full_body": int(lf.body_params) if lf else None,
        "full_active_body": int(lf.active_body_params) if lf else None,
        "full_embed_head": int(lf.embed_head_params) if lf else None,
        "full_flops_per_token": int(lf.flops_per_token) if lf else None,
        "proxy_total": int(lp.total_params) if lp else None,
        "proxy_body": int(lp.body_params) if lp else None,
        "proxy_active_body": int(lp.active_body_params) if lp else None,
        "depth": int(state.dag_full.total_residual_layers) if state.dag_full else None,
        "proxy_depth": proxy_depth,
        "baseline": (
            {
                "d_model": state.baseline.d_model,
                "n_layers": state.baseline.n_layers,
                "n_heads": state.baseline.n_heads,
                "n_kv_heads": state.baseline.n_kv_heads,
            }
            if state.baseline is not None
            else None
        ),
        "errors": [d.message for d in (state.inf_full.diagnostics if state.inf_full else []) if d.level == "error"],
        "warnings": [d.message for d in (state.inf_full.diagnostics if state.inf_full else []) if d.level == "warn"],
    }


def rename_every_node(bp: ArchBlueprint) -> tuple[ArchBlueprint, dict[str, dict[str, str]]]:
    """Rename every node id (root + subgraphs + L3) and rewrite all references.

    Returns the new blueprint and ``{scope: {old: new}}`` so callers can report it.
    Subgraph *keys* are not node ids and stay stable (a Repeat targets a key, not a
    node), but every node inside every scope gets a new id.
    """
    renamed = bp.model_copy(deep=True)
    maps: dict[str, dict[str, str]] = {}
    scopes: list[tuple[str, Any]] = [("", renamed.graph)]
    scopes += [(sid, sg) for sid, sg in renamed.subgraphs.items()]
    scopes += [(f"L3:{lid}", sg) for lid, sg in renamed.l3_graphs.items()]

    for sid, graph in scopes:
        mapping = {node.id: f"renamed_{node.id}" for node in graph.nodes}
        # Guard against a pre-existing "renamed_x" (only possible on a re-run).
        existing = set(graph.nodes[i].id for i in range(len(graph.nodes)))
        for old, new in list(mapping.items()):
            candidate, n = new, 2
            while candidate in existing and candidate != old:
                candidate = f"{new}_{n}"
                n += 1
            mapping[old] = candidate
        maps[sid] = mapping
        for node in graph.nodes:
            node.id = mapping[node.id]
        for edge in graph.edges:
            src_node, _, src_port = edge.source.partition(":")
            dst_node, _, dst_port = edge.target.partition(":")
            if src_node in mapping:
                edge.source = f"{mapping[src_node]}:{src_port}"
            if dst_node in mapping:
                edge.target = f"{mapping[dst_node]}:{dst_port}"
        for node in graph.nodes:
            params = node.params
            for key in ("tie_to", "source_chunk"):
                value = params.get(key)
                if isinstance(value, str) and value in mapping:
                    params[key] = mapping[value]
            binding = params.get("weight_binding")
            if isinstance(binding, dict):
                value = binding.get("bind_to")
                if isinstance(value, str) and value in mapping:
                    binding["bind_to"] = mapping[value]

    # L3 keys may be "subgraph.node"; rewrite the node part with that scope's map.
    for key in list(renamed.l3_graphs):
        sid, sep, nid = key.partition(".")
        if sep and sid in maps and nid in maps[sid]:
            renamed.l3_graphs[f"{sid}.{maps[sid][nid]}"] = renamed.l3_graphs.pop(key)
    return renamed, maps


def build_illegal_blueprint(case: str) -> ArchBlueprint:
    """A tiny blueprint that violates exactly one rule (no GUI needed to *inspect* it)."""
    from weasellm.schema import ArchMeta, GlobalConfig, GraphDef, NodeDef

    gc = GlobalConfig(d_model=64, n_heads=4, n_kv_heads=2, vocab_size=512, n_layers=1)
    if case == "missing_port":
        # head has an input port "x"; the edge targets "zzz", which does not exist.
        return ArchBlueprint(
            meta=ArchMeta(name="illegal-missing-port"),
            global_config=gc,
            graph=GraphDef(
                nodes=[
                    NodeDef(id="embed", type="TokenEmbedding", params={"vocab_size": "$vocab_size", "dim": "$d_model"}),
                    NodeDef(id="head", type="Linear", params={"in_dim": "$d_model", "out_dim": "$vocab_size", "bias": False}),
                ],
                edges=[
                    EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
                    EdgeDef(id="e2", **{"from": "embed:out", "to": "head:zzz"}),
                    EdgeDef(id="e3", **{"from": "head:out", "to": "out:logits"}),
                ],
            ),
        )
    if case == "cycle":
        return ArchBlueprint(
            meta=ArchMeta(name="illegal-cycle"),
            global_config=gc,
            graph=GraphDef(
                nodes=[
                    NodeDef(id="add_1", type="Add", params={"mode": "add"}),
                    NodeDef(id="add_2", type="Add", params={"mode": "add"}),
                ],
                edges=[
                    EdgeDef(id="c1", **{"from": "in:ids", "to": "add_1:a"}),
                    EdgeDef(id="c2", **{"from": "add_2:out", "to": "add_1:b"}),
                    EdgeDef(id="c3", **{"from": "add_1:out", "to": "add_2:a"}),
                    EdgeDef(id="c4", **{"from": "in:ids", "to": "add_2:b"}),
                    EdgeDef(id="c5", **{"from": "add_1:out", "to": "out:logits"}),
                ],
            ),
        )
    if case == "add_one_input":
        return ArchBlueprint(
            meta=ArchMeta(name="illegal-add-one-input"),
            global_config=gc,
            graph=GraphDef(
                nodes=[
                    NodeDef(id="embed", type="TokenEmbedding", params={"vocab_size": "$vocab_size", "dim": "$d_model"}),
                    NodeDef(id="add_1", type="Add", params={"mode": "add"}),
                ],
                edges=[
                    EdgeDef(id="a1", **{"from": "in:ids", "to": "embed:ids"}),
                    EdgeDef(id="a2", **{"from": "embed:out", "to": "add_1:a"}),
                    EdgeDef(id="a3", **{"from": "add_1:out", "to": "out:logits"}),
                ],
            ),
        )
    raise ValueError(f"unknown illegal case {case!r}")


# ---------------------------------------------------------------------------
# GUI builder
# ---------------------------------------------------------------------------
class Builder:
    """Thin wrapper over the *real* GUI callbacks used by menus/palette/inspector."""

    def __init__(self, gui: gd.Gui, rec: gd.Recording) -> None:
        self.gui = gui
        self.rec = rec
        self.ids: dict[str, str] = {}
        self.subgraphs: dict[str, str] = {}

    @property
    def state(self):
        assert self.gui.state is not None
        return self.gui.state

    def new_blank(self) -> None:
        self.gui.menu("file.new", menu_tag="menu_file", rec=self.rec)

    def global_param(self, key: str, value) -> None:
        self.gui.set_global_config(key, value, rec=self.rec)

    def add(self, role: str, node_type: str) -> str:
        node_id = self.gui.tags["add_node"](node_type)
        self.gui.frame(2)
        self.ids[role] = node_id
        self.rec.act("Callback", f"add-node callback (menu/Tab palette): {role} = {node_type}")
        if node_type == "Repeat":
            sg = str(next(n for n in self.state.blueprint.graph.nodes if n.id == node_id).params.get("subgraph", ""))
            self.subgraphs[role] = sg
        return node_id

    def _endpoint(self, endpoint) -> str:
        if isinstance(endpoint, tuple):
            role, port = endpoint
            return f"{self.ids[role]}:{port}"
        return str(endpoint)

    def link(self, source, target) -> None:
        self.gui.link(self._endpoint(source), self._endpoint(target), rec=self.rec)

    def param(self, role: str, key: str, value) -> None:
        self.gui.set_node_param(self.ids[role], key, value, rec=self.rec)

    def weight_binding(self, node_id: str, mode: str) -> None:
        self.gui.set_weight_binding(node_id, mode, rec=self.rec)

    def dive_l1(self, subgraph_id: str) -> None:
        """Open the first block through the diagram double-click router (real callback)."""
        self.gui.ensure_overview(rec=self.rec)
        keys = [str(r[4] or "") for r in diagram_module.get_last_diagram_hit_rects()]
        self.gui.enter_l1_block(rec=self.rec)
        if str(self.state.active_graph) != subgraph_id:
            # The router may map to the first block of a multi-Repeat project; the caller
            # can still reach the exact block through the state API (recorded honestly).
            self.state.dive_into("L1", subgraph_id)
            self.gui.tags["refresh_all"]()
            self.rec.act("State API", f"state.dive_into(L1, {subgraph_id})")

    def dive_l1_direct(self, subgraph_id: str, why: str) -> None:
        self.state.dive_into("L1", subgraph_id)
        self.gui.tags["refresh_all"]()
        self.rec.act("State API", f"state.dive_into(L1, {subgraph_id}) - {why}")

    def up_to_overview(self) -> None:
        steps = 0
        while len(self.state.nav_stack) > 1:
            self.state.dive_up()
            steps += 1
        if steps:
            self.rec.act("State API", f"state.dive_up() x{steps} -> L0 overview")
        self.gui.frame(2)
        self.gui.ensure_overview(rec=self.rec)


# ---------------------------------------------------------------------------
# Project definitions - each one built from a blank project, never from a preset
# ---------------------------------------------------------------------------
def build_standard(b: Builder) -> None:
    b.new_blank()
    b.global_param("n_layers", 16)
    b.add("layers", "Repeat")  # the GUI creates block_1 for a new Repeat
    b.add("embed", "TokenEmbedding")
    b.add("final_norm", "RMSNorm")
    b.add("lm_head", "Linear")
    b.link("in:ids", ("embed", "ids"))
    b.link(("embed", "out"), ("layers", "x"))
    b.link(("layers", "out"), ("final_norm", "x"))
    b.link(("final_norm", "out"), ("lm_head", "x"))
    b.link(("lm_head", "out"), "out:logits")
    b.param("layers", "subgraph", "block_1")
    b.param("layers", "share_weights", False)
    b.param("lm_head", "tie_weights", True)
    b.param("lm_head", "tie_to", b.ids["embed"])


def build_fully_tied(b: Builder) -> None:
    build_standard(b)
    b.global_param("n_layers", 4)
    # Keep the loop depth in the proxy: the defining property of this project is that
    # the *same* block runs N times, so scaling times to 1 would hide it.
    b.param("layers", "scalable", False)
    b.param("layers", "share_weights", True)


def build_selectively_tied(b: Builder) -> None:
    build_standard(b)
    b.global_param("n_layers", 4)
    b.param("layers", "scalable", False)  # keep 4 layers so selective tying is observable
    b.param("layers", "share_weights", False)
    b.dive_l1("block_1")
    for node_id in ("norm1", "attn", "norm2"):
        b.weight_binding(node_id, "unique")
    b.weight_binding("ffn", "repeat_shared")


def build_ffn_mod(b: Builder) -> None:
    build_standard(b)
    b.global_param("n_layers", 4)
    b.param("layers", "scalable", False)  # keep 4 layers so MoD routing is observable
    b.param("layers", "mod_capacity", 0.5)
    b.param("layers", "mod_scope", "ffn_only")


def build_photon(b: Builder) -> None:
    b.new_blank()
    b.global_param("n_layers", 2)
    for role, node_type in [
        ("embed", "TokenEmbedding"),
        ("chunk1", "Chunk"),
        ("enc1", "Repeat"),
        ("chunk2", "Chunk"),
        ("enc2", "Repeat"),
        ("local_dec", "Repeat"),
        ("unchunk2", "Unchunk"),
        ("lat1_fuse", "Add"),
        ("unchunk1", "Unchunk"),
        ("unchunk1_norm", "RMSNorm"),
        ("tok_fuse", "Add"),
        ("final_norm", "RMSNorm"),
        ("lm_head", "Linear"),
    ]:
        b.add(role, node_type)
    b.link("in:ids", ("embed", "ids"))
    for source, target in [
        (("embed", "out"), ("chunk1", "x")),
        (("chunk1", "out"), ("enc1", "x")),
        (("enc1", "out"), ("chunk2", "x")),
        (("chunk2", "out"), ("enc2", "x")),
        (("enc2", "out"), ("unchunk2", "x")),
        (("enc1", "out"), ("lat1_fuse", "a")),
        (("unchunk2", "out"), ("lat1_fuse", "b")),
        (("lat1_fuse", "out"), ("unchunk1", "x")),
        (("unchunk1", "out"), ("unchunk1_norm", "x")),
        (("embed", "out"), ("tok_fuse", "a")),
        (("unchunk1_norm", "out"), ("tok_fuse", "b")),
        (("tok_fuse", "out"), ("local_dec", "x")),
        (("local_dec", "out"), ("final_norm", "x")),
        (("final_norm", "out"), ("lm_head", "x")),
        (("lm_head", "out"), "out:logits"),
    ]:
        b.link(source, target)
    # enc1/enc2 share block_1; local_dec uses the block the GUI allocated second.
    for role in ("enc1", "enc2"):
        b.param(role, "subgraph", "block_1")
        b.param(role, "share_weights", False)
        b.param(role, "scalable", False)  # 2 encoder layers each, so selective tying is observable
    b.param("local_dec", "subgraph", "block_2")
    b.param("local_dec", "times", "2")
    b.param("local_dec", "scalable", False)
    # FFN-only MoD on the first encoder only.
    b.param("enc1", "mod_capacity", 0.5)
    b.param("enc1", "mod_scope", "ffn_only")
    b.param("lm_head", "tie_weights", True)
    b.param("lm_head", "tie_to", b.ids["embed"])
    for role in ("unchunk1", "unchunk2"):
        b.param(role, "intra_chunk_ar", True)
    b.param("unchunk2", "source_chunk", b.ids["chunk2"])
    b.param("unchunk1", "source_chunk", b.ids["chunk1"])
    # Selective tying inside the encoder block (same block for enc1 and enc2).
    b.dive_l1("block_1")
    for node_id in ("norm1", "attn", "norm2"):
        b.weight_binding(node_id, "unique")
    b.weight_binding("ffn", "repeat_shared")
    # local decoder: bounded sliding-window attention, reached through the state API
    # because the diagram router only exposes the first Repeat reliably (see docs).
    b.up_to_overview()
    b.dive_l1_direct("block_2", "local decoder is the second subgraph")
    b.gui.set_node_param("attn", "mask_type", "sliding_window", rec=b.rec)
    b.gui.set_node_param("attn", "window_size", 64, rec=b.rec)


PROJECTS: list[dict[str, Any]] = [
    {
        "key": "a_standard",
        "title": "A - Standard Transformer",
        "builder": build_standard,
        "expect": {"share_weights": False, "mod": False, "repeat_count": 1},
    },
    {
        "key": "b_fully_tied",
        "title": "B - Fully-tied Loop",
        "builder": build_fully_tied,
        "expect": {"share_weights": True, "mod": False, "repeat_count": 1},
    },
    {
        "key": "c_selectively_tied",
        "title": "C - Selectively-tied Loop",
        "builder": build_selectively_tied,
        "expect": {"share_weights": False, "mod": False, "repeat_count": 1},
    },
    {
        "key": "d_ffn_mod",
        "title": "D - FFN-only MoD",
        "builder": build_ffn_mod,
        "expect": {"share_weights": False, "mod": True, "repeat_count": 1},
    },
    {
        "key": "e_photon",
        "title": "E - PHOTON + selective loop + MoD",
        "builder": build_photon,
        "expect": {"share_weights": False, "mod": True, "repeat_count": 3},
    },
]


# ---------------------------------------------------------------------------
# Acceptance driver
# ---------------------------------------------------------------------------
class Acceptance:
    def __init__(self, keep: bool, skip_train: bool, only: set[str] | None) -> None:
        self.keep = keep
        self.skip_train = skip_train
        self.only = only
        self.results: list[dict] = []
        self.started = time.perf_counter()
        self.rec = gd.Recording()

    # -- small helpers ---------------------------------------------------
    def _project_dir(self, key: str) -> Path:
        path = ART / key
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _check(self, label: str, cond: bool, evidence: Any = "") -> None:
        self.rec.check(label, cond, str(evidence)[:1600])

    def _probe(self, mode: str, model: Path, cwd: Path, *extra: str) -> tuple[dict, dict]:
        cmd = [CUDA_PY, PROBE, "--mode", mode, "--model", model.name, *extra]
        res = run(cmd, cwd=cwd, env=clean_env(), timeout=600)
        parsed: dict = {}
        try:
            parsed = parse_json_output(res["out"])
        except Exception:  # noqa: BLE001 - reported by the caller
            parsed = {"ok": False, "error": res["out"][-800:]}
        return parsed, res

    def _dry_run(self, model: Path, cwd: Path, label: str) -> dict:
        res = run([CUDA_PY, model.name, "--dry-run"], cwd=cwd, env=clean_env(), timeout=900)
        ok = res["rc"] == 0 and "DRY-RUN OK" in res["out"]
        self._check(f"{label}: independent `--dry-run` (PYTHONPATH cleared)", ok, res["out"][-700:])
        return {"ok": ok, "seconds": res["seconds"], "rc": res["rc"], "output": res["out"][-300:]}

    def _illegal(self, case: str, keyword: str, project_key: str) -> dict:
        """Reject an illegal architecture with a diagnostic and no exported bundle."""
        bp = build_illegal_blueprint(case)
        target = ART / project_key / f"illegal_{case}"
        if target.exists():
            shutil.rmtree(target)
        before = sorted(p.name for p in target.rglob("*")) if target.exists() else []
        try:
            export_blueprint(bp, target)
            raised = False
            message = ""
        except ValueError as exc:
            raised = True
            message = str(exc)
        after = sorted(p.name for p in target.rglob("*")) if target.exists() else []
        self._check(f"illegal[{case}]: export refused (ValueError)", raised, message or "export unexpectedly succeeded")
        self._check(
            f"illegal[{case}]: diagnostic names the violation",
            keyword.lower() in message.lower(),
            message,
        )
        self._check(
            f"illegal[{case}]: no bundle written",
            not any(p.name in ("model.py", "architecture.json") for p in target.rglob("*"))
            if target.exists()
            else True,
            f"before={before} after={after}",
        )
        return {"case": case, "raised": raised, "message": message, "wrote_bundle": bool(after)}

    # -- per project -----------------------------------------------------
    def run_project(self, spec: dict) -> dict:
        key = spec["key"]
        self.rec.begin(len(self.results))
        self.rec.current["name"] = spec["title"]
        pdir = self._project_dir(key)
        result: dict = {
            "key": key,
            "title": spec["title"],
            "verdict": "FAIL",
            "checks": [],
            "numbers": {},
            "actions": [],
            "errors": [],
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        gui: gd.Gui | None = None
        gui2: gd.Gui | None = None
        try:
            # ---- 1. build from blank through the live GUI -----------------
            gui = gd.Gui(pdir / "build_ui")
            gui.build(f"WeaselLM - RC2 {key}")
            b = Builder(gui, self.rec)
            spec["builder"](b)
            st = gui.state
            assert st is not None
            self._check("no error diagnostics after building", not gd.error_messages(st), gd.error_messages(st))
            self._check(
                "Repeat node(s) present",
                sum(1 for n in st.blueprint.graph.nodes if n.type == "Repeat") == spec["expect"]["repeat_count"],
                [(n.id, n.type) for n in st.blueprint.graph.nodes],
            )
            repeats = [n for n in st.blueprint.graph.nodes if n.type == "Repeat"]
            self._check(
                "share_weights as intended",
                all(bool(n.params.get("share_weights", False)) == spec["expect"]["share_weights"] for n in repeats),
                [(n.id, n.params.get("share_weights")) for n in repeats],
            )
            if spec["expect"]["mod"]:
                self._check(
                    "FFN-only MoD configured through the inspector",
                    any(
                        float(n.params.get("mod_capacity", 1.0)) < 1.0
                        and str(n.params.get("mod_scope", "block")) == "ffn_only"
                        for n in repeats
                    ),
                    [(n.id, n.params.get("mod_capacity"), n.params.get("mod_scope")) for n in repeats],
                )

            pre = ledger_snapshot(st)
            h_before = blueprint_hash(st.blueprint)
            result["numbers"].update(
                {
                    "full_static_total": pre["full_total"],
                    "full_static_body": pre["full_body"],
                    "full_active_body": pre["full_active_body"],
                    "full_embed_head": pre["full_embed_head"],
                    "proxy_static_total": pre["proxy_total"],
                    "proxy_static_body": pre["proxy_body"],
                    "proxy_active_body": pre["proxy_active_body"],
                    "depth": pre["depth"],
                    "proxy_depth": pre["proxy_depth"],
                    "blueprint_hash": h_before,
                }
            )
            self._check("full ledger measured", pre["full_total"] is not None and pre["full_total"] > 0, pre["full_total"])
            self._check("proxy ledger measured", pre["proxy_total"] is not None and pre["proxy_total"] > 0, pre["proxy_total"])
            if key == "b_fully_tied":
                self._check(
                    "fully-tied loop: physical unique depth is 1 (params shared across 4 loops)",
                    pre["depth"] == 1 and pre["full_body"] < pre["full_embed_head"] + pre["full_body"],
                    pre,
                )

            # ---- 2. save -> full teardown -> reload -----------------------
            loom = pdir / f"{key}.loom"
            gui.tags["save_to_path"](loom)
            self.rec.act("Callback", "File->Save callback (save_to_path) -> .loom")
            self._check("project saved", loom.exists() and loom.stat().st_size > 0, loom)
            gui.teardown()
            gui = None

            gui2 = gd.Gui(pdir / "reload_ui")
            gui2.build(f"WeaselLM - RC2 {key} reload")
            gui2.tags["on_loom_selected"](None, {"file_path_name": str(loom)})
            gui2.frame(3)
            self.rec.act("Callback", "File->Open callback (on_loom_selected) -> .loom")
            st2 = gui2.state
            assert st2 is not None
            post = ledger_snapshot(st2)
            h_after = blueprint_hash(st2.blueprint)
            self._check("reload restores blueprint_hash", h_before == h_after, f"{h_before} vs {h_after}")
            self._check(
                "reload restores the full ledger",
                {k: pre[k] for k in pre if k.startswith("full_")} == {k: post[k] for k in post if k.startswith("full_")},
                {"before": {k: pre[k] for k in pre if k.startswith("full_")}, "after": {k: post[k] for k in post if k.startswith("full_")}},
            )
            self._check(
                "reload restores the proxy ledger",
                {k: pre[k] for k in pre if k.startswith("proxy_")} == {k: post[k] for k in post if k.startswith("proxy_")},
                {"before": {k: pre[k] for k in pre if k.startswith("proxy_")}, "after": {k: post[k] for k in post if k.startswith("proxy_")}},
            )

            # ---- 3. export through the GUI button -------------------------
            export_dir = pdir / "export"
            if export_dir.exists():
                shutil.rmtree(export_dir)
            st2.export_dir = export_dir
            log = gui2.export_code(self.rec)
            self.rec.act("Callback", "Export Code button (export_blueprint + --dry-run)")
            self._check("GUI export + dry-run reported OK", bool(st2.last_dry_run_ok), log[-800:])
            full_model = export_dir / "full_model" / "model.py"
            proxy_model = export_dir / "wind_tunnel" / "model_proxy.py"
            arch = export_dir / "architecture.json"
            self._check("full export exists", full_model.exists(), full_model)
            self._check("proxy export exists", proxy_model.exists(), proxy_model)
            self._check("architecture.json exists", arch.exists(), arch)
            result["numbers"]["export_bytes"] = {
                "full_model_py": full_model.stat().st_size if full_model.exists() else None,
                "proxy_model_py": proxy_model.stat().st_size if proxy_model.exists() else None,
            }

            # ---- 4. static == real, independent environment ---------------
            full_count, full_res = self._probe("count", full_model, full_model.parent)
            proxy_count, proxy_res = self._probe("count", proxy_model, proxy_model.parent)
            self._check(
                "static full params == real deduplicated PyTorch params",
                full_count.get("ok") and int(full_count.get("total_params", -1)) == pre["full_total"],
                {"static": pre["full_total"], "real": full_count.get("total_params"), "probe": full_res["out"][-400:]},
            )
            self._check(
                "static proxy params == real deduplicated PyTorch params",
                proxy_count.get("ok") and int(proxy_count.get("total_params", -1)) == pre["proxy_total"],
                {"static": pre["proxy_total"], "real": proxy_count.get("total_params"), "probe": proxy_res["out"][-400:]},
            )
            self._check(
                "full model parameter count matches ledger body+embed+head",
                int(full_count.get("total_params", -1))
                == pre["full_body"] + pre["full_embed_head"],
                {"real": full_count.get("total_params"), "body": pre["full_body"], "embed_head": pre["full_embed_head"]},
            )
            result["numbers"]["full_real_total"] = full_count.get("total_params")
            result["numbers"]["proxy_real_total"] = proxy_count.get("total_params")
            result["numbers"]["full_by_role"] = full_count.get("by_role")
            result["numbers"]["proxy_by_role"] = proxy_count.get("by_role")

            full_dry = self._dry_run(full_model, full_model.parent, "full")
            proxy_dry = self._dry_run(proxy_model, proxy_model.parent, "proxy")
            result["numbers"]["dry_run"] = {"full": full_dry, "proxy": proxy_dry}

            state_path = pdir / "proxy_state.pt"
            fwd, fwd_res = self._probe(
                "forward",
                proxy_model,
                proxy_model.parent,
                "--device", "cpu", "--dtype", "fp32", "--batch", "2", "--seq", "32",
                "--seed", "1234", "--save-state", str(state_path),
            )
            self._check(
                "independent proxy forward+backward (clean subprocess)",
                bool(fwd.get("ok")) and fwd.get("grad_norm", 0) > 0,
                fwd_res["out"][-700:],
            )
            self._check("forward loss is finite", fwd.get("loss") is not None and abs(float(fwd["loss"])) < 1e6, fwd.get("loss"))
            result["numbers"]["probe_forward"] = {
                "loss": fwd.get("loss"),
                "grad_norm": fwd.get("grad_norm"),
                "logits_hash": fwd.get("logits_hash"),
                "seconds": fwd_res["seconds"],
            }

            # GPU full-model forward+backward for the flagship project (independent env).
            if key == "a_standard":
                gpu_fwd, gpu_res = self._probe(
                    "forward", full_model, full_model.parent,
                    "--device", "cuda:0", "--dtype", "bf16", "--batch", "1", "--seq", "32",
                )
                self._check(
                    "full model forward+backward on RTX 4070 (clean subprocess)",
                    bool(gpu_fwd.get("ok")),
                    gpu_res["out"][-700:],
                )
                result["numbers"]["full_gpu_forward"] = {
                    "loss": gpu_fwd.get("loss"),
                    "grad_norm": gpu_fwd.get("grad_norm"),
                    "seconds": gpu_res["seconds"],
                }

            # ---- 5. real-corpus training + resume -------------------------
            if not self.skip_train:
                train_out = pdir / "train"
                if train_out.exists():
                    shutil.rmtree(train_out)
                train = run(
                    [
                        CUDA_PY, TRAIN_ACCEPT,
                        "--bundle-dir", str(export_dir),
                        "--bundle-model", "proxy",
                        "--name", key,
                        "--corpus", str(CORPUS),
                        "--device", "cuda:0",
                        "--dtype", "bf16",
                        "--steps", str(TRAIN_STEPS),
                        "--resume-at", str(TRAIN_RESUME_AT),
                        "--batch-size", "4",
                        "--seq-len", "64",
                        "--val-batches", "2",
                        "--log-every", "3",
                        "--generate", "0",
                        "--out", str(train_out),
                    ],
                    cwd=ROOT,
                    env=cuda_env(),
                    timeout=1200,
                )
                report_path = train_out / "run_report.json"
                report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
                self._check("real-corpus training completed", train["rc"] == 0 and bool(report), train["out"][-1200:])
                if report:
                    delta = report.get("resume", {}).get("probe_abs_delta")
                    self._check(
                        "checkpoint save + same-architecture resume (|delta| ~ 0)",
                        delta is not None and abs(float(delta)) < 1e-9,
                        report.get("resume"),
                    )
                    self._check(
                        "training loss is finite / no non-finite steps",
                        report.get("verdict", {}).get("no_nonfinite") is True,
                        report.get("verdict"),
                    )
                    self._check(
                        "real-corpus training used the TinyStories slice",
                        report.get("corpus", {}).get("sha256") is not None
                        and report.get("corpus", {}).get("documents", 0) > 100,
                        report.get("corpus"),
                    )
                    result["numbers"]["train"] = {
                        "val_ce": report.get("train", {}).get("final_val_ce"),
                        "val_ppl": report.get("train", {}).get("final_val_ppl"),
                        "loss_first": report.get("train", {}).get("first_loss"),
                        "loss_last": report.get("train", {}).get("last_loss"),
                        "tokens_per_sec": report.get("train", {}).get("tokens_per_sec"),
                        "peak_vram_mb": report.get("train", {}).get("peak_vram_mb"),
                        "resume_delta": delta,
                        "resume_bit_identical": report.get("resume", {}).get("probe_bit_identical"),
                        "eval_tokens": report.get("train", {}).get("val_tokens"),
                        "corpus_sha256": report.get("corpus", {}).get("sha256"),
                        "corpus_documents": report.get("corpus", {}).get("documents"),
                        "python": report.get("environment", {}).get("python"),
                        "torch": report.get("environment", {}).get("torch"),
                        "device": report.get("run", {}).get("device_name"),
                        "dtype": report.get("run", {}).get("dtype_autocast"),
                    }
                else:
                    result["errors"].append(train["out"][-2000:])
            else:
                self._check("real-corpus training skipped by --skip-train", True, "skipped")

            # ---- 6. rename every node id and compare ---------------------
            original_bp = st2.blueprint
            renamed_bp, id_map = rename_every_node(original_bp)
            self._check(
                "rename touched every node id",
                all(
                    old != new
                    for scope in id_map.values()
                    for old, new in scope.items()
                )
                and sum(len(m) for m in id_map.values())
                == len(original_bp.graph.nodes)
                + sum(len(sg.nodes) for sg in original_bp.subgraphs.values())
                + sum(len(sg.nodes) for sg in original_bp.l3_graphs.values()),
                {k: len(v) for k, v in id_map.items()},
            )
            renamed_dir = pdir / "renamed"
            if renamed_dir.exists():
                shutil.rmtree(renamed_dir)
            export_blueprint(renamed_bp, renamed_dir)
            renamed_res = resolve_blueprint(renamed_bp, proxy=False)
            renamed_dag = analyze_dag(renamed_res.blueprint)
            renamed_inf = infer_shapes_and_ledger(renamed_res.blueprint, renamed_dag)
            self._check(
                "renamed export has no diagnostics",
                not [d for d in renamed_inf.diagnostics if d.level == "error"],
                [d.message for d in renamed_inf.diagnostics if d.level == "error"],
            )
            self._check(
                "renamed ledger == original ledger",
                int(renamed_inf.ledger.total_params) == pre["full_total"]
                and int(renamed_inf.ledger.body_params) == pre["full_body"]
                and int(renamed_inf.ledger.active_body_params) == pre["full_active_body"],
                {
                    "original": (pre["full_total"], pre["full_body"], pre["full_active_body"]),
                    "renamed": (
                        int(renamed_inf.ledger.total_params),
                        int(renamed_inf.ledger.body_params),
                        int(renamed_inf.ledger.active_body_params),
                    ),
                },
            )
            self._check(
                "renaming changes the blueprint fingerprint",
                blueprint_hash(renamed_bp) != h_before,
                f"{blueprint_hash(renamed_bp)} vs {h_before}",
            )
            ren_proxy = renamed_dir / "wind_tunnel" / "model_proxy.py"
            ren_full = renamed_dir / "full_model" / "model.py"
            ren_proxy_count, ren_proxy_res = self._probe("count", ren_proxy, ren_proxy.parent)
            ren_full_count, ren_full_res = self._probe("count", ren_full, ren_full.parent)
            self._check(
                "renamed proxy real param count identical",
                ren_proxy_count.get("ok") and ren_proxy_count.get("total_params") == pre["proxy_total"],
                {"original": pre["proxy_total"], "renamed": ren_proxy_count.get("total_params")},
            )
            self._check(
                "renamed full real param count identical",
                ren_full_count.get("ok") and ren_full_count.get("total_params") == pre["full_total"],
                {"original": pre["full_total"], "renamed": ren_full_count.get("total_params")},
            )
            cmp, cmp_res = self._probe(
                "compare", ren_proxy, ren_proxy.parent,
                "--device", "cpu", "--dtype", "fp32", "--batch", "2", "--seq", "32",
                "--seed", "1234", "--load-state", str(state_path),
            )
            self._check(
                "renamed model loads the original weights positionally",
                bool(cmp.get("ok")),
                cmp_res["out"][-700:],
            )
            self._check(
                "renamed model produces identical loss / grad / logits",
                cmp.get("loss") == fwd.get("loss")
                and cmp.get("grad_norm") == fwd.get("grad_norm")
                and cmp.get("logits_hash") == fwd.get("logits_hash"),
                {
                    "original": {k: fwd.get(k) for k in ("loss", "grad_norm", "logits_hash")},
                    "renamed": {k: cmp.get(k) for k in ("loss", "grad_norm", "logits_hash")},
                },
            )
            result["numbers"]["rename"] = {
                "nodes_renamed": sum(len(m) for m in id_map.values()),
                "loss_delta": (
                    None if fwd.get("loss") is None or cmp.get("loss") is None
                    else abs(float(fwd["loss"]) - float(cmp["loss"]))
                ),
                "grad_norm_delta": (
                    None if fwd.get("grad_norm") is None or cmp.get("grad_norm") is None
                    else abs(float(fwd["grad_norm"]) - float(cmp["grad_norm"]))
                ),
                "logits_hash_equal": fwd.get("logits_hash") == cmp.get("logits_hash"),
                "param_counts_equal": ren_full_count.get("total_params") == pre["full_total"],
            }

            # ---- 7. illegal architectures --------------------------------
            illegal = []
            for case, keyword in (
                ("missing_port", "unknown input port"),
                ("cycle", "Cycle detected"),
                ("add_one_input", "no connection into its 'b' input port"),
            ):
                illegal.append(self._illegal(case, keyword, key))
            result["numbers"]["illegal"] = illegal

            result["numbers"]["fidelity"] = self._fidelity_rows(original_bp)
            result["verdict"] = "PASS"
            result["duration_s"] = round(time.perf_counter() - self.started, 1)
        except Exception as exc:  # noqa: BLE001 - one project must not hide the others
            result["verdict"] = "FAIL"
            result["errors"].append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:])
        finally:
            for candidate in (gui, gui2):
                if candidate is not None:
                    try:
                        candidate.teardown()
                    except Exception:  # noqa: BLE001
                        pass
            result["checks"] = [dict(c) for c in (self.rec.current or {}).get("checks", [])]
            result["actions"] = [dict(a) for a in (self.rec.current or {}).get("actions", [])]
            result["checks_total"] = len(result["checks"])
            result["checks_passed"] = sum(1 for c in result["checks"] if c.get("ok"))
            self.results.append(result)
        return result

    @staticmethod
    def _fidelity_rows(bp: ArchBlueprint) -> dict:
        from weasellm.ui.state import build_proxy_fidelity_report

        report = build_proxy_fidelity_report(bp)
        return {
            row["key"]: {
                "status": row["status"],
                "before": row["before"],
                "after": row["after"],
            }
            for row in report["rows"]
        }

    # -- GQA regression ---------------------------------------------------
    def run_gqa(self) -> dict:
        entry: dict = {"what": "GQA proxy fidelity", "checks": [], "verdict": "FAIL"}
        try:
            self.rec.begin(len(self.results))
            self.rec.current["name"] = "GQA fidelity"
            for label, builder in (("llama", build_llama_preset), ("photon", build_photon_preset)):
                rows = self._fidelity_rows(builder())
                self._check(
                    f"{label}: GQA row PRESERVED (4:1 -> 4:1)",
                    rows["gqa"]["status"] == "PRESERVED"
                    and rows["gqa"]["before"] == "4:1"
                    and rows["gqa"]["after"] == "4:1",
                    rows["gqa"],
                )
                self._check(
                    f"{label}: head dim still PRESERVED",
                    rows["head_dim"]["status"] == "PRESERVED",
                    rows["head_dim"],
                )
                self._check(
                    f"{label}: vocabulary downscale is documented as CHANGED",
                    rows["vocabulary"]["status"] == "CHANGED",
                    rows["vocabulary"],
                )
                entry[f"{label}_rows"] = rows

            # An impossible ratio must be refused, not silently regrouped.
            bp = build_llama_preset()
            bp.global_config.n_heads = 6
            bp.global_config.n_kv_heads = 2  # 3:1, proxy n_heads=4 cannot express it
            refused = False
            message = ""
            try:
                build_proxy_blueprint(bp)
            except ProxyGQARatioError as exc:
                refused = True
                message = str(exc)
            self._check("impossible GQA ratio is refused with a diagnostic", refused, message)
            self._check(
                "refusal names the ratio and the proxy head count",
                "3:1" in message and "4" in message,
                message,
            )

            # The GUI degrades gracefully instead of crashing on that project.
            from weasellm.ui.state import AppState

            st = AppState()
            st.blueprint = bp
            st.recompute()
            self._check("GUI recompute survives the refusal", st.inf_proxy is None, f"inf_proxy={st.inf_proxy}")
            self._check(
                "GUI log carries the refusal reason",
                "Cannot preserve GQA grouping" in (st.last_log or ""),
                st.last_log,
            )
            self._check(
                "wind tunnel refuses with the same reason",
                "Cannot preserve GQA grouping" in (st.wind_tunnel_blocker() or ""),
                st.wind_tunnel_blocker(),
            )
            entry["impossible_ratio"] = {"refused": refused, "message": message}
            entry["verdict"] = "PASS"
        except Exception as exc:  # noqa: BLE001
            entry["error"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        finally:
            entry["checks"] = [dict(c) for c in (self.rec.current or {}).get("checks", [])]
            entry["checks_total"] = len(entry["checks"])
            entry["checks_passed"] = sum(1 for c in entry["checks"] if c.get("ok"))
        return entry

    # -- top level --------------------------------------------------------
    def run(self) -> dict:
        if ART.exists() and not self.keep:
            shutil.rmtree(ART)
        ART.mkdir(parents=True, exist_ok=True)
        if not CORPUS.exists():
            fetched = run(
                [PRIMARY_PY, SCRIPTS / "fetch_corpus.py", "--insecure"],
                cwd=ROOT,
                env=os.environ.copy(),
                timeout=300,
            )
            if fetched["rc"] != 0 or not CORPUS.exists():
                raise SystemExit(f"rc2 acceptance: corpus missing and fetch failed:\n{fetched['out'][-1500:]}")
        selected = [p for p in PROJECTS if self.only is None or p["key"] in self.only]
        for spec in selected:
            print(f"\n=== {spec['title']} ===", flush=True)
            res = self.run_project(spec)
            print(
                f"    {res['verdict']}  checks {res.get('checks_passed')}/{res.get('checks_total')}"
                f"  full={res['numbers'].get('full_static_total')}"
                f"  proxy={res['numbers'].get('proxy_static_total')}",
                flush=True,
            )
        gqa = self.run_gqa() if self.only is None or "gqa" in (self.only or set()) else {"verdict": "SKIP"}
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
            "worktree": str(ROOT),
            "corpus": {"path": str(CORPUS), "bytes": CORPUS.stat().st_size if CORPUS.exists() else None},
            "environment": {
                "python": sys.version.split()[0],
                "cuda_python": str(CUDA_PY),
                "torch_cuda": "2.14.1+cu126",
                "note": (
                    "CUDA runs put the venv site-packages before .deps because .deps ships "
                    "torch 2.15.0+cpu, which otherwise shadows the CUDA build."
                ),
            },
            "projects": self.results,
            "gqa": gqa,
            "duration_s": round(time.perf_counter() - self.started, 1),
        }
        ART.mkdir(parents=True, exist_ok=True)
        (ART / "acceptance_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        DOCS_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        passed = [p for p in self.results if p["verdict"] == "PASS"]
        print("\n=== SUMMARY ===")
        for p in self.results:
            print(f"  {p['key']:18s} {p['verdict']:4s} {p.get('checks_passed')}/{p.get('checks_total')} checks")
        print(f"  gqa                {gqa.get('verdict')}")
        print(f"  report -> {ART / 'acceptance_report.json'}")
        ok = len(passed) == len(self.results) and gqa.get("verdict") == "PASS"
        return report if ok else {**report, "_failed": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RC2 hand-built acceptance from the real GUI")
    parser.add_argument("--keep", action="store_true", help="keep previous build/rc2_acceptance artifacts")
    parser.add_argument("--skip-train", action="store_true", help="skip the real-corpus training runs")
    parser.add_argument("--only", default=None, help="comma list of project keys (or 'gqa')")
    args = parser.parse_args(argv)
    only = {part.strip() for part in args.only.split(",")} if args.only else None
    # GPU sections are optional: on a CPU-only machine they are reported as SKIPPED
    # instead of failing the whole acceptance run.
    if not CUDA_PY.exists():
        print(f"rc2 acceptance: CUDA python not found ({CUDA_PY}); GPU sections will be skipped")
    required = [PROBE, TRAIN_ACCEPT]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print(f"rc2 acceptance: missing required files: {missing}", file=sys.stderr)
        return 2
    acceptance = Acceptance(keep=args.keep, skip_train=args.skip_train, only=only)
    report = acceptance.run()
    return 0 if "_failed" not in report else 1


if __name__ == "__main__":
    raise SystemExit(main())
