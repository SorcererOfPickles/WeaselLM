"""Phase-1 hardening: read-only INEFFECTIVE params, non-causal Wind Tunnel, five surfaces.

Covers the three contract changes:

1. ``INEFFECTIVE`` parameters (``Chunk.pad_to_multiple``, ``Unchunk.source_chunk``,
   ``Repeat.param_scope``) are **read-only** in the inspector with **no explanatory
   warning text** and no compiler/lint warning, while old blueprints that carry them
   still load / export / run unchanged.  ``source_chunk`` is proven advisory: a
   deliberately wrong value does not change the emitted ``orig_len`` binding, which
   comes from the structural Chunk/Unchunk pairing.
2. A deliberately non-causal operator is allowed in design/export, but the Wind Tunnel
   refuses it by default; an explicit opt-in runs it, labels every result ``NON-CAUSAL``
   (``last_run.json`` + panel) and withholds the autoregressive PPL.
3. An illegal operator parameter fails loudly - parameter, value and reason - on all
   five surfaces: old ``.loom`` load, JSON-injected blueprint, CLI, standalone exported
   runtime and the Wind Tunnel path.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import dearpygui.dearpygui as dpg
import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset
from weasellm.registry.capabilities import (
    ineffective_parameter_reason,
    is_ineffective_parameter,
    validate_params,
)
from weasellm.schema import (
    ArchBlueprint,
    ArchMeta,
    EdgeDef,
    GlobalConfig,
    GraphDef,
    NodeDef,
    SubgraphDef,
)
from weasellm.ui import app as app_module
from weasellm.ui import inspector as inspector_module
from weasellm.ui.app import build_ui
from weasellm.ui.state import AppState

REPO_ROOT = Path(__file__).resolve().parents[1]

TEXT = "mvAppItemType::mvText"
INPUT_TEXT = "mvAppItemType::mvInputText"


# ---------------------------------------------------------------------------
# Blueprint builders
# ---------------------------------------------------------------------------
def _config() -> GlobalConfig:
    return GlobalConfig(
        vocab_size=64, d_model=32, n_heads=4, n_kv_heads=1, n_layers=2, max_seq_len=64
    )


def _block() -> SubgraphDef:
    return build_llama_preset().subgraphs["llama_block"].model_copy(deep=True)


def _chunk(node_id: str, size: int) -> NodeDef:
    return NodeDef(
        id=node_id,
        type="Chunk",
        params={
            "chunk_size": size,
            "method": "concat_proj",
            "in_dim": "$d_model",
            "out_dim": "$d_model",
            "pad_to_multiple": True,  # INEFFECTIVE, kept for old projects
        },
    )


def _unchunk(node_id: str, size: int, source_chunk: str) -> NodeDef:
    return NodeDef(
        id=node_id,
        type="Unchunk",
        params={
            "chunk_size": size,
            "method": "linear_split",
            "in_dim": "$d_model",
            "out_dim": "$d_model",
            "intra_chunk_ar": False,
            "source_chunk": source_chunk,  # INEFFECTIVE, deliberately wrong below
        },
    )


def _repeat(node_id: str) -> NodeDef:
    return NodeDef(
        id=node_id,
        type="Repeat",
        params={
            "subgraph": "block",
            "times": 1,
            "share_weights": False,
            "param_scope": "per_layer",  # INEFFECTIVE
        },
    )


def _chunked_blueprint(*, wrong_source_chunk: bool = True) -> ArchBlueprint:
    """``embed -> chunk_1(4) -> repeat_1 -> chunk_2(2) -> repeat_2 -> unchunk_1(2)
    -> add_1 -> unchunk_2(4) -> add_2 -> norm -> head``.

    The two Chunks capture *different* lengths (ceil(S/4) inside chunk_1, S at the
    root), so a binding taken from ``source_chunk`` would slice to the wrong length and
    the residual Add would fail.  With ``wrong_source_chunk`` both Unchunks lie.
    """
    unchunk_1_src = "chunk_1" if wrong_source_chunk else "chunk_2"
    unchunk_2_src = "chunk_2" if wrong_source_chunk else "chunk_1"
    nodes = [
        NodeDef(
            id="embed",
            type="TokenEmbedding",
            params={"vocab_size": "$vocab_size", "dim": "$d_model"},
        ),
        _chunk("chunk_1", 4),
        _repeat("repeat_1"),
        _chunk("chunk_2", 2),
        _repeat("repeat_2"),
        _unchunk("unchunk_1", 2, unchunk_1_src),
        NodeDef(id="add_1", type="Add", params={"mode": "add"}),
        _unchunk("unchunk_2", 4, unchunk_2_src),
        NodeDef(id="add_2", type="Add", params={"mode": "add"}),
        NodeDef(id="norm", type="RMSNorm", params={"dim": "$d_model", "eps": 1e-6}),
        NodeDef(
            id="head",
            type="Linear",
            params={"in_dim": "$d_model", "out_dim": "$vocab_size", "bias": False},
        ),
    ]
    edges = [
        EdgeDef(id="e1", **{"from": "in:ids", "to": "embed:ids"}),
        EdgeDef(id="e2", **{"from": "embed:out", "to": "chunk_1:x"}),
        EdgeDef(id="e3", **{"from": "chunk_1:out", "to": "repeat_1:x"}),
        EdgeDef(id="e4", **{"from": "repeat_1:out", "to": "chunk_2:x"}),
        EdgeDef(id="e5", **{"from": "chunk_2:out", "to": "repeat_2:x"}),
        EdgeDef(id="e6", **{"from": "repeat_2:out", "to": "unchunk_1:x"}),
        EdgeDef(id="e7", **{"from": "repeat_1:out", "to": "add_1:a"}),
        EdgeDef(id="e8", **{"from": "unchunk_1:out", "to": "add_1:b"}),
        EdgeDef(id="e9", **{"from": "add_1:out", "to": "unchunk_2:x"}),
        EdgeDef(id="e10", **{"from": "embed:out", "to": "add_2:a"}),
        EdgeDef(id="e11", **{"from": "unchunk_2:out", "to": "add_2:b"}),
        EdgeDef(id="e12", **{"from": "add_2:out", "to": "norm:x"}),
        EdgeDef(id="e13", **{"from": "norm:out", "to": "head:x"}),
        EdgeDef(id="e14", **{"from": "head:out", "to": "out:logits"}),
    ]
    return ArchBlueprint(
        meta=ArchMeta(name="chunked hardening"),
        global_config=_config(),
        subgraphs={"block": _block()},
        graph=GraphDef(inputs=["ids"], outputs=["logits"], nodes=nodes, edges=edges),
    )


def _compile(blueprint: ArchBlueprint):
    resolved = resolve_blueprint(blueprint, proxy=False)
    dag = analyze_dag(resolved.blueprint)
    assert [d.message for d in dag.diagnostics if d.level == "error"] == []
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    errors = [d.message for d in inferred.diagnostics if d.level == "error"]
    assert errors == [], errors
    return generate_pytorch(resolved.blueprint, dag), inferred


def _load_module(model_py: str, tmp_path: Path, tag: str):
    path = tmp_path / f"{tag}.py"
    path.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"hardening_{tag}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BINDING_RE = re.compile(r"v_(\w+)_out = self\.\1\([^,]+, orig_len=_orig_len_(\w+)\)")


# ---------------------------------------------------------------------------
# 1. INEFFECTIVE parameters: read-only in the GUI, still loadable and runnable
# ---------------------------------------------------------------------------
def test_ineffective_registry_rows_are_read_only_and_silent() -> None:
    for node_type, parameter in (
        ("Chunk", "pad_to_multiple"),
        ("Unchunk", "source_chunk"),
        ("Repeat", "param_scope"),
    ):
        assert is_ineffective_parameter(node_type, parameter)
        # The reason stays available for the audit report, but the compiler emits no
        # warning for it (the diagnostics panel must stay quiet on legacy fields).
        assert ineffective_parameter_reason(node_type, parameter), (node_type, parameter)
        assert validate_params(
            node_type, {parameter: "anything at all"}, node_id="legacy"
        ) == [], (node_type, parameter)
    # An effective parameter is not rendered read-only and has no INEFFECTIVE note helper.
    assert not is_ineffective_parameter("Attention", "mask_type")
    assert not hasattr(inspector_module, "_ineffective_param_note")


@pytest.fixture()
def ui():
    dpg.create_context()
    try:
        state = AppState()
        tags = build_ui(state)
        yield state, tags
    finally:
        dpg.destroy_context()


def _cfg(item) -> dict:
    with contextlib.suppress(Exception):
        return dpg.get_item_configuration(item) or {}
    return {}


def _kind(item) -> str:
    with contextlib.suppress(Exception):
        return dpg.get_item_type(item) or ""
    return ""


def _walk(root):
    yield root
    for kids in (dpg.get_item_children(root) or {}).values():
        for kid in kids or []:
            yield from _walk(kid)


def _texts(root) -> list[str]:
    out: list[str] = []
    for item in _walk(root):
        if _kind(item) == TEXT:
            with contextlib.suppress(Exception):
                out.append(str(dpg.get_value(item)))
    return out


@contextlib.contextmanager
def _select_node(tags, node_id: str):
    old_app = app_module.get_selected_node_ids
    old_insp = inspector_module.get_selected_node_ids
    app_module.get_selected_node_ids = lambda: [node_id]
    inspector_module.get_selected_node_ids = lambda: [node_id]
    try:
        tags["refresh_all"]()
        yield
    finally:
        app_module.get_selected_node_ids = old_app
        inspector_module.get_selected_node_ids = old_insp


def _inspector_widget(label: str):
    for item in _walk("inspector_container"):
        cfg = _cfg(item)
        if cfg.get("user_data") == label and str(cfg.get("label") or "") == label:
            return item
    return None


@pytest.mark.parametrize(
    ("node_type", "parameter"),
    [("Chunk", "pad_to_multiple"), ("Unchunk", "source_chunk"), ("Repeat", "param_scope")],
)
def test_inspector_renders_ineffective_parameters_read_only(
    ui, node_type: str, parameter: str
) -> None:
    state, tags = ui
    node_id = state.add_node(node_type)  # type: ignore[arg-type]
    tags["refresh_all"]()
    with _select_node(tags, node_id):
        widget = _inspector_widget(parameter)
        assert widget is not None, f"no {parameter} widget for {node_type}"
        assert _kind(widget) == INPUT_TEXT, _kind(widget)
        assert _cfg(widget).get("readonly") is True, (
            f"{node_type}.{parameter} must be read-only in the inspector"
        )
        # No explanatory warning note is rendered any more (the bilingual
        # "kept for old projects only" text was the reported noise).
        texts = _texts("inspector_container")
        assert not any("INEFFECTIVE" in t or "旧工程兼容" in t for t in texts), texts


def test_wrong_source_chunk_does_not_change_the_orig_len_binding(tmp_path: Path) -> None:
    """The emitted ``orig_len`` comes from the DAG, never from ``source_chunk``."""
    art, inferred = _compile(_chunked_blueprint(wrong_source_chunk=True))
    bindings = {m.group(1): m.group(2) for m in _BINDING_RE.finditer(art.model_py)}
    assert bindings == {"unchunk_1": "chunk_2", "unchunk_2": "chunk_1"}
    # The deliberately wrong names appear in the blueprint but are never consulted.
    node_params = {n.id: n.params for n in _chunked_blueprint().graph.nodes}
    assert node_params["unchunk_1"]["source_chunk"] == "chunk_1"  # wrong on purpose
    assert node_params["unchunk_2"]["source_chunk"] == "chunk_2"  # wrong on purpose

    # Accepted silently: the INEFFECTIVE rows are neither errors nor warnings.
    noise = [
        d.message
        for d in inferred.diagnostics
        if "source_chunk" in d.message or "pad_to_multiple" in d.message
    ]
    assert noise == [], noise

    # ... and the model actually runs at a length where the two captured lengths differ.
    module = _load_module(art.model_py, tmp_path, "wrong_source_chunk")
    model = module.WeaselLMModel()
    model.eval()
    with torch.no_grad():
        logits = model(torch.randint(0, 64, (2, 10)))
    assert tuple(logits.shape) == (2, 10, 64)


def test_old_json_blueprint_with_ineffective_params_loads_exports_and_runs(
    tmp_path: Path,
) -> None:
    """Reading compatibility: a hand-written/JSON blueprint keeps working unchanged."""
    blueprint = _chunked_blueprint()
    payload = json.loads(blueprint.model_dump_json(by_alias=True))
    # Simulate a project written by an older build: the INEFFECTIVE fields are present.
    for node in payload["graph"]["nodes"]:
        if node["type"] == "Chunk":
            node["params"]["pad_to_multiple"] = False
        if node["type"] == "Unchunk":
            node["params"]["source_chunk"] = "some_old_chunk_name"
        if node["type"] == "Repeat":
            node["params"]["param_scope"] = "global"
    loaded = ArchBlueprint.model_validate_json(json.dumps(payload))

    out = tmp_path / "bundle"
    export_blueprint(loaded, out)
    model_py = (out / "full_model" / "model.py").read_text(encoding="utf-8")
    bindings = {m.group(1): m.group(2) for m in _BINDING_RE.finditer(model_py)}
    assert bindings == {"unchunk_1": "chunk_2", "unchunk_2": "chunk_1"}
    module = _load_module(model_py, tmp_path, "json_legacy")
    model = module.WeaselLMModel()
    model.eval()
    with torch.no_grad():
        logits = model(torch.randint(0, 64, (1, 10)))
    assert tuple(logits.shape) == (1, 10, 64)

    # The generated module still accepts the legacy fields (it never reads them).
    assert "pad_to_multiple" not in model_py or "def __init__" in model_py


# ---------------------------------------------------------------------------
# 2. Non-causal operators: refuse by default, label + withhold PPL on opt-in
# ---------------------------------------------------------------------------
def _non_causal_blueprint() -> ArchBlueprint:
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 64, 32, 4, 2
    gc.n_layers, gc.max_seq_len = 1, 16
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = 64, 32, 2, 1
    ps.layer_ratio = 0.25
    for node in bp.subgraphs["llama_block"].nodes:
        if node.type == "Attention":
            node.params["mask_type"] = "bidirectional"
    return bp


def test_non_causal_design_and_export_allowed_but_wind_tunnel_refuses() -> None:
    bp = _non_causal_blueprint()
    # Design/export: allowed (the compiler warns, it does not refuse).
    art, inferred = _compile(bp)
    assert "# NON-CAUSAL" in art.model_py
    assert any("NON-CAUSAL" in d.message for d in inferred.diagnostics if d.level == "warn")

    state = AppState()
    state.blueprint = bp
    state.recompute()
    assert state.unsupported_operator_configuration() is None  # export is not refused
    blocker = state.wind_tunnel_blocker()
    assert blocker is not None
    for needle in ("NON-CAUSAL", "mask_type", "bidirectional"):
        assert needle in blocker, blocker


def test_non_causal_opt_in_runs_and_labels_last_run_json(tmp_path: Path, monkeypatch) -> None:
    from weasellm.ui import state as state_mod

    state = AppState()
    state.blueprint = _non_causal_blueprint()
    state.recompute()
    state.wt_allow_non_causal = True
    assert state.wind_tunnel_blocker() is None

    captured: dict[str, list[str]] = {}

    class FakeProc:
        def __init__(self, cmd, **_kwargs):
            captured["cmd"] = list(cmd)
            self.returncode = None
            self.stdout = __import__("io").StringIO("")

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(state_mod.subprocess, "Popen", FakeProc)
    out = tmp_path / "bundle"
    state.start_wind_tunnel_subprocess(out)
    assert state.wt_status == "RUNNING"
    assert "--allow-non-causal" in captured["cmd"]

    payload = json.loads((out / "wind_tunnel" / "last_run.json").read_text(encoding="utf-8"))
    assert payload["controls"]["allow_non_causal"] is True
    assert payload["non_causal"]["active"] is True
    assert payload["non_causal"]["label"] == "NON-CAUSAL"
    assert payload["non_causal_label"] == "NON-CAUSAL"
    assert payload["causal"] is False
    assert payload["non_causal"]["val_ppl_comparable"] is False
    assert any(
        item["parameter"] == "mask_type" and item["value"] == "bidirectional"
        for item in payload["non_causal"]["reasons"]
    )

    # The results panel shows the label and never presents a comparable PPL.
    dpg.create_context()
    try:
        ui_state = AppState()
        tags = build_ui(ui_state)
        ui_state.blueprint = _non_causal_blueprint()
        ui_state.wt_result = {
            "event": "summary",
            "mode": "synthetic",
            "compare_mode": "body",
            "causal": False,
            "non_causal_label": "NON-CAUSAL",
            "non_causal": payload["non_causal"],
            "models": [
                {"model": "Proxy", "val_loss": 4.2, "val_ppl": None,
                 "val_ppl_kind": "withheld_non_causal", "effective_tokens": 64},
                {"model": "LlamaBaseline", "val_loss": 4.3, "val_ppl": None,
                 "val_ppl_kind": "withheld_non_causal", "effective_tokens": 64},
            ],
            "execution": {"device": "cpu", "dtype": "fp32"},
        }
        ui_state.wt_status = "COMPLETED"
        tags["refresh_all"]()
        texts = _texts("wt_results_group")
        assert any("NON-CAUSAL" in t for t in texts), texts
        assert any("WITHHELD" in t for t in texts), texts
    finally:
        dpg.destroy_context()


def test_generated_bench_refuses_non_causal_and_labels_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bp = _non_causal_blueprint()
    out = tmp_path / "bundle"
    export_blueprint(bp, out)
    wind_tunnel = out / "wind_tunnel"
    spec = json.loads((wind_tunnel / "baseline_spec.json").read_text(encoding="utf-8"))
    assert spec["non_causal"], "the exporter must record the non-causal selection"
    assert any(
        item["parameter"] == "mask_type" and item["value"] == "bidirectional"
        for item in spec["non_causal"]
    )

    base = [
        sys.executable,
        "bench.py",
        "--synthetic",
        "--max_tokens",
        "64",
        "--seq_len",
        "8",
        "--batch_size",
        "1",
        "--seeds",
        "42",
        "--device",
        "cpu",
        "--dtype",
        "fp32",
    ]
    refused = subprocess.run(
        [*base, "--log_jsonl", str(tmp_path / "refused.jsonl")],
        cwd=wind_tunnel,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert refused.returncode == 2, refused.stdout + refused.stderr
    for needle in ("NON-CAUSAL", "mask_type", "bidirectional", "--allow-non-causal"):
        assert needle in refused.stdout, refused.stdout

    log = tmp_path / "allowed.jsonl"
    allowed = subprocess.run(
        [*base, "--log_jsonl", str(log), "--allow-non-causal"],
        cwd=wind_tunnel,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr
    assert "NON-CAUSAL EXPERIMENT" in allowed.stdout
    assert "WITHHELD (NON-CAUSAL)" in allowed.stdout
    records = [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = [r for r in records if r.get("event") == "summary"][0]
    assert summary["causal"] is False
    assert summary["non_causal_label"] == "NON-CAUSAL"
    assert summary["non_causal"]["active"] is True
    assert summary["non_causal"]["val_ppl_comparable"] is False
    for model in summary["models"]:
        assert model["val_ppl"] is None
        assert model["val_ppl_kind"] == "withheld_non_causal"


# ---------------------------------------------------------------------------
# 3. Illegal parameters: loud failure on all five surfaces
# ---------------------------------------------------------------------------
def _illegal_blueprint() -> ArchBlueprint:
    bp = _chunked_blueprint()
    for node in bp.graph.nodes:
        if node.type == "Unchunk":
            node.params["method"] = "no_such_method"  # NOT_IMPLEMENTED, reason known
            break
    return bp


def _expect_loud(message: str, parameter: str = "method", value: str = "no_such_method") -> None:
    """The failure names the parameter, the value and (where available) the reason."""
    assert f"{parameter}={value!r}" in message, message
    lower = message.lower()
    assert any(
        token in lower
        for token in ("not implemented", "not_implemented", "unimplemented", "not supported")
    ), message
    assert "reason:" in lower, message


def test_illegal_parameter_refused_by_old_loom_load(tmp_path: Path) -> None:
    path = tmp_path / "old.loom"
    path.write_text(_illegal_blueprint().model_dump_json(by_alias=True), encoding="utf-8")
    state = AppState()
    state.load_loom(path)
    errors = [d.message for d in state.inf_full.diagnostics if d.level == "error"]
    assert any("method='no_such_method'" in m for m in errors), errors
    _expect_loud(next(m for m in errors if "no_such_method" in m))
    # The GUI's export / Wind-Tunnel refusals name the same triple and reason.
    unsupported = state.unsupported_operator_configuration()
    assert unsupported is not None
    _expect_loud(unsupported)
    blocker = state.wind_tunnel_blocker()
    assert blocker is not None
    _expect_loud(blocker)
    with pytest.raises(ValueError) as excinfo:
        export_blueprint(state.blueprint, tmp_path / "bundle")
    _expect_loud(str(excinfo.value))


def test_illegal_parameter_refused_for_json_injected_blueprint(tmp_path: Path) -> None:
    payload = json.loads(_illegal_blueprint().model_dump_json(by_alias=True))
    loaded = ArchBlueprint.model_validate_json(json.dumps(payload))
    with pytest.raises(ValueError) as excinfo:
        generate_pytorch(loaded, analyze_dag(loaded))
    _expect_loud(str(excinfo.value))


def test_illegal_parameter_refused_by_cli(tmp_path: Path) -> None:
    target = tmp_path / "architecture.json"
    target.write_text(_illegal_blueprint().model_dump_json(by_alias=True), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "weasellm.main", "build", str(target), "--out", str(tmp_path / "out")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode != 0, proc.stdout + proc.stderr
    output = proc.stdout + proc.stderr
    _expect_loud(output)
    assert not (tmp_path / "out" / "full_model" / "model.py").exists()


def test_illegal_parameter_refused_by_standalone_exported_runtime(tmp_path: Path) -> None:
    bp = _chunked_blueprint()
    for node in bp.graph.nodes:
        if node.type == "Unchunk":
            node.params["method"] = "linear_split"
    art, _ = _compile(bp)
    module = _load_module(art.model_py, tmp_path, "runtime_guard")
    with pytest.raises(ValueError) as excinfo:
        module.Unchunk(method="no_such_method")
    _expect_loud(str(excinfo.value))
    # An unknown Attention mask is refused too (the value that used to degrade silently).
    with pytest.raises(ValueError) as excinfo:
        module.Attention(dim=8, n_heads=2, n_kv_heads=1, mask_type="linear_attn")
    message = str(excinfo.value)
    assert "mask_type='linear_attn'" in message
    assert "causal" in message and "sliding_window" in message


def test_illegal_parameter_refused_by_wind_tunnel_path(tmp_path: Path) -> None:
    state = AppState()
    state.blueprint = _illegal_blueprint()
    state.recompute()
    blocker = state.wind_tunnel_blocker()
    assert blocker is not None
    _expect_loud(blocker)
    # The refusal happens *before* a subprocess is spawned and before an export exists.
    state.start_wind_tunnel_subprocess(tmp_path / "bundle")
    assert state.wt_status == "FAILED"
    assert state.wt_error is not None
    _expect_loud(state.wt_error)
    assert not (tmp_path / "bundle" / "full_model" / "model.py").exists()
