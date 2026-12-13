"""Regression tests for the L3 semantic-integrity contract (W1-W3).

Target contract exercised here
------------------------------
``weasellm.ui.state`` exposes ``derive_l3_preview``, ``materialize_l3_graph``,
``l3_state``, ``l3_key`` and ``blueprint_hash``.

* Browsing L0 -> L3 -> L0 is a **read-only derivation**: it never mutates the
  blueprint (no ``l3_graphs`` entry, identical content hash before/after).
* An L3 graph only exists after an **explicit** ``materialize_l3_graph`` call.
* L3 keys are fully qualified ``f"{subgraph_id}.{node_id}"``; a legacy bare key
  (``"attn"``) is honoured only when it is unambiguous.
* A derived/materialised view inherits the real module configuration
  (``mask_type``, ``window_size``, RoPE, GQA, ...) and never injects a sample
  ``TensorWrangle``.
* Materialising a subgraph-scoped override must not leak into a different subgraph
  that happens to contain a node with the same id, and must preserve outputs,
  gradients and the exact static parameter count.

Policy for tests written before the fix lands: when a test cannot reach the target
behaviour because a contract entry point is still missing, it calls ``pytest.xfail``
with the exact pending feature (``pending W1-W3: ...``) instead of weakening an
assertion.  Once the workers land, the same assertions run for real and hard-fail
on a regression.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import inspect
import json
import re
from pathlib import Path

import pytest
import torch

from weasellm.compiler.codegen import generate_pytorch
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.main import export_blueprint
from weasellm.presets import (
    build_llama_preset,
    build_photon_mod_loop_preset,
    build_photon_preset,
)
from weasellm.schema import ArchBlueprint, EdgeDef, NodeDef, SubgraphDef
from weasellm.ui import state as state_mod
from weasellm.ui.state import AppState

_PENDING = "pending W1-W3"
_MISSING = object()


# ---------------------------------------------------------------------------
# Contract adapters
#
# The exact parameter names of the new ``state.py`` entry points are not part of the
# published contract (only their behaviour), so calls are routed by parameter *name*
# over a small alias table.  A signature that cannot be satisfied is reported as a
# pending-API xfail, never as a silent pass.
# ---------------------------------------------------------------------------
_PARAM_ALIASES: dict[str, tuple[str, ...]] = {
    "blueprint": ("blueprint", "bp", "arch", "arch_blueprint", "model_blueprint"),
    "state": ("state", "app_state", "app", "st"),
    "subgraph_id": (
        "subgraph_id",
        "sg_id",
        "subgraph",
        "sg",
        "parent_subgraph",
        "parent_subgraph_id",
        "container",
        "container_id",
        "scope",
        "owner",
    ),
    "node_id": ("node_id", "module_id", "mod_id", "node", "nid", "target_id"),
    "key": ("key", "l3_key", "l3_id", "l3_graph_key", "qualified_key", "graph_key"),
    "graphs": ("graphs", "l3_graphs", "existing"),
}


def _module_fn(name: str):
    fn = getattr(state_mod, name, None)
    return fn if callable(fn) else None


def _resolve(state, name: str):
    """Resolve a contract entry point: module-level function, then ``AppState`` member."""
    fn = _module_fn(name)
    if fn is not None:
        return fn
    if state is not None:
        attr = getattr(state, name, None)
        if callable(attr):
            return attr
    attr = getattr(AppState, name, None)
    return attr if callable(attr) else None


def _invoke(fn, *, state=None, blueprint=None, subgraph_id=None, node_id=None, key=None):
    values = {
        "blueprint": blueprint,
        "state": state,
        "subgraph_id": subgraph_id,
        "node_id": node_id,
        "key": key
        if key is not None
        else (f"{subgraph_id}.{node_id}" if subgraph_id and node_id else None),
        "graphs": blueprint.l3_graphs if blueprint is not None else None,
    }
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - builtins / C callables
        return fn()
    args: list = []
    kwargs: dict = {}
    for pname, param in sig.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        value = _MISSING
        for canonical, aliases in _PARAM_ALIASES.items():
            if pname == canonical or pname in aliases:
                value = values[canonical]
                break
        if value is _MISSING:
            if param.default is not param.empty:
                continue
            pytest.xfail(
                f"{_PENDING}: cannot bind parameter '{pname}' of "
                f"{getattr(fn, '__name__', fn)!r} (contract API still moving)"
            )
        if param.kind is param.POSITIONAL_ONLY:
            args.append(value)
        else:
            kwargs[pname] = value
    return fn(*args, **kwargs)


def _bp_hash(blueprint: ArchBlueprint, state=None) -> str:
    """Content hash of a blueprint (``state.blueprint_hash`` when available)."""
    fn = _module_fn("blueprint_hash")
    if fn is not None:
        return str(_invoke(fn, state=state, blueprint=blueprint))
    if state is not None:
        val = getattr(state, "blueprint_hash", _MISSING)
        if val is not _MISSING and val is not None:
            return str(val() if callable(val) else val)
    payload = json.dumps(
        blueprint.model_dump(mode="json", by_alias=True),
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _l3_key(subgraph_id: str, node_id: str, state=None) -> str:
    """Fully-qualified L3 key; falls back to the documented ``subgraph.node`` format."""
    expected = f"{subgraph_id}.{node_id}"
    fn = _resolve(state, "l3_key")
    if fn is None:
        return expected
    out = _invoke(
        fn,
        state=state,
        blueprint=state.blueprint if state is not None else None,
        subgraph_id=subgraph_id,
        node_id=node_id,
        key=expected,
    )
    assert isinstance(out, str) and out, f"l3_key({subgraph_id!r}, {node_id!r}) returned {out!r}"
    return out


def _l3_state(state, subgraph_id: str, node_id: str):
    fn = _resolve(state, "l3_state")
    if fn is None:
        pytest.xfail(f"{_PENDING}: weasellm.ui.state.l3_state is not implemented")
    return _invoke(
        fn,
        state=state,
        blueprint=state.blueprint,
        subgraph_id=subgraph_id,
        node_id=node_id,
    )


def _as_subgraph(obj, *, state=None, subgraph_id: str = "", node_id: str = ""):
    """Normalise whatever the derivation API returns into a ``SubgraphDef``-like graph."""
    if obj is None and state is not None:
        for attr in (
            "l3_preview",
            "l3_previews",
            "derived_l3",
            "preview_l3",
            "l3_preview_graph",
            "preview",
        ):
            val = getattr(state, attr, _MISSING)
            if val is _MISSING or val is None:
                continue
            obj = val
            break
    if isinstance(obj, SubgraphDef):
        return obj
    if isinstance(obj, ArchBlueprint):
        graphs = obj.l3_graphs
        for key in (f"{subgraph_id}.{node_id}", node_id, subgraph_id):
            if key and key in graphs:
                return graphs[key]
        if len(graphs) == 1:
            return next(iter(graphs.values()))
        raise AssertionError(
            f"derivation returned an ArchBlueprint without an unambiguous preview: {sorted(graphs)}"
        )
    if isinstance(obj, dict):
        if "nodes" in obj:
            return SubgraphDef.model_validate(obj)
        for key in (f"{subgraph_id}.{node_id}", node_id, subgraph_id):
            if key and key in obj:
                return _as_subgraph(obj[key], state=state, subgraph_id=subgraph_id, node_id=node_id)
        if len(obj) == 1:
            return _as_subgraph(next(iter(obj.values())), state=state, subgraph_id=subgraph_id, node_id=node_id)
    if obj is not None:
        if hasattr(obj, "nodes"):
            return obj
        if hasattr(obj, "graph") and hasattr(obj.graph, "nodes"):
            return obj.graph
        if hasattr(obj, "subgraph"):
            return _as_subgraph(obj.subgraph, state=state, subgraph_id=subgraph_id, node_id=node_id)
    raise AssertionError(
        f"cannot interpret {type(obj).__name__} as the derived L3 graph for "
        f"{subgraph_id}.{node_id}"
    )


def _derive_preview(state, subgraph_id: str, node_id: str):
    """Read-only L3 derivation; ``None`` means the module type has no L3 expansion."""
    fn = _resolve(state, "derive_l3_preview")
    if fn is None:
        pytest.xfail(f"{_PENDING}: weasellm.ui.state.derive_l3_preview is not implemented")
    out = _invoke(
        fn,
        state=state,
        blueprint=state.blueprint,
        subgraph_id=subgraph_id,
        node_id=node_id,
    )
    if out is None:
        return None
    return _as_subgraph(out, state=state, subgraph_id=subgraph_id, node_id=node_id)


def _materialize(state, subgraph_id: str, node_id: str) -> str:
    """Explicitly create the custom L3 graph and return the key it was registered under."""
    fn = _resolve(state, "materialize_l3_graph")
    if fn is None:
        pytest.xfail(f"{_PENDING}: weasellm.ui.state.materialize_l3_graph is not implemented")
    expected = _l3_key(subgraph_id, node_id, state=state)
    out = _invoke(
        fn,
        state=state,
        blueprint=state.blueprint,
        subgraph_id=subgraph_id,
        node_id=node_id,
        key=expected,
    )
    if isinstance(out, ArchBlueprint) and out is not state.blueprint:
        state.blueprint = out
    graphs = state.blueprint.l3_graphs
    if expected in graphs:
        return expected
    if len(graphs) == 1:
        return next(iter(graphs))
    raise AssertionError(
        f"materialize_l3_graph({expected!r}) did not register an L3 graph; "
        f"blueprint.l3_graphs={sorted(graphs)}"
    )


def _browse_l3(state, subgraph_id: str, node_id: str) -> bool:
    """Enter L3 the way the UI does; return True when only the legacy path was available."""
    if _resolve(state, "derive_l3_preview") is None:
        try:
            state.dive_into("L1", subgraph_id)
            state.dive_into("L2", node_id)
            state.dive_into("L3", node_id)
        except Exception as exc:  # noqa: BLE001 - reported verbatim as pending
            pytest.xfail(f"{_PENDING}: legacy L3 dive path raised {type(exc).__name__}: {exc}")
        return True
    # The direct derivation must be read-only ...
    preview = _derive_preview(state, subgraph_id, node_id)
    assert preview is not None, (
        f"derive_l3_preview({subgraph_id!r}, {node_id!r}) returned None; "
        "an Attention module must always decompose into an L3 graph"
    )
    # ... and the navigation path must be routed through the same read-only derivation.
    state.dive_into("L1", subgraph_id)
    state.dive_into("L2", node_id)
    state.dive_into("L3", node_id)
    return False


def _exit_to_l0(state) -> None:
    guard = 0
    while len(state.nav_stack) > 1 and guard < 16:
        state.dive_up()
        guard += 1
    assert len(state.nav_stack) == 1, f"could not return to L0, nav_stack={state.nav_stack}"


# ---------------------------------------------------------------------------
# Codegen / model helpers
# ---------------------------------------------------------------------------
def _model_py(blueprint: ArchBlueprint) -> str:
    res = resolve_blueprint(blueprint, proxy=False)
    dag = analyze_dag(res.blueprint)
    assert not [d for d in dag.diagnostics if d.level == "error"], [d.message for d in dag.diagnostics]
    return generate_pytorch(res.blueprint, dag).model_py


def _export_model_py(blueprint: ArchBlueprint, out_dir: Path) -> str:
    export_blueprint(blueprint, out_dir)
    return (out_dir / "full_model" / "model.py").read_text(encoding="utf-8")


def _load_module(model_py: str, tag: str, tmp_path: Path):
    path = tmp_path / f"{tag}.py"
    path.write_text(model_py, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"l3sem_{tag}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_model(blueprint: ArchBlueprint, tag: str, tmp_path: Path, seed: int = 0):
    mod = _load_module(_model_py(blueprint), tag, tmp_path)
    torch.manual_seed(seed)
    return mod.WeaselLMModel().eval()


_CLASS_LINE = re.compile(r"^class (Subgraph_\w+)\(nn\.Module\):")
_ATTN_LINE = re.compile(r"^\s*self\.(\w+) = Attention\(")


def _parse_kwargs(call: str) -> dict[str, str]:
    inner = call[call.index("Attention(") + len("Attention(") :]
    inner = inner.rsplit(")", 1)[0]
    args: dict[str, str] = {}
    for m in re.finditer(r"(\w+)\s*=\s*('([^']*)'|\"([^\"]*)\"|[^,]+)", inner):
        key = m.group(1)
        if m.group(3) is not None:
            value = m.group(3)
        elif m.group(4) is not None:
            value = m.group(4)
        else:
            value = m.group(2)
        args[key] = value.strip()
    return args


def _emitted_attention_args(model_py: str) -> dict[str, dict[str, dict[str, str]]]:
    """Map ``Subgraph_*`` class name -> Attention node id -> emitted ``Attention(...)`` kwargs."""
    out: dict[str, dict[str, dict[str, str]]] = {}
    lines = model_py.splitlines()
    current: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _CLASS_LINE.match(line)
        if m:
            current = m.group(1)
            out.setdefault(current, {})
            i += 1
            continue
        if line.startswith("class "):
            current = None
            i += 1
            continue
        if current is not None:
            m = _ATTN_LINE.match(line)
            if m:
                chunk = line.strip()
                while chunk.count("(") > chunk.count(")") and i + 1 < len(lines):
                    i += 1
                    chunk += " " + lines[i].strip()
                out[current][m.group(1)] = _parse_kwargs(chunk)
        i += 1
    return out


def _as_int(value, what: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise AssertionError(f"{what} must be a concrete integer, got {value!r}")


def _state_with(blueprint: ArchBlueprint) -> AppState:
    state = AppState()
    state.blueprint = blueprint
    state.recompute()
    return state


# ---------------------------------------------------------------------------
# 1. Browsing L3 must not mutate the blueprint
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", ["llama", "photon", "photon_mod_loop"])
def test_browsing_l3_does_not_mutate_blueprint(preset: str) -> None:
    state = AppState()
    state.load_preset(preset)
    blueprint = state.blueprint
    assert blueprint.l3_graphs == {}, f"{preset}: preset must start with no L3 override"

    before = _bp_hash(blueprint, state)
    only_legacy = _browse_l3(state, "llama_block", "attn")
    after_enter = _bp_hash(state.blueprint, state)
    _exit_to_l0(state)
    after_exit = _bp_hash(state.blueprint, state)

    problems: list[str] = []
    if after_enter != before:
        problems.append("entering L3 changed the blueprint hash")
    if after_exit != before:
        problems.append("leaving L3 changed the blueprint hash")
    if state.blueprint.l3_graphs:
        problems.append(f"browsing L3 created override(s) {sorted(state.blueprint.l3_graphs)}")

    if problems:
        detail = f"{preset}: " + "; ".join(problems)
        if only_legacy:
            pytest.xfail(
                f"{_PENDING}: browsing L3 through dive_into still materialises an override "
                f"({detail})"
            )
        pytest.fail(detail)

    assert _bp_hash(state.blueprint, state) == before
    assert state.blueprint.l3_graphs == {}


# ---------------------------------------------------------------------------
# 2. Local-decoder sliding window survives an L3 browse of the encoder
# ---------------------------------------------------------------------------
def test_local_decoder_sliding_window_survives_l3_browse(tmp_path: Path) -> None:
    state = AppState()
    state.load_preset("photon")
    before = _emitted_attention_args(_export_model_py(state.blueprint, tmp_path / "before"))

    local_before = before.get("Subgraph_LocalDecBlock", {})
    assert local_before, "PHOTON must emit a Subgraph_LocalDecBlock"
    assert any(
        a.get("mask_type") == "sliding_window" and _as_int(a.get("window_size"), "local window") == 64
        for a in local_before.values()
    ), f"PHOTON's local decoder must be sliding_window/64 before any L3 work, got {local_before}"

    encoder_before = before.get("Subgraph_LlamaBlock", {})
    assert encoder_before.get("attn", {}).get("mask_type") == "causal", encoder_before

    _materialize(state, "llama_block", "attn")
    after = _emitted_attention_args(_export_model_py(state.blueprint, tmp_path / "after"))

    assert "attn" not in after.get("Subgraph_LlamaBlock", {}), (
        "materialising llama_block.attn did not take over the encoder Attention:\n"
        f"{after.get('Subgraph_LlamaBlock')}"
    )

    local_after = after.get("Subgraph_LocalDecBlock", {})
    assert local_after, "materialising the encoder Attention removed Subgraph_LocalDecBlock"
    assert any(
        a.get("mask_type") == "sliding_window" and _as_int(a.get("window_size"), "local window") == 64
        for a in local_after.values()
    ), (
        "the encoder's L3 override leaked into the local decoder: "
        f"sliding_window/64 was lost, got {local_after}"
    )


# ---------------------------------------------------------------------------
# 3. The override is scoped to one subgraph
# ---------------------------------------------------------------------------
def test_l3_override_is_subgraph_scoped(tmp_path: Path) -> None:
    blueprint = build_photon_preset()
    # ``enc2`` shares ``llama_block`` in the stock preset (legitimate module reuse); to make
    # scope isolation observable it gets its own - initially identical - definition.
    blueprint.subgraphs["enc2_block"] = copy.deepcopy(blueprint.subgraphs["llama_block"])
    for node in blueprint.graph.nodes:
        if node.id == "enc2":
            node.params["subgraph"] = "enc2_block"
    state = _state_with(blueprint)

    expected_key = _l3_key("llama_block", "attn", state=state)
    assert expected_key == "llama_block.attn", (
        f"L3 keys must be fully qualified '<subgraph>.<node>', got {expected_key!r}"
    )

    _materialize(state, "llama_block", "attn")
    keys = set(state.blueprint.l3_graphs)
    assert keys == {expected_key}, (
        f"materialising llama_block.attn must register exactly {{{expected_key!r}}}, got {sorted(keys)}"
    )

    classes = _emitted_attention_args(_model_py(state.blueprint))
    assert "attn" not in classes.get("Subgraph_LlamaBlock", {}), (
        "the materialised graph did not take over llama_block.attn"
    )
    for cls in ("Subgraph_Enc2Block", "Subgraph_LocalDecBlock"):
        node_args = classes.get(cls, {}).get("attn")
        assert node_args is not None, f"{cls}.attn is missing from the emitted code: {sorted(classes)}"
        if cls == "Subgraph_Enc2Block":
            assert node_args.get("mask_type") == "causal", f"{cls}.attn was overridden: {node_args}"
            assert _as_int(node_args.get("window_size"), f"{cls}.attn window") == 0, node_args
        else:
            assert node_args.get("mask_type") == "sliding_window", f"{cls}.attn was overridden: {node_args}"
            assert _as_int(node_args.get("window_size"), f"{cls}.attn window") == 64, node_args

    # Legitimate reuse: Repeat nodes keep pointing at their own definitions.
    repeats = {n.id: str(n.params.get("subgraph", "")) for n in state.blueprint.graph.nodes if n.type == "Repeat"}
    assert repeats == {
        "enc1": "llama_block",
        "enc2": "enc2_block",
        "local_dec": "local_dec_block",
    }, f"materialisation rewired legitimate Repeat bindings: {repeats}"


def test_l3_state_distinguishes_native_from_materialized() -> None:
    blueprint = build_llama_preset()
    state = _state_with(blueprint)
    before = _l3_state(state, "llama_block", "attn")
    assert before is not None
    _materialize(state, "llama_block", "attn")
    after = _l3_state(state, "llama_block", "attn")
    assert after is not None
    assert after != before, (
        "l3_state() must distinguish a native module from an explicitly materialised "
        f"custom graph, both returned {before!r}"
    )


# ---------------------------------------------------------------------------
# 4. Derived preview inherits real params and injects no wrangle
# ---------------------------------------------------------------------------
def test_derived_preview_inherits_real_params_and_has_no_wrangle() -> None:
    blueprint = build_llama_preset()
    attn = next(n for n in blueprint.subgraphs["llama_block"].nodes if n.id == "attn")
    attn.params["mask_type"] = "sliding_window"
    attn.params["window_size"] = 64
    state = _state_with(blueprint)

    preview = _derive_preview(state, "llama_block", "attn")
    assert preview is not None, "an Attention module must always decompose into an L3 preview"
    nodes = list(preview.nodes)
    assert not any(n.type == "TensorWrangle" for n in nodes), (
        "a derived L3 preview must not inject a sample TensorWrangle: "
        f"{[n.id for n in nodes if n.type == 'TensorWrangle']}"
    )

    cores = [n for n in nodes if n.type in ("SDPA_Core", "Attention")]
    assert cores, f"derived preview has no attention core: {[(n.id, n.type) for n in nodes]}"
    for core in cores:
        assert core.params.get("mask_type") == "sliding_window", (
            f"derived core {core.id!r} lost the real mask_type: {core.params}"
        )
        assert _as_int(core.params.get("window_size"), f"{core.id}.window_size") == 64, (
            f"derived core {core.id!r} lost the real window_size: {core.params}"
        )

    # A blueprint that has no custom operators must never grow one, module by module.
    derivable = 0
    for node in blueprint.subgraphs["llama_block"].nodes:
        derived = _derive_preview(state, "llama_block", node.id)
        if derived is None:
            # Module types without an L3 primitive expansion (RMSNorm/Add/...) stay native.
            continue
        derivable += 1
        injected = [n.id for n in derived.nodes if n.type == "TensorWrangle"]
        assert not injected, f"deriving the {node.type} module {node.id!r} injected a TensorWrangle"
    assert derivable >= 2, (
        "expected at least the Attention and SwiGLU modules to decompose, "
        f"got {derivable}"
    )


# ---------------------------------------------------------------------------
# 5. Explicit materialisation preserves outputs and gradients
# ---------------------------------------------------------------------------
def test_materialize_preserves_outputs_and_gradients(tmp_path: Path) -> None:
    blueprint = build_proxy_blueprint(build_photon_preset())
    state = _state_with(blueprint)

    native = _build_model(blueprint, "photon_native", tmp_path, seed=20240612)
    vocab = blueprint.global_config.vocab_size
    torch.manual_seed(99)
    x = torch.randint(0, vocab, (2, 16))

    with torch.no_grad():
        logits_native = native(x).detach().clone()
    native.zero_grad(set_to_none=True)
    native(x).sum().backward()
    native_state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    native_grads = {k: p.grad.detach().clone() for k, p in native.named_parameters() if p.grad is not None}

    _materialize(state, "llama_block", "attn")
    # The takeover must be real, otherwise the comparison below is native-vs-native.
    classes = _emitted_attention_args(_model_py(state.blueprint))
    assert "attn" not in classes.get("Subgraph_LlamaBlock", {}), (
        "materialise_l3_graph did not actually route llama_block.attn through the L3 module"
    )
    materialized = _build_model(state.blueprint, "photon_materialized", tmp_path, seed=7)

    missing, unexpected = materialized.load_state_dict(native_state, strict=False)
    print(f"[materialize] missing keys: {missing}")
    print(f"[materialize] unexpected keys: {unexpected}")
    lost_weights = [
        k
        for k in missing
        if k.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"))
    ]
    assert not lost_weights, (
        f"attention weights did not survive materialisation (missing={missing}, unexpected={unexpected})"
    )

    with torch.no_grad():
        logits_materialized = materialized(x).detach().clone()
    assert torch.allclose(logits_native, logits_materialized, atol=1e-5, rtol=1e-5), (
        "materialising llama_block.attn changed PHOTON's outputs: "
        f"max|Δ|={(logits_native - logits_materialized).abs().max().item():.3e}"
    )

    materialized.zero_grad(set_to_none=True)
    materialized(x).sum().backward()
    materialized_grads = {
        k: p.grad.detach().clone() for k, p in materialized.named_parameters() if p.grad is not None
    }

    def _paired(native_key: str) -> str:
        if native_key in materialized_grads:
            return native_key
        suffix = native_key[native_key.index("attn.") :]
        candidates = [k for k in materialized_grads if k.endswith(suffix)]
        assert candidates, f"no materialised counterpart for {native_key!r}; grads={sorted(materialized_grads)}"
        return candidates[0]

    for probe in ("enc1.0.attn.q_proj.weight", "local_dec.0.attn.q_proj.weight"):
        assert probe in native_grads, f"native model has no gradient for {probe!r}"
        counterpart = _paired(probe)
        assert torch.allclose(native_grads[probe], materialized_grads[counterpart], atol=1e-5, rtol=1e-5), (
            f"gradient of {probe!r} vs {counterpart!r} changed after materialisation: "
            f"max|Δ|={(native_grads[probe] - materialized_grads[counterpart]).abs().max().item():.3e}"
        )


# ---------------------------------------------------------------------------
# 6. Static parameter accounting matches the real deduplicated parameters
# ---------------------------------------------------------------------------
def test_static_params_match_real_params_after_materialize(tmp_path: Path) -> None:
    blueprint = build_proxy_blueprint(build_photon_preset())
    state = _state_with(blueprint)
    key = _materialize(state, "llama_block", "attn")

    # A *user-created* custom operator: two parameters (1 scalar + 4x8 matrix = 33).
    l3 = state.blueprint.l3_graphs[key]
    out_port = l3.outputs[0] if l3.outputs else "out"
    out_edge = next(e for e in l3.edges if e.target == f"out:{out_port}")
    upstream = out_edge.source
    out_edge.source = "wrangle_custom:out"
    l3.nodes.append(
        NodeDef(
            id="wrangle_custom",
            type="TensorWrangle",
            params={
                "label": "custom",
                "inputs": ["x"],
                "outputs": ["out"],
                "init_code": "self.lam = nn.Parameter(torch.tensor(2.0))\nself.proj = nn.Parameter(torch.zeros(4, 8))",
                "forward_code": "out = x * self.lam + self.proj.mean()",
                "output_shapes": {"out": "same_as(x)"},
            },
            position=(0.0, 0.0),
        )
    )
    l3.edges.append(EdgeDef(id="l3_wrangle_in", **{"from": upstream, "to": "wrangle_custom:x"}))

    res = resolve_blueprint(state.blueprint, proxy=False)
    dag = analyze_dag(res.blueprint)
    assert not [d for d in dag.diagnostics if d.level == "error"], [d.message for d in dag.diagnostics]
    inf = infer_shapes_and_ledger(res.blueprint, dag)
    assert not [d for d in inf.diagnostics if d.level == "error"], [d.message for d in inf.diagnostics]

    mod = _load_module(generate_pytorch(res.blueprint, dag).model_py, "params_probe", tmp_path)
    torch.manual_seed(0)
    model = mod.WeaselLMModel()
    real = sum(p.numel() for p in set(model.parameters()))
    wrangle = sorted(
        (k, tuple(p.shape)) for k, p in model.named_parameters() if "wrangle_custom" in k
    )
    assert wrangle, "the custom TensorWrangle did not reach the exported model"
    assert inf.ledger.total_params == real, (
        "static ledger disagrees with the real deduplicated parameters after materialisation: "
        f"ledger={inf.ledger.total_params:,} real={real:,} delta={inf.ledger.total_params - real:+,} "
        f"(custom-op params: {wrangle})"
    )


# ---------------------------------------------------------------------------
# 7. Legacy .loom files (bare L3 key) and checkpoints stay compatible
# ---------------------------------------------------------------------------
def _legacy_l3_attention() -> dict:
    """The L3 attention graph exactly as the pre-fix editor wrote it (bare ``attn`` key)."""
    return {
        "inputs": ["x"],
        "outputs": ["out"],
        "nodes": [
            {"id": "q_proj", "type": "Linear", "params": {"in_dim": "$d_model", "out_dim": "$d_model", "bias": False}, "position": [135.0, 25.0]},
            {"id": "k_proj", "type": "Linear", "params": {"in_dim": "$d_model", "out_dim": "$kv_dim", "bias": False}, "position": [135.0, 165.0]},
            {"id": "v_proj", "type": "Linear", "params": {"in_dim": "$d_model", "out_dim": "$kv_dim", "bias": False}, "position": [135.0, 305.0]},
            {
                "id": "sdpa",
                "type": "SDPA_Core",
                "params": {
                    "mask_type": "causal",
                    "window_size": 512,
                    "scale": 0.0,
                    "n_heads": "$n_heads",
                    "n_kv_heads": "$n_kv_heads",
                    "rope_mode": "self",
                },
                "position": [290.0, 165.0],
            },
            {
                "id": "wrangle_1",
                "type": "TensorWrangle",
                "params": {
                    "label": "custom tensor op",
                    "inputs": ["x"],
                    "outputs": ["out"],
                    "init_code": "self.lam = nn.Parameter(torch.tensor(1.0))",
                    "forward_code": "out = self.lam * x",
                    "output_shapes": {"out": "same_as(x)"},
                },
                "position": [450.0, 165.0],
            },
            {"id": "o_proj", "type": "Linear", "params": {"in_dim": "$d_model", "out_dim": "$d_model", "bias": False}, "position": [650.0, 165.0]},
        ],
        "edges": [
            {"id": "l3_e1", "from": "in:x", "to": "q_proj:x"},
            {"id": "l3_e2", "from": "in:x", "to": "k_proj:x"},
            {"id": "l3_e3", "from": "in:x", "to": "v_proj:x"},
            {"id": "l3_e4", "from": "q_proj:out", "to": "sdpa:q"},
            {"id": "l3_e5", "from": "k_proj:out", "to": "sdpa:k"},
            {"id": "l3_e6", "from": "v_proj:out", "to": "sdpa:v"},
            {"id": "l3_e7", "from": "sdpa:out", "to": "wrangle_1:x"},
            {"id": "l3_e8", "from": "wrangle_1:out", "to": "o_proj:x"},
            {"id": "l3_e9", "from": "o_proj:out", "to": "out:out"},
        ],
    }


def _write_legacy_loom(path: Path) -> Path:
    data = json.loads(build_llama_preset().model_dump_json(by_alias=True))
    data["global_config"].update(
        {"vocab_size": 128, "d_model": 128, "n_heads": 4, "n_kv_heads": 2, "n_layers": 2, "max_seq_len": 512}
    )
    data["l3_graphs"] = {"attn": _legacy_l3_attention()}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def test_old_loom_and_checkpoint_compat(tmp_path: Path) -> None:
    loom = _write_legacy_loom(tmp_path / "legacy.loom")
    state = AppState()
    state.load_loom(loom)

    assert state.blueprint.l3_graphs, "the legacy bare 'attn' L3 graph was dropped on load"
    assert len(state.blueprint.l3_graphs) == 1, sorted(state.blueprint.l3_graphs)

    out = tmp_path / "legacy_export"
    model_py = _export_model_py(state.blueprint, out)
    classes = _emitted_attention_args(model_py)
    assert "attn" not in classes.get("Subgraph_LlamaBlock", {}), (
        "the legacy bare 'attn' override no longer reaches llama_block.attn:\n"
        f"{classes.get('Subgraph_LlamaBlock')}"
    )

    mod = _load_module(model_py, "legacy_export", tmp_path)
    torch.manual_seed(3)
    model = mod.WeaselLMModel().eval()
    vocab = state.blueprint.global_config.vocab_size
    torch.manual_seed(11)
    x = torch.randint(0, vocab, (2, 8))
    with torch.no_grad():
        expected = model(x).detach().clone()

    checkpoint = tmp_path / "legacy_state_dict.pt"
    torch.save(model.state_dict(), checkpoint)

    fresh = _load_module(model_py, "legacy_export_fresh", tmp_path).WeaselLMModel().eval()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    incompatible = fresh.load_state_dict(state_dict, strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys

    with torch.no_grad():
        restored = fresh(x).detach().clone()
    assert torch.equal(expected, restored), (
        "state_dict() save/load round-trip changed outputs: "
        f"max|Δ|={(expected - restored).abs().max().item():.3e}"
    )


# ---------------------------------------------------------------------------
# 9. Repeated browse / save / reload / export keeps the computation identical
# ---------------------------------------------------------------------------
def test_repeat_browse_save_load_export_stable(tmp_path: Path) -> None:
    state = AppState()
    state.blueprint.global_config.vocab_size = 128
    state.blueprint.global_config.d_model = 128
    state.blueprint.global_config.n_heads = 4
    state.blueprint.global_config.n_kv_heads = 2
    state.blueprint.global_config.n_layers = 2
    state.recompute()

    # Reference: the same project, never browsed.  Browsing must not change semantics.
    reference = AppState()
    reference.blueprint.global_config.vocab_size = 128
    reference.blueprint.global_config.d_model = 128
    reference.blueprint.global_config.n_heads = 4
    reference.blueprint.global_config.n_kv_heads = 2
    reference.blueprint.global_config.n_layers = 2
    reference.recompute()
    reference_bytes = _export_model_py(reference.blueprint, tmp_path / "export_reference").encode("utf-8")

    for _ in range(3):
        state.dive_into("L1", "llama_block")
        state.dive_into("L2", "attn")
        state.dive_into("L3", "attn")
        _exit_to_l0(state)
        assert state.active_graph == "diagram"

    loom = tmp_path / "roundtrip.loom"
    state.save_loom(loom)

    reloaded = AppState()
    reloaded.load_loom(loom)

    out_a = tmp_path / "export_a"
    out_b = tmp_path / "export_b"
    bytes_a = _export_model_py(reloaded.blueprint, out_a).encode("utf-8")
    bytes_b = _export_model_py(reloaded.blueprint, out_b).encode("utf-8")
    assert bytes_a == bytes_b, "exporting the reloaded project twice produced different model.py bytes"
    assert bytes_a == reference_bytes, (
        "browsing L3 before saving/reloading changed the exported computation graph "
        "(model.py differs from the never-browsed reference)"
    )

    vocab = reloaded.blueprint.global_config.vocab_size
    torch.manual_seed(21)
    x = torch.randint(0, vocab, (2, 8))
    module_a = _load_module(bytes_a.decode("utf-8"), "stable_a", tmp_path)
    module_ref = _load_module(reference_bytes.decode("utf-8"), "stable_ref", tmp_path)
    torch.manual_seed(5)
    model_a = module_a.WeaselLMModel().eval()
    torch.manual_seed(5)
    model_ref = module_ref.WeaselLMModel().eval()
    with torch.no_grad():
        logits_a = model_a(x)
        logits_ref = model_ref(x)
    assert torch.equal(logits_a, logits_ref), (
        "browsing L3 before saving/reloading changed the outputs: "
        f"max|Δ|={(logits_a - logits_ref).abs().max().item():.3e}"
    )
