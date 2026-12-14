"""RC2 Phase B: Wind-Tunnel correctness.

Covers the explicit execution contract (device/dtype, honest autocast + GradScaler
reporting, bf16/sm_70 refusal), non-finite abort, explicit tokenizer validation,
equal-param comparison modes, the Proxy Fidelity Report, the Wind-Tunnel lifecycle /
``last_run.json`` schema, and the removal of the renderer's ``lm_head``/``embed`` name
hard-codes.
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset
from weasellm.presets.photon import build_photon_preset
from weasellm.ui import diagram
from weasellm.ui import state as state_mod
from weasellm.ui.state import (
    AppState,
    WT_CANCELLED,
    WT_COMPLETED,
    WT_FAILED,
    WT_IDLE,
    WT_RUNNING,
    WT_STATUSES,
    build_proxy_fidelity_report,
    normalize_wt_status,
    wind_tunnel_compare_label,
    wind_tunnel_failure_message,
)

FIDELITY_KEYS = [
    "topology",
    "residual",
    "head_dim",
    "gqa",
    # Both depths are reported: a fully-tied loop keeps physical depth 1 while its
    # execution depth is `times` (and only the execution depth changes under scaling).
    "physical_depth",
    "depth",
    "vocabulary",
    "binding",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _small_blueprint():
    """A tiny llama-shaped blueprint: fast export/instantiation, same topology."""
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 256, 64, 4, 2
    gc.n_layers, gc.max_seq_len = 1, 32
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = 256, 64, 2, 1
    ps.layer_ratio = 0.25
    return bp


@pytest.fixture(scope="session")
def bench_bundle(tmp_path_factory):
    """Export the *default* llama bundle once and import its generated bench module.

    The default preset is used on purpose: other Wind-Tunnel tests in this suite import
    ``model_proxy`` from an identical default-llama bundle, so the cached module is
    always the same model.  (A different preset here would poison their imports.)
    """
    out = tmp_path_factory.mktemp("rc2wt_bundle") / "bundle"
    export_blueprint(build_llama_preset(), out)
    wind_tunnel = out / "wind_tunnel"
    if str(wind_tunnel) not in sys.path:
        sys.path.insert(0, str(wind_tunnel))
    spec = importlib.util.spec_from_file_location("rc2wt_bench", wind_tunnel / "bench.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    vocab = int(json.loads((wind_tunnel / "baseline_spec.json").read_text(encoding="utf-8"))["vocab_size"])
    return module, out, vocab


def _batches(bench, vocab: int, steps: int = 1):
    return bench._build_batches(
        vocab_size=vocab,
        batch_size=2,
        seq_len=16,
        seed=42,
        total_steps=steps,
        val_steps=1,
        synthetic=True,
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _walk_texts(tag: str) -> list[str]:
    import dearpygui.dearpygui as dpg

    texts: list[str] = []

    def walk(node) -> None:
        for child in dpg.get_item_children(node, 1) or []:
            if dpg.get_item_type(child).endswith("mvText"):
                try:
                    texts.append(str(dpg.get_value(child)))
                except Exception:  # noqa: BLE001 - item mid-rebuild
                    pass
            walk(child)

    walk(tag)
    return texts


# ---------------------------------------------------------------------------
# 1. Explicit device / dtype plumbing
# ---------------------------------------------------------------------------
def test_device_and_dtype_are_resolved_explicitly(bench_bundle) -> None:
    bench, _out, _vocab = bench_bundle

    plan = bench.resolve_execution("cpu", "fp32")
    report = plan.report()
    assert plan.device.type == "cpu"
    assert report["requested_device"] == "cpu"
    assert report["requested_dtype"] == "fp32"
    assert report["device"] == "cpu"
    assert report["dtype"] == "fp32"
    assert report["autocast"] is False and report["autocast_dtype"] is None
    assert report["grad_scaler"] is False
    assert report["device_name"]
    assert set(report) >= {
        "requested_device", "requested_dtype", "device", "device_name", "capability",
        "dtype", "torch_dtype", "autocast", "autocast_requested", "autocast_dtype",
        "grad_scaler", "bfloat16_supported", "fallback_reason", "notes",
    }

    bf16 = bench.resolve_execution("cpu", "bf16")
    assert bf16.dtype_name == "bf16" and bf16.autocast is True and bf16.grad_scaler is False

    fp16 = bench.resolve_execution("cpu", "fp16")
    assert fp16.dtype_name == "fp16" and fp16.autocast is True

    with pytest.raises(ValueError, match="unknown --dtype"):
        bench.resolve_execution("cpu", "tf32")
    with pytest.raises((RuntimeError, ValueError), match="cuda"):
        bench.resolve_execution("cuda:99", "fp32")


def test_app_state_passes_device_and_dtype_to_bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The GUI controls are stored on AppState and reach bench.py as --device/--dtype."""
    state = AppState()
    small = _small_blueprint()
    state.blueprint = small
    state.recompute()
    state.wt_device = "cuda:1"
    state.wt_dtype = "bf16"
    state.wt_compare_mode = "total"
    state.wt_equal_tokens = False
    captured: dict[str, list[str]] = {}

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = list(cmd)
            self.returncode = None
            self.stdout = io.StringIO("")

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
    assert state.wt_status == WT_RUNNING
    cmd = captured["cmd"]
    assert cmd[cmd.index("--device") + 1] == "cuda:1"
    assert cmd[cmd.index("--dtype") + 1] == "bf16"
    assert cmd[cmd.index("--compare-mode") + 1] == "total"
    assert "--no-equal-tokens" in cmd
    assert cmd[cmd.index("--tokenizer") + 1] == "bytes"
    assert cmd[cmd.index("--fidelity-report") + 1].endswith("fidelity_report.json")
    # The results file is already RUNNING, next to the bundle.
    payload = json.loads((out / "wind_tunnel" / "last_run.json").read_text(encoding="utf-8"))
    assert payload["status"] == WT_RUNNING
    assert payload["controls"]["device"] == "cuda:1"
    assert payload["controls"]["dtype"] == "bf16"
    assert payload["controls"]["compare_mode"] == "total"


# ---------------------------------------------------------------------------
# 2. Honest autocast + fp16 policy
# ---------------------------------------------------------------------------
def test_bf16_on_sm70_is_refused_and_falls_back_to_fp16(bench_bundle) -> None:
    bench, _out, _vocab = bench_bundle

    name, reason = bench.resolve_dtype("bf16", "cuda", (7, 0))
    assert name == "fp16"
    assert reason is not None and "sm_70" in reason and "fp16" in reason
    assert "fall" in reason.lower()

    # Working bf16 hardware keeps the request; fp16 is never refused.
    assert bench.resolve_dtype("bf16", "cuda", (8, 0)) == ("bf16", None)
    assert bench.resolve_dtype("bf16", "cuda", (7, 5))[0] == "fp16"
    assert bench.resolve_dtype("fp16", "cuda", (7, 0)) == ("fp16", None)
    assert bench.resolve_dtype("bf16", "cpu", None) == ("bf16", None)

    plan = bench.ExecutionPlan(
        requested_device="cuda:0",
        requested_dtype="bf16",
        device=torch.device("cpu"),  # report only; no allocation
        dtype_name="fp16",
        torch_dtype=torch.float16,
        autocast=True,
        grad_scaler=True,
        capability=(7, 0),
        device_name="Tesla V100-SXM2-16GB",
        bfloat16_supported=False,
        fallback_reason=reason,
    )
    report = plan.report()
    assert report["dtype"] == "fp16"
    assert report["bfloat16_supported"] is False
    assert report["fallback_reason"] == reason


def test_autocast_is_reported_honestly(bench_bundle, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, _out, vocab = bench_bundle
    train, val = _batches(bench, vocab)

    # fp32: autocast must never be claimed.
    res = bench.train_one_run(
        "Proxy", bench.WeaselLMModel(), 42, train, val, 3e-4, torch.device("cpu"), None,
        bench.resolve_execution("cpu", "fp32"),
    )
    execution = res["execution"]
    assert execution["requested_dtype"] == "fp32" and execution["dtype"] == "fp32"
    assert execution["autocast"] is False and execution["autocast_dtype"] is None
    assert execution["grad_scaler"] is False

    # fp16: verified autocast + a GradScaler, both reported.
    res = bench.train_one_run(
        "Proxy", bench.WeaselLMModel(), 42, train, val, 3e-4, torch.device("cpu"), None,
        bench.resolve_execution("cpu", "fp16"),
    )
    execution = res["execution"]
    assert execution["requested_dtype"] == "fp16" and execution["dtype"] == "fp16"
    assert execution["autocast"] is True
    assert execution["autocast_dtype"] == "float16"
    assert execution["grad_scaler"] is True
    assert execution["notes"] == []

    # If autocast silently does nothing, the run must NOT claim it happened.
    plan = bench.resolve_execution("cpu", "fp16")
    import contextlib

    monkeypatch.setattr(bench, "_autocast_context", lambda _plan: contextlib.nullcontext())
    res = bench.train_one_run(
        "Proxy", bench.WeaselLMModel(), 42, train, val, 3e-4, torch.device("cpu"), None, plan,
    )
    execution = res["execution"]
    assert execution["autocast"] is False and execution["autocast_dtype"] is None
    assert any("autocast" in note for note in execution["notes"])


# ---------------------------------------------------------------------------
# 3. Non-finite detection aborts the run
# ---------------------------------------------------------------------------
def test_non_finite_loss_aborts_the_run_naming_the_tensor(bench_bundle) -> None:
    bench, _out, vocab = bench_bundle
    train, val = _batches(bench, vocab)

    class NaNLoss(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(()))

        def forward(self, ids, labels=None):
            loss = self.p * float("nan")
            return ids, loss, {"ce_loss": loss, "aux_loss": loss.new_zeros(())}

    with pytest.raises(bench.NonFiniteError) as excinfo:
        bench.train_one_run(
            "NaNModel", NaNLoss(), 42, train, val, 3e-4, torch.device("cpu"), None
        )
    assert excinfo.value.kind == "loss"
    assert excinfo.value.tensor_name == "NaNModel.loss"
    assert "non-finite loss" in str(excinfo.value)


def test_non_finite_gradients_and_updates_abort(bench_bundle) -> None:
    bench, _out, _vocab = bench_bundle

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    model[0].weight.grad = torch.full_like(model[0].weight, float("nan"))
    model[1].weight.grad = torch.full_like(model[1].weight, float("inf"))
    with pytest.raises(bench.NonFiniteError) as excinfo:
        bench._check_gradients(model, "Proxy")
    assert excinfo.value.kind == "gradient"
    # First bad tensor in named_parameters order, not "some" tensor.
    assert excinfo.value.tensor_name == "Proxy.0.weight.grad"

    parameters = torch.nn.Linear(2, 2)
    with torch.no_grad():
        parameters.weight[0, 0] = float("inf")
    with pytest.raises(bench.NonFiniteError) as excinfo:
        bench._check_parameter_updates(parameters, "Proxy")
    assert excinfo.value.kind == "parameter update"
    assert excinfo.value.tensor_name == "Proxy.weight"


def test_cli_aborts_with_failed_status_on_non_finite_loss(tmp_path: Path, bench_bundle) -> None:
    """The *script* exits non-zero with FAILED and a first-bad-tensor message."""
    bench, out, _vocab = bench_bundle
    fake = tmp_path / "fake_bundle" / "wind_tunnel"
    fake.mkdir(parents=True)
    (fake / "bench.py").write_text(
        (out / "wind_tunnel" / "bench.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (fake / "model_proxy.py").write_text(
        """
import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()
        self.proj = nn.Linear(dim, dim)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class SwiGLU(nn.Module):
    def __init__(self, dim, mult=2.6667):
        super().__init__()
        self.proj = nn.Linear(dim, dim)


class WeaselLMModel(nn.Module):
    SEMANTICS = {
        "embedding": ["emb"], "head": ["head"], "vocab_size": 256,
        "param_roles": {"emb": "embedding", "head": "head"},
    }

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.ones(()))
        self.emb = nn.Embedding(256, 8)
        self.head = nn.Linear(8, 256, bias=False)

    def count_params_by_role(self):
        return {"embedding": 2048, "head": 2048, "extra_head": 0, "body": 1}

    def vocabulary(self):
        return 256

    def forward(self, ids, labels=None):
        loss = self.p * float("nan")
        logits = torch.zeros(ids.size(0), ids.size(1), 256)
        return logits, loss, {"ce_loss": loss, "aux_loss": loss.new_zeros(())}
""",
        encoding="utf-8",
    )
    (fake / "baseline_spec.json").write_text(
        json.dumps(
            {
                "vocab_size": 256, "d_model": 8, "n_layers": 1, "n_heads": 1,
                "n_kv_heads": 1, "ffn_mult": 2.6667, "body_params": 1,
                "flops_per_token": None, "proxy_flops_per_token": None,
            }
        ),
        encoding="utf-8",
    )
    log = tmp_path / "nan.jsonl"
    result = subprocess.run(
        [
            sys.executable, "bench.py", "--synthetic", "--max_tokens", "128",
            "--seq_len", "16", "--batch_size", "2", "--seeds", "42",
            "--device", "cpu", "--dtype", "fp32", "--log_jsonl", str(log),
        ],
        cwd=fake, capture_output=True, text=True, timeout=180,
    )
    # Exit codes are distinct on purpose: 2 = refused configuration, 3 = numerical failure.
    assert result.returncode == 3, (result.stdout, result.stderr)
    assert "[wind tunnel] FAILED: non-finite loss in Proxy.loss" in result.stdout
    failed = [record for record in _read_jsonl(log) if record.get("event") == "failed"]
    assert failed and failed[0]["tensor"] == "Proxy.loss"
    assert failed[0]["kind"] == "loss"


# ---------------------------------------------------------------------------
# 4. Explicit tokenizer selection + vocabulary validation
# ---------------------------------------------------------------------------
def test_tokenizer_must_be_selected_explicitly_and_fit_the_model(
    bench_bundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench, _out, _vocab = bench_bundle

    with pytest.raises(ValueError, match="no tokenizer selected"):
        bench._build_tokenizer(4096, None)
    with pytest.raises(ValueError, match="at least 256"):
        bench._build_tokenizer(128, "bytes")

    encode, eos = bench._build_tokenizer(4096, "bytes")
    assert eos == 0
    assert encode("hello") == list(b"hello")

    class FakeTokenizer:
        vocab_size = 60000
        eos_token_id = 1

        @classmethod
        def from_pretrained(cls, _name):
            return cls()

        def encode(self, _text, add_special_tokens=False):
            return [1, 2, 3]

        def __len__(self):
            return int(self.vocab_size)

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=FakeTokenizer))
    with pytest.raises(ValueError, match="does not fit") as excinfo:
        bench._build_tokenizer(4096, "fake/large")
    message = str(excinfo.value)
    assert "60000" in message and "4096" in message and "proxy_scale.vocab_size" in message

    class SmallTokenizer(FakeTokenizer):
        vocab_size = 1000

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=SmallTokenizer))
    encode, eos = bench._build_tokenizer(4096, "fake/small")
    assert encode("whatever") == [1, 2, 3] and eos == 1

    class OutOfRangeTokenizer(SmallTokenizer):
        def encode(self, _text, add_special_tokens=False):
            return [5000]

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=OutOfRangeTokenizer))
    encode, _eos = bench._build_tokenizer(4096, "fake/out-of-range")
    with pytest.raises(ValueError, match="outside this model's vocabulary"):
        encode("x")

    # No installed-tokenizer auto-detection: a corpus run without --tokenizer fails.
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the sky is blue\nthe sea is deep\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    with pytest.raises(ValueError, match="no tokenizer selected"):
        bench._build_batches(
            vocab_size=4096,
            batch_size=2,
            seq_len=8,
            seed=1,
            total_steps=1,
            val_steps=1,
            synthetic=False,
            tokenizer_name=None,
            dataset_file=corpus,
        )


# ---------------------------------------------------------------------------
# 5. Comparison modes: equal body params / equal total params / equal tokens
# ---------------------------------------------------------------------------
def test_equal_param_comparison_modes_arithmetic(bench_bundle) -> None:
    bench, _out, _vocab = bench_bundle
    proxy = bench.WeaselLMModel()
    counts = proxy.count_params_by_role()
    body_target = counts["body"]
    total_target = sum(counts.values())

    body_spec = bench.solve_baseline_spec(body_target, "body", 4096)
    total_spec = bench.solve_baseline_spec(total_target, "total", 4096)
    assert body_spec["match_mode"] == "body" and total_spec["match_mode"] == "total"
    assert body_spec["target_params"] == body_target
    assert total_spec["target_params"] == total_target
    assert abs(body_spec["body_params"] - body_target) / body_target < 0.05
    assert abs(total_spec["total_params"] - total_target) / total_target < 0.05
    assert body_spec["match_error"] <= 0.05 and total_spec["match_error"] <= 0.05
    assert body_spec["target_params"] != total_spec["target_params"]
    # Matching different parametrisations picks different baseline shapes: the same
    # parameter count means something else when the tied vocabulary is included.
    body_par = bench.solve_baseline_spec(1_000_000, "body", 4096)
    total_par = bench.solve_baseline_spec(1_000_000, "total", 4096)
    assert abs(body_par["body_params"] - 1_000_000) / 1_000_000 < 0.2
    assert abs(total_par["total_params"] - 1_000_000) / 1_000_000 < 0.2
    assert (body_par["d_model"], body_par["n_layers"]) != (
        total_par["d_model"],
        total_par["n_layers"],
    )

    # The analytical numbers describe the model the solver actually builds.
    model = bench.LlamaBaseline(**bench._baseline_kwargs(total_spec))
    actual_total = sum(p.numel() for p in model.parameters())
    assert actual_total == total_spec["total_params"]
    actual_body = actual_total - total_spec["vocab_size"] * total_spec["d_model"]
    assert actual_body == total_spec["body_params"]

    batches = [torch.zeros(2, 4, dtype=torch.long) for _ in range(4)]
    assert len(bench._baseline_batches(batches, True)) == 4
    assert len(bench._baseline_batches(batches, False)) == 2


# ---------------------------------------------------------------------------
# 6. Proxy Fidelity Report
# ---------------------------------------------------------------------------
def test_fidelity_report_photon_preserves_gqa() -> None:
    report = build_proxy_fidelity_report(build_photon_preset())
    rows = {row["key"]: row for row in report["rows"]}
    assert list(rows) == FIDELITY_KEYS
    # RC2 FIX: the proxy derives n_kv_heads from the original ratio (16:4 -> 4:1),
    # so the default Photon proxy no longer silently changes the GQA grouping.
    assert rows["gqa"]["status"] == "PRESERVED"
    assert rows["gqa"]["before"] == "4:1" and rows["gqa"]["after"] == "4:1"
    assert rows["gqa"]["display"] == "PRESERVED"
    assert rows["topology"]["status"] == "PRESERVED"
    assert rows["residual"]["status"] == "PRESERVED"
    assert rows["head_dim"]["status"] == "PRESERVED"
    assert rows["binding"]["status"] == "PRESERVED"
    # Vocabulary and execution depth are still deliberately downscaled (documented).
    assert rows["vocabulary"]["status"] == "CHANGED"
    assert rows["depth"]["status"] == "CHANGED"
    assert not any("GQA" in notice for notice in report["notices"])
    assert any("Execution depth changed" in notice for notice in report["notices"])


def test_fidelity_report_llama_preserved_axes() -> None:
    """A ratio-preserving proxy keeps llama's structure, GQA included."""
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = 8192, 512, 8, 2
    gc.n_layers, gc.max_seq_len = 8, 128
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = 4096, 256, 4, 1
    ps.layer_ratio = 0.25

    report = build_proxy_fidelity_report(bp)
    rows = {row["key"]: row for row in report["rows"]}
    assert rows["gqa"]["status"] == "PRESERVED" and rows["gqa"]["before"] == "4:1"
    assert rows["depth"]["before"] == "8" and rows["depth"]["after"] == "2"
    assert rows["depth"]["display"] == "8 → 2"
    assert rows["vocabulary"]["display"] == "8192 → 4096"
    assert rows["topology"]["status"] == "PRESERVED"
    assert rows["residual"]["status"] == "PRESERVED"
    assert rows["head_dim"]["status"] == "PRESERVED"
    assert rows["binding"]["status"] == "PRESERVED"
    assert not any("GQA" in notice for notice in report["notices"])
    assert any("Execution depth changed 8 → 2" in notice for notice in report["notices"])

    # The default proxy_scale (16/4 with n_heads=4) is now derived to 4/1, so the
    # default llama proxy is ratio-preserving too - it must not report a silent change.
    default_rows = {row["key"]: row for row in build_proxy_fidelity_report(build_llama_preset())["rows"]}
    assert default_rows["gqa"]["status"] == "PRESERVED"
    assert default_rows["gqa"]["display"] == "PRESERVED"


def test_bench_and_state_agree_on_the_fidelity_report(tmp_path: Path, bench_bundle) -> None:
    bench, _out, _vocab = bench_bundle
    for builder in (build_llama_preset, build_photon_preset):
        out = tmp_path / builder.__name__
        export_blueprint(builder(), out)
        architecture = json.loads((out / "architecture.json").read_text(encoding="utf-8"))
        baseline_spec = json.loads(
            (out / "wind_tunnel" / "baseline_spec.json").read_text(encoding="utf-8")
        )
        bench_report = bench.build_fidelity_report(architecture, baseline_spec)
        state_report = build_proxy_fidelity_report(builder())
        key = lambda row: (row["key"], row["status"], row["before"], row["after"])  # noqa: E731
        assert [key(row) for row in bench_report["rows"]] == [
            key(row) for row in state_report["rows"]
        ]
        assert bench_report["notices"] == state_report["notices"]


def test_diagram_resolves_head_and_embedding_by_role() -> None:
    source = Path(diagram.__file__).read_text(encoding="utf-8")
    assert 'node.id == "lm_head"' not in source
    assert 'n.id == "lm_head"' not in source
    assert 'out_shapes.get("embed"' not in source

    bp = build_llama_preset()
    mapping = {"embed": "zz1", "lm_head": "zz2", "layers": "zz3", "final_norm": "zz4", "mtp": "zz5"}
    for node in bp.graph.nodes:
        node.id = mapping.get(node.id, node.id)
    for edge in bp.graph.edges:
        src, src_port = edge.source.split(":", 1)
        dst, dst_port = edge.target.split(":", 1)
        edge.source = f"{mapping.get(src, src)}:{src_port}"
        edge.target = f"{mapping.get(dst, dst)}:{dst_port}"
    bp.graph.nodes[-2].params["tie_to"] = "zz1"  # renamed lm_head ties to the renamed embed

    assert diagram._head_node_ids(bp) == frozenset({"zz2"})
    assert diagram._embedding_node_id(bp) == "zz1"


# ---------------------------------------------------------------------------
# 7. Generated bench: --dry-run + a short synthetic run + a real-corpus run
# ---------------------------------------------------------------------------
def test_generated_bench_dry_run_and_short_synthetic_run(tmp_path: Path, bench_bundle) -> None:
    _bench, out, _vocab = bench_bundle
    wind_tunnel = out / "wind_tunnel"

    dry = subprocess.run(
        [sys.executable, "bench.py", "--dry-run", "--device", "cpu", "--dtype", "fp32"],
        cwd=wind_tunnel, capture_output=True, text=True, timeout=180,
    )
    assert dry.returncode == 0, dry.stderr
    assert "bench.py --dry-run OK" in dry.stdout
    assert "autocast=off" in dry.stdout and "grad_scaler=off" in dry.stdout

    log = tmp_path / "run.jsonl"
    fidelity = tmp_path / "fidelity.json"
    run = subprocess.run(
        [
            sys.executable, "bench.py", "--synthetic",
            "--max_tokens", "256", "--seq_len", "32", "--batch_size", "2",
            "--seeds", "42", "--log_jsonl", str(log),
            "--device", "cpu", "--dtype", "fp32", "--compare-mode", "total",
            "--fidelity-report", str(fidelity),
        ],
        cwd=wind_tunnel, capture_output=True, text=True, timeout=300,
    )
    assert run.returncode == 0, run.stderr
    records = _read_jsonl(log)
    summaries = [record for record in records if record.get("event") == "summary"]
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["compare_mode"] == "total"
    assert summary["compare_label"] == "EQUAL TOTAL PARAMS"
    assert summary["equal_tokens"] is True
    execution = summary["execution"]
    assert execution["device"] == "cpu"
    assert execution["requested_dtype"] == "fp32" and execution["dtype"] == "fp32"
    assert execution["autocast"] is False and execution["autocast_dtype"] is None
    assert execution["grad_scaler"] is False

    proxy, baseline = summary["models"]
    assert proxy["model"] == "Proxy" and baseline["model"] == "LlamaBaseline"
    for model in (proxy, baseline):
        assert model["body_params_kind"] == "exact"
        assert model["total_params_kind"] == "exact"
        assert model["flops_per_token_kind"] in ("estimated", "unknown")
        # Three-state stats: an unknown value is null + kind=unknown, never a silent 0.
        assert model["peak_vram_mb"] is None and model["peak_vram_kind"] == "unknown"
        assert float(model["peak_vram_mb"] or 0.0) == 0.0
    assert baseline["param_match"]["basis"] == "total"
    assert baseline["param_match"]["kind"] == "estimated"
    assert baseline["effective_tokens"] == proxy["effective_tokens"]
    assert baseline["param_match"]["error_pct"] <= 5.0

    report = json.loads(fidelity.read_text(encoding="utf-8"))
    assert report["event"] == "fidelity" and report["available"] is True
    assert [row["key"] for row in report["rows"]] == FIDELITY_KEYS
    assert all(row["status"] in ("PRESERVED", "CHANGED") for row in report["rows"])
    assert report["rows"][3]["before"] == "4:1"  # GQA before
    assert report["notices"]


def test_generated_bench_refuses_a_corpus_without_a_tokenizer(tmp_path: Path, bench_bundle) -> None:
    _bench, out, _vocab = bench_bundle
    wind_tunnel = out / "wind_tunnel"
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n".join(
            f"line {index}: the wind moved the sails and the harbour lights answered."
            for index in range(40)
        ),
        encoding="utf-8",
    )
    base = [
        sys.executable, "bench.py", "--dataset_file", str(corpus),
        "--max_tokens", "128", "--seq_len", "32", "--batch_size", "2",
        "--seeds", "42", "--log_jsonl", str(tmp_path / "missing.jsonl"),
        "--device", "cpu", "--dtype", "fp32",
    ]
    refused = subprocess.run(base, cwd=wind_tunnel, capture_output=True, text=True, timeout=180)
    assert refused.returncode == 2
    assert "FAILED" in refused.stdout
    assert "no tokenizer selected" in refused.stdout
    assert "auto-selected" in refused.stdout

    log = tmp_path / "corpus.jsonl"
    allowed = subprocess.run(
        [*base, "--tokenizer", "bytes", "--log_jsonl", str(log)],
        cwd=wind_tunnel, capture_output=True, text=True, timeout=300,
    )
    assert allowed.returncode == 0, allowed.stderr
    summary = [record for record in _read_jsonl(log) if record.get("event") == "summary"][0]
    assert summary["mode"] == "real_corpus"


# ---------------------------------------------------------------------------
# 8. Lifecycle / results file schema
# ---------------------------------------------------------------------------
class _FakeProc:
    def __init__(self, cmd, **_kwargs):
        self.cmd = list(cmd)
        self.returncode = None
        self.stdout = io.StringIO("")

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


def _start(state: AppState, out: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(state_mod.subprocess, "Popen", _FakeProc)
    state.start_wind_tunnel_subprocess(out)
    return state.bench_proc


def test_status_transitions_and_last_run_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = AppState()
    state.blueprint = _small_blueprint()
    state.recompute()
    assert state.wt_status == WT_IDLE
    assert normalize_wt_status("idle") == WT_IDLE
    assert normalize_wt_status("live") == WT_RUNNING
    assert normalize_wt_status("completed") == WT_COMPLETED
    assert normalize_wt_status("nonsense") == WT_IDLE

    out = tmp_path / "bundle"
    proc = _start(state, out, monkeypatch)
    assert proc is not None
    assert state.wt_status == WT_RUNNING
    results_path = out / "wind_tunnel" / "last_run.json"
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["status"] == WT_RUNNING
    assert payload["status"] in WT_STATUSES
    assert payload["compare_mode"] == "body"
    assert payload["compare_label"] == "EQUAL BODY PARAMS"
    assert payload["fidelity"]["event"] == "fidelity"
    assert payload["log_path"]

    # Completion
    summary = {
        "event": "summary", "mode": "synthetic", "compare_mode": "body",
        "compare_label": "EQUAL BODY PARAMS", "equal_tokens": True, "seeds": [42],
        "device": "cpu", "dtype": "fp32", "vocab_size": 256,
        "execution": {
            "device": "cpu", "dtype": "fp32", "autocast": False,
            "autocast_dtype": None, "grad_scaler": False,
        },
        "models": [{"model": "Proxy", "effective_tokens": 64, "val_loss": 1.0}],
    }
    state.bench_log_path.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    state.bench_proc.stdout = io.StringIO("mod_routing_mode=N/A mod_active_rate=N/A\n")
    state.bench_proc.returncode = 0
    assert state.poll_wind_tunnel() is True
    assert state.wt_status == WT_COMPLETED
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["status"] == WT_COMPLETED
    assert payload["returncode"] == 0
    assert payload["summary"]["event"] == "summary"
    assert payload["execution"]["autocast"] is False
    assert payload["started_at"] and payload["finished_at"]
    assert payload["duration_s"] is not None

    # Failure names the first bad tensor
    _start(state, out, monkeypatch)
    state.wt_result = None
    state.bench_proc.stdout = io.StringIO(
        "[wind tunnel] FAILED: non-finite loss in Proxy.loss (nan=1) -- aborting\n"
    )
    state.bench_proc.returncode = 2
    assert state.poll_wind_tunnel() is True
    assert state.wt_status == WT_FAILED
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["status"] == WT_FAILED
    assert "non-finite loss in Proxy.loss" in payload["error"]
    assert wind_tunnel_failure_message(payload["error"]) == payload["error"]

    # Cancellation is its own state, never IDLE/"live"
    _start(state, out, monkeypatch)
    state.stop_wind_tunnel_subprocess()
    assert state.wt_status == WT_CANCELLED
    assert state.bench_proc is None
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["status"] == WT_CANCELLED
    assert payload["error"] == "cancelled by user"


def test_start_refuses_a_real_corpus_without_an_explicit_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = AppState()
    state.blueprint = _small_blueprint()
    state.recompute()
    state.wt_synthetic = False
    state.wt_tokenizer = ""
    monkeypatch.setattr(state_mod.subprocess, "Popen", _FakeProc)
    state.start_wind_tunnel_subprocess(tmp_path / "bundle")
    assert state.wt_status == WT_FAILED
    assert "tokenizer" in (state.wt_error or "").lower()
    assert state.bench_proc is None


# ---------------------------------------------------------------------------
# 9. GUI controls + [05] PROXY FIDELITY panel
# ---------------------------------------------------------------------------
def test_gui_wind_tunnel_controls_and_fidelity_panel() -> None:
    import dearpygui.dearpygui as dpg

    from weasellm.ui import app as ui_app

    dpg.create_context()
    try:
        state = AppState()
        state.load_preset("photon")
        tags = ui_app.build_ui(state)
        for tag in (
            "wt_device_combo", "wt_dtype_combo", "wt_compare_combo", "wt_equal_tokens",
            "wt_tokenizer_input", "btn_wt_stop", "wt_fidelity_header", "wt_fidelity_group",
        ):
            assert dpg.does_item_exist(tag), tag
        assert dpg.get_value("wt_device_combo") == "auto"
        assert dpg.get_value("wt_dtype_combo") == "fp32"
        assert dpg.get_value("wt_compare_combo") == "EQUAL BODY PARAMS"
        assert dpg.get_value("wt_equal_tokens") is True
        assert dpg.get_value("wt_tokenizer_input") == "bytes"

        def fire(item, value) -> None:
            dpg.set_value(item, value)
            callback = dpg.get_item_configuration(item).get("callback")
            assert callback is not None, item
            dpg.run_callbacks([(callback, item, value, None)])

        fire("wt_device_combo", "cuda:1")
        fire("wt_dtype_combo", "fp16")
        fire("wt_compare_combo", "EQUAL TOTAL PARAMS")
        fire("wt_equal_tokens", False)
        assert state.wt_device == "cuda:1"
        assert state.wt_dtype == "fp16"
        assert state.wt_compare_mode == "total"
        assert state.wt_equal_tokens is False

        tags["refresh_all"]()
        fidelity_text = " | ".join(_walk_texts("wt_fidelity_group"))
        assert "GQA grouping" in fidelity_text
        # RC2 FIX: 16:4 -> 4:1, so the panel reports PRESERVED (not 4:1 -> 2:1).
        assert "GQA grouping: | PRESERVED" in fidelity_text
        assert "NOTICE: GQA grouping changed" not in fidelity_text
        assert "Vocabulary" in fidelity_text and "32000 → 4096" in fidelity_text

        state.wt_status = WT_COMPLETED
        state.wt_result = {
            "event": "summary", "mode": "synthetic", "compare_mode": "total",
            "compare_label": "EQUAL TOTAL PARAMS", "equal_tokens": True, "seeds": [42],
            "vocab_size": 4096,
            "execution": {
                "device": "cpu", "device_name": "test-cpu", "dtype": "fp16",
                "autocast": True, "autocast_dtype": "float16", "grad_scaler": True,
                "capability": None, "notes": [],
            },
            "models": [{
                "model": "Proxy", "body_params": 1000, "body_params_kind": "exact",
                "total_params": 2000, "total_params_kind": "exact",
                "flops_per_token": None, "flops_per_token_kind": "unknown",
                "val_loss": 1.0, "val_ppl": 2.0, "tokens_per_sec": 10,
                "effective_tokens": 64, "peak_vram_mb": None, "elapsed_s": 0.1,
            }],
        }
        tags["refresh_all"]()
        results_text = " | ".join(_walk_texts("wt_results_group"))
        assert "STATUS: COMPLETED" in results_text
        assert "COMPARE: EQUAL TOTAL PARAMS" in results_text
        assert "AUTOCAST: on (float16)" in results_text
        assert "GRAD SCALER: on" in results_text
        assert "unknown" in results_text  # FLOPs kind, never a silent 0
        assert wind_tunnel_compare_label("total") == "EQUAL TOTAL PARAMS"
    finally:
        dpg.destroy_context()
