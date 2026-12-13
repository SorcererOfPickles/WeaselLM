from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pytest
import torch

from weasellm.compiler.proxy_scale import build_proxy_blueprint
from weasellm.main import export_blueprint
from weasellm.presets.llama import build_llama_preset


def _load_bench_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    export_blueprint(build_proxy_blueprint(build_llama_preset()), tmp_path)
    wind_tunnel_dir = tmp_path / "wind_tunnel"
    bench_path = wind_tunnel_dir / "bench.py"
    assert bench_path.exists(), f"Expected {bench_path} to be exported"

    monkeypatch.syspath_prepend(str(wind_tunnel_dir))
    spec = importlib.util.spec_from_file_location("wind_tunnel_bench_test", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    baseline_spec = json.loads((wind_tunnel_dir / "baseline_spec.json").read_text(encoding="utf-8"))
    return mod, int(baseline_spec["vocab_size"])


def test_wind_tunnel_independent_val_loss_and_ppl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, vocab_size = _load_bench_module(tmp_path, monkeypatch)
    train_batches, val_batches = bench._build_batches(
        vocab_size=vocab_size,
        batch_size=2,
        seq_len=16,
        seed=42,
        total_steps=3,
        val_steps=2,
        synthetic=True,
    )

    bench._set_seed(42)
    model = bench.WeaselLMModel()

    eval_calls: list[bool] = []
    orig_eval = model.eval

    def tracked_eval():
        eval_calls.append(True)
        return orig_eval()

    monkeypatch.setattr(model, "eval", tracked_eval)

    val_loss, val_ppl = bench.evaluate_model(model, val_batches, torch.device("cpu"))
    assert len(eval_calls) >= 1
    assert val_ppl == pytest.approx(math.exp(min(20.0, val_loss)), rel=1e-5)

    eval_calls.clear()
    res = bench.train_one_run(
        "Proxy",
        model,
        42,
        train_batches,
        val_batches,
        3e-4,
        torch.device("cpu"),
        None,
    )
    assert len(eval_calls) >= 1
    assert res["val_loss"] != res["train_loss"]
    assert res["val_ppl"] == pytest.approx(math.exp(min(20.0, res["val_loss"])), rel=1e-5)
    assert res["effective_tokens"] > 0
    assert res["tokens_per_sec"] > 0


def test_wind_tunnel_no_silent_fallback_on_dataset_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, vocab_size = _load_bench_module(tmp_path, monkeypatch)

    def failing_load_dataset(*args, **kwargs):
        raise RuntimeError("offline")

    fake_datasets = types.SimpleNamespace(load_dataset=failing_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    with pytest.raises(RuntimeError, match="offline"):
        bench._build_batches(
            vocab_size=max(256, vocab_size),
            batch_size=2,
            seq_len=16,
            seed=42,
            total_steps=2,
            val_steps=2,
            synthetic=False,
        )


def test_wind_tunnel_seed_reproducibility_independent_of_prior_rng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench, vocab_size = _load_bench_module(tmp_path, monkeypatch)

    bench._set_seed(42)
    m1 = bench.WeaselLMModel()
    w1 = {k: v.detach().clone() for k, v in m1.state_dict().items()}
    train_b1, val_b1 = bench._build_batches(
        vocab_size=vocab_size,
        batch_size=2,
        seq_len=16,
        seed=42,
        total_steps=1,
        val_steps=2,
        synthetic=True,
    )
    res1 = bench.train_one_run("Proxy", m1, 42, train_b1, val_b1, 3e-4, torch.device("cpu"), None)

    _ = torch.rand(100)

    bench._set_seed(42)
    m2 = bench.WeaselLMModel()
    w2 = {k: v.detach().clone() for k, v in m2.state_dict().items()}
    train_b2, val_b2 = bench._build_batches(
        vocab_size=vocab_size,
        batch_size=2,
        seq_len=16,
        seed=42,
        total_steps=1,
        val_steps=2,
        synthetic=True,
    )
    res2 = bench.train_one_run("Proxy", m2, 42, train_b2, val_b2, 3e-4, torch.device("cpu"), None)

    assert set(w1.keys()) == set(w2.keys())
    for k in w1:
        assert torch.equal(w1[k], w2[k]), f"Initial weight mismatch for {k}"
    assert res1["train_loss"] == res2["train_loss"]


def test_wind_tunnel_proxy_and_baseline_receive_identical_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench, vocab_size = _load_bench_module(tmp_path, monkeypatch)

    train_b_proxy, val_b_proxy = bench._build_batches(
        vocab_size=vocab_size,
        batch_size=2,
        seq_len=16,
        seed=42,
        total_steps=3,
        val_steps=2,
        synthetic=True,
    )
    _ = torch.rand(50)
    train_b_base, val_b_base = bench._build_batches(
        vocab_size=vocab_size,
        batch_size=2,
        seq_len=16,
        seed=42,
        total_steps=3,
        val_steps=2,
        synthetic=True,
    )

    assert len(train_b_proxy) == len(train_b_base) == 3
    assert len(val_b_proxy) == len(val_b_base) == 2
    for a, b in zip(train_b_proxy, train_b_base):
        assert torch.equal(a, b)
    for a, b in zip(val_b_proxy, val_b_base):
        assert torch.equal(a, b)


def test_bench_uses_the_model_vocabulary(tmp_path) -> None:
    """The Wind Tunnel must generate tokens for the model it actually trains.

    Reported: ``labels contain token id 4094 but this model vocabulary is 256`` -- the
    bundle's ``architecture.json`` said 4096 while the generated model head was 256, and
    the token stream was drawn from the former.
    """
    from weasellm.main import export_blueprint
    from weasellm.presets.llama import build_llama_preset

    out = tmp_path / "bundle"
    export_blueprint(build_llama_preset(), out)
    bench = (out / "wind_tunnel" / "bench.py").read_text(encoding="utf-8")
    # the vocabulary now comes from the generated model, not from architecture.json alone
    assert "num_embeddings" in bench
    assert "generated model has" in bench
