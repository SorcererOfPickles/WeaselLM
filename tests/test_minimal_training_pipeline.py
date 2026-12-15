"""End-to-end acceptance: export -> pretrain -> SFT -> generate for an exported model.

The test runs the committed minimal pipeline script (tiny llama export, tiny
corpus, built-in byte-level tokenizer) in a fresh process with real subprocesses
for each release-package command.  It asserts the checkpoint format is loadable,
SFT label masking is real and independently counted, and greedy generation in a
new process is non-empty and deterministic.  Runtime on CPU is ~15 s.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "minimal_training_pipeline.py"
TIMEOUT = 180


def _load_module(path: Path):
    name = f"_mtp_test_model_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_minimal_export_pretrain_sft_generate_pipeline(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    out = tmp_path / "pipeline"

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

    result_path = out / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["all_checks_passed"] is True, json.dumps(result["checks"], indent=2)
    assert result["plumbing_only"] is True

    # ------------------------------------------------ flat export + tiny inputs
    exports = out / "project" / "exports"
    model_py = exports / "tiny_lm.py"
    config_json = exports / "tiny_lm.json"
    train_py = exports / "train.py"
    for path in (
        model_py,
        config_json,
        train_py,
        out / "corpus.txt",
        out / "chat.jsonl",
        out / "tokenizer.json",
        out / "prompt.txt",
        out / "logs" / "pretrain.log",
        out / "logs" / "sft.log",
        out / "logs" / "generate_run1.log",
        out / "logs" / "generate_run2.log",
    ):
        assert path.is_file(), path

    corpus_bytes = (out / "corpus.txt").read_bytes()
    assert 900 <= len(corpus_bytes) <= 2200  # the few-paragraph plumbing corpus
    tokenizer = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert tokenizer["type"] == "bytes"
    assert tokenizer["byte_ids"] == 256 and tokenizer["eos_id"] == 256
    config = json.loads(config_json.read_text(encoding="utf-8"))
    assert config["vocab_size"] == 320 and config["max_seq_len"] == 128
    assert result["model"]["params"] == 32864

    module = _load_module(model_py)
    model = module.WeaselLMModel()
    assert model.vocabulary() == 320

    # ------------------------------------------- checkpoints saved and loadable
    pre_path = out / "checkpoints" / "pretrain.pt"
    sft_path = out / "checkpoints" / "sft.pt"
    assert pre_path.is_file() and sft_path.is_file()
    pre = torch.load(pre_path, map_location="cpu", weights_only=True)
    sft = torch.load(sft_path, map_location="cpu", weights_only=True)
    assert pre["mode"] == "data" and pre["steps"] == 60
    assert sft["mode"] == "sft" and sft["steps"] == 900
    assert pre["semantics"]["vocab_size"] == 320
    assert pre["tokenizer"]["type"] == "bytes"
    assert sft["tokenizer"]["type"] == "bytes"
    model.load_state_dict(pre["model_state_dict"], strict=True)
    model.load_state_dict(sft["model_state_dict"], strict=True)

    changed = any(
        not torch.equal(pre["model_state_dict"][key], sft["model_state_dict"][key])
        for key in pre["model_state_dict"]
    )
    assert changed, "SFT must have updated at least one weight"
    assert result["checks"]["sft_weights_differ_from_pretrain"] is True

    pre_losses = result["pretrain"]["losses"]
    sft_losses = result["sft"]["losses"]
    assert len(pre_losses) == 60 and len(sft_losses) == 900
    assert len(pre["losses"]) == 60 and len(sft["losses"]) == 900
    assert pre_losses[-1] == pytest.approx(pre["final_loss"], abs=1e-5)
    assert sft_losses[-1] == pytest.approx(sft["final_loss"], abs=1e-5)
    assert pre_losses[-1] < pre_losses[0]
    assert sft_losses[-1] < sft_losses[0]

    # ------------------------------------------------------ SFT label masking
    masking = result["sft"]["masking"]
    assert masking["masking_verified"] is True
    assert masking["loss_check_ran"] is True
    assert "assistant_only_ce" in masking["loss_check"]
    detail = masking["loss_check_detail"]
    assert detail["assistant_only_ce"] == pytest.approx(detail["reported_ce"], abs=1e-5)
    assert detail["masked_logits_perturbed_ce"] == pytest.approx(
        detail["reported_ce"], abs=1e-5
    )

    samples = masking["samples"]
    expected = result["sft"]["masking_independent_expected"]
    assert len(samples) == 4 and len(expected) == 4
    for sample, exp in zip(samples, expected):
        # Independently recomputed from chat.jsonl with the documented template:
        # prompt bytes = masked user tokens, completion bytes + EOS = counted
        # assistant targets, everything up to seq_len = masked padding.
        assert exp["ok"] is True, exp
        assert sample["prompt_masked"] == exp["prompt_masked"] > 0
        assert sample["pad_masked"] == exp["pad_masked"] > 0
        assert sample["assistant_targets"] == exp["assistant_targets"] > 0
        assert sample["assistant_targets_counted"] == sample["assistant_targets"]
    totals = masking["totals"]
    assert totals["prompt_masked"] == sum(s["prompt_masked"] for s in samples)
    assert totals["pad_masked"] == sum(s["pad_masked"] for s in samples)
    assert totals["assistant_targets"] == sum(s["assistant_targets"] for s in samples)
    assert totals["assistant_targets_counted"] == totals["assistant_targets"]

    sft_log = (out / "logs" / "sft.log").read_text(encoding="utf-8")
    assert "sft masking verified" in sft_log
    assert "masked positions contribute zero" in sft_log
    assert "assistant_only_ce=" in sft_log
    assert "loaded checkpoint=" in sft_log

    # --------------------------- generation: new process, non-empty, deterministic
    gen = result["generate"]
    assert gen["prompt"] == "User: What color is the sky?\nAssistant: "
    assert gen["seed"] == 0
    assert gen["non_empty"] is True and gen["deterministic"] is True
    cont1 = gen["runs"][0]["continuation"]
    cont2 = gen["runs"][1]["continuation"]
    assert isinstance(cont1, str) and cont1.strip() != ""
    assert cont1 == cont2
    assert gen["runs"][0]["full_text"].startswith(gen["prompt"])
    assert gen["runs"][0]["full_text"] == gen["prompt"] + cont1
    assert gen["runs"][0]["tokenizer"] == {
        "type": "bytes",
        "byte_ids": 256,
        "eos_id": 256,
        "pad_id": 0,
    }

    # Run the documented generation command once more in a brand-new process and
    # require exactly the same non-empty continuation.
    check_json = tmp_path / "generate_check.json"
    check = subprocess.run(
        [
            sys.executable,
            str(train_py),
            "--model",
            str(model_py),
            "--load-checkpoint",
            str(sft_path),
            "--tokenizer",
            str(out / "tokenizer.json"),
            "--generate",
            "--prompt-file",
            str(out / "prompt.txt"),
            "--seed",
            "0",
            "--max-new-tokens",
            "40",
            "--device",
            "cpu",
            "--generate-out",
            str(check_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
    )
    assert check.returncode == 0, check.stdout + "\n" + check.stderr
    check_payload = json.loads(check_json.read_text(encoding="utf-8"))
    assert check_payload["continuation"] == cont1
    assert check_payload["continuation"].strip() != ""
    assert check_payload["prompt"] == gen["prompt"]
    assert check_payload["seed"] == 0
