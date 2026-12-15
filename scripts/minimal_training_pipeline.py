"""Minimal export -> pretrain -> SFT -> generate pipeline for an exported model.

This is a **plumbing acceptance test, not a quality benchmark**.  It builds a tiny
llama preset, exports it through the normal project flat export
(``<stem>.py`` / ``<stem>.json`` / ``train.py``), then runs the three commands a
release-package user would run:

1. pretrain on ``corpus.txt`` with the built-in UTF-8 byte-level tokenizer and
   save ``checkpoints/pretrain.pt``;
2. load that checkpoint and SFT on ``chat.jsonl`` with prompt+padding labels
   masked to ``-100`` (the exported trainer asserts the mask and instruments the
   loss), saving ``checkpoints/sft.pt``;
3. in a **fresh process**, load the SFT checkpoint + the same tokenizer file and
   greedily generate a continuation for ``prompt.txt`` (run twice; both fresh
   processes must produce the same non-empty text).

Usage (from the repository root; the primary runtime needs ``.deps`` and the
repository on PYTHONPATH, the CUDA venv does not need ``.deps``)::

    python scripts/minimal_training_pipeline.py --out build/minimal_training_pipeline

The result is written to ``<out>/result.json``; command logs are in
``<out>/logs/``.  The tiny corpus is generated here rather than downloaded, and
the tokenizer is the built-in byte tokenizer (ids 0..255 are UTF-8 bytes, 256 is
EOS, 0 also pads) recorded in ``tokenizer.json``.  The exported model uses
``vocab_size=320``, which is larger than 256 so every byte and EOS fits.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from weasellm.presets import build_llama_preset  # noqa: E402
from weasellm.project import Project  # noqa: E402

PYTHON = sys.executable

#: Tiny llama preset: 32,864 params at vocab 320 / d_model 32 / 2 layers.
VOCAB_SIZE = 320
D_MODEL = 32
N_HEADS = 4
N_KV_HEADS = 2
N_LAYERS = 2
MAX_SEQ_LEN = 128

CORPUS = (
    "Archloom is a small architecture workbench for language models. A model is "
    "designed, compiled, and exported as a standalone Python file with a matching "
    "JSON config. The shared training entry can then pretrain, fine-tune, and "
    "generate from that export without importing the editor. This corpus is a tiny "
    "plumbing fixture, not a quality benchmark.\n\n"
    "User: What color is the sky?\nAssistant: The sky is blue.\n"
    "User: What color is grass?\nAssistant: Grass is green.\n"
    "User: What do cows say?\nAssistant: Cows say moo.\n"
    "User: Name a fruit.\nAssistant: Apple.\n\n"
    "The tokenizer is byte level. One UTF-8 byte is one token id from 0 to 255. The "
    "end of every paragraph is an EOS token with id 256. Padding uses id 0 and "
    "padding labels are masked away with minus one hundred. The exported model uses "
    "a vocabulary of 320 ids, so every byte and EOS fits.\n\n"
    "Assistant replies should be learned from the dialogue samples. The user prompt "
    "and every padding position must not contribute to the SFT loss. Only the "
    "assistant completion and its trailing EOS are counted. A greedy decoder then "
    "picks the most likely next token until it reaches the token budget or EOS.\n\n"
    "Keep the test small and deterministic. Set the seed, use the same tokenizer "
    "file in every process, and compare two fresh generation runs. The checkpoint "
    "stores the model state dict, the config, the semantics, and the tokenizer "
    "contract. This makes export to pretraining to post-training to generation one "
    "continuous, checkable path.\n"
)

CHAT_SAMPLES = [
    {
        "messages": [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "The sky is blue."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "What color is grass?"},
            {"role": "assistant", "content": "Grass is green."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "What do cows say?"},
            {"role": "assistant", "content": "Cows say moo."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Name a fruit."},
            {"role": "assistant", "content": "Apple."},
        ]
    },
]


def _display(path: Path) -> str:
    """Repository-relative path when possible, else absolute (for logged commands)."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_blueprint():
    bp = build_llama_preset()
    gc = bp.global_config
    gc.vocab_size, gc.d_model, gc.n_heads, gc.n_kv_heads = (
        VOCAB_SIZE,
        D_MODEL,
        N_HEADS,
        N_KV_HEADS,
    )
    gc.n_layers, gc.max_seq_len = N_LAYERS, MAX_SEQ_LEN
    ps = gc.proxy_scale
    ps.vocab_size, ps.d_model, ps.n_heads, ps.n_kv_heads = (
        VOCAB_SIZE,
        D_MODEL,
        N_HEADS,
        N_KV_HEADS,
    )
    return bp


def _load_module(path: Path):
    name = f"_minimal_pipeline_model_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import exported model source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _run_command(args: list[str], log_path: Path) -> str:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command_text = subprocess.list2cmdline(args)
    print(f"\n$ {command_text}", flush=True)
    proc = subprocess.run(
        args,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=600,
    )
    log_text = (
        f"$ {command_text}\n"
        f"[exit code {proc.returncode}]\n"
        f"--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}\n"
    )
    log_path.write_text(log_text, encoding="utf-8")
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n", flush=True)
    if proc.stderr:
        print(proc.stderr, end="" if proc.stderr.endswith("\n") else "\n", file=sys.stderr)
    if proc.returncode != 0:
        raise SystemExit(
            f"pipeline command failed with exit code {proc.returncode}; see {log_path}\n"
            f"{command_text}"
        )
    return proc.stdout


def _parse_losses(stdout: str) -> list[float]:
    return [
        float(match.group(1))
        for match in re.finditer(r"^step\s+\d+\s+\| loss=([0-9]+(?:\.[0-9]+)?)", stdout, re.M)
    ]


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        default="build/minimal_training_pipeline",
        help="output directory (default: build/minimal_training_pipeline)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output dir")
    parser.add_argument("--device", default="cpu", help="cpu (default), cuda, cuda:0, ...")
    parser.add_argument("--pretrain-steps", type=int, default=60)
    parser.add_argument("--pretrain-batch-size", type=int, default=4)
    parser.add_argument("--pretrain-seq-len", type=int, default=32)
    parser.add_argument(
        "--sft-steps",
        type=int,
        default=900,
        help="SFT steps (default 900: deliberately overfits the 4 samples so greedy "
        "generation reproduces an assistant answer; still only a plumbing test)",
    )
    parser.add_argument("--sft-batch-size", type=int, default=2)
    parser.add_argument("--sft-seq-len", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    import torch

    out = Path(args.out).expanduser().resolve()
    if out.exists():
        if not args.overwrite:
            raise SystemExit(
                f"output directory already exists: {out}\n"
                "pass --overwrite to replace it (this deletes the directory)"
            )
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=False)

    logs = out / "logs"
    corpus_path = out / "corpus.txt"
    chat_path = out / "chat.jsonl"
    tokenizer_path = out / "tokenizer.json"
    prompt_path = out / "prompt.txt"
    checkpoints_dir = out / "checkpoints"
    checkpoint_pretrain = checkpoints_dir / "pretrain.pt"
    checkpoint_sft = checkpoints_dir / "sft.pt"
    project_dir = out / "project"

    # ------------------------------------------------------------- tiny assets
    corpus_path.write_text(CORPUS, encoding="utf-8")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", CORPUS) if p.strip()]
    chat_path.write_text(
        "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in CHAT_SAMPLES),
        encoding="utf-8",
    )
    _write_json(
        tokenizer_path,
        {
            "type": "bytes",
            "encoding": "utf-8",
            "byte_ids": 256,
            "eos_id": 256,
            "pad_id": 0,
            "vocab_size": VOCAB_SIZE,
            "note": (
                "Plumbing tokenizer: one token per UTF-8 byte; EOS=256 after every "
                "paragraph; padding id 0 with label -100. Checked by exports/train.py."
            ),
        },
    )
    first_user = CHAT_SAMPLES[0]["messages"][0]["content"]
    prompt_text = f"User: {first_user}\nAssistant: "
    prompt_path.write_text(prompt_text, encoding="utf-8")

    # --------------------------------------------------------------- flat export
    project = Project.create(project_dir)
    entry = project.add_model("tiny_lm", _build_blueprint())
    export = project.export_model(entry.model_id)
    model_py = export.python_path
    config_path = export.config_path
    train_py = export.train_path
    assert model_py.is_file() and config_path.is_file() and train_py.is_file()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    module = _load_module(model_py)
    model = module.WeaselLMModel()
    param_count = sum(p.numel() for p in model.parameters())
    model_info = {
        "preset": "llama (proxy dims shrunk)",
        "name": export.name,
        "model_id": export.model_id,
        "model_file": _display(model_py),
        "config_file": _display(config_path),
        "train_file": _display(train_py),
        "params": param_count,
        "semantics": {
            key: module.SEMANTICS.get(key)
            for key in (
                "vocab_size",
                "d_model",
                "n_layers",
                "n_heads",
                "n_kv_heads",
                "tied",
            )
        },
        "max_seq_len": config.get("max_seq_len"),
    }

    # ------------------------------------------------------- 1. pretrain command
    pretrain_cmd = [
        PYTHON,
        _display(train_py),
        "--model",
        _display(model_py),
        "--data",
        _display(corpus_path),
        "--tokenizer",
        _display(tokenizer_path),
        "--steps",
        str(args.pretrain_steps),
        "--batch-size",
        str(args.pretrain_batch_size),
        "--seq-len",
        str(args.pretrain_seq_len),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--run-id",
        "pretrain",
        "--save-checkpoint",
        _display(checkpoint_pretrain),
    ]
    pretrain_stdout = _run_command(pretrain_cmd, logs / "pretrain.log")
    if not checkpoint_pretrain.is_file():
        raise SystemExit(f"pretrain did not save checkpoint: {checkpoint_pretrain}")
    pretrain_losses = _parse_losses(pretrain_stdout)

    # ------------------------------------------------------------ 2. SFT command
    sft_cmd = [
        PYTHON,
        _display(train_py),
        "--model",
        _display(model_py),
        "--load-checkpoint",
        _display(checkpoint_pretrain),
        "--sft-data",
        _display(chat_path),
        "--tokenizer",
        _display(tokenizer_path),
        "--steps",
        str(args.sft_steps),
        "--batch-size",
        str(args.sft_batch_size),
        "--seq-len",
        str(args.sft_seq_len),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--run-id",
        "sft",
        "--save-checkpoint",
        _display(checkpoint_sft),
    ]
    sft_stdout = _run_command(sft_cmd, logs / "sft.log")
    if not checkpoint_sft.is_file():
        raise SystemExit(f"SFT did not save checkpoint: {checkpoint_sft}")
    sft_losses = _parse_losses(sft_stdout)

    # ------------------------------------------------------- 3. generate command
    def generation_command(output_json: Path) -> list[str]:
        return [
            PYTHON,
            _display(train_py),
            "--model",
            _display(model_py),
            "--load-checkpoint",
            _display(checkpoint_sft),
            "--tokenizer",
            _display(tokenizer_path),
            "--generate",
            "--prompt-file",
            _display(prompt_path),
            "--seed",
            str(args.seed),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--device",
            args.device,
            "--generate-out",
            _display(output_json),
        ]

    gen_json_1 = out / "generate_run1.json"
    gen_json_2 = out / "generate_run2.json"
    gen_cmd_1 = generation_command(gen_json_1)
    gen_cmd_2 = generation_command(gen_json_2)
    _run_command(gen_cmd_1, logs / "generate_run1.log")
    _run_command(gen_cmd_2, logs / "generate_run2.log")
    gen_1 = json.loads(gen_json_1.read_text(encoding="utf-8"))
    gen_2 = json.loads(gen_json_2.read_text(encoding="utf-8"))

    # ------------------------------------------------------------- run records
    def run_record(run_id: str) -> dict:
        path = project.runs_dir / entry.model_id / run_id / "run.json"
        return json.loads(path.read_text(encoding="utf-8"))

    pretrain_record = run_record("pretrain")
    sft_record = run_record("sft")
    sft_results = sft_record.get("results", {})
    sft_masking = sft_results.get("sft", {})

    # ----------------------------------------------- independent masking checks
    masking_expected = []
    recorded_samples = sft_masking.get("samples", [])
    masking_matches = len(recorded_samples) == len(CHAT_SAMPLES)
    for sample, recorded in zip(CHAT_SAMPLES, recorded_samples):
        user = sample["messages"][0]["content"]
        assistant = sample["messages"][1]["content"]
        prompt = f"User: {user}\nAssistant: "
        completion = f"{assistant}\n"
        prompt_bytes = len(prompt.encode("utf-8"))
        target_bytes = len(completion.encode("utf-8")) + 1  # + EOS
        pad = int(args.sft_seq_len) - prompt_bytes - target_bytes
        expected = {
            "prompt_masked": prompt_bytes,
            "pad_masked": pad,
            "assistant_targets": target_bytes,
        }
        ok = (
            prompt_bytes > 0
            and target_bytes > 0
            and pad > 0
            and all(recorded.get(key) == value for key, value in expected.items())
        )
        masking_matches = masking_matches and ok
        masking_expected.append(
            {
                "sample": sample["messages"][0]["content"],
                **expected,
                "recorded": {
                    key: recorded.get(key)
                    for key in ("prompt_masked", "pad_masked", "assistant_targets")
                },
                "ok": ok,
            }
        )

    # ------------------------------------------------- checkpoints are loadable
    def load_checkpoint(path: Path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        fresh = module.WeaselLMModel()
        fresh.load_state_dict(payload["model_state_dict"], strict=True)
        return payload, fresh

    pretrain_payload, pretrain_model = load_checkpoint(checkpoint_pretrain)
    sft_payload, sft_model = load_checkpoint(checkpoint_sft)
    weights_changed = any(
        not torch.equal(a, b)
        for a, b in zip(
            pretrain_model.state_dict().values(), sft_model.state_dict().values()
        )
    )

    non_empty = bool(str(gen_1.get("continuation", "")).strip()) and bool(
        str(gen_2.get("continuation", "")).strip()
    )
    deterministic = all(
        gen_1.get(key) == gen_2.get(key)
        for key in (
            "continuation",
            "full_text",
            "generated_token_ids",
            "generated_tokens",
            "stopped_on_eos",
            "prompt",
            "seed",
        )
    )

    checks = {
        "export_files_present": bool(model_py.is_file() and config_path.is_file() and train_py.is_file()),
        "pretrain_checkpoint_saved_and_loadable": bool(
            checkpoint_pretrain.is_file() and pretrain_payload.get("mode") == "data"
        ),
        "sft_checkpoint_saved_and_loadable": bool(
            checkpoint_sft.is_file() and sft_payload.get("mode") == "sft"
        ),
        "sft_weights_differ_from_pretrain": weights_changed,
        "assistant_tokens_counted": bool(
            sft_masking.get("masking_verified")
            and all(
                s.get("assistant_targets", 0) > 0
                and s.get("assistant_targets_counted") == s.get("assistant_targets")
                for s in sft_masking.get("samples", [])
            )
        ),
        "prompt_and_padding_masked_independently": masking_matches,
        "masked_loss_check_ran": bool(
            sft_masking.get("loss_check_ran")
            and "assistant_only_ce" in str(sft_masking.get("loss_check", ""))
            and sft_masking.get("loss_check_detail", {}).get("assistant_only_ce")
            is not None
        ),
        "generation_non_empty": non_empty,
        "generation_deterministic_in_two_fresh_processes": deterministic,
    }

    result = {
        "schema_version": 1,
        "pipeline": "export -> pretrain -> SFT -> generate (byte-level plumbing test)",
        "plumbing_only": True,
        "python": PYTHON,
        "device": args.device,
        "seed": int(args.seed),
        "out_dir": _display(out),
        "model": model_info,
        "corpus": {
            "path": _display(corpus_path),
            "bytes": corpus_path.stat().st_size,
            "sha256": _sha256(corpus_path),
            "paragraphs": len(paragraphs),
            "note": (
                "Tiny generated corpus for a plumbing test, not a quality benchmark; "
                "blank-line separated paragraphs with EOS=256 after each."
            ),
        },
        "tokenizer": {
            "descriptor": _display(tokenizer_path),
            "type": "bytes",
            "encoding": "utf-8",
            "byte_ids": 256,
            "eos_id": 256,
            "pad_id": 0,
            "vocab_size": VOCAB_SIZE,
            "note": (
                "One token per UTF-8 byte (ids 0..255), EOS=256, pad=0. The descriptor "
                "is checked by exports/train.py in every process."
            ),
        },
        "chat": {
            "path": _display(chat_path),
            "samples": len(CHAT_SAMPLES),
            "format": "JSONL with {'messages': [{'role': 'user'}, {'role': 'assistant'}]}",
        },
        "commands": {
            "pretrain": pretrain_cmd,
            "sft": sft_cmd,
            "generate_run1": gen_cmd_1,
            "generate_run2": gen_cmd_2,
        },
        "logs": {
            "pretrain": _display(logs / "pretrain.log"),
            "sft": _display(logs / "sft.log"),
            "generate_run1": _display(logs / "generate_run1.log"),
            "generate_run2": _display(logs / "generate_run2.log"),
        },
        "pretrain": {
            "run_dir": _display(project.runs_dir / entry.model_id / "pretrain"),
            "run_record": _display(project.runs_dir / entry.model_id / "pretrain" / "run.json"),
            "run_status": pretrain_record.get("status"),
            "checkpoint": _display(checkpoint_pretrain),
            "steps": int(args.pretrain_steps),
            "losses": pretrain_losses,
            "first_loss": pretrain_losses[0] if pretrain_losses else None,
            "last_loss": pretrain_losses[-1] if pretrain_losses else None,
            "checkpoint_final_loss": pretrain_payload.get("final_loss"),
        },
        "sft": {
            "run_dir": _display(project.runs_dir / entry.model_id / "sft"),
            "run_record": _display(project.runs_dir / entry.model_id / "sft" / "run.json"),
            "run_status": sft_record.get("status"),
            "checkpoint": _display(checkpoint_sft),
            "steps": int(args.sft_steps),
            "losses": sft_losses,
            "first_loss": sft_losses[0] if sft_losses else None,
            "last_loss": sft_losses[-1] if sft_losses else None,
            "checkpoint_final_loss": sft_payload.get("final_loss"),
            "masking": sft_masking,
            "masking_independent_expected": masking_expected,
        },
        "generate": {
            "prompt_file": _display(prompt_path),
            "prompt": prompt_text,
            "seed": int(args.seed),
            "max_new_tokens": int(args.max_new_tokens),
            "runs": [
                {
                    "json": _display(gen_json_1),
                    "continuation": gen_1.get("continuation"),
                    "full_text": gen_1.get("full_text"),
                    "generated_tokens": gen_1.get("generated_tokens"),
                    "generated_token_ids": gen_1.get("generated_token_ids"),
                    "stopped_on_eos": gen_1.get("stopped_on_eos"),
                    "tokenizer": gen_1.get("tokenizer"),
                },
                {
                    "json": _display(gen_json_2),
                    "continuation": gen_2.get("continuation"),
                    "full_text": gen_2.get("full_text"),
                    "generated_tokens": gen_2.get("generated_tokens"),
                    "generated_token_ids": gen_2.get("generated_token_ids"),
                    "stopped_on_eos": gen_2.get("stopped_on_eos"),
                    "tokenizer": gen_2.get("tokenizer"),
                },
            ],
            "non_empty": non_empty,
            "deterministic": deterministic,
            "fresh_processes": True,
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    result_path = out / "result.json"
    _write_json(result_path, result)
    print(f"\nresult={result_path}")
    print(f"checks={json.dumps(checks, ensure_ascii=False)}")
    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        raise SystemExit(f"pipeline checks failed: {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
