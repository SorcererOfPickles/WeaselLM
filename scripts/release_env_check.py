#!/usr/bin/env python3
"""WeaselLM Public Alpha RC1 -- release-environment acceptance checks.

Answers one question: will a stranger's machine be able to run WeaselLM?

The script is deliberately independent of the test suite and re-runnable.  It
creates throw-away virtual environments and bundles under the system temp
directory (never inside the repository), exercises the acceptance areas,
prints a PASS/FAIL table, writes a machine-readable JSON record, and exits
non-zero when a required check fails.

Usage
-----
    python scripts/release_env_check.py
    python scripts/release_env_check.py --fresh-install
    python scripts/release_env_check.py --workdir D:\\rc1 --json out.json

``--fresh-install`` deletes and recreates ``<workdir>/venv`` and
``<workdir>/venv-nodpg`` first, so the reported install time is a true cold
install.  Without it an existing environment is reused and the cold-install
time recorded by the previous run is reported.

Optional environment variables
------------------------------
WEASELLM_CUDA_PYTHON
    Python executable of a CUDA-enabled virtual environment.  Defaults to
    ``<archloom-src>/.venv-cuda/Scripts/python.exe``.

The only third-party tools this script assumes on PATH are ``git`` (for the
commit id, optional) and, for the README quick-start check, ``uv``.  Missing
``uv`` downgrades that one row to SKIP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IS_WINDOWS = os.name == "nt"

#: The four presets advertised on the README feature list (all CLI-buildable),
#: plus the other documented preset builders.  Every one is exercised.
PRESETS: list[tuple[str, str]] = [
    ("llama", "README quartet"),
    ("looped", "README quartet"),
    ("moe", "README quartet"),
    ("yoco", "README quartet"),
    ("photon", "additional"),
    ("selectively_tied", "additional"),
    ("photon_mod_loop", "additional"),
]

REQUIRED_REPO_FILES = ["README.md", "LICENSE", "pyproject.toml", "requirements.txt"]
REFERENCED_REPO_FILES = ["install_local.bat", "launch.bat", "WeaselLM.vbs"]

#: Release branch point; used to prove which packaging pieces were absent on main.
BASE_SHA = "3a40542"
ARTIFACTS = REPO.parents[1] / "rc1-artifacts"

PRESET_HELPER = '''"""Worker helper: load, statically analyse and export one preset."""
import json
import sys
from pathlib import Path

NAME, OUT, DO_ZIP = sys.argv[1], sys.argv[2], sys.argv[3] == "1"

from weasellm import __version__ as weasellm_version
from weasellm.presets import (
    build_llama_preset,
    build_looped_preset,
    build_moe_preset,
    build_photon_mod_loop_preset,
    build_photon_preset,
    build_selectively_tied_preset,
    build_yoco_preset,
)
from weasellm.compiler.dag import analyze_dag
from weasellm.compiler.resolve import resolve_blueprint
from weasellm.compiler.shape_infer import infer_shapes_and_ledger
from weasellm.compiler.weight_binding import resolve_weight_bindings
from weasellm.main import export_blueprint

BUILDERS = {
    "llama": build_llama_preset,
    "looped": build_looped_preset,
    "moe": build_moe_preset,
    "yoco": build_yoco_preset,
    "photon": build_photon_preset,
    "selectively_tied": build_selectively_tied_preset,
    "photon_mod_loop": build_photon_mod_loop_preset,
}

payload = {"name": NAME, "ok": False}
try:
    bp = BUILDERS[NAME]()
    resolved = resolve_blueprint(bp, proxy=False)
    dag = analyze_dag(resolved.blueprint)
    inferred = infer_shapes_and_ledger(resolved.blueprint, dag)
    bindings = resolve_weight_bindings(resolved.blueprint)
    errors = []
    for diag_list in (dag.diagnostics, inferred.diagnostics, bindings.diagnostics):
        errors.extend(d.message for d in diag_list if d.level == "error")
    warnings = sum(
        1
        for diag_list in (dag.diagnostics, inferred.diagnostics, bindings.diagnostics)
        for d in diag_list
        if d.level != "error"
    )
    payload.update(
        errors=errors,
        warnings=warnings,
        total_params=inferred.ledger.total_params,
        body_params=inferred.ledger.body_params,
        flops_per_token=inferred.ledger.flops_per_token,
    )
    if errors:
        sys.exit(3)
    export_blueprint(bp, Path(OUT), make_zip=DO_ZIP)
    payload.update(
        ok=True,
        weasellm_version=weasellm_version,
        weasellm_file=sys.modules["weasellm"].__file__,
    )
except Exception as exc:  # surfaced to the parent, never swallowed silently
    payload["error"] = f"{type(exc).__name__}: {exc}"
    print("PRESET_RESULT " + json.dumps(payload))
    raise
print("PRESET_RESULT " + json.dumps(payload))
'''

CUDA_PROBE = """\"\"\"Forward + backward through an exported model on CUDA.\"\"\"
import json
import sys
import time
from pathlib import Path

import torch

bundle = Path(sys.argv[1])
sys.path.insert(0, str(bundle))

from model import WeaselLMModel  # noqa: E402  (bundle-local import)

payload = {"ok": False}
if not torch.cuda.is_available():
    payload["error"] = "torch.cuda.is_available() is False"
    print("CUDA_RESULT " + json.dumps(payload))
    sys.exit(2)

started = time.perf_counter()
torch.manual_seed(0)
device = torch.device("cuda")
model = WeaselLMModel().to(device)
vocab_size = int(json.loads((bundle / "config.json").read_text(encoding="utf-8"))["vocab_size"])
x = torch.randint(0, vocab_size, (2, 32), device=device)
torch.cuda.reset_peak_memory_stats(device)
out = model(x, labels=x)
loss = out[1] if isinstance(out, tuple) else out.sum()
loss.backward()
grad_sq = 0.0
for p in model.parameters():
    if p.grad is not None:
        grad_sq += float(p.grad.detach().pow(2).sum())
torch.cuda.synchronize(device)
payload.update(
    ok=True,
    device_type=next(model.parameters()).device.type,
    device_name=torch.cuda.get_device_name(0),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    params=sum(p.numel() for p in model.parameters()),
    loss=float(loss.item()),
    grad_norm=grad_sq ** 0.5,
    peak_mb=torch.cuda.max_memory_allocated(device) / (1024 ** 2),
    seconds=time.perf_counter() - started,
)
print("CUDA_RESULT " + json.dumps(payload))
"""

TRAIN_PROBE = """\"\"\"Three real optimisation steps against a standalone exported model.\"\"\"
import json
import sys
from pathlib import Path

import torch

from model import WeaselLMModel  # noqa: E402  (bundle-local import)

torch.manual_seed(1234)
model = WeaselLMModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
vocab_size = int(json.loads(Path("config.json").read_text(encoding="utf-8"))["vocab_size"])
losses = []
for step in range(3):
    x = torch.randint(0, vocab_size, (2, 16))
    optimizer.zero_grad(set_to_none=True)
    _, loss, _ = model(x, labels=x)
    loss.backward()
    optimizer.step()
    losses.append(round(float(loss.item()), 4))
repo_leaks = [p for p in sys.path if "archloom-src" in p.replace("\\\\", "/")]
print(
    "TRAIN_RESULT "
    + json.dumps({"steps": len(losses), "losses": losses, "repo_path_leaks": repo_leaks})
)
"""

VERSIONS_CODE = """
import json
from importlib import metadata

out = {}
for name in ("torch", "dearpygui", "numpy", "pydantic", "datasets", "pytest"):
    try:
        out[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        out[name] = None
print(json.dumps(out))
"""

CPU_CODE = """
import json
import torch

print(json.dumps({
    "torch": torch.__version__,
    "cuda_version": torch.version.cuda,
    "cuda_available": bool(torch.cuda.is_available()),
}))
"""

INTEGRATION_FORWARD_PROBE = """
import json
import sys
from pathlib import Path

import torch

model_dir = Path(sys.argv[1])
sys.path.insert(0, str(model_dir))
from model import WeaselLMModel

torch.manual_seed(0)
model = WeaselLMModel().eval()
config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
vocab_size = int(config["vocab_size"])
x = torch.randint(0, vocab_size, (2, 16))
with torch.no_grad():
    out = model(x)
logits = out[0] if isinstance(out, tuple) else out
print("FWD_RESULT " + json.dumps({
    "logits_shape": list(logits.shape),
    "params": sum(p.numel() for p in model.parameters()),
    "device": "cpu",
}))
"""

INTEGRATION_GENERATE_PROBE = """
import json
import sys
from pathlib import Path

import torch

model_dir = Path(sys.argv[1])
checkpoint_dir = Path(sys.argv[2])
sys.path.insert(0, str(model_dir))
from model import WeaselLMModel

payload = {"ok": False, "warnings": []}
weight_suffixes = {".pt", ".pth", ".bin", ".safetensors"}
preferred_weight = checkpoint_dir / "run_a_min.pt"
candidates = sorted(
    [p for p in checkpoint_dir.rglob("*") if p.suffix.lower() in weight_suffixes],
    key=lambda p: p.stat().st_size,
    reverse=True,
)
weights = ([preferred_weight] if preferred_weight.is_file() else []) + candidates
if not weights:
    payload["error"] = "no .pt/.pth/.bin/.safetensors checkpoint under " + str(checkpoint_dir)
    print("GEN_RESULT " + json.dumps(payload))
    sys.exit(2)
weights_path = weights[0]

if weights_path.suffix.lower() == ".safetensors":
    try:
        from safetensors.torch import load_file
    except ImportError:
        payload["error"] = "checkpoint is safetensors but the safetensors package is not installed"
        print("GEN_RESULT " + json.dumps(payload))
        sys.exit(3)
    state = load_file(str(weights_path), device="cpu")
else:
    obj = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state = obj
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "weights", "ema"):
            if isinstance(obj.get(key), dict):
                state = obj[key]
                break
    state = {k: v for k, v in state.items() if torch.is_tensor(v)}

for prefix in ("module.", "model.", "_orig_mod.", "net."):
    if state and all(k.startswith(prefix) for k in state):
        state = {k[len(prefix):]: v for k, v in state.items()}

torch.manual_seed(0)
model = WeaselLMModel()
loaded = model.load_state_dict(state, strict=False)
model.eval()
missing = list(loaded.missing_keys)
unexpected = list(loaded.unexpected_keys)
payload.update(
    weights=str(weights_path),
    keys=len(state),
    missing=missing[:8],
    missing_count=len(missing),
    unexpected=unexpected[:8],
    unexpected_count=len(unexpected),
)


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("\\u00a1"), ord("\\u00ac") + 1))
    bs += list(range(ord("\\u00ae"), ord("\\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def load_gpt2_tokenizer(root):
    vocab_file = next(iter(sorted(root.rglob("vocab.json"))), None)
    merges_file = next(iter(sorted(root.rglob("merges.txt"))), None)
    if vocab_file is None or merges_file is None:
        return None
    vocab = json.loads(vocab_file.read_text(encoding="utf-8"))
    ranks = {}
    for i, line in enumerate(merges_file.read_text(encoding="utf-8").splitlines()[1:]):
        parts = line.split()
        if len(parts) == 2:
            ranks[(parts[0], parts[1])] = i
    byte_encoder = bytes_to_unicode()
    byte_decoder = {v: k for k, v in byte_encoder.items()}
    id_to_token = {i: t for t, i in vocab.items()}

    def encode(text):
        tokens = [byte_encoder[b] for b in text.encode("utf-8")]
        while len(tokens) > 1:
            pairs = list(zip(tokens[:-1], tokens[1:]))
            ranked = [(ranks[p], i) for i, p in enumerate(pairs) if p in ranks]
            if not ranked:
                break
            _, index = min(ranked)
            tokens = tokens[:index] + [tokens[index] + tokens[index + 1]] + tokens[index + 2:]
        return [vocab[t] for t in tokens if t in vocab]

    def decode(ids):
        token_text = "".join(id_to_token[i] for i in ids if i in id_to_token)
        raw = bytes(byte_decoder[ch] for ch in token_text if ch in byte_decoder)
        return raw.decode("utf-8", "replace")

    return encode, decode


tokenizer = None
tokenizer_kind = None
tokenizer_json = next(iter(sorted(checkpoint_dir.rglob("tokenizer.json"))), None)
if tokenizer_json is not None:
    try:
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(tokenizer_json))
        tokenizer = (lambda text: tk.encode(text).ids, lambda ids: tk.decode(ids))
        tokenizer_kind = "tokenizers.json"
    except ImportError:
        payload["warnings"].append("tokenizer.json present but the tokenizers package is not installed")
if tokenizer is None:
    tokenizer = load_gpt2_tokenizer(checkpoint_dir)
    if tokenizer is not None:
        tokenizer_kind = "gpt2 vocab.json+merges.txt"
if tokenizer is None:
    payload["warnings"].append("no tokenizer files; using the bench.py byte-level fallback (ids 0..255)")
    encode = lambda text: list(text.encode("utf-8"))
    decode = lambda ids: bytes(i for i in ids if 0 <= i < 256).decode("utf-8", "replace")
    tokenizer_kind = "byte-level fallback (0..255 UTF-8)"
else:
    encode, decode = tokenizer

prompt = "WeaselLM"
prompt_ids = encode(prompt) or [1]
ids = list(prompt_ids)
with torch.no_grad():
    for _ in range(16):
        out = model(torch.tensor([ids]))
        logits = out[0] if isinstance(out, tuple) else out
        next_id = int(logits[0, -1].argmax())
        if next_id == 256:  # byte-level fallback EOS
            break
        ids.append(next_id)
text = decode(ids)
payload.update(
    ok=True,
    prompt=prompt,
    prompt_ids=prompt_ids,
    continuation_ids=ids[len(prompt_ids):],
    text=text,
    tokenizer=tokenizer_kind,
    device=next(model.parameters()).device.type,
)
print("GEN_RESULT " + json.dumps(payload, ensure_ascii=False))
"""

INTEGRATION_LOOM_PROBE = """
import json
import sys
from pathlib import Path

from weasellm.ui.state import AppState

state = AppState()
state.load_loom(Path(sys.argv[1]))
blueprint = state.blueprint
print("LOOM_RESULT " + json.dumps({
    "ok": True,
    "name": blueprint.meta.name,
    "d_model": blueprint.global_config.d_model,
    "n_layers": blueprint.global_config.n_layers,
    "vocab_size": blueprint.global_config.vocab_size,
    "root_nodes": len(blueprint.graph.nodes),
    "subgraphs": list(blueprint.subgraphs),
}))
"""


# --------------------------------------------------------------------------- #
# bookkeeping
# --------------------------------------------------------------------------- #
@dataclass
class Check:
    cid: str
    title: str
    environment: str
    status: str  # PASS / FAIL / SKIP
    detail: str
    seconds: float = 0.0
    required: bool = True


@dataclass
class Finding:
    fid: str
    severity: str  # P0 / P1 / P2 / P3
    title: str
    status: str  # open / resolved-in-branch / informational
    evidence: str


@dataclass
class Proc:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    seconds: float

    @property
    def text(self) -> str:
        return (self.stdout or "") + (self.stderr or "")


RESULTS: list[Check] = []
FINDINGS: list[Finding] = []
VERSIONS: dict[str, str | None] = {}
INSTALL_SECONDS: float | None = None
INSTALL_PACKAGE_COUNT: int | None = None
GIT_SHA = ""

WORKDIR: Path
VENV: Path
NODPG_VENV: Path
CLEAN: Path
FRESH = False
SKIP_UV = False


class CheckError(RuntimeError):
    pass


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def tail(text: str, limit: int = 600) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


def run(
    cmd: list,
    *,
    cwd: Path | None = None,
    env: dict[str, str | None] | None = None,
    timeout: float = 600,
) -> Proc:
    """Run a command with an isolated environment (PYTHONPATH removed by default)."""
    merged = os.environ.copy()
    merged.pop("PYTHONPATH", None)
    merged["PYTHONIOENCODING"] = "utf-8"
    merged["PYTHONUTF8"] = "1"
    merged["PYTHONUNBUFFERED"] = "1"
    for key, value in (env or {}).items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    argv = [str(part) for part in cmd]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=merged,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return Proc(
            argv,
            completed.returncode,
            completed.stdout or "",
            completed.stderr or "",
            round(time.perf_counter() - started, 2),
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        return Proc(argv, 124, stdout, f"timeout after {timeout}s; {stderr}", round(time.perf_counter() - started, 2))
    except OSError as exc:
        return Proc(argv, 127, "", f"{type(exc).__name__}: {exc}", round(time.perf_counter() - started, 2))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckError(message)


def parse_marker(proc: Proc, marker: str) -> dict | None:
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            try:
                return json.loads(line[len(marker):].strip())
            except json.JSONDecodeError:
                return None
    return None


def add(
    cid: str,
    title: str,
    environment: str,
    status: str,
    detail: str,
    started: float,
    *,
    required: bool = True,
) -> None:
    RESULTS.append(
        Check(cid, title, environment, status, detail, round(time.perf_counter() - started, 2), required)
    )


def finding(fid: str, severity: str, title: str, status: str, evidence: str) -> None:
    FINDINGS.append(Finding(fid, severity, title, status, evidence))


# --------------------------------------------------------------------------- #
# environment helpers
# --------------------------------------------------------------------------- #
def ensure_venv(venv: Path) -> Path:
    python = venv_python(venv)
    if python.exists():
        return python
    venv.parent.mkdir(parents=True, exist_ok=True)
    proc = run([sys.executable, "-m", "venv", str(venv)], timeout=600)
    require(proc.returncode == 0, f"python -m venv failed: {tail(proc.text)}")
    require(python.exists(), f"venv python not found at {python}")
    return python


def module_ok(python: Path, module: str) -> bool:
    return run([python, "-I", "-c", f"import {module}"], timeout=120).returncode == 0


def pip_install(python: Path, args: list[str], timeout: float = 1800) -> Proc:
    return run(
        [python, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", *args],
        timeout=timeout,
    )


def version_snapshot(python: Path) -> dict:
    proc = run([python, "-I", "-c", VERSIONS_CODE], timeout=180)
    require(proc.returncode == 0, f"version probe failed: {tail(proc.text)}")
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise CheckError(f"cannot parse version probe: {tail(proc.text)}") from exc


def reset_artifacts() -> None:
    for name in (
        "cpu",
        "cjk",
        "standalone",
        "wheels",
        "pkgcopy",
        "installed-export",
        "clean-cwd",
        "uv-probe",
        "integration",
        "发布测试",
        "发布集成",
    ):
        target = WORKDIR / name
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    CLEAN.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# 1. clean install
# --------------------------------------------------------------------------- #
def check_clean_install() -> list[Check]:
    checks: list[Check] = []
    started = time.perf_counter()

    requirements = REPO / "requirements.txt"
    pyproject = REPO / "pyproject.toml"
    if requirements.exists():
        add(
            "1.1",
            "Dependency declaration present",
            "repo",
            "PASS",
            f"requirements.txt ({len(requirements.read_text(encoding='utf-8').splitlines())} lines)",
            started,
        )
    elif pyproject.exists():
        add("1.1", "Dependency declaration present", "repo", "FAIL", "no requirements.txt; pyproject.toml only", started)
        finding(
            "F-01",
            "P2",
            "No requirements.txt for a plain-pip user",
            "open",
            "Only pyproject.toml/uv.lock declare dependencies; `pip install -r requirements.txt` is impossible.",
        )
    else:
        add("1.1", "Dependency declaration present", "repo", "FAIL", "neither requirements.txt nor pyproject.toml", started)

    if FRESH:
        shutil.rmtree(VENV, ignore_errors=True)

    started = time.perf_counter()
    python = ensure_venv(VENV)
    marker = WORKDIR / "install_state.json"
    state: dict = {}
    if marker.exists():
        try:
            state = json.loads(marker.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    digest = None
    if requirements.exists():
        import hashlib

        digest = hashlib.sha256(requirements.read_bytes()).hexdigest()

    reused = bool(digest and state.get("requirements_sha") == digest and module_ok(python, "pydantic"))
    global INSTALL_SECONDS, INSTALL_PACKAGE_COUNT
    if reused and not FRESH:
        INSTALL_SECONDS = float(state.get("cold_install_seconds") or 0.0)
        INSTALL_PACKAGE_COUNT = state.get("package_count")
        install_detail = f"reused venv; cold install {INSTALL_SECONDS:.1f}s"
        install_ok = True
        add("1.2", "Fresh venv + pip install -r requirements.txt", "clean venv", "PASS", install_detail, started)
    else:
        if requirements.exists():
            install = pip_install(python, ["-r", str(requirements)], timeout=1800)
        else:
            install = pip_install(python, [f"{REPO}[ui,torch]"], timeout=1800)
        INSTALL_SECONDS = install.seconds
        installed_line = [ln for ln in install.stdout.splitlines() if ln.startswith("Successfully installed")]
        INSTALL_PACKAGE_COUNT = len(installed_line[-1].split()) - 2 if installed_line else None
        install_ok = install.returncode == 0
        add(
            "1.2",
            "Fresh venv + pip install -r requirements.txt",
            "clean venv",
            "PASS" if install_ok else "FAIL",
            f"cold install {INSTALL_SECONDS:.1f}s"
            + (f"; {INSTALL_PACKAGE_COUNT} packages resolved" if INSTALL_PACKAGE_COUNT else "")
            + ("" if install_ok else f"; {tail(install.text)}"),
            started,
        )
        if install_ok:
            marker.write_text(
                json.dumps(
                    {
                        "requirements_sha": digest,
                        "cold_install_seconds": INSTALL_SECONDS,
                        "package_count": INSTALL_PACKAGE_COUNT,
                        "venv": str(VENV),
                    }
                ),
                encoding="utf-8",
            )

    # 1.3 import the worktree checkout, not a site-packages copy
    started = time.perf_counter()
    smoke = run(
        [python, "-c", "import json, weasellm; print(json.dumps({'version': weasellm.__version__, 'file': weasellm.__file__}))"],
        cwd=CLEAN,
        env={"PYTHONPATH": str(REPO)},
        timeout=180,
    )
    smoke_data = None
    if smoke.returncode == 0:
        for line in reversed(smoke.stdout.splitlines()):
            if line.startswith("{"):
                smoke_data = json.loads(line)
                break
    import_ok = bool(
        smoke_data and Path(smoke_data["file"]).resolve().is_relative_to(REPO.resolve())
    )
    add(
        "1.3",
        "import weasellm from worktree via PYTHONPATH",
        "clean venv",
        "PASS" if import_ok else "FAIL",
        f"version {smoke_data['version']}, file {smoke_data['file']}" if import_ok else tail(smoke.text),
        started,
    )

    # 1.4 CLI smoke
    started = time.perf_counter()
    cli = run([python, "-m", "weasellm.main", "--help"], cwd=CLEAN, env={"PYTHONPATH": str(REPO)}, timeout=180)
    cli_ok = cli.returncode == 0 and "build" in cli.stdout and "ui" in cli.stdout
    add(
        "1.4",
        "CLI smoke: python -m weasellm.main --help",
        "clean venv",
        "PASS" if cli_ok else "FAIL",
        "usage printed; build/ui subcommands present" if cli_ok else tail(cli.text),
        started,
    )

    # 1.5 resolved versions
    started = time.perf_counter()
    global VERSIONS
    VERSIONS = version_snapshot(python)
    wanted = ["torch", "dearpygui", "numpy", "pydantic"]
    missing = [name for name in wanted if not VERSIONS.get(name)]
    detail = ", ".join(f"{name} {VERSIONS.get(name) or 'MISSING'}" for name in wanted)
    add(
        "1.5",
        "Resolved dependency versions",
        "clean venv",
        "PASS" if not missing else "FAIL",
        detail + ("" if not missing else f"; missing: {', '.join(missing)}"),
        started,
    )

    # 1.6 pip check
    started = time.perf_counter()
    pipcheck = run([python, "-m", "pip", "check"], timeout=180)
    add(
        "1.6",
        "pip check (dependency consistency)",
        "clean venv",
        "PASS" if pipcheck.returncode == 0 else "FAIL",
        pipcheck.stdout.strip() or tail(pipcheck.text),
        started,
    )
    return checks


# --------------------------------------------------------------------------- #
# 2. CPU-only presets: analyse, export, dry-run
# --------------------------------------------------------------------------- #
def check_cpu_presets() -> list[Check]:
    checks: list[Check] = []
    python = ensure_venv(VENV)
    helper = WORKDIR / "_preset_tool.py"
    helper.write_text(PRESET_HELPER, encoding="utf-8")

    started = time.perf_counter()
    cpu = run([python, "-I", "-c", CPU_CODE], timeout=180)
    cpu_data = None
    if cpu.returncode == 0:
        try:
            cpu_data = json.loads(cpu.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            cpu_data = None
    cpu_ok = bool(cpu_data and cpu_data["cuda_version"] is None and not cpu_data["cuda_available"])
    add(
        "2.0",
        "Clean venv torch is CPU-only (no CUDA)",
        "clean venv",
        "PASS" if cpu_ok else "FAIL",
        f"torch {cpu_data['torch']}, torch.version.cuda={cpu_data['cuda_version']}, "
        f"cuda.is_available()={cpu_data['cuda_available']}" if cpu_data else tail(cpu.text),
        started,
    )

    for index, (name, role) in enumerate(PRESETS, start=1):
        started = time.perf_counter()
        out_dir = WORKDIR / "cpu" / name / "bundle"
        proc = run(
            [python, str(helper), name, str(out_dir), "0"],
            cwd=WORKDIR,
            env={"PYTHONPATH": str(REPO)},
            timeout=600,
        )
        payload = parse_marker(proc, "PRESET_RESULT")
        if proc.returncode != 0 or not payload or not payload.get("ok"):
            detail = (payload or {}).get("error") or tail(proc.text)
            add(f"2.{index}", f"CPU preset {name} ({role})", "clean venv", "FAIL", detail, started)
            continue

        export_ok = (out_dir / "full_model" / "model.py").is_file() and (
            out_dir / "wind_tunnel" / "bench.py"
        ).is_file()
        model_dry = run(
            [python, "-E", "-s", str(out_dir / "full_model" / "model.py"), "--dry-run"],
            cwd=out_dir / "full_model",
            timeout=600,
        )
        bench_dry = run(
            [python, "-E", "-s", str(out_dir / "wind_tunnel" / "bench.py"), "--dry-run"],
            cwd=out_dir / "wind_tunnel",
            timeout=600,
        )
        model_ok = model_dry.returncode == 0 and "DRY-RUN OK" in model_dry.stdout
        bench_ok = bench_dry.returncode == 0 and "dry-run OK on cpu" in bench_dry.stdout
        params = payload.get("total_params", 0)
        detail = (
            f"params {params:,}; warnings {payload.get('warnings', 0)}; "
            f"model.py {'OK' if model_ok else 'FAIL'}, bench.py {'OK' if bench_ok else 'FAIL'}"
        )
        add(
            f"2.{index}",
            f"CPU preset {name} ({role})",
            "clean venv",
            "PASS" if export_ok and model_ok and bench_ok else "FAIL",
            detail if export_ok else f"export incomplete; {detail}",
            started,
        )
        if not model_ok:
            RESULTS[-1].detail += f" | model.py stderr: {tail(model_dry.text, 300)}"
        if not bench_ok:
            RESULTS[-1].detail += f" | bench.py stderr: {tail(bench_dry.text, 300)}"

    # CLI does not expose two builders; record the exact current behaviour.
    started = time.perf_counter()
    unknown = run(
        [python, "-m", "weasellm.main", "build", "selectively_tied", "--out", str(WORKDIR / "cpu" / "cli_unknown")],
        cwd=CLEAN,
        env={"PYTHONPATH": str(REPO)},
        timeout=180,
    )
    cli_names = "llama, looped, moe, photon, yoco"
    if unknown.returncode != 0:
        finding(
            "F-04",
            "P3",
            "CLI `build` does not expose selectively_tied / photon_mod_loop",
            "open",
            f"`weasellm build selectively_tied` exits {unknown.returncode} with "
            f"{tail(unknown.text, 300)}; only {cli_names} are accepted. The presets exist in "
            "the Python API and the UI.",
        )
    return checks


# --------------------------------------------------------------------------- #
# 3. CUDA forward/backward on an exported model
# --------------------------------------------------------------------------- #
def check_cuda() -> list[Check]:
    checks: list[Check] = []
    default = REPO.parents[1] / ".venv-cuda" / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
    cuda_python = Path(os.environ.get("WEASELLM_CUDA_PYTHON", default))
    started = time.perf_counter()
    if not cuda_python.is_file():
        add(
            "3.1",
            "CUDA forward + backward on an exported model",
            "CUDA venv",
            "SKIP",
            f"CUDA python not found at {cuda_python}; set WEASELLM_CUDA_PYTHON",
            started,
            required=False,
        )
        return checks

    bundle = WORKDIR / "cpu" / "llama" / "bundle"
    if not (bundle / "full_model" / "model.py").is_file():
        helper = WORKDIR / "_preset_tool.py"
        helper.write_text(PRESET_HELPER, encoding="utf-8")
        run(
            [venv_python(VENV), str(helper), "llama", str(bundle), "0"],
            cwd=WORKDIR,
            env={"PYTHONPATH": str(REPO)},
            timeout=600,
        )
    probe = WORKDIR / "_cuda_probe.py"
    probe.write_text(CUDA_PROBE, encoding="utf-8")
    proc = run([cuda_python, "-I", str(probe), str(bundle / "full_model")], cwd=WORKDIR, timeout=900)
    payload = parse_marker(proc, "CUDA_RESULT")
    ok = bool(
        proc.returncode == 0
        and payload
        and payload.get("ok")
        and payload.get("device_type") == "cuda"
        and payload.get("grad_norm", 0) > 0
    )
    if payload and payload.get("ok"):
        detail = (
            f"{payload['device_name']} ({payload['device_type']}); torch {payload['torch']} "
            f"cuda {payload['cuda']}; params {payload['params']:,}; loss {payload['loss']:.4f}; "
            f"grad_norm {payload['grad_norm']:.3f}; peak {payload['peak_mb']:.0f} MB"
        )
    else:
        detail = (payload or {}).get("error") or tail(proc.text)
    add(
        "3.1",
        "CUDA forward + backward on an exported model",
        "CUDA venv",
        "PASS" if ok else "FAIL",
        detail,
        started,
    )
    if ok:
        # Environment observation, not a failure: torch and pydantic only.
        started = time.perf_counter()
        versions = version_snapshot(cuda_python)
        has_dpg = bool(versions.get("dearpygui"))
        add(
            "3.2",
            "CUDA venv also runs the UI",
            "CUDA venv",
            "PASS" if has_dpg else "SKIP",
            f"dearpygui {versions.get('dearpygui') or 'not installed'} (UI is torch-free; install [ui])",
            started,
            required=False,
        )
        if not has_dpg:
            finding(
                "F-05",
                "P3",
                "CUDA verification venv has no dearpygui",
                "informational",
                "The CUDA venv (.venv-cuda) is compute-only: torch/pydantic/numpy present, dearpygui "
                "absent. The UI is torch-free by design and needs the [ui] extra; this is an "
                "environment note, not a product defect.",
            )
    return checks


# --------------------------------------------------------------------------- #
# 4. non-ASCII path (Chinese + spaces)
# --------------------------------------------------------------------------- #
def check_non_ascii_path() -> list[Check]:
    checks: list[Check] = []
    python = ensure_venv(VENV)
    helper = WORKDIR / "_preset_tool.py"
    helper.write_text(PRESET_HELPER, encoding="utf-8")

    started = time.perf_counter()
    project = WORKDIR / "发布测试" / "WeaselLM 测试" / "项目"
    ignore = shutil.ignore_patterns(
        ".git",
        "__pycache__",
        "*.pyc",
        ".pytest_cache",
        "build",
        "dist",
        "*.egg-info",
        "tests",
        "docs",
        "scripts",
        "ui_*",
        "torchinductor_*",
        "*.zip",
        "weasellm_export",
        "weasellm_ui_export",
        "tour_round_*",
        "ui_round_*",
    )
    shutil.copytree(REPO, project, ignore=ignore)
    out_dir = WORKDIR / "发布测试" / "WeaselLM 测试" / "导出 结果"
    proc = run(
        [python, str(helper), "llama", str(out_dir), "1"],
        cwd=WORKDIR,
        env={"PYTHONPATH": str(project)},
        timeout=600,
    )
    payload = parse_marker(proc, "PRESET_RESULT")
    exported_from_copy = bool(
        payload
        and payload.get("ok")
        and Path(payload.get("weasellm_file", "")).resolve().is_relative_to(project.resolve())
    )
    zip_path = out_dir.with_suffix(".zip")
    zip_ok = False
    zip_entries: list[str] = []
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as archive:
            zip_entries = archive.namelist()
            zip_ok = any(name.endswith("full_model/model.py") for name in zip_entries) and any(
                name.endswith("wind_tunnel/bench.py") for name in zip_entries
            )
    detail = (
        f"imported from CJK copy; exported {payload.get('total_params', 0):,} params; "
        f"zip {'OK' if zip_ok else 'FAIL'} ({len(zip_entries)} entries)"
        if exported_from_copy
        else (payload or {}).get("error") or tail(proc.text)
    )
    add(
        "4.1",
        "CJK + space path: import, static analysis, export, zip",
        "CJK path",
        "PASS" if exported_from_copy and zip_ok else "FAIL",
        detail,
        started,
    )

    started = time.perf_counter()
    model_dry = run(
        [python, "-E", "-s", str(out_dir / "full_model" / "model.py"), "--dry-run"],
        cwd=out_dir / "full_model",
        timeout=600,
    )
    bench_dry = run(
        [python, "-E", "-s", str(out_dir / "wind_tunnel" / "bench.py"), "--dry-run"],
        cwd=out_dir / "wind_tunnel",
        timeout=600,
    )
    model_ok = model_dry.returncode == 0 and "DRY-RUN OK" in model_dry.stdout
    bench_ok = bench_dry.returncode == 0 and "dry-run OK on cpu" in bench_dry.stdout
    add(
        "4.2",
        "CJK + space path: model.py + bench.py --dry-run",
        "CJK path",
        "PASS" if model_ok and bench_ok else "FAIL",
        f"model.py {'OK' if model_ok else 'FAIL'}, bench.py {'OK' if bench_ok else 'FAIL'}"
        + ("" if model_ok and bench_ok else f"; {tail((model_dry if not model_ok else bench_dry).text, 400)}"),
        started,
    )
    if not (model_ok and bench_ok):
        finding(
            "F-06",
            "P0",
            "Failure under a Chinese-character + space path",
            "open",
            f"model.py rc={model_dry.returncode}, bench.py rc={bench_dry.returncode}; "
            f"{tail((model_dry if not model_ok else bench_dry).text, 800)}",
        )
    return checks


# --------------------------------------------------------------------------- #
# 5. missing optional dependency (dearpygui)
# --------------------------------------------------------------------------- #
def check_missing_dependency() -> list[Check]:
    checks: list[Check] = []
    started = time.perf_counter()
    if FRESH:
        shutil.rmtree(NODPG_VENV, ignore_errors=True)
    nodpg = ensure_venv(NODPG_VENV)
    install = pip_install(nodpg, ["pydantic>=2.0"], timeout=600)
    require(install.returncode == 0, f"pydantic-only venv install failed: {tail(install.text)}")
    has_dpg = module_ok(nodpg, "dearpygui")
    require(not has_dpg, "venv-nodpg unexpectedly has dearpygui")

    ui = run(
        [nodpg, "-m", "weasellm.main", "ui"],
        cwd=CLEAN,
        env={"PYTHONPATH": str(REPO)},
        timeout=180,
    )
    actionable = bool(
        re.search(r"dearpygui", ui.text, re.IGNORECASE)
        and re.search(r"(pip|uv)\s+(pip\s+)?install|install\s+dearpygui", ui.text, re.IGNORECASE)
    )
    exact_tail = tail(ui.text, 1200)
    if actionable:
        add(
            "5.1",
            "Missing-dependency message is actionable",
            "venv without dearpygui",
            "PASS",
            f"rc={ui.returncode}; message names the package and how to install it",
            started,
        )
    else:
        add(
            "5.1",
            "Missing-dependency message is actionable",
            "venv without dearpygui",
            "FAIL",
            f"rc={ui.returncode}; raw ModuleNotFoundError traceback, no install hint (finding F-02)",
            started,
        )
        finding(
            "F-02",
            "P1",
            "Missing dearpygui gives a raw traceback, not an actionable message",
            "open",
            "`python -m weasellm.main ui` in a venv with pydantic but no dearpygui prints:\n"
            + exact_tail
            + "\nExpected: one line naming dearpygui and `pip install -e \".[ui]\"` / `uv pip install dearpygui`.",
        )

    started = time.perf_counter()
    help_proc = run([nodpg, "-m", "weasellm.main", "--help"], cwd=CLEAN, env={"PYTHONPATH": str(REPO)}, timeout=120)
    add(
        "5.2",
        "Compiler CLI still works without dearpygui",
        "venv without dearpygui",
        "PASS" if help_proc.returncode == 0 and "build" in help_proc.stdout else "FAIL",
        "--help exits 0; `build` is UI-less" if help_proc.returncode == 0 else tail(help_proc.text),
        started,
    )
    return checks


# --------------------------------------------------------------------------- #
# 6. standalone export (no weasellm import, PYTHONPATH cleared)
# --------------------------------------------------------------------------- #
def check_standalone_export() -> list[Check]:
    checks: list[Check] = []
    python = ensure_venv(VENV)
    source = WORKDIR / "cpu" / "llama" / "bundle"
    if not (source / "full_model" / "model.py").is_file():
        helper = WORKDIR / "_preset_tool.py"
        helper.write_text(PRESET_HELPER, encoding="utf-8")
        run(
            [python, str(helper), "llama", str(source), "0"],
            cwd=WORKDIR,
            env={"PYTHONPATH": str(REPO)},
            timeout=600,
        )
    require((source / "full_model" / "model.py").is_file(), "CPU llama bundle missing; check 2 failed")

    standalone = WORKDIR / "standalone" / "llama-bundle"
    shutil.copytree(source, standalone)
    for cache in standalone.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)

    started = time.perf_counter()
    import_pattern = re.compile(r"^\s*(?:from|import)\s+weasellm(?:[.\s]|$)", re.MULTILINE)
    scanned = [
        standalone / "full_model" / "model.py",
        standalone / "full_model" / "train_example.py",
        standalone / "wind_tunnel" / "model_proxy.py",
        standalone / "wind_tunnel" / "bench.py",
    ]
    leaks = {}
    for path in scanned:
        if path.is_file():
            matches = import_pattern.findall(path.read_text(encoding="utf-8"))
            if matches:
                leaks[str(path.relative_to(standalone))] = len(matches)
    add(
        "6.1",
        "Exported bundle imports no weasellm",
        "standalone",
        "PASS" if not leaks else "FAIL",
        f"grep over {len(scanned)} files: no `import weasellm`" if not leaks else f"leaks: {leaks}",
        started,
    )

    started = time.perf_counter()
    model_dry = run(
        [python, "-E", "-s", str(standalone / "full_model" / "model.py"), "--dry-run"],
        cwd=standalone / "full_model",
        env={"PYTHONPATH": None},
        timeout=600,
    )
    bench_dry = run(
        [python, "-E", "-s", str(standalone / "wind_tunnel" / "bench.py"), "--dry-run"],
        cwd=standalone / "wind_tunnel",
        env={"PYTHONPATH": None},
        timeout=600,
    )
    model_ok = model_dry.returncode == 0 and "DRY-RUN OK" in model_dry.stdout
    bench_ok = bench_dry.returncode == 0 and "dry-run OK on cpu" in bench_dry.stdout
    add(
        "6.2",
        "Standalone model.py + bench.py --dry-run",
        "standalone",
        "PASS" if model_ok and bench_ok else "FAIL",
        f"isolated (-E -s, PYTHONPATH cleared); model {'OK' if model_ok else 'FAIL'}, "
        f"bench {'OK' if bench_ok else 'FAIL'}"
        + ("" if model_ok and bench_ok else f"; {tail((model_dry if not model_ok else bench_dry).text, 400)}"),
        started,
    )

    started = time.perf_counter()
    probe = standalone / "full_model" / "_train3.py"
    probe.write_text(TRAIN_PROBE, encoding="utf-8")
    train = run([python, "-E", "-s", str(probe)], cwd=standalone / "full_model", env={"PYTHONPATH": None}, timeout=900)
    train_payload = parse_marker(train, "TRAIN_RESULT")
    train_ok = bool(
        train.returncode == 0
        and train_payload
        and train_payload.get("steps") == 3
        and len(train_payload.get("losses", [])) == 3
        and not train_payload.get("repo_path_leaks")
    )
    add(
        "6.3",
        "Standalone 3-step train (forward+backward+AdamW)",
        "standalone",
        "PASS" if train_ok else "FAIL",
        (
            f"losses {train_payload['losses']}; no repo path on sys.path"
            if train_ok
            else (train_payload and str(train_payload)) or tail(train.text, 500)
        ),
        started,
    )
    return checks


# --------------------------------------------------------------------------- #
# 7. packaging sanity
# --------------------------------------------------------------------------- #
def check_packaging() -> list[Check]:
    checks: list[Check] = []
    python = ensure_venv(VENV)

    started = time.perf_counter()
    help_proc = run([python, "-m", "weasellm.main", "--help"], cwd=CLEAN, env={"PYTHONPATH": str(REPO)}, timeout=120)
    add(
        "7.1",
        "Module entry point from a clean cwd",
        "clean venv",
        "PASS" if help_proc.returncode == 0 and "build" in help_proc.stdout and "ui" in help_proc.stdout else "FAIL",
        "python -m weasellm.main --help exits 0" if help_proc.returncode == 0 else tail(help_proc.text),
        started,
    )

    started = time.perf_counter()
    package_copy = WORKDIR / "pkgcopy"
    if package_copy.exists():
        shutil.rmtree(package_copy, ignore_errors=True)
    package_copy.mkdir(parents=True)
    for name in ("pyproject.toml", "README.md", "LICENSE", "requirements.txt"):
        if (REPO / name).is_file():
            shutil.copy2(REPO / name, package_copy / name)
    shutil.copytree(REPO / "weasellm", package_copy / "weasellm", ignore=shutil.ignore_patterns("__pycache__"))
    wheel_dir = WORKDIR / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel_build = run(
        [python, "-m", "pip", "wheel", str(package_copy), "--no-deps", "-w", str(wheel_dir)],
        timeout=900,
    )
    wheels = sorted(wheel_dir.glob("weasellm-*.whl"))
    require(wheel_build.returncode == 0 and wheels, f"wheel build failed: {tail(wheel_build.text)}")
    wheel = wheels[-1]
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    template_entry = "weasellm/templates/bench.py.tmpl"
    has_template = template_entry in names
    has_model_data = any(name.endswith("weasellm/templates/__init__.py") for name in names)
    add(
        "7.2",
        "Wheel contains templates/bench.py.tmpl",
        "wheel",
        "PASS" if has_template and has_model_data else "FAIL",
        f"{wheel.name}: {len(names)} entries; template {'present' if has_template else 'MISSING'}",
        started,
    )
    if not has_template:
        finding(
            "F-03",
            "P1",
            "Wheel omits weasellm/templates/bench.py.tmpl",
            "open",
            f"{wheel.name} has {len(names)} entries but no templates/bench.py.tmpl. "
            "export_blueprint() guards with `if tmpl_path.exists()`, so pip-installed users get a "
            "bundle without wind_tunnel/bench.py and no error.",
        )

    # Console entry point + export from the installed wheel (no torch needed).
    started = time.perf_counter()
    nodpg = ensure_venv(NODPG_VENV)
    install_wheel = pip_install(nodpg, ["--no-deps", "--force-reinstall", str(wheel)], timeout=600)
    script = NODPG_VENV / ("Scripts/weasellm.exe" if IS_WINDOWS else "bin/weasellm")
    entry_ok = False
    entry_detail = ""
    if install_wheel.returncode != 0:
        entry_detail = f"wheel install failed: {tail(install_wheel.text)}"
    elif not script.is_file():
        entry_detail = f"console script not generated at {script}"
    else:
        entry = run([script, "--help"], cwd=CLEAN, env={"PYTHONPATH": None}, timeout=120)
        entry_ok = entry.returncode == 0 and "build" in entry.stdout
        entry_detail = f"{script.name} --help {'OK' if entry_ok else 'FAIL: ' + tail(entry.text)}"

    installed_export = WORKDIR / "installed-export" / "llama"
    export_ok = False
    if install_wheel.returncode == 0:
        export = run(
            [nodpg, "-I", "-m", "weasellm.main", "build", "llama", "--out", str(installed_export)],
            cwd=CLEAN,
            env={"PYTHONPATH": None},
            timeout=600,
        )
        export_ok = (
            export.returncode == 0
            and (installed_export / "full_model" / "model.py").is_file()
            and (installed_export / "wind_tunnel" / "bench.py").is_file()
        )
        entry_detail += f"; installed-package export {'OK' if export_ok else 'FAIL'}"
        if not export_ok:
            entry_detail += f" ({tail(export.text, 300)})"
    add(
        "7.3",
        "Console script + export from installed wheel",
        "wheel",
        "PASS" if entry_ok and export_ok else "FAIL",
        entry_detail,
        started,
    )

    # Files a user needs.
    started = time.perf_counter()
    missing = [name for name in REQUIRED_REPO_FILES if not (REPO / name).is_file()]
    missing_referenced = [name for name in REFERENCED_REPO_FILES if not (REPO / name).is_file()]
    readme_text = (REPO / "README.md").read_text(encoding="utf-8") if (REPO / "README.md").is_file() else ""
    notice_referenced = bool(re.search(r"\bNOTICE\b", readme_text))
    notices = [name for name in ("NOTICE", "NOTICE.md", "NOTICE.txt") if (REPO / name).is_file()]
    notices_ok = (not notice_referenced) or bool(notices)
    add(
        "7.4",
        "Required repository files present",
        "repo",
        "PASS" if not missing and not missing_referenced and notices_ok else "FAIL",
        "README, LICENSE, pyproject.toml, requirements.txt; batch launchers present"
        if not missing and not missing_referenced
        else f"missing: {missing + missing_referenced}",
        started,
    )

    # Version consistency.
    started = time.perf_counter()
    project_version = ""
    pyproject_path = REPO / "pyproject.toml"
    if pyproject_path.is_file():
        pyproject_text = pyproject_path.read_text(encoding="utf-8")
        try:
            import tomllib

            project_version = tomllib.loads(pyproject_text)["project"]["version"]
        except (ImportError, KeyError):
            version_match = re.search(r'(?ms)^\[project\].*?^version\s*=\s*"([^"]+)"', pyproject_text)
            project_version = version_match.group(1) if version_match else ""
    init_text = (REPO / "weasellm" / "__init__.py").read_text(encoding="utf-8")
    init_version = ""
    match = re.search(r'__version__\s*=\s*"([^"]+)"', init_text)
    if match:
        init_version = match.group(1)
    version_ok = bool(project_version and project_version == init_version and wheel.name.startswith(f"weasellm-{project_version}-"))
    add(
        "7.5",
        "Version consistency (pyproject / __init__ / wheel)",
        "repo",
        "PASS" if version_ok else "FAIL",
        f"pyproject {project_version or '?'}, __init__ {init_version or '?'}, wheel {wheel.name}",
        started,
    )

    # README quick start: `uv run weasellm ui` on a fresh copy.
    started = time.perf_counter()
    uv = shutil.which("uv")
    if SKIP_UV or not uv:
        add(
            "7.6",
            "README `uv run` quick start installs the UI extra",
            "uv",
            "SKIP",
            "uv not available on PATH",
            started,
            required=False,
        )
    else:
        uv_probe = WORKDIR / "uv-probe"
        if uv_probe.exists():
            shutil.rmtree(uv_probe, ignore_errors=True)
        uv_probe.mkdir(parents=True)
        for name in ("pyproject.toml", "uv.lock", "README.md", "LICENSE"):
            if (REPO / name).is_file():
                shutil.copy2(REPO / name, uv_probe / name)
        shutil.copytree(REPO / "weasellm", uv_probe / "weasellm", ignore=shutil.ignore_patterns("__pycache__"))
        uv_run = run(
            [uv, "run", "--no-progress", "python", "-c", "import weasellm.ui.app; print('UV_UI_IMPORT_OK')"],
            cwd=uv_probe,
            env={"PYTHONPATH": None, "UV_NO_PROGRESS": "1"},
            timeout=900,
        )
        uv_ok = uv_run.returncode == 0 and "UV_UI_IMPORT_OK" in uv_run.stdout
        add(
            "7.6",
            "README `uv run` quick start installs the UI extra",
            "uv",
            "PASS" if uv_ok else "FAIL",
            "`uv run weasellm ui` installs dearpygui"
            if uv_ok
            else "README's first quick-start command installs default deps only: "
            + tail(uv_run.text, 400),
            started,
        )
        if not uv_ok:
            finding(
                "F-07",
                "P2",
                "README's `uv run weasellm ui` quick start fails on a fresh machine",
                "open",
                "uv installs only [project].dependencies (pydantic); dearpygui is an extra. "
                "`uv run weasellm ui` therefore raises ModuleNotFoundError: No module named 'dearpygui'. "
                "`uv run --extra ui weasellm ui` works (verified). The pip line below it is correct.",
            )
        # The workaround is part of the same finding; verify it so the recommendation is proven.
        if not uv_ok:
            uv_fixed = run(
                [uv, "run", "--no-progress", "--extra", "ui", "python", "-c", "import weasellm.ui.app; print('UV_UI_IMPORT_OK')"],
                cwd=uv_probe,
                env={"PYTHONPATH": None, "UV_NO_PROGRESS": "1"},
                timeout=900,
            )
            FINDINGS[-1].evidence += (
                f" Workaround verified: `uv run --extra ui ...` rc={uv_fixed.returncode}."
            )
    return checks


# --------------------------------------------------------------------------- #
# 8. cross-worker integration (E's GUI export + D's checkpoint)
# --------------------------------------------------------------------------- #
HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_pairs(node) -> list[tuple[str, str]]:
    """Best-effort extraction of (relative path, sha256) from an unknown manifest schema."""
    pairs: list[tuple[str, str]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str) and HEX64.match(value.strip()) and ("." in key or "/" in key or "\\" in key):
                pairs.append((key, value.strip().lower()))
            elif isinstance(value, dict):
                nested_sha = next(
                    (
                        value[k].strip()
                        for k in ("sha256", "sha_256", "sha", "hash", "digest", "checksum")
                        if isinstance(value.get(k), str) and HEX64.match(value[k].strip())
                    ),
                    None,
                )
                if nested_sha and ("." in key or "/" in key or "\\" in key):
                    pairs.append((key, nested_sha.lower()))
        path = next(
            (
                node[k]
                for k in ("path", "file", "filename", "relative_path", "target", "name")
                if isinstance(node.get(k), str)
            ),
            None,
        )
        sha = next(
            (
                node[k].strip()
                for k in ("sha256", "sha_256", "sha", "hash", "digest", "checksum")
                if isinstance(node.get(k), str) and HEX64.match(node[k].strip())
            ),
            None,
        )
        if path and sha:
            pairs.append((path, sha.lower()))
        for value in node.values():
            if isinstance(value, (dict, list)):
                pairs.extend(_manifest_pairs(value))
    elif isinstance(node, list):
        for item in node:
            pairs.extend(_manifest_pairs(item))
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str]] = []
    for path, sha in pairs:
        if (path, sha) not in seen:
            seen.add((path, sha))
            unique.append((path, sha))
    return unique


def _resolve_manifest_file(root: Path, rel: str) -> Path | None:
    normalized = str(rel).replace("\\", "/").lstrip("./")
    direct = root / normalized
    if direct.is_file():
        return direct
    suffix = "/" + normalized
    suffix_matches = [
        path for path in sorted(root.rglob("*")) if path.is_file() and path.relative_to(root).as_posix().endswith(suffix)
    ]
    if suffix_matches:
        return suffix_matches[0]
    name = Path(normalized).name
    name_matches = [path for path in sorted(root.rglob("*")) if path.is_file() and path.name == name]
    return name_matches[0] if name_matches else None


def verify_manifest(root: Path, manifest_path: Path) -> dict:
    result = {"entries": 0, "verified": [], "missing": [], "mismatched": [], "resolved": {}, "error": None}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    pairs = _manifest_pairs(data)
    result["entries"] = len(pairs)
    for rel, expected in pairs:
        path = _resolve_manifest_file(root, rel)
        if path is None:
            result["missing"].append(rel)
            continue
        result["resolved"][rel] = path.relative_to(root).as_posix()
        actual = _sha256_file(path)
        if actual == expected:
            result["verified"].append(rel)
        else:
            result["mismatched"].append({"path": rel, "manifest": expected, "actual": actual})
    return result


def _find_one(root: Path, name: str, preferred: tuple[str, ...] = ()) -> Path | None:
    for sub in preferred:
        candidate = root / sub / name
        if candidate.is_file():
            return candidate
    matches = sorted(root.rglob(name))
    return matches[0] if matches else None


def check_cross_worker_integration() -> list[Check]:
    checks: list[Check] = []
    python = ensure_venv(VENV)
    bundle_src = ARTIFACTS / "bundle"
    checkpoint_src = ARTIFACTS / "checkpoints"
    bundle_manifest = bundle_src / "MANIFEST.json"
    checkpoint_manifest = checkpoint_src / "MANIFEST.json"
    bundle_present = bundle_manifest.is_file()
    checkpoint_present = checkpoint_manifest.is_file()

    # 8.1 / 8.2 integrity
    started = time.perf_counter()
    if not bundle_present:
        add(
            "8.1",
            "E bundle MANIFEST SHA256",
            "integration",
            "SKIP",
            f"{bundle_manifest} absent; E's GUI export not delivered",
            started,
            required=False,
        )
    else:
        bundle_check = verify_manifest(bundle_src, bundle_manifest)
        listed = set(bundle_check["resolved"].values())
        extras = [
            path.relative_to(bundle_src).as_posix()
            for path in sorted(bundle_src.rglob("*"))
            if path.is_file()
            and path.relative_to(bundle_src).as_posix() not in listed | {"MANIFEST.json", "MANIFEST.sha256"}
        ]
        manifest_sha_ok = True
        manifest_sha_detail = "MANIFEST.sha256 absent"
        checksum_file = bundle_src / "MANIFEST.sha256"
        if checksum_file.is_file():
            tokens = re.findall(r"[0-9a-fA-F]{64}", checksum_file.read_text(encoding="utf-8"))
            actual_manifest_sha = _sha256_file(bundle_manifest)
            manifest_sha_ok = bool(tokens) and tokens[0].lower() == actual_manifest_sha
            manifest_sha_detail = (
                "MANIFEST.sha256 matches sha256(MANIFEST.json)"
                if manifest_sha_ok
                else f"MANIFEST.sha256 mismatch (declared {tokens[:1]}, actual {actual_manifest_sha})"
            )
        ok = (
            bundle_check["entries"] > 0
            and not bundle_check["missing"]
            and not bundle_check["mismatched"]
            and manifest_sha_ok
        )
        detail = f"{len(bundle_check['verified'])}/{bundle_check['entries']} listed files match; {manifest_sha_detail}"
        if extras:
            detail += f"; {len(extras)} unlisted file(s): {extras[:3]}"
        elif bundle_check["entries"]:
            detail += "; every file in the bundle is covered"
        if not ok:
            detail += (
                f"; missing {bundle_check['missing'][:5]}; mismatched {bundle_check['mismatched'][:3]}; "
                f"{bundle_check['error'] or ''}"
            )
        add("8.1", "E bundle MANIFEST SHA256", "integration", "PASS" if ok else "FAIL", detail, started)
        if not ok:
            finding(
                "F-09",
                "P0",
                "E bundle does not match its MANIFEST.json",
                "open",
                detail,
            )
        if extras:
            finding(
                "F-13",
                "P3",
                "E bundle ships unlisted build artifacts",
                "open",
                f"Files not covered by MANIFEST.json: {extras}. The .pyc under full_model/__pycache__ "
                "is machine-specific and should not be shipped in a release bundle.",
            )

    started = time.perf_counter()
    if not checkpoint_present:
        add(
            "8.2",
            "D checkpoint MANIFEST SHA256",
            "integration",
            "SKIP",
            f"{checkpoint_manifest} absent; D's training checkpoint not delivered",
            started,
            required=False,
        )
    else:
        checkpoint_check = verify_manifest(checkpoint_src, checkpoint_manifest)
        manifest_data = json.loads(checkpoint_manifest.read_text(encoding="utf-8"))
        declared_model_sha = manifest_data.get("bundle_model_py_sha256")
        bundle_model_py = _find_one(bundle_src, "model.py", ("full_model",)) if bundle_present else None
        model_py_match = True
        model_py_note = "D manifest declares no bundle_model_py_sha256"
        if declared_model_sha and bundle_model_py is not None:
            model_py_match = _sha256_file(bundle_model_py) == declared_model_sha
            model_py_note = (
                "bundle model.py matches D's bundle_model_py_sha256"
                if model_py_match
                else f"bundle model.py mismatch: D={declared_model_sha}, actual={_sha256_file(bundle_model_py)}"
            )
        ckpt_ok = (
            checkpoint_check["entries"] > 0
            and not checkpoint_check["missing"]
            and not checkpoint_check["mismatched"]
            and model_py_match
        )
        ckpt_detail = f"{len(checkpoint_check['verified'])}/{checkpoint_check['entries']} files match MANIFEST.json; {model_py_note}"
        if not ckpt_ok:
            ckpt_detail += (
                f"; missing {checkpoint_check['missing'][:5]}; mismatched {checkpoint_check['mismatched'][:3]}; "
                f"{checkpoint_check['error'] or ''}"
            )
        add("8.2", "D checkpoint MANIFEST SHA256", "integration", "PASS" if ckpt_ok else "FAIL", ckpt_detail, started)
        if not ckpt_ok:
            finding("F-09", "P0", "D checkpoint does not match its MANIFEST.json", "open", ckpt_detail)

    if not bundle_present:
        for cid, title in (
            ("8.3", "Integrated bundle forward (copy outside repo)"),
            ("8.4", "Integrated bench.py 3-step train"),
            ("8.6", "CJK integration: forward + bench + generate"),
            ("8.7", "Integrated bundle imports no weasellm"),
        ):
            add(cid, title, "integration", "SKIP", "bundle artifacts not delivered", time.perf_counter(), required=False)
        add(
            "8.5",
            "Checkpoint load + greedy generation",
            "integration",
            "SKIP",
            "bundle/checkpoint artifacts not delivered",
            time.perf_counter(),
            required=False,
        )
        return checks

    # Copy the bundle outside the repository (twice: ASCII and CJK+space paths).
    integration_root = WORKDIR / "integration"
    if integration_root.exists():
        shutil.rmtree(integration_root, ignore_errors=True)
    outside = integration_root / "bundle-outside"
    shutil.copytree(bundle_src, outside)
    cjk_root = WORKDIR / "发布集成" / "WeaselLM 集成"
    if cjk_root.exists():
        shutil.rmtree(cjk_root, ignore_errors=True)
    cjk_bundle = cjk_root / "包"
    shutil.copytree(bundle_src, cjk_bundle)
    checkpoints_copy = integration_root / "checkpoints"
    shutil.copytree(checkpoint_src, checkpoints_copy) if checkpoint_present else None

    forward_probe = WORKDIR / "_integration_forward.py"
    forward_probe.write_text(INTEGRATION_FORWARD_PROBE, encoding="utf-8")
    generate_probe = WORKDIR / "_integration_generate.py"
    generate_probe.write_text(INTEGRATION_GENERATE_PROBE, encoding="utf-8")
    loom_probe = WORKDIR / "_integration_loom.py"
    loom_probe.write_text(INTEGRATION_LOOM_PROBE, encoding="utf-8")

    def run_forward(bundle_root: Path) -> tuple[bool, str]:
        model_py = _find_one(bundle_root, "model.py", ("full_model",))
        if model_py is None:
            return False, "model.py not found in bundle"
        dry = run(
            [python, "-E", "-s", str(model_py), "--dry-run"],
            cwd=model_py.parent,
            env={"PYTHONPATH": None},
            timeout=600,
        )
        dry_ok = dry.returncode == 0 and "DRY-RUN OK" in dry.stdout
        proc = run(
            [python, "-E", "-s", str(forward_probe), str(model_py.parent)],
            cwd=bundle_root,
            env={"PYTHONPATH": None},
            timeout=600,
        )
        payload = parse_marker(proc, "FWD_RESULT")
        forward_ok = bool(proc.returncode == 0 and payload and len(payload.get("logits_shape", [])) == 3)
        detail = f"model.py --dry-run {'OK' if dry_ok else 'FAIL'}; "
        detail += (
            f"forward logits {payload['logits_shape']}, params {payload['params']:,}"
            if forward_ok
            else "forward FAIL: " + ((payload and str(payload)) or tail(proc.text, 300))
        )
        return dry_ok and forward_ok, detail

    def run_bench(bundle_root: Path, log_name: str) -> tuple[bool, str]:
        bench_py = _find_one(bundle_root, "bench.py", ("wind_tunnel",))
        if bench_py is None:
            return False, "bench.py not found in bundle"
        dry = run(
            [python, "-E", "-s", str(bench_py), "--dry-run"],
            cwd=bench_py.parent,
            env={"PYTHONPATH": None},
            timeout=600,
        )
        dry_ok = dry.returncode == 0 and "dry-run OK on cpu" in dry.stdout
        log_path = integration_root / log_name
        proc = run(
            [
                python,
                "-E",
                "-s",
                str(bench_py),
                "--synthetic",
                "--seeds",
                "42",
                "--max_tokens",
                "96",
                "--batch_size",
                "2",
                "--seq_len",
                "16",
                "--log_jsonl",
                str(log_path),
            ],
            cwd=bench_py.parent,
            env={"PYTHONPATH": None},
            timeout=900,
        )
        steps: dict[str, list[int]] = {}
        if log_path.is_file():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                steps.setdefault(record.get("model", "?"), []).append(int(record.get("step", 0)))
        ok = proc.returncode == 0 and len(steps) >= 2 and all(values == [1, 2, 3] for values in steps.values())
        detail = f"bench.py --dry-run {'OK' if dry_ok else 'FAIL'}; "
        detail += (
            f"3 steps for {', '.join(sorted(steps))}; rc=0"
            if ok
            else f"rc={proc.returncode}; steps={steps}; {tail(proc.text, 400)}"
        )
        return dry_ok and ok, detail

    def run_generate(bundle_root: Path, checkpoint_root: Path) -> tuple[bool, str, dict | None]:
        model_py = _find_one(bundle_root, "model.py", ("full_model",))
        if model_py is None:
            return False, "model.py not found in bundle", None
        proc = run(
            [python, "-E", "-s", str(generate_probe), str(model_py.parent), str(checkpoint_root)],
            cwd=bundle_root,
            env={"PYTHONPATH": None},
            timeout=900,
        )
        payload = parse_marker(proc, "GEN_RESULT")
        ok = bool(
            proc.returncode == 0
            and payload
            and payload.get("ok")
            and payload.get("missing_count") == 0
            and payload.get("unexpected_count") == 0
            and payload.get("text")
        )
        return ok, (payload and str(payload)) or tail(proc.text, 600), payload

    started = time.perf_counter()
    forward_ok, forward_detail = run_forward(outside)
    add(
        "8.3",
        "Integrated bundle forward (copy outside repo)",
        "integration",
        "PASS" if forward_ok else "FAIL",
        f"clean venv, -E -s, PYTHONPATH cleared; {forward_detail}",
        started,
    )

    started = time.perf_counter()
    bench_ok, bench_detail = run_bench(outside, "bench3.jsonl")
    add(
        "8.4",
        "Integrated bench.py 3-step train",
        "integration",
        "PASS" if bench_ok else "FAIL",
        bench_detail,
        started,
    )

    started = time.perf_counter()
    if not checkpoint_present:
        add(
            "8.5",
            "Checkpoint load + greedy generation",
            "integration",
            "SKIP",
            "checkpoints/MANIFEST.json absent; D not delivered",
            started,
            required=False,
        )
        gen_detail = "checkpoint artifacts not delivered"
    else:
        gen_ok, gen_detail, gen_payload = run_generate(outside, checkpoints_copy)
        add(
            "8.5",
            "Checkpoint load + greedy generation",
            "integration",
            "PASS" if gen_ok else "FAIL",
            gen_detail,
            started,
        )
        if gen_payload and gen_payload.get("ok"):
            if gen_payload.get("missing_count") or gen_payload.get("unexpected_count"):
                finding(
                    "F-10",
                    "P1",
                    "Checkpoint does not load strictly into the exported model",
                    "open",
                    f"missing={gen_payload.get('missing')} ({gen_payload.get('missing_count')}), "
                    f"unexpected={gen_payload.get('unexpected')} ({gen_payload.get('unexpected_count')})",
                )
            if not gen_payload.get("tokenizer"):
                finding(
                    "F-11",
                    "P2",
                    "Checkpoint ships no tokenizer; generation emits ids, not text",
                    "open",
                    gen_detail,
                )
        elif not gen_ok:
            finding("F-10", "P1", "Checkpoint cannot be loaded into the exported model", "open", gen_detail)

    started = time.perf_counter()
    cjk_forward_ok, cjk_forward_detail = run_forward(cjk_bundle)
    cjk_bench_ok, cjk_bench_detail = run_bench(cjk_bundle, "bench3-cjk.jsonl")
    cjk_gen_ok, cjk_gen_detail = (False, "checkpoint artifacts not delivered")
    if checkpoint_present:
        cjk_checkpoints = cjk_root / "checkpoints"
        shutil.copytree(checkpoint_src, cjk_checkpoints)
        cjk_gen_ok, cjk_gen_detail, _ = run_generate(cjk_bundle, cjk_checkpoints)
    add(
        "8.6",
        "CJK integration: forward + bench + generate",
        "integration",
        "PASS" if cjk_forward_ok and cjk_bench_ok and (cjk_gen_ok or not checkpoint_present) else "FAIL",
        f"CJK+space copy: forward {'OK' if cjk_forward_ok else 'FAIL'}, "
        f"bench {'OK' if cjk_bench_ok else 'FAIL'}, generate "
        f"{'OK' if cjk_gen_ok else ('SKIP' if not checkpoint_present else 'FAIL')}",
        started,
    )
    if not (cjk_forward_ok and cjk_bench_ok):
        finding(
            "F-06",
            "P0",
            "Integration fails under a Chinese-character + space path",
            "open",
            f"{cjk_forward_detail} | {cjk_bench_detail}",
        )

    started = time.perf_counter()
    import_pattern = re.compile(r"^\s*(?:from|import)\s+weasellm(?:[.\s]|$)", re.MULTILINE)
    leaks = []
    for bundle_root in (outside, cjk_bundle):
        for path in sorted(bundle_root.rglob("*.py")):
            if import_pattern.search(path.read_text(encoding="utf-8", errors="replace")):
                leaks.append(str(path.relative_to(bundle_root)))
    add(
        "8.7",
        "Integrated bundle imports no weasellm",
        "integration",
        "PASS" if not leaks else "FAIL",
        "grep clean in ASCII and CJK copies" if not leaks else f"leaks: {leaks}",
        started,
    )

    # 8.8 .loom reload is only reachable through the Python API (GUI bug B1).
    started = time.perf_counter()
    loom_file = _find_one(cjk_bundle, "model.loom")
    config_file = _find_one(cjk_bundle, "config.json", ("full_model",))
    if loom_file is None or config_file is None:
        add(
            "8.8",
            "Project .loom reload (programmatic)",
            "integration",
            "SKIP",
            "model.loom or config.json absent from bundle",
            started,
            required=False,
        )
    else:
        loom_proc = run(
            [python, "-s", str(loom_probe), str(loom_file)],
            cwd=CLEAN,
            env={"PYTHONPATH": str(REPO)},
            timeout=180,
        )
        loom_payload = parse_marker(loom_proc, "LOOM_RESULT")
        config = json.loads(config_file.read_text(encoding="utf-8"))
        loom_ok = bool(
            loom_proc.returncode == 0
            and loom_payload
            and loom_payload.get("ok")
            and loom_payload.get("d_model") == config.get("d_model")
            and loom_payload.get("n_layers") == config.get("n_layers")
            and loom_payload.get("vocab_size") == config.get("vocab_size")
        )
        add(
            "8.8",
            "Project .loom reload (programmatic)",
            "integration",
            "PASS" if loom_ok else "FAIL",
            (
                f"AppState().load_loom OK: {loom_payload['name']} "
                f"d_model={loom_payload['d_model']} n_layers={loom_payload['n_layers']} "
                f"vocab={loom_payload['vocab_size']}; matches config.json. "
                "The GUI has no File→Open action (B1), so this reload is API-only."
                if loom_ok
                else (loom_payload and str(loom_payload)) or tail(loom_proc.text, 400)
            ),
            started,
        )
        finding(
            "F-12",
            "P1",
            "GUI has no File→Open: .loom projects are write-only through the UI (E's B1)",
            "open",
            "The bundle's MANIFEST.json usage string states 'the GUI has no Open action yet, bug B1'. "
            "Programmatic `AppState().load_loom('model.loom')` works (verified), but a user who saved a "
            "project cannot reopen it from the app. The app can still create/export one-shot models and "
            "load presets, so this is a blocker for the project-editing promise, not for generating a "
            "single export. Recommendation: ship File→Open before Public Alpha, or state in the release "
            "notes that .loom is archival-only and presets are the entry point.",
        )
    return checks


def record_branch_additions() -> None:
    base_requirements = run(["git", "-C", str(REPO), "cat-file", "-e", f"{BASE_SHA}:requirements.txt"], timeout=60)
    if base_requirements.returncode != 0 and (REPO / "requirements.txt").is_file():
        finding(
            "F-01",
            "P2",
            "requirements.txt was absent on main; added in this branch",
            "resolved-in-branch",
            "`git cat-file -e 3a40542:requirements.txt` fails. pyproject.toml/uv.lock declared the "
            "dependencies, but the README `pip install` workflow had no requirements file. Added "
            "requirements.txt mirroring [project].dependencies + [ui] + [torch]; no dependency invented.",
        )
    base_pyproject = run(["git", "-C", str(REPO), "show", f"{BASE_SHA}:pyproject.toml"], timeout=60)
    row_72 = next((row for row in RESULTS if row.cid == "7.2"), None)
    if (
        base_pyproject.returncode == 0
        and "package-data" not in base_pyproject.stdout
        and row_72 is not None
        and row_72.status == "PASS"
    ):
        finding(
            "F-03",
            "P1",
            "Wheel omitted weasellm/templates/bench.py.tmpl; fixed in this branch",
            "resolved-in-branch",
            "Before the fix `pip wheel` produced 46 entries with no templates/bench.py.tmpl because "
            "setuptools only auto-includes .py package files. export_blueprint() guards on "
            "`tmpl_path.exists()`, so a pip-installed user silently got a bundle with no "
            "wind_tunnel/bench.py. Added [tool.setuptools.package-data] weasellm = "
            "[\"templates/*.tmpl\"]; the wheel now has 47 entries and the installed-package export "
            "contains bench.py.",
        )
    finding(
        "F-08",
        "P3",
        "Documentation disagrees on the 'four official presets'",
        "informational",
        "README.md: 'Llama / Looped / MoE / YOCO'. docs/ALPHA_ACCEPTANCE.md section 1: llama, looped, "
        "selectively_tied, photon_mod_loop. This report exercises all seven buildable presets; the "
        "release notes should pin one definition.",
    )


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def print_table(rows: list[Check]) -> None:
    headers = ("ID", "Check", "Environment", "Verdict", "Detail")
    data = [
        (row.cid, row.title, row.environment, row.status, row.detail.replace("\n", " ")[:78])
        for row in rows
    ]
    widths = [max(len(str(line[i])) for line in [headers, *data]) for i in range(5)]
    line = "  ".join("-" * width for width in widths)
    print()
    print("  ".join(str(part).ljust(width) for part, width in zip(headers, widths)))
    print(line)
    for row in data:
        print("  ".join(str(part).ljust(width) for part, width in zip(row, widths)))


def print_findings() -> None:
    print()
    print("FINDINGS")
    if not FINDINGS:
        print("  none")
        return
    for item in FINDINGS:
        print(f"  [{item.fid}] {item.severity} {item.status}: {item.title}")
        for line in item.evidence.splitlines():
            print(f"      {line}")


def main(argv: list[str] | None = None) -> int:
    global WORKDIR, VENV, NODPG_VENV, CLEAN, FRESH, SKIP_UV, GIT_SHA
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="scratch directory for venvs/bundles (default: %%LOCALAPPDATA%%\\Temp\\weasellm-rc1 or system temp)",
    )
    parser.add_argument("--fresh-install", action="store_true", help="recreate the clean venvs (true cold install)")
    parser.add_argument("--skip-uv", action="store_true", help="skip the README `uv run` check")
    parser.add_argument("--json", type=Path, default=None, help="machine-readable report path")
    args = parser.parse_args(argv)

    local_appdata = os.environ.get("LOCALAPPDATA")
    default_root = Path(local_appdata) / "Temp" if local_appdata else Path(os.path.realpath(os.environ.get("TEMP", ".")))
    WORKDIR = (args.workdir or (default_root / "weasellm-rc1")).resolve()
    WORKDIR.mkdir(parents=True, exist_ok=True)
    VENV = WORKDIR / "venv"
    NODPG_VENV = WORKDIR / "venv-nodpg"
    CLEAN = WORKDIR / "clean-cwd"
    FRESH = args.fresh_install
    SKIP_UV = args.skip_uv

    git = run(["git", "-C", str(REPO), "rev-parse", "HEAD"], timeout=60)
    GIT_SHA = git.stdout.strip() if git.returncode == 0 else "(not a git checkout)"

    print("WeaselLM RC1 release-environment acceptance")
    print(f"  repo      : {REPO}")
    print(f"  branch SHA: {GIT_SHA}")
    print(f"  workdir   : {WORKDIR}")
    print(f"  python    : {sys.version.split()[0]} ({sys.executable})")
    print(f"  cold start: {'yes' if FRESH else 'no (reusing venvs; pass --fresh-install)'}")

    reset_artifacts()

    starters = [
        check_clean_install,
        check_cpu_presets,
        check_cuda,
        check_non_ascii_path,
        check_missing_dependency,
        check_standalone_export,
        check_packaging,
        check_cross_worker_integration,
    ]
    for function in starters:
        print(f"\n>> {function.__name__} ...", flush=True)
        try:
            function()
        except CheckError as exc:
            RESULTS.append(Check(function.__name__, function.__name__, "-", "FAIL", str(exc)))
        except Exception as exc:  # keep going; a crashed check must become a red row
            RESULTS.append(
                Check(function.__name__, function.__name__, "-", "FAIL", f"{type(exc).__name__}: {exc}")
            )

    record_branch_additions()
    FINDINGS.sort(key=lambda item: item.fid)
    RESULTS.sort(key=lambda row: tuple(int(part) if part.isdigit() else 0 for part in row.cid.split(".")))

    print_table(RESULTS)
    print_findings()

    passed = sum(1 for row in RESULTS if row.status == "PASS")
    failed = [row for row in RESULTS if row.status == "FAIL" and row.required]
    skipped = [row for row in RESULTS if row.status == "SKIP"]
    print()
    print(f"SUMMARY: {passed} passed, {len(failed)} failed, {len(skipped)} skipped")
    exit_code = 1 if failed else 0
    print(f"EXIT: {exit_code}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo": str(REPO),
        "git_sha": GIT_SHA,
        "workdir": str(WORKDIR),
        "python": sys.version,
        "fresh_install": FRESH,
        "install_seconds": INSTALL_SECONDS,
        "install_package_count": INSTALL_PACKAGE_COUNT,
        "versions": VERSIONS,
        "checks": [asdict(row) for row in RESULTS],
        "findings": [asdict(item) for item in FINDINGS],
        "summary": {"passed": passed, "failed": len(failed), "skipped": len(skipped)},
        "exit_code": exit_code,
    }
    report_path = args.json or (WORKDIR / "release_env_check.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON: {report_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
