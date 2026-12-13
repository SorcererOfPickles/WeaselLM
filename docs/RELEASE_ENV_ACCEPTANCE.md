# WeaselLM Public Alpha RC1 — Release Environment Acceptance

**Scope:** "will a stranger's machine be able to run this?"
**Branch:** `rc1/release-env` (base `main` @ `3a40542`), code under test = this worktree.
**Machine:** Windows, NVIDIA GeForce RTX 4070 12 GB (sm_89, driver 581.80), Python 3.12.14.
**Harness:** [`scripts/release_env_check.py`](../scripts/release_env_check.py) — re-runnable, prints a PASS/FAIL table, writes JSON, exits non-zero on failure.
**Latest full run:** 34 PASS, 2 FAIL (F-02 missing-dependency message, F-07 README `uv run`), 1 SKIP (UI in the compute-only CUDA venv).
**Date:** 2026-12-12.
**Report status:** **NOT RELEASE-GREEN — 不支持 as-is.** Every execution path passes; the blockers are
missing-dependency UX, a broken README quick-start, and the GUI project-open gap (findings F-02, F-07, F-12).

Status vocabulary used below (fixed): **已验证** / **实验性支持** / **不支持** / **尚未验证**.

---

## 0. Executive matrix

| # | Surface | Environment | Result | 判定 |
|---|---|---|---|---|
| 1 | Clean `pip install -r requirements.txt` + import + CLI | fresh venv, CPU | PASS (64.9 s cold, 37 packages) | **已验证** |
| 2 | Four README presets: static analysis → export → `model.py`/`bench.py --dry-run` | fresh venv, CPU-only torch | PASS (4/4, plus 3 extra presets) | **已验证** |
| 3 | Additional presets (`photon`, `selectively_tied`, `photon_mod_loop`) | fresh venv, CPU-only torch | export + dry-run PASS, but not exposed by `weasellm build` | **实验性支持** |
| 4 | CUDA forward + backward through an exported model | `.venv-cuda`, RTX 4070 | PASS (loss 10.4825, grad_norm 64.735) | **已验证** |
| 5 | Chinese + space path: import, analyse, export, zip, dry-run | CJK path, CPU | PASS | **已验证** |
| 6 | Missing `dearpygui` message | venv without dearpygui | FAIL: raw `ModuleNotFoundError` traceback, no install hint | **不支持** |
| 7 | Standalone bundle outside repo, `PYTHONPATH` cleared, no `weasellm` import | fresh venv, CPU | PASS (3-step train losses 10.5796 / 10.6301 / 10.6210) | **已验证** |
| 8 | Wheel packaging, console script, installed-package export | wheel + fresh venv | PASS (47 entries, template included, `weasellm --help` works) | **已验证** |
| 9 | README's first quick-start: `uv run weasellm ui` | uv-managed fresh env | FAIL: installs default deps only; no dearpygui | **不支持** |
| 10 | E's GUI bundle: SHA256 manifests, forward, bench dry-run, 3-step train | clean venv + copied bundle | PASS (9/9 hashes, 7,608,576 params, 3 steps × 2 models) | **已验证** |
| 11 | D's checkpoints: SHA256 manifests, load `run_a_min.pt`, generate text | clean venv + copied bundle | PASS (4/4 hashes, 75/75 keys, text generated on CPU) | **已验证** |
| 12 | Same integration under Chinese + space path | CJK path, clean venv | PASS (forward + bench + generation) | **已验证** |
| 13 | `.loom` project reload | programmatic `AppState().load_loom` | PASS programmatically; GUI has no File→Open (B1) | **已验证** / GUI **不支持** |
| 14 | Linux / macOS | — | not tested | **尚未验证** |
| 15 | Python 3.10 / 3.11 | — | not tested (only 3.12.14) | **尚未验证** |
| 16 | Interactive GUI tour / GUI file dialogs | — | not exercised here (E owns GUI acceptance) | **尚未验证** |

**Bottom line:** a stranger can install, import, export and train on CPU and CUDA, including from a
Chinese path and from a bundle copied outside the repo. A stranger who runs the default `weasellm`
command without the `[ui]` extra, or the README's `uv run` line, gets a traceback; a user who saves a
project cannot reopen it from the GUI. Fix F-02/F-07/F-12 (or explicitly waive them in the release
notes) before calling Public Alpha.

---

## 1. Environment matrix

| Environment | Python | torch | CUDA | dearpygui | numpy | Verdict | 判定 |
|---|---|---|---|---|---|---|---|
| Fresh venv, `pip install -r requirements.txt` | 3.12.14 | **2.15.0** (`torch.__version__` = `2.15.0+cpu`; `torch.version.cuda=None`) | none | 2.3.1 | 2.5.5 | PASS | **已验证** |
| Host CPU runner (`archloom-src/.deps`, used for pytest) | 3.12.14 | 2.15.0+cpu | none | 2.3.1 | 2.3.5 | PASS (222 tests) | **已验证** |
| CUDA venv (`archloom-src/.venv-cuda`) | 3.12.14 | **2.14.1+cu126** | 12.6, RTX 4070 | not installed | 2.5.5 | PASS (compute) | **已验证** |
| CJK + space project copy | 3.12.14 | 2.15.0+cpu | none | 2.3.1 | 2.5.5 | PASS | **已验证** |
| Minimal venv (pydantic only, no dearpygui) | 3.12.14 | not installed | none | absent | absent | FAIL (traceback) | **不支持** |
| uv-managed fresh env (`uv 0.13.13`) | CPython 3.12.16 | not installed by default | none | absent | absent | FAIL (README quick start) | **不支持** |
| Windows 11 (this machine) | — | — | — | — | — | tested | **已验证** |
| Linux / macOS | — | — | — | — | — | not run | **尚未验证** |
| Python 3.10 / 3.11 | — | — | — | — | — | not run (repo declares `>=3.10`) | **尚未验证** |

Resolved dependency versions (clean venv, `pip list` / `importlib.metadata`):

| Package | Resolved version | Notes |
|---|---|---|
| `torch` | **2.15.0** (CPU wheel; runtime `2.15.0+cpu`, `torch.version.cuda is None`) | PyPI Windows wheel is CPU-only; CUDA users must use the PyTorch index or the CUDA venv |
| `dearpygui` | **2.3.1** | UI extra |
| `numpy` | **2.5.5** | transitive (datasets / torch stack); no direct `import numpy` in `weasellm/` |
| `pydantic` | **2.14.4** | core dependency (`>=2.0`) |
| `datasets` | 5.2.0 | `[torch]` extra; only needed for real-corpus wind tunnel |
| `pytest` | 9.2.0 | dev extra; host `.deps` runner only |

`pip check` in the clean venv: **No broken requirements found.**

---

## 2. Commands run

Workdir defaults to `%LOCALAPPDATA%\Temp\weasellm-rc1` (never inside the repo).

### 2.1 Clean install (cold)

```bat
python -m venv %LOCALAPPDATA%\Temp\weasellm-rc1\venv
venv\Scripts\python -m pip install --disable-pip-version-check -r requirements.txt
```

Measured **64.9 s** cold, **37 packages** resolved (uv cache not used; pip cache warm). The install is
clean of CUDA libraries: `torch.version.cuda is None`, `torch.cuda.is_available() == False`.

### 2.2 Import + CLI

```bat
set PYTHONPATH=<worktree>
cd <clean-cwd>
venv\Scripts\python -c "import weasellm; print(weasellm.__version__, weasellm.__file__)"
venv\Scripts\python -m weasellm.main --help
venv\Scripts\python -m pip check
```

`import weasellm` resolves to the worktree (`...\wt\release-env\weasellm\__init__.py`), version
`0.4.0`; `--help` exits 0 and lists `build` / `ui`.

### 2.3 Preset analysis + export + CPU dry-runs

For each preset, a helper imports the preset, runs `resolve_blueprint(proxy=False)`, `analyze_dag`,
`infer_shapes_and_ledger`, `resolve_weight_bindings`, fails on any `error` diagnostic, then calls
`weasellm.main.export_blueprint`:

```bat
set PYTHONPATH=<worktree>
venv\Scripts\python _preset_tool.py <preset> <out-dir> 0
venv\Scripts\python -E -s <out-dir>\full_model\model.py --dry-run
venv\Scripts\python -E -s <out-dir>\wind_tunnel\bench.py --dry-run
```

`-E -s` is used instead of `-I`: `-I` isolates too aggressively and removes the *script's own
directory* from `sys.path`, which breaks `bench.py`'s sibling import `from model_proxy import ...`.
`-E -s` clears `PYTHONPATH` and user-site while leaving the bundle directory importable — the same
isolation this check needs, without a false failure.

### 2.4 CUDA

```bat
.venv-cuda\Scripts\python -I _cuda_probe.py <bundle>\full_model
```

The probe imports the bundle's `model.py`, moves it to `cuda`, runs a real `(2, 32)` forward and
`loss.backward()`, and reports `next(model.parameters()).device.type`.

### 2.5 Chinese + space path

```bat
xcopy <worktree> "%TEMP%\weasellm-rc1\发布测试\WeaselLM 测试\项目" /E
set PYTHONPATH=%TEMP%\weasellm-rc1\发布测试\WeaselLM 测试\项目
python _preset_tool.py llama "%TEMP%\weasellm-rc1\发布测试\WeaselLM 测试\导出 结果" 1
python -E -s "...\导出 结果\full_model\model.py" --dry-run
python -E -s "...\导出 结果\wind_tunnel\bench.py" --dry-run
```

### 2.6 Missing dependency

```bat
python -m venv %TEMP%\weasellm-rc1\venv-nodpg
venv-nodpg\Scripts\python -m pip install "pydantic>=2.0"     :: intentionally no dearpygui
set PYTHONPATH=<worktree>
venv-nodpg\Scripts\python -m weasellm.main ui
venv-nodpg\Scripts\python -m weasellm.main --help
```

### 2.7 Standalone export

```bat
xcopy <bundle> %TEMP%\weasellm-rc1\standalone\llama-bundle /E
cd ...\standalone\llama-bundle\full_model
set PYTHONPATH=
venv\Scripts\python -E -s model.py --dry-run
venv\Scripts\python -E -s _train3.py          :: 3 × AdamW step, forward+backward
cd ..\wind_tunnel
venv\Scripts\python -E -s bench.py --dry-run
```

### 2.8 Packaging

```bat
venv\Scripts\python -m pip wheel pkgcopy --no-deps -w wheels
venv\Scripts\python -c "import zipfile, glob; print(zipfile.ZipFile(glob.glob('wheels/*.whl')[0]).namelist())"
venv-nodpg\Scripts\python -m pip install --no-deps --force-reinstall wheels\weasellm-0.4.0-py3-none-any.whl
venv-nodpg\Scripts\weasellm.exe --help
venv-nodpg\Scripts\python -I -m weasellm.main build llama --out installed-export\llama
uv run --no-progress python -c "import weasellm.ui.app; print('UV_UI_IMPORT_OK')"
uv run --no-progress --extra ui python -c "import weasellm.ui.app; print('UV_UI_IMPORT_OK')"
```

### 2.9 Cross-worker integration (E bundle + D checkpoints)

```bat
xcopy rc1-artifacts\bundle %TEMP%\weasellm-rc1\integration\bundle-outside /E
xcopy rc1-artifacts\bundle "%TEMP%\weasellm-rc1\发布集成\WeaselLM 集成\包" /E
xcopy rc1-artifacts\checkpoints %TEMP%\weasellm-rc1\integration\checkpoints /E
xcopy rc1-artifacts\checkpoints "%TEMP%\weasellm-rc1\发布集成\WeaselLM 集成\checkpoints" /E
set PYTHONPATH=
python -E -s ...\bundle-outside\full_model\model.py --dry-run
python -E -s _integration_forward.py ...\bundle-outside\full_model
python -E -s ...\bundle-outside\wind_tunnel\bench.py --synthetic --seeds 42 ^
       --max_tokens 96 --batch_size 2 --seq_len 16 --log_jsonl ...\bench3.jsonl
python -E -s _integration_generate.py ...\bundle-outside\full_model ...\checkpoints
```

SHA256: every entry in `bundle\MANIFEST.json` (`files`, 9 entries) and every `sha256` in
`checkpoints\MANIFEST.json` (4 checkpoint entries) is recomputed and compared;
`bundle\MANIFEST.sha256` is recomputed as `sha256(MANIFEST.json)`.

### 2.10 Full test suite

```bat
set PYTHONPATH=<worktree>;C:\...\archloom-src\.deps
python -m pytest -q
```

Result: **222 passed in 23.44 s** (baseline preserved; re-run at the end of this branch).

---

## 3. Results by area

### 3.1 Clean install — **已验证**

- Cold install: **64.9 s**, 37 packages, no build failures.
- `torch` is the CPU build; no CUDA DLLs pulled in by `pip install -r requirements.txt`.
- `import weasellm` from the worktree via `PYTHONPATH` works from an unrelated cwd.
- `python -m weasellm.main --help` works; console script works after installing the wheel.
- `requirements.txt` did not exist on `main`; it was added here (finding F-01, resolved).

### 3.2 CPU-only presets — **已验证**

All seven buildable presets load, pass static analysis with no `error` diagnostics, export, and both
generated entry points run under CPU-only torch:

| Preset | Params | Warnings | `model.py --dry-run` | `bench.py --dry-run` |
|---|---:|---:|---|---|
| `llama` | 208,978,944 | 0 | PASS | PASS |
| `looped` | 43,782,144 | 0 | PASS | PASS |
| `moe` | 1,148,748,800 | 0 | PASS | PASS |
| `yoco` | 208,978,944 | 0 | PASS | PASS |
| `photon` | 432,388,096 | 5 (informational) | PASS | PASS |
| `selectively_tied` | 51,652,608 | 0 | PASS | PASS |
| `photon_mod_loop` | 180,731,904 | 5 (informational) | PASS | PASS |

The PHOTON warnings are the documented sliding-window / inert-parameter diagnostics, not failures.
`moe` (1.15 B params) exports and dry-runs but is large; it is not a typical laptop workload.

**Four "official" presets:** the README names Llama/Looped/MoE/YOCO; `docs/ALPHA_ACCEPTANCE.md`
names llama/looped/selectively_tied/photon_mod_loop. Both quartets are covered; see F-08. The three
presets outside the README quartet are marked **实验性支持** because `weasellm build` does not expose
them (F-04).

### 3.3 CUDA — **已验证**

- Device used: **NVIDIA GeForce RTX 4070**, `device_type == "cuda"`.
- `torch 2.14.1+cu126`, CUDA 12.6.
- Exported llama model, 208,978,944 params: forward + backward OK.
- `loss = 10.4825`, `grad_norm = 64.735`, peak CUDA memory **1905 MB**.
- The CUDA venv is compute-only (`torch`, `pydantic`, `numpy`); it has no `dearpygui`. The UI is
  torch-free by design and needs the `[ui]` extra (F-05, informational).

### 3.4 Non-ASCII path — **已验证**

Project copied to:
`%TEMP%\weasellm-rc1\发布测试\WeaselLM 测试\项目`
and exported to:
`...\发布测试\WeaselLM 测试\导出 结果` (+ `.zip`, 8 entries).

- Import resolves to the CJK copy, not the worktree.
- Static analysis + export: PASS (llama, 208,978,944 params).
- ZIP contains `full_model/model.py` and `wind_tunnel/bench.py`.
- `model.py --dry-run` and `bench.py --dry-run` run from the CJK directory: PASS.
- No P0 path bug was found; there is no Chinese-path failure finding.

### 3.5 Missing dependency — **不支持**

Minimal venv (`pydantic` only) running `python -m weasellm.main ui` exits 1 and prints a raw
traceback. Exact current text:

```text
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "...\weasellm\main.py", line 184, in <module>
    main()
  File "...\weasellm\main.py", line 174, in main
    from weasellm.ui.app import launch_app
  File "...\weasellm\ui\app.py", line 11, in <module>
    import dearpygui.dearpygui as dpg
ModuleNotFoundError: No module named 'dearpygui'
```

No package name in an actionable form, no install command, no hint that `dearpygui` is the `[ui]`
extra. Finding **F-02 (P1)**. The compiler CLI is unaffected: `python -m weasellm.main --help` exits
0 without dearpygui.

### 3.6 Standalone export — **已验证**

- Copy of the exported llama bundle outside the repo.
- `grep` over `model.py`, `train_example.py`, `model_proxy.py`, `bench.py`: **no `import weasellm`**
  (only the docstring "generated by WeaselLM" mentions the name).
- Run with `PYTHONPATH` cleared and `-E -s`; `sys.path` contains the venv and the bundle only
  (probe asserts no `archloom-src` path).
- `model.py --dry-run`: PASS.
- 3 real AdamW steps: losses **10.5796 → 10.6301 → 10.6210**, finite, backward through the whole
  model.
- `bench.py --dry-run`: PASS.
- `bench.py` in the E bundle is verified independently in §3.7.

### 3.7 E bundle + D checkpoint integration — **已验证**

**E's GUI bundle** (`rc1-artifacts\bundle`, produced by a Callback-only GUI sequence on `3a40542`):

- 9 manifest-covered files, Llama-style **7,608,576 params**, `vocab_size 8192`, `d_model 256`, 8 layers, GQA 8/2.
- Integrity: **9/9** listed files match `MANIFEST.json`; `MANIFEST.sha256` =
  `sha256(MANIFEST.json)`; `blueprint_hash 3748b803…8298` as declared.
- One unlisted file: `full_model/__pycache__/model.cpython-312.pyc` (F-13, P3). No mismatch.
- `full_model/model.py --dry-run`: PASS.
- Real forward, clean venv, copy outside repo, `PYTHONPATH` cleared: logits `[2, 16, 8192]`,
  7,608,576 params.
- `wind_tunnel/bench.py --dry-run`: PASS.
- 3-step synthetic training: exactly steps 1, 2, 3 for **Proxy** and **LlamaBaseline**, rc 0.
- Repeated from the Chinese + space copy: forward, bench, generation all PASS.
- Grep: no `weasellm` import in the ASCII or CJK bundle copies.

**D's checkpoints** (`rc1-artifacts\checkpoints`):

- 4/4 checkpoint entries match `MANIFEST.json` by SHA256.
- D's `bundle_model_py_sha256` equals E's `full_model/model.py` SHA256
  (`e98e8263…076c`) — the checkpoints were trained against this bundle.
- `run_a_min.pt` (200-step boundary, 91,380,709 bytes): loads into the **unmodified** bundle model,
  **75/75 keys**, 0 missing, 0 unexpected; model stays on CPU.
- Greedy generation, 16 tokens, byte-level fallback (ids 0..255 UTF-8, the documented
  `bench.py.tmpl` fallback used by D):
  prompt `"WeaselLM"` → **`"WeaselLMom the bother an"`** (finite logits, no crash).
- D's manifest records loss 1.5390 / val CE 1.3632 for the A run; `run_a_min.pt` is the 200-step
  boundary checkpoint, `run_a_resumed.pt` the 300-step final. The generated byte text is plausible
  TinyStories-style output, not random ids.
- Also verified from the Chinese + space path: load + generation PASS.

**B1 — GUI has no File→Open.** Programmatic `AppState().load_loom("model.loom")` works and reproduces
the bundle config (`d_model 256`, `n_layers 8`, `vocab 8192`). The GUI, however, has no open action;
the `.loom` round-trip is API-only. Judgement: **release blocker for the project-editing / "save and
resume" promise; not a blocker for one-shot preset → export.** Record as **F-12 (P1)**; either ship
File→Open before Public Alpha or state that `.loom` is archival-only. This matches E's B1; Worker F
independently confirms the programmatic path works and the GUI gap is real.

### 3.8 Packaging — **已验证**

- Wheel built from a clean copy: `weasellm-0.4.0-py3-none-any.whl`, **47 entries**,
  `weasellm/templates/bench.py.tmpl` **present** (was 46 entries / missing before the fix — F-03).
- Console script `weasellm.exe --help` works from a clean cwd.
- Export from the *installed* package (not the worktree) produces `full_model/model.py` **and**
  `wind_tunnel/bench.py` — package data is installed correctly.
- `README.md`, `LICENSE`, `pyproject.toml`, `requirements.txt`, `install_local.bat`, `launch.bat`,
  `WeaselLM.vbs` present. No `NOTICE` is referenced, so none is missing.
- Version consistency: `pyproject 0.4.0` = `weasellm.__version__ 0.4.0` = wheel `0.4.0`.
- **README quick start fails:** `uv run weasellm ui` installs only `[project].dependencies`
  (`pydantic`), then raises `ModuleNotFoundError: No module named 'dearpygui'`.
  `uv run --extra ui weasellm ui` works (verified). Finding **F-07 (P2)**.

### 3.9 Test suite — **已验证**

`pytest -q` (CPU `.deps` runner): **222 passed, 0 failed, 0 skipped**, 23.44 s. Baseline preserved.

---

## 4. Findings

Severity: **P0** blocks every user; **P1** blocks a documented workflow / default path; **P2** has a
workaround; **P3** hygiene / documentation.

| ID | Severity | Status | Finding | Evidence / impact | Recommendation |
|---|---|---|---|---|---|
| F-01 | P2 | **resolved in branch** | `requirements.txt` absent on `main` | `git cat-file -e 3a40542:requirements.txt` fails; only `pyproject.toml`/`uv.lock` declared deps. Added a mirror of `[project].dependencies` + `[ui]` + `[torch]`. No dependency invented. | Keep the file in sync with `pyproject.toml`; consider generating it. |
| F-02 | **P1** | open | Missing `dearpygui` prints a raw `ModuleNotFoundError` traceback | Default `weasellm` command (no subcommand) and `weasellm ui` both crash with the traceback in §3.5. A core-only `pip install weasellm` user has no hint. | Catch `ImportError` around `weasellm.ui.app` import; print `dearpygui is required for the GUI: pip install -e ".[ui]"` (or `uv pip install dearpygui`), exit 2. |
| F-03 | **P1** | **resolved in branch** | Wheel omitted `weasellm/templates/bench.py.tmpl` | Pre-fix `pip wheel` produced 46 entries, no `.tmpl`; `export_blueprint()` guards with `if tmpl_path.exists()`, so pip-installed users silently got no `wind_tunnel/bench.py`. Added `[tool.setuptools.package-data] weasellm = ["templates/*.tmpl"]`; wheel now 47 entries and installed export contains `bench.py`. | Keep the package-data rule; add a wheel-content test in CI. |
| F-04 | P3 | open | `weasellm build` does not expose `selectively_tied` / `photon_mod_loop` | `weasellm build selectively_tied` treats the name as a file and exits 1 with `FileNotFoundError`; only `llama, looped, moe, photon, yoco` are in the CLI dict. Presets exist in the Python API and the UI. | Add both builders to the CLI dict and validate unknown targets with a friendly error. |
| F-05 | P3 | informational | CUDA venv has no dearpygui | `.venv-cuda` is compute-only; the UI is torch-free by design. | Document that GUI and CUDA training venvs are separate; no action required. |
| F-07 | P2 | open | README's `uv run weasellm ui` quick start fails on a fresh machine | `uv` installs only default deps; `dearpygui` is an extra. `uv run --extra ui weasellm ui` works (verified). | Change the README to `uv run --extra ui --extra torch weasellm ui` (or `uv sync --extra ui --extra torch` first). |
| F-08 | P3 | informational | Docs disagree on the "four official presets" | README: Llama/Looped/MoE/YOCO; `docs/ALPHA_ACCEPTANCE.md`: llama/looped/selectively_tied/photon_mod_loop. All seven pass here. | Pin one definition in the release notes. |
| F-12 | **P1** | open | GUI has no File→Open; `.loom` is write-only through the UI (E's B1) | Manifest usage says "the GUI has no Open action yet, bug B1"; programmatic `AppState().load_loom` works. | Ship File→Open, or document `.loom` as archival-only. **Release blocker for the project workflow.** |
| F-13 | P3 | open | E's bundle ships an unlisted `.pyc` | `full_model/__pycache__/model.cpython-312.pyc` is not in `MANIFEST.json`; machine-specific. | Exclude `__pycache__` when packaging the bundle; regenerate manifests. |

Not findings (verified clean): manifest SHA256 for E and D, CUDA numerics on this model, Chinese path,
standalone import isolation, wheel entry point, version consistency. `run_a_min.pt` loads with
`strict=False` for reporting but reports **0 missing / 0 unexpected**, i.e. it is a strict match.

---

## 5. Changes made in this branch (packaging only)

1. **Added `requirements.txt`** (repo had none; `pyproject.toml`, `uv.lock`, README and the exported
   bundle all implied the dependency set). Content mirrors the declared dependencies — no new
   packages, no version pins beyond the declared floors:
   `pydantic>=2.0`, `dearpygui>=2.0`, `torch>=2.2`, `datasets>=2.18`.
2. **Added `[tool.setuptools.package-data]`** to `pyproject.toml` so wheels include
   `weasellm/templates/bench.py.tmpl`. This is a packaging fix, not a product-code change.

No product bugs were fixed. F-02, F-04, F-07, F-12, F-13 remain open and are listed above.

---

## 6. How to reproduce

```bat
:: cold run (recreates venvs, about 2.5 minutes + downloads)
python scripts\release_env_check.py --fresh-install --json %TEMP%\rc1.json

:: warm re-run (reuses venvs; reports the recorded cold-install time)
python scripts\release_env_check.py
```

The script exits `0` only if every required row passes. It currently exits `1` because of F-02 and
F-07; skipped rows are environment gaps, not failures.

Optional environment variables:
`WEASELLM_CUDA_PYTHON` (defaults to `archloom-src\.venv-cuda\Scripts\python.exe`).

---

## 7. Verdict

| Question | Answer |
|---|---|
| Can a stranger install it on CPU? | **Yes — 已验证** (64.9 s cold install, CPU-only torch, import + CLI work). |
| Can they export and train the result on CPU? | **Yes — 已验证** (all seven presets; standalone bundle; 3-step AdamW). |
| Can they use CUDA? | **Yes on this machine — 已验证** (RTX 4070, torch 2.14.1+cu126). |
| Can they use a Chinese + space path? | **Yes — 已验证** (export + zip + dry-run + integration). |
| Do they get a helpful message when a UI dependency is missing? | **No — 不支持** (F-02, P1). |
| Does the README's first command work? | **No — 不支持** (F-07, P2). |
| Can a user save and reopen a project in the GUI? | **No — 不支持** (F-12 / E's B1, P1; programmatic load works). |
| Is the release ready? | **No — NOT GREEN as-is.** Fix F-02, F-07 and F-12 (or waive them explicitly) before Public Alpha. |
| What remains untested? | **尚未验证:** Linux/macOS, Python 3.10/3.11, interactive GUI tour/file dialogs. |
