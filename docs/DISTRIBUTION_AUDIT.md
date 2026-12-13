# Distribution Size Audit — WeaselLM RC1

Scope: **packaging only**. Model math, compiler semantics, the Blueprint schema and the
checkpoint format are untouched; the RC1 tag `v0.4.0-alpha-rc1` remains the code freeze
point for everything except packaging/docs.

All numbers below were measured on this machine (Windows 11, NTFS, `compresslevel=9` zip).

## 1. Where the bytes were

The source tree measured **1,079.5 MB** before this audit. Almost none of it was product.

### Top 20 files by size (before cleanup)

| # | MB | Path | What it is |
|---|---|---|---|
| 1 | 886.87 | `build/rc1_v100_fp16/ckpt-final.pt` | **training checkpoint** from the V100 gate — regenerable |
| 2 | 7.63 | `dist/WeaselLM/_internal/libcrypto-3-x64.dll` | PyInstaller bundle (unused in RC1 distribution) |
| 3 | 7.63 | `dist/ArchLoom/_internal/libcrypto-3-x64.dll` | **stale duplicate** under the old product name |
| 4 | 6.66 | `dist/WeaselLM/_internal/python312.dll` | PyInstaller |
| 5 | 6.66 | `dist/ArchLoom/_internal/python312.dll` | stale duplicate |
| 6 | 5.52 | `.venv/Lib/site-packages/pydantic_core/_pydantic_core.cp312-win_amd64.pyd` | dev venv (third copy of pydantic_core) |
| 7 | 5.52 | `dist/WeaselLM/_internal/pydantic_core/…pyd` | PyInstaller |
| 8 | 5.52 | `dist/ArchLoom/_internal/pydantic_core/…pyd` | stale duplicate |
| 9 | 5.50 | `dist/WeaselLM/WeaselLM.exe` | PyInstaller |
| 10 | 5.50 | `build/WeaselLM/WeaselLM.exe` | PyInstaller work dir |
| 11 | 5.49 | `dist/ArchLoom/ArchLoom.exe` | stale duplicate |
| 12 | 5.49 | `build/ArchLoom/ArchLoom.exe` | stale duplicate |
| 13 | 5.33 | `.git/objects/54/73ebd597…` | git object |
| 14 | 5.33 | `.git/objects/71/d9e028d9…` | git object |
| 15 | 5.15 | `build/WeaselLM/WeaselLM.pkg` | PyInstaller |
| 16 | 5.14 | `build/ArchLoom/ArchLoom.pkg` | stale duplicate |
| 17 | 5.12 | `.git/objects/a2/93d7223e…` | git object |
| 18 | 5.12 | `.git/objects/fc/ec53e545…` | git object |
| 19 | 5.11 | `build/WeaselLM/PYZ-00.pyz` | PyInstaller |
| 20 | 5.10 | `build/ArchLoom/PYZ-00.pyz` | stale duplicate |

### Directory totals (before cleanup)

| Directory | MB | Verdict |
|---|---|---|
| `build/` | 926.2 | PyInstaller work dir **+ the 887 MB checkpoint** |
| `dist/` | 72.3 | two PyInstaller bundles, one under the dead name `ArchLoom` |
| `.git/` | 50.3 | history (kept) |
| `.venv/` | 8.2 | dev venv, duplicate of `.deps` |
| `ui_*` screenshot dirs | ≈ 13 | tour/dogfood PNGs |
| `weasellm/` | 1.6 | **the actual product** |
| `tests/` | 1.6 | tests |

## 2. Component breakdown (runtime bundle that users run)

Measured on the portable install `share\WeaselLM` **before** slimming: **821.2 MB**.

| Category | MB | Notes |
|---|---|---|
| **Python runtime** | 163.0 | `.python/` — embeddable CPython 3.12 |
| **PyTorch (CPU)** | **513.5** | `torch/` alone; the single largest item |
| PyTorch transitive | 65.9 + 15.4 + 8.1 + 4.3 + 3.2 | `sympy`, `networkx`, `pygments`, `mpmath`, `torchgen` — all only needed *with* torch |
| **DearPyGUI** | 6.2 | the editor |
| pydantic stack | 9.4 | `pydantic_core` 5.9 + `pydantic` 3.6 |
| **PyInstaller** | 4.2 | **dev tool shipped by accident** in `.deps` |
| **pytest** | 3.2 | **test tooling shipped by accident** |
| setuptools | 8.0 | build tooling; not needed at runtime |
| **Tokenizers** | 0 | none bundled — the default path is byte-level, `datasets` pulls the corpus |
| **Datasets** | 0 | not installed in the portable bundle; fetched on demand |
| **Software itself** | 0.9 | `weasellm/` |
| Deleted dev leftovers | 9.5 | `uv.lock` (503 KB), `_tmp_*.py` ×6, `archloom/` (old package), `.venv`, `egg-info` |

**CUDA**: not in the shipped bundle at all (CPU wheel). The CUDA venv `.venv-cuda` is a
**developer artifact** of 4,424.6 MB and must never be packaged (it is excluded by
`make_dist.py` and by `.gitignore`).

## 3. Duplicates, caches and junk found

| Item | Size | Action |
|---|---|---|
| `dist/ArchLoom` (dead product name) duplicated `dist/WeaselLM` | 36.2 MB | deleted (regenerable) |
| `build/` PyInstaller work dir duplicating `dist/` | 39 MB + **887 MB checkpoint** | deleted |
| `_tmp_base.py`, `_tmp_bit.py`, `_tmp_mod.py`, `_tmp_mtp.py`, `_tmp_soft.py`, `_tmp_vr.py` in the portable install | 117 KB | deleted |
| `uv.lock` shipped in the portable install | 503 KB | deleted (it belongs to source control) |
| `archloom/` — the pre-rename package — shipped alongside `weasellm/` | 0.6 MB | deleted |
| `.venv/` inside the portable install (duplicate of `.deps`) | 8.2 MB | deleted |
| `weasellm.egg-info/` | small | deleted |
| `.pipcache/`, `.pytest_cache/`, `torchinductor_Zian Xu/` | ≈0 (already trimmed) | deleted |
| PyInstaller + pytest + setuptools inside `.deps` | 15.4 MB | **excluded from packages** by the whitelist in `make_dist.py` |
| Training checkpoints (`*.pt`) in the tree | 886.87 MB | excluded by suffix rule + deleted from the work tree |
| Screenshot dirs `ui_*` | ≈13 MB | excluded from packages; untracked ones deleted |

## 4. Does anything import PyTorch at startup?

**No.** Measured, not assumed:

- A static scan of every `weasellm/**/*.py` import finds exactly three third-party names:
  `dearpygui`, `pydantic`, `torch`.
- The `torch` occurrences in `weasellm/compiler/codegen.py` live **inside the emitted
  `model.py` template string** — they are text that goes into the export, not imports of
  the editor process.
- The only real top-level `import torch` is in
  `weasellm/compiler/checkpoint_migration.py`, which is a **CLI-only** module (imported by
  its tests and by `python -m weasellm.compiler.checkpoint_migration`).
- Executed proof: with a `sys.meta_path` blocker that raises `ModuleNotFoundError` for
  `torch`, the following all succeed and `'torch' in sys.modules` stays **False** —
  `import weasellm.ui.app`, `AppState().load_preset(...)`, full shape/ledger inference,
  and `generate_pytorch(...)` (43,451 bytes of `model.py`) — in **0.13 s**.

Consequences: GUI, static analysis, Blueprint editing and codegen do **not** need PyTorch.
Only the **Wind Tunnel** does, because `bench.py` runs in a subprocess and trains.

## 5. New distribution profiles

`scripts/make_dist.py` builds three packages from a whitelist (never a blacklist), so a new
dev artifact cannot silently ship.

| Profile | Content | Uncompressed | Zip | Startup deps |
|---|---|---|---|---|
| **lite** | Python runtime + DearPyGUI + pydantic + package + docs/examples | **161.5 MB** | **57.7 MB** | no torch |
| **full** | lite + CPU PyTorch stack (torch, sympy, networkx, jinja2, …) | **659.6 MB** | **186.7 MB** | torch present |
| **dev** | source tree only (tests, scripts, docs, examples), no runtime | 1.6 MB | **0.5 MB** | user's own venv |

Verified after extraction of the lite zip:

```
extracted: 161.5 MB   runtime/ deps/ weasellm/ docs/ examples/ …
editor + preset load + ledger + export : 0.64 s
params: 208,978,944   (matches the RC1 number exactly)
torch imported? False
bundle files: architecture.json baseline_spec.json bench.py config.json model.py model_proxy.py
```

Also verified: `pip wheel . --no-deps` → **202.8 KB, 47 entries**, no `ui_*`, no `.png`,
no `.pyc`, and `weasellm/templates/bench.py.tmpl` present (the F-03 regression stays fixed).

## 6. Savings, risk and recommendation

| Action | Saved | Risk | Applied? |
|---|---|---|---|
| Delete `build/` (incl. the 887 MB checkpoint) | **1,019 MB** from the work tree | **none** — gitignored, regenerable by one command | yes |
| Delete the stale `dist/ArchLoom` + `dist/WeaselLM` PyInstaller bundles | 72.3 MB | none — RC1 does not ship PyInstaller | yes |
| Delete `_tmp_*.py`, `uv.lock`, `archloom/`, `.venv/`, `egg-info` from the portable install | 9.5 MB | none | yes |
| Drop PyInstaller/pytest/setuptools from the runtime bundle | 15.4 MB | none — whitelist | yes (in packages) |
| New **lite** package (no torch) | 812 → **161.5 MB** on disk (57.7 MB zip) | **low** — Wind Tunnel unavailable; everything else verified | package built, not yet the default |
| New **full** package (parity) | 812 → 659.6 MB (186.7 MB zip) | none | package built |
| New **dev** package | 0.5 MB | none | package built |
| Strip unused torch submodules (`torch/include`, `torch/lib/*.lib`, `test/`) | est. 120–180 MB from **full** | **medium** — needs per-build validation; breakage mode is a missing DLL at runtime | **not applied (proposal only)** |
| Dynamic torch import in `checkpoint_migration` | 0 MB (startup only) | low, but touches a frozen module | **proposal only** |
| Replace the 163 MB embeddable runtime with the system Python for `dev` users | 163 MB for devs | low for devs only | already the `dev` profile |

**Recommended distribution:**

1. **Primary download: `lite` (57.7 MB zip, 161.5 MB on disk).** It runs the whole
   product except the Wind Tunnel, which is the honest split: a user who only wants to
   design, analyse and export never pays for PyTorch.
2. **Secondary download: `full` (186.7 MB zip)** for anyone who wants the Wind Tunnel
   out of the box. This is also the current `share\WeaselLM` content.
3. **`dev` (0.5 MB)** for people bringing their own virtualenv, plus `pip install -e ".[ui]"`
   / `".[ui,torch]"`.
4. **Fallback**: the complete pre-slim install is preserved at
   `C:\Users\Zian Xu\share\WeaselLM-rc1-full-backup` (821.2 MB) and at tag
   `v0.4.0-alpha-rc1` — nothing in this audit is destructive to the released artifact.

Not done on purpose: the compression ratio is not the objective. `full` stays large because
PyTorch is large; the win is that **most users no longer need to download it**.

## 7. Re-validation after slimming

| Check | Result |
|---|---|
| `pytest -q` on the slim tree | **245 passed, 1 skipped** (unchanged from the RC1 tag) |
| Lite package extracted and executed standalone | editor + preset + ledger + export, `torch` never imported, 0.64 s |
| Wheel build | 202.8 KB, 47 entries, template present, no dev artifacts |
| `scripts/release_env_check.py` re-run on the slim tree | **27 passed, 0 failed, 8 skipped (exit 0)** — the 8 skips are the cross-worker artifact checks whose paths are outside this tree; they were executed earlier with explicit paths and are recorded in `docs/RELEASE_ENV_ACCEPTANCE.md` |
| Rebuilt packages after the doc/packaging changes | lite 5,506 files / 161.5 MB / **57.7 MB zip** · full 20,241 / 659.6 MB / **186.7 MB** · dev 117 / 1.7 MB / **0.5 MB** |
| RC1 tag / backup | untouched (`v0.4.0-alpha-rc1` → `adffbe4`, full backup kept) |

### Packaging fix applied while validating

`uv run weasellm ui` failed on a clean machine because `dearpygui` lived only in the `[ui]`
extra while `uv run` installs base dependencies. Since **the editor is the product**, the
RC1 packaging now declares `dearpygui>=2.0` as a **base** dependency and keeps `[ui]` as a
backwards-compatible no-op alias; PyTorch stays optional (`[torch]`). That check went from
FAIL to PASS (`release_env_check` item 7.6), and it is a pure packaging change — no code,
no math, no schema.

## 8. Proposal only (no code change, needs an owner before RC2)

1. **Trim the `full` package's torch**: delete `torch/include/**`, `torch/lib/*.lib`,
   `torch/test/**`, `torchgen`, and the duplicate `dnnl`/`mkl` payloads that ship unused on
   CPU-only builds. Estimated 120–180 MB. Must be validated by running the Wind Tunnel and
   `bench.py` after the trim, per package build.
2. **Make `checkpoint_migration` import torch lazily** so the module can be imported from a
   torch-free environment (the function bodies already need torch; only the import is eager).
3. **Ship a `torch` auto-detect in the WT panel**: if torch is missing, offer the `full`
   package instead of failing at subprocess launch.
4. **Decide whether `datasets`/`transformers` should be optional extras** for
   `--dataset` fetches (currently not bundled; users hit a download at first run).

None of these is required for RC1; each changes a frozen surface and needs its own
round of acceptance.
