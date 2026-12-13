# Distribution Acceptance — RC1 packages

The 10-item distribution checklist, executed against the **actual zips** built by
`scripts/make_dist.py`. Core code stays frozen at `v0.4.0-alpha-rc1`
(`adffbe4`); this round only touched packaging, the Lite UI fallback and docs.

| | Package | Uncompressed | Zip | SHA-256 (first 16) |
|---|---|---|---|---|
| **Lite** | `WeaselLM-lite-20261212.zip` | 161.5 MB | **57.7 MB** | `15a9c36a5697ba68` |
| **Full** | `WeaselLM-full-20261212.zip` | 659.6 MB | **186.7 MB** | `85c50e69d9673b0b` |
| **Dev** | `WeaselLM-dev-20261212.zip` | 1.7 MB | **0.5 MB** | `2515644617ef0fd2` |

Full list in `SHA256SUMS.txt` next to the packages.

## Checklist

| # | Item | Verdict | Evidence |
|---|---|---|---|
| 1 | Lite starts with **no system Python and no PyTorch** | **PASS** | Extracted the lite zip, ran its **own** `runtime\python.exe` with `PATH` limited to that folder: `build_ui(AppState())` succeeded, printed `UI_OK` + `NO_TORCH` (`'torch' in sys.modules` is `False`) |
| 2 | Lite loads all **seven** presets | **PASS** | Same interpreter: `llama, looped, moe, yoco, photon, selectively_tied, photon_mod_loop` all load (`PRESETS_OK 7`) |
| 3 | Lite supports L0–L3 edit / save / reload / export | **PASS** | Materialized `llama_block.attn` → `save_loom` → new `AppState.load_loom` → `export_blueprint`; bundle contains `full_model/model.py` |
| 4 | Lite Wind Tunnel click gives a **clear message, no crash** | **PASS** | `start_wind_tunnel_subprocess` returns early; log starts with “风洞不可用：当前安装没有 PyTorch（Lite 发行版）”; **no export directory is created** |
| 5 | Lite export **byte-identical** to Full for the same preset | **PASS** | `photon_mod_loop` exported by both packages → `sha256(model.py)` `0bf8d83783a67af4…` in both |
| 6 | Full runs a **real-corpus** Wind Tunnel with its bundled CPU PyTorch | **PASS** | `bench.py --dataset_file tinystories_2mb.txt --max_tokens 4000` → finished a run: `LlamaBaseline | 8,832,768 | … 4898.97 …` |
| 7 | Developer package installs per Quick Start | **PASS** (offline, stricter) | Fresh venv + `pip install --no-build-isolation -e <unpacked dev zip>` from local artifacts → `Successfully installed weasellm-0.4.0`, `weasellm.exe` console script created, `import weasellm` → `0.4.0` |
| 8 | Third-party licences and notices included | **PASS** | Every runtime package carries `LICENSE` + `THIRD_PARTY_NOTICES.md` (generated from each distribution’s own metadata: dearpygui MIT, pydantic MIT, torch BSD-3, sympy BSD, networkx BSD, …) plus `THIRD_PARTY_LICENSES/` for distributions that ship a licence file |
| 9 | SHA-256 for all three packages | **PASS** | `SHA256SUMS.txt` + `packages.json` generated from the built bytes |
| 10 | Deleted checkpoint and lock file are recoverable or not needed | **PASS** | See below |

## Item 10 in detail

**Deleted checkpoint** `build/rc1_v100_fp16/ckpt-final.pt` (886.9 MB):
- It was an *output* of my own V100 acceptance run, not a source artifact — gitignored,
  reproducible with two commands that ship in the repo:
  `python scripts/fetch_corpus.py --insecure` then
  `python scripts/train_accept.py --preset photon --d-model 768 --n-heads 12 --n-kv-heads 4 --vocab-size 512 --layer-ratio 0.25 --steps 20 --dtype fp16 --device cuda:1`.
- The equivalent trained weights from the acceptance run are **preserved outside the repo**
  at `archloom-src\rc1-artifacts\checkpoints\` (`run_a_min.pt`, `run_a_resumed.pt`,
  `run_b_probe.pt`, `run_b_mod.pt`, plus `MANIFEST.json` with their SHA-256s).
- The complete pre-slim install is kept at `share\WeaselLM-rc1-full-backup` (821.2 MB).

**`uv.lock`**: still tracked in the repo and still present in the synced portable install;
it was only removed from an intermediate copy of the share folder and then restored by the
sync. Nothing to recover.

## Lite UI behaviour when PyTorch is absent

The requirement was: **do not hide the Wind Tunnel panel** — show that the compute backend is
missing. Implemented in `weasellm/runtime_caps.py` + `weasellm/ui/app.py`:

```
COMPUTE BACKEND NOT DETECTED            ← panel stays, no chart
当前为 Lite 发行版本。架构设计、静态分析及代码导出不受影响；风洞实验需要 PyTorch。

ARCHITECTURE CAD          READY
STATIC ANALYSIS           READY
CODE GENERATOR            READY
PYTORCH RUNTIME           NOT INSTALLED
WIND TUNNEL               UNAVAILABLE

使用 Full 发行版以启用内置风洞实验。
```

Verified programmatically: `wt_offline_group` exists, the plot widget still exists,
`btn_wind_tunnel` is `enabled=False` and carries a tooltip, and both the button path and
`state.start_wind_tunnel_subprocess` refuse with the same message.
`runtime_caps` probes via `importlib.util.find_spec` + distribution metadata, so **building
the UI still never imports torch** (`tests/test_ui_smoke.py::test_ui_builds_without_torch`
stays green).

**Deferred to the next version (explicitly not implemented now):** letting Lite point at an
external Python/PyTorch interpreter, in the way DCC tools choose an external renderer.

## Edition matrix (official)

| Capability | Lite | Full | Developer |
|---|---|---|---|
| Download | 57.7 MB | 186.7 MB | 0.5 MB |
| L0–L3 node editing | ✔ | ✔ | ✔ |
| Official presets | ✔ | ✔ | ✔ |
| Static resource analysis | ✔ | ✔ | ✔ |
| Project save / load | ✔ | ✔ | ✔ |
| PyTorch code export | ✔ | ✔ | ✔ |
| Built-in Wind Tunnel | — | ✔ | bring your own |
| Bundled Python | ✔ | ✔ | — |
| Bundled PyTorch | — | CPU | — |
| Bundled CUDA | — | **no** | — |
| GPU training | external | external | external |

> **Publishing note (important):** Full bundles **CPU PyTorch only**. The download page must
> not imply that Full can drive an NVIDIA GPU out of the box. GPU training means exporting a
> bundle and running it in your own CUDA environment (the RC1 GPU acceptance used
> `torch 2.14.1+cu126` in a separate venv).

Recommended: **Lite is the default download**, Full is the "everything included" build,
Developer is for researchers who already have a training environment.

## Re-validation after this round

| Check | Result |
|---|---|
| `pytest -q` | **245 passed, 1 skipped** |
| `scripts/release_env_check.py` | **27 passed, 0 failed, 8 skipped** (exit 0; skips are cross-worker artifact paths outside this tree) |
| Lite / Full / Dev built and SHA-256 recorded | ✔ |
| `THIRD_PARTY_NOTICES.md` in Lite + Full | ✔ |
| Core code changed | none (packaging + Lite UI fallback + docs only) |
