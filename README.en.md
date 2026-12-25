# WeaselLM

[中文](README.md) | [English](README.en.md)

**Native desktop LLM architecture CAD + zero-runtime PyTorch compiler.**

Build the model as a real computation graph on a canvas, drill from the model all the way down
to tensor operators, watch parameter counts / FLOPs / KV cost update live, then export **plain
PyTorch** — so it can be trained on another machine without WeaselLM installed.

> Named after the stoat (白鼬), because it is cute.

Status: **Public Alpha RC2** (pre-release; tag `v0.4.1-alpha-rc2`, with further fixes on `main`
after the tag). What is verified, what is experimental, what is unsupported and what has not
been tested yet is written plainly in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

> **The UI's English translation is not finished yet.** After switching the interface to
> English, some panels, node port labels and the project window still show Chinese; the
> English screenshots (`docs/screenshots/en/`) show that honestly. This README's English
> version is a full translation, but the in-app English strings are not claimed to be complete.

---

## A quick look

<p align="center">
  <img src="docs/screenshots/en/07_auto_layout_photon.png" alt="PHOTON MoD (selective FFN sharing) after the semantic U-shaped auto layout: encoder / bottleneck / decoder / head lanes" width="100%">
</p>
<p align="center"><sub><b>PHOTON MoD (selective FFN sharing)</b> (semantic layout via <code>G</code>) — encoder / bottleneck / decoder / head lanes, mirrored Chunk/Unchunk, skips routed outside, Adds hugging their merges</sub></p>

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/en/01_l0_overview.png" alt="L0 overview: Llama preset" width="100%"><br><b>L0 overview</b> — the Llama preset, a standard 16-layer stack, with tensor-shape capsules on edges</td>
    <td width="50%"><img src="docs/screenshots/en/02_block_editor.png" alt="L1 block editor: RMSNorm → Attention → Add → FFN → Add" width="100%"><br><b>L1 block editor</b> — node canvas and the live resource ledger on the right</td>
  </tr>
</table>

## What it can do

- **Four-level Houdini-style drill-down**
  - **L0 macro graph** — the editable model DAG: Chunk/Unchunk trapezoids, MoD diamonds,
    dashed `Repeat` containers and cross-layer skip arcs; edges carry `[B,S,D]` tensor-shape
    capsules. The four official presets are llama / looped / selectively_tied /
    photon_mod_loop (plus the moe, yoco and photon reference architectures)
  - **L1 block interior** — `RMSNorm → Attention → Add → FFN → Add`, with weight sharing
    visible group by group
  - **L2 module interior** — GQA, RoPE, QK-Norm, value residual, logit soft-cap, SwiGLU ratio
  - **L3 operator graph** — Q/K/V/O projections, `SDPA_Core` (softmax or linear attention)
    and a `TensorWrangle` that takes formulas directly. Browsing L3 is a read-only derived
    view; converting a module into an editable subgraph is a **deliberate action**, and the
    conversion is numerically equivalent (bit-identical on GPU)
- **Node editing and layout** — create a node at the cursor, copy / paste / paste-with-shared-
  weights / duplicate, multi-select, insert into a wire; one undo/redo history covers canvas
  edits at L0–L3 (a derived L3 preview keeps its own history). Semantic zoom shows a summary
  at different zoom levels; Auto Layout offers Horizontal (`L`), Vertical (`Shift+L`),
  Semantic U-shape (`G`) and Compact modes. Semantic mode recognises matched Chunk/Unchunk
  pairs and packs PHOTON-like graphs into four lanes: encoder / bottleneck / decoder / head
  (see [docs/AUTO_LAYOUT_V2.md](docs/AUTO_LAYOUT_V2.md))
- **Shared file browser** — Open / Save / Export all use the built-in DearPyGui file browser
  instead of a native file dialog (see [docs/GUI_DOGFOOD.md](docs/GUI_DOGFOOD.md))
- **Lightweight project** — one project folder can hold several models: a `project.json`
  index, `models/*.loom`, per-model flat exports `exports/<stem>.py` + `<stem>.json` with one
  shared `exports/train.py`, and run records in `runs/<model_id>/<run_id>/`. A model has a
  stable `model_id`, renaming keeps its run history, duplicating creates a new id, and a
  standalone `.loom` still works. The bundle needed by the Wind Tunnel and explicit verify
  is cached only under `.weasellm/export_bundle/`
- **Zero-runtime export** — `model.py` / `config.json` / `train_example.py` / `bench.py`, and
  the project's `<stem>.py` + `<stem>.json` + `train.py`, contain no `import weasellm`;
  `train.py` depends only on PyTorch and the standard library
- **Live resource ledger** — parameters (deduplicated by shared weights), FLOPs and KV cache;
  anything that cannot be computed exactly is labelled `≈ estimated` / `Unknown` with its
  basis, never presented as 0
- **Wind Tunnel** — a small-model proxy against an analytically matched Llama baseline.
  Results record device / dtype explicitly, `autocast` counts as on only when it actually
  happened, and only FP16 uses a GradScaler; non-finite losses / gradients are detected;
  baselines can match equal body params, equal total params or equal FLOPs (a FLOPs residual
  above 5% is refused); it reports proxy fidelity, per-layer measured MoD activation rates and
  their FLOPs effect; non-causal structures are refused by default and only run as an explicit
  experiment whose PPL is withheld
- **Linear attention** — `Attention.mechanism='linear'`: a causal prefix scan with feature map
  `elu(x)+1`, a chunked scan, fp32 accumulation, GQA and fp32/bf16/fp16 inputs; exported
  models and the Wind-Tunnel proxy use the byte-identical kernel. Combinations it cannot
  express under linear attention (non-causal masks, cross-attention, softcap, ...) are
  refused with a reason (see [docs/LINEAR_ATTENTION.md](docs/LINEAR_ATTENTION.md))
- **Capability registry, no silent degradation** — every operator parameter value has a
  status: `SUPPORTED` / `EXPERIMENTAL` / `NOT_IMPLEMENTED` / `UNEXPOSED` / `INEFFECTIVE`.
  Unsupported values are refused or hidden by the compiler, the exported model's `__init__`
  and the GUI; the audited table is in [docs/PARAMETER_AUDIT.md](docs/PARAMETER_AUDIT.md)
- **Checkpoints and RoPE bases** — after explicit L3 materialization parameter paths change
  (`attn.lam_v → attn.sdpa.lam_v`); WeaselLM migrates old weights with `strict=True` and
  never silently drops parameters. Optimizer-state migration is explicitly unsupported
  (`migrate_training_checkpoint()` raises). Custom RoPE bases live in the module state and in
  `config.json`'s `rope_bases`, round-trip through checkpoints, and a default checkpoint does
  not let a base leak from a previous run
- **Loop / MoD / MoE semantics** — physical depth vs execution passes, unique parameters vs
  execution FLOPs are reported separately; MoD defaults to the causal `causal_threshold`
  (per-token gating), while `legacy` full-sequence top-k, which leaks future tokens, is
  refused on training paths; MoE `top_k=1` uses the raw gate probability, so the router gets
  a real gradient. Normative reference:
  [docs/LOOP_AND_MOD_SEMANTICS.md](docs/LOOP_AND_MOD_SEMANTICS.md)

## Screenshots

These are real DearPyGui windows captured at `WEASELLM_VIEWPORT=1680x1000` (the PNGs are the
1664×961 client area). This page uses the English UI; the Chinese screenshots are in
[`docs/screenshots/zh/`](docs/screenshots/zh/) and are used by [README.md](README.md). Captions
for both sets are listed in [`docs/screenshots/README.md`](docs/screenshots/README.md); both
sets are captured by [`scripts/capture_readme_screenshots.py`](scripts/capture_readme_screenshots.py)
through the real viewport and UI callbacks.

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/en/03_attention_l3.png" alt="L3 attention operator graph (read-only derived view)"><br><b>L3 operator graph</b> — a read-only derived view of Attention; “Convert to editable subgraph” is a deliberate action</td>
    <td width="50%"><img src="docs/screenshots/en/04_wind_tunnel.png" alt="Wind Tunnel panel: a completed synthetic run"><br><b>Wind Tunnel</b> — a completed synthetic run (CPU / fp32) showing status, PPL, FLOPs and the baseline comparison</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/en/05_project_manager.png" alt="Project manager: multiple models"><br><b>Project manager</b> — four models in one project, with parameters and export status</td>
    <td width="50%"><img src="docs/screenshots/en/06_file_browser.png" alt="Open Project in the built-in file browser"><br><b>Built-in file browser</b> — Open Project shows the <code>.loom</code> files under <code>models/</code></td>
  </tr>
</table>

## Install

The only fully verified environment is **Windows 11 + Python 3.12** (the package declares
`requires-python >=3.10`; Linux / macOS / Python 3.10 / 3.11 have not been verified — see
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)).

```bash
# Editor + compiler (DearPyGui and pydantic are base dependencies)
pip install -e .

# Add PyTorch when you need the Wind Tunnel
pip install -e ".[torch]"
```

With `uv`:

```bash
uv run weasellm ui
uv run --extra torch weasellm ui
```

> The older `pip install -e ".[ui]"` / `uv run --extra ui weasellm ui` still works: `ui` is
> now an empty compatibility extra because DearPyGui is a base dependency.
> With a downloaded package, extract it and run `launch.bat` (or `install_local.bat` to
> create a desktop shortcut).

## Which package to download

Values measured from the current build (the 2026-12-15 `scripts/make_dist.py` artifacts);
sizes shift slightly after a rebuild.

| Package | Zip | Extracted | Content and capabilities |
|---|---|---|---|
| **lite** (default recommendation) | **60.2 MB** | 173.8 MB | Bundled Python runtime + DearPyGui + pydantic + package source; edit / static analysis / save-load / export / CLI. **No PyTorch and no Wind Tunnel** |
| **full** | **189.1 MB** | 696.1 MB | lite + the CPU PyTorch stack (torch, sympy, networkx, jinja2, ...), including the Wind Tunnel. **No CUDA** |
| **dev** | **3.1 MB** | 7.0 MB | Source tree only (`weasellm/`, `tests/`, `scripts/`, `docs/`, `examples/`); bring your own virtualenv |

> **full does not include CUDA.** To train on an NVIDIA GPU, export a bundle and run it in your
> own CUDA environment; the download page must not claim “download full to train on a GPU”.

In Lite, the `[03] Wind Tunnel` panel does not disappear: it shows
`COMPUTE BACKEND NOT DETECTED` and the per-item capability status, and points at full. The
item-by-item acceptance record is [docs/DISTRIBUTION_ACCEPTANCE.md](docs/DISTRIBUTION_ACCEPTANCE.md),
and size composition and trade-offs are in [docs/DISTRIBUTION_AUDIT.md](docs/DISTRIBUTION_AUDIT.md).
Build the packages yourself with
`python scripts/make_dist.py --profile lite --out dist_pkgs` (`--profile lite|full|dev`;
hashes go to `SHA256SUMS.txt`).

## Quick start

```bash
weasellm ui                                # open the studio
weasellm build llama --out my_export       # headless export (standalone bundle layout)
python my_export/full_model/model.py --dry-run
```

For a 5-minute walkthrough that builds a minimal Transformer from a blank project in the GUI,
see [QUICKSTART.md](QUICKSTART.md) (the UI steps still apply, but it was written for RC1; its
export-directory example shows the old bundle layout. In a project, exports are
`exports/<stem>.py` + `<stem>.json` + `train.py`). Ready-made projects are in
[`examples/`](examples/).

A (multi-model) project folder:

```
<project>/
  project.json                  # lightweight index: stable model_id, relative paths
  models/*.loom                 # one editable blueprint per model
  exports/<stem>.py             # model source (named after the model)
  exports/<stem>.json           # config (paired by file name)
  exports/train.py              # shared training / SFT / generation entry for all models
  runs/<model_id>/<run_id>/     # architecture.json + run.json + checkpoint
  .weasellm/export_bundle/      # bundle cache for the Wind Tunnel / explicit verify (on demand)
```

## Presets

Parameter counts are for the full model, unique parameters (shared weights counted once),
verified from the static ledger; all seven presets can be exported with
`weasellm build <preset> --out <dir>`. The GUI preset menu lists llama / looped / moe / yoco /
selectively_tied / photon_mod_loop; `photon` is available through the CLI
(`weasellm build photon`) or by opening a `.loom` that contains that architecture.

| Preset | Idea | Parameters |
|---|---|---|
| `llama` | Llama-style baseline (GQA / RoPE / SwiGLU) | 208,978,944 (209.0 M) |
| `looped` | Pure Loop controller (1 input `x`, 2 outputs `out`/`state`) wired around a 16-layer Repeat body: `embed -> Repeat(16 independent layers) -> Loop(times=2) -> final_norm` with `Loop.state -> Repeat.x` feedback; Repeat layers are independent (no body weight_binding); Loop-owned `share_attention`/`share_ffn`/`share_norm` default ON reuse the same parameters across the 2 passes; 16-layer body FLOPs 2×, total 1.76× Llama | 208,978,944 (209.0 M) |
| `selectively_tied` | FFN shared, Attention unique per pass (not a loop) | 51,652,608 (51.7 M) |
| `photon` | Two-level chunk compression + local decoder | 432,388,096 (432.4 M) |
| `photon_mod_loop` | PHOTON + FFN-only MoD + selective FFN weight sharing (not a loop) | 180,731,904 (180.7 M) |
| `moe` | 8×2-expert reference architecture | 1,148,748,800 (1,148.7 M) |
| `yoco` | Cross-layer KV-sharing reference architecture | 208,978,944 (209.0 M) |

## Verification and evidence

| Verification | Result | Evidence |
|---|---|---|
| Test suite | `pytest -q` → **966 passed, 2 skipped** | This repository's `main`; see [TESTING.md](TESTING.md) |
| GUI dogfood | `python scripts/gui_dogfood.py` → **exit 0 (8/8 workflows)** | [docs/GUI_DOGFOOD.md](docs/GUI_DOGFOOD.md) |
| RC2: five architectures hand-built from blank projects | **209/209** checks across the five projects: save/rebuild/reload, full+proxy export, independent-environment forward/backward, real-corpus training and checkpoint resume, node-id rename invariance, rejection of illegal architectures | [docs/RC2_ACCEPTANCE.md](docs/RC2_ACCEPTANCE.md) |
| Exported-model GPU validation | 9 exported models × RTX 4070 / V100: **45/45** device×precision matrix combinations PASS (RTX 4070: FP32/FP16/BF16; V100: FP32/FP16, BF16 explicitly refused). Each combination had 20/20 effective updates, 0 skipped, 0 non-finite gradients. Additional linear-attention overflow-input and resume checks all PASS | [docs/GPU_EXPORT_VALIDATION.md](docs/GPU_EXPORT_VALIDATION.md) |
| Shared `train.py` entry | `Photon loop ffn mod.py` passed on both cards; the two configs also checked through `train.py` (`Photon loop.py`, `loop.py`) were rejected by the config compatibility gate (not a model or GPU failure; see the doc) | [docs/GPU_EXPORT_VALIDATION.md](docs/GPU_EXPORT_VALIDATION.md) |
| Minimal training pipeline | Export → pretrain (saving a checkpoint) → SFT on the same checkpoint (prompt/padding masking; only assistant completions are supervised) → greedy generation in a new process with the same tokenizer; reproducible on CPU | [docs/MINIMAL_TRAINING_PIPELINE.md](docs/MINIMAL_TRAINING_PIPELINE.md) |
| Linear attention | Outputs and gradients against an independent naive reference: CPU/GPU fp32 ≤1e-5; future-token perturbation diff **0.0**; no `S×S` allocation; RTX 4070 / V100 fp32/bf16/fp16 all pass | [docs/LINEAR_ATTENTION.md](docs/LINEAR_ATTENTION.md) |
| L3 materialization equivalence | 18 GPU cases `max|Δlogits| = 0.0`; browsing leaves the blueprint unchanged | [docs/GPU_SEMANTIC_VERIFY.md](docs/GPU_SEMANTIC_VERIFY.md) |
| Auto layout | After the semantic U-shaped layout, PHOTON crossings drop 2 → 0 with 0 overlaps; repeated layouts are deterministic | [docs/AUTO_LAYOUT_V2.md](docs/AUTO_LAYOUT_V2.md) |
| Capability audit | 136 rows across 25 node types; statuses agree across compiler, exported runtime and GUI | [docs/PARAMETER_AUDIT.md](docs/PARAMETER_AUDIT.md) |

**What has not been verified is written down too.** The complete list is in
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md): Linux / macOS, Python 3.10/3.11, real mouse-keyboard
RC2 acceptance, linear attention on sm_75/80/90, MPS, fp8 and sequences longer than 4096, real
PHOTON quality, and more. Historical GPU numerical-equivalence and training acceptance records
are in [docs/TRAINING_ACCEPTANCE.md](docs/TRAINING_ACCEPTANCE.md) and
[docs/CLOSURE_ACCEPTANCE.md](docs/CLOSURE_ACCEPTANCE.md).

## Repository layout

```
weasellm/
  schema.py            # Blueprint / Node / Edge / Subgraph (pydantic)
  project.py           # lightweight multi-model project, flat exports, run records
  registry/            # nodes.py node definitions; capabilities.py capability registry
  compiler/            # resolve → dag → shape_infer → weight_binding → codegen;
                       # proxy_scale, checkpoint_migration
  ui/                  # DearPyGui studio (Amber Laboratory theme)
  presets/             # reference architectures
  templates/           # project_train.py / bench.py export templates
tests/                 # CPU tests; currently 966 passed, 2 skipped
scripts/               # acceptance drivers (GPU, GUI dogfood, layout, minimal pipeline, README screenshots)
docs/                  # acceptance records, audits and semantics references
  screenshots/zh/      # Chinese screenshots used by README.md
  screenshots/en/      # English screenshots used by README.en.md
examples/              # ready-made .loom projects and a minimal training example
```

## Tests

```bash
pytest -q                                              # full CPU test suite
python scripts/gui_dogfood.py --out build/gui_dogfood_gate   # GUI workflow acceptance (needs a display)
python scripts/gpu_semantic_verify.py                  # GPU materialization-equivalence gate (needs CUDA torch)
python scripts/gpu_export_validation.py                # exported-model GPU × precision matrix (needs CUDA torch)
python scripts/capture_readme_screenshots.py --lang zh # recapture README screenshots (Chinese)
python scripts/capture_readme_screenshots.py --lang en # (English)
```

The regression policy is in [TESTING.md](TESTING.md) (no merge with failing tests; never weaken
assertions). CI on GitHub runs `pytest -q` on every push/PR to `main`.

## Documentation

- [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) — verified / experimental / unsupported / unverified
- [QUICKSTART.md](QUICKSTART.md) — illustrated 5-minute walkthrough from a blank project
- [SPEC.md](SPEC.md) — architecture and semantics specification
- [docs/RC2_ACCEPTANCE.md](docs/RC2_ACCEPTANCE.md) — RC2 five hand-built projects acceptance
- [docs/PARAMETER_AUDIT.md](docs/PARAMETER_AUDIT.md) — parameter capability audit (generated)
- [docs/LINEAR_ATTENTION.md](docs/LINEAR_ATTENTION.md) — causal linear attention
- [docs/AUTO_LAYOUT_V2.md](docs/AUTO_LAYOUT_V2.md) — auto layout and semantic lanes
- [docs/GPU_EXPORT_VALIDATION.md](docs/GPU_EXPORT_VALIDATION.md) — GPU validation of nine exported models
- [docs/MINIMAL_TRAINING_PIPELINE.md](docs/MINIMAL_TRAINING_PIPELINE.md) — export → pretrain → SFT → generate
- [docs/LOOP_AND_MOD_SEMANTICS.md](docs/LOOP_AND_MOD_SEMANTICS.md) — loop depth, MoD causality and MoE gating semantics
- [docs/GUI_DOGFOOD.md](docs/GUI_DOGFOOD.md), [docs/RELEASE_ENV_ACCEPTANCE.md](docs/RELEASE_ENV_ACCEPTANCE.md),
  [docs/TRAINING_ACCEPTANCE.md](docs/TRAINING_ACCEPTANCE.md), [docs/DISTRIBUTION_ACCEPTANCE.md](docs/DISTRIBUTION_ACCEPTANCE.md)
- [RELEASE_NOTES.md](RELEASE_NOTES.md), [docs/screenshots/README.md](docs/screenshots/README.md)

## License

This repository uses the **MIT + No Capture License (MITNC-1.1)**: MIT-style permissive terms for everyone who is not an Excluded Party (use, copy, modify, merge, publish, distribute, sublicense, and/or sell), with rights reserved only against AI labs that train foundation models on publicly available works and then impose Asymmetric Research Restrictions or Asymmetric VIP Gating — with explicit safe harbors and a 30-day public cure. Full terms are in [LICENSE](LICENSE).

**Your AI tools still work**: a non-Excluded user may send the Work to any third-party AI service for their own purposes; the service may only perform ephemeral session-scoped inference, transient prompt caching, and legally required security/abuse logging, and may not retain, train on, evaluate, or distill the Work beyond that (LICENSE §2(d)). If a consumer service retains inputs or trains on them by default, use a zero-retention or training-opt-out mode.

Note: it is **not OSI Open Source / FSF Free Software** (the Open Source Definition forbids discriminating against specific persons or groups); it is *source-available*. The custom SPDX identifier is `LicenseRef-MITNC-1.1`, and GitHub reports it as Other. This repository upgraded from MITNC-1.0 to 1.1 on 2026-12-24; copies previously released under 1.0 remain under 1.0 (the 1.0 text is frozen; upgrading requires the copyright holder's or all contributors' consent). It covers the repository's own code and content only; third-party dependencies under `THIRD_PARTY_LICENSES/` keep their own licenses.
