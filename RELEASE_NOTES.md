# WeaselLM — Public Alpha RC1 Release Notes

RC1 is the first release intended for people who are not the author. The promise is narrow and
concrete: **what you see in the graph is what gets compiled**, and the exported bundle runs without
WeaselLM installed.

## Headline

**"所见即所编译"** — browsing the graph can no longer change the model.

Before RC1, entering L3 fabricated a generic attention template, wrote it into the blueprint, and
that template then replaced the real module in the exported code. Browsing a PHOTON local decoder
silently turned its 64-token sliding window into full causal attention, and because L3 graphs were
keyed by bare node ids, one entry replaced all 34 attention modules in the project.

RC1 removes that class of bug entirely.

## What changed

### Semantic integrity

- `derive_l3_preview()` builds a read-only preview that inherits the real module's `mask_type`,
  `window_size`, RoPE, GQA widths, `qk_norm`, `attn_softcap`, `value_residual` — and never writes
  into the blueprint.
- `materialize_l3_graph()` is the only writer, and it is a deliberate user action
  (`转换为可编辑子图`). Derived views say so in the toolbar.
- L3 identity is scoped (`llama_block.attn`). Legacy bare keys keep working only while unambiguous,
  and ambiguous ones produce a visible warning with a rename hint.
- `SDPA_Core` now honours every inherited parameter, so a materialized module is **bit-identical**
  to the native one (18 GPU cases, `max|Δlogits| = 0.0`).

### Resource accounting

- `TensorWrangle` parameters are counted (`ast`-parsed from `init_code`).
- `SDPA_Core` has full registry handlers; previously it counted as **zero**.
- Unknown measurements are labelled `≈ estimated` / `Unknown` instead of `0`.
- The static ledger now equals the real deduplicated parameter count on every preset.

### Workflow

- **File → Open** exists (`.loom`, `Ctrl+O`); previously a saved project could never be reopened
  from the GUI.
- L0 has a real graph editor (`编图模式`) plus a read-only overview, and the overview auto-fits.
- Checkpoint migration for materialized modules (`attn.lam_v → attn.sdpa.lam_v`) with `strict=True`
  and an explicit refusal to migrate optimizer state.
- Wind Tunnel and the ledger report target vs measured MoD activation rate.
- All seven presets are reachable from the CLI.

### Numerical stability

- PHOTON under fp16 autocast no longer produces NaN gradients: `Unchunk` normalises only real rows,
  and the generated `RMSNorm` clamps the singular `1/rms` gain **for fp16 only**, leaving fp32/bf16
  bit-identical.

## Verified in this release

| Evidence | Result |
|---|---|
| CPU test suite | see `docs/RELEASE_ACCEPTANCE.md` for the final count on the RC1 tag |
| GPU equivalence (4070 + V100) | 4/4 checks, 18 forward cases all `0.0` |
| Real training | 7.6 M bundle: 8.98 → 1.54 (val CE 1.36); 77.5 M PHOTON: 6.49 → 2.64 |
| Checkpoint resume | boundary loss bit-identical (`|Δ| = 0`) |
| GUI dogfood | 8/8 workflows through real widget callbacks |
| Release environment | clean venv, CPU-only, CUDA, Chinese+space path, standalone bundle |

## Packaging (added during the distribution audit)

- Three official packages: **Lite 57.7 MB** (no PyTorch, no Wind Tunnel), **Full 186.7 MB**
  (CPU PyTorch, everything), **Developer 0.5 MB** (source only). Built by
  `scripts/make_dist.py`, hashes in `SHA256SUMS.txt`.
- The Wind Tunnel panel now states `COMPUTE BACKEND NOT DETECTED` in Lite instead of
  disappearing, and refuses to start instead of failing later.
- `dearpygui` is a base dependency, so `pip install -e .` and `uv run weasellm ui` work on a
  clean machine; PyTorch remains optional.
- The source tree lost **1,019 MB** of regenerable development artifacts (build dir,
  PyInstaller bundles under the dead `ArchLoom` name, an 887 MB training checkpoint).

## Breaking changes

- `.loom` files that relied on a **bare** L3 key now need `<subgraph>.<node>` — WeaselLM warns
  loudly (generated header + ledger diagnostic) instead of silently applying the key to every
  module with that id.
- Checkpoints for modules you have **materialized** need migration; `load_state_dict` will flag
  `attn.lam_v` → `attn.sdpa.lam_v` otherwise. Use
  `python -m weasellm.compiler.checkpoint_migration --checkpoint old.pt --model-dir <bundle>`.

## Known issues

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). The ones most likely to be hit:

- SwiGLU/FFN materialization is unsupported (wrong width) and the UI disables it with a reason.
- Optimizer-state migration after L3 conversion is unsupported and raises.
- Linux/macOS and Python 3.10/3.11 are unverified.
- `value_residual` has no effect outside a looped/shared block.

## Upgrade from the pre-RC1 preview

Nothing to do for presets. For projects: open them, and watch the ledger for the ambiguous-L3-key
warning; if it appears, rename the key to `<subgraph>.<node>`.
