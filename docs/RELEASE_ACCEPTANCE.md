# RELEASE ACCEPTANCE 鈥?WeaselLM Public Alpha RC1

**Verdict: RELEASE-GREEN for Public Alpha RC1**, with the limitations listed in
[KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md) and the release blockers resolved below.

| | |
|---|---|
| Tag | `v0.4.0-alpha-rc1` |
| Branch | `release/alpha-rc1` |
| Commit | `98139c1` (the commit that adds this file) |
| Core status | **frozen** 鈥?only release blockers may be fixed from here |
| Date | 2026-12-12 |
| Host | Windows 11 (10.0.26100), Python 3.12.14 |

Every number below was produced on **this** tree at the recorded SHA. Nothing is projected.

## 1. Environments actually used

| Role | Python | torch | Notes |
|---|---|---|---|
| CPU suite | 3.12.14 | 2.15.0+cpu | `dearpygui 2.3.1`, `numpy 2.3.5`, `pydantic 2.14.4`, `pytest 9.2.0` |
| CUDA runs | 3.12.14 | **2.14.1+cu126** | CUDA 12.6, driver 581.80, cuDNN 91002 |
| GPU 0 | 鈥?| 鈥?| **NVIDIA GeForce RTX 4070** (sm_89, 46 SMs, 12282 MB) 鈥?bf16 native |
| GPU 1 | 鈥?| 鈥?| **Tesla V100-SXM2-16GB** (sm_70, 80 SMs, 16242 MB) 鈥?fp16/fp32, **no native bf16** |

## 2. Test results on the release commit

```
pytest -q                  鈫? 245 passed, 1 skipped, 0 failed   (25.0 s)
pytest --collect-only -q   鈫? 246 tests collected
```

The single skip is the CUDA-only fp16 case in `tests/test_fp16_stability.py`; it runs and
passes under the CUDA interpreter (see 搂4). No test was weakened to reach green.

Coverage of the acceptance areas:

| Area | Tests |
|---|---|
| Semantic integrity (browse 鈮?compile, scoped L3, no mutation) | `tests/test_l3_semantics.py` |
| Viewport idempotency (`F`/`A`/`Home`, container invariance) | `tests/test_viewport_idempotency.py` |
| PHOTON / MoD causality in FP64 | `tests/test_photon_numerics_fp64.py` |
| Checkpoint migration (`strict=True`, optimizer refusal) | `tests/test_checkpoint_migration.py` |
| Registry coverage, dedup params, honest unknowns | `tests/test_registry_coverage.py` |
| Dogfood regressions (B2/B4/B8/B5/B6/B7/B9) | `tests/test_rc1_dogfood_fixes.py` |
| fp16 stability + fp32/bf16 bit-identity | `tests/test_fp16_stability.py` |
| Legacy projects, illegal graphs, weight binding | `tests/test_registry_v1.py`, `test_phase5b_alpha.py`, `test_l3_wrangle.py`, `test_authenticity.py` |

## 3. Ledger: StatValue aggregation and Repeat dedup

| Preset | Ledger params | Real `sum(numel(set(parameters())))` | Match | Diagnostics |
|---|---|---|---|---|
| `llama` | 208,978,944 | 208,978,944 | yes | 0 errors, 0 warns |
| `looped` (full tie) | 43,782,144 | 43,782,144 | yes | 0 / 0 |
| `selectively_tied` | 51,652,608 | 51,652,608 | yes | 0 / 0 |
| `photon_mod_loop` | 180,731,904 | 180,731,904 | yes | 0 errors, 5 informational warns |

- Dedup is exact for both tie styles, and after an explicit L3 materialization
  (`tests/test_l3_semantics.py::test_static_params_match_real_params_after_materialize`).
- **Honest unknowns**: `StatValue(value, kind)` with `exact` / `estimated` / `unknown`.
  On a probe graph with a hand-written `TensorWrangle`,
  `ledger.param_stat.kind == "estimated"`, `ledger.flops_stat.kind == "unknown"`, and the
  module is listed by `unknown_modules()` / `estimated_modules()` 鈥?no silent zeros.
- **Bug found during this acceptance and fixed**: `LedgerSummary._aggregate` read
  `.kind`/`.stat` off the `ModuleStat` wrapper, so *any* non-exact module raised
  `AttributeError`. Fixed; regression test
  `tests/test_registry_coverage.py::test_aggregation_survives_non_exact_module`.
- The 5 PHOTON warnings are the deliberate diagnostics (sliding-window KV still allocated
  at full context, `Chunk.pad_to_multiple` inert, `Unchunk.source_chunk` inert). **No new
  unexplained warnings appeared in this round.**

## 4. GPU numerical equivalence (re-run on the release tree)

```
python scripts/gpu_semantic_verify.py   鈫? 4/4 passed, 0 skipped, 0 failed (10.2 s)
```

| Check | Result |
|---|---|
| 1. Browsing L3 is read-only | PASS 鈥?`model.py` + all bundle files byte-identical, GPU logits `max|螖| = 0.0` |
| 2. Native vs materialized, seq 192 | PASS 鈥?18 cases, every one `0.0` (causal, sliding-window/64, QK-norm, softcap 30/5, value residual, GQA, fp32 + fp16 autocast) |
| 3. FP64 causality | PASS 鈥?`max|螖logits[:, :-1]| = 0.0` (photon, photon_mod_loop) |
| 4. VRAM (432 M PHOTON) | PASS 鈥?S=512 1803 MB 鈫?S=1024 1882 MB (2.02脳) |

**V100 (sm_70) secondary pass actually ran** this time (4 cases, all `0.0`), including an
fp16 autocast case. bf16 on the V100 is refused with an explicit log line and a recorded
`dtype_fallback` 鈥?never a silent cast.

## 5. Training, checkpoint and generation

Full protocol and tables: [TRAINING_ACCEPTANCE.md](TRAINING_ACCEPTANCE.md).

| Run | Model | Device/dtype | Steps | Loss | val CE | tok/s | Peak |
|---|---|---|---|---|---|---|---|
| A (GUI bundle) | 7,608,576 | 4070 bf16 | 300 | 8.9822 鈫?1.5390 | 1.3632 (ppl 3.91) | 106,237 | 577 MB |
| A | same | 4070 fp32 | 100 | 8.9813 鈫?2.1764 | 2.1477 | 96,049 | 707 MB |
| A | same | V100 fp16 | 150 | 8.9812 鈫?1.8489 | 1.8668 | 108,480 | 547 MB |
| B | PHOTON 77,485,056 | 4070 bf16 | 200 | 6.4947 鈫?2.6444 | 2.6715 | 19,963 | 1831 MB |
| B + MoD 0.5 | 77,492,736 | 4070 bf16 | 120 | 6.4543 鈫?3.0032 | 2.8355 | 17,446 | 1537 MB |
| B | PHOTON | V100 fp32 | 100 | 6.4948 鈫?2.8574 | 2.8288 | 21,513 | 1531 MB |

**V100 fp16 gate (20 steps, added in this round)** 鈥?PHOTON proxy 77.5 M, bs 4 / seq 256,
real TinyStories corpus, `cuda:1`: loss **6.4948 鈫?3.2793**, val CE **3.0781 (ppl 21.72)**,
grad_norm 3.099 鈫?2.287 (max 5.148), **20,877 tok/s**, **1535 MB**, `nonfinite_steps = 0`,
`completed = true`.

**Precision / scaler record** (the requirement to state it explicitly):

- The acceptance harness uses **autocast only 鈥?no `GradScaler`** (verified: zero
  `GradScaler(` occurrences in `scripts/train_accept.py`), with `clip_grad_norm_(1.0)`.
  Therefore there is no loss-scaling and no skipped step: **20/20 optimizer steps executed,
  0 skipped, 0 non-finite detections**.
- Resume: checkpoint at step 200 loads into a fresh model+optimizer; the boundary loss is
  **bit-identical** (`1.651320 鈫?1.651320`, `|螖| = 0`), and the first post-resume training
  loss matches to `|螖| = 0`.
- Generation from the Run-A checkpoint (bf16, greedy, 160 tokens):
  `", there was loys jusingauit his peeps mom time. They" exes. He warted the woyon. Mommy losed the noddly pexen. She decided the many go the the kind cane, lo be."`

## 6. The fp16 gain guard: kept, scoped, and its exact math difference

**Decision: kept.** It lives in the generated `RMSNorm` and in `Unchunk`:

1. `Unchunk` now re-attaches the exact-zero conditioning row *after* `self.in_norm`
   (`torch.cat((zeros_like(x[:, :1]), x[:, 1:]), dim=1)`), which removes the singular
   gradient path without changing forward values.
2. `RMSNorm`: `gain = torch.rsqrt(norm + eps); if x.dtype == torch.float16: gain = gain.clamp(max=10.0)`.

**Scope**: the clamp is applied **only when the activation dtype is `torch.float16`**.
fp32 and bf16 execute the original expression untouched 鈥?proven bit-identical
(`max|螖logits| = 0.0`, every parameter gradient `torch.equal`) over
photon + photon_mod_loop 脳 seq 64/192 脳 fp32/bf16 (8 cases).

**Math difference**: for `RMS 鈮?0.1` the clamp is an exact no-op. It only bites where
`1/rms` would explode, i.e. rows with `RMS < 1e-2`; there the effective epsilon floor rises
from `1e-6` to `1e-2` (max gain 1000 鈫?10). Consequence to state plainly: **fp16 gradients
follow the same trajectory but are not bit-identical to fp32** 鈥?that is the documented
trade-off (see KNOWN_LIMITATIONS).

**Re-check of the original "65,312 鈫?inf" diagnostic** (requested): the figure needed
correcting, and the corrected record is:

- The pure RMSNorm gain has an analytic ceiling of `rsqrt(eps) = 1000` for an exactly-zero
  row (`eps = 1e-6`), so **65,312 cannot be the normalisation gain itself**.
- Measured in fp16, the zero-row ratio `|grad_in|/|grad_out|` is already **`inf`**
  (1000 脳 an upstream gradient of ~1e4 exceeds `65504`), and 65,312 is the **fp32
  end-to-end per-row ratio** (norm gain 脳 downstream scaling).
- Conclusion is unchanged in substance 鈥?a singular amplification far outside fp16's range
  kills the step 鈥?but the number is now labelled correctly: *end-to-end row ratio in
  fp32*, not the RMSNorm gain. `docs/TRAINING_ACCEPTANCE.md` 搂9 carries the same note.

## 7. Causality and checkpoint compatibility (must not regress)

| Check | Result |
|---|---|
| PHOTON / PHOTON-MoD-loop causality, FP64 | `max|螖logits[:, :-1]| = 0.0` (last-token delta 0.1062 / 0.1180 鈫?the test is non-vacuous) |
| Old `.loom` with a bare L3 key | loads, still overrides the intended subgraph, and emits a visible diagnostic + rename hint |
| Native 鈫?materialized checkpoint migration | `strict=True` loads, `missing=[] unexpected=[]`, logits `torch.equal` |
| Full-training resume after conversion | **Unsupported and refuses loudly** (`NotImplementedError` naming `param_groups`, `step`, `exp_avg`, `exp_avg_sq`) |
| Legacy / illegal graph blocking | `test_legacy_json_load_compile_and_checkpoint_compat`, `test_illegal_weight_binding_blocks_export`, `test_old_loom_and_checkpoint_compat`, `test_ambiguous_legacy_l3_key_has_diagnostic_and_migration_hint` 鈥?all pass |

## 8. GUI acceptance (Callback layer) 鈥?and what is *not* covered

```
python scripts/gui_dogfood.py --out ui_dogfood   鈫? exit 0, 8/8 PASS, 131 checks, 0 bugs
```

Workflows: blank project 鈫?block subgraph creation 鈫?L0 add/connect/configure/delete 鈫?L1/L2 edits 鈫?L3 derived鈫抦aterialized edit affecting emitted code 鈫?selective weight
sharing 鈫?PHOTON + FFN-only MoD 鈫?undo/redo/save/**File鈫扥pen** reload 鈫?static analysis + Wind Tunnel + export.

**Honesty about the layer used** (per the requirement): everything above is the **Callback**
layer 鈥?the real `build_ui` widgets and `dpg.run_callbacks`, not synthetic OS input.
**Real mouse/keyboard operation is NOT covered and remains MANUAL acceptance.** A previous
attempt at synthetic OS clicks did not reach DearPyGui's node editor, so node selection is
injected through the repository's own test seam; that caveat is repeated in
[GUI_DOGFOOD.md](GUI_DOGFOOD.md) for every affected row.

Manual checklist for the human release owner (not automated):

- [ ] Drag a link between two nodes with a real mouse.
- [ ] Open each panel and drag every section splitter.
- [ ] Fullscreen / restore the window and confirm the brand bar and headers reflow.
- [ ] Wheel-zoom and Alt+middle-pan at L0/L1/L2/L3.
- [ ] Open a `.loom` through the file dialog (Ctrl+O) and confirm the canvas matches.
- [ ] Export from a preset and read the log.

## 9. Release environment

Full matrix: [RELEASE_ENV_ACCEPTANCE.md](RELEASE_ENV_ACCEPTANCE.md).

| Environment | Verdict |
|---|---|
| Clean venv `pip install -r requirements.txt` + import + CLI | **Verified** (64.9 s, 37 packages) |
| CPU-only: seven presets analyzed 鈫?exported 鈫?`model.py`/`bench.py --dry-run` | **Verified** |
| CUDA forward+backward (RTX 4070) | **Verified** |
| Chinese + space path (project, export, zip, dry-runs) | **Verified** |
| Standalone bundle outside the repo, `PYTHONPATH` cleared, no `weasellm` import | **Verified** (3-step train executed) |
| Wheel + console script + installed-package export | **Verified** (47 entries, template shipped) |
| Missing `dearpygui` | **Supported since RC1** 鈥?actionable message, not a traceback |
| GUI File鈫扥pen | **Supported since RC1** (`Ctrl+O`) |
| Linux / macOS, Python 3.10 / 3.11 | **Unverified** |

## 10. Release blockers found and their resolution

| ID | Severity | Status |
|---|---|---|
| B1 no File鈫扥pen | High | **Fixed** (`9038409`) 鈥?menu + `Ctrl+O` + dialog; dogfood wf7 reloads through the dialog callback |
| B2 blank project dead end | High | **Fixed** 鈥?`鏂板缓妯″潡瀛愬浘` (menu + toolbar) and `Repeat` auto-creates a valid block |
| B4 duplicate input link accepted silently | Medium | **Fixed** 鈥?rejected with a message; old projects flagged with an `[ERROR]` diagnostic |
| B8 L3 head-override crashed the export | Medium | **Fixed** 鈥?literal widths emitted; unsatisfiable overrides refused; real forward verified |
| B8 residual (literal widths + Wind Tunnel) | Medium | **Fixed** 鈥?Wind Tunnel refuses with an actionable message instead of a matmul crash |
| B9 measured MoD rate never captured | Low | **Fixed** 鈥?`state.mod_actual_rate` wired, ledger shows `ACTUAL RATE = 55%` |
| F-02 raw `ModuleNotFoundError` for the GUI extra | High | **Fixed** 鈥?actionable install hint |
| F-04 CLI missing presets | Low | **Fixed** 鈥?all seven presets |
| Ledger `StatValue` aggregation crash on non-exact modules | High | **Fixed** during this acceptance, with a regression test |
| B5 / B6 / B7 (label, head widgets, JSONL val metrics) | Low | **Fixed** |

No blocker was closed by weakening an assertion; each has a regression test.

## 11. Freeze

Core functionality is frozen at the tag above. After this point only:
packaging, documentation and defect fixes **with a regression test** are allowed.
New architectures, new nodes, symbolic systems, Model Growth and large UI refactors are
explicitly out of scope until the next milestone.

Related records: [CLOSURE_ACCEPTANCE.md](CLOSURE_ACCEPTANCE.md),
[P0_SEMANTIC_INTEGRITY.md](P0_SEMANTIC_INTEGRITY.md),
[REGISTRY_COVERAGE.md](REGISTRY_COVERAGE.md),
[GPU_SEMANTIC_VERIFY.md](GPU_SEMANTIC_VERIFY.md).
