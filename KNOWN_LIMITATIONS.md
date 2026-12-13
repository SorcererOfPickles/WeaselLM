# Known Limitations — WeaselLM Public Alpha RC1

Four categories, used consistently everywhere in the release documents:

- **Verified** — implemented and covered by an executed test or a measured run. The evidence is linked.
- **Experimental** — works and is tested, but the interface or the numerics may change; not recommended as a dependency.
- **Unsupported** — deliberately not implemented; the product refuses or documents the refusal instead of silently doing something else.
- **Unverified** — nobody has run it; treat as unknown, not as broken.

## Verified

| Capability | Evidence |
|---|---|
| Zero-runtime PyTorch export (`model.py` / `bench.py` import nothing from WeaselLM) | `docs/RELEASE_ENV_ACCEPTANCE.md`; `tests/test_l3_semantics.py::test_repeat_browse_save_load_export_stable` |
| L0–L3 browsing is read-only (blueprint hash and exported bytes unchanged) | `tests/test_l3_semantics.py::test_browsing_l3_does_not_mutate_blueprint`; `docs/GPU_SEMANTIC_VERIFY.md` check 1 |
| Explicit L3 materialization is parameter-equivalent to the native module | 18 GPU cases at `seq=192`, all `max|Δlogits| = 0.0` (`docs/GPU_SEMANTIC_VERIFY.md` check 2) |
| Scoped L3 identity (`subgraph.node`); overriding one module cannot leak into another | `tests/test_l3_semantics.py::test_l3_override_is_subgraph_scoped` |
| Checkpoint migration `attn.* → attn.sdpa.*` with `strict=True` | `tests/test_checkpoint_migration.py` (6 tests); logits bit-identical after migration |
| Static ledger equals the real deduplicated parameter count | `tests/test_registry_coverage.py`; all four presets plus materialized cases |
| Sliding-window attention math (window 64) | GPU kernel 17.6→37.1 MB vs dense mask 18.0→68.0 MB; FP64 causality `max|Δ| = 0.0` |
| CPU-only edit + analyze + export | `docs/RELEASE_ENV_ACCEPTANCE.md` (seven presets) |
| CUDA training and inference on RTX 4070 (bf16) and Tesla V100 (fp16/fp32) | `docs/TRAINING_ACCEPTANCE.md` |
| Checkpoint save / resume on the same architecture | boundary probe bit-identical (`|Δ| = 0`) |
| Non-ASCII + spaces in project paths | `docs/RELEASE_ENV_ACCEPTANCE.md` (Chinese path, export, dry-run) |
| Standalone bundle outside the repo with `PYTHONPATH` cleared | 3-step train executed in a clean venv |
| GUI workflow: blank project → L0 editing → L1/L2 → L3 conversion → weight sharing → MoD → export | `docs/GUI_DOGFOOD.md` (8/8 workflows) |

## Experimental

| Capability | Why |
|---|---|
| `photon` / `photon_mod_loop` / `selectively_tied` presets | They build, export and train, but the PHOTON semantics differ from the paper in documented ways (see below) and the CLI surface for them is new in RC1. |
| `TensorWrangle` custom operators | The parameter count is parsed from `init_code` with `ast`; unusual expressions fall back to an estimate and emit a warning. |
| L3 graphs with hand-added `Linear`/`Norm` nodes | Only *additive* tensors (`TensorWrangle`, `LearnableParam`) are re-counted by the static ledger; structural edits are not fully re-derived. |
| `Repeat` expansion view in the L0 diagram | Presentation only; it never changes the compiled model. |
| `kv_cache_effective_*` ledger fields | Informational (what a rolling cache *would* cost); the runtime still allocates the full context. |

## Unsupported

| Capability | Behaviour |
|---|---|
| Full training resume after L3 conversion (optimizer/scheduler state) | `migrate_training_checkpoint()` raises `NotImplementedError` naming `param_groups`, `step`, `exp_avg`, `exp_avg_sq`. Model-only weights are supported. |
| Lossless SwiGLU/FFN materialization | Disabled in the UI with a reason: `d_ff = round(d_model × mult)` is not expressible in the current `$var` pool, so a converted FFN would be the wrong width. |
| A full symbolic expression system | Not implemented; parameters are scalars or `$vars`. |
| `MoD` as a standalone node | It exists in the registry but is a wrapper modifier (`Repeat.mod_capacity` / `SwiGLU.mod_capacity`), not an emittable node. Codegen refuses it. |
| `Add(mode="gated")` | Raises `NotImplementedError` and emits a lint error rather than approximating. |
| Changes to `Unchunk` semantics | Preserved as-is, including its deliberate one-chunk shift. |
| `value_residual` outside a loop | The anchor is threaded only when the block is invoked repeatedly (`share_weights`); otherwise the root forward discards it, so `lam_v` has no effect. Documented as a P2 finding, deliberately not changed in RC1. |

## Unverified

| Capability | Status |
|---|---|
| Linux / macOS | Never run. Only Windows 11 has been tested. |
| Python 3.10 / 3.11 | Only 3.12 has been tested. |
| bf16 on sm_70 (V100) | Hardware does not support it; WeaselLM refuses and falls back to fp16 with an explicit warning. Not a silent cast. |
| Gradient equivalence between native and materialized modules on GPU | The CPU suite covers gradients; the GPU gate covers forward logits only. |
| bf16 / fp8 numerical equivalence on GPU | Not measured. |
| Sliding-window behaviour at windows other than 64 and sequences other than 192 | Only `window=64`, `seq ∈ {64, 192}` are covered. |
| PHOTON text quality at scale | RC1 only proves the pipeline trains and generates; no capability claim is made. |

## Documented semantic deviations (PHOTON)

These are recorded so nobody mistakes them for bugs:

1. `lat1_fuse` is a bare `Add` (no gate, no weight) and its second operand carries the **previous** chunk's `enc2` latent, so the cross-level fuse is asymmetric by one chunk.
2. `Unchunk` conditions chunk *g* on chunk *g−1* only; the final chunk's latent is discarded. The intra-chunk "reconstruction" objective is therefore a next-chunk predictor.
3. `tok_fuse = embed + RMSNorm(unchunk1)` gives the local decoder a direct embedding shortcut.
4. Encoders index positions by **chunk**, the local decoder by **token**.

## Reporting a limitation

If a capability above turns out to be needed, open an issue with the exact command and the
`WeaselLM` git SHA. "Experimental" items are fair game for a fix; "Unsupported" items are
product decisions and need a discussion before code.
