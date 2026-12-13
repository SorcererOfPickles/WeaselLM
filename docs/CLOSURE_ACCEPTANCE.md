# Semantic Integrity Closure 鈥?Acceptance Record

Phase: **Closure** (checkpoint migration, registry coverage, GPU verification).
Status: **core functionality frozen**, entering Public Alpha Release Acceptance.
Final Git SHA: `861dd6c` (see "Freeze" below).

Everything below was executed, not projected. Where something could not be run it is stated
as such, with the reason.

## 1. Test suite

```
pytest -q     鈫? 222 passed, 0 failed, 0 skipped   (~21 s)
```

Composition: 191 tests at the start of Closure (+6 checkpoint migration, +25 registry coverage).
The GPU harness is not part of `pytest` (it needs a CUDA build); it is run explicitly (section 3).

## 2. Preset accounting (post-Closure, `resolve_blueprint(proxy=False)`)

| preset | params | `kv_cache_32k_gb` | errors | warns |
|---|---|---|---|---|
| `llama` | 208,978,944 | 0.5000 | 0 | 0 |
| `looped` | 43,782,144 | 0.0312 | 0 | 0 |
| `selectively_tied` | 51,652,608 | 0.1250 | 0 | 0 |
| `photon` | 432,388,096 | 0.2188 | 0 | 5 (informational) |
| `photon_mod_loop` | 180,731,904 | 0.2188 | 0 | 5 (informational) |

`ledger.total_params == sum(p.numel() for p in set(model.parameters()))` holds for every
preset, including the tied ones and after an explicit L3 materialization. The PHOTON warnings
are the deliberate diagnostics for sliding-window KV allocation and the two inert parameters
(`Chunk.pad_to_multiple`, `Unchunk.source_chunk`); they are `warn`, never `error`.

## 3. GPU numerical equivalence

Re-run after all Closure branches were merged, on the merged `main`:

```
python scripts/gpu_semantic_verify.py     鈫? 4/4 passed, 0 skipped, 0 failed (9.25 s)
```

Device: **NVIDIA GeForce RTX 4070** (sm_89, 46 SMs, 12282 MB, driver 581.80,
torch 2.14.1+cu126, CUDA 12.6, cuDNN 91002). The **V100 (sm_70) was skipped with a reason**:
an external `strata.exe` holds 15.6 GB of it, leaving 286 MB free 鈥?reported, not faked.

| check | verdict | decisive measurement |
|---|---|---|
| 1. browsing L3 is read-only | PASS | llama / photon / photon_mod_loop: `model.py` and all 8 bundle files byte-identical, `l3_graphs == {}`, GPU `max\|螖logits\| = 0.0`; explicit materialization *does* change bytes (non-vacuous control) |
| 2. native vs materialized @ seq=192 | PASS | 18 cases, **every one `max\|螖logits\| = 0.0`** 鈥?causal, `sliding_window/64`, `qk_norm`, softcap 30 and 5, `value_residual`, `enable_gqa`, in fp32 and fp16 autocast |
| 3. FP64 causality on GPU | PASS | photon and photon_mod_loop `max\|螖logits[:, :-1]\| = 0.0` exactly; last-token 螖 0.1062 / 0.1180 |
| 4. VRAM, real 432 M-param photon | PASS | S=512 peak 1803 MB, S=1024 peak 1882 MB 鈫?activation growth **2.02脳** (quadratic would be 鈮?脳); windowed kernel 17.6 鈫?37.1 MB (2.11脳) vs dense mask 18.0 鈫?68.0 MB (3.78脳) |

Full report and machine-readable results: `docs/GPU_SEMANTIC_VERIFY.md`, `docs/GPU_SEMANTIC_VERIFY.json`.

## 4. Checkpoint migration

`weasellm/compiler/checkpoint_migration.py`

Empirically derived rename rules (diffed native vs materialized `state_dict`, with
`qk_norm` / `value_residual` toggled):

```
<prefix>.lam_v          鈫?<prefix>.<sdpa_node_id>.lam_v
<prefix>.q_norm.weight  鈫?<prefix>.<sdpa_node_id>.q_norm.weight
<prefix>.k_norm.weight  鈫?<prefix>.<sdpa_node_id>.k_norm.weight
```

`q/k/v/o` projection keys are unchanged; `SDPA_Core` owns exactly those three parameters.

- `migrate_state_dict(old, new_model, *, strict=True)` maps keys, verifies shape, dtype,
  missing/unexpected and shared-parameter value conflicts **before** calling
  `load_state_dict(strict=True)`; failure raises `CheckpointMigrationError` with the report
  attached. `strict=False` exists but must be requested explicitly 鈥?it is never a silent fallback.
- Shared `nn.Parameter` identity is preserved for weight-bound modules (verified with
  `state_dict(keep_vars=True)` and `data_ptr()` equality on `selectively_tied`).
- Migrated logits are **bit-identical** to the pre-conversion model (`torch.equal` true, max|螖| = 0.0).
- **Full training resume is not supported**: `optimizer_state_migration_supported() 鈫?False`, and
  `migrate_training_checkpoint()` raises `NotImplementedError` naming `param_groups`, `step`,
  `exp_avg`, `exp_avg_sq` and the scheduler, and recommending a restart of the optimizer state.
  Model-only weights are the supported path.
- CLI: `python -m weasellm.compiler.checkpoint_migration --checkpoint old.pt --model-dir <bundle> --dry-run`.

## 5. Registry coverage

`docs/REGISTRY_COVERAGE.md` (25-node audit table).

- Before Closure only 8 node types had registry handlers; `SDPA_Core` had **none** (silently
  counted as 0 params), and 13 L3 node types had no handlers at all.
- After: **all 25 registered types** have `infer_shape` / `count_params` / `estimate_flops` /
  `validate_config`; codegen covers every type except `MoD` (a wrapper modifier, not an emittable node).
- **Honest unknowns**: `StatValue(value, kind)` with `exact` / `estimated` / `unknown`.
  `TensorWrangle.estimate_flops` is `unknown`; `TensorWrangle.count_params` and the FLOPs of
  `MLA` / `RoPE` / `Activation` / `MathOp` / `Scan_Core` are `estimated`. The ledger renders these
  with `鈮坄 / `Unknown` instead of a hard zero.
- Numbers that legitimately changed because they were previously **mis**-counted:
  `lam_v` is a 0-dim scalar per module (not per KV head); `photon_mod_loop` 280,000 鈫?313,088
  (`repeat_shared` groups are emitted per `Repeat` invocation; ffn-only MoD adds one router per block
  instance); `huginn` +`d_model` (`loop_norm`); `Attention(value_residual)` +1 per module.
- Legacy ambiguous L3 keys are **never silently dropped**: the diagnostic carries the key, the
  candidate scopes and `rename the key to "<subgraph>.<node>"`, and is emitted both in the generated
  `model.py` header and in the ledger.

## 6. Deliberately preserved limitations

1. **Lossless SwiGLU materialization** is not implemented 鈥?`d_ff = round(d_model * mult)` is not
   expressible with the current `$var` pool, so the UI disables conversion for FFN modules and says why.
2. **No full symbolic expression system.**
3. **`Unchunk` math is unchanged** (including its deliberate one-chunk shift, which pairs with the
   explicit next-chunk aux loss).
4. **No new model architectures.**
5. **`value_residual` is inert when `share_weights=False`** (P2, pre-existing): the root forward
   discards the returned anchor (`v_layers_out, _ = _block(...)`), so perturbing `lam_v` moves logits
   by exactly 0.0 in `llama`/`photon`; in `looped` the anchor is threaded and perturbation moves
   logits by 0.18. Recorded, not changed, because it is outside the L3-semantics scope.
6. **Structural edits inside a custom L3 graph** (adding/removing a projection) are not re-counted by
   the static ledger; derived graphs are exact because they are parameter-equivalent.
7. **bf16 / fp8 and gradient equivalence on GPU** are not covered by the GPU gate (the CPU suite
   covers gradients); the sliding-window GPU coverage is `window=64` at `seq=192`.

## 7. Freeze

Core functionality is frozen at `861dd6c`. From here only Public Alpha Release Acceptance
changes are allowed: packaging, docs, onboarding, and defect fixes with a regression test.
