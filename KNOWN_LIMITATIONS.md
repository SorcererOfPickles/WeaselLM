# Known Limitations — WeaselLM Public Alpha RC2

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
| Static ledger equals the real deduplicated parameter count | `tests/test_registry_coverage.py`; five hand-built projects in `docs/RC2_ACCEPTANCE.md` (full and proxy, counted on the meta device in a clean subprocess) |
| Sliding-window attention math (window 64) | GPU kernel 17.6→37.1 MB vs dense mask 18.0→68.0 MB; FP64 causality `max|Δ| = 0.0` |
| CPU-only edit + analyze + export | `docs/RELEASE_ENV_ACCEPTANCE.md` (seven presets) |
| CUDA training and inference on RTX 4070 (bf16) and Tesla V100 (fp16/fp32) | `docs/TRAINING_ACCEPTANCE.md` |
| Checkpoint save / resume on the same architecture | boundary probe bit-identical (`|Δ| = 0`), including the five RC2 hand-built projects (`docs/RC2_ACCEPTANCE.md`) |
| Non-ASCII + spaces in project paths | `docs/RELEASE_ENV_ACCEPTANCE.md` (Chinese path, export, dry-run) |
| Standalone bundle outside the repo with `PYTHONPATH` cleared | 3-step train executed in a clean venv; `scripts/rc2_probe.py` runs forward/backward with `PYTHONPATH` cleared |
| GUI workflow: blank project → L0 editing → L1/L2 → L3 conversion → weight sharing → MoD → export | `docs/GUI_DOGFOOD.md` (8/8 workflows) |
| Five architectures built from a blank project through the real GUI (standard, fully-tied loop, selectively-tied loop, FFN-only MoD, PHOTON+selective+MoD), then saved / torn down / reloaded / exported / trained | `docs/RC2_ACCEPTANCE.md`; `scripts/rc2_handbuilt_acceptance.py` (209/209 checks) |
| Proxy GQA ratio is preserved (16 query / 4 KV → 4 query / 1 KV); llama and photon fidelity rows are `PRESERVED` | `tests/test_rc2_proxy_gqa.py`; `docs/RC2_ACCEPTANCE.md` |
| Illegal architectures (unknown port, cycle, `Add` with one input) are rejected with a named diagnostic and no bundle | `docs/RC2_ACCEPTANCE.md`; `weasellm/compiler/dag.py::_check_port_connections` |
| Renaming every node id leaves the ledger, real parameter count, loss, gradient norm and logits bit-identical | `docs/RC2_ACCEPTANCE.md` (all five projects) |
| No operator parameter degrades silently into another computation | `docs/PARAMETER_AUDIT.md` (generated); `tests/test_capabilities.py` (compiler, exported `model.py`, GUI and Wind Tunnel all read one registry) |
| Every `SUPPORTED` enum value provably changes the computation | `tests/test_parameter_behaviour.py` (e.g. `sliding_window` vs `causal` on a length-5 sequence with window 2, Chunk method permutation sensitivity, MoE `top_k`) |
| Causal linear attention (`mechanism='linear'`) is a real chunked scan, not a disabled option | `tests/test_linear_attention.py` (outputs + gradients vs an independent naive reference: fp32 `≤ 1e-5`; future-token perturbation diff **0**; prefix consistency; `S=17, C=8`; GQA; no `S×S` allocation and linear peak-memory growth; CPU fp32/bf16/fp16); real GPU spot-check on RTX 4070 sm_89 and V100 sm_70 (`scripts/gpu_linear_attention_check.py`, `docs/GPU_LINEAR_ATTENTION.json`); `docs/LINEAR_ATTENTION.md` |
| Fresh exports embed the current Attention runtime (`mechanism`, `attn_mode`, capability guards, chunked linear scan) | `tests/test_export_runtime_version.py`; the pre-`46b6e08` `model.py` files still present under the git-ignored `build/` directories are stale artifacts whose mtimes predate the current codegen (`docs/LOOP_AND_MOD_SEMANTICS.md` §5) |
| Mixture-of-Depths is causal on a training path: perturbing the last of 40 tokens leaves earlier logits bit-identical (`0.0`) for the full model and the Wind Tunnel proxy | `tests/test_mod_causality_regression.py`; default `routing_mode='causal_threshold'`; `legacy` (full-sequence top-k) is refused by export and the Wind Tunnel (reviewer: 0.412273 prefix error with `legacy` vs 8.05e-7 with `causal_threshold`); `docs/LOOP_AND_MOD_SEMANTICS.md` §1 |
| MoE `top_k=1` gets a material router gradient (raw gate probability, not a renormalised constant) | `tests/test_moe_router_gradient.py` (isolated probe reports L1 ≈ 11.5 vs ~1e-6 for the old form; routing still matches `argmax`); `docs/LOOP_AND_MOD_SEMANTICS.md` §2 |
| Loop depth reports physical depth, execution depth, unique params and execution FLOPs consistently (ledger, `config.json`, Wind Tunnel fidelity, docs) | `tests/test_loop_depth_semantics.py`; `num_loops` validated in `[1, 1024]`; residual init scales with execution depth (`docs/LOOP_AND_MOD_SEMANTICS.md` §3) |
| MoD capacity is reported as a target, with per-layer measured activation and its FLOPs effect (never equated with compute) | `tests/test_mod_capacity_reporting.py`, `tests/test_mod_capacity_panel.py`; `wind_tunnel/last_run.json` `mod_activation`; measured 3.125%–98.4375%, mean 49.02% at a 50% target (`docs/LOOP_AND_MOD_SEMANTICS.md` §4) |

## Experimental

| Capability | Why |
|---|---|
| `photon` / `photon_mod_loop` / `selectively_tied` presets | They build, export and train, but the PHOTON semantics differ from the paper in documented ways (see below) and the CLI surface for them is new in RC1. |
| `TensorWrangle` custom operators | The parameter count is parsed from `init_code` with `ast`; unusual expressions fall back to an estimate and emit a warning. |
| L3 graphs with hand-added `Linear`/`Norm` nodes | Only *additive* tensors (`TensorWrangle`, `LearnableParam`) are re-counted by the static ledger; structural edits are not fully re-derived. |
| `Repeat` expansion view in the L0 diagram | Presentation only; it never changes the compiled model. |
| `kv_cache_effective_*` ledger fields | Informational (what a rolling cache *would* cost); the runtime still allocates the full context. |
| Multi-`Repeat` L0 topology navigation | RC2 fixed the container payload: clicking `enc2` / `local_dec` now opens *its own* subgraph instead of always layer 1. The routing is covered by the acceptance harness (`state.dive_into` is used only for the local decoder in `e_photon`), but a physical double-click on a second Repeat has not been exercised with real OS input. |
| Free-text numeric params (`times="2"`) | The inspector stores text params as strings; RC2 taught the execution-depth counter (`dag._count_residual_layers`) and the fidelity report (`state._execution_depth`) to parse them. Codegen already did `int()`. A future inspector pass should normalise numeric strings at entry. |
| Equal-FLOPs comparison (`--compare-mode flops`) | The baseline is a plain Llama (no auxiliary MTP head) solved against the proxy ledger's `flops_per_token` with the same estimator (`shape_infer`). The residual is recorded as `match_error` and shown in the GUI/summary; it is never rounded away, and a run above the 5% tolerance is refused. Structural compute differences (MoD/loop gating, MTP) are therefore visible as residual, not modelled away. |
| `ProxyScaleConfig.lock` | Locked fields keep the original model's value instead of being auto-scaled (`layer_ratio` locks to full depth, 1.0). An incompatible lock (e.g. locked `d_model` not divisible by locked `n_heads`, or a locked `n_kv_heads` that contradicts the preserved GQA ratio) raises `ProxyScaleLockError`; nothing is silently rounded. There is no inspector widget for `lock` yet, so it is currently a project-JSON edit. |
| `Attention` / `SDPA_Core` `mask_type='bidirectional'` | Implemented (full unmasked SDPA) and selectable, but **non-causal**: a token sees the future. Only meaningful for an encoder/prefix module; the compiler warns when it sits on an autoregressive LM path, and `docs/PARAMETER_AUDIT.md` marks it `non_causal`. Its GPU numerics have not been measured separately (the CPU behavioural test covers it). |
| `Repeat.mod_scope='ffn_only'` (MoD on the FFN only) | The capacity and the routing mode are propagated to every `SwiGLU` of the block; attention stays dense. Selectable and badged `EXPERIMENTAL` in the inspector; the ledger charges one router per SwiGLU. Change of semantics vs `'block'` is covered structurally, not by a published benchmark. |
| `routing_mode='legacy'` (Mixture-of-Depths) | Kept only for explicit inference-time experimentation: the full-sequence top-k leaks future tokens during training, so it is migrated away when missing, refused by export/the Wind Tunnel when explicit, and only emitted behind `--allow-legacy-mod-inference` (every wrapper labelled `INFERENCE-ONLY`). `docs/LOOP_AND_MOD_SEMANTICS.md` §1. |
| Block-scope MoD (`mod_scope='block'`) bitwise prefix exactness | Mathematically causal (each token's gate is per-token), but the block inner attention is executed over a data-dependent number of gathered rows, so a future-token perturbation can change the prefix by ~1e-8 of GEMM rounding. The FFN-only default is bit-exact (`0.0`) via fixed-size chunk dispatch; the block-scope path is covered by the existing causal-equivalence tests at `atol=1e-5`, not by the `0.0` assertion. |

**Proxy-scale negative results (small-model disclaimer).**

代理规模结论：该负结果只描述训练效率在「当前代理规模」下的表现，本身不能否定完整架构（代理/完整 body 参数量见风洞结果面板）。

Proxy-scale caveat: a negative result describes training efficiency at that scale and does not by itself refute the full architecture (the proxy/full parameter ratio is shown in the Wind Tunnel results panel).

## Unsupported

| Capability | Behaviour |
|---|---|
| Full training resume after L3 conversion (optimizer/scheduler state) | `migrate_training_checkpoint()` raises `NotImplementedError` naming `param_groups`, `step`, `exp_avg`, `exp_avg_sq`. Model-only weights are supported. |
| Lossless SwiGLU/FFN materialization | Disabled in the UI with a reason: `d_ff = round(d_model × mult)` is not expressible in the current `$var` pool, so a converted FFN would be the wrong width. |
| A full symbolic expression system | Not implemented; parameters are scalars or `$vars`. |
| `MoD` as a standalone node | It exists in the registry but is a wrapper modifier (`Repeat.mod_capacity` / `SwiGLU.mod_capacity`), not an emittable node. Codegen refuses it. |
| `Add(mode="gated")` | Raises `NotImplementedError` and emits a lint error rather than approximating. |
| `Attention(mask_type="linear_attn")` (the legacy alias) | No longer a mask and never reinterpreted silently. On load (GUI `.loom`, `resolve_blueprint`, `export_blueprint`) it is **migrated** to `mechanism='linear'` + `mask_type='causal'` with a `warn` diagnostic naming the node/old value/replacement; the caller's blueprint is untouched (the migration runs on a copy) and a save persists it. A raw value that bypasses the loader is refused by the registry (`NOT_IMPLEMENTED`, with the replacement in the message) and by the exported `Attention.__init__`. |
| `mechanism='linear'` combined with a non-causal mask, cross attention or soft-capping | Refused with the parameter, value, supported value and reason (see `docs/LINEAR_ATTENTION.md`); never silently ignored. |
| Any unlisted value of a closed-set parameter | The same three-layer refusal (`NOT_IMPLEMENTED` in `weasellm/registry/capabilities.py`): unknown `mask_type`/`rope_mode`/`attn_mode`, `Chunk.method`, `Unchunk.method`, `Norm.type`, `Linear.quant`, `MathOp.op`, `Activation.fn`, `LearnableParam.init`, `Scan_Core.mode`, `Repeat.mod_scope`, the MoD `routing_mode`s and `Add.mode`. Previously each of these fell through an `else` branch (e.g. `MathOp(op='pow')` became `+`, `Scan_Core` ignored `mode`). |
| Enum values marked `UNEXPOSED` (`Chunk.method='mean_pool'`, `Unchunk.method='repeat'`) | Implemented and accepted (documented in `SPEC.md`) but deliberately not offered by the inspector; they exist only in hand-edited project JSON, and the audit report records them as `UNEXPOSED`. |
| Enum values marked `INEFFECTIVE` (`Chunk.pad_to_multiple`, `Unchunk.source_chunk`, `Repeat.param_scope`) | Accepted **silently** but never read by codegen: there is no compile-time warning and no diagnostics-panel entry, and the inspector shows no explanatory note (the old bilingual "kept for old projects only" note was removed as noise). The audit report still documents them, they are not rejected because older projects legitimately contain them, and the inspector renders them **read-only** so a user cannot edit a value that changes nothing. `tests/test_hardening.py` proves an old JSON/`.loom` blueprint carrying them still loads, exports and runs — including a deliberately **wrong** `source_chunk`, whose `orig_len` binding still comes from the structural Chunk/Unchunk pairing (`codegen._bind_chunk_unchunk`), not from the hand-typed name. |
| A deliberate non-causal operator (`Attention` / `SDPA_Core` `mask_type='bidirectional'`) in the Wind Tunnel | Design and export are allowed (with the compiler warning), but the Wind Tunnel is a next-token-prediction comparison and **refuses** such a project by default with the node/parameter/value/reason. Ticking **"Allow non-causal experiment"** runs it, writes `non_causal.label = "NON-CAUSAL"` (plus the reasons) to `last_run.json`, shows a red NON-CAUSAL banner in the results panel, prints `WITHHELD (NON-CAUSAL)` instead of a PPL, and sets `val_ppl: null` / `val_ppl_kind: "withheld_non_causal"` in the summary. |
| Changes to `Unchunk` semantics | Preserved as-is, including its deliberate one-chunk shift. |
| `value_residual` outside a loop | The anchor is threaded inside a Repeat stack (including a Repeat that is the body of a Loop controller, where the Repeat handles its subgraph anchor internally) and legacy repeated blocks. A per-pass-independent hybrid Loop body (`unique` components) or direct non-Repeat region nodes using `value_residual` are refused with a named codegen error instead of silently dropping the anchor. Otherwise the root forward discards it, so `lam_v` has no effect outside those supported shapes. Documented as a P2 finding, deliberately not changed in RC1. |
| Proxy GQA ratios that the proxy head count cannot express | Refused with `ProxyGQARatioError` (e.g. a 3:1 model with proxy `n_heads=4`). Set `proxy_scale.n_heads` to a multiple of the ratio's query term in the `.loom`, or change the original head counts; the proxy never silently regroups heads. There is no inspector widget for `proxy_scale` yet, so this currently means editing the project JSON. |
| Renaming a node id in the GUI | There is no rename widget; the acceptance harness renames blueprint ids directly and proves the generated numbers are invariant. |
| Deleting an unused subgraph in the GUI | Adding a `Repeat` always allocates a fresh block subgraph, so a project with three Repeats and two distinct blocks keeps one unused `block_N` (its class is emitted but never instantiated; ledger and real parameter counts are unaffected). No UI action removes it. |

## Unverified

| Capability | Status |
|---|---|
| Linux / macOS | Never run. Only Windows 11 has been tested. |
| Python 3.10 / 3.11 | Only 3.12 has been tested. |
| bf16 on sm_70 (V100) | WeaselLM's Wind-Tunnel dtype policy refuses bf16 on pre-Ampere hardware and falls back to fp16 with an explicit warning. The linear-attention *kernel* itself executed bf16 tensors on the V100 in torch 2.14.1+cu126 (finite, see `docs/GPU_LINEAR_ATTENTION.json`), so this line is about the benchmark policy, not the operator. |
| Linear attention on sm_75 / sm_80 / sm_90, MPS, fp8 and `S > 4096` | Executed on CPU, RTX 4070 (sm_89) and V100 (sm_70) only; every other device/sequence-length combination is unmeasured. `SPEC.md` / `docs/LINEAR_ATTENTION.md` say so. |
| Linear-attention training quality | The tests prove the operator, its gradients, causality and memory; no convergence or quality claim is made. |
| Gradient equivalence between native and materialized modules on GPU | The CPU suite covers gradients; the GPU gate covers forward logits only (the linear-attention GPU check *does* compare gradients, unlike the other mechanisms). |
| bf16 / fp8 numerical equivalence on GPU | Not measured. |
| Sliding-window behaviour at windows other than 64 and sequences other than 192 | Only `window=64`, `seq ∈ {64, 192}` are covered (plus the CPU behavioural check at `window=2`, `seq=5`). |
| Bidirectional (non-causal) attention on GPU | The mask is exercised on CPU by `tests/test_parameter_behaviour.py`; no GPU memory or numerics measurement exists for it. |
| Physically clicking a capability picker / reading its tooltip | The GUI option lists, badges and hidden-reason strings are unit-tested head-lessly; no real OS mouse hover over the tooltip was injected. |
| PHOTON text quality at scale | RC1 only proves the pipeline trains and generates; no capability claim is made. |
| Real mouse / keyboard acceptance of the five RC2 projects | The acceptance is callback-driven; physical drag, wheel zoom, rubber-band selection, native file-dialog clicks and real Tab keypresses were **not** injected. `docs/RC2_ACCEPTANCE.md` records the Callback-vs-manual split per project. |
| Full-scale (non-proxy) training of all five projects | The real-corpus matrix trains the proxy; the full 209 M llama was additionally run forward+backward on the RTX 4070 in a clean subprocess, but full 12-step training + resume was only measured on the proxies. |
| Physical double-click into the PHOTON local decoder (`block_2`) | Reached through `state.dive_into` after the L0 overview; the diagram payload was verified (`repeat_3 → layer 5`) but the physical click was not injected. |
| CUDA venv + `.deps` precedence | `.deps` ships `torch 2.15.0+cpu`; when `PYTHONPATH` starts with `.deps`, it shadows the CUDA venv. All CUDA runs put `.venv-cuda\Lib\site-packages` first. Documented in `scripts/rc2_handbuilt_acceptance.py::cuda_env`. |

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
