# P0 Graph Semantic Integrity — Audit & Repair Report

Status: Phase 1–4 landed, Phase 5 verification green. Date: 2026-12-12.
Scope: no compiler math change, no `.loom` schema change, no UI redesign.

## 1. What the audit found

The PHOTON L3 audit (read-only) established that the L3 **view** was not a view:

| # | Finding | Severity |
|---|---|---|
| 1 | `state.ensure_l3_graph` fabricated a generic Attention template on first dive | P0 |
| 2 | The template was **written into** `blueprint.l3_graphs`, so merely browsing L3 rewrote the export: `codegen` emitted `L3Module_Attn()` instead of the real `Attention(...)` | P0 |
| 3 | L3 keys were bare node ids, so one `attn` entry replaced all 34 attention modules (both `llama_block` and `local_dec_block`) | P0 |
| 4 | `local_dec`'s `sliding_window`/`window_size=64` silently became full causal after a browse | P0 |
| 5 | A demo `TensorWrangle` was auto-inserted; its parameters were not counted by the ledger | P1 |
| 6 | Ledger reported 432,388,096 while the emitted model had 432,388,130 | P1 |
| 7 | `KV cache` charged full context for sliding-window attention with no diagnostic | P2 |
| 8 | `Chunk.pad_to_multiple` and `Unchunk.source_chunk` are displayed but inert | P2 |
| 9 | `photon_mod_loop` failed bit-exact causality (≈2e-6) — root cause was `MoDWrapper`'s variable-length token gather, **not** attention | P1 |

Two claims came back clean and were verified, not assumed: RoPE / head reshape / GQA / causal mask **are** genuinely emitted, and the chunked sliding-window kernel matches a dense reference to 2.1e-07.

## 2. What changed

### Phase 1 — browsing is read-only
`weasellm/ui/state.py`

- `derive_l3_preview(subgraph_id, node_id)` builds a **fresh, non-persisted** L3 graph. It inherits the real module's `mask_type`, `window_size`, `rope_mode`, `rope_base`, `n_heads`/`n_kv_heads` (GQA, `$kv_dim`), `dim`, `attn_softcap`, `qk_norm`, `value_residual`, `lambda_init`. No `TensorWrangle` is invented and no mask/window default is hardcoded (fallback `causal`/0 only when the param is absent).
- `ensure_l3_graph()` is kept as a deprecated wrapper that returns a stored graph or a cached preview and **never mutates** the blueprint.
- Previews are hash-stamped (`blueprint_hash`) so any blueprint edit invalidates them; preview edits are **drafts** until conversion.

### Phase 2 — explicit materialization
- `materialize_l3_graph(subgraph_id, node_id)` is the **only** writer to `blueprint.l3_graphs`. It pushes undo, writes exactly the qualified key, and leaves other/custom/legacy keys untouched.
- UI: the L3 toolbar shows the module state (`native` → `derived` → `custom`) and a **转换为可编辑子图 / Convert to Editable** action. Conversion is gated to module types whose decomposition is currently parameter-equivalent (Attention). SwiGLU conversion is disabled with an explicit reason: `d_model * mult` is not expressible in the `$var` pool yet, so a converted FFN would be 64 wide instead of the native 171.
- `state.view_blueprint()` injects the active preview into a throw-away copy for rendering; `app.py` renders L3, Fit All, Frame Selected and the dogfood tour through it, so the canvas, the camera and the report all agree with what is on screen.

### Phase 3 — scoped node identity
`weasellm/registry/nodes.py` (new) + `weasellm/compiler/codegen.py`

- Canonical key: `"{subgraph_id}.{node_id}"`. Root nodes keep the bare id.
- `resolve_l3_override_key` / `l3_scope_owners` are shared by **codegen and the resource ledger**, so the two can no longer drift.
- Legacy bare keys are honoured only while a single scope owns that id; otherwise they are ignored and the generated `model.py` header carries `# WARNING: bare L3 key 'attn' ignored (ambiguous across ...)`.
- Result: overriding `llama_block.attn` leaves `local_dec_block.attn` at `sliding_window`/64 (11 occurrences of the windowed kernel remain in the emitted code).

### Phase 4 — resource accounting
`weasellm/compiler/shape_infer.py`

- `TensorWrangle` parameters are parsed from `init_code` with `ast` (`nn.Parameter(torch.tensor(<literal>))`, `torch.randn/zeros/ones/empty/full(<int dims>)`), scaled by `param_mult`, and counted both for directly visited wrangles and for wrangles inside an L3 override. Unresolvable shapes fall back to 1 per `nn.Parameter(` **and emit a warn** rather than silently under-counting.
- Sliding-window KV: the legacy `kv_cache_32k_gb` / `kv_cache_128k_gb` numbers are deliberately **unchanged** (no rolling cache exists), but a warn is emitted and two informational fields are added: `attn_window_tokens` (64 for PHOTON) and `kv_cache_effective_32k_gb` / `kv_cache_effective_128k_gb` (hypothetical rolling-cache bytes, `min(context, window)`).
- Inert parameters are labelled once per definition: `Chunk.pad_to_multiple is always enabled (parameter is inert)` and `Unchunk.source_chunk only wires orig_len; it is not emitted as a constructor argument`.

### Phase 2b — `SDPA_Core` fidelity (so conversion is *lossless*)

`weasellm/compiler/codegen.py`

The derived preview passes every semantic parameter into `SDPA_Core`, but `SDPA_Core` used to ignore them, so a converted module was NOT equivalent to the native one (measured: `window_size` Δ≈5.8e-4, `qk_norm` Δ≈0.22 plus 4 missing weights, `attn_softcap` Δ≈6.2e-4, `value_residual` losing 2 `lam_v` weights). Fixed:

- One shared `_sliding_window_causal_sdpa(q, k, v, window, scale=None)` O(T·W) helper is now the **single** implementation of the window math; both `Attention` and `SDPA_Core` call it.
- `SDPA_Core` honours `window_size`, `qk_norm` (RMSNorm over `head_dim` before RoPE), `attn_softcap` (tanh cap, same math as `Attention`), `value_residual`/`lambda_init`, and receives `dim`/`rope_base` for exact RoPE parity. Signature: `forward(q, k, v, v_anchor=None, return_v=False)`.
- Value-residual anchors are threaded through L3 modules, subgraphs and `Repeat`; a materialized override that would silently drop `value_residual=True` now raises `ValueError` instead of emitting a different model.
- Acceptance (fp32, seq 192, window 64, dim 256 / 4 heads / 2 KV), native `Attention` vs materialized `L3Module`, for `causal` and `sliding_window` × `qk_norm=True` × `attn_softcap=30.0` × VR on/off: **max|Δout| = 0.000e+00**, **max|Δv_anchor| = 0.000e+00** (bit-identical, far inside the 1e-6 budget). Full-model native vs materialized logits: 0.0. A looped `share_weights` model still matches exactly while perturbing `sdpa.lam_v` moves its logits by 0.32, proving the anchor is live.

### Phase 5 — numerical verification
`tests/test_photon_numerics_fp64.py`

- Both PHOTON variants are cast to `float64`; perturbing the last token leaves `logits[:, :-1]` **bit-identical (max|Δ| = 0.0)** while the last position moves by ≈0.10–0.13. The earlier ≈2e-6 residue in `photon_mod_loop` was float32 reduction order inside `MoDWrapper`'s variable-length gather; in fp64 it is exactly 0. No future-token leakage exists.
- Native vs explicitly materialized L3: logits and gradients `max|Δ| = 0`; `state_dict` reload reports `missing=[] unexpected=[]`.

## 3. Mandatory regression tests

| Item | Test |
|---|---|
| Blueprint hash unchanged across L3 browse | `test_l3_semantics.py::test_browsing_l3_does_not_mutate_blueprint[llama|photon|photon_mod_loop]` |
| Local decoder window survives a browse | `test_local_decoder_sliding_window_survives_l3_browse` |
| Override is subgraph-scoped | `test_l3_override_is_subgraph_scoped` |
| Derived preview inherits params, no wrangle | `test_derived_preview_inherits_real_params_and_has_no_wrangle` |
| Convert → same outputs & grads | `test_materialize_preserves_outputs_and_gradients` |
| Static params == real dedup params | `test_static_params_match_real_params_after_materialize` |
| Old `.loom` / checkpoint compat | `test_old_loom_and_checkpoint_compat` |
| FP64 causality (both presets) | `test_photon_numerics_fp64.py` |
| Browse ×3 + save + reload + export ×2 stable | `test_repeat_browse_save_load_export_stable` |

These tests are mutation-checked, not vacuous: making `derive_l3_preview` persist again fails the purity test; materializing `local_dec_block.attn` fails the window test; a one-field semantic edit changes `blueprint_hash`; before the accounting fix the ledger delta was exactly −264 (8 instances × 33 params).

## 4. Known limits (explicitly not silently tolerated)

- **SwiGLU conversion** is disabled in the UI until `d_ff = round(d_model * mult)` is expressible (`$ffn_dim` / `Linear.mult`); a converted FFN is currently 64 wide vs the native 171.
- **Structural edits inside a custom L3 graph** (adding/removing a `Linear`) are not re-counted by the ledger; only additive tensors (`TensorWrangle`, `LearnableParam`) are. Derived graphs are exact because they are parameter-equivalent.
- **KV cache for an overridden attention** is charged as native (conservative); the effective-window figure is informational.
- **`Unchunk` one-chunk shift** is unchanged and documented: perturbing chunk *g* affects only chunk *g+1*, so the intra-chunk "reconstruction" objective is in fact a next-chunk predictor. This was deliberately left alone (Phase 5 forbids changing PHOTON math without a dedicated bug proof).
- **Checkpoint key rename on conversion**: parameters nested in `SDPA_Core` move one level down (`attn.lam_v` → `attn.sdpa.lam_v`, `attn.q_norm/k_norm.weight` → `attn.sdpa.*`). Values map 1:1, but a `strict=True` load of an old native checkpoint will report those keys as missing/unexpected; q/k/v/o keys are unchanged.
- **`SDPA_Core` has no `count_params`**: a hand-written L3 graph that sets `qk_norm`/`value_residual` on `SDPA_Core` is under-counted by the static ledger (derived graphs stay exact because the ledger charges the overridden native module).
- **`photon_mod_loop` prefix reuse** is not bit-exact in float32 (float reduction order in the MoD gather); it is exact in float64.
