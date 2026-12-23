# Parameter Capability Audit

Every operator parameter of every node type, with the status of each value it
accepts. Generated from `weasellm/registry/capabilities.py` by
`scripts/render_parameter_audit.py`; `tests/test_capabilities.py` asserts that
this file, the compiler, the exported runtime and the GUI cannot drift apart.

The rule this table enforces: **no unimplemented, unsupported or invalid operator
configuration may silently degrade into another computation.** A value the
generated code does not honour is refused at compile time, refused again by the
exported module's own `__init__`, and never offered by the editor.

## Status summary

| Status | Rows | Meaning |
|---|---|---|
| `SUPPORTED` | 41 | implemented; changing the value provably changes the computation |
| `EXPERIMENTAL` | 3 | implemented and selectable, but the semantics/numerics may change |
| `NOT_IMPLEMENTED` | 23 | no implementation; rejected by the compiler, the runtime and the GUI |
| `UNEXPOSED` | 2 | implemented and accepted, deliberately not offered by the GUI |
| `INEFFECTIVE` | 3 | accepted silently but never read by codegen (legacy compatibility; no warning) |
| **capability rows** | **72** | audited enum-like values |

Closed value sets: **23** `(node type, parameter)` pairs across **13** node types; 49 explicitly enumerated values plus the `any other value` rows that close each set. `147` audit rows cover every parameter of the 26 registered node types.

## What each status does

| Status | Compiler | Exported `model.py` | Inspector |
|---|---|---|---|
| `SUPPORTED` | accepted | accepted | selectable |
| `EXPERIMENTAL` | accepted + warning | accepted | selectable, badged `[EXPERIMENTAL]` |
| `NOT_IMPLEMENTED` | **rejected** (`LintDiagnostic` error, export raises) | **`ValueError`** from `__init__` | **not selectable**, reason shown |
| `UNEXPOSED` | accepted | accepted | not offered (project-JSON only) |
| `INEFFECTIVE` | accepted silently (no warning) | accepted (no effect) | **read-only**, no note |

## Reading compatibility (`INEFFECTIVE` parameters)

`INEFFECTIVE` parameters are kept for **reading compatibility**: an older
project JSON or `.loom` may carry them, and it must still load, export and run
unchanged.  They are therefore *accepted silently* by the compiler (no warning
in the diagnostics panel) and by the exported `model.py`, and the editor renders
them **read-only** with no explanatory note, so old projects are not noisy while
a user still cannot edit a value that codegen never reads.

### `Chunk.pad_to_multiple`

The emitted `Chunk` always pads with `F.pad` to a multiple of `chunk_size`;
the flag is never read, so `False` does not disable padding.

### `Unchunk.source_chunk`

Advisory only.  The compiler binds every `Unchunk` to the `Chunk` it actually
unwinds **structurally**, from the DAG (LIFO under nesting, isolated across
parallel branches), via `codegen._bind_chunk_unchunk`.  The emitted
`orig_len=_orig_len_<chunk>` argument comes from that pairing, never from the
hand-typed name: `tests/test_hardening.py` sets a deliberately wrong
`source_chunk` (pointing at a chunk with a different captured length) and
shows that the model still binds and runs correctly.

### `Repeat` / `Loop` `param_scope`

Codegen never reads `param_scope`. On a non-loop Repeat, cross-layer sharing
is controlled by the subgraph nodes' `weight_binding` block (`repeat_shared`
= shared across expanded stack layers; `unique` = separate). Inside a Loop
body the Repeat layers are independent and across-pass sharing is owned by
the Loop node's `share_attention` / `share_ffn` / `share_norm` booleans
(default ON; OFF = per-pass copies, single-Repeat body only). Explicit body
`weight_binding` inside a Loop is rejected with a named diagnostic; old
b9e9eef/legacy blueprints that encoded across-pass sharing in body
`weight_binding` migrate to the Loop switches (warn) and lose the body
bindings. The Loop node is a pure controller (`x` -> `out`, `state`;
loop-control/sharing params only) and the looped region is graph wiring: a
`Loop:state` feedback edge into the body entry, an external initial edge
into that same entry, body nodes feeding `Loop:x`, and `Loop:out` downstream.
Repeat is the static expanded stack. Legacy body-owning Loop nodes and legacy
Repeat `share_weights` / `inner_layers` / `mode` migrate to Repeat(body) +
Loop(controller) (or a static Repeat) with warnings.

## Cross-parameter refusals

Some combinations are not a single-value question.  They are refused with the
parameter, the value, the supported value and the reason (never silently
ignored):

| Node type | When | Parameter | Must be | Why |
|---|---|---|---|---|
| `Attention` | `mechanism='linear'` | `mask_type` | `causal` | the chunked scan computes the causal prefix only (a sliding window or a bidirectional sum would be a different operator) |
| `Attention` | `mechanism='linear'` | `attn_mode` | `self` | a causal prefix scan needs the query and key/value streams to share one position axis; cross attention has no such axis |
| `Attention` | `mechanism='linear'` | `attn_softcap` | `0` | soft-capping is a softmax logit transform; linear attention has no logits |
| `SDPA_Core` | `mechanism='linear'` | `mask_type` | `causal` | the chunked scan computes the causal prefix only (a sliding window or a bidirectional sum would be a different operator) |
| `SDPA_Core` | `mechanism='linear'` | `attn_softcap` | `0` | soft-capping is a softmax logit transform; linear attention has no logits |

## Causality labelling

A module marked `non_causal` breaks token causality on purpose. The registry
marks it, the generated source labels it (`# NON-CAUSAL`), the module exposes
`is_causal = False`, and the compiler emits a **warning** (not an error) when
such a module sits on an autoregressive LM path (token embedding -> logits).

| Node type | Parameter | Value | Caveat |
|---|---|---|---|
| `Attention` | `mask_type` | `bidirectional` | Non-causal: a token can see the future. Only meaningful for an encoder or a prefix module outside the autoregressive LM path; the compiler warns when it sits on an LM path, and the emitted module exposes is_causal=False. |
| `SDPA_Core` | `mask_type` | `bidirectional` | Non-causal: only for encoder / prefix graphs. The compiler warns when the core is on an autoregressive LM path. |

Non-enum escape hatches that may also be non-causal:

- TensorWrangle: forward_code may implement any operator, including a non-causal one; it is an explicit escape hatch and cannot be audited statically.

## Every parameter, every value

`Default` is derived programmatically from `NODE_REGISTRY[type].default_params`
(a `$var` is resolved against `GlobalConfig`'s default), so the table cannot
drift from the registry's own defaults.

### `TokenEmbedding`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `vocab_size` | `(numeric/boolean)` | `SUPPORTED` | `$vocab_size` (= 32000) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `RMSNorm`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `eps` | `(numeric/boolean)` | `SUPPORTED` | 1e-06 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `Attention`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `attn_mode` | `self` | `SUPPORTED` | 'self' | Query, key and value are all projected from the same tensor 'x'. |
| `attn_mode` | `cross` | `SUPPORTED` | 'self' | Query comes from 'q'; key and value come from a separate 'kv' input. |
| `attn_mode` | `any other value` | `NOT_IMPLEMENTED` | 'self' | Only 'self' and 'cross' wiring exists; an unknown attn_mode used to be wired as self attention without a word. |
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `mask_type` | `causal` | `SUPPORTED` | 'causal' | Prefix-causal attention: token i attends to every j <= i (is_causal=True). |
| `mask_type` | `sliding_window` | `SUPPORTED` | 'causal' | Causal banded attention: token i attends to i-window_size <= j <= i. With a positive window it uses the O(T*W) chunked kernel, never a materialized [T, T] mask. |
| `mask_type` | `bidirectional` | `EXPERIMENTAL` | 'causal' | **NON-CAUSAL.** Full unmasked attention: every token attends to every other token (is_causal=False). **Caveat:** Non-causal: a token can see the future. Only meaningful for an encoder or a prefix module outside the autoregressive LM path; the compiler warns when it sits on an LM path, and the emitted module exposes is_causal=False. |
| `mask_type` | `linear_attn` | `NOT_IMPLEMENTED` | 'causal' | Deprecated alias, not a mask. The loader migrates it to mechanism='linear' + mask_type='causal' with a visible deprecation message; a bare value that reaches codegen is refused here instead of being reinterpreted. |
| `mask_type` | `any other value` | `NOT_IMPLEMENTED` | 'causal' | Only the enumerated masks are implemented; an unknown mask_type used to fall through to full (non-causal) attention. |
| `mechanism` | `sdpa` | `SUPPORTED` | 'sdpa' | Default: softmax attention through torch.nn.functional.scaled_product_attention (the O(T^2) kernel, causal or banded as mask_type says). |
| `mechanism` | `linear` | `SUPPORTED` | 'sdpa' | Causal linear attention with the ELU+1 feature map, computed as a chunked scan (intra-chunk via a small C x C triangle, inter-chunk via a running D x D state); per-token cost is O(D*head_dim), never O(S*D), and no S x S tensor is built. **Caveat:** Only mask_type='causal' (and attn_mode='self', attn_softcap=0) is implemented. The scan accumulates in fp32; bf16/fp16 only affect the projection matmuls. Verified on CPU (fp32/bf16/fp16), RTX 4070 sm_89 and V100 sm_70; sm_75/sm_80/sm_90/MPS and sequences longer than the tested 4096 are unverified. |
| `mechanism` | `any other value` | `NOT_IMPLEMENTED` | 'sdpa' | Only 'sdpa' and 'linear' exist; an unknown mechanism would otherwise fall through to whichever attention the else branch happens to implement. |
| `n_heads` | `(numeric/boolean)` | `SUPPORTED` | `$n_heads` (= 16) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `n_kv_heads` | `(numeric/boolean)` | `SUPPORTED` | `$n_kv_heads` (= 4) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `rope_mode` | `self` | `SUPPORTED` | 'self' | Rotary position embedding is applied to Q and K with the configured rope_base. |
| `rope_mode` | `none` | `SUPPORTED` | 'self' | No positional rotation (a separate L3 RoPE node may apply it); the attention is otherwise unchanged. |
| `rope_mode` | `any other value` | `NOT_IMPLEMENTED` | 'self' | Only 'self' and 'none' exist; an unknown rope_mode used to disable RoPE silently. |
| `window_size` | `(numeric/boolean)` | `SUPPORTED` | 512 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `MLA`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `kv_lora_rank` | `(numeric/boolean)` | `SUPPORTED` | 128 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `n_heads` | `(numeric/boolean)` | `SUPPORTED` | `$n_heads` (= 16) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `q_lora_rank` | `(numeric/boolean)` | `SUPPORTED` | 128 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `qk_nope_head_dim` | `(numeric/boolean)` | `SUPPORTED` | 48 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `qk_rope_head_dim` | `(numeric/boolean)` | `SUPPORTED` | 16 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `rope_base` | `(numeric/boolean)` | `SUPPORTED` | 10000.0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `v_head_dim` | `(numeric/boolean)` | `SUPPORTED` | 64 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `SwiGLU`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `mod_capacity` | `(numeric/boolean)` | `SUPPORTED` | 1.0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `mult` | `(numeric/boolean)` | `SUPPORTED` | 2.6667 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `routing_mode` | `legacy` | `SUPPORTED` | 'causal_threshold' | MoD router on the FFN: static top-k over the whole sequence in training, EMA threshold in eval. Leaks future tokens during training (the top-k ranks every token, including future ones); refused by export/Wind Tunnel. **Caveat:** Not causal in training: the router ranks all T tokens before selecting, so an earlier token's gate depends on later tokens. Inference-time experimentation only; export and the Wind Tunnel refuse it with the node/param/value named. |
| `routing_mode` | `causal_threshold` | `SUPPORTED` | 'causal_threshold' | MoD router on the FFN: per-token causal threshold, no top-k. Default; strictly causal on a training path. |
| `routing_mode` | `any other value` | `NOT_IMPLEMENTED` | 'causal_threshold' | Only 'legacy' and 'causal_threshold' exist; any other value behaved as causal_threshold silently. |

### `MoE`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `mult` | `(numeric/boolean)` | `SUPPORTED` | 2.6667 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `num_experts` | `(numeric/boolean)` | `SUPPORTED` | 8 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `top_k` | `(numeric/boolean)` | `SUPPORTED` | 2 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `Linear`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `bias` | `(numeric/boolean)` | `SUPPORTED` | False | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `in_dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `out_dim` | `(numeric/boolean)` | `SUPPORTED` | `$vocab_size` (= 32000) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `quant` | `fp16` | `SUPPORTED` | 'fp16' | Plain nn.Linear; the dtype is decided by the training profile. |
| `quant` | `int158` | `SUPPORTED` | 'fp16' | BitLinear: ternary weights (+-1, 0) with a straight-through estimator (BitNet b1.58); the computation, not only the storage, changes. |
| `quant` | `any other value` | `NOT_IMPLEMENTED` | 'fp16' | Only 'fp16' and 'int158' exist; any other value used to emit a plain nn.Linear. |
| `tie_to` | `(numeric/boolean)` | `SUPPORTED` | '' | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `tie_weights` | `(numeric/boolean)` | `SUPPORTED` | False | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `Add`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `mode` | `add` | `SUPPORTED` | 'add' | Plain elementwise residual add (no parameters). |
| `mode` | `weighted` | `SUPPORTED` | 'add' | a + alpha * b with one learnable scalar alpha. |
| `mode` | `gated` | `NOT_IMPLEMENTED` | 'add' | The emitted AddComb raises NotImplementedError and the collector emits a lint error; it is never approximated by a plain add. |
| `mode` | `any other value` | `NOT_IMPLEMENTED` | 'add' | Only 'add' and 'weighted' are implemented; any other value used to become a plain add silently. |

### `Repeat`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `mod_capacity` | `(numeric/boolean)` | `SUPPORTED` | 1.0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `mod_scope` | `block` | `SUPPORTED` | 'block' | Wrap the repeated block in MoDWrapper: token routing over attention + FFN. |
| `mod_scope` | `ffn_only` | `EXPERIMENTAL` | 'block' | The capacity is propagated to every SwiGLU of the subgraph; attention stays dense. **Caveat:** Only FFN tokens are routed; the ledger charges one router per SwiGLU. Prefer this over 'block' when strict RoPE position preservation matters. |
| `mod_scope` | `any other value` | `NOT_IMPLEMENTED` | 'block' | Only 'block' and 'ffn_only' exist; any other value emitted no MoD wrapper at all (a silent no-op). |
| `param_scope` | `any other value` | `INEFFECTIVE` | 'per_layer' | Codegen never reads param_scope: on a non-loop Repeat, cross-layer sharing is controlled by the subgraph nodes' weight_binding (repeat_shared/group_shared/explicit). Inside a Loop body, across-pass sharing is Loop-owned via share_attention/share_ffn/share_norm and body weight_binding is rejected (legacy b9e9eef bindings migrate to those switches). |
| `routing_mode` | `legacy` | `SUPPORTED` | 'causal_threshold' | Training uses a static top-k over the whole sequence; eval uses the EMA threshold. The top-k is computed from every token's score, so future tokens decide which earlier tokens are processed: training-time leakage, refused by export/Wind Tunnel. **Caveat:** Not causal in training: the router ranks all 40 (or T) tokens before selecting, so token i's gate depends on tokens > i (measured prefix-logit error 0.412273 vs 8.05e-7 for causal_threshold). Kept only for explicit, labelled inference-time experimentation; generate_pytorch/export refuse it on a training path. |
| `routing_mode` | `causal_threshold` | `SUPPORTED` | 'causal_threshold' | Every token whose score exceeds the causal EMA threshold is processed (no top-k). This is the default: each token's gate depends on that token only, so the MoD wrapper is strictly causal on a training path. |
| `routing_mode` | `any other value` | `NOT_IMPLEMENTED` | 'causal_threshold' | Only 'legacy' and 'causal_threshold' exist; any other value behaved as causal_threshold silently. |
| `scalable` | `(numeric/boolean)` | `SUPPORTED` | True | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `subgraph` | `(numeric/boolean)` | `SUPPORTED` | '' | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `times` | `(numeric/boolean)` | `SUPPORTED` | `$n_layers` (= 16) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `mode` | `loop` | `SUPPORTED` | (not a registry default) | Legacy Repeat-as-loop semantics (body_layers blocks executed times passes, per-component repeat_shared/unique across passes). Migration rewrites a loop-mode Repeat into Repeat(body) + Loop(controller) with feedback wiring and moves across-pass sharing to the Loop's share_attention/share_ffn/share_norm switches (body weight_binding removed; Repeat layers independent). Direct legacy Repeat loop semantics remain readable for un-migrated projects. |
| `mode` | `stack` | `SUPPORTED` | (not a registry default) | Static expanded stack of times independent layers (non-loop); repeat_shared shares a component across the expanded layers. |
| `mode` | `any other value` | `NOT_IMPLEMENTED` | (not a registry default) | Only 'loop' and 'stack' exist. |

### `Loop`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `bptt_steps` | `(numeric/boolean)` | `SUPPORTED` | 0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `dynamic_t` | `(numeric/boolean)` | `SUPPORTED` | False | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `loop_norm` | `(numeric/boolean)` | `SUPPORTED` | False | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `share_attention` | `(numeric/boolean)` | `SUPPORTED` | True | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `share_ffn` | `(numeric/boolean)` | `SUPPORTED` | True | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `share_norm` | `(numeric/boolean)` | `SUPPORTED` | True | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `t_max` | `(numeric/boolean)` | `SUPPORTED` | 8 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `t_mean` | `(numeric/boolean)` | `SUPPORTED` | 4.0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `t_min` | `(numeric/boolean)` | `SUPPORTED` | 1 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `times` | `(numeric/boolean)` | `SUPPORTED` | 2 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `Chunk`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `chunk_size` | `(numeric/boolean)` | `SUPPORTED` | 4 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `in_dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `method` | `concat_proj` | `SUPPORTED` | 'concat_proj' | Concatenate the k token vectors of a chunk and project k*in_dim -> out_dim. |
| `method` | `mean_pool` | `UNEXPOSED` | 'concat_proj' | Masked mean-pool the k token vectors, then project in_dim -> out_dim (documented in SPEC.md, but the inspector does not offer it). |
| `method` | `any other value` | `NOT_IMPLEMENTED` | 'concat_proj' | Only 'concat_proj' and 'mean_pool' are implemented; any other string used to fall through to the masked mean-pool branch. |
| `out_dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `pad_to_multiple` | `any other value` | `INEFFECTIVE` | True | The emitted Chunk always pads with F.pad to a multiple of chunk_size; the flag is never read, so False does not disable padding. |

### `Unchunk`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `chunk_size` | `(numeric/boolean)` | `SUPPORTED` | 4 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `in_dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `intra_chunk_ar` | `(numeric/boolean)` | `SUPPORTED` | False | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `method` | `linear_split` | `SUPPORTED` | 'linear_split' | One projection in_dim -> k*out_dim, reshaped into the k slots of the chunk. |
| `method` | `repeat` | `UNEXPOSED` | 'linear_split' | Project once in_dim -> out_dim and broadcast the same vector to every slot (documented in SPEC.md, but the inspector does not offer it). |
| `method` | `any other value` | `NOT_IMPLEMENTED` | 'linear_split' | Only 'linear_split' and 'repeat' are implemented; any other string used to fall through to the repeat (broadcast) branch. |
| `out_dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `source_chunk` | `any other value` | `INEFFECTIVE` | '' | Advisory only: the compiler binds each Unchunk to the Chunk it unwinds, structurally from the DAG (LIFO under nesting), never from this name. |

### `Split`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | -1 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `sizes` | `(numeric/boolean)` | `SUPPORTED` | [2, 2] | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `Concat`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | -1 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `num_inputs` | `(numeric/boolean)` | `SUPPORTED` | 2 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `Reshape`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `shape_expr` | `(numeric/boolean)` | `SUPPORTED` | '[B, S, n_heads, -1]' | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `Permute`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dims` | `(numeric/boolean)` | `SUPPORTED` | [0, 2, 1, 3] | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `MathOp`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `op` | `add` | `SUPPORTED` | 'add' | a + b. |
| `op` | `sub` | `SUPPORTED` | 'add' | a - b. |
| `op` | `mul` | `SUPPORTED` | 'add' | a * b. |
| `op` | `div` | `SUPPORTED` | 'add' | a / b. |
| `op` | `any other value` | `NOT_IMPLEMENTED` | 'add' | Only add/sub/mul/div exist; an unknown op used to become '+' silently. |

### `Activation`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `fn` | `silu` | `SUPPORTED` | 'silu' | F.silu(x) (SiLU / swish). |
| `fn` | `gelu` | `SUPPORTED` | 'silu' | F.gelu(x) (exact GELU). |
| `fn` | `sigmoid` | `SUPPORTED` | 'silu' | F.sigmoid(x). |
| `fn` | `softmax` | `SUPPORTED` | 'silu' | F.softmax(x, dim=-1). |
| `fn` | `any other value` | `NOT_IMPLEMENTED` | 'silu' | Only siLU/gelu/sigmoid/softmax are implemented; any other name emitted an F.<name> call that fails at runtime instead of being rejected. |

### `Norm`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `type` | `rmsnorm` | `SUPPORTED` | 'rmsnorm' | RMSNorm (dim weights, no mean subtraction). |
| `type` | `layernorm` | `SUPPORTED` | 'rmsnorm' | nn.LayerNorm (2*dim weights and biases, mean and variance). |
| `type` | `any other value` | `NOT_IMPLEMENTED` | 'rmsnorm' | Only 'rmsnorm' and 'layernorm' are implemented; any other value used to emit RMSNorm silently. |

### `RoPE`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `n_heads` | `(numeric/boolean)` | `SUPPORTED` | 1 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `rope_base` | `(numeric/boolean)` | `SUPPORTED` | 10000.0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `LearnableParam`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `init` | `ones` | `SUPPORTED` | 'ones' | The parameter is initialized to ones. |
| `init` | `zeros` | `SUPPORTED` | 'ones' | The parameter is initialized to zeros. |
| `init` | `normal` | `SUPPORTED` | 'ones' | The parameter is initialized to N(0, 0.02^2). |
| `init` | `any other value` | `NOT_IMPLEMENTED` | 'ones' | Only ones/zeros/normal exist; any other value used to initialize to ones silently. |
| `shape` | `(numeric/boolean)` | `SUPPORTED` | [1] | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `SDPA_Core`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `mask_type` | `causal` | `SUPPORTED` | 'causal' | Prefix-causal masked SDPA (is_causal=True). |
| `mask_type` | `sliding_window` | `SUPPORTED` | 'causal' | Causal banded SDPA using the same O(T*W) chunked kernel as Attention. |
| `mask_type` | `bidirectional` | `EXPERIMENTAL` | 'causal' | **NON-CAUSAL.** Full unmasked SDPA (is_causal=False). **Caveat:** Non-causal: only for encoder / prefix graphs. The compiler warns when the core is on an autoregressive LM path. |
| `mask_type` | `linear_attn` | `NOT_IMPLEMENTED` | 'causal' | Deprecated alias, not a mask. The loader migrates it to mechanism='linear' + mask_type='causal' with a visible deprecation message; a bare value that reaches codegen is refused here instead of being reinterpreted. |
| `mask_type` | `any other value` | `NOT_IMPLEMENTED` | 'causal' | Only the enumerated masks are implemented; an unknown value used to become non-causal full attention. |
| `mechanism` | `sdpa` | `SUPPORTED` | 'sdpa' | Default: softmax attention through torch.nn.functional.scaled_dot_product_attention. |
| `mechanism` | `linear` | `SUPPORTED` | 'sdpa' | Causal linear attention with the ELU+1 feature map, chunked scan, O(D*head_dim) per token; q/k/v must cover the same sequence length. **Caveat:** Only mask_type='causal' (and attn_softcap=0) is implemented; the scan accumulates in fp32. Verified on CPU (fp32/bf16/fp16), RTX 4070 sm_89 and V100 sm_70; sm_75/sm_80/sm_90/MPS and sequences longer than the tested 4096 are unverified. |
| `mechanism` | `any other value` | `NOT_IMPLEMENTED` | 'sdpa' | Only 'sdpa' and 'linear' exist; an unknown mechanism would otherwise fall through to softmax attention silently. |
| `scale` | `(numeric/boolean)` | `SUPPORTED` | 0.0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `window_size` | `(numeric/boolean)` | `SUPPORTED` | 512 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `rope_mode` | `none` | `SUPPORTED` | (not a registry default) | Default: the L3 graph applies RoPE itself (e.g. an explicit RoPE node). |
| `rope_mode` | `self` | `SUPPORTED` | (not a registry default) | The core builds its own RotaryEmbedding and rotates Q/K. |
| `rope_mode` | `any other value` | `NOT_IMPLEMENTED` | (not a registry default) | Only 'none' and 'self' exist; an unknown rope_mode used to disable RoPE silently. |

### `Scan_Core`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `mode` | `linear_decay` | `SUPPORTED` | 'linear_decay' | Chunkwise fp32 causal linear scan with a sigmoid-bounded decay. |
| `mode` | `any other value` | `NOT_IMPLEMENTED` | 'linear_decay' | The emitted Scan_Core.forward ignores 'mode'; only linear_decay is implemented, so any other value used to run linear_decay without a word. |

### `TensorWrangle`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `forward_code` | `(numeric/boolean)` | `SUPPORTED` | 'out = self.lam * x' | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `init_code` | `(numeric/boolean)` | `SUPPORTED` | 'self.lam = nn.Parameter(torch.tensor(0.8))' | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `inputs` | `(numeric/boolean)` | `SUPPORTED` | ['x'] | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `label` | `(numeric/boolean)` | `SUPPORTED` | '自定义张量算子 (Wrangle)' | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `output_shapes` | `(numeric/boolean)` | `SUPPORTED` | {'out': 'same_as(x)'} | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `outputs` | `(numeric/boolean)` | `SUPPORTED` | ['out'] | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `MTP`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `num_extra_heads` | `(numeric/boolean)` | `SUPPORTED` | 2 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `vocab_size` | `(numeric/boolean)` | `SUPPORTED` | `$vocab_size` (= 32000) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `weight` | `(numeric/boolean)` | `SUPPORTED` | 0.0 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

### `MoD`

| Parameter | Value | Status | Default | Reason |
|---|---|---|---|---|
| `capacity` | `(numeric/boolean)` | `SUPPORTED` | 0.5 | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `dim` | `(numeric/boolean)` | `SUPPORTED` | `$d_model` (= 1024) | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `residual_inner` | `(numeric/boolean)` | `SUPPORTED` | True | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |
| `routing_mode` | `(numeric/boolean)` | `SUPPORTED` | 'causal_threshold' | Open value (number/string/boolean/structure), no closed set: validated by this node's validate_config handler. |

## Node types without a closed value set

Listed so that "no enum" is never mistaken for "not audited". These
parameters are numbers, booleans or structural expressions and are validated
by the node's own `validate_config` handler.

| Node type | What is validated instead |
|---|---|
| `TokenEmbedding` | vocab_size/dim are numeric ($vars); positivity checked. |
| `RMSNorm` | dim/eps are numeric; eps is forwarded to RMSNorm. |
| `Attention` | dim/n_heads/n_kv_heads/window_size/rope_base/attn_softcap/lambda_init are numeric/boolean; mask_type/mechanism/attn_mode/rope_mode are closed sets above. |
| `MLA` | All parameters are dimensions/ranks (kv_lora_rank, q_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim, rope_base); _mla_validate_config checks positivity. There is no MLA_Latent node type in this build: the latent path is MLA's absorbed KV cache, not a separate operator/parameter. |
| `SwiGLU` | dim/mult/mod_capacity are numeric; routing_mode is a closed set above. |
| `MoE` | Routing is data-dependent, not an enum: top_k/num_experts are numeric and _moe_validate_config enforces 0 < top_k <= num_experts; the router is the learned gate. tests/test_parameter_behaviour.py proves top_k changes the expert assignment. |
| `Linear` | in_dim/out_dim/bias/tie_weights/tie_to are numeric/boolean (validated by _linear_validate_config and the weight-binding plan); quant is a closed set above. |
| `Add` | mode is a closed set above. |
| `Repeat` | subgraph/times/loop_norm/dynamic_t/bptt_steps/t_mean/t_min/t_max are numeric or boolean; mode ('loop' \| 'stack') is a legacy field kept for reading; mod_scope/routing_mode/param_scope are closed sets above. Repeat is the static expanded stack; legacy loop fields migrate to Repeat(body) + Loop(controller) with feedback wiring and Loop-owned share_* switches (or a static Repeat). Repeat weight_binding is the non-loop cross-layer mechanism, not across-pass sharing. |
| `Loop` | Pure loop controller: times/loop_norm/dynamic_t/bptt_steps/t_mean/t_min/t_max are numeric or boolean; share_attention/share_ffn/share_norm are booleans (default True = reuse the component across passes; False = per-pass copies, single-Repeat body only). The looped region is graph wiring (Loop:state feedback edge + external initial edge + body nodes feeding Loop:x); the Loop node owns no subgraph/body_layers and no MoD params. Across-pass sharing is Loop-owned; body Repeat layers stay independent and explicit body weight_binding inside a Loop is rejected (legacy bindings migrate to the Loop switches). |
| `Chunk` | chunk_size/in_dim/out_dim are numeric; method/pad_to_multiple are above. |
| `Unchunk` | chunk_size/in_dim/out_dim/intra_chunk_ar are numeric/boolean; method/source_chunk are above. |
| `Split` | dim/sizes are structural (validated by the DAG/shape inference). |
| `Concat` | dim/num_inputs/n_heads are structural. |
| `Reshape` | shape_expr is an L3 annotation; the emitted forward is a contiguous() view and the real reshape is expressed by the graph's edges. |
| `Permute` | dims is a tuple of integers applied directly. |
| `MathOp` | op is a closed set above. |
| `Activation` | fn is a closed set above. |
| `Norm` | type is a closed set above; dim is numeric. |
| `RoPE` | n_heads/rope_base are numeric. |
| `LearnableParam` | shape is numeric; init is a closed set above. |
| `SDPA_Core` | scale/n_heads/n_kv_heads/window_size/qk_norm/attn_softcap/value_residual/lambda_init/dim/rope_base are numeric/boolean; mask_type, mechanism and rope_mode are closed sets above. |
| `Scan_Core` | mode is a closed set above; chunk_size/decay_min are not exposed. |
| `TensorWrangle` | init_code/forward_code are arbitrary Python (escape hatch); inputs/outputs/output_shapes are structural. Nothing here is silently substituted: the code is emitted verbatim and any error surfaces at run time. |
| `MTP` | num_extra_heads/weight are numeric; weight <= 0 disables the heads (documented, and the emitted module is not instantiated at all). |
| `MoD` | Wrapper modifier only (not in schema.NodeType, not emittable): realised through Repeat.mod_capacity / SwiGLU.mod_capacity and mod_scope/routing_mode above. |
