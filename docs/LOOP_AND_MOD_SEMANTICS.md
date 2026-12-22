# Loop Depth, MoD Causality and MoE Gating — Semantics Reference

This document is the normative reference for three quantities that used to be implicit
(or wrong) in the compiler, the exported model and the Wind Tunnel:

1. Mixture-of-Depths (MoD) routing semantics and causality;
2. Mixture-of-Experts (MoE) gate semantics for `top_k = 1` vs `top_k > 1`;
3. loop depth: physical depth (物理深度) vs execution passes (执行遍数), unique
   parameter count (唯一参数量), execution FLOPs (执行 FLOPs).

It also records the per-layer MoD capacity caveat and the runtime-version check.

---

## 1. Mixture-of-Depths routing

`Repeat.mod_capacity < 1` (block scope) or `SwiGLU.mod_capacity < 1` (via
`Repeat.mod_scope = "ffn_only"`) wraps the inner module in `MoDWrapper`. The wrapper
computes `score = sigmoid(router(x))` per token and routes by one of two modes:

| `routing_mode` | Training | Eval / generation | Causal? |
|---|---|---|---|
| `causal_threshold` **(default)** | each token is gated independently: `sigmoid(router(x_t)) >= ema_threshold` | same per-token threshold | **yes** — token `t` never depends on a token `> t` |
| `legacy` | top-k over the **whole sequence** (k = `capacity * T`), then the selected tokens are processed | EMA threshold | **no** — the ranking sees future tokens, so future tokens decide which earlier tokens are processed |

`legacy` therefore leaks future tokens during training. The reviewer measured a
prefix-logit error of **0.412273** with `legacy` versus **8.05e-7** with
`causal_threshold` on a 40-token input whose last token was perturbed.

### 1.1 What the product does about it

* **Registry / codegen default:** `routing_mode = "causal_threshold"` everywhere
  (`DEFAULT_MOD_ROUTING_MODE` in `weasellm/registry/capabilities.py`). Codegen always
  emits the argument explicitly — `MoDWrapper(..., routing_mode='causal_threshold')` —
  so an exported `model.py` names the mode it runs instead of relying on a distant
  default. For `mod_scope = "ffn_only"`, the `Repeat`'s `routing_mode` is propagated to
  every `SwiGLU` wrapper it schedules.
* **Migration (visible, never silent):** an old blueprint whose MoD node has no
  `routing_mode` is migrated to `causal_threshold` with a `warn` diagnostic that names
  the node, the old implicit value and the leak. An *explicit* `legacy` value is not
  rewritten; it gets a warning and the refusals below.
* **Export / Wind Tunnel refusal:** `export_blueprint` and `bench.py` are training
  paths, so they refuse `routing_mode='legacy'` with the node, parameter, value and
  reason (e.g. `Repeat 'layers': routing_mode='legacy' ... training-time leakage`). The
  Wind Tunnel is refused in the GUI before a subprocess starts (`AppState.wind_tunnel_blocker`).
* **Inference-only escape hatch:** `weasellm build --allow-legacy-mod-inference`
  (`generate_pytorch(..., allow_legacy_mod=True)`) emits the bundle with every legacy
  wrapper labelled `# INFERENCE-ONLY: ...` in the source; such a bundle must not be
  trained.

### 1.2 Bitwise causality

With `causal_threshold`, the FFN-only MoD dispatch gathers the selected tokens in
**fixed-size chunks** (`_MOD_TOKEN_CHUNK = 32`). A future token is always appended at
the end of the sorted selection, so every earlier token keeps the same tensor shape and
the same chunk slot; earlier logits are therefore **exactly** unchanged (`0.0`, not
`1e-8` rounding noise) when a later token changes. The leakage regression is
`tests/test_mod_causality_regression.py` (full model and Wind Tunnel proxy, train mode),
and it also proves the check can fail: under `legacy` the same input produces a non-zero
prefix delta.

---

## 2. Mixture-of-Experts gate semantics

`MoE.forward` computes `probs = softmax(router(x))` and selects the top-k experts. The
weight applied to a selected expert is:

| `top_k` | Weight of a selected expert | Why |
|---|---|---|
| `1` | its **raw** routing probability `p` | a single gate renormalised to 1 is algebraically constant, so `d(loss)/d(router) ≈ 0` (measured ~4e-12; the router could not learn) |
| `> 1` | `p_i / Σ_j p_j` over the selected top-k (sums to 1) | unchanged semantics: a convex combination of the selected experts |

The two cases are documented as intentionally different. A top-1 expert output is
scaled by the gate probability (Switch-Transformer style), so the router gradient is
material (the isolated test reports `> 1e-6`; a 4-expert, dim-16 probe measures a
gradient L1 of ~11.5 versus ~1e-6 of float noise for the old renormalised form). The
routing decision is still `argmax` of the router distribution — the test reconstructs
each token's output as `p * expert[argmax](x)` and matches it to `1e-6`.

Regression: `tests/test_moe_router_gradient.py` (unit probe plus a generated-model
backward pass).

---

## 3. Loop depth semantics

A **Loop node** is its own first-class node type (`type="Loop"`): one input `x` and
two outputs `out` and `state`. `Repeat` is now only the static expanded stack (non-loop);
legacy `Repeat(mode="loop")` / `share_weights` blueprints migrate to the dedicated Loop
node with warnings.

The Loop node defines the **loop body** (`body_layers` independent blocks, each with its
own weights, default 1; the body graph may contain arbitrary intermediate nodes and
multiple Transformer blocks) and the **execution count** `times` (passes). The whole
body runs `times` times (or the runtime `num_loops` times). **Weight Sharing is a
separate, per-component mechanism**: each body component carries its own node-level
`weight_binding`. Inside a Loop, `repeat_shared` means "reuse the same parameters across
passes" and `unique` means "a separate parameter set per pass" (Attention, FFN, Norm are
chosen independently). The **Looped preset** is a Loop node with
`body_layers="$n_layers" (16), times=2, loop_norm=False`, with every body component
(Attention / FFN / Norm) set to `repeat_shared`: 16 layers with different weights,
executed for 2 passes (`f o f o ...` over 16 layers), with weights shared only across the
passes. A static `Repeat` stack expands `times` independent layers; there
`repeat_shared` shares a component across the expanded layers and the non-loop
cross-layer sharing capability is unchanged.

**Loop outputs (`out` vs `state`).** `out` is the final pass result (today's loop
result). `state` is the final re-injected/top-of-loop feedback value — the tensor that
would be fed into another iteration. For a pure feedback body (`x -> block(x)` fed back
as the next `x`) the two are the same tensor; the emitted forward sets
`v_<id>_state = v_<id>_out` after the pass loop and exposes both ports. `state` is a
legal sink for downstream edges (`loop:state`) and may also be left unused. The exported
model still returns logits from the graph outputs; both values are available on their
output ports (downstream edges can read either).

Four quantities are kept distinct and are reported in the ledger, the exported
`config.json`, the Wind Tunnel fidelity report and the docs:

| Quantity | Definition | Where |
|---|---|---|
| **物理深度 physical depth** | distinct residual stages the graph owns (`body_layers` for a Loop node; `times` for a static stack) | `CompiledDAG.total_residual_layers`, `ledger.physical_depth`, `config.json.depth.physical_residual_layers`, fidelity row `physical_depth` |
| **执行遍数 execution passes** (= execution depth) | residual stages actually executed per forward (`times × body_layers` for a Loop; `times` for a static stack) | `CompiledDAG.execution_residual_layers`, `ledger.execution_depth`, `config.json.depth.execution_residual_layers`, fidelity row `depth` |
| **唯一参数量 unique parameter count** | every parameter tensor once; a component shared across passes counts once per body block, an unshared component counts once per pass | `ledger.total_params`, `config.json.depth.unique_params` |
| **执行 FLOPs execution FLOPs** | per token; the ledger's loop multiplier is the execution depth, so the block term scales exactly with it | `ledger.flops_per_token`, `config.json.depth.flops_per_token` |

The Inspector exposes these same quantities without renaming any stored parameter:

| Stored key | Visible label | Meaning |
|---|---|---|
| `Loop.body_layers` | 循环体层数 / Body layers | independent blocks in the loop body (unique weights per block) |
| `Loop.times` | 执行遍数 / Execution passes | how many passes execute the whole body (not the physical layer count); runtime `num_loops` overrides it |
| `weight_binding` on each body component | Weight Sharing (reuse across passes) | `repeat_shared` = shared across loop passes; `unique` = separate per pass. The Inspector's Weight Sharing section has per-component Attention / FFN / Norm controls that write these bindings |
| `Repeat.loop_norm`, `dynamic_t`, `bptt_steps`, `t_mean`, `t_min`, `t_max` | 循环归一化 / 动态遍数 / 截断反传遍数 / … | loop-normalisation, dynamic pass count and truncated-BPTT knobs |

These labels are display-only: `.loom` files, exported code, `config.json` and the
runtime `num_loops` argument keep the raw keys `body_layers`, `times`, ….
Legacy blueprints with `Repeat.share_weights` / `inner_layers` / `mode="loop"` are
migrated on load and export (with warnings): a `Repeat(mode="loop", body_layers=K,
times=T)` becomes a dedicated `Loop` node with the same params/subgraph and original node
id (body weight_binding preserved); `share_weights=True, inner_layers=K, times=T` becomes
a Loop with `body_layers=K`, `times=T` and every body component `repeat_shared`;
`share_weights=False` (or legacy stack) becomes a static `Repeat` stack (inner_layers was
ignored and is dropped). If a legacy loop body subgraph is also used by a stack, the loop
gets a private copy of the body so the two sharing policies do not collide.

Measured for the small tied-loop probe (d_model 64, vocab 256, llama block):

| `times` (执行遍数) | 物理深度 physical depth | 执行遍数 execution passes | 唯一参数量 unique params | 执行 FLOPs/token |
|---|---|---|---|---|
| 1 | 1 | 1 | 61,696 | 1,237,504 |
| 3 | 1 | 3 | 61,696 | 3,515,648 |
| 8 | 1 | 8 | 61,696 | 9,211,008 |

`FLOPs(t) = fixed + t × block`, with `fixed = 98,432` (embedding/head/final norm/MTP
paid once) and `block = 1,139,072`; the ratio `FLOPs(8)/FLOPs(1)` is 7.44 for exactly
that reason (it is not 8 because the fixed term is not looped). The exported
`config.json` for a `times=4` loop states `physical 1 / execution 4 / unique params
61,696 / FLOPs 4,654,720`.

**Looped preset (16 layers × 2 passes).** The preset is a dedicated `Loop` node with
params `body_layers="$n_layers" (16), times=2, loop_norm=False`; its body components
Attention / SwiGLU / RMSNorm carry `weight_binding={"mode": "repeat_shared"}` (shared
across passes, unique per body layer). Its full-size ledger is:

| Quantity | Looped preset | 16-layer Llama |
|---|---|---|
| physical depth | 16 | 16 |
| execution depth | 32 (16 × 2) | 16 |
| unique params | 208,978,944 | 208,978,944 |
| body params | 176,210,944 | 176,210,944 |
| execution FLOPs/token | 1,438,320,640 | 817,465,344 |

The 16-layer body term is exactly 2× Llama's (the 16 blocks are executed twice); the
root cost (embedding/LM head/MTP/final norm) is paid once, so the ledger total is
1.759× Llama (`1,438,320,640 / 817,465,344`). The exported model emits
`nn.ModuleList([Subgraph_LlamaBlock() for _ in range(16)])` and
`for _t in range(2): for _blk in self.layers: ...`; `num_loops=3` runs the same 16
blocks for 3 passes. Residual init uses the execution depth 32 (`sqrt(2 * 32)`). The
preset is defined in `weasellm/presets/looped.py`; `tests/test_looped_preset_semantics.py`
pins these numbers and the runtime behaviour.

### 3.0 Config field semantics (design-time vs physical)

The exported `config.json` states two different notions of depth explicitly:

* **top-level `n_layers`** (and top-level `n_heads` / `n_kv_heads`) is the
  **design-time** `global_config` value (the `$n_layers` variable). It is kept for
  backward compatibility and describes what the blueprint *asked for*.
* **`semantics.n_layers`** is the **physical residual depth** the generated model
  actually exposes as `model.SEMANTICS["n_layers"]` (distinct block sets; a Loop node is
  its `body_layers` — 1 for a one-block Loop, 16 for the Looped preset).
  `semantics.design_n_layers` records the design-time value, and the
  `semantics` block also carries the actual `n_heads` / `n_kv_heads` (plus their
  design-time counterparts). The `semantics` block is the authoritative model semantics.
* **`depth`** records all four quantities above: `physical_residual_layers`,
  `execution_residual_layers`, `unique_params`, `flops_per_token`.

For a looped model the top-level design `n_layers` and the physical
`semantics.n_layers` can legitimately differ (e.g. design `8`, physical `1`, execution
`8` for a one-block Loop with `body_layers=1, times=8`). The Looped preset has design
16, physical 16 (`body_layers=16`), and execution 32 (`times=2`), so its top-level
`n_layers` equals `semantics.n_layers` while `depth.execution_residual_layers` differs.
The exported
trainer (`exports/train.py`) checks compatibility against the
authoritative `semantics` block / `model.SEMANTICS` (including physical depth and the
`depth.physical_residual_layers` consistency check), and compares the top-level
design fields against the model's `design_n_layers` / `design_n_heads` /
`design_n_kv_heads`; it never compares design-time `n_layers` with physical depth.
A config whose `vocab_size`, `d_model`, head counts, physical depth (`n_layers` or
`depth.physical_residual_layers`), or roles differ from the model is still refused.

### 3.1 `num_loops` validation (执行遍数 override)

`WeaselLMModel.forward(..., num_loops=None)` overrides the blueprint's `times` (执行遍数)
for Loop nodes. It is validated once, before any block runs:

* `None` → use the blueprint's `times`;
* must be an integer in `[1, 1024]` (`MAX_NUM_LOOPS` / `MAX_LOOP_DEPTH`);
* `0`, negative values, booleans, non-integers (including `"3"` and `2.5`) and values
  above 1024 raise `ValueError` naming the contract. `1024` is the documented upper
  bound: one execution is a full sequential pass (一遍) over the body, so a larger
  number is a typo, not a model.
* Additional cap for a **hybrid** Loop (at least one component is `unique`, i.e. not
  shared across passes): only `times` per-pass copies exist, so `num_loops > times`
  raises `ValueError`; `num_loops <= times` runs that many passes. A Loop whose
  components are all shared across passes has no such cap (the same body modules are
  reused for any pass count).

The blueprint-side `Loop.times` / `Loop.body_layers` (and `Repeat.times`) follow the
same contract (`registry/nodes.py::_loop_validate_config` / `_repeat_validate_config`),
reported as a lint error instead of an exception. `body_layers` is the number of
independent blocks in the Loop body; a static Repeat stack ignores it and `times`
independent layers are emitted.

### 3.2 Residual initialisation (finding)

The generated `_init_weights` scales residual-output projections (`o_proj`, and the
`Unchunk` AR output projection) by `0.02 / sqrt(2 × depth)` (GPT-2 style). Before this
change `depth` was the **physical** depth; for a tied loop that is 1 regardless of how
many times the projection is applied, so the residual stream grew `sqrt(times)` too fast
as the loop unrolled. This was wrong: the relevant depth is the number of times the
residual projection is applied per forward, i.e. the **execution depth / 执行遍数**. The emitted
constant now uses `execution_residual_layers` (e.g. `sqrt(2 * 8)` for a one-block loop
of 8, `sqrt(2 * 32)` for the Looped preset's 16 layers × 2 passes) and
`tests/test_loop_depth_semantics.py` proves both the emitted constant and the empirical
parameter std ratio (1/sqrt(8)).

---

## 4. MoD capacity is a target, not the compute ratio

`capacity` is a **schedule knob**. With `causal_threshold` every token is gated
independently against the EMA threshold, so the fraction of tokens that actually pass is
data-dependent and differs per layer. The reviewer measured, at a 50 % target,
per-layer activation rates from **3.125 % to 98.4375 %** (mean **49.02 %**) on a
40-token batch. A target of 50 % is therefore *not* "half the FLOPs".

What is reported instead:

* `ledger.mod_layers`: one row per emitted `MoDWrapper` with `target_capacity`, the
  dense FLOPs basis, and the FLOPs at target; the ledger marks the MoD FLOPs as
  **estimated** (`target capacity … not the measured activation rate`), never exact.
* `bench.py` evaluates the proxy and prints `mod_layer_rates=<r0>,<r1>,…` plus
  `mod_layer_capacities=…`, and writes a `mod` block into the run summary:
  per-layer `{name, target_capacity, actual_rate, dense_flops_per_token,
  target_flops_per_token, actual_flops_per_token}`, the mean, the
  `target_to_actual_ratio`, and the aggregate compute effect.
* `wind_tunnel/last_run.json` stores that block as `mod_activation` (with
  `source: bench_summary`, or `source: stdout` when only the printed line exists).
* The ledger panel and the Wind Tunnel results panel render every layer
  (`target X% / measured Y% | FLOPs/token …`) and state the caveat.

The honest compute identity is `actual MoD FLOPs = dense FLOPs × measured per-layer
rate`; the target capacity is reported next to it, never substituted for it.

Regression: `tests/test_mod_capacity_reporting.py` and `tests/test_mod_capacity_panel.py`.

---

## 5. Runtime version check

Three reviewer-exported `model.py` files still embedded the pre-`46b6e08` Attention
class (no `mechanism` / `attn_mode`, no capability guards, no chunked linear scan).
That was **stale files, not an unsynced codegen template**:

* every stale file lives under `build/` (git-ignored local artifacts) and its mtime
  predates both `weasellm/compiler/codegen.py` and commit `46b6e08`;
* the current codegen emits `mechanism=`, `attn_mode=`, `_ALLOWED_ATTENTION_*`, the
  `_causal_linear_attention` kernel and `_LINEAR_ATTN_CHUNK` (see
  `tests/test_export_runtime_version.py`);
* re-exporting the same blueprints produces sources containing all of those markers.

The test pins the markers so a template regression cannot silently ship an old runtime
again.
