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

## 3. Loop controller and depth semantics

A **Loop node** is its own first-class node type (`type="Loop"`) and a **pure controller**:
one input `x` (the loop-body result), two outputs `out` and `state`, and loop-control
parameters only — `times` (default 2), `loop_norm`, `dynamic_t`, `bptt_steps`,
`t_mean`, `t_min`, `t_max`. It owns **no** subgraph, no `body_layers`, no MoD routing
parameters and no weight-binding toggle. The looped region is graph wiring in the same
root graph:

```
embed ──▶ Repeat(16 layers) ──▶ Loop(times=2) ──▶ final_norm ──▶ head
             ▲                    │
             └──── Loop:state ────┘    (feedback; pass 0 uses embed via the external
                                        initial edge into Repeat:x)
```

The Looped preset wiring is exactly `embed -> layers(Repeat, 16) -> loop(Loop, 2) ->
final_norm -> lm_head`, with `loop:state -> layers:x` as the feedback edge and
`embed:out -> layers:x` as the pass-0 initial edge. `Repeat` is now only the static
expanded stack (non-loop); other presets (`llama`, `selectively_tied`, `photon*`,
`yoco`, `moe`) remain Repeat stacks. `huginn` uses prelude/coda Repeat stacks plus a
Loop controller around the recurrent `Repeat` body; the body restores the original
input-injection `R(h, e)` (embedding `e` is an external edge into the body, computed
once; `h` is the loop-carried state).

### 3.1 Loop-region detection (compiler rules)

The compiler detects loop regions structurally in the root graph
(`weasellm/compiler/loop_regions.py`):

1. **Feedback edge:** `Loop:state` must connect to exactly one body-entry input port
   (`Loop:state -> <start>:<port>`). It is the one allowed back edge and is ignored by
   the ordinary topological sort / cycle check.
2. **External initial edge:** that same `<start>:<port>` must have exactly one other
   incoming edge — the pass-0 seed (e.g. `embed:out -> layers:x`). Two producers on the
   entry input are therefore legal only for this initial+feedback pair.
3. **Body end:** `Loop:x` must be fed by exactly one root-graph node (the body end).
4. **Region:** body nodes are those reachable from `<start>` and able to reach the body
   end (the canonical path/region); it may be a single `Repeat` or a multi-node region
   (e.g. `Repeat -> RMSNorm -> Loop.x`). External inputs into region nodes are allowed
   and are evaluated once per forward.
5. **Isolation:** a region node may only feed nodes inside the region or `Loop:x`;
   routing a body result to an outside consumer is an error (use `Loop:out`).
   `Loop:state` is legal only as the feedback edge. Body nodes may not be read by
   another loop region (connect loops only through `Loop:out`). Overlapping, nested or
   crossing loop regions are refused with named diagnostics; Loop nodes are supported in
   the root graph only.
6. **Cycles:** any cycle other than the single `Loop:state` feedback per region is
   rejected (`Cycle detected in graph`). A region body containing another cycle is a
   named error.

Missing/duplicate feedback or initial edges, a state edge to a downstream sink, body
nodes with external consumers and mixed-sharing multi-node bodies all produce visible
`error` diagnostics rather than silent rewiring.

### 3.2 Generated forward semantics

For each region the generated forward is a real Python pass loop:

```python
v_loop_state = v_embed_out            # pass-0 seed from the external initial edge
for _t in range(_n_loops_loop):       # times or runtime num_loops
    # body region code executes here; the body-entry input reads v_loop_state
    v_layers_out = ...                # body end output
    v_loop_state = v_layers_out       # re-inject; optional loop_norm applies first
v_loop_out = v_loop_state             # Loop:out = final result
```

* **Initial pass** uses the external initial edge; **later passes** use the previous
  pass's body result via `Loop:state`.
* Other external inputs to the body (e.g. Huginn's embedding `e`) are computed once
  outside the loop; the body reads them each pass.
* `Loop:out` feeds downstream (final result). `Loop:state` is the re-injected feedback
  value; for a pure feedback body the final `state` and `out` are the same tensor. The
  exported model still returns graph outputs/logits; `state` is not a downstream sink in
  the new design.
* `loop_norm=True` owns one RMSNorm on the Loop controller and applies it to the body
  result before each re-injection. `dynamic_t` samples the pass count in training
  (Poisson, clamped to `t_min..t_max`), `bptt_steps` runs the first passes under
  `torch.no_grad()`; eval uses `times`, and runtime `num_loops` overrides the count.

### 3.3 Weight sharing across passes (independent mechanism)

Weight sharing is still per component via each body node's `weight_binding`; the Loop
controller itself is not bindable. **Inside a loop region** the meaning is:

| binding on a body component | meaning inside a Loop body |
|---|---|
| `repeat_shared` | reuse the same parameters across loop passes |
| `unique` | per-pass independent parameters |

For a **single-Repeat body** (the Looped preset) both are supported: all-shared reuses
the same `K` block modules for every pass; if any component is `unique`, the body Repeat
emits `K × T` pass-major block copies and ties only the `repeat_shared` components across
the pass copies at each layer position, so `unique` components own one copy per pass.
The ledger counts shared components `K` times and unique components `K × T` times. A
runtime `num_loops > times` is refused for such a hybrid loop (only `times` copies exist).
For a **multi-node body** only all-shared is implemented; mixed/unique sharing is refused
with a named diagnostic (`only supported when the loop body is a single Repeat node`)
rather than silently sharing. The Inspector's Weight Sharing section on the Loop node
targets the body components (Repeat subgraph components or direct region nodes) and
writes these bindings; it shows an explicit "no loop region" message when the feedback
wiring is missing.

Non-loop `Repeat` stacks keep their existing cross-layer sharing semantics:
`repeat_shared` shares a component across the expanded layers, and `group_shared` /
`explicit` are unchanged. The Looped preset's Repeat subgraph marks Attention / SwiGLU /
RMSNorm `repeat_shared`, which inside the Loop region means shared across the two passes;
the 16 layers stay independently weighted.

### 3.4 Four depth quantities

| Quantity | Definition | Where |
|---|---|---|
| **物理深度 physical depth** | distinct residual stages the graph owns; a Loop controller owns none, its body region counts once (a 16-layer Repeat body = 16) | `CompiledDAG.total_residual_layers`, `ledger.physical_depth`, `config.json.depth.physical_residual_layers`, fidelity row `physical_depth` |
| **执行遍数 execution passes** (= execution depth) | residual stages actually executed per forward: body region stages × Loop `times` (16 × 2 = 32) | `CompiledDAG.execution_residual_layers`, `ledger.execution_depth`, `config.json.depth.execution_residual_layers`, fidelity row `depth` |
| **唯一参数量 unique parameter count** | every parameter tensor once; shared-across-passes components count once per body layer, per-pass-unique components count per pass | `ledger.total_params`, `config.json.depth.unique_params` |
| **执行 FLOPs execution FLOPs** | per token; the body-region FLOPs are charged once for pass 0 and `times-1` more times; the root cost is paid once | `ledger.flops_per_token`, `config.json.depth.flops_per_token` |

The Inspector exposes these without renaming stored keys:

| Stored key | Visible label | Meaning |
|---|---|---|
| `Loop.times` | 执行遍数 / Execution passes | passes over the whole body; runtime `num_loops` overrides it |
| `Loop.loop_norm`, `dynamic_t`, `bptt_steps`, `t_mean`, `t_min`, `t_max` | 循环归一化 / 动态遍数 / 截断反传遍数 / … | loop-normalisation, dynamic pass count and truncated-BPTT knobs |
| `weight_binding` on each body component | Weight Sharing (reuse across passes) | inside a Loop: `repeat_shared` = across passes, `unique` = per pass |

These labels are display-only: `.loom` files, exported code, `config.json` and the
runtime `num_loops` argument keep raw keys (`times`, `loop_norm`, …). The Loop Inspector
has no `subgraph` / `body_layers` / `mode` selector; its `times` hint states that it is
not the physical layer count.

### 3.5 Migration

Legacy blueprints are migrated on load/export with `warn` diagnostics:

* Old body-owning `Loop` (`subgraph`, `body_layers`, `times`) becomes a **Repeat body**
  (`<id>_body`, `subgraph`, `times=body_layers`) plus the **pure Loop controller**
  (old id, `times=old times`, loop_norm/dynamic/BPTT preserved; component weight_binding
  preserved). Wiring is rebuilt: old inputs redirect to the body Repeat entry (pass-0
  initial edge), body output feeds `Loop:x`, `Loop:state` feeds back to the entry, and
  `Loop:out` keeps the old downstream edges. Mod/param_scope/scalable keys move to the
  Repeat body.
* Legacy `Repeat` loop fields: `mode="loop"` / `share_weights=True` become the same
  Repeat(body) + Loop(controller) pair; `share_weights=True` marks every bindable body
  component `repeat_shared` across passes. `inner_layers=K` / `body_layers=K` becomes
  the body Repeat's `times=K`; the old `times` becomes the Loop controller's `times`.
  `share_weights=False` / static stack becomes a plain Repeat stack (legacy fields
  dropped).
* If another Repeat stack still uses the same body subgraph, the migrated loop body gets
  a private subgraph clone (`<subgraph>_loop`) so sharing policies do not collide.

### 3.6 `num_loops` validation (执行遍数 override)

`WeaselLMModel.forward(..., num_loops=None)` overrides the blueprint's Loop `times` for
all Loop controllers in the forward. It is validated once, before any block runs:

* `None` → use each Loop's blueprint `times`;
* must be an integer in `[1, 1024]` (`MAX_NUM_LOOPS` / `MAX_LOOP_DEPTH`);
* `0`, negative values, booleans, non-integers (including `"3"` and `2.5`) and values
  above 1024 raise `ValueError` naming the contract. One execution is a full pass over
  the body, so 1024 is the documented upper bound.
* Additional cap for a **hybrid** Loop (single-Repeat body with at least one `unique`
  component): only `times` per-pass copies exist, so `num_loops > times` raises
  `ValueError`; `num_loops <= times` runs that many passes. An all-shared Loop has no
  such cap (the same body modules are reused for any pass count).
* `dynamic_t` + `bptt_steps`: training samples the pass count (or run
  `num_loops`); the first `max(0, passes - bptt_steps)` passes run under `torch.no_grad()`,
  the last `bptt_steps` passes build the graph. Eval uses `times` (or `num_loops`).

The blueprint-side `Loop.times` and `Repeat.times` follow the same numeric contract
(`registry/nodes.py::_loop_validate_config` / `_repeat_validate_config`), reported as a
lint error instead of an exception.

### 3.7 Residual initialisation (finding)

The generated `_init_weights` scales residual-output projections (`o_proj`, and the
`Unchunk` AR output projection) by `0.02 / sqrt(2 × depth)` (GPT-2 style). The relevant
depth is the **execution depth** because the same projection is applied once per
executed residual stage. For a Loop region that is body stages × passes, so a 16-layer
body × 2 passes uses `sqrt(2 * 32)`, and a one-block body × 8 passes uses
`sqrt(2 * 8)`. `tests/test_loop_depth_semantics.py` proves both the emitted constant and
the empirical parameter std ratio.

### 3.8 Looped preset (16 layers × 2 passes) and measurements

The preset is `embed -> Repeat(16 distinct layers) -> Loop(times=2) -> final_norm -> head`
with feedback `loop:state -> layers:x`. Full-size ledger:

| Quantity | Looped preset | 16-layer Llama |
|---|---|---|
| physical depth | 16 | 16 |
| execution depth | 32 (16 × 2) | 16 |
| unique params | 208,978,944 | 208,978,944 |
| body params | 176,210,944 | 176,210,944 |
| execution FLOPs/token | 1,438,320,640 | 817,465,344 |

The 16-layer body term is exactly 2× Llama's; the root cost (embedding/LM head/MTP/final
norm) is paid once, so the total is 1.759× Llama. The exported model emits
`nn.ModuleList([Subgraph_LlamaBlock() for _ in range(16)])`, initialises
`v_loop_state = v_embed_out`, runs `for _t in range(_n_loops_loop): for _block in
self.layers: ...`, updates `v_loop_state = v_layers_out`, and sets
`v_loop_out = v_loop_state`; `num_loops=3` runs the same 16 blocks for 3 passes.
Residual init uses execution depth 32 (`sqrt(2 * 32)`). The Wind-Tunnel `bench.py`
computes the same structure via `_loop_regions` (physical 16, execution 32 for the
default preset; proxy scales the Repeat body layers, not the Loop pass count). The
preset is defined in `weasellm/presets/looped.py`; `tests/test_looped_preset_semantics.py`
pins the contract, wiring, runtime state/out semantics, multi-node regions, hybrid
sharing, migration and validation.

### 3.9 Config field semantics (design-time vs physical)

* **top-level `n_layers`** (and top-level `n_heads` / `n_kv_heads`) is the
  **design-time** `global_config` value (the `$n_layers` variable), kept for backward
  compatibility.
* **`semantics.n_layers`** is the **physical residual depth** the generated model
  exposes as `model.SEMANTICS["n_layers"]` (distinct block sets; the Loop controller is
  not a layer, its Repeat body is). `semantics.design_n_layers` records the design-time
  value; `semantics.layers` lists layer-owning nodes (Repeat stacks; the Loop controller
  is omitted), and `semantics.param_roles` maps the Loop controller to `body` only for
  its optional `loop_norm`.
* **`depth`** records all four quantities above.

For a looped model top-level design depth and physical depth can legitimately differ
(e.g. design 8, physical 1, execution 8 for a one-block body × 8 passes). The Looped
preset has design 16, physical 16 and execution 32. The exported trainer
(`exports/train.py`) checks compatibility against the authoritative `semantics` block /
`model.SEMANTICS` (including physical depth and `depth.physical_residual_layers`) and
compares top-level design fields against `design_n_layers` / `design_n_heads` /
`design_n_kv_heads`; it never compares design `n_layers` with physical depth. Real
mismatches (vocab, width, heads, depth, roles) are still refused.

Measured for the small tied single-block body probe (d_model 64, vocab 256, llama
block, Repeat times=1 + Loop times=T):

| `times` (执行遍数) | 物理深度 physical depth | 执行遍数 execution passes | 唯一参数量 unique params | 执行 FLOPs/token |
|---|---|---|---|---|
| 1 | 1 | 1 | 61,696 | 1,237,504 |
| 3 | 1 | 3 | 61,696 | 3,515,648 |
| 8 | 1 | 8 | 61,696 | 9,211,008 |

`FLOPs(t) = fixed + t × block`, with `fixed = 98,432` and `block = 1,139,072`; the
ratio `FLOPs(8)/FLOPs(1)` is 7.44 because the root term is not looped. The exported
`config.json` for a `times=4` loop states `physical 1 / execution 4 / unique params
61,696 / FLOPs 4,654,720`.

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
