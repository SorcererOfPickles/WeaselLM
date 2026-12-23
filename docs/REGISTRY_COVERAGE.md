# Node Registry Coverage Audit

Machine-checkable audit of every node type registered in
`weasellm/registry/nodes.py::NODE_REGISTRY` against
`weasellm/compiler/codegen.py` and `weasellm/compiler/shape_infer.py`.

The table below is generated from `weasellm.registry.nodes.coverage_report()`
(`CoverageEntry` rows); `tests/test_registry_coverage.py` asserts that this file and
the code stay in sync (same node-type set, same states).

Legend: **exact** = implemented and statically exact · **estimated** = implemented
with a documented static fallback (`≈`) · **unknown** = not statically computable and
reported as `Unknown` (never as a silent `0`).

| NodeType | infer_shape | count_params | estimate_flops | validate_config | codegen | notes |
|---|---|---|---|---|---|---|
| `TokenEmbedding` | exact | exact | exact | exact | yes |  |
| `RMSNorm` | exact | exact | exact | exact | yes |  |
| `Attention` | exact | exact | exact | exact | yes | counts qk_norm weights (2*head_dim) and one scalar lam_v for value_residual |
| `MLA` | exact | exact | estimated | exact | yes | params exact (verified against the emitted MLA); FLOPs follow the materialized path - the absorbed KV-cache path is an alternative estimate |
| `SwiGLU` | exact | exact | exact | exact | yes |  |
| `MoE` | exact | exact | exact | exact | yes | total params exact; per-expert/expert-usage attribution is data-dependent (routing) and is reported as Unknown in the ledger |
| `Linear` | exact | exact | exact | exact | yes |  |
| `Add` | exact | exact | exact | exact | yes |  |
| `Repeat` | exact | exact | exact | exact | yes | static expanded stack; wrapper owns optional MoD router; the inner graph is counted recursively by shape_infer |
| `Loop` | exact | exact | exact | exact | yes | pure loop controller with outputs `out` + `state`; owns no subgraph/body_layers (regions are detected structurally from the Loop:state feedback edge, external initial edge and body-end -> Loop:x wiring); optional loop_norm; Loop-owned across-pass `share_attention`/`share_ffn`/`share_norm` switches (default ON) decide pass sharing; body Repeat layers are independent and explicit body weight_binding is rejected; body params/FLOPs are counted once and extra passes are charged at the Loop node |
| `Chunk` | exact | exact | exact | exact | yes |  |
| `Unchunk` | exact | exact | exact | exact | yes |  |
| `Split` | exact | exact | exact | exact | yes |  |
| `Concat` | exact | exact | exact | exact | yes |  |
| `Reshape` | exact | exact | exact | exact | yes |  |
| `Permute` | exact | exact | exact | exact | yes |  |
| `MathOp` | exact | exact | estimated | exact | yes | no parameters; elementwise op (FLOPs estimated) |
| `Activation` | exact | exact | estimated | exact | yes | no parameters; activation arithmetic FLOPs are estimated |
| `Norm` | exact | exact | exact | exact | yes | implements both rmsnorm (dim weights) and layernorm (2*dim) |
| `RoPE` | exact | exact | estimated | exact | yes | no parameters; rotary application is elementwise (FLOPs estimated) |
| `LearnableParam` | exact | exact | exact | exact | yes |  |
| `SDPA_Core` | exact | exact | exact | exact | yes | params: q_norm/k_norm [head_dim] each + scalar lam_v; projections live in sibling Linear nodes |
| `Scan_Core` | exact | exact | estimated | exact | yes | no parameters; FLOPs are a static arithmetic estimate |
| `TensorWrangle` | exact | estimated | unknown | exact | yes | params estimated from AST; arbitrary forward_code means FLOPs are Unknown, never 0 |
| `MTP` | exact | exact | exact | exact | yes |  |
| `MoD` | exact | exact | exact | exact | **no** (wrapper) | wrapper modifier only: realised through Repeat.mod_capacity / SwiGLU mod_capacity and not part of schema.NodeType, so it cannot be declared as a node or emitted as a module |

## Findings from the audit

- `MoD` is registered in `NODE_REGISTRY` (with shape/param/flops/validation handlers) but is **not** part of `schema.NodeType`, so it cannot be declared as a node in a blueprint; it only exists as a wrapper modifier. It is also deliberately absent from `CODEGEN_NODE_TYPES` (everything else in the registry is emittable, proved by really calling `_emit_module_init` in `tests/test_registry_coverage.py::test_codegen_column_is_machine_checked`).
- `Attention`, `TokenEmbedding`, `RMSNorm`, `SwiGLU`, `Linear`, `Add` and `MTP` are counted through the registry handlers from `shape_infer._infer_graph`; the older inline `elif` branches for several of those types are unreachable (kept only as historical code paths).
- `SDPA_Core` is handled by the generic registry path (it previously only inferred an output shape and silently contributed **0** parameters).

## Honest unknown / estimated statistics (`StatValue`)

Every measurement that static analysis cannot resolve is carried as a
`weasellm.registry.nodes.StatValue` (`value: float | None`, `kind` in
`exact` / `estimated` / `unknown`) instead of being collapsed to `0`.  The ledger
records the affected modules in `LedgerSummary.module_stats` and exposes
`param_stat`, `flops_stat`, `unknown_modules()` and `estimated_modules()`; the
ledger panel and `weasellm.ui.ledger.static_coverage_lines()` render them as
`Unknown` / `≈`.

Deliberately non-exact sites:

- `TensorWrangle` — `init_code` parsed with `ast`: literal `nn.Parameter(torch.tensor(...))` / `torch.zeros(...)` shapes are **exact**; unresolved shapes are **estimated** as one parameter per `nn.Parameter` occurrence; unparseable `init_code` is **unknown** (the legacy numeric field keeps the syntactic lower bound, but the module is listed as Unknown). `forward_code` is arbitrary Python, so FLOPs are always **unknown** rather than `0`.
- `MoE` — total/active parameters are exact, but per-expert (*expert-level*) utilisation is chosen by routing at runtime, so it is recorded as an `expert_level` **unknown** module stat.
- `MLA` — parameters are exact; FLOPs are **estimated** because the module has two equivalent compute paths (materialized SDPA training path vs matrix-absorbed KV-cache path).
- Materialized L3 overrides — parameters are counted exactly from the graph's atomic nodes (see below); FLOPs keep the replaced native module's static estimate and are marked **estimated**.
- `SDPA_Core` inside a hand-written L3 graph — `q_norm.weight` / `k_norm.weight` are `[head_dim]` each (`dim / n_heads`), and `value_residual` adds a *single scalar* `lam_v` (verified against the generated `model.py`: `self.lam_v = nn.Parameter(torch.tensor(float(lambda_init)))`, `numel() == 1`). Projections are sibling `Linear` nodes and are counted there.

## Exactness fixes that changed previously reported numbers

These were genuine under-counts discovered by the audit; the ledger now matches
`sum(p.numel() for p in set(model.parameters()))` for every preset:

1. `SDPA_Core` had no `count_params`; a hand-written L3 graph using `qk_norm` /
   `value_residual` was silently under-counted by `n_layers * (2*head_dim + 1)`.
2. `Attention.value_residual` emits one scalar `lam_v` that the ledger never counted (+1 per attention module).
3. A Loop node is a pure controller: it owns no subgraph/body_layers and no MoD router. Its optional `loop_norm` emits one `<id>_loop_norm` RMSNorm (`+d_model`, e.g. Huginn's recurrent Loop; the Looped preset sets `loop_norm=False`, so unique params = Llama's 208,978,944). The body region is graph wiring; `shape_infer` counts the body once and charges the remaining passes' FLOPs at the Loop node. Across-pass sharing is Loop-owned via `share_attention`/`share_ffn`/`share_norm` (default ON; OFF = per-pass copies for a single-Repeat body; multi-node bodies are all-shared and refuse a present group switched OFF). The Repeat body's layers are independent; explicit body `weight_binding` inside a Loop is rejected, and b9e9eef/legacy bindings migrate to the Loop switches. Non-loop Repeat cross-layer `weight_binding` is unchanged. Legacy body-owning Loop nodes and legacy Repeat `share_weights`/`inner_layers`/`mode` migrate to Repeat(body) + Loop(controller) with feedback wiring (or a static Repeat stack).
4. `ffn_only` MoD routers were never counted: codegen wraps each `SwiGLU` of the subgraph in `MoDWrapper`, adding one `dim`-wide router per block instance.
5. `repeat_shared` weight binding was deduplicated across the *whole blueprint*; the emitted ties are per `Repeat` invocation, so two `Repeat` nodes over the same subgraph (PHOTON `enc1` + `enc2`) each instantiate their own shared group.
6. L3 overrides previously assumed "parameter-equivalent to the native module"; they are now counted node-by-node, so a hand-written MLA-in-L3 graph is exact.

## Ambiguous legacy L3 keys

A bare (un-scoped) `l3_graphs` key that matches a node id defined in more than one
graph scope is ignored by codegen and reported as a `warn` `LintDiagnostic`
(rendered by the ledger panel) plus a `# WARNING` header in the generated
`model.py`.  Both surfaces name the key, the candidate scopes, and the suggested
fix — `rename the key to "<subgraph>.<node>"` — via
`weasellm.registry.nodes.l3_migration_hint` (`tests/test_registry_coverage.py`
asserts the diagnostic contains both the key and the qualified form).
