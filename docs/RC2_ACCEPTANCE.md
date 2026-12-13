# WeaselLM RC2 — Final Acceptance (Phase D)

> Scope: RC2 acceptance as defined in the project brief — five projects built **from a
> blank project through the real GUI**, full + proxy export, independent-environment
> forward/backward, real-corpus training with checkpoint resume, node-id rename
> invariance, illegal-architecture rejection, and the Phase B GQA fidelity gap.
>
> Machine-readable results: [`RC2_ACCEPTANCE.json`](RC2_ACCEPTANCE.json). Driver:
> [`scripts/rc2_handbuilt_acceptance.py`](../scripts/rc2_handbuilt_acceptance.py).
> Probe: [`scripts/rc2_probe.py`](../scripts/rc2_probe.py).

## 1. Run metadata

| Item | Value |
|---|---|
| Git base (main) | `0108ff8` (`merge(rc2/windtunnel) …`) |
| Branch | `rc2/acceptance` (not merged) |
| Acceptance run | 2026-12-13, worktree `archloom-src/wt/rc2-accept` |
| Host | Windows 11, NVIDIA GeForce RTX 4070 (12.9 GB), CUDA 12.6 |
| GUI runtime | Python 3.12.14, DearPyGui 2.3.1, viewport `1680x1000` |
| GPU runtime | `.venv-cuda` Python 3.12.14, torch `2.14.1+cu126` |
| Corpus | `build/corpus/tinystories_2mb.txt`, 1,999,545 bytes, 2,255 stories, `sha256 e7a2d40d…a0d3` (TinyStories train slice) |
| Acceptance duration | 127.1 s (five builds + two exports each + probes + training; no manual input) |
| Project checks | 209/209 across the five projects; GQA block 11/11 |
| Test suite | `pytest -q` → **311 passed, 1 skipped** (305 baseline + 6 new GQA tests) |

> **Environment gotcha (found during acceptance).** `.deps` ships `torch 2.15.0+cpu`.
> If `PYTHONPATH` starts with `.deps`, it shadows the CUDA venv and `torch.cuda.is_available()`
> becomes `False` (`AttributeError: _cuda_setDevice` on the first device call). Every CUDA
> subprocess therefore puts `.venv-cuda\Lib\site-packages` **before** `.deps`
> (`scripts/rc2_handbuilt_acceptance.py::cuda_env`). This is an environment fact, not a
> product bug, but it invalidates naive “CUDA python + the documented PYTHONPATH” runs.

## 2. What was built, and how

Each project started with **File → New Blank Model**, then:

* nodes created through the add-node callback (`tags["add_node"]`, the same callback the
  menu and the Tab palette use);
* wires created through the node editor’s link callback (the same callback a mouse drag
  fires; it calls `state.add_edge`);
* parameters and weight bindings set through the **inspector widget callbacks**;
* saved through the File→Save callback, the whole DearPyGui context destroyed, a fresh
  studio built, and the `.loom` opened through the File→Open callback.

No project called a preset builder. `block_N` subgraphs are created by the GUI’s own
“a new Repeat needs a block” action (`state.add_node("Repeat")` → `_register_block_subgraph`);
their internals were then edited through the L1 inspector (mask/window/weight bindings).
For project E the second block is reached with `state.dive_into("L1","block_2")` because
the diagram router was not exercised with physical clicks (see §7).

| Project | Built topology | Key inspector settings |
|---|---|---|
| **A — Standard Transformer** | `TokenEmbedding → Repeat(block_1, ×16, scalable) → RMSNorm → Linear(tied)` | `share_weights=False`, `tie_weights=True`, `tie_to=<embed id>` |
| **B — Fully-tied Loop** | same root, `Repeat(block_1, ×4, scalable=False)` | `share_weights=True`; physical depth stays 1 while the block executes 4× |
| **C — Selectively-tied Loop** | same root, `Repeat(block_1, ×4, scalable=False)` | block: `norm1/norm2/attn` weight binding `unique`, `ffn` `repeat_shared` |
| **D — FFN-only MoD** | same root, `Repeat(block_1, ×4, scalable=False)` | `mod_capacity=0.5`, `mod_scope=ffn_only` (inspector combo) |
| **E — PHOTON + selective loop + MoD** | `embed → chunk1 → enc1(×2) → chunk2 → enc2(×2) → unchunk2 → lat1_fuse(Add) → unchunk1 → RMSNorm → tok_fuse(Add) → local_dec(×2, sliding window 64) → RMSNorm → Linear(tied)` | enc1/enc2 bind `block_1`, local_dec binds `block_2`; enc1 `mod_capacity=0.5, ffn_only`; block_1 selective tying; `unchunk{1,2}.intra_chunk_ar=True` + `source_chunk` |

Notes on intentional choices:

* Loop projects set `scalable=False` on the Repeat so the proxy keeps the loop depth.
  With the default `layer_ratio=0.25`, B/C/D would collapse to a single layer in the
  proxy, which would hide exactly the property being tested (sharing / MoD routing).
* Project E has three Repeats but only two distinct blocks. The GUI allocates a fresh
  block per new Repeat, so `block_3` remains unused (see finding F7).

## 3. Five-project matrix (real measured numbers)

All parameters were counted twice: static ledger (`AppState.inf_full/inf_proxy`) and the
real PyTorch model on the meta device in a separate process with `PYTHONPATH` cleared.
Both values are shown; they are **equal for every project**, full and proxy.

Training: proxy model, TinyStories slice, AdamW `lr=3e-4`, batch 4 × seq 64,
12 steps, checkpoint saved at step 6 and reloaded with a fresh model/optimizer,
`bf16` autocast on the RTX 4070. Validation is 504 tokens (2 batches) — a pipeline
check, not a quality benchmark.

| Project | Full params (static / real) | Body | Embed+Head | Proxy params (static / real) | Proxy body | Depth full/proxy | Val CE | tok/s | Peak VRAM | Resume &#124;Δ&#124; | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A standard | 208,978,944 / 208,978,944 | 176,210,944 | 32,768,000 | 3,804,416 / 3,804,416 | 2,755,840 | 16 / 4 | 5.8988 | 8,103 | 116.2 MB | 0.0 | 42/42 |
| B fully tied | 43,782,144 / 43,782,144 | 11,014,144 | 32,768,000 | 1,737,728 / 1,737,728 | 689,152 | 1 / 1 | 6.0666 | 8,467 | 74.7 MB | 0.0 | 42/42 |
| C selectively tied | 51,652,608 / 51,652,608 | 18,884,608 | 32,768,000 | 2,230,784 / 2,230,784 | 1,182,208 | 4 / 4 | 5.8780 | 8,137 | 89.2 MB | 0.0 | 41/41 |
| D FFN-only MoD | 76,825,600 / 76,825,600 | 44,057,600 | 32,768,000 | 3,805,440 / 3,805,440 | 2,756,864 | 4 / 4 | 5.9067 | 6,735 | 114.8 MB | 0.0 | 42/42 |
| E PHOTON+selective+MoD | 107,245,568 / 107,245,568 | 74,477,568 | 32,768,000 | 5,708,800 / 5,708,800 | 4,660,224 | 6 / 6 | 6.1301 | 4,657 | 161.0 MB | 0.0 | 42/42 |

Each project’s 41–42 checks include: five structural checks after building, save/reload
hash + full ledger + proxy ledger equality, GUI export success, full/proxy real parameter
counts, full/proxy independent `--dry-run`, proxy forward+backward, 12-step real-corpus
training, resume delta, rename invariance (ledger, real counts, loss, grad, logits), and
three illegal-architecture cases. C has one fewer check because it has no MoD block.

Resume evidence is stronger than the rounded `|Δ|`: `train_accept.py` records
`probe_bit_identical=true` for all five (`probe_before_save == probe_after_load`,
delta `0.000000e+00`). Checkpoints include the AdamW state and are loaded into fresh
model/optimizer objects.

Independent-environment evidence:

* `full_model/model.py --dry-run` and `wind_tunnel/model_proxy.py --dry-run` both exit 0
  with `DRY-RUN OK`, in a clean subprocess (`PYTHONPATH` unset, `PYTHONNOUSERSITE=1`).
* `scripts/rc2_probe.py --mode forward` (clean subprocess, CPU fp32 for determinism)
  runs a real forward + backward. Losses: A 8.3845, B 8.4018, C 8.3786, D 8.3811, E 8.4310;
  gradient norms 9.05, 6.64, 8.74, 8.96, 4.93.
* Full-scale check for A: the 209 M full model ran forward+backward on the RTX 4070
  (bf16, batch 1 × 32) in a clean subprocess: loss 10.5948, grad norm 101.45.

## 4. Rename invariance

Every node id was renamed (`renamed_<old>`), all edges and references
(`tie_to`, `source_chunk`, `weight_binding.bind_to`, L3 keys) rewritten, the project
re-exported, and the new proxy loaded with the **original weights** (positional mapping
because parameter names necessarily changed). Results:

| Project | Nodes renamed | Loss Δ | Grad-norm Δ | Logits hash equal | Real param count equal |
|---|---:|---:|---:|---|---|
| A | 10 | 0.0 | 0.0 | yes | yes (full + proxy) |
| B | 10 | 0.0 | 0.0 | yes | yes (full + proxy) |
| C | 10 | 0.0 | 0.0 | yes | yes (full + proxy) |
| D | 10 | 0.0 | 0.0 | yes | yes (full + proxy) |
| E | 31 (13 root + 3 × 6 block, incl. the unused block) | 0.0 | 0.0 | yes | yes (full + proxy) |

The blueprint fingerprint changes (as it must), while the static ledger, real parameter
count, loss, gradient norm and SHA-256 of the fp32 logits are bit-identical.

## 5. Proxy fidelity and the GQA fix

`ProxyScaleConfig` used to force `n_heads=4, n_kv_heads=2` for every model, so the
default llama/photon proxy reported GQA `4:1 → 2:1`. `weasellm/compiler/proxy_scale.py`
now derives the proxy KV-head count from the original ratio:

```
ratio = reduce(original n_heads, original n_kv_heads)
if proxy_n_heads % ratio.query != 0:  ->  ProxyGQARatioError (refuse)
proxy_n_kv_heads = proxy_n_heads / ratio.query * ratio.kv   (minimum 1)
```

Default presets:

| Axis | llama | photon |
|---|---|---|
| Graph topology | PRESERVED | PRESERVED |
| Residual connections | PRESERVED | PRESERVED |
| Head dim | PRESERVED (64) | PRESERVED (64) |
| **GQA grouping** | **PRESERVED 4:1 → 4:1** | **PRESERVED 4:1 → 4:1** |
| Execution depth | CHANGED 16 → 4 | CHANGED 34 → 10 |
| Vocabulary | CHANGED 32000 → 4096 | CHANGED 32000 → 4096 |
| Weight binding | PRESERVED | PRESERVED |

For the five hand-built projects, GQA is `PRESERVED 4:1 → 4:1` everywhere; vocabulary is
the only axis changed for B–E (depth is preserved because those projects set
`scalable=False`).

**Vocabulary scaling is intentional and documented** in the module docstring and
`PROXY_VOCABULARY_NOTE`: a 32 k tied embedding+head is 65.5 M parameters (31% of the
209 M llama preset), which would make the proxy ledger dominated by a table nobody is
probing. The fidelity row stays `CHANGED` on purpose — the downscale is never presented
as a preserved property, and `bench.py --tokenizer` refuses a tokenizer whose vocabulary
does not fit rather than truncating ids.

`export_blueprint` writes a *normalized copy* of `proxy_scale` into the bundle’s
`architecture.json`, so the exported `bench.py` computes the same fidelity rows as the
GUI. The user’s `.loom` is not mutated.

**Refusal, not silent regrouping.** A ratio the proxy head count cannot express raises
`ProxyGQARatioError`, e.g. `n_heads=6, n_kv_heads=2` (3:1) with proxy `n_heads=4`:
ratio query term 3 does not divide 4, and the nearest integer KV choices 1 or 2 give
4:1 or 2:1. `AppState.recompute` degrades gracefully (`inf_proxy=None`, diagnostic in
the log), `wind_tunnel_blocker()` refuses the run, and export raises. The acceptance
block verifies all three (11/11 checks). If an architecture needs a ratio that the
default proxy width cannot express, set `proxy_scale.n_heads` to a multiple of the
ratio’s query term (e.g. 12 for 3:1) in the `.loom`; there is no inspector widget for
`proxy_scale` yet, so this is currently a JSON edit — a UX gap recorded in
`KNOWN_LIMITATIONS.md`.

The legacy `scripts/run_training_acceptance.py` llama probe used `n_heads=6, n_kv_heads=2`
with an original 16/4 model — that silently measured 3:1. It is now `8/2`, which keeps
4:1 exactly; its historical report numbers are therefore not comparable with a rerun.

### 5.1 Equal-FLOPs comparison (follow-up)

`--compare-mode flops` solves the Llama baseline against the **proxy ledger's**
`flops_per_token` using the same estimator (`weasellm/compiler/shape_infer.py`):
matmul MACs ×2 for Q/K/V/O, SwiGLU and the tied LM head, `2·d_model` per RMSNorm, the
quadratic attention term `4·d_model·max_seq_len` per layer, and no FLOPs for the
token-embedding lookup. The solver searches `d_model`/`n_layers`, then **re-measures the
chosen candidate with the real ledger** (`measure_llama_baseline`); the reported
`flops_per_token` is that ledger value. The residual is recorded as a relative
`match_error` in `baseline_spec`/the run summary, printed in the console, and shown in
the GUI as `COMPARE: flops (err X%)` together with a `flops_basis` line. A candidate
whose residual exceeds 5% is refused (`BaselineSolverError` / exit code 2), never
presented as an "equal FLOPs" run. The baseline is a plain Llama (no MTP head), so any
structural compute difference stays visible in the residual.

### 5.2 `ProxyScaleConfig.lock` (follow-up)

`lock` pins selected proxy fields to the original model's value instead of auto-scaling
them: `vocab_size`, `d_model`, `n_heads`, `n_kv_heads`, and `layer_ratio` (locked
`layer_ratio` means full depth, 1.0). For example
`lock=("n_heads", "n_kv_heads")` preserves the original head counts while the width still
scales. `normalized_proxy_scale` keeps the lock in the normalized copy, so
`architecture.json` records `proxy_scale.lock`, and the fidelity report adds a
`LOCKED: n_heads, n_kv_heads` row (or `LOCKED: none (all proxy fields auto-scaled)` as a
note when empty). An incompatible lock — locked `d_model` not divisible by locked
`n_heads`, or a locked `n_kv_heads` that contradicts the preserved GQA ratio — raises
`ProxyScaleLockError` with the offending values; no width or head count is rounded
silently. Unlocked behaviour is unchanged (the existing proxy/fidelity tests pass).

### 5.3 Small-model disclaimer (follow-up)

The Wind Tunnel results panel now states the scale limitation explicitly, in both
languages and in the amber warning style:

> 代理规模结论：该负结果只描述训练效率在「当前代理规模」下的表现，本身不能否定完整架构（代理/完整 body 参数量 = …）。
>
> Proxy-scale caveat: a negative result describes training efficiency at that scale and
> does not by itself refute the full architecture (proxy/full body params = …).

The same wording is recorded in `KNOWN_LIMITATIONS.md` under *Experimental*.

## 6. Illegal architectures are rejected, never silently accepted

Each case was exported through the compiler and had to raise `ValueError` naming the
violation; no bundle was written (`wrote_bundle=false` for all).

| Case | Diagnostic (actual) | Bundle written |
|---|---|---|
| Edge into a missing port (`embed:out → head:zzz`) | `Edge 'e2' targets unknown input port 'head:zzz' (valid: x)` + `Node 'head' (Linear) has no connection into its 'x' input port` | no |
| Cycle (`add_1 → add_2 → add_1`) | `Cycle detected in graph` | no |
| `Add` with one input | `Node 'add_1' (Add) has no connection into its 'b' input port` | no |

This required hardening `weasellm/compiler/dag.py::_check_port_connections`: previously
an edge into a non-existent port was accepted by the DAG check and either ignored by
codegen (while the real port was fed by another producer) or crashed with a bare
`KeyError`. Port names are now validated against `resolve_node_ports` (including dynamic
`Attention` cross ports, `Repeat` subgraph ports, `Split`/`Concat`/`TensorWrangle`).

## 7. Callback vs real-input acceptance (separate)

All five projects were driven through **Callback** paths: the DearPyGui callback attached
to the real menu item / button / inspector widget / node-editor link, dispatched with
`dpg.run_callbacks` exactly as a click would. Counts below are recorded per project in
`RC2_ACCEPTANCE.json → projects[*].actions`.

| Layer | What it covered | A | B | C | D | E |
|---|---|---:|---:|---:|---:|---:|
| **Callback** | New blank, 4–13 add-node callbacks, 5–15 link callbacks, inspector params/weight bindings, File→Save, File→Open, Export Code | 19 | 22 | 28 | 23 | 60 |
| **State API** | `state.dive_up()` / `state.dive_into("L1","block_2")` for project E’s second block | 0 | 0 | 0 | 0 | 2 |
| **Compiler / subprocess** | `export_blueprint` for rename + illegal cases, meta parameter count, `--dry-run`, forward/backward probe, `train_accept.py` | shared by all | | | | |
| **Real mouse / keyboard** | **not tested** | 0 | 0 | 0 | 0 | 0 |

**Not tested with real OS input** (a human must do these):

1. **Physical node drag** — moving nodes with the left mouse button and the grid snap.
   The acceptance adds nodes at callback positions and never drags.
2. **Wheel zoom and middle-drag pan** — the camera; all screenshots/layout checks used
   the default camera.
3. **Rubber-band / Shift-click multi-selection** — the acceptance always selected one
   node through the inspector seam.
4. **Double-click timing** — `diagram_module.handle_diagram_click` was called twice
   in-process; a real double-click’s timing threshold was not exercised.
5. **Native/in-app file-dialog clicks** — Save/Open callbacks were invoked directly with
   a path, not by typing/clicking in the panel.
6. **Physical Tab key** for the node palette — the palette’s add callback was invoked
   directly.
7. **Visual review** — colour/contrast/overlap of the five hand-built canvases is a human
   judgement; the acceptance asserts structure and numbers only.

Project E needed two **State API** steps (returning to L0 and opening the local decoder)
after the Callback-driven edits; the diagram payload for `repeat_3` was verified to be
`5` (first layer of that Repeat), but the physical double-click into it was not injected.
Everything else in E was Callback.

## 8. Findings and fixes

| # | Severity | Finding | Status |
|---|---|---|---|
| F1 | **High** | Proxy fidelity reported GQA `4:1 → 2:1` for every model because `ProxyScaleConfig` hard-coded `4/2`. | **Fixed** in `proxy_scale.py` (ratio-preserving derivation + refusal). Tests updated; `tests/test_rc2_proxy_gqa.py` added. |
| F2 | **High** | An edge into a non-existent node port was accepted by the DAG check; codegen either ignored it or crashed with `KeyError`. | **Fixed** in `dag.py::_check_port_connections` (named port diagnostic). |
| F3 | **High** | FFN-only MoD could not be built from the GUI: `Repeat` had no `mod_capacity`/`mod_scope` defaults, so the inspector rendered no widgets (only the “toggle MoD” chip, which sets `block` scope). `Chunk`/`Unchunk` also lacked `in_dim`/`intra_chunk_ar` defaults needed by PHOTON. | **Fixed** in `registry/nodes.py` (+`mod_scope` combo in `inspector.py`). |
| F4 | Medium | In a multi-Repeat L0 topology, every Repeat container carried payload `1`, so clicking `enc2`/`local_dec` always opened the first block. | **Fixed** in `diagram.py` (payload = cumulative first layer; verified `repeat_3 → 5`). |
| F5 | Medium | A free-text numeric `times` (“2”) was read as depth 1 by `_count_residual_layers` while codegen used 2; the fidelity depth row disagreed with the ledger for project E. | **Fixed** in `dag.py` (`_numeric_int`) and `ui/state.py::_execution_depth`. |
| F6 | Medium | `scripts/train_accept.py` assumed the embedding attribute was literally `model.embed` and counted body params by names containing `embed/head`; a hand-built project (`tokenembedding_1`) would crash or mis-report. | **Fixed**: role-based `model.vocabulary()` / `count_params_by_role()`. |
| F7 | Low | Adding a `Repeat` always allocates a fresh block subgraph; project E keeps an unused `block_3` (class emitted, never instantiated; ledger/real counts unaffected). No GUI delete-subgraph action. | **Unfixed / unsupported** (documented). |
| F8 | Low | No GUI action renames a node id. | **Unsupported** (acceptance renames blueprint ids directly and proves invariance). |
| F9 | Environment | `.deps` CPU torch shadows the CUDA venv when `PYTHONPATH` starts with `.deps` (`_cuda_setDevice` AttributeError). | **Worked around** by putting the venv site-packages first; documented in `cuda_env()` and `KNOWN_LIMITATIONS.md`. |
| F10 | Process | The export button wrote `architecture.json` from the user blueprint; with a derived GQA value, `bench.py` would have disagreed with the GUI fidelity panel. | **Fixed** in `main.export_blueprint` (writes a normalized copy only). |

`test_rc2_windtunnel.py` assertions that pinned the old GQA `CHANGED` behavior were
updated to the new `PRESERVED` expectation; `test_registry_v1.py` fixtures used the
non-existent graph input `in:tokens` while their graph declares `ids`, which the new port
check correctly rejects — the fixtures now use `in:ids`.

## 9. What could not be verified

* **Real mouse/keyboard acceptance** (see §7). Callback coverage is complete; physical
  input is not.
* **Full-scale training for all five** — the matrix trains the proxies (the Wind Tunnel’s
  documented purpose). Only project A’s 209 M full model was run forward+backward on GPU.
* **Physical double-click into PHOTON’s `local_dec` block** — the state API was used.
* **Linux/macOS, Python 3.10/3.11, V100** — unchanged from previous phases; only
  Windows 11 + RTX 4070 were exercised here.
* **The GQA refusal on a real user project** — the 3:1 case is synthetic (6/2 heads);
  the graceful GUI degradation is tested at the `AppState` level, not by clicking through
  the GlobalConfig inspector.

## 10. Reproduction

```powershell
# tests + GUI dogfood
$env:PYTHONPATH = "<repo>\.deps;<repo>"
python -m pytest -q                       # 326 passed, 1 skipped (311 + 15 follow-up tests)
python scripts/gui_dogfood.py             # exit 0, 8/8

# the five hand-built projects (builds the real GUI, ~127 s on the 4070)
$env:WEASELLM_VIEWPORT = "1680x1000"
python scripts/rc2_handbuilt_acceptance.py
# artifacts: build/rc2_acceptance/<project>/{*.loom,export,renamed,train}
# report:    build/rc2_acceptance/acceptance_report.json (copy: docs/RC2_ACCEPTANCE.json)

# one project only / no training
python scripts/rc2_handbuilt_acceptance.py --only a_standard --skip-train
```

The driver exits non-zero if any check of any selected project fails. It never loads a
preset for the five projects; the only preset use is the GQA regression block, which
checks the *default* llama/photon fidelity rows explicitly.

## 11. Final git state

* Base: `main` @ `0108ff8` (RC2 Phase A/B/C merged).
* Deliverable: branch `rc2/acceptance`, **not merged**.
* Acceptance commit (all fixes, results, this document):
  `1b41f8087d07f7b514e11718fcfdddaa7c29fc32`.
* The acceptance run itself was made at `0108ff8` (the run records this SHA in
  `RC2_ACCEPTANCE.json`); a docs-only follow-up records the acceptance commit SHA above.
  The final branch tip is `git log -1 --format=%H` on `rc2/acceptance`.
