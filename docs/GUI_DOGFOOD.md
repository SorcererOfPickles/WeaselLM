# GUI Dogfood — Acceptance Record (Public Alpha RC1)

Worker: **E** (branch `rc1/gui-dogfood`, from `main` @ `3a40542`).
Driver: [`scripts/gui_dogfood.py`](../scripts/gui_dogfood.py) — re-runnable, exits non-zero on failure.
Machine-readable result: [`ui_dogfood/results.json`](../ui_dogfood/results.json) (per-workflow verdicts,
every check, every recorded action with its coverage layer, and the bug list).

```
python scripts/gui_dogfood.py --out ui_dogfood
→ 8/8 PASS, 26.5 s, 108 checks, 8 bugs  (exit 0)
```

Everything below was executed. Where a step could not be driven through the GUI it is labelled
as such and *not* counted as GUI coverage.

---

## 1. What "GUI layer" means in this record

The driver builds the real studio with `weasellm.ui.app.build_ui(state)`, shows a real
DearPyGui viewport at `WEASELLM_VIEWPORT=1680x1000`, pumps frames
(`dpg.render_dearpygui_frame()`, plus the same `refresh_all` / `dirty` / `poll_wind_tunnel`
bookkeeping `launch_app()` does), and then invokes the *callbacks the widgets themselves hold*.

Four coverage layers are reported separately, and **no conclusion mixes them**:

| layer | meaning |
|---|---|
| **Real input** | OS-level mouse/keyboard injection (`SetCursorPos` + `mouse_event` / `SendInput`) |
| **Callback** | a live item's own callback, taken from `dpg.get_item_configuration(item)["callback"]` and dispatched through `dpg.run_callbacks` (DearPyGui's own arity-aware dispatcher) — i.e. *exactly* what a click fires, but without a physical input event; menu items, toolbar buttons, inspector widgets, the node-editor link callback and the diagram click router (`diagram.handle_diagram_click`) are all driven this way. `tags[...]` entries are used for viewport/render actions. |
| **State API** | direct `state.*` method call. **Not GUI coverage.** |
| **Manual** | a human would have to confirm it; not run here |

### 1.1 Layer matrix (workflow × layer actually used)

| # | workflow | Real input | Callback | State API | Manual | purely GUI? |
|---|---|---|---|---|---|---|
| 1 | Blank project → L0 Graph Edit | — | ✔ `File ▸ 新建空白模型` | — | — | yes |
| 2 | L0 add / connect / configure / delete + diagnostics | — | ✔ add-node menu, link callback, inspector widgets, canvas context-menu delete, Autolayout | — | — | yes¹ |
| 3 | L1/L2: add SwiGLU, rewire, Attention params, ledger | — | ✔ presets menu, diagram click, add-node menu, link callback, inspector widgets, node "查看内部 →" button | — | — | yes¹ |
| 4 | L3 materialisation + param edit changes code | — | ✔ breadcrumb, node button, L2 "查看底层算子图", convert button, inspector widget, Export Code | — | — | yes¹ |
| 5 | Selective weight sharing + pin baseline | — | ✔ presets menu, diagram click, weight-binding combo, ledger "锁定基准" | — | — | yes¹ |
| 6 | PHOTON + FFN-only MoD | — | ✔ presets menu, "编图模式", inspector `mod_capacity`, Export Code | — | — | yes¹ |
| 7 | Undo / redo / save / **reload** | — | ✔ inspector widgets, add-node menu, context-menu delete, Edit ▸ Undo/Redo, File ▸ Save | **✔ `state.load_loom()` only for the reload half** | — | **no — reload is 未经纯 GUI 验证** |
| 8 | Static analysis + Wind Tunnel + export | — | ✔ `tags["refresh_all"]` (ledger/lint), WT settings widgets, "启动风洞测试", Export Code | — | — | yes² |

¹ **Selection seam.** DearPyGui 2.3.1 exposes `get_selected_nodes` / `clear_selected_nodes` but **no
setter**, so no test process can put the node editor into "node selected". The inspector-driven
steps therefore inject the selection through the same seam the repository's own viewport tests use
(`monkeypatch` of `get_selected_node_ids` in `weasellm.ui.app` / `weasellm.ui.inspector`). The
inspector panel, its widgets and their callbacks are the real ones; **the selection itself is
simulated**, so those steps are "Callback + simulated selection", not 100 % pure GUI.
Real input was attempted for selection (`SetCursorPos` + `mouse_event`, window focused) and did
**not** reach DearPyGui's node editor — see §5.1.

² The Wind Tunnel itself is a real subprocess launched by the real button; its stdout is read back
by `state.poll_wind_tunnel` inside the frame loop, as in `launch_app`.

**No step is Manual.** No step is certified by State API alone except the reload half of workflow 7,
which is impossible through the GUI (bug **B1**: there is no File ▸ Open at all).

---

## 2. Verdicts

| # | Workflow | Verdict | GUI entry points exercised | Screenshots (scratch, `ui_dogfood/`) |
|---|---|---|---|---|
| 1 | Blank project → L0 Graph Edit | **PASS** | `文件 ▸ 新建空白模型`; `tags["view_kind"]` | `01_blank.png` |
| 2 | L0 add / connect / configure / delete | **PASS** | `编辑 ▸ 添加节点` menu (4 nodes); node-editor link drag callback (5 edges); inspector `subgraph` / `out_dim`; `整理排版 (L)`; canvas right-click `删除选中节点 (Delete)` | `02a_l0_chain.png`, `02c_after_delete.png` |
| 3 | L1/L2 edit + ledger | **PASS** | `预设 ▸ Llama`; L0 layer click router; `添加节点 ▸ SwiGLU`; 2 link callbacks; inspector `n_heads` / `n_kv_heads`; node button `查看内部 →` | `03a_L0_overview.png` … `03e_L2_attention.png` |
| 4 | L3 materialisation | **PASS** | breadcrumb `标准思考层`; `查看内部 →`; `查看底层算子图`; `转换为可编辑子图`; inspector `attn_softcap`; `导出代码` | `04a_l3_head_override_broken.png`, `04b_L3_derived.png`, `04c_L3_custom.png`, `04d_L3_param_edit.png` |
| 5 | Selective weight sharing | **PASS** | `预设 ▸ Selectively Tied`; L0 repeat click router; inspector weight-binding `mode` combo ×2; ledger `锁定基准` | `05a_selective_tied.png`, `05b_weight_binding_pinned.png` |
| 6 | PHOTON + FFN-only MoD | **PASS** | `预设 ▸ PHOTON MoD（分层 + MoD + FFN 选择性共享）`; `编图模式`; inspector `mod_capacity`; `导出代码` | `06a_photon_l0_edit.png`, `06b_mod_capacity.png`, `06c_mod_export.png` |
| 7 | Undo / redo / save / reload | **PASS** | inspector `mod_capacity` / `eps`; add-node + context-menu delete; `编辑 ▸ 撤销/重做`; `文件 ▸ 保存工程`; **`state.load_loom` (State API, no GUI Open)** | `07a_edited.png`, `07b_redone.png`, `07c_reloaded.png` |
| 8 | Static analysis / Wind Tunnel / export | **PASS** | `tags["refresh_all"]` (ledger lint); WT settings checkbox + 4 inputs; `启动风洞测试`; `导出代码` | `08a_static_analysis.png`, `08b_wind_tunnel.png`, `08c_export.png` |

---

## 3. What each workflow actually asserted

**1 — Blank project.** `新建空白模型` → 0 nodes, 0 edges, `subgraphs == {}`, `l3_graphs == {}`,
`l0_edit_mode is True`, `nav_stack[-1] == ("L0", …)`, `view_kind() == "graph"`, the L0 toggle now
reads `总览视图`, and a ledger exists for the empty model.

**2 — L0 nodes.** Added `TokenEmbedding`, `Repeat`, `RMSNorm`, `Linear` through the Add Node menu
(ids `tokenembedding_1`, `repeat_1`, `rmsnorm_1`, `linear_1`). A fresh Repeat is already rejected
(`Repeat references unknown subgraph ''`). Wired `in:ids → embedding:ids → repeat:x → rmsnorm:x →
linear:x → out:logits` through the node editor's **link callback** (5 edges). Configured
`Repeat.subgraph = "llama_block"` and `Linear.out_dim = "$vocab_size"` through the inspector widgets.
The linter then reports `Repeat references unknown subgraph 'llama_block'`, **rendered in the ledger**
(`[ERROR] …`), and the wiring produced no second error. `整理排版 (L)` tidied the canvas. Deleting the
Repeat through the canvas context menu flipped the diagnostic to
`Node 'rmsnorm_1' (RMSNorm) has no connection into its 'x' input port` — diagnostics react in both
directions. A blank project cannot own a block subgraph, which is bug **B2**.

**3 — L1/L2.** `预设 ▸ Llama` → L0 overview → layer-1 double-click via the diagram click router →
`L1:llama_block`. Added `SwiGLU` (id `swiglu_1`), linked `norm2:out → swiglu_1:x` and
`swiglu_1:out → res2:b` (see **B4**). Changed `attn.n_heads` `"$n_heads"→"8"` and
`attn.n_kv_heads` `"$n_kv_heads"→"4"` through the inspector: the ledger total moved
**343,213,056 → 351,601,664** (+8,388,608 from the wider K/V projections), with no error
diagnostics. Then the Attention node's own `查看内部 →` button opened `L2:attn` (module drawlist).
`n_heads` / `n_kv_heads` are *not* on the L2 panel — bug **B6**.

**4 — L3.** Two passes, both fully through the GUI:
*Consistency probe* (bug **B8**): override `n_heads = "8"` at L1, re-derive L3, press
`转换为可编辑子图`, press `导出代码` → the export dry-run fails with
`RuntimeError: shape '[2, 16, 4, 128]' is invalid for input of size 8192` (screenshot
`04a_l3_head_override_broken.png`).
*Clean pass*: fresh llama preset → `L3:llama_block.attn`, where
`l3_state_for_key == "derived"` and `blueprint.l3_graphs == {}` (browsing wrote nothing), derived
graph = `q_proj, k_proj, v_proj, sdpa, o_proj`. Pressing `转换为可编辑子图` (the exact button whose
callback is `_materialize_l3`) made it `custom` with **exactly** `{"llama_block.attn"}` in
`l3_graphs`. Editing `sdpa.attn_softcap = 12.5` through the inspector changed the next `导出代码`
bundle: `model.py` differs, contains `attn_softcap=12.5`, `self.q_proj` is emitted and the
`self.attn = Attention(…)` module is gone — the custom graph took over codegen.

**5 — Selective weight sharing.** `预设 ▸ Selectively Tied` → L1 (the L0 view renders the
*topological flow* here, so the dive target is the Repeat container `L0:repeat:layers`).
`resolve_weight_bindings` reports `ffn = repeat_shared`, `attn = unique`. The inspector weight-binding
`mode` combo set the FFN to `unique` → ledger **51,652,608 → 76,821,504** (de-duplication lost),
Attention stayed `unique`; setting it back to `repeat_shared` restored 51,652,608. `锁定基准`
(pin baseline) then set `baseline_params` to the current ledger total.

**6 — PHOTON + MoD.** `预设 ▸ PHOTON MoD（分层 + MoD + FFN 选择性共享）` (ships `enc1.mod_capacity = 0.5`, `mod_scope =
ffn_only`) → `编图模式` → inspector `mod_capacity = 0.25`. The ledger line becomes
`TARGET RATE = 25% (capacity) | ACTUAL RATE = N/A (not measured)`; `导出代码` emits `MoDWrapper(…)`
with `0.25` and the dry-run passes. (ACTUAL can never become a number — bug **B9**.)

**7 — Undo / redo / save / reload.** Base `blueprint_hash`; four edits through the GUI
(`enc1.mod_capacity → 0.375`, add `RMSNorm` — which is diagnosed as a dangling node — delete it again
via the context menu, `final_norm.eps → 0.0001`); `编辑 ▸ 撤销` ×4 restored the exact base hash
(`undo count matches the four edits`), `重做` ×4 restored the exact post-edit hash. `文件 ▸ 保存工程`
wrote `~/.weasellm/projects/untitled.loom` and cleared `dirty`. The studio was then **torn down**
(`destroy_context`) and **rebuilt** (`build_ui` on a fresh `AppState`); because there is no GUI Open
(**B1**), the reload used `state.load_loom(path)` — labelled **State API**, 未经纯 GUI 验证. Restored
`blueprint_hash` equals the saved one and the restored ledger total matches.

**8 — Analysis / Wind Tunnel / export.** Static analysis: the ledger (rendered by
`tags["refresh_all"]`) shows exactly one `[WARN]` line per `state.inf_full.diagnostics` entry and zero
errors. Wind Tunnel: uncheck `Synthetic (Smoke Test)`, `Dataset File = ui_dogfood/corpus.txt`
(80 real prose lines), `Max Tokens = 256`, `Seq Len = 64`, `Seeds = "42"`, then `启动风洞测试`; the
frame loop polls the subprocess, the plot fills, and bench.py reports
`Proxy val_ppl 3858.82` vs `LlamaBaseline val_ppl 654.15` (1 training step each — a smoke run), with
`mod_routing_mode=ema_threshold mod_active_rate=0.5531`. Export: `导出代码` wrote
`~/weasellm_exports/{full_model,wind_tunnel}` (180.7 M params for the reloaded PHOTON project),
`last_dry_run_ok == True`, and the bundle's own `bench.py --dry-run` passes standalone
(`bench.py --dry-run OK on cpu: loss=8.4164`).

---

## 4. Bugs found

> **Post-fix status (branch `rc1/dogfood-fixes`):** B1 was fixed separately on main (`File ▸ Open`),
> and B2 / B4 / B5 / B6 / B7 / B8 / B9 were fixed and re-verified — see §6. The text below is the
> original acceptance record of the *unfixed* build.

Severity is the integrator's call to re-triage; nothing here was fixed on this branch.

| id | severity | title | layer it was reached through |
|---|---|---|---|
| B1 | **High** | No File ▸ Open: a saved `.loom` cannot be reopened from the GUI | Callback |
| B2 | **High** | A blank project cannot be grown into a transformer (no way to create a block subgraph) | Callback |
| B4 | Medium | Two links into one input port are accepted silently; codegen silently keeps one producer | Callback |
| B8 | Medium | L3 conversion of an Attention with a node-level `n_heads` override produces an inconsistent graph | Callback |
| B9 | Medium | Measured MoD activation rate is printed but never captured; ledger ACTUAL can never leave N/A | Callback |
| B6 | Low | `n_heads` / `n_kv_heads` only editable as free text in the L1 inspector; not on the L2 panel | Callback |
| B7 | Low | Per-step wind-tunnel JSONL has no validation metrics (val_loss / val_ppl) | Callback |
| B5 | Low | Ticket/UI label mismatch: `新建空白工程` vs shipped `新建空白模型` | Callback |
| B3 | — | *(withdrawn — an early hypothesis that a Repeat naming an unknown subgraph passes lint silently; the run proved it **is** diagnosed, so no bug was filed)* | — |

Eight live bugs (B3 withdrawn during the run).

### B1 — no File ▸ Open (High)
The File menu contains only `新建空白模型`, `保存工程 (.loom) [Ctrl+S]`, `导出当前画布图片 (PNG)`.
`state.load_loom` exists and works, but **nothing in `weasellm/ui/` calls it** (grep: only
`state.py:851`). A user can save a project and never load it again; the alpha cannot reopen work.
*Evidence:* File menu labels + `app.py` has no `load_loom` reference; workflow 7 had to use State API.
*Suggested triage:* add `File ▸ 打开工程…` wired to `state.load_loom` (plus a dirty-project guard).

### B2 — blank project is a dead end (High)
`新建空白模型` yields `subgraphs == {}`, and no GUI action creates a subgraph. `Repeat.subgraph` is a
free-text field, so the only thing a user can type is a name that does not exist; the linter correctly
answers `Repeat references unknown subgraph 'llama_block'` but offers no way forward. A from-scratch
transformer is impossible without hand-editing JSON (which this dogfood forbids).
*Evidence:* `subgraphs={}` after New Blank; Add Node offers no "create subgraph"/template action;
`Make Unique` exists only at L1 (needs an existing block).
*Suggested triage:* "Add block subgraph" action at L0 edit mode (empty or from a template), or a
subgraph picker on the Repeat inspector.

### B4 — duplicate producer on one input port (Medium)
Dragging a second link into an occupied input (`res2:b`) is recorded by the link callback with no
diagnostic. Codegen then emits **only the later producer** (`self.res2(v_res1_out, v_swiglu_1_out)`)
while `self.ffn` is still constructed and counted — topology changes silently and the ledger does not
reflect it. *Evidence:* 2 edges into `res2:b` in the blueprint; exported `model.py` has `self.swiglu_1`
and no `v_ffn_out`; zero diagnostics. *Caveat:* whether a **physical** drag is blocked by DearPyGui is
unverified — the app's link callback accepts it. *Suggested triage:* reject a link whose target
attribute already has a source, or add an "input has multiple sources" lint error.

### B8 — node-level `n_heads` + L3 conversion = broken model (Medium)
`_derive_attention_graph` copies the node's `n_heads` into `SDPA_Core` but sets K/V `out_dim` to the
global `$kv_dim` (derived from `GlobalConfig.n_heads`/`n_kv_heads`). Override `n_heads` at the node and
convert: `k_proj.out_dim` stays 256 while `sdpa.n_kv_heads * (dim / n_heads)` is 512 → exported
`forward()` raises `RuntimeError: shape '[2, 16, 4, 128]' is invalid for input of size 8192`.
The GUI only surfaces it at the export dry-run. *Evidence:* `04a_l3_head_override_broken.png`;
`k_proj out_dim='$kv_dim'`, `sdpa n_heads='8'`, global `n_heads=16`.
*Suggested triage:* derive `$kv_dim` from the node's own head counts, or disable conversion when the
node overrides differ from GlobalConfig.

### B9 — measured MoD rate never captured (Medium)
`bench.py` prints `mod_routing_mode=ema_threshold mod_active_rate=0.5531`; `state.mod_actual_rate`
is initialised to `None` and **never assigned anywhere** (`grep mod_actual_rate`: only the reader in
`ledger._measured_activation_rate`). The ledger therefore shows `ACTUAL RATE = N/A (not measured)`
forever, even right after a real run. *Evidence:* WT output contains `mod_active_rate=0.5…`,
`state.mod_actual_rate is None`, ledger text `ACTUAL RATE = N/A`.
*Suggested triage:* parse the line in `poll_wind_tunnel` and assign `state.mod_actual_rate`.

### B6 — head counts are free text, and absent from L2 (Low)
`Attention.n_heads` / `n_kv_heads` ship as the symbolic strings `$n_heads` / `$n_kv_heads`. The L1
inspector renders every non-enum string as `mvInputText`, so a user types `8` and the parameter becomes
the **string** `"8"` (accepted; coerced later by `int()` in the registry/codegen). The L2 Attention
panel exposes `attn_mode`, `mask_type`, `rope_mode`, `qk_norm`, `value_residual`, `attn_softcap` —
but not the head counts. *Suggested triage:* an int widget with a `$var` toggle, plus head counts on
the L2 panel.

### B7 — no validation metrics in the machine-readable log (Low)
`train_one_run` writes `{model, seed, step, tokens, loss, train_ce_loss, train_aux_loss,
train_total_loss}` per step. `val_loss` / `val_ppl` / `tokens_per_sec` are returned and printed in the
final table, but never written to the JSONL that `state.poll_wind_tunnel` reads. The plot therefore
only ever shows training loss, and the session cannot persist validation quality.
*Suggested triage:* append a final per-run record (or per-step val fields) to the JSONL.

### B5 — label mismatch (Low)
The acceptance ticket says `新建空白工程`; the shipped item is `新建空白模型`
(`file.new`) and the Presets entry is `从零新建空白模型`. Documentation/label only.

---

## 5. Honest limitations of this dogfood

### 5.1 What could not be driven through the GUI
* **Node selection.** DearPyGui 2.3.1 has no `set_selected_nodes`. Synthetic OS clicks
  (`SetCursorPos` + `mouse_event`, window focused via `SetForegroundWindow`) did **not** register in
  the node editor in this environment (`get_selected_nodes` stayed empty), so selection is injected
  through the repository's existing test seam. Consequence: every step that needs a selected node
  (inspector param edits, context-menu delete) is *Callback + simulated selection*.
* **Loading a project.** No GUI entry point exists (**B1**) → State API, labelled as such.
* **A real mouse drag to create a link.** The link callback is the exact one a drag fires, but the
  gesture itself was not injected. Consequence: whether a physical drag can create the duplicate
  input link of **B4** is unverified.
* **Modals / file dialogs.** None exist (Save writes a fixed path, no Open, no Save-As).
* **A "run static analysis" button.** There is none; the ledger is recomputed and rendered by the
  shared refresh path (`tags["refresh_all"]`), which is what was driven.
* **GPU.** Everything ran on CPU (no CUDA build in this worktree). The Wind Tunnel used the real
  CPU path.

### 5.2 Other observations (not filed as bugs)
* The L0 view has two renderers: the layer **tower** (llama) and the **topological flow**
  (presets with weight bindings, e.g. `selectively_tied`). Only the tower exposes per-layer click
  targets; the flow exposes one Repeat container. Both dive into L1, so the driver accepts either.
* `load_preset` does not reset `l0_edit_mode`; after `新建空白模型` the next preset opens straight in
  L0 Graph Edit. Harmless but surprising; the driver normalises the view explicitly
  (`总览视图` / `编图模式`).
* `Save` writes `~/.weasellm/projects/untitled.loom` when `project_path` is unset, silently
  overwriting it — there is no Save-As. (Folded into the B1 triage suggestion.)
* The exported `bench.py` prints `[SMOKE TEST ONLY]` only for `--synthetic`; the dogfood's real-corpus
  run did not contain it, which is how the driver proves the non-synthetic path was used.

### 5.3 Scratch output
`ui_dogfood/*.png`, `ui_dogfood/run.log`, `ui_dogfood/corpus.txt` are scratch (PNGs are already
git-ignored by `.gitignore`). Committed evidence: `ui_dogfood/results.json` and
`ui_dogfood/RESULTS.md`.

---

## 6. Cross-worker artifact handoff (not part of this repo)

A minimal, GUI-produced bundle was published for the training (D) and independent-run (F) workers:

```
archloom-src\rc1-artifacts\bundle\
  architecture.json  full_model\{model.py,config.json,train_example.py}
  wind_tunnel\{bench.py,model_proxy.py,baseline_spec.json}
  model.loom  requirements.txt  MANIFEST.json  MANIFEST.sha256
```

* Producer: [`scripts/gui_export_bundle.py`](../scripts/gui_export_bundle.py) — **Callback layer
  only** (`预设 ▸ Llama`, five GlobalConfig inspector widgets, `导出代码`, `文件 ▸ 保存工程`).
* Model: Llama-style, **7,608,576 params** (`d_model 256`, `n_layers 8`, GQA `8/2`, SwiGLU, RMSNorm,
  RoPE, `vocab 8192`, tied head) — small enough to train on CPU.
* `MANIFEST.json` records the `.loom` SHA256 + blueprint hash, every file's SHA256, the exported git
  SHA, architecture/global_config/ledger, the diagnostics, a usage note for D/F, and **every GUI
  action tagged with its layer**.
* Verified from inside the bundle: `model.py --dry-run` → `DRY-RUN OK: logits shape=(2, 16, 8192)`;
  `wind_tunnel/bench.py --dry-run` → `bench.py --dry-run OK on cpu: loss=8.3669`;
  `AppState().load_loom("model.loom")` → 7,608,576 params, blueprint hash
  `3748b803…8298` (matches the manifest).

---

## 7. Regression status

`pytest -q` (full CPU suite) was run at the end of the original dogfood branch: **222 passed** — the
dogfood scripts and docs added no test-suite regression. On the `rc1/dogfood-fixes` branch the suite
is **230 passed** (the eight RC1 regression tests in `tests/test_rc1_dogfood_fixes.py`), and the
driver below was re-run: **8/8 PASS, exit 0**.

---

## 8. RC1 dogfood fixes (branch `rc1/dogfood-fixes`)

Every live finding from §4 was fixed without changing the architecture set or refactoring the UI.
The driver was updated from "assert the bug" to "assert the fixed workflow" and re-run.

| id | status | fix | evidence |
|---|---|---|---|
| B2 | **FIXED** | `Edit ▸ 新建模块子图` + a button next to the L0 `编图模式` toggle create a minimal valid block subgraph (RMSNorm → Attention → Add → RMSNorm → SwiGLU → Add, `x`/`out`); adding a `Repeat` auto-creates a block when its target is missing; the Repeat inspector uses a subgraph **chooser** that lists every registered block. | Workflow 2: blank → block_1 → Repeat (auto block) → combo selects block_1 → 5 links → `导出代码` `--dry-run` OK. |
| B4 | **FIXED** | `AppState.add_edge` (the shared helper behind the node-editor link callback) refuses a second incoming link, names the port and existing producer in `last_log`; `shape_infer` also reports a lint **error** for a loaded project with duplicates. | Workflow 3: the `swiglu_1:out → res2:b` drag is rejected, blueprint edge list unchanged, log names `res2:b`/`ffn:out`; pytest covers the legacy `.loom` lint. |
| B5 | **FIXED** | Ticket wording unified on the shipped label `新建空白模型` (`file.new`). | Workflow 1 asserts `t("file.new") == "新建空白模型"` and that the File menu shows it. |
| B6 | **FIXED** | `n_heads` / `n_kv_heads` are `mvInputInt` widgets with `min/max` clamping and GQA clamping (`n_kv_heads ≤ n_heads`); the L2 Attention panel shows both read-only. | Workflow 3 asserts the widget kind/min/max, that `8`/`4` are stored as **ints**, and that L2 renders `n_heads = 8 | n_kv_heads = 4`. |
| B7 | **FIXED** | `bench.py` `train_one_run` appends one final JSONL record with the measured `val_loss`/`val_ppl`; no val fields are written when the run had no validation batch. | Workflow 8 checks ≥2 records carry `val_loss`/`val_ppl`; pytest checks the no-val-batch case fabricates nothing. |
| B8 | **FIXED** | `_derive_attention_graph` emits **literal** `dim`/`kv_dim` whenever the node-level head counts differ from GlobalConfig (or `dim` is literal); unsatisfiable overrides are refused by `l3_conversion_blocker` with an actionable log. | Workflow 4 converts a node `4/1` override under global `8/4`, exports `k_proj.out_dim=64` matching SDPA, and runs a **real forward pass** (`FORWARD OK`). |
| B9 | **FIXED** | `poll_wind_tunnel` parses `mod_active_rate=<float>` into `state.mod_actual_rate`; the finish path repaints the ledger so `ACTUAL RATE` leaves `N/A`; a new run resets it and a non-MoD run keeps `N/A`. | Workflow 8 asserts `state.mod_actual_rate≈0.55` and `ACTUAL RATE = 55%` in the ledger; pytest covers a synthetic output and the `N/A` case. |
| B1 | fixed earlier on `main` | `File ▸ 打开工程 (.loom)… [Ctrl+O]` wired to the file dialog → `state.load_loom`. | Workflow 7 reloads through the exposed file-dialog callback (not State API). |

New/changed source files: `weasellm/ui/state.py`, `weasellm/ui/app.py`, `weasellm/ui/canvas.py`,
`weasellm/ui/inspector.py`, `weasellm/ui/diagram.py`, `weasellm/ui/ledger.py` (reader unchanged, now
fed), `weasellm/ui/i18n.py`, `weasellm/compiler/shape_infer.py`,
`weasellm/templates/bench.py.tmpl`, `weasellm/presets/llama.py`, `weasellm/presets/__init__.py`,
`scripts/gui_dogfood.py`, `docs/GUI_DOGFOOD.md`, and the new
[`tests/test_rc1_dogfood_fixes.py`](../tests/test_rc1_dogfood_fixes.py).
