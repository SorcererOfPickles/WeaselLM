# GUI dogfood raw results

git: `2e63e5636cf3f2361a273842740ca7e9a85dad03`  |  duration: 28.5s

## 1. Blank project -> L0 Graph Edit — **PASS**
layers: Callback
- [PASS] new blank model is empty
- [PASS] blank has no edges
- [PASS] blank has no subgraphs
- [PASS] blank has no L3 graphs
- [PASS] L0 Graph Edit mode entered
- [PASS] view is the node editor
- [PASS] nav stack at L0
- [PASS] L0 edit-mode toggle shows '总览视图'
- [PASS] ledger exists for the blank model
- [PASS] File menu is reachable
- [PASS] File menu offers Open Project (.loom)
- [PASS] blank-project label is the shipped '新建空白模型'

## 2. L0 add / connect / configure / delete + diagnostics — **PASS**
layers: Callback
- [PASS] Edit menu created a block subgraph
- [PASS] new block has the minimal valid structure
- [PASS] new block exposes x -> out ports
- [PASS] new block ships 9 resolving edges
- [PASS] L0 toolbar has a new-block button
- [PASS] toolbar action created a second block
- [PASS] four L0 nodes added
- [PASS] node ids match the registry naming
- [PASS] adding Repeat auto-created its referenced subgraph
- [PASS] auto-created subgraph is a valid block (not a dangling name)
- [PASS] Repeat.subgraph is a chooser (not free text)
- [PASS] chooser lists every registered block subgraph
- [PASS] Repeat references the block created by the GUI action
- [PASS] chain edges wired through the GUI link callback
- [PASS] inspector wrote Linear.out_dim
- [PASS] the Repeat binding is no longer an unknown-subgraph error
- [PASS] the fully wired blank project is error-free
- [PASS] blank -> new block -> Repeat -> connect exports successfully
- [PASS] Repeat deleted
- [PASS] diagnostics react to the deletion

## 3. L1/L2 edit: add SwiGLU, rewire, Attention params, ledger — **PASS**
layers: Callback
- [PASS] llama preset loaded
- [PASS] L0 overview rendered
- [PASS] double-click on layer 1 dives to L1 llama_block
- [PASS] L1 canvas is a node editor
- [PASS] SwiGLU added inside the block
- [PASS] SwiGLU linked into the block
- [PASS] a second producer on one input port is rejected (blueprint unchanged)
- [PASS] the rejection names the port and the existing producer
- [PASS] the rejection is surfaced in the log panel
- [PASS] codegen still uses the surviving producer
- [PASS] inspector renders n_heads / n_kv_heads as mvInputInt
- [PASS] head widgets clamp their range
- [PASS] inspector stored the new head counts as ints
- [PASS] ledger params changed with the Attention config
- [PASS] no new error diagnostics
- [PASS] L2 attention view entered
- [PASS] L2 view is the module drawlist
- [PASS] L2 attention panel shows the head counts read-only

## 4. L3 materialisation of Attention + param edit changes code — **PASS**
layers: Callback
- [PASS] head-override L3 conversion is offered (not silently disabled)
- [PASS] head-override L3 export verifies (no reshape crash)
- [PASS] K/V projections use literal widths that match SDPA_Core
- [PASS] SDPA_Core inherits the node head counts
- [PASS] exported head-override model runs a real forward pass
- [PASS] L3 view entered
- [PASS] L3 key is scoped
- [PASS] derived L3 view is read-only
- [PASS] browsing L3 wrote nothing
- [PASS] L3 canvas renders the derived graph
- [PASS] derived graph has the Attention decomposition
- [PASS] convert button is enabled
- [PASS] L3 graph is custom after conversion
- [PASS] exactly one scoped L3 key was created
- [PASS] baseline export produced model.py
- [PASS] L3 node param stored
- [PASS] export after the L3 edit succeeded
- [PASS] emitted model code changed
- [PASS] emitted code carries the edited L3 param
- [PASS] materialised L3 graph took over codegen (no Attention module for attn)

## 5. Selective weight sharing (FFN shared, Attention unique) + pin baseline — **PASS**
layers: Callback
- [PASS] selectively_tied loaded
- [PASS] inside llama_block
- [PASS] preset ships FFN shared
- [PASS] preset ships Attention unique
- [PASS] GUI combo made the FFN unique
- [PASS] Attention stayed unique
- [PASS] ledger de-duplicated params changed
- [PASS] GUI combo restored FFN sharing
- [PASS] ledger returned to the shared param count
- [PASS] baseline pinned to the current architecture

## 6. PHOTON + FFN-only MoD (mod_capacity via inspector, MoD wrapper in code) — **PASS**
layers: Callback
- [PASS] photon_mod_loop loaded
- [PASS] preset ships mod_capacity 0.5
- [PASS] preset ships ffn_only scope
- [PASS] L0 graph edit mode on
- [PASS] inspector wrote mod_capacity
- [PASS] ledger MoD TARGET reflects the new capacity
- [PASS] ledger still reports ACTUAL as unmeasured
- [PASS] MoD export verified
- [PASS] emitted code contains the MoD wrapper
- [PASS] MoD wrapper carries the configured capacity
- [PASS] MoD wrapper names the causal routing mode (never legacy)

## 7. Undo / redo / save / close / reload — **PASS**
layers: Callback
- [PASS] RMSNorm added for the undo test
- [PASS] dangling node is diagnosed
- [PASS] added node removed again
- [PASS] graph is valid after the add/delete pair
- [PASS] edits changed the project
- [PASS] undo returned to the pre-edit project
- [PASS] undo count matches the four edits
- [PASS] redo restored every edit
- [PASS] redo count matches
- [PASS] first save opens the in-app file browser
- [PASS] project file written
- [PASS] saved file is a .loom
- [PASS] the first save wrote a project package folder
- [PASS] the package folder became the export target
- [PASS] project is clean after save
- [PASS] the browser closed after save
- [PASS] rebuilt studio starts from the default preset
- [PASS] File menu offers Open Project
- [PASS] Open uses the same in-app file browser
- [PASS] restored blueprint_hash equals the saved one
- [PASS] restored ledger matches the saved ledger
- [PASS] restored project is the saved architecture

## 8. Static analysis + Wind Tunnel (real corpus) + PyTorch export — **PASS**
layers: Callback
- [PASS] static analysis results are rendered in the ledger
- [PASS] no error-level diagnostics on the exported architecture
- [PASS] wind-tunnel settings applied to the app state
- [PASS] wind tunnel subprocess started
- [PASS] wind tunnel finished
- [PASS] wind tunnel produced loss points
- [PASS] wind-tunnel log exists
- [PASS] metrics were emitted
- [PASS] val_ppl produced for both models
- [PASS] per-step JSONL carries the training loss
- [PASS] JSONL carries measured validation metrics (one final record per run)
- [PASS] wind tunnel reported a measured MoD activation rate
- [PASS] state.mod_actual_rate captured the measured rate
- [PASS] wind tunnel printed per-layer MoD activation rates
- [PASS] state captured per-layer MoD rates (target capacity is not the compute ratio)
- [PASS] last_run.json persists the per-layer Mixture-of-Depths activation
- [PASS] ledger ACTUAL cell shows the measured rate
- [PASS] ledger no longer reports ACTUAL as N/A
- [PASS] ledger lists per-layer MoD activation (target vs measured)
- [PASS] ledger states that target capacity is not the compute ratio
- [PASS] non-synthetic run really used the local corpus
- [PASS] export action verified the model
- [PASS] export target is the saved project package
- [PASS] the package folder holds the .loom next to the export bundle
- [PASS] bundle contains full_model/model.py
- [PASS] bundle contains full_model/config.json
- [PASS] bundle contains wind_tunnel/bench.py
- [PASS] bundle contains wind_tunnel/model_proxy.py
- [PASS] bundle contains wind_tunnel/baseline_spec.json
- [PASS] bundle contains architecture.json
- [PASS] exported bench.py --dry-run passes
