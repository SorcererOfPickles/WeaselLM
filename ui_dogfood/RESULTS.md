# GUI dogfood raw results

git: `3a405429335b2510abbf1954c6a2104f585aef32`  |  duration: 26.5s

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

## 2. L0 add / connect / configure / delete + diagnostics — **PASS**
layers: Callback
- [PASS] four L0 nodes added
- [PASS] node ids match the registry naming
- [PASS] a fresh Repeat is rejected by the linter
- [PASS] chain edges wired through the GUI link callback
- [PASS] inspector wrote Repeat.subgraph
- [PASS] inspector wrote Linear.out_dim
- [PASS] naming a missing subgraph is diagnosed (not silently ignored)
- [PASS] the linter reports it in the ledger panel
- [PASS] the wiring itself produced no other error
- [PASS] blank project owns no block subgraph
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
- [PASS] both producers are recorded in the blueprint
- [PASS] inspector stored the new head counts
- [PASS] ledger params changed with the Attention config
- [PASS] no new error diagnostics
- [PASS] L2 attention view entered
- [PASS] L2 view is the module drawlist

## 4. L3 materialisation of Attention + param edit changes code — **PASS**
layers: Callback
- [PASS] breadcrumb returned to L1
- [PASS] head-override L3 build is rejected by the export dry-run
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

## 7. Undo / redo / save / close / reload — **PASS**
layers: Callback, State API
- [PASS] RMSNorm added for the undo test
- [PASS] dangling node is diagnosed
- [PASS] added node removed again
- [PASS] graph is valid after the add/delete pair
- [PASS] edits changed the project
- [PASS] undo returned to the pre-edit project
- [PASS] undo count matches the four edits
- [PASS] redo restored every edit
- [PASS] redo count matches
- [PASS] project file written
- [PASS] saved file is a .loom
- [PASS] project is clean after save
- [PASS] rebuilt studio starts from the default preset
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
- [PASS] wind tunnel reported a measured MoD activation rate
- [PASS] ledger still shows ACTUAL as unmeasured
- [PASS] non-synthetic run really used the local corpus
- [PASS] export action verified the model
- [PASS] bundle contains full_model/model.py
- [PASS] bundle contains full_model/config.json
- [PASS] bundle contains wind_tunnel/bench.py
- [PASS] bundle contains wind_tunnel/model_proxy.py
- [PASS] bundle contains wind_tunnel/baseline_spec.json
- [PASS] bundle contains architecture.json
- [PASS] exported bench.py --dry-run passes
