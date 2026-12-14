# Auto Layout V2

Auto Layout V2 is the topology-driven layout for the WeaselLM node canvases
(L0 graph edit, L1 block canvas and L3 tensor graph).  It only changes layout
metadata - node positions, the per-graph `layout_mode`, and terminal port
defaults - and never touches topology, parameters, weight binding, exported
code or execution semantics.  No preset-specific coordinates are hard-coded and
structure is inferred from the DAG and node *types*, never from node names or
creation order.

## Engine

* **Layering**: longest-path Sugiyama ranks from DAG data dependency, with
  deterministic cycle peeling for hand-built loops.
* **Crossing reduction**: barycentre sweeps over the layered ordering, keeping
  the best (lowest crossing count) ordering found.
* **Spacing**: measured from each node's real footprint (default node box,
  Repeat container margins/routing channel, label strip, and the live widget
  size when the canvas has measured it), with explicit horizontal/vertical gaps.
* **Long chains**: wrap/snake onto multiple lines when the layout would exceed
  the comfortable canvas span instead of producing one unreadable line.
* **Determinism**: repeated layouts are identical and independent of the order
  of nodes/edges in the document.

## Semantic lanes (PHOTON / U-shape / skip-heavy graphs)

Semantic mode recognises matched Chunk/Unchunk compression and expands it into
four left-to-right lanes (`SEMANTIC_LANES`):

| Lane | Nodes in PHOTON | Meaning |
| --- | --- | --- |
| `encoder` | embed, chunk1, enc1, chunk2, enc2 | Compression arm, flow top to bottom. |
| `bottleneck` | lat1_fuse | Deepest hierarchy fusion (the U-turn); the Add that joins the encoder residual with the expansion arm. |
| `decoder` | unchunk2, unchunk1, unchunk1_norm, tok_fuse, local_dec | Expansion arm, mirroring the encoder and flowing bottom to top. |
| `head` | final_norm, lm_head | Fixed terminal chain at the far-right tail, laid out linearly. |

The six semantic rules are implemented in `weasellm/ui/layout.py`:

1. **Lanes** - nodes are partitioned into encoder/bottleneck/decoder/head by
   type and topology (compression depth, expansion reachability, terminal chain)
   and packed as separate columns.  The encoder and decoder columns are
   symmetric around the bottleneck column's centre line.  If the four lanes
   cannot all be identified, semantic mode falls back to the generic layered
   snake layout (`strategy="layered"`).
2. **Chunk/Unchunk symmetry** - an Unchunk is structurally matched to the
   Chunk of the same compression level it mirrors; matched pairs sit on the
   same flow row and mirror across the bottleneck axis.
3. **Adds hug their merge point** - every Add is placed beside the branches it
   joins (between its input lanes, within one row pitch of every input) rather
   than on a distant layer.
4. **Skips prefer the outer side** - the encoder/expansion rows leave the
   compression and expansion tracks indented inside the skip endpoints; each
   residual/skip edge's midpoint lies outside the bounding box of the nodes it
   skips.
5. **Head chain** - the terminal RMSNorm -> Linear chain ending at the graph
   sink gets its own tail lane, one node per row in a straight line.
6. **Within-layer ordering** - same-rank nodes sharing a lane are ordered by the
   barycentre (median) of their neighbours' rows; the generic layered mode
   keeps its barycentre sweeps.

`LayoutResult` exposes `lanes` (ordered lane node tuples), `lane_of`
(deterministic `(node_id, lane_name)` pairs), `features` (adds
`semantic_lanes`) and `segment_crossings` (real port-to-port intersections).

### Measured crossings

`segment_crossings` counts actual intersections between straight port-to-port
segments derived from laid-out node rects (right-centre output port to
left-centre input port; shared endpoints excluded), not the abstract
within-layer ordering metric.  Baseline is commit `8ee5ffc` (V2.1 semantic
U-shape), measured in the real 1680x1000 DearPyGui viewport by
`scripts/verify_layout_v2.py`.  Overlap count is 0 for every row.

| Architecture | Crossings before | Crossings after | Overlaps after | Strategy after |
| --- | ---: | ---: | ---: | --- |
| llama | 0 | 0 | 0 | layered (fallback) |
| looped | 0 | 0 | 0 | layered (fallback) |
| moe | 0 | 0 | 0 | layered (fallback) |
| photon | 2 | 0 | 0 | semantic-u (lanes) |
| photon_mod_loop | 2 | 0 | 0 | semantic-u (lanes) |
| selectively_tied | 0 | 0 | 0 | layered (fallback) |

PHOTON lane assignment: encoder = embed, chunk1, enc1, chunk2, enc2;
bottleneck = lat1_fuse; decoder = unchunk2, unchunk1, unchunk1_norm, tok_fuse,
local_dec; head = final_norm, lm_head.

PHOTON evidence (viewport 1680x1000, real node rects):
* Chunk/Unchunk symmetry: chunk1/unchunk1 share y = 1267, chunk2/unchunk2
  share y = 1723; both pairs mirror across x = 859 (the bottleneck lane centre,
  lat1_fuse's centre line).
* Adds: lat1_fuse (bottleneck) is between its encoder/decoder inputs; tok_fuse
  (decoder) joins the token residual; both are within one row pitch (228) of
  every merged branch and next to at least one of them.
* Head: final_norm -> lm_head are in the rightmost head lane, same x centre,
  consecutive rows (y 355 -> 127 in node centres, flow bottom-to-top).
* Skips: pe7 (enc1 -> lat1_fuse) midpoint (647.5, 1491.0) lies above the
  skipped-node bbox y >= 1677; pe8b (embed -> tok_fuse) midpoint (859.0, 925.0)
  lies above the skipped-node bbox y >= 993.
* Determinism/idempotence: two layouts produce identical positions; reversing
  node/edge document order and renaming ids preserves positions and lane
  assignment.

## Modes and shortcuts

| Mode | Shortcut | Menu | Behaviour |
| --- | --- | --- | --- |
| Horizontal | `L` | Edit -> Auto Layout: Horizontal | Left-to-right layered flow, wrapping long chains into snake lines. |
| Vertical | `Shift+L` | Edit -> Auto Layout: Vertical | Top-to-bottom layered flow, wrapping into snake columns. |
| Semantic | `G` | Edit -> Auto Layout: Semantic | Recognises matched Chunk/Unchunk, multi-level compression, lateral skips and Repeat. PHOTON-like graphs get the four semantic lanes above (encoder/bottleneck/decoder/head); unrecognised or unidentifiable structures fall back to the generic layered layout. |
| Compact | - | Edit -> Auto Layout: Compact | Dense layered variant with tighter gaps (extension slot, fully working). |

Edit menu options:

* **Fit to View after layout** - runs Fit All after applying the layout; Fit All
  frames the canvas area left of the right-hand Inspector panel.
* **Layout Selected Nodes Only** - lays out only the selected nodes as their own
  induced DAG; unselected nodes keep their user-set positions.

Automatic layout never runs on its own: it only runs when it is explicitly
requested from the menu, a shortcut or `state.auto_layout_active_graph()`.
Every layout call is exactly one Undo entry (redo restores the laid-out
coordinates); undo/redo restores positions, per-graph mode and terminal port
defaults together.

## Per-level layout storage

Positions, `port_positions` and `layout_mode` live on each graph
(`ArchBlueprint.graph`, each `SubgraphDef`, and each materialised L3 graph), so
L0/L1/L2/L3 canvases keep independent layout storage.  A derived L3 preview is
still a throw-away view that never mutates `blueprint`.

## Visuals

* **Semantic zoom** (node canvas): at >= 85% nodes show title + description +
  tech badges + tensor shapes + dive actions; at 55-85% the plain description
  is hidden; below 55% tech badges, tensor-shape suffixes and secondary dive
  buttons are hidden too.  Node titles and ports always stay visible.
* **Edge styles**: main data flow edges use the amber link style; cross-layer
  residual edges (edges that skip layers in the DAG layering) use the sage,
  thinner residual style.

## Tests and evidence

* `tests/test_auto_layout_v2.py` - zero overlap across Standard Transformer,
  Loop, MoE, PHOTON, PHOTON+Loop+MoD and a hand-built multi-branch DAG;
  crossing reduction vs naive order; semantic detection/fallback and name
  independence; determinism/creation-order independence; one-step undo/redo;
  mode switching; selected-only layout; per-level storage; export invariance;
  menu entries, shortcuts, fit-after, semantic zoom and edge styles; the six
  semantic lane rules (lanes, mirrored Chunk/Unchunk, Add hugging, outer skip
  routing, linear head tail, barycentre within-layer ordering) and before/after
  real segment crossing counts (2 -> 0 on PHOTON and PHOTON+Loop+MoD, 0 -> 0
  elsewhere).
* `tests/test_ui_layout_fixes.py` - the earlier layout/zoom/port/modal fixes.
* `scripts/verify_layout_v2.py` - real 1680x1000 DearPyGui viewport evidence,
  including `semantic_crossings` (before/after per preset) and `semantic_lanes`
  (lane assignment, symmetry, Add adjacency, head chain, skip midpoints).
