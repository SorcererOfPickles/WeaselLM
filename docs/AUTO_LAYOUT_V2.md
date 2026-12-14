# Auto Layout V2

Auto Layout V2 is the topology-driven layout for the WeaselLM node canvases
(L0 graph edit, L1 block canvas and L3 tensor graph).  It only changes layout
metadata — node positions, the per-graph `layout_mode`, and terminal port
defaults — and never touches topology, parameters, weight binding, exported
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

## Modes and shortcuts

| Mode | Shortcut | Menu | Behaviour |
| --- | --- | --- | --- |
| Horizontal | `L` | Edit → Auto Layout: Horizontal | Left-to-right layered flow, wrapping long chains into snake lines. |
| Vertical | `Shift+L` | Edit → Auto Layout: Vertical | Top-to-bottom layered flow, wrapping into snake columns. |
| Semantic | `G` | Edit → Auto Layout: Semantic | Recognises matched Chunk/Unchunk, multi-level compression, lateral skips and Repeat. PHOTON-like graphs get a symmetric U-shape (compression arm down the left, expansion arm up the right, residuals bridging the arms). Unrecognised structures fall back to the generic layered layout. |
| Compact | — | Edit → Auto Layout: Compact | Dense layered variant with tighter gaps (extension slot, fully working). |

Edit menu options:

* **Fit to View after layout** — runs Fit All after applying the layout; Fit All
  frames the canvas area left of the right-hand Inspector panel.
* **Layout Selected Nodes Only** — lays out only the selected nodes as their own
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

* **Semantic zoom** (node canvas): at ≥85% nodes show title + description +
  tech badges + tensor shapes + dive actions; at 55–85% the plain description
  is hidden; below 55% tech badges, tensor-shape suffixes and secondary
  dive buttons are hidden too.  Node titles and ports always stay visible.
* **Edge styles**: main data flow edges use the amber link style; cross-layer
  residual edges (edges that skip layers in the DAG layering) use the sage,
  thinner residual style.

## Tests and evidence

* `tests/test_auto_layout_v2.py` — zero overlap across Standard Transformer,
  Loop, MoE, PHOTON, PHOTON+Loop+MoD and a hand-built multi-branch DAG; crossing
  reduction vs naive order; semantic detection/fallback and name independence;
  determinism/creation-order independence; one-step undo/redo; mode switching;
  selected-only layout; per-level storage; export invariance; menu entries,
  shortcuts, fit-after, semantic zoom and edge styles.
* `tests/test_ui_layout_fixes.py` — the earlier layout/zoom/port/modal fixes.
* `scripts/verify_layout_v2.py` — real 1680x1000 DearPyGui viewport evidence.
