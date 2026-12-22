"""Canonical Loop/Repeat semantics shared by the compiler and the GUI.

A ``Repeat`` node is either:

* ``mode="loop"`` -- a **Loop** node.  Its body is ``body_layers`` independent copies
  of the referenced subgraph (each copy owns its own weights) and the whole body is
  executed ``times`` passes.  Whether a component (Attention / FFN / Norm / ...) reuses
  its parameters across passes is controlled by the body nodes' own
  ``weight_binding``: ``repeat_shared`` means "shared across loop passes", while
  ``unique`` means "a separate parameter set per pass".
* ``mode="stack"`` -- a static expanded stack of ``times`` independent layers (the
  historical non-loop Repeat, e.g. selectively_tied).  Here ``repeat_shared`` means
  sharing across the expanded layers.

Legacy blueprints (``share_weights`` / ``inner_layers``) are still understood so an
un-migrated in-memory blueprint analyses with the old meaning; ``migrate_legacy_blueprint``
rewrites them to the canonical fields with a warning.
"""

from __future__ import annotations

from dataclasses import dataclass

from weasellm.compiler.weight_binding import BINDABLE_NODE_TYPES
from weasellm.schema import ArchBlueprint

VALID_MODES = ("loop", "stack")


@dataclass(frozen=True)
class RepeatSpec:
    """Effective loop/stack semantics of one Repeat node."""

    mode: str
    times: int
    body_layers: int
    legacy_all_shared: bool = False
    has_unique_components: bool = False
    body_subgraph: str | None = None

    @property
    def is_loop(self) -> bool:
        return self.mode == "loop"

    @property
    def copies_per_pass(self) -> int:
        """Body block copies executed/owned on the shared-across-passes fast path."""
        return self.body_layers if self.is_loop else self.times

    @property
    def all_shared_across_passes(self) -> bool:
        """True when no body component is unshared across passes (fast loop path)."""
        return self.is_loop and (self.legacy_all_shared or not self.has_unique_components)

    @property
    def physical_count(self) -> int:
        """Distinct body blocks owned (before multiplying by subgraph depth)."""
        return self.body_layers if self.is_loop else self.times

    @property
    def execution_count(self) -> int:
        """Block executions per forward when the subgraph is a single block."""
        return self.body_layers * self.times if self.is_loop else self.times


def _to_int(value, default: int, blueprint: ArchBlueprint | None) -> int:
    if isinstance(value, str) and value.startswith("$"):
        name = value[1:]
        if blueprint is not None and hasattr(blueprint.global_config, name):
            value = getattr(blueprint.global_config, name)
        else:
            return default
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def repeat_mode_from_params(params: dict) -> str:
    if "mode" in params:
        return str(params.get("mode", "stack"))
    if "share_weights" in params:
        return "loop" if bool(params.get("share_weights", False)) else "stack"
    return "stack"


def is_legacy_repeat_params(params: dict) -> bool:
    return "mode" not in params and (
        "share_weights" in params or "inner_layers" in params
    )


def _loop_spec(
    params: dict,
    blueprint: ArchBlueprint | None,
    *,
    times: int,
    body_layers: int,
    legacy_all_shared: bool,
    sg_name: str,
) -> RepeatSpec:
    has_unique = False
    if not legacy_all_shared and blueprint is not None and sg_name in blueprint.subgraphs:
        sg = blueprint.subgraphs[sg_name]
        has_unique = any(
            n.type in BINDABLE_NODE_TYPES
            and not (
                isinstance(n.params.get("weight_binding"), dict)
                and str(n.params["weight_binding"].get("mode", "unique"))
                in ("repeat_shared", "group_shared", "explicit")
            )
            for n in sg.nodes
        )
    return RepeatSpec(
        mode="loop",
        times=times,
        body_layers=body_layers,
        legacy_all_shared=legacy_all_shared,
        has_unique_components=has_unique,
        body_subgraph=sg_name or None,
    )


def node_loop_spec(
    node_type: str,
    params: dict,
    blueprint: ArchBlueprint | None = None,
) -> RepeatSpec:
    """Effective semantics for a ``Loop`` node or a (legacy) ``Repeat`` node."""
    if node_type == "Loop":
        times = max(1, _to_int(params.get("times", 1), 1, blueprint))
        body_layers = max(1, _to_int(params.get("body_layers", 1), 1, blueprint))
        return _loop_spec(
            params,
            blueprint,
            times=times,
            body_layers=body_layers,
            legacy_all_shared=False,
            sg_name=str(params.get("subgraph", "")),
        )
    return repeat_spec(params, blueprint)


def repeat_spec(
    params: dict,
    blueprint: ArchBlueprint | None = None,
) -> RepeatSpec:
    """Return effective Repeat semantics without mutating *params* (accepts legacy fields)."""
    mode = repeat_mode_from_params(params)
    times = max(1, _to_int(params.get("times", 1), 1, blueprint))
    legacy = is_legacy_repeat_params(params)
    if mode != "loop":
        return RepeatSpec(mode="stack", times=times, body_layers=1)

    raw_body = params.get("body_layers", params.get("inner_layers", 1))
    body_layers = max(1, _to_int(raw_body, 1, blueprint))
    legacy_all_shared = legacy and bool(params.get("share_weights", False))
    return _loop_spec(
        params,
        blueprint,
        times=times,
        body_layers=body_layers,
        legacy_all_shared=legacy_all_shared,
        sg_name=str(params.get("subgraph", "")),
    )
