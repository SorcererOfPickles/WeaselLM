"""Model-weight migration from native modules to materialized (L3) module graphs.

When an ``Attention`` module is explicitly converted into an editable L3 subgraph,
the parameters that used to live directly on the native module move one level down
into the generated ``SDPA_Core`` child::

    layers.0.attn.lam_v          -> layers.0.attn.sdpa.lam_v
    layers.0.attn.q_norm.weight  -> layers.0.attn.sdpa.q_norm.weight
    layers.0.attn.k_norm.weight  -> layers.0.attn.sdpa.k_norm.weight

The q/k/v/o projection keys are siblings of the L3 node and do not move.  A plain
``strict=True`` load of an old native checkpoint therefore fails on exactly those
renamed keys.  This module performs that rename in a verifiable, non-silent way.

Support matrix
--------------
* **Model-only restore is supported.**  :func:`migrate_state_dict` renames the
  keys, verifies shape and dtype for every key, preserves the identity of tensors
  that were shared by the source checkpoint, and then loads with
  ``strict=True``.
* **Full-training resume after conversion is NOT supported.**
  ``optimizer_state_migration_supported()`` returns ``False``.  Optimizer state is
  keyed by parameter index/order inside ``optimizer.state_dict()["param_groups"]``
  and ``state``; several schedulers additionally key it by parameter name.  A
  materialized L3 graph changes the module tree and therefore the parameter
  order/identity, so ``step`` / ``exp_avg`` / ``exp_avg_sq`` cannot be attached to
  the right parameters without guessing.  :func:`migrate_training_checkpoint`
  raises :class:`NotImplementedError` instead of pretending otherwise.

The rename table in :data:`L3_PARAM_RENAMES` was derived empirically (not guessed)
by diffing the emitted ``model.py`` / ``state_dict()`` of a native versus a
materialized Attention for the llama and photon presets, with ``qk_norm`` and
``value_residual`` both on and off.  ``SDPA_Core`` owns exactly those three
parameters; there are no other parameter-bearing children hidden by the
conversion.

CLI
---
::

    python -m weasellm.compiler.checkpoint_migration \
        --checkpoint old.pt --model-dir exported_bundle --dry-run

The CLI prints the :class:`MigrationReport` as JSON.  Without ``--dry-run`` it
loads the migrated weights (strict) and, when ``--out`` is given, writes the
migrated model-only state dict.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

__all__ = [
    "L3_PARAM_RENAMES",
    "CheckpointMigrationError",
    "MigrationReport",
    "build_key_map",
    "migrate_state_dict",
    "migrate_training_checkpoint",
    "optimizer_state_migration_supported",
    "plan_migration",
    "load_exported_model",
]

#: Generated L3 module classes are named ``L3Module_<CamelCased-L3-key>`` by
#: ``weasellm.compiler.codegen``.  This prefix is how migration recognises a
#: module that a materialized graph took over.
L3_MODULE_PREFIX = "L3Module_"

#: Rule table: ``L3 node type -> {native-parent-local name -> name relative to
#: that L3 node}``.
#:
#: ``Attention`` materializes into ``Linear(q/k/v/o) + SDPA_Core``.  The
#: projections stay direct children of the L3 module, hence unchanged.  The
#: three parameters that the native ``Attention`` kept directly on itself are
#: now owned by ``SDPA_Core`` and gain the L3 node id as a path component.
#: The local names themselves do not change, so each entry maps a name to
#: itself.
L3_PARAM_RENAMES: dict[str, dict[str, str]] = {
    "SDPA_Core": {
        "lam_v": "lam_v",
        "q_norm.weight": "q_norm.weight",
        "k_norm.weight": "k_norm.weight",
    }
}

#: Overrides for :func:`build_key_map`.  Either a layout override
#: ``{module path: {old local suffix: new local suffix}}`` or an explicit
#: full-key override ``{old key: new key}``.  The former is only needed for
#: hand-built L3 graphs whose attention core is not named ``sdpa`` (or when a
#: module has several ``SDPA_Core`` children); the latter is an escape hatch for
#: unusual manual graphs.
L3Overrides = Mapping[str, Mapping[str, str] | str]


@dataclass
class MigrationReport:
    """Outcome of a checkpoint migration.

    ``renamed`` lists only pairs whose key actually changed; ``unchanged`` counts
    every source key that was carried over under its old name.  ``missing`` and
    ``unexpected`` are computed after renaming, against the target model's
    ``state_dict()`` keys.  Shape mismatch tuples are
    ``(old_key, new_key, old_shape, new_shape)``; dtype mismatch tuples are
    ``(old_key, new_key, old_dtype, new_dtype)``.
    """

    renamed: list[tuple[str, str]] = field(default_factory=list)
    unchanged: int = 0
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    shape_mismatches: list[tuple[str, str, tuple[int, ...], tuple[int, ...]]] = field(
        default_factory=list
    )
    dtype_mismatches: list[tuple[str, str, str, str]] = field(default_factory=list)
    shared_params_checked: int = 0
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly view (tuples become lists/objects)."""
        return {
            "renamed": [[old, new] for old, new in self.renamed],
            "unchanged": self.unchanged,
            "missing": list(self.missing),
            "unexpected": list(self.unexpected),
            "shape_mismatches": [
                {
                    "old_key": old,
                    "new_key": new,
                    "old_shape": list(old_shape),
                    "new_shape": list(new_shape),
                }
                for old, new, old_shape, new_shape in self.shape_mismatches
            ],
            "dtype_mismatches": [
                {
                    "old_key": old,
                    "new_key": new,
                    "old_dtype": old_dtype,
                    "new_dtype": new_dtype,
                }
                for old, new, old_dtype, new_dtype in self.dtype_mismatches
            ],
            "shared_params_checked": self.shared_params_checked,
            "ok": self.ok,
        }


class CheckpointMigrationError(RuntimeError):
    """A migration could not be applied without losing information.

    The :class:`MigrationReport` that describes the failure is attached as
    ``.report`` (it is ``None`` only for structural errors detected before a
    report could be built, e.g. an ambiguous L3 layout).
    """

    def __init__(self, message: str, report: MigrationReport | None = None) -> None:
        super().__init__(message)
        self.report = report


def _class_name(module: nn.Module) -> str:
    return type(module).__name__


def _direct_children_of_type(module: nn.Module, type_name: str) -> list[str]:
    return [name for name, child in module.named_children() if _class_name(child) == type_name]


def _is_l3_module(module: nn.Module) -> bool:
    return _class_name(module).startswith(L3_MODULE_PREFIX)


def _infer_l3_layout(new_model: nn.Module) -> dict[str, dict[str, str]]:
    """Infer converted-module paths and nested-parameter rules from *new_model*.

    A module is considered converted when it is a generated ``L3Module_*`` class,
    or (defensive fallback for hand-written models) when it directly owns an
    ``SDPA_Core`` child.  A converted module with more than one direct
    ``SDPA_Core`` child is ambiguous: an old ``lam_v`` could belong to either, so
    the layout cannot be inferred and migration must fail loudly.
    """
    layout: dict[str, dict[str, str]] = {}
    for path, module in new_model.named_modules():
        sdpa_children = _direct_children_of_type(module, "SDPA_Core")
        if not _is_l3_module(module) and not sdpa_children:
            continue
        if len(sdpa_children) > 1:
            raise CheckpointMigrationError(
                f"Module {path or '<root>'!r} owns {len(sdpa_children)} direct SDPA_Core "
                f"children ({', '.join(sdpa_children)}); cannot infer which one owns "
                "lam_v/q_norm/k_norm. Pass an explicit l3_overrides mapping for this "
                "module path."
            )
        rules: dict[str, str] = {}
        if sdpa_children:
            core = sdpa_children[0]
            for old_local, new_local in L3_PARAM_RENAMES["SDPA_Core"].items():
                rules[old_local] = f"{core}.{new_local}"
        layout[path] = rules
    return layout


def _resolve_l3_layout(
    new_model: nn.Module,
    l3_overrides: L3Overrides | None,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    layout = _infer_l3_layout(new_model)
    explicit: dict[str, str] = {}
    if l3_overrides:
        for path, rules in l3_overrides.items():
            if not isinstance(path, str):
                raise TypeError("l3_overrides keys must be module paths or old state-dict keys")
            if isinstance(rules, str):
                explicit[path] = rules
                continue
            if not isinstance(rules, Mapping):
                raise TypeError(
                    "l3_overrides values must be {old_local: new_local} mappings or new keys"
                )
            merged = layout.setdefault(path, {})
            for old_local, new_local in rules.items():
                if not isinstance(old_local, str) or not isinstance(new_local, str):
                    raise TypeError("l3_overrides entries must be str -> str")
                merged[old_local] = new_local
    return layout, explicit


def build_key_map(
    old_state_dict: Mapping[str, torch.Tensor],
    new_model: nn.Module,
    l3_overrides: L3Overrides | None = None,
) -> dict[str, str]:
    """Map old checkpoint keys to new target-model keys for converted modules only.

    The returned mapping contains every source key that lives under a converted
    module (identity entries included, so callers can see the complete converted
    namespace).  Keys outside converted modules are deliberately absent and are
    carried over unchanged by :func:`migrate_state_dict`.

    ``l3_overrides`` supplements/overrides the inferred layout with
    ``{module_path: {old_local: new_local}}`` or, as an escape hatch, explicit
    ``{old_key: new_key}`` pairs.  It is only needed for hand-built L3 graphs
    whose attention core is not named ``sdpa`` (or when a module has several
    ``SDPA_Core`` children).
    """
    layout, explicit = _resolve_l3_layout(new_model, l3_overrides)
    if not layout and not explicit:
        return {}

    # Longest path first: a nested converted module wins over its converted parent.
    paths = sorted(layout, key=len, reverse=True)
    key_map: dict[str, str] = {}
    for old_key in old_state_dict:
        if not isinstance(old_key, str):
            raise TypeError(f"state-dict keys must be str, got {type(old_key).__name__}")
        owner: str | None = None
        for path in paths:
            prefix = f"{path}." if path else ""
            if path == "" or old_key.startswith(prefix):
                owner = path
                break
        if owner is None:
            continue
        prefix = f"{owner}." if owner else ""
        local = old_key[len(prefix) :]
        new_local = layout[owner].get(local, local)
        key_map[old_key] = f"{prefix}{new_local}"
    for old_key, new_key in explicit.items():
        if old_key in old_state_dict:
            key_map[old_key] = new_key
    return key_map


def _shared_parameter_groups(
    model: nn.Module,
) -> list[list[tuple[str, nn.Parameter]]]:
    """Groups of parameter names bound to the same ``nn.Parameter`` object."""
    groups: dict[int, list[tuple[str, nn.Parameter]]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(param), []).append((name, param))
    return [group for group in groups.values() if len(group) > 1]


def _check_shared_parameter_bindings(
    migrated: Mapping[str, torch.Tensor],
    new_model: nn.Module,
    report: MigrationReport,
) -> int:
    """Verify that every shared parameter group gets one consistent source value.

    Returns the number of shared groups checked.  If the source checkpoint holds
    *different* values for two modules that the new model binds to one
    ``nn.Parameter``, loading both keys would silently keep whichever copy was
    written last, so this raises instead.
    """
    checked = 0
    for group in _shared_parameter_groups(new_model):
        names = [name for name, _ in group]
        if not all(name in migrated for name in names):
            continue
        tensors = [migrated[name] for name in names]
        if not all(isinstance(t, torch.Tensor) for t in tensors):
            continue
        ref = tensors[0]
        # Shape/dtype mismatches are reported separately for every key.
        if not all(t.shape == ref.shape and t.dtype == ref.dtype for t in tensors[1:]):
            continue
        if not all(t is ref or torch.equal(ref, t) for t in tensors[1:]):
            report.ok = False
            raise CheckpointMigrationError(
                "Shared-parameter conflict: the target model binds "
                f"{', '.join(names)} to one nn.Parameter, but the source checkpoint "
                "contains different values for those keys. Migration cannot preserve "
                "both without silently discarding one.",
                report,
            )
        checked += 1
    return checked


def plan_migration(
    old_state_dict: Mapping[str, torch.Tensor],
    new_model: nn.Module,
    *,
    l3_overrides: L3Overrides | None = None,
) -> tuple[dict[str, torch.Tensor], MigrationReport]:
    """Build the migrated state dict and verify it, without touching *new_model*.

    This is the non-mutating half of :func:`migrate_state_dict`; the CLI's
    ``--dry-run`` uses it.  It never raises for shape/dtype/missing/unexpected
    problems (those are recorded in the report); it does raise for a structurally
    ambiguous L3 layout or a shared-parameter conflict.
    """
    if not isinstance(old_state_dict, Mapping):
        raise TypeError("old_state_dict must be a mapping of str -> Tensor")
    expected = new_model.state_dict()
    key_map = build_key_map(old_state_dict, new_model, l3_overrides)

    migrated: dict[str, torch.Tensor] = {}
    source_of: dict[str, str] = {}
    report = MigrationReport()
    for old_key, value in old_state_dict.items():
        if not isinstance(value, torch.Tensor):
            report.ok = False
            raise CheckpointMigrationError(
                f"Checkpoint entry {old_key!r} is {type(value).__name__}, not a tensor. "
                "migrate_state_dict only accepts a model-only state dict.",
                report,
            )
        new_key = key_map.get(old_key, old_key)
        if new_key in migrated:
            report.ok = False
            raise CheckpointMigrationError(
                f"Two source keys ({source_of[new_key]!r} and {old_key!r}) map to the same "
                f"target key {new_key!r}; refusing to overwrite.",
                report,
            )
        migrated[new_key] = value
        source_of[new_key] = old_key
        if new_key != old_key:
            report.renamed.append((old_key, new_key))

    report.renamed.sort()
    report.unchanged = len(old_state_dict) - len(report.renamed)

    for old_key, old_value in old_state_dict.items():
        new_key = key_map.get(old_key, old_key)
        expected_value = expected.get(new_key)
        if expected_value is None:
            continue
        if tuple(old_value.shape) != tuple(expected_value.shape):
            report.shape_mismatches.append(
                (old_key, new_key, tuple(old_value.shape), tuple(expected_value.shape))
            )
        if old_value.dtype != expected_value.dtype:
            report.dtype_mismatches.append(
                (old_key, new_key, str(old_value.dtype), str(expected_value.dtype))
            )

    report.missing = sorted(set(expected) - set(migrated))
    report.unexpected = sorted(set(migrated) - set(expected))
    report.shared_params_checked = _check_shared_parameter_bindings(migrated, new_model, report)
    report.ok = not (
        report.missing
        or report.unexpected
        or report.shape_mismatches
        or report.dtype_mismatches
    )
    return migrated, report


def _failure_summary(report: MigrationReport) -> str:
    parts: list[str] = []
    if report.missing:
        parts.append(f"{len(report.missing)} missing key(s)")
    if report.unexpected:
        parts.append(f"{len(report.unexpected)} unexpected key(s)")
    if report.shape_mismatches:
        parts.append(f"{len(report.shape_mismatches)} shape mismatch(es)")
    if report.dtype_mismatches:
        parts.append(f"{len(report.dtype_mismatches)} dtype mismatch(es)")
    return ", ".join(parts) if parts else "migration checks failed"


def _parameter_identity_map(model: nn.Module) -> dict[str, int]:
    """``parameter name -> id(Parameter)``, including duplicate (tied) names."""
    return {name: id(param) for name, param in model.named_parameters(remove_duplicate=False)}


def migrate_state_dict(
    old_state_dict: Mapping[str, torch.Tensor],
    new_model: nn.Module,
    *,
    strict: bool = True,
) -> MigrationReport:
    """Migrate a model-only checkpoint into *new_model*.

    The keys are renamed according to :data:`L3_PARAM_RENAMES` for modules that
    were materialized into L3 graphs.  Every source value is checked for shape
    and dtype against the target model, shared ``nn.Parameter`` objects keep their
    tensor identity, and the result is applied with ``load_state_dict(strict=True)``.

    ``strict=True`` (the default) raises :class:`CheckpointMigrationError` with
    the attached :class:`MigrationReport` as soon as any check fails.  It never
    falls back to a lenient load.

    ``strict=False`` is an *explicit* opt-in for inspection: the report is
    returned instead of raising.  Missing/unexpected keys and dtype mismatches are
    still loaded leniently (dtype casts as PyTorch does), while a shape mismatch
    leaves the model untouched because no strictness setting can make it load.

    Only model weights are migrated.  See :func:`migrate_training_checkpoint` for
    why optimizer/scheduler state is not supported.
    """
    migrated, report = plan_migration(old_state_dict, new_model)

    if report.shape_mismatches and not strict:
        # load_state_dict() raises on size mismatch even with strict=False.
        return report
    if strict and not report.ok:
        raise CheckpointMigrationError(
            f"Checkpoint migration failed: {_failure_summary(report)}. "
            "The model was left untouched.",
            report,
        )

    identity_before = _parameter_identity_map(new_model)
    try:
        new_model.load_state_dict(migrated, strict=strict)
    except RuntimeError as exc:
        report.ok = False
        raise CheckpointMigrationError(
            f"Target model rejected the migrated state dict: {exc}", report
        ) from exc
    if _parameter_identity_map(new_model) != identity_before:
        report.ok = False
        raise CheckpointMigrationError(
            "Loading the migrated state dict replaced or removed nn.Parameter objects. "
            "Weight binding/shared-parameter identity would be lost.",
            report,
        )
    return report


def optimizer_state_migration_supported() -> bool:
    """Whether full optimizer state can be migrated across L3 conversion.

    Always ``False``.  Optimizer ``state_dict()`` stores parameter groups by
    index/order and per-parameter moments under those indices; some schedulers
    add parameter-name keyed entries.  Materializing an L3 graph changes the
    module tree, so there is no lossless name-based mapping today.
    """
    return False


def migrate_training_checkpoint(
    checkpoint: Mapping[str, Any],
    new_model: nn.Module,
    *,
    strict: bool = True,
) -> None:
    """Refuse to migrate a full training checkpoint across an L3 conversion.

    Full-training resume is **not supported**.  Optimizer state
    (``param_groups``, per-parameter ``step`` / ``exp_avg`` / ``exp_avg_sq``) is
    keyed by parameter index and order, and scheduler state may be keyed by
    parameter name; a materialized L3 graph reorders/reparents parameters, so
    silently attaching moments to the wrong tensors would corrupt training.
    ``optimizer_state_migration_supported()`` is ``False``.

    Use :func:`migrate_state_dict` for a model-only restore, then create a new
    optimizer (or restart training).
    """
    raise NotImplementedError(
        "Full-training checkpoint migration is NOT supported after materializing "
        "L3 graphs: optimizer state (param_groups, per-parameter step/exp_avg/"
        "exp_avg_sq) and scheduler state are keyed by parameter index/order/name, "
        "which change when an attention module becomes an L3 subgraph. "
        "optimizer_state_migration_supported() is False; only model weights can be "
        "migrated (use migrate_state_dict). Re-create the optimizer and restart "
        "training instead."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # torch < 2.0 has no weights_only argument.
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, Mapping):
        raise CheckpointMigrationError(
            f"Checkpoint {path} does not contain a mapping (got {type(obj).__name__})"
        )
    training_keys = {"optimizer", "optimizer_state_dict", "scheduler", "scheduler_state_dict", "lr_scheduler"}
    if any(key in obj for key in training_keys):
        print(
            "warning: checkpoint contains optimizer/scheduler state. Full-training resume "
            "after L3 conversion is NOT supported; only model weights are migrated.",
            file=sys.stderr,
        )
    for container_key in ("model_state_dict", "state_dict", "model", "model_weights"):
        candidate = obj.get(container_key)
        if isinstance(candidate, Mapping) and candidate and all(
            isinstance(v, torch.Tensor) for v in candidate.values()
        ):
            return dict(candidate)
    if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return dict(obj)
    raise CheckpointMigrationError(
        f"Checkpoint {path} does not contain a model-only tensor state dict. "
        "Full training checkpoints are not supported; extract the model weights "
        "key explicitly."
    )


def load_exported_model(model_dir: Path) -> nn.Module:
    """Import ``full_model/model.py`` (or ``model.py``) from an exported bundle."""
    model_dir = Path(model_dir)
    candidates = [
        model_dir / "full_model" / "model.py",
        model_dir / "model.py",
    ]
    model_py = next((path for path in candidates if path.is_file()), None)
    if model_py is None:
        raise FileNotFoundError(
            f"No model.py found under {model_dir} (looked in full_model/ and the bundle root)"
        )
    module_name = f"_weasellm_exported_{abs(hash(model_py.resolve())):x}"
    spec = importlib.util.spec_from_file_location(module_name, model_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import generated model from {model_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "WeaselLMModel"):
        raise AttributeError(f"{model_py} does not define WeaselLMModel")
    return module.WeaselLMModel()


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m weasellm.compiler.checkpoint_migration",
        description=(
            "Migrate a model-only checkpoint from native modules to materialized L3 graphs. "
            "Full training checkpoints (optimizer/scheduler state) are not supported."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="old model state dict (.pt)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="exported bundle directory (contains full_model/model.py)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the report without loading it into the model",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional path to save the migrated model-only state dict",
    )
    args = parser.parse_args(argv)

    try:
        old_state = _load_checkpoint(args.checkpoint)
        model = load_exported_model(args.model_dir)
        migrated, report = plan_migration(old_state, model)
        if args.dry_run:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            return 0
        if not report.ok:
            raise CheckpointMigrationError(
                f"Checkpoint migration failed: {_failure_summary(report)}.", report
            )
        model.load_state_dict(migrated, strict=True)
        if args.out is not None:
            torch.save(migrated, args.out)
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return 0
    except CheckpointMigrationError as exc:
        payload: dict[str, Any] = {"ok": False, "error": str(exc)}
        if exc.report is not None:
            payload["report"] = exc.report.to_dict()
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
