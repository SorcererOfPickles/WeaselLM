"""Snapshot-based Undo/Redo stacks for ArchBlueprint and L3 preview editing.

Two stacks live here:

``UndoRedoStack``
    The project history.  Every persisted edit (add / delete / link / param) pushes
    exactly one ``ArchBlueprint`` JSON snapshot; undo/redo exchange the current
    blueprint with the top of the other stack.  Snapshots include node positions, so
    undo restores where the nodes were as well.
``PreviewUndoRedoStack``
    History for an *editable but not yet persisted* L3 preview.  A derived L3 graph
    is part of the on-screen session, not of the blueprint, so its edits cannot be
    restored by the project history (that would revert the whole project).  This
    stack snapshots the ``SubgraphDef`` instead, which is what the L3 canvas draws.
"""

from __future__ import annotations

from weasellm.schema import ArchBlueprint, SubgraphDef


class UndoRedoStack:
    def __init__(self, max_depth: int = 50) -> None:
        self._undo: list[str] = []
        self._redo: list[str] = []
        self._max_depth = max_depth

    def push(self, blueprint: ArchBlueprint) -> None:
        self._undo.append(blueprint.model_dump_json(by_alias=True))
        if len(self._undo) > self._max_depth:
            self._undo.pop(0)
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_depth(self) -> int:
        """Number of restore points available (test/status seam; never mutates)."""
        return len(self._undo)

    def redo_depth(self) -> int:
        return len(self._redo)

    def undo(self, current: ArchBlueprint) -> ArchBlueprint | None:
        if not self._undo:
            return None
        self._redo.append(current.model_dump_json(by_alias=True))
        return ArchBlueprint.model_validate_json(self._undo.pop())

    def redo(self, current: ArchBlueprint) -> ArchBlueprint | None:
        if not self._redo:
            return None
        self._undo.append(current.model_dump_json(by_alias=True))
        return ArchBlueprint.model_validate_json(self._redo.pop())


class PreviewUndoRedoStack:
    """Undo/redo for one derived L3 preview graph (not persisted in the blueprint)."""

    def __init__(self, max_depth: int = 50) -> None:
        self._undo: list[str] = []
        self._redo: list[str] = []
        self._max_depth = max_depth

    def push_json(self, payload: str) -> None:
        self._undo.append(str(payload))
        if len(self._undo) > self._max_depth:
            self._undo.pop(0)
        self._redo.clear()

    def push(self, graph: SubgraphDef) -> None:
        self.push_json(graph.model_dump_json(by_alias=True))

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_depth(self) -> int:
        return len(self._undo)

    def redo_depth(self) -> int:
        return len(self._redo)

    def undo(self, current: SubgraphDef) -> SubgraphDef | None:
        if not self._undo:
            return None
        self._redo.append(current.model_dump_json(by_alias=True))
        return SubgraphDef.model_validate_json(self._undo.pop())

    def redo(self, current: SubgraphDef) -> SubgraphDef | None:
        if not self._redo:
            return None
        self._undo.append(current.model_dump_json(by_alias=True))
        return SubgraphDef.model_validate_json(self._redo.pop())
