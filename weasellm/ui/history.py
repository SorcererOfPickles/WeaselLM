"""Snapshot-based Undo/Redo stack for ArchBlueprint editing."""

from __future__ import annotations

from weasellm.schema import ArchBlueprint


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
