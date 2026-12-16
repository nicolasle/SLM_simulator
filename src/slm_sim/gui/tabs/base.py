"""Shared GUI application context and base tab interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from ..builder import ProjectValidation, validate_project
from ..gds_io import GDSLibrary
from ..state import ProjectState
from ..workers import WorkerManager


class AppContext(QObject):
    """Shared mutable controller connecting `MainWindow`, all 5 tabs, and `WorkerManager`."""

    state_changed = Signal(str)  # source tab key
    units_changed = Signal()
    validation_changed = Signal(object)  # ProjectValidation
    gds_loaded = Signal()
    dirty_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.state = ProjectState()
        self.gds_library: GDSLibrary | None = None
        self.polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]] | None = None
        self.workers = WorkerManager(self)
        self.validation: ProjectValidation | None = None
        self.project_path: str | None = None

    def notify_change(self, source_tab: str) -> ProjectValidation:
        self.state.mark_dirty(source_tab)
        self.dirty_changed.emit(self.state.dirty)
        val = self.revalidate()
        self.state_changed.emit(source_tab)
        return val

    def notify_ui_change(self) -> None:
        self.state.dirty = True
        self.dirty_changed.emit(True)

    def set_dirty(self, dirty: bool) -> None:
        self.state.dirty = bool(dirty)
        self.dirty_changed.emit(self.state.dirty)

    def revalidate(self) -> ProjectValidation:
        val = validate_project(self.state, polygons_by_layer=self.polygons_by_layer)
        self.validation = val
        self.validation_changed.emit(val)
        return val

    def notify_units_changed(self) -> None:
        self.state.dirty = True
        self.dirty_changed.emit(True)
        self.units_changed.emit()


class BaseTab(QWidget):
    """Base class implemented by all 5 workflow tabs."""

    tab_key: str = "base"

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

    def flush_to_state(self) -> None:
        """Commit any pending widget edits and write all tab/UI values into `self.ctx.state`."""

    def refresh_from_state(self) -> None:
        """Synchronize widgets with `self.ctx.state`."""

    def on_units_changed(self) -> None:
        """Update displayed unit suffixes/values when global units change."""
