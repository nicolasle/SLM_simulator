"""Main application window with workflow stepper, File/Run/Units menus, and progress bar."""

from __future__ import annotations

from pathlib import Path
import os

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .builder import ProjectValidation
from .gds_io import flatten_cell, read_gds
from .state import ProjectState, load_project, save_project, session_project_path
from .tabs import (
    AppContext,
    BaseTab,
    LaserTab,
    MaterialsTab,
    MeasurementTab,
    ResultsTab,
    SampleTab,
)

_BASE_WINDOW_TITLE = "SLM Simulator — 2D Superconducting Scanning Laser Microscope"


class MainWindow(QMainWindow):
    """Top-level window orchestrating the 5-tab `slm_sim` desktop GUI."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        session_dir: str | Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._session_dir = Path(session_dir) if session_dir is not None else None
        self.setWindowTitle(f"Untitled — {_BASE_WINDOW_TITLE}")
        self.resize(1380, 880)
        icon_path = Path(__file__).with_name("slm_icon.ico")
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.ctx = AppContext(self)
        self._length_unit_actions: dict[str, QAction] = {}
        self._current_unit_actions: dict[str, QAction] = {}
        self._voltage_unit_actions: dict[str, QAction] = {}

        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        # Workflow readiness stepper bar + prominent project Save / Open / Recover controls
        self._stepper_bar = QWidget(central)
        step_layout = QHBoxLayout(self._stepper_bar)
        step_layout.setContentsMargins(4, 2, 4, 2)
        step_layout.setSpacing(8)
        self._step_buttons: list[QPushButton] = []
        step_titles = [
            "1. Sample",
            "2. Materials",
            "3. Laser",
            "4. Measurement",
            "5. Results",
        ]
        for idx, title in enumerate(step_titles):
            btn = QPushButton(title, self._stepper_bar)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _chk=False, i=idx: self.tabs.setCurrentIndex(i))
            self._step_buttons.append(btn)
            step_layout.addWidget(btn)
            if idx < len(step_titles) - 1:
                arrow = QLabel("->", self._stepper_bar)
                arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
                step_layout.addWidget(arrow)
        step_layout.addStretch(1)
        self._readiness_summary = QLabel("Ready", self._stepper_bar)
        step_layout.addWidget(self._readiness_summary)

        self._dirty_label = QLabel("Clean", self._stepper_bar)
        self._dirty_label.setStyleSheet("color: #1f7a1f; font-weight: 600;")
        step_layout.addWidget(self._dirty_label)

        self.open_btn = QPushButton("Open...", self._stepper_bar)
        self.open_btn.setToolTip("Open project (Ctrl+O)")
        self.open_btn.clicked.connect(self.open_project_dialog)

        self.recover_btn = QPushButton("Recover", self._stepper_bar)
        self.recover_btn.setToolTip("Recover last saved session")
        self.recover_btn.clicked.connect(self.recover_last_session)

        self.save_btn = QPushButton("Save", self._stepper_bar)
        self.save_btn.setToolTip("Save project (Ctrl+S)")
        self.save_btn.setStyleSheet(
            "QPushButton { background-color: #2b6cb0; color: white; font-weight: 700; padding: 4px 12px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #2c5282; }"
        )
        self.save_btn.clicked.connect(self.save_project_current)

        self.save_as_btn = QPushButton("Save As...", self._stepper_bar)
        self.save_as_btn.setToolTip("Save project as... (Ctrl+Shift+S)")
        self.save_as_btn.clicked.connect(self.save_project_as_dialog)

        step_layout.addWidget(self.open_btn)
        step_layout.addWidget(self.recover_btn)
        step_layout.addWidget(self.save_btn)
        step_layout.addWidget(self.save_as_btn)
        root_layout.addWidget(self._stepper_bar)

        # 5-tab widget
        self.tabs = QTabWidget(central)
        self.sample_tab = SampleTab(self.ctx, self.tabs)
        self.materials_tab = MaterialsTab(self.ctx, self.tabs)
        self.laser_tab = LaserTab(self.ctx, self.tabs)
        self.measurement_tab = MeasurementTab(self.ctx, self.tabs)
        self.results_tab = ResultsTab(self.ctx, self.tabs)
        self._tab_list: list[BaseTab] = [
            self.sample_tab,
            self.materials_tab,
            self.laser_tab,
            self.measurement_tab,
            self.results_tab,
        ]
        self.tabs.addTab(self.sample_tab, "1. Sample Import")
        self.tabs.addTab(self.materials_tab, "2. Materials")
        self.tabs.addTab(self.laser_tab, "3. Laser")
        self.tabs.addTab(self.measurement_tab, "4. Measurement")
        self.tabs.addTab(self.results_tab, "5. Results & Sweeps")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        # Status bar with progress bar and cancel button
        status = QStatusBar(self)
        self.setStatusBar(status)
        self._status_label = QLabel("Ready", status)
        self._progress_bar = QProgressBar(status)
        self._progress_bar.setMaximumWidth(240)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setVisible(False)
        self._cancel_btn = QPushButton("Cancel", status)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self.ctx.workers.cancel_all)

        status.addWidget(self._status_label, 1)
        status.addPermanentWidget(self._progress_bar)
        status.addPermanentWidget(self._cancel_btn)

        self._build_menus()
        self._connect_signals()
        self._on_tab_changed(0)
        self._update_dirty_indicator()
        self._update_recover_availability()
        self.ctx.revalidate()

    def _build_menus(self) -> None:
        mb = self.menuBar()

        # File menu
        file_menu = mb.addMenu("&File")
        act_new = file_menu.addAction("New Project")
        act_new.setShortcut(QKeySequence.StandardKey.New)
        act_new.triggered.connect(self.new_project)
        act_open = file_menu.addAction("Open Project...")
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self.open_project_dialog)
        self.act_recover = file_menu.addAction("Recover Last Session")
        self.act_recover.triggered.connect(self.recover_last_session)
        act_save = file_menu.addAction("Save Project")
        act_save.setShortcut(QKeySequence.StandardKey.Save)
        act_save.triggered.connect(self.save_project_current)
        act_save_as = file_menu.addAction("Save Project As...")
        act_save_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        act_save_as.triggered.connect(self.save_project_as_dialog)
        file_menu.addSeparator()
        act_gds = file_menu.addAction("Import GDS File...")
        act_gds.triggered.connect(self.import_gds_dialog)
        file_menu.addSeparator()
        act_exit = file_menu.addAction("Exit")
        act_exit.triggered.connect(self.close)

        # Run menu
        run_menu = mb.addMenu("&Run")
        act_val = run_menu.addAction("Validate Setup")
        act_val.triggered.connect(self._validate_and_report)
        act_spot = run_menu.addAction("Run Single Spot at Preview")
        act_spot.triggered.connect(self._trigger_spot_run)
        act_scan = run_menu.addAction("Run Full SLM Scan")
        act_scan.triggered.connect(self._trigger_scan_run)
        run_menu.addSeparator()
        act_cancel = run_menu.addAction("Cancel Active Task")
        act_cancel.triggered.connect(self.ctx.workers.cancel_all)

        # Units menu
        units_menu = mb.addMenu("&Units")
        len_menu = units_menu.addMenu("Length")
        len_grp = QActionGroup(self)
        for u in ("um", "nm"):
            act = QAction(u, self, checkable=True)
            act.setChecked(self.ctx.state.units.length_unit == u)
            act.triggered.connect(lambda _chk=False, unit=u: self._set_length_unit(unit))
            len_grp.addAction(act)
            len_menu.addAction(act)
            self._length_unit_actions[u] = act

        cur_menu = units_menu.addMenu("Current")
        cur_grp = QActionGroup(self)
        for u in ("uA", "mA", "A"):
            act = QAction(u, self, checkable=True)
            act.setChecked(self.ctx.state.units.current_unit == u)
            act.triggered.connect(lambda _chk=False, unit=u: self._set_current_unit(unit))
            cur_grp.addAction(act)
            cur_menu.addAction(act)
            self._current_unit_actions[u] = act

        volt_menu = units_menu.addMenu("Voltage")
        volt_grp = QActionGroup(self)
        for u in ("uV", "mV", "V"):
            act = QAction(u, self, checkable=True)
            act.setChecked(self.ctx.state.units.voltage_unit == u)
            act.triggered.connect(lambda _chk=False, unit=u: self._set_voltage_unit(unit))
            volt_grp.addAction(act)
            volt_menu.addAction(act)
            self._voltage_unit_actions[u] = act

        # Help menu
        help_menu = mb.addMenu("&Help")
        act_about = help_menu.addAction("About SLM Simulator")
        act_about.triggered.connect(self._show_about)

    def _connect_signals(self) -> None:
        self.ctx.validation_changed.connect(self._update_stepper)
        self.ctx.units_changed.connect(self._propagate_units)
        self.ctx.state_changed.connect(self._propagate_state_change)
        self.ctx.dirty_changed.connect(self._update_dirty_indicator)
        self.ctx.workers.busy_changed.connect(self._on_busy_changed)
        self.ctx.workers.task_started.connect(self._on_task_started)
        self.ctx.workers.task_progress.connect(self._on_task_progress)
        self.ctx.workers.task_finished.connect(self._on_task_finished)
        self.ctx.workers.task_cancelled.connect(self._on_task_cancelled)
        self.ctx.workers.task_error.connect(self._on_task_error)

    def _on_tab_changed(self, idx: int) -> None:
        for i, btn in enumerate(self._step_buttons):
            btn.setChecked(i == idx)
        if 0 <= idx < len(self._tab_list):
            self._tab_list[idx].refresh_from_state()

    def _propagate_state_change(self, source_tab: str) -> None:
        order = ("sample", "materials", "laser", "measurement", "results")
        if source_tab not in order:
            return
        start = order.index(source_tab) + 1
        for tab in self._tab_list[start:]:
            tab.refresh_from_state()

    def _propagate_units(self) -> None:
        for tab in self._tab_list:
            tab.on_units_changed()

    def _sync_unit_actions(self) -> None:
        u = self.ctx.state.units
        if u.length_unit in self._length_unit_actions:
            self._length_unit_actions[u.length_unit].setChecked(True)
        if u.current_unit in self._current_unit_actions:
            self._current_unit_actions[u.current_unit].setChecked(True)
        if u.voltage_unit in self._voltage_unit_actions:
            self._voltage_unit_actions[u.voltage_unit].setChecked(True)

    def _set_length_unit(self, unit: str) -> None:
        self.ctx.state.units.length_unit = unit  # type: ignore[assignment]
        self._sync_unit_actions()
        self.ctx.notify_units_changed()

    def _set_current_unit(self, unit: str) -> None:
        self.ctx.state.units.current_unit = unit  # type: ignore[assignment]
        self._sync_unit_actions()
        self.ctx.notify_units_changed()

    def _set_voltage_unit(self, unit: str) -> None:
        self.ctx.state.units.voltage_unit = unit  # type: ignore[assignment]
        self._sync_unit_actions()
        self.ctx.notify_units_changed()

    def _update_dirty_indicator(self, _dirty: bool | None = None) -> None:
        dirty = bool(self.ctx.state.dirty)
        name = Path(self.ctx.project_path).name if self.ctx.project_path else "Untitled"
        star = "*" if dirty else ""
        self.setWindowTitle(f"{star}{name} — {_BASE_WINDOW_TITLE}")
        if dirty:
            self._dirty_label.setText("Unsaved *")
            self._dirty_label.setStyleSheet("color: #b7791f; font-weight: 700;")
            self.save_btn.setText("Save *")
        else:
            self._dirty_label.setText("Saved" if self.ctx.project_path else "Clean")
            self._dirty_label.setStyleSheet("color: #1f7a1f; font-weight: 600;")
            self.save_btn.setText("Save")

    def session_path(self) -> Path:
        return session_project_path(self._session_dir)

    def has_last_session(self) -> bool:
        return self.session_path().is_file()

    def _update_recover_availability(self) -> None:
        has_sess = self.has_last_session()
        self.recover_btn.setEnabled(has_sess)
        self.act_recover.setEnabled(has_sess)

    def _update_stepper(self, val: ProjectValidation) -> None:
        flags = [
            val.sample_ok,
            val.materials_ok,
            val.laser_ok,
            val.measurement_ok,
            val.ready_to_run,
        ]
        labels = [
            "1. Sample",
            "2. Materials",
            "3. Laser",
            "4. Measurement",
            "5. Results",
        ]
        for btn, ok, text in zip(self._step_buttons, flags, labels):
            badge = "[OK]" if ok else "[!]"
            btn.setText(f"{text} {badge}")
            color = "#1f7a1f" if ok else "#a94442"
            btn.setStyleSheet(
                f"QPushButton {{ color: {color}; font-weight: 600; padding: 3px 8px; }}"
                "QPushButton:checked { border: 2px solid #2b6cb0; background: #ebf8ff; }"
            )
        if val.ready_to_run:
            self._readiness_summary.setText(
                f"Ready ({val.n_active_cells} cells, {val.n_active_nodes} nodes)"
            )
            self._readiness_summary.setStyleSheet("color: #1f7a1f; font-weight: 600;")
        else:
            msg = val.errors[0] if val.errors else "Incomplete setup"
            self._readiness_summary.setText(msg)
            self._readiness_summary.setStyleSheet("color: #a94442; font-weight: 600;")

    def _on_busy_changed(self, busy: bool) -> None:
        self._cancel_btn.setEnabled(busy)
        self._progress_bar.setVisible(busy)
        if not busy:
            self._progress_bar.setValue(0)

    def _on_task_started(self, _task_id: str, label: str) -> None:
        self._status_label.setText(label)
        self._progress_bar.setRange(0, 0)

    def _on_task_progress(self, _task_id: str, completed: int, total: int, msg: str) -> None:
        if total > 0:
            self._progress_bar.setRange(0, total)
            self._progress_bar.setValue(completed)
        self._status_label.setText(msg)

    def _on_task_finished(self, _task_id: str, _res: object) -> None:
        self._status_label.setText("Completed.")

    def _on_task_cancelled(self, _task_id: str) -> None:
        self._status_label.setText("Cancelled.")

    def _on_task_error(self, _task_id: str, err: str) -> None:
        self._status_label.setText("Error during simulation.")
        QMessageBox.critical(self, "Simulation Error", err)

    def flush_all_to_state(self) -> None:
        """Flush all pending widget values and window/UI state from all 5 tabs into `ProjectState`."""
        for tab in self._tab_list:
            tab.flush_to_state()
        ui = self.ctx.state.ui
        ui.active_tab_index = int(self.tabs.currentIndex())
        ui.window_maximized = bool(self.isMaximized())
        ui.window_geometry_b64 = bytes(self.saveGeometry().toBase64()).decode("ascii")
        self.ctx.state.project_path = self.ctx.project_path
        if self.ctx.polygons_by_layer is not None:
            self.ctx.state.cached_polygons_by_layer = self.ctx.polygons_by_layer

    def _confirm_discard_unsaved(self, action_desc: str = "continue") -> bool:
        if not self.ctx.state.dirty:
            return True
        choice = QMessageBox.question(
            self,
            "Unsaved Changes",
            f"You have unsaved changes. Save before {action_desc}?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Save:
            return self.save_project_current()
        return choice == QMessageBox.StandardButton.Discard

    def _apply_loaded_state(
        self,
        state: ProjectState,
        *,
        project_path: str | None,
        status_msg: str,
    ) -> None:
        self.ctx.gds_library = None
        self.ctx.polygons_by_layer = None
        self.ctx.state = state
        self.ctx.project_path = project_path
        self.ctx.state.project_path = project_path

        if state.sample.source == "gds":
            gds_loaded = False
            if state.sample.gds_path:
                gds_p = Path(state.sample.gds_path)
                if gds_p.is_file():
                    try:
                        lib = read_gds(gds_p)
                        self.ctx.gds_library = lib
                        top = state.sample.top_cell or (lib.top_cells[0] if lib.top_cells else "")
                        if top and top in lib.cells:
                            self.ctx.polygons_by_layer = flatten_cell(lib, top, unit="m")
                            self.ctx.state.cached_polygons_by_layer = self.ctx.polygons_by_layer
                            gds_loaded = True
                    except Exception:
                        gds_loaded = False
            if not gds_loaded and state.cached_polygons_by_layer is not None:
                self.ctx.polygons_by_layer = state.cached_polygons_by_layer

        # Force ResultsTab to rebuild runtime simulators from restored state
        self.results_tab._spot_sim = None
        self.results_tab._scan_sim = None

        self._sync_unit_actions()
        for tab in self._tab_list:
            tab.on_units_changed()
        for tab in self._tab_list:
            tab.refresh_from_state()

        ui = state.ui
        if ui.window_geometry_b64:
            self.restoreGeometry(QByteArray.fromBase64(ui.window_geometry_b64.encode("ascii")))
        if ui.window_maximized:
            self.setWindowState(self.windowState() | Qt.WindowState.WindowMaximized)
        elif self.isMaximized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMaximized)

        if 0 <= ui.active_tab_index < self.tabs.count():
            self.tabs.setCurrentIndex(ui.active_tab_index)

        self.ctx.revalidate()
        self.ctx.set_dirty(state.dirty)
        self._status_label.setText(status_msg)

    def new_project(self, _checked: bool = False, *, force: bool = False) -> bool:
        if not force and not self._confirm_discard_unsaved("creating a new project"):
            return False
        fresh = ProjectState()
        fresh.dirty = False
        self._apply_loaded_state(fresh, project_path=None, status_msg="New project created.")
        return True

    def open_project_dialog(self, _checked: bool = False) -> bool:
        if not self._confirm_discard_unsaved("opening another project"):
            return False
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open SLM Project",
            "",
            "SLM Projects (*.slm.json *.json);;All Files (*)",
        )
        if not path:
            return False
        self.open_project(path)
        return True

    def open_project(self, path: str | Path) -> None:
        state = load_project(path)
        self._apply_loaded_state(
            state,
            project_path=str(path),
            status_msg=f"Loaded project: {Path(path).name}",
        )

    def save_project_current(self, _checked: bool = False) -> bool:
        if not self.ctx.project_path:
            return self.save_project_as_dialog()
        self.save_project_to_path(self.ctx.project_path)
        return True

    def save_project_as_dialog(self, _checked: bool = False) -> bool:
        default_name = self.ctx.project_path or "project.slm.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save SLM Project",
            default_name,
            "SLM Projects (*.slm.json *.json);;All Files (*)",
        )
        if not path:
            return False
        self.save_project_to_path(path)
        return True

    def save_project_to_path(self, path: str | Path) -> Path:
        self.flush_all_to_state()
        json_path, _ = save_project(
            self.ctx.state, path, clear_dirty=True, is_session=False
        )
        self.ctx.project_path = str(json_path)
        self.ctx.state.project_path = str(json_path)
        self.ctx.set_dirty(False)
        if (
            self.isVisible()
            or self._session_dir is not None
            or bool(os.environ.get("SLM_SIM_CONFIG_DIR"))
        ):
            try:
                self.save_last_session()
            except Exception:
                pass
        self._status_label.setText(f"Saved project: {json_path.name}")
        return json_path

    def save_last_session(self) -> Path:
        self.flush_all_to_state()
        json_path, _ = save_project(
            self.ctx.state,
            self.session_path(),
            clear_dirty=False,
            is_session=True,
        )
        self._update_recover_availability()
        return json_path

    def recover_last_session(
        self, _checked: bool = False, *, confirm: bool = True
    ) -> bool:
        sp = self.session_path()
        if not sp.is_file():
            QMessageBox.information(
                self,
                "No Saved Session",
                "No previous session file was found to recover.",
            )
            return False
        if confirm and not self._confirm_discard_unsaved("recovering the last session"):
            return False
        state = load_project(sp)
        self._apply_loaded_state(
            state,
            project_path=state.project_path,
            status_msg="Recovered last session.",
        )
        return True

    def prompt_recover_last_session(self) -> bool:
        if not self.has_last_session():
            return False
        ans = QMessageBox.question(
            self,
            "Recover Last Session",
            "A previous SLM Simulator session was found. Would you like to recover it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if ans == QMessageBox.StandardButton.Yes:
            return self.recover_last_session(confirm=False)
        return False

    def import_gds_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import GDSII File",
            "",
            "GDSII Files (*.gds *.gds2);;All Files (*)",
        )
        if not path:
            return
        self.load_gds_file(path)
        self.tabs.setCurrentIndex(0)

    def load_gds_file(self, path: str | Path) -> None:
        self.sample_tab.load_gds(path)
        top = self.ctx.state.sample.top_cell
        self._status_label.setText(f"Loaded GDS: {Path(path).name} (top cell: {top})")

    def _validate_and_report(self) -> None:
        val = self.ctx.revalidate()
        if val.ready_to_run:
            QMessageBox.information(
                self,
                "Validation Passed",
                f"Setup is valid and ready to run.\nActive cells: {val.n_active_cells}\nActive nodes: {val.n_active_nodes}",
            )
        else:
            QMessageBox.warning(
                self,
                "Validation Issues",
                "\n".join(val.errors),
            )

    def _trigger_spot_run(self) -> None:
        self.tabs.setCurrentIndex(4)
        run_fn = getattr(self.results_tab, "run_spot_at_preview", None)
        if callable(run_fn):
            run_fn()

    def _trigger_scan_run(self) -> None:
        self.tabs.setCurrentIndex(4)
        run_fn = getattr(self.results_tab, "run_full_scan", None)
        if callable(run_fn):
            run_fn()

    def _show_about(self) -> None:
        QMessageBox.information(
            self,
            "About SLM Simulator",
            "2D Q1-FEM Scanning Laser Microscope (SLM) Simulator\n"
            "Supports GDSII multi-layer import, multi-material constitutive laws,\n"
            "self-screening London-Pearl + Biot-Savart solver, and lock-in / sweep analysis.",
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.ctx.state.dirty and self.isVisible():
            if not self._confirm_discard_unsaved("closing"):
                event.ignore()
                return
        if (
            self.isVisible()
            or self._session_dir is not None
            or bool(os.environ.get("SLM_SIM_CONFIG_DIR"))
        ):
            try:
                self.save_last_session()
            except Exception:
                pass
        self.ctx.workers.cancel_all()
        self.ctx.workers.wait_for_done(2000)
        super().closeEvent(event)
