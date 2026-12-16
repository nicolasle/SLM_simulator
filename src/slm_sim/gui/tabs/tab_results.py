"""Tab 5: Split-Pane Dynamic Single-Spot View vs. Fixed Full-SLM Scan & Sweeps."""

from __future__ import annotations

import math
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ...measurement import (
    compute_normal_fraction,
    compute_power_dissipation,
    verify_current_conservation,
)
from ...plotting import _draw_mask_outline, _edges_from_centers
from ...scanner import SLMSimulator, ScanCancelledError
from ...types import IVCurveResult, LockInScanResult, ScanResult, SimulationResult
from ..builder import build_simulator, build_thermal_model
from ..export import (
    save_1d_sweep_csv,
    save_figure_png,
    save_iv_csv,
    save_raw_tiff,
    save_tiff_stack,
)
from ..state import LaserConfig
from ..widgets import (
    CurrentSpinBox,
    LengthSpinBox,
    MplCanvas,
    VoltageSpinBox,
    unit_scale_and_label,
)
from .base import AppContext, BaseTab


class IVCurveDialog(QDialog):
    """Dialog displaying Dark vs Illuminated I-V and dV/dI curves with CSV/PNG export."""

    def __init__(
        self,
        iv_dark: IVCurveResult,
        iv_illum: IVCurveResult,
        current_unit: str,
        voltage_unit: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("I-V Curve at Spot (Dark vs Illuminated)")
        self.resize(820, 560)
        self.iv_dark = iv_dark
        self.iv_illum = iv_illum

        layout = QVBoxLayout(self)
        self.canvas = MplCanvas(self, figsize=(7.5, 5.0))
        layout.addWidget(self.canvas, 1)

        btn_row = QHBoxLayout()
        csv_btn = QPushButton("Export CSV...", self)
        png_btn = QPushButton("Export PNG...", self)
        close_btn = QPushButton("Close", self)
        csv_btn.clicked.connect(self._export_csv)
        png_btn.clicked.connect(self._export_png)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(csv_btn)
        btn_row.addWidget(png_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self._plot(current_unit, voltage_unit)

    def _plot(self, current_unit: str, voltage_unit: str) -> None:
        i_scale, i_lbl = unit_scale_and_label(current_unit)
        v_scale, v_lbl = unit_scale_and_label(voltage_unit)
        self.canvas.clear()
        ax1 = self.canvas.figure.add_subplot(211)
        ax2 = self.canvas.figure.add_subplot(212, sharex=ax1)

        ax1.plot(
            self.iv_dark.currents * i_scale,
            self.iv_dark.voltages * v_scale,
            "o-",
            ms=4,
            label="Dark",
        )
        ax1.plot(
            self.iv_illum.currents * i_scale,
            self.iv_illum.voltages * v_scale,
            "s-",
            ms=4,
            label="Illuminated",
        )
        ax1.set_ylabel(f"V_probes [{v_lbl}]")
        ax1.set_title(
            f"I-V Characteristic at T0={self.iv_dark.T0:.2f} K"
            + (
                f", spot=({self.iv_illum.x_L * 1e6:.2f}, {self.iv_illum.y_L * 1e6:.2f}) um"
                if self.iv_illum.x_L is not None and self.iv_illum.y_L is not None
                else ""
            )
        )
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best")

        ax2.plot(
            self.iv_dark.currents * i_scale,
            self.iv_dark.differential_resistance,
            "o-",
            ms=4,
            label="Dark dV/dI",
        )
        ax2.plot(
            self.iv_illum.currents * i_scale,
            self.iv_illum.differential_resistance,
            "s-",
            ms=4,
            label="Illuminated dV/dI",
        )
        ax2.set_xlabel(f"I_bias [{i_lbl}]")
        ax2.set_ylabel("dV/dI [Ohm]")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best")
        self.canvas.draw_idle()

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save I-V CSV", "iv_curve.csv", "CSV (*.csv)")
        if path:
            save_iv_csv(path, self.iv_dark, self.iv_illum)

    def _export_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save I-V PNG", "iv_curve.png", "PNG (*.png)")
        if path:
            save_figure_png(path, self.canvas.figure)


class Sweep1DDialog(QDialog):
    """Dialog displaying 1D parameter sweep or line cut results with CSV/PNG export."""

    def __init__(
        self,
        title: str,
        x_vals: NDArray[np.float64],
        y_vals: NDArray[np.float64],
        x_label: str,
        y_label: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 480)
        self._x_vals = x_vals
        self._y_vals = y_vals
        self._x_label = x_label
        self._y_label = y_label

        layout = QVBoxLayout(self)
        self.canvas = MplCanvas(self, figsize=(7.0, 4.2))
        ax = self.canvas.figure.add_subplot(111)
        ax.plot(x_vals, y_vals, "o-", ms=4, color="#2b6cb0")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        self.canvas.draw_idle()
        layout.addWidget(self.canvas, 1)

        btn_row = QHBoxLayout()
        csv_btn = QPushButton("Export CSV...", self)
        png_btn = QPushButton("Export PNG...", self)
        close_btn = QPushButton("Close", self)
        csv_btn.clicked.connect(self._export_csv)
        png_btn.clicked.connect(self._export_png)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(csv_btn)
        btn_row.addWidget(png_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save 1D Sweep CSV", "sweep_1d.csv", "CSV (*.csv)")
        if path:
            save_1d_sweep_csv(
                path,
                [(self._x_label, self._x_vals), (self._y_label, self._y_vals)],
            )

    def _export_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save 1D Sweep PNG", "sweep_1d.png", "PNG (*.png)")
        if path:
            save_figure_png(path, self.canvas.figure)


class ResultsTab(BaseTab):
    """Tab 5: Split-pane dynamic single-spot fields vs. fixed full-SLM scan & parameter sweeps."""

    tab_key = "results"

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._updating_ui = False

        # Runtime state
        self._spot_x_L: float = self.ctx.state.laser.preview_x_L
        self._spot_y_L: float = self.ctx.state.laser.preview_y_L
        self._spot_result: SimulationResult | None = None
        self._spot_dark_result: SimulationResult | None = None
        self._spot_sim: SLMSimulator | None = None
        self._spot_running: bool = False
        self._pending_spot: tuple[float, float] | None = None

        self._scan_result: ScanResult | LockInScanResult | None = None
        self._scan_sim: SLMSimulator | None = None
        self._scan_in_progress: bool = False
        self._sweep_stack: NDArray[np.float64] | None = None
        self._sweep_frames: list[ScanResult | LockInScanResult] = []
        self._sweep_values: NDArray[np.float64] | None = None
        self._sweep_param_name: str = ""

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(450)
        self._play_timer.timeout.connect(self._advance_sweep_frame)

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        main_layout.addWidget(self.splitter)

        self._build_left_pane()
        self._build_right_pane()
        self.splitter.setSizes([610, 620])
        self.splitter.splitterMoved.connect(self._on_splitter_moved)

        self.refresh_from_state()

    # ------------------------------------------------------------------
    # Left Pane (Dynamic Single-Spot)
    # ------------------------------------------------------------------
    def _build_left_pane(self) -> None:
        left_widget = QWidget(self.splitter)
        layout = QVBoxLayout(left_widget)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        hdr = QLabel("<b>Dynamic Single-Spot Fields</b> (updates on click)", left_widget)
        layout.addWidget(hdr)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("View:", left_widget))
        self.left_view_combo = QComboBox(left_widget)
        for key, lbl in (
            ("dual_js_jn", "|J_s| & |J_n| (Dual)"),
            ("T", "Temperature T(x, y)"),
            ("phi", "Potential phi(x, y)"),
            ("J_mag", "Total Current |J|"),
            ("normal_fraction", "Normal Fraction |Jn|/(|Jn|+|Js|)"),
            ("dissipation", "Dissipation J . E"),
        ):
            self.left_view_combo.addItem(lbl, key)
        self.left_view_combo.currentIndexChanged.connect(self._on_left_view_changed)
        ctrl_row.addWidget(self.left_view_combo, 1)

        ctrl_row.addWidget(QLabel("Overlay:", left_widget))
        self.vector_combo = QComboBox(left_widget)
        self.vector_combo.addItem("None", "none")
        self.vector_combo.addItem("Streamlines", "streamlines")
        self.vector_combo.addItem("Quiver", "quiver")
        self.vector_combo.currentIndexChanged.connect(self._on_left_view_changed)
        ctrl_row.addWidget(self.vector_combo)

        self.eval_spot_btn = QPushButton("Evaluate Spot", left_widget)
        self.eval_spot_btn.clicked.connect(self.run_spot_at_preview)
        ctrl_row.addWidget(self.eval_spot_btn)
        layout.addLayout(ctrl_row)

        self.left_canvas = MplCanvas(left_widget, figsize=(6.0, 5.2))
        self.left_canvas.clicked.connect(self._on_canvas_spot_clicked)
        layout.addWidget(self.left_canvas, 1)

        self.scalar_readout = QLabel("Spot not evaluated yet.", left_widget)
        self.scalar_readout.setWordWrap(True)
        self.scalar_readout.setStyleSheet(
            "background: #f7fafc; border: 1px solid #cbd5e0; padding: 6px; font-family: monospace;"
        )
        layout.addWidget(self.scalar_readout)

        btn_row = QHBoxLayout()
        self.iv_btn = QPushButton("I-V Curve at Spot (Dark vs Illuminated)", left_widget)
        self.save_left_tiff_btn = QPushButton("Save Left Maps (Raw 32-bit TIFF)", left_widget)
        self.iv_btn.clicked.connect(self.run_iv_curve_at_spot)
        self.save_left_tiff_btn.clicked.connect(self._export_left_tiff)
        btn_row.addWidget(self.iv_btn)
        btn_row.addWidget(self.save_left_tiff_btn)
        layout.addLayout(btn_row)

        self.splitter.addWidget(left_widget)

    # ------------------------------------------------------------------
    # Right Pane (Fixed Full SLM Scan & Sweeps)
    # ------------------------------------------------------------------
    def _build_right_pane(self) -> None:
        right_scroll = QScrollArea(self.splitter)
        right_scroll.setWidgetResizable(True)
        right_widget = QWidget(right_scroll)
        layout = QVBoxLayout(right_widget)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)
        right_scroll.setWidget(right_widget)

        hdr = QLabel("<b>Full SLM Scan & Parameter Sweeps</b> (click map to inspect spot)", right_widget)
        layout.addWidget(hdr)

        u_len = self.ctx.state.units.length_unit
        u_cur = self.ctx.state.units.current_unit

        # Scan configuration box
        scan_grp = QGroupBox("Operating Point & Raster Scan", right_widget)
        scan_form = QFormLayout(scan_grp)

        self.t0_spin = QDoubleSpinBox(scan_grp)
        self.t0_spin.setRange(0.01, 400.0)
        self.t0_spin.setDecimals(4)
        self.t0_spin.setSuffix(" K")

        self.ibias_spin = CurrentSpinBox(u_cur, si_min=-1.0, si_max=1.0, decimals=3, si_step=10e-6)
        self.vbias_spin = VoltageSpinBox(
            self.ctx.state.units.voltage_unit, si_min=-10.0, si_max=10.0, decimals=4, si_step=0.1e-3
        )

        self.scan_xmin_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        self.scan_xmax_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        self.scan_ymin_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        self.scan_ymax_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        self.dx_scan_spin = LengthSpinBox(u_len, si_min=1e-9, si_max=1e-3, si_step=0.1e-6)
        self.dy_scan_spin = LengthSpinBox(u_len, si_min=1e-9, si_max=1e-3, si_step=0.1e-6)

        bounds_row1 = QHBoxLayout()
        bounds_row1.addWidget(QLabel("x:"))
        bounds_row1.addWidget(self.scan_xmin_spin)
        bounds_row1.addWidget(QLabel("to"))
        bounds_row1.addWidget(self.scan_xmax_spin)
        bounds_row2 = QHBoxLayout()
        bounds_row2.addWidget(QLabel("y:"))
        bounds_row2.addWidget(self.scan_ymin_spin)
        bounds_row2.addWidget(QLabel("to"))
        bounds_row2.addWidget(self.scan_ymax_spin)
        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("dx:"))
        step_row.addWidget(self.dx_scan_spin)
        step_row.addWidget(QLabel("dy:"))
        step_row.addWidget(self.dy_scan_spin)

        self.fit_scan_btn = QPushButton("Fit Scan Box to Sample", scan_grp)
        self.fit_scan_btn.clicked.connect(self.fit_scan_box_to_sample)

        self.warm_start_cb = QCheckBox("Warm start (serpentine)", scan_grp)
        self.n_jobs_spin = QSpinBox(scan_grp)
        self.n_jobs_spin.setRange(-1, 64)
        self.n_jobs_spin.setToolTip("1 = sequential, >1 = workers, -1 = all CPU cores via joblib")
        self.n_jobs_spin.valueChanged.connect(self._normalize_n_jobs_spin)

        opt_row = QHBoxLayout()
        opt_row.addWidget(self.warm_start_cb)
        opt_row.addWidget(QLabel("n_jobs:"))
        opt_row.addWidget(self.n_jobs_spin)
        opt_row.addWidget(self.fit_scan_btn)

        run_row = QHBoxLayout()
        self.run_scan_btn = QPushButton("Run Full SLM Scan", scan_grp)
        self.stop_btn = QPushButton("Stop", scan_grp)
        self.run_scan_btn.clicked.connect(self.run_full_scan)
        self.stop_btn.clicked.connect(self.ctx.workers.cancel_all)
        run_row.addWidget(self.run_scan_btn, 1)
        run_row.addWidget(self.stop_btn)

        for w in (self.t0_spin, self.n_jobs_spin):
            w.valueChanged.connect(self._on_results_cfg_changed)
        self.ibias_spin.siValueChanged.connect(self._on_results_cfg_changed)
        self.vbias_spin.siValueChanged.connect(self._on_results_cfg_changed)
        for w in (
            self.scan_xmin_spin,
            self.scan_xmax_spin,
            self.scan_ymin_spin,
            self.scan_ymax_spin,
            self.dx_scan_spin,
            self.dy_scan_spin,
        ):
            w.siValueChanged.connect(self._on_results_cfg_changed)
        self.warm_start_cb.toggled.connect(self._on_results_cfg_changed)

        scan_form.addRow("Bath T0:", self.t0_spin)
        scan_form.addRow("Bias I_bias:", self.ibias_spin)
        scan_form.addRow("Bias V_bias:", self.vbias_spin)
        scan_form.addRow("Scan X:", bounds_row1)
        scan_form.addRow("Scan Y:", bounds_row2)
        scan_form.addRow("Step size:", step_row)
        scan_form.addRow(opt_row)
        scan_form.addRow(run_row)
        layout.addWidget(scan_grp)

        # Display controls for right map
        disp_row = QHBoxLayout()
        self.right_qty_combo = QComboBox(right_widget)
        for k, lbl in (
            ("delta_V", "delta_V"),
            ("V", "V_probes"),
            ("V_lockin", "V_lockin"),
            ("V_dc", "V_dc"),
            ("max_T", "max_T"),
            ("converged", "converged"),
        ):
            self.right_qty_combo.addItem(lbl, k)

        self.cmap_combo = QComboBox(right_widget)
        for cm in ("magma", "viridis", "inferno", "coolwarm", "RdBu_r"):
            self.cmap_combo.addItem(cm, cm)

        self.auto_scale_cb = QCheckBox("Auto scale", right_widget)
        self.auto_scale_cb.setChecked(True)
        self.vmin_spin = QDoubleSpinBox(right_widget)
        self.vmin_spin.setRange(-1e6, 1e6)
        self.vmin_spin.setDecimals(4)
        self.vmax_spin = QDoubleSpinBox(right_widget)
        self.vmax_spin.setRange(-1e6, 1e6)
        self.vmax_spin.setDecimals(4)
        self.outline_cb = QCheckBox("Outline", right_widget)
        self.outline_cb.setChecked(True)

        for w in (self.right_qty_combo, self.cmap_combo):
            w.currentIndexChanged.connect(self._on_right_view_changed)
        self.auto_scale_cb.toggled.connect(self._on_scale_toggled)
        self.vmin_spin.valueChanged.connect(self._on_right_view_changed)
        self.vmax_spin.valueChanged.connect(self._on_right_view_changed)
        self.outline_cb.toggled.connect(self._on_right_view_changed)

        disp_row.addWidget(self.right_qty_combo)
        disp_row.addWidget(self.cmap_combo)
        disp_row.addWidget(self.auto_scale_cb)
        disp_row.addWidget(QLabel("min:"))
        disp_row.addWidget(self.vmin_spin)
        disp_row.addWidget(QLabel("max:"))
        disp_row.addWidget(self.vmax_spin)
        disp_row.addWidget(self.outline_cb)
        layout.addLayout(disp_row)

        self.right_canvas = MplCanvas(right_widget, figsize=(6.0, 4.4))
        self.right_canvas.clicked.connect(self._on_canvas_spot_clicked)
        layout.addWidget(self.right_canvas, 1)

        # Sweep stack playback slider (hidden/disabled until a 2D sweep exists)
        play_row = QHBoxLayout()
        self.play_btn = QPushButton("Play", right_widget)
        self.play_btn.setCheckable(True)
        self.play_btn.setEnabled(False)
        self.play_btn.toggled.connect(self._toggle_play)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal, right_widget)
        self.frame_slider.setEnabled(False)
        self.frame_slider.valueChanged.connect(self._on_frame_slider_changed)
        self.frame_label = QLabel("Frame: —", right_widget)
        play_row.addWidget(self.play_btn)
        play_row.addWidget(self.frame_slider, 1)
        play_row.addWidget(self.frame_label)
        layout.addLayout(play_row)

        # Parameter Sweep panel
        sweep_grp = QGroupBox("Parameter Sweep & Line Cut", right_widget)
        sweep_layout = QVBoxLayout(sweep_grp)
        sw_top = QHBoxLayout()
        self.sweep_target_combo = QComboBox(sweep_grp)
        self.sweep_target_combo.addItem("Bath T0 [K]", "T0")
        self.sweep_target_combo.addItem("Bias Current [A]", "I_bias")
        self.sweep_target_combo.addItem("Laser dT_max [K]", "delta_T_max")
        self.sweep_target_combo.addItem("Line Cut along X [um]", "line_x")
        self.sweep_target_combo.addItem("Line Cut along Y [um]", "line_y")
        self.sweep_start_spin = QDoubleSpinBox(sweep_grp)
        self.sweep_start_spin.setRange(-1e6, 1e6)
        self.sweep_start_spin.setDecimals(6)
        self.sweep_start_spin.setValue(7.0)
        self.sweep_stop_spin = QDoubleSpinBox(sweep_grp)
        self.sweep_stop_spin.setRange(-1e6, 1e6)
        self.sweep_stop_spin.setDecimals(6)
        self.sweep_stop_spin.setValue(9.0)
        self.sweep_steps_spin = QSpinBox(sweep_grp)
        self.sweep_steps_spin.setRange(2, 100)
        self.sweep_steps_spin.setValue(4)

        self.sweep_target_combo.currentIndexChanged.connect(self._on_sweep_ui_changed)
        self.sweep_start_spin.valueChanged.connect(self._on_sweep_ui_changed)
        self.sweep_stop_spin.valueChanged.connect(self._on_sweep_ui_changed)
        self.sweep_steps_spin.valueChanged.connect(self._on_sweep_ui_changed)

        sw_top.addWidget(QLabel("Target:"))
        sw_top.addWidget(self.sweep_target_combo)
        sw_top.addWidget(QLabel("Start:"))
        sw_top.addWidget(self.sweep_start_spin)
        sw_top.addWidget(QLabel("Stop:"))
        sw_top.addWidget(self.sweep_stop_spin)
        sw_top.addWidget(QLabel("Steps:"))
        sw_top.addWidget(self.sweep_steps_spin)
        sweep_layout.addLayout(sw_top)

        sw_btns = QHBoxLayout()
        self.run_2d_sweep_btn = QPushButton("Run 2D Map Sweep", sweep_grp)
        self.run_1d_sweep_btn = QPushButton("Run 1D Sweep / Line Cut", sweep_grp)
        self.run_2d_sweep_btn.clicked.connect(self.run_2d_map_sweep)
        self.run_1d_sweep_btn.clicked.connect(self.run_1d_sweep)
        sw_btns.addWidget(self.run_2d_sweep_btn)
        sw_btns.addWidget(self.run_1d_sweep_btn)
        sweep_layout.addLayout(sw_btns)
        layout.addWidget(sweep_grp)

        # Export buttons
        exp_row = QHBoxLayout()
        self.save_map_tiff_btn = QPushButton("Save SLM Map (Raw 32-bit TIFF)", right_widget)
        self.save_stack_tiff_btn = QPushButton("Save Sweep Stack (Multi-Page TIFF)", right_widget)
        self.export_png_btn = QPushButton("Export PNG", right_widget)
        self.save_map_tiff_btn.clicked.connect(self._export_right_tiff)
        self.save_stack_tiff_btn.clicked.connect(self._export_sweep_stack_tiff)
        self.export_png_btn.clicked.connect(self._export_right_png)
        exp_row.addWidget(self.save_map_tiff_btn)
        exp_row.addWidget(self.save_stack_tiff_btn)
        exp_row.addWidget(self.export_png_btn)
        layout.addLayout(exp_row)

        self.splitter.addWidget(right_scroll)

    # ------------------------------------------------------------------
    # State Sync & Scan Grid Helpers
    # ------------------------------------------------------------------
    def _on_splitter_moved(self) -> None:
        if not self._updating_ui:
            self.ctx.state.ui.splitter_sizes["results"] = list(self.splitter.sizes())
            self.ctx.notify_ui_change()

    def _on_left_view_changed(self) -> None:
        if not self._updating_ui:
            ui = self.ctx.state.ui
            ui.results_left_view = str(self.left_view_combo.currentData())
            ui.results_vector_overlay = str(self.vector_combo.currentData())
            self.ctx.notify_ui_change()
        self._redraw_left_canvas()

    def _on_right_view_changed(self) -> None:
        if not self._updating_ui:
            ui = self.ctx.state.ui
            ui.results_right_qty = str(self.right_qty_combo.currentData())
            ui.results_cmap = str(self.cmap_combo.currentData())
            ui.results_vmin = float(self.vmin_spin.value())
            ui.results_vmax = float(self.vmax_spin.value())
            ui.results_outline = self.outline_cb.isChecked()
            self.ctx.notify_ui_change()
        self._redraw_right_canvas()

    def _on_sweep_ui_changed(self) -> None:
        if not self._updating_ui:
            ui = self.ctx.state.ui
            ui.results_sweep_target = str(self.sweep_target_combo.currentData())
            ui.results_sweep_start = float(self.sweep_start_spin.value())
            ui.results_sweep_stop = float(self.sweep_stop_spin.value())
            ui.results_sweep_steps = int(self.sweep_steps_spin.value())
            self.ctx.notify_ui_change()

    def _on_scale_toggled(self) -> None:
        auto = self.auto_scale_cb.isChecked()
        self.vmin_spin.setEnabled(not auto)
        self.vmax_spin.setEnabled(not auto)
        if not self._updating_ui:
            self.ctx.state.ui.results_auto_scale = auto
            self.ctx.notify_ui_change()
        self._redraw_right_canvas()

    def _normalize_n_jobs_spin(self, val: int) -> None:
        if val == 0:
            prev = self.ctx.state.results.n_jobs
            new_val = -1 if prev >= 1 else 1
            self.n_jobs_spin.blockSignals(True)
            self.n_jobs_spin.setValue(new_val)
            self.n_jobs_spin.blockSignals(False)

    def _on_results_cfg_changed(self) -> None:
        if self._updating_ui:
            return
        rc = self.ctx.state.results
        rc.T0 = float(self.t0_spin.value())
        if self.ctx.state.measurement.bias_mode == "voltage":
            rc.I_bias = self.vbias_spin.si_value()
        else:
            rc.I_bias = self.ibias_spin.si_value()
        xmin = self.scan_xmin_spin.si_value()
        xmax = self.scan_xmax_spin.si_value()
        ymin = self.scan_ymin_spin.si_value()
        ymax = self.scan_ymax_spin.si_value()
        if xmax >= xmin and ymax >= ymin:
            rc.scan_bounds = (xmin, xmax, ymin, ymax)
        rc.dx_scan = max(1e-9, self.dx_scan_spin.si_value())
        rc.dy_scan = max(1e-9, self.dy_scan_spin.si_value())
        rc.warm_start = self.warm_start_cb.isChecked()
        nj = int(self.n_jobs_spin.value())
        rc.n_jobs = 1 if nj == 0 else nj
        self.ctx.notify_change("results")

    def fit_scan_box_to_sample(self) -> None:
        try:
            sim = build_simulator(self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer)
            xmin, xmax, ymin, ymax = sim.geometry.bounds
            self.ctx.state.results.scan_bounds = (xmin, xmax, ymin, ymax)
            self.refresh_from_state()
            self.ctx.notify_change("results")
        except Exception as exc:
            QMessageBox.warning(self, "Cannot Fit Scan Box", str(exc))

    def _scan_axes(self, sim: SLMSimulator) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        rc = self.ctx.state.results
        bounds = rc.scan_bounds if rc.scan_bounds is not None else sim.geometry.bounds
        xmin, xmax, ymin, ymax = bounds
        nx = max(2, int(round((xmax - xmin) / max(rc.dx_scan, 1e-9))) + 1)
        ny = max(2, int(round((ymax - ymin) / max(rc.dy_scan, 1e-9))) + 1)
        xs = np.linspace(xmin, xmax, nx, dtype=np.float64)
        ys = np.linspace(ymin, ymax, ny, dtype=np.float64)
        return xs, ys

    def flush_to_state(self) -> None:
        for sp in (
            self.t0_spin,
            self.ibias_spin,
            self.vbias_spin,
            self.scan_xmin_spin,
            self.scan_xmax_spin,
            self.scan_ymin_spin,
            self.scan_ymax_spin,
            self.dx_scan_spin,
            self.dy_scan_spin,
            self.n_jobs_spin,
            self.vmin_spin,
            self.vmax_spin,
            self.sweep_start_spin,
            self.sweep_stop_spin,
            self.sweep_steps_spin,
        ):
            if sp.lineEdit() is not None and sp.lineEdit().isModified():
                sp.interpretText()

        rc = self.ctx.state.results
        rc.T0 = float(self.t0_spin.value())
        if self.ctx.state.measurement.bias_mode == "voltage":
            rc.I_bias = self.vbias_spin.si_value()
        else:
            rc.I_bias = self.ibias_spin.si_value()
        xmin = self.scan_xmin_spin.si_value()
        xmax = self.scan_xmax_spin.si_value()
        ymin = self.scan_ymin_spin.si_value()
        ymax = self.scan_ymax_spin.si_value()
        if xmax >= xmin and ymax >= ymin:
            rc.scan_bounds = (xmin, xmax, ymin, ymax)
        rc.dx_scan = max(1e-9, self.dx_scan_spin.si_value())
        rc.dy_scan = max(1e-9, self.dy_scan_spin.si_value())
        rc.warm_start = self.warm_start_cb.isChecked()
        nj = int(self.n_jobs_spin.value())
        rc.n_jobs = 1 if nj == 0 else nj

        ui = self.ctx.state.ui
        ui.results_spot_x_L = float(self._spot_x_L)
        ui.results_spot_y_L = float(self._spot_y_L)
        ui.results_left_view = str(self.left_view_combo.currentData())
        ui.results_vector_overlay = str(self.vector_combo.currentData())
        ui.results_right_qty = str(self.right_qty_combo.currentData())
        ui.results_cmap = str(self.cmap_combo.currentData())
        ui.results_auto_scale = self.auto_scale_cb.isChecked()
        ui.results_vmin = float(self.vmin_spin.value())
        ui.results_vmax = float(self.vmax_spin.value())
        ui.results_outline = self.outline_cb.isChecked()
        ui.results_sweep_target = str(self.sweep_target_combo.currentData())
        ui.results_sweep_start = float(self.sweep_start_spin.value())
        ui.results_sweep_stop = float(self.sweep_stop_spin.value())
        ui.results_sweep_steps = int(self.sweep_steps_spin.value())
        ui.results_frame_index = int(self.frame_slider.value())
        ui.splitter_sizes["results"] = list(self.splitter.sizes())

        cr = self.ctx.state.computed_results
        cr.spot_result = self._spot_result
        cr.spot_dark_result = self._spot_dark_result
        cr.scan_result = self._scan_result
        cr.sweep_frames = list(self._sweep_frames)
        cr.sweep_values = self._sweep_values
        cr.sweep_param_name = self._sweep_param_name
        cr.sweep_stack = self._sweep_stack

    def refresh_from_state(self) -> None:
        self._updating_ui = True
        try:
            rc = self.ctx.state.results
            ui = self.ctx.state.ui
            cr = self.ctx.state.computed_results

            self.t0_spin.setValue(rc.T0)
            is_v = self.ctx.state.measurement.bias_mode == "voltage"
            self.ibias_spin.setVisible(not is_v)
            self.vbias_spin.setVisible(is_v)
            self.ibias_spin.set_si_value(rc.I_bias)
            self.vbias_spin.set_si_value(rc.I_bias)

            bounds = rc.scan_bounds
            if bounds is None:
                try:
                    sim = build_simulator(
                        self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
                    )
                    bounds = sim.geometry.bounds
                except Exception:
                    bounds = self.ctx.state.sample.roi_bounds
            self.scan_xmin_spin.set_si_value(bounds[0])
            self.scan_xmax_spin.set_si_value(bounds[1])
            self.scan_ymin_spin.set_si_value(bounds[2])
            self.scan_ymax_spin.set_si_value(bounds[3])
            self.dx_scan_spin.set_si_value(rc.dx_scan)
            self.dy_scan_spin.set_si_value(rc.dy_scan)
            self.warm_start_cb.setChecked(rc.warm_start)
            self.n_jobs_spin.setValue(rc.n_jobs)

            # UI-only view settings
            self._spot_x_L = float(ui.results_spot_x_L)
            self._spot_y_L = float(ui.results_spot_y_L)
            self.left_view_combo.setCurrentIndex(
                max(0, self.left_view_combo.findData(ui.results_left_view))
            )
            self.vector_combo.setCurrentIndex(
                max(0, self.vector_combo.findData(ui.results_vector_overlay))
            )
            self.right_qty_combo.setCurrentIndex(
                max(0, self.right_qty_combo.findData(ui.results_right_qty))
            )
            self.cmap_combo.setCurrentIndex(max(0, self.cmap_combo.findData(ui.results_cmap)))
            self.auto_scale_cb.setChecked(ui.results_auto_scale)
            self.vmin_spin.setValue(ui.results_vmin)
            self.vmax_spin.setValue(ui.results_vmax)
            self.vmin_spin.setEnabled(not ui.results_auto_scale)
            self.vmax_spin.setEnabled(not ui.results_auto_scale)
            self.outline_cb.setChecked(ui.results_outline)

            self.sweep_target_combo.setCurrentIndex(
                max(0, self.sweep_target_combo.findData(ui.results_sweep_target))
            )
            self.sweep_start_spin.setValue(ui.results_sweep_start)
            self.sweep_stop_spin.setValue(ui.results_sweep_stop)
            self.sweep_steps_spin.setValue(ui.results_sweep_steps)

            # Restore computed simulation outputs
            self._spot_result = cr.spot_result
            self._spot_dark_result = cr.spot_dark_result
            self._scan_result = cr.scan_result
            self._sweep_frames = list(cr.sweep_frames)
            self._sweep_values = cr.sweep_values
            self._sweep_param_name = cr.sweep_param_name
            self._sweep_stack = cr.sweep_stack

            need_sim = (
                (self._spot_result is not None and self._spot_sim is None)
                or ((self._scan_result is not None or bool(self._sweep_frames)) and self._scan_sim is None)
            )
            if need_sim:
                try:
                    rebuilt_sim = build_simulator(
                        self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
                    )
                    if self._spot_result is not None and self._spot_sim is None:
                        self._spot_sim = rebuilt_sim
                    if (self._scan_result is not None or self._sweep_frames) and self._scan_sim is None:
                        self._scan_sim = rebuilt_sim
                except Exception:
                    pass

            if self._sweep_frames:
                n_f = len(self._sweep_frames)
                f_idx = min(max(0, int(ui.results_frame_index)), n_f - 1)
                self.frame_slider.setRange(0, max(0, n_f - 1))
                self.frame_slider.setValue(f_idx)
                self.frame_slider.setEnabled(n_f > 1)
                self.play_btn.setEnabled(n_f > 1)
                self.play_btn.setChecked(False)
                self.play_btn.setText("Play")
                self._play_timer.stop()
                if self._sweep_values is not None and f_idx < self._sweep_values.size:
                    self.frame_label.setText(
                        f"Frame {f_idx + 1}/{n_f} ({self._sweep_param_name}={self._sweep_values[f_idx]:.4g})"
                    )
                else:
                    self.frame_label.setText(f"Frame {f_idx + 1}/{n_f}")
                if self._scan_result is None:
                    self._scan_result = self._sweep_frames[f_idx]
            else:
                self._play_timer.stop()
                self.play_btn.setChecked(False)
                self.play_btn.setText("Play")
                self.play_btn.setEnabled(False)
                self.frame_slider.setEnabled(False)
                self.frame_slider.setRange(0, 0)
                self.frame_label.setText("Frame: —")

            sizes = ui.splitter_sizes.get("results")
            if sizes and len(sizes) == 2 and sum(sizes) > 0:
                self.splitter.setSizes(sizes)
        finally:
            self._updating_ui = False

        if self._spot_result is not None:
            self._update_scalar_readout()
        else:
            self.scalar_readout.setText("Spot not evaluated yet.")
        self._redraw_left_canvas()
        self._redraw_right_canvas()

    def on_units_changed(self) -> None:
        u_len = self.ctx.state.units.length_unit
        u_cur = self.ctx.state.units.current_unit
        u_volt = self.ctx.state.units.voltage_unit
        self.left_canvas.set_coord_unit_label(u_len)
        self.right_canvas.set_coord_unit_label(u_len)
        for sp in (
            self.scan_xmin_spin,
            self.scan_xmax_spin,
            self.scan_ymin_spin,
            self.scan_ymax_spin,
            self.dx_scan_spin,
            self.dy_scan_spin,
        ):
            sp.set_display_unit(u_len)
        self.ibias_spin.set_display_unit(u_cur)
        self.vbias_spin.set_display_unit(u_volt)
        if self._spot_result is not None:
            self._update_scalar_readout()
        self._redraw_left_canvas()
        self._redraw_right_canvas()

    # ------------------------------------------------------------------
    # Dynamic Single-Spot Evaluation & Click Coalescing
    # ------------------------------------------------------------------
    def _on_canvas_spot_clicked(self, x_disp: float, y_disp: float) -> None:
        scale, _ = unit_scale_and_label(self.ctx.state.units.length_unit)
        self.evaluate_spot(x_disp / scale, y_disp / scale)

    def run_spot_at_preview(self) -> None:
        self.evaluate_spot(self.ctx.state.laser.preview_x_L, self.ctx.state.laser.preview_y_L)

    def evaluate_spot(self, x_L: float, y_L: float) -> None:
        """Evaluate single-spot fields at `(x_L, y_L)` asynchronously, coalescing rapid clicks."""
        self._spot_x_L = float(x_L)
        self._spot_y_L = float(y_L)
        self.ctx.state.ui.results_spot_x_L = self._spot_x_L
        self.ctx.state.ui.results_spot_y_L = self._spot_y_L
        self.ctx.notify_ui_change()
        self._redraw_right_canvas()

        if self._spot_running:
            self._pending_spot = (self._spot_x_L, self._spot_y_L)
            return

        try:
            sim = build_simulator(self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Setup", str(exc))
            return

        self._spot_running = True
        self._spot_sim = sim
        target_x, target_y = self._spot_x_L, self._spot_y_L

        def _work(_pcb, chk):
            if chk():
                raise ScanCancelledError("Cancelled.")
            dark = sim.dark_state()
            if chk():
                raise ScanCancelledError("Cancelled.")
            on_res = sim.evaluate(
                target_x,
                target_y,
                initial_phi=dark.phi if dark.convergence.converged else None,
                initial_state=dark.meta.get("stream_function") if dark.convergence.converged else None,
            )
            return on_res, dark

        def _done(payload: Any) -> None:
            on_res, dark = payload
            self._spot_result = on_res
            self._spot_dark_result = dark
            self.ctx.state.computed_results.spot_result = on_res
            self.ctx.state.computed_results.spot_dark_result = dark
            self.ctx.notify_ui_change()
            self._spot_running = False
            self._update_scalar_readout()
            self._redraw_left_canvas()
            self._redraw_right_canvas()
            if self._pending_spot is not None:
                nx_pt, ny_pt = self._pending_spot
                self._pending_spot = None
                self.evaluate_spot(nx_pt, ny_pt)

        def _fail(_err: str) -> None:
            self._spot_running = False
            self._pending_spot = None

        self.ctx.workers.submit(
            _work,
            label=f"Evaluating spot ({target_x * 1e6:.2f}, {target_y * 1e6:.2f}) um...",
            task_group="spot",
            on_finished=_done,
            on_error=lambda _e: _fail(_e),
            on_cancelled=lambda: _fail("cancelled"),
        )

    def _update_scalar_readout(self) -> None:
        res = self._spot_result
        sim = self._spot_sim
        if res is None or sim is None:
            return
        v_scale, v_lbl = unit_scale_and_label(self.ctx.state.units.voltage_unit)
        i_scale, i_lbl = unit_scale_and_label(self.ctx.state.units.current_unit)
        l_scale, l_lbl = unit_scale_and_label(self.ctx.state.units.length_unit)

        v_dark = self._spot_dark_result.V_probes if self._spot_dark_result is not None else 0.0
        dv = res.V_probes - v_dark
        p_diss = compute_power_dissipation(sim.geometry, res)
        _, cons_err = verify_current_conservation(sim.geometry, res)
        xl = res.x_L if res.x_L is not None else 0.0
        yl = res.y_L if res.y_L is not None else 0.0

        self.scalar_readout.setText(
            f"Spot: ({xl * l_scale:.3f}, {yl * l_scale:.3f}) {l_lbl} | "
            f"V_probes: {res.V_probes * v_scale:.4f} {v_lbl} | "
            f"Delta_V: {dv * v_scale:.4f} {v_lbl}\n"
            f"V_source: {res.V_source * v_scale:.4f} {v_lbl} | "
            f"I_total: {res.I_total * i_scale:.3f} {i_lbl} | "
            f"P_diss: {p_diss:.3e} W | Cons. err: {cons_err:.2e} | "
            f"Conv: {res.convergence.converged} ({res.convergence.iterations} it)"
        )

    def _redraw_left_canvas(self) -> None:
        self.left_canvas.clear()
        res = self._spot_result
        sim = self._spot_sim
        if res is None or sim is None:
            ax = self.left_canvas.figure.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                "Click 'Evaluate Spot' or click on the SLM map\nto inspect local 2D fields.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            self.left_canvas.draw_idle()
            return

        geom = sim.geometry
        l_scale, l_lbl = unit_scale_and_label(self.ctx.state.units.length_unit)
        v_scale, v_lbl = unit_scale_and_label(self.ctx.state.units.voltage_unit)
        xmin, xmax, ymin, ymax = geom.bounds
        extent = [xmin * l_scale, xmax * l_scale, ymin * l_scale, ymax * l_scale]
        view = str(self.left_view_combo.currentData())
        overlay = str(self.vector_combo.currentData())

        def _add_overlay(ax, fx: NDArray[np.float64], fy: NDArray[np.float64]) -> None:
            if overlay == "none":
                return
            has_flow = bool(
                np.any(np.isfinite(fx[geom.mask]) & (np.hypot(fx[geom.mask], fy[geom.mask]) > 0.0))
            )
            if not has_flow:
                return
            xc = geom.x_centers * l_scale
            yc = geom.y_centers * l_scale
            if overlay == "streamlines":
                u = np.where(geom.mask, fx, 0.0)
                v = np.where(geom.mask, fy, 0.0)
                ax.streamplot(xc, yc, u, v, color="white", linewidth=0.7, density=1.0, arrowsize=0.8)
            else:
                s = max(1, min(geom.nx, geom.ny) // 12)
                ax.quiver(
                    xc[::s],
                    yc[::s],
                    np.where(geom.mask, fx, np.nan)[::s, ::s],
                    np.where(geom.mask, fy, np.nan)[::s, ::s],
                    color="white",
                )

        if view == "dual_js_jn":
            ax_s = self.left_canvas.figure.add_subplot(211)
            ax_n = self.left_canvas.figure.add_subplot(212, sharex=ax_s, sharey=ax_s)
            im_s = ax_s.imshow(res.Js_mag, origin="lower", extent=extent, aspect="equal", cmap="viridis")
            _add_overlay(ax_s, res.Jsx, res.Jsy)
            self.left_canvas.figure.colorbar(im_s, ax=ax_s, label="|J_s| [A/m^2]")
            ax_s.set_title("Supercurrent |J_s(x, y)|")
            ax_s.set_ylabel(f"y [{l_lbl}]")

            im_n = ax_n.imshow(res.Jn_mag, origin="lower", extent=extent, aspect="equal", cmap="magma")
            _add_overlay(ax_n, res.Jnx, res.Jny)
            self.left_canvas.figure.colorbar(im_n, ax=ax_n, label="|J_n| [A/m^2]")
            ax_n.set_title("Normal Current |J_n(x, y)|")
            ax_n.set_xlabel(f"x [{l_lbl}]")
            ax_n.set_ylabel(f"y [{l_lbl}]")
            for ax in (ax_s, ax_n):
                if res.x_L is not None and res.y_L is not None:
                    ax.plot(res.x_L * l_scale, res.y_L * l_scale, "+", color="cyan", ms=9, mew=1.8)
        elif view == "phi":
            ax = self.left_canvas.figure.add_subplot(111)
            phi_s = res.phi * v_scale
            mesh = ax.pcolormesh(
                geom.x_nodes * l_scale,
                geom.y_nodes * l_scale,
                np.ma.masked_invalid(phi_s),
                shading="gouraud",
                cmap="coolwarm",
            )
            self.left_canvas.figure.colorbar(mesh, ax=ax, label=f"phi [{v_lbl}]")
            ax.set_aspect("equal")
            ax.set_title("Electrostatic Potential phi(x, y)")
            ax.set_xlabel(f"x [{l_lbl}]")
            ax.set_ylabel(f"y [{l_lbl}]")
        else:
            ax = self.left_canvas.figure.add_subplot(111)
            if view == "T":
                data, cmap, lbl, title = res.T, "inferno", "T [K]", "Temperature T(x, y)"
                fx, fy = res.Jx, res.Jy
            elif view == "J_mag":
                data, cmap, lbl, title = res.J_mag, "viridis", "|J| [A/m^2]", "Total Current |J(x, y)|"
                fx, fy = res.Jx, res.Jy
            elif view == "normal_fraction":
                data, cmap, lbl, title = (
                    compute_normal_fraction(res),
                    "plasma",
                    "|Jn|/(|Jn|+|Js|)",
                    "Normal Current Fraction",
                )
                fx, fy = res.Jx, res.Jy
            else:
                data, cmap, lbl, title = res.dissipation, "hot", "J.E [W/m^3]", "Local Dissipation J.E"
                fx, fy = res.Jx, res.Jy

            im = ax.imshow(data, origin="lower", extent=extent, aspect="equal", cmap=cmap)
            _add_overlay(ax, fx, fy)
            if res.x_L is not None and res.y_L is not None:
                ax.plot(res.x_L * l_scale, res.y_L * l_scale, "+", color="cyan", ms=9, mew=1.8)
            self.left_canvas.figure.colorbar(im, ax=ax, label=lbl)
            ax.set_title(title)
            ax.set_xlabel(f"x [{l_lbl}]")
            ax.set_ylabel(f"y [{l_lbl}]")

        self.left_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Full SLM Scan & Sweeps
    # ------------------------------------------------------------------
    def _make_throttled_partial(self, partial_cb, min_interval_s: float = 0.10):
        last_emit = [0.0]

        def _throttled(partial_res: ScanResult | LockInScanResult) -> None:
            now = time.monotonic()
            if now - last_emit[0] >= min_interval_s:
                last_emit[0] = now
                partial_cb(partial_res)

        return _throttled

    def _apply_partial_scan_frame(
        self, sim: SLMSimulator, partial_res: ScanResult | LockInScanResult
    ) -> None:
        self._scan_sim = sim
        self._scan_result = partial_res
        self._scan_in_progress = True
        if isinstance(partial_res, LockInScanResult):
            want = "V_lockin"
            if self.right_qty_combo.currentData() not in ("V_lockin", "V_dc", "converged"):
                self.right_qty_combo.blockSignals(True)
                self.right_qty_combo.setCurrentIndex(max(0, self.right_qty_combo.findData(want)))
                self.right_qty_combo.blockSignals(False)
        else:
            if self.right_qty_combo.currentData() in ("V_lockin", "V_dc"):
                self.right_qty_combo.blockSignals(True)
                self.right_qty_combo.setCurrentIndex(max(0, self.right_qty_combo.findData("delta_V")))
                self.right_qty_combo.blockSignals(False)
        self._redraw_right_canvas()

    def run_full_scan(self) -> None:
        try:
            sim = build_simulator(self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Setup", str(exc))
            return

        xs, ys = self._scan_axes(sim)
        rc = self.ctx.state.results
        mc = self.ctx.state.measurement

        self._scan_sim = sim
        self._scan_in_progress = True
        self._sweep_stack = None
        self._sweep_frames = []
        self.play_btn.setEnabled(False)
        self.frame_slider.setEnabled(False)
        self.frame_label.setText("Frame: —")

        def _work(pcb, chk, partial_cb):
            throttled = self._make_throttled_partial(partial_cb)
            if mc.mode == "lockin":
                return sim.lockin_scan(
                    xs,
                    ys,
                    modulation=mc.lockin_modulation,
                    convention=mc.lockin_convention,
                    harmonic=mc.lockin_harmonic,
                    delta_T_dc=mc.delta_T_dc,
                    delta_T_ac=mc.delta_T_ac,
                    n_phase_samples=mc.n_phase_samples,
                    warm_start=rc.warm_start,
                    n_jobs=rc.n_jobs,
                    progress_callback=pcb,
                    cancel_check=chk,
                    partial_callback=throttled,
                )
            return sim.scan(
                xs,
                ys,
                warm_start=rc.warm_start,
                n_jobs=rc.n_jobs,
                progress_callback=pcb,
                cancel_check=chk,
                partial_callback=throttled,
            )

        def _on_partial(partial_res: Any) -> None:
            self._apply_partial_scan_frame(sim, partial_res)

        def _done(res: Any) -> None:
            self._scan_in_progress = False
            self._scan_sim = sim
            self._scan_result = res
            self._sweep_values = None
            self._sweep_param_name = ""
            cr = self.ctx.state.computed_results
            cr.scan_result = res
            cr.sweep_frames = []
            cr.sweep_values = None
            cr.sweep_param_name = ""
            cr.sweep_stack = None
            if isinstance(res, LockInScanResult):
                self.right_qty_combo.setCurrentIndex(max(0, self.right_qty_combo.findData("V_lockin")))
            else:
                self.right_qty_combo.setCurrentIndex(max(0, self.right_qty_combo.findData("delta_V")))
            self.ctx.notify_ui_change()
            self._redraw_right_canvas()

        def _stop_flag(*_args) -> None:
            self._scan_in_progress = False
            self._redraw_right_canvas()

        self.ctx.workers.submit(
            _work,
            label=f"Running {xs.size}x{ys.size} SLM scan...",
            task_group="scan",
            cancel_previous_in_group=True,
            pass_partial=True,
            on_partial=_on_partial,
            on_finished=_done,
            on_error=_stop_flag,
            on_cancelled=_stop_flag,
        )

    def run_iv_curve_at_spot(self) -> None:
        try:
            sim = build_simulator(self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Setup", str(exc))
            return

        i_target = abs(self.ctx.state.results.I_bias)
        i_max = max(i_target * 2.0, 100e-6)
        currents = np.linspace(0.0, i_max, 11, dtype=np.float64)
        x_L, y_L = self._spot_x_L, self._spot_y_L

        def _work(pcb, chk):
            def _pcb_dark(c, t, msg):
                pcb(c, 2 * t, f"Dark: {msg}")

            def _pcb_ill(c, t, msg):
                pcb(t + c, 2 * t, f"Illuminated: {msg}")

            iv_dark = sim.iv_curve(
                currents, illuminated=False, progress_callback=_pcb_dark, cancel_check=chk
            )
            iv_illum = sim.iv_curve(
                currents,
                x_L=x_L,
                y_L=y_L,
                illuminated=True,
                progress_callback=_pcb_ill,
                cancel_check=chk,
            )
            return iv_dark, iv_illum

        def _done(payload: Any) -> None:
            iv_dark, iv_illum = payload
            dlg = IVCurveDialog(
                iv_dark,
                iv_illum,
                self.ctx.state.units.current_unit,
                self.ctx.state.units.voltage_unit,
                parent=self,
            )
            dlg.exec()

        self.ctx.workers.submit(
            _work,
            label="Computing I-V curve (dark vs illuminated)...",
            task_group="iv",
            on_finished=_done,
        )

    def run_2d_map_sweep(self) -> None:
        try:
            sim = build_simulator(self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Setup", str(exc))
            return

        target = str(self.sweep_target_combo.currentData())
        if target in ("line_x", "line_y"):
            QMessageBox.information(
                self,
                "1D Target Selected",
                "Line Cut X / Y runs a 1D scan. Select T0, I_bias, or delta_T_max for a 2D Map Sweep.",
            )
            return
        vals = np.linspace(
            float(self.sweep_start_spin.value()),
            float(self.sweep_stop_spin.value()),
            int(self.sweep_steps_spin.value()),
            dtype=np.float64,
        )
        xs, ys = self._scan_axes(sim)
        rc = self.ctx.state.results
        mc = self.ctx.state.measurement
        laser_snapshot = LaserConfig.from_dict(self.ctx.state.laser.to_dict())
        warm_start = rc.warm_start
        n_jobs = rc.n_jobs
        t0_base = rc.T0
        ib_base = rc.I_bias
        bias_mode = mc.bias_mode
        solver_cfg = mc.solver_config.to_solver_config(bias_mode)
        use_scr = mc.use_screening
        scr_cfg = mc.screening_config.to_screening_config()
        is_lockin = mc.mode == "lockin"
        li_mod = mc.lockin_modulation
        li_conv = mc.lockin_convention
        li_harm = mc.lockin_harmonic
        li_dc = mc.delta_T_dc
        li_ac = mc.delta_T_ac
        li_nph = mc.n_phase_samples

        def _work(pcb, chk, partial_cb):
            throttled = self._make_throttled_partial(partial_cb)
            frames: list[ScanResult | LockInScanResult] = []
            n_frames = vals.size
            pts_per_frame = xs.size * ys.size
            total_pts = n_frames * pts_per_frame
            for idx, v in enumerate(vals):
                if chk():
                    raise ScanCancelledError("Sweep cancelled.")
                t0_use = float(v) if target == "T0" else None
                ib_use = float(v) if target == "I_bias" else None
                th_use = None
                if target == "delta_T_max":
                    lc_local = LaserConfig.from_dict(laser_snapshot.to_dict())
                    lc_local.amplitude_mode = "delta_T_max"
                    lc_local.delta_T_max = float(v)
                    th_use = build_thermal_model(lc_local)

                def _frame_pcb(c, t, msg, f_idx=idx, f_val=float(v)):
                    pcb(
                        f_idx * pts_per_frame + c,
                        total_pts,
                        f"Sweep {target}={f_val:.3g} ({f_idx + 1}/{n_frames}): {msg}",
                    )

                if is_lockin:
                    sim_use = (
                        SLMSimulator(
                            sim.geometry,
                            th_use if th_use is not None else sim.thermal,
                            sim.constitutive,
                            T0=t0_use if t0_use is not None else t0_base,
                            I_bias=ib_use if ib_use is not None else ib_base,
                            solver_config=solver_cfg,
                            screening=scr_cfg if use_scr else False,
                        )
                        if th_use is not None
                        else sim
                    )
                    res_f = sim_use.lockin_scan(
                        xs,
                        ys,
                        modulation=li_mod,
                        convention=li_conv,
                        harmonic=li_harm,
                        delta_T_dc=li_dc,
                        delta_T_ac=li_ac,
                        n_phase_samples=li_nph,
                        T0=t0_use,
                        I_bias=ib_use,
                        warm_start=warm_start,
                        n_jobs=n_jobs,
                        progress_callback=_frame_pcb,
                        cancel_check=chk,
                        partial_callback=throttled,
                    )
                else:
                    res_f = sim.scan(
                        xs,
                        ys,
                        T0=t0_use,
                        I_bias=ib_use,
                        thermal=th_use,
                        warm_start=warm_start,
                        n_jobs=n_jobs,
                        progress_callback=_frame_pcb,
                        cancel_check=chk,
                        partial_callback=throttled,
                    )
                frames.append(res_f)
                partial_cb(res_f)
            return frames

        def _on_partial(partial_res: Any) -> None:
            self._apply_partial_scan_frame(sim, partial_res)

        def _done(frames: Any) -> None:
            self._scan_in_progress = False
            self._scan_sim = sim
            self._sweep_frames = list(frames)
            self._sweep_values = vals
            self._sweep_param_name = target
            self._rebuild_sweep_stack()
            self.frame_slider.setEnabled(len(self._sweep_frames) > 1)
            self.play_btn.setEnabled(len(self._sweep_frames) > 1)
            self.frame_slider.setRange(0, max(0, len(self._sweep_frames) - 1))
            self.frame_slider.setValue(0)
            self._on_frame_slider_changed(0)
            cr = self.ctx.state.computed_results
            cr.sweep_frames = list(self._sweep_frames)
            cr.sweep_values = self._sweep_values
            cr.sweep_param_name = self._sweep_param_name
            cr.sweep_stack = self._sweep_stack
            cr.scan_result = self._scan_result
            self.ctx.notify_ui_change()

        def _stop_flag(*_args) -> None:
            self._scan_in_progress = False
            self._redraw_right_canvas()

        self.ctx.workers.submit(
            _work,
            label=f"Running {vals.size}-frame 2D sweep over {target}...",
            task_group="sweep2d",
            cancel_previous_in_group=True,
            pass_partial=True,
            on_partial=_on_partial,
            on_finished=_done,
            on_error=_stop_flag,
            on_cancelled=_stop_flag,
        )

    def run_1d_sweep(self) -> None:
        try:
            sim = build_simulator(self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Setup", str(exc))
            return

        target = str(self.sweep_target_combo.currentData())
        n_steps = int(self.sweep_steps_spin.value())
        v_start = float(self.sweep_start_spin.value())
        v_stop = float(self.sweep_stop_spin.value())
        x_L, y_L = self._spot_x_L, self._spot_y_L
        laser_snapshot = LaserConfig.from_dict(self.ctx.state.laser.to_dict())

        if target in ("line_x", "line_y"):
            xmin, xmax, ymin, ymax = sim.geometry.bounds
            if target == "line_x":
                x_pts = np.linspace(xmin, xmax, max(n_steps, 5), dtype=np.float64)
                y_pts = np.full_like(x_pts, y_L)
                coord_disp = x_pts * 1e6
                x_lbl = "x_L [um]"
            else:
                y_pts = np.linspace(ymin, ymax, max(n_steps, 5), dtype=np.float64)
                x_pts = np.full_like(y_pts, x_L)
                coord_disp = y_pts * 1e6
                x_lbl = "y_L [um]"

            def _work_line(pcb, chk):
                dark = sim.dark_state()
                v_arr, _ = sim.line_scan(
                    x_pts, y_pts, progress_callback=pcb, cancel_check=chk
                )
                return coord_disp, v_arr - dark.V_probes, x_lbl

            def _done_line(payload: Any) -> None:
                c_disp, dv_arr, lbl = payload
                v_scale, v_lbl = unit_scale_and_label(self.ctx.state.units.voltage_unit)
                dlg = Sweep1DDialog(
                    f"1D Line Cut ({target})",
                    c_disp,
                    np.asarray(dv_arr) * v_scale,
                    lbl,
                    f"Delta_V [{v_lbl}]",
                    parent=self,
                )
                dlg.exec()

            self.ctx.workers.submit(
                _work_line,
                label=f"Running {target} line cut...",
                task_group="sweep1d",
                on_finished=_done_line,
            )
            return

        vals = np.linspace(v_start, v_stop, n_steps, dtype=np.float64)

        def _work(pcb, chk):
            out_dv = np.empty(vals.size, dtype=np.float64)
            for idx, v in enumerate(vals):
                if chk():
                    raise ScanCancelledError("1D sweep cancelled.")
                t0_use = float(v) if target == "T0" else None
                ib_use = float(v) if target == "I_bias" else None
                th_use = None
                if target == "delta_T_max":
                    lc_local = LaserConfig.from_dict(laser_snapshot.to_dict())
                    lc_local.amplitude_mode = "delta_T_max"
                    lc_local.delta_T_max = float(v)
                    th_use = build_thermal_model(lc_local)
                dv, _, _ = sim.photoresponse(
                    x_L, y_L, T0=t0_use, I_bias=ib_use, thermal=th_use
                )
                out_dv[idx] = dv
                pcb(idx + 1, vals.size, f"1D sweep {idx + 1}/{vals.size}")
            return out_dv

        def _done(dv_arr: Any) -> None:
            v_scale, v_lbl = unit_scale_and_label(self.ctx.state.units.voltage_unit)
            dlg = Sweep1DDialog(
                f"1D Sweep: Delta_V vs {target}",
                vals,
                np.asarray(dv_arr) * v_scale,
                target,
                f"Delta_V [{v_lbl}]",
                parent=self,
            )
            dlg.exec()

        self.ctx.workers.submit(
            _work,
            label=f"Running 1D sweep over {target}...",
            task_group="sweep1d",
            on_finished=_done,
        )

    def _extract_right_array(
        self, res: ScanResult | LockInScanResult
    ) -> tuple[NDArray[np.float64], str, str, float]:
        qty = str(self.right_qty_combo.currentData())
        v_scale, v_lbl = unit_scale_and_label(self.ctx.state.units.voltage_unit)
        if isinstance(res, LockInScanResult):
            if qty == "V_dc":
                return res.V_dc_map, "V_dc", v_lbl, v_scale
            if qty == "converged":
                return res.converged_map.astype(np.float64), "converged", "bool", 1.0
            return res.V_lockin_map, f"V_lockin (h={res.harmonic})", v_lbl, v_scale

        if qty == "V":
            return res.V_map, "V_probes", v_lbl, v_scale
        if qty == "max_T":
            return res.max_T_map, "max_T", "K", 1.0
        if qty == "converged":
            return res.converged_map.astype(np.float64), "converged", "bool", 1.0
        return res.delta_V_map, "delta_V", v_lbl, v_scale

    def _rebuild_sweep_stack(self) -> None:
        if not self._sweep_frames:
            self._sweep_stack = None
            return
        arrays = [self._extract_right_array(fr)[0] for fr in self._sweep_frames]
        self._sweep_stack = np.stack(arrays, axis=0)

    def _on_frame_slider_changed(self, idx: int) -> None:
        if not (0 <= idx < len(self._sweep_frames)):
            return
        self._scan_result = self._sweep_frames[idx]
        self.ctx.state.ui.results_frame_index = int(idx)
        self.ctx.state.computed_results.scan_result = self._scan_result
        if self._sweep_values is not None and idx < self._sweep_values.size:
            self.frame_label.setText(
                f"Frame {idx + 1}/{len(self._sweep_frames)} ({self._sweep_param_name}={self._sweep_values[idx]:.4g})"
            )
        if not self._updating_ui:
            self.ctx.notify_ui_change()
        self._redraw_right_canvas()

    def _toggle_play(self, playing: bool) -> None:
        if playing and len(self._sweep_frames) > 1:
            self.play_btn.setText("Pause")
            self._play_timer.start()
        else:
            self.play_btn.setText("Play")
            self._play_timer.stop()

    def _advance_sweep_frame(self) -> None:
        if not self._sweep_frames:
            self._play_timer.stop()
            return
        nxt = (self.frame_slider.value() + 1) % len(self._sweep_frames)
        self.frame_slider.setValue(nxt)

    def _redraw_right_canvas(self) -> None:
        self.right_canvas.clear()
        ax = self.right_canvas.figure.add_subplot(111)
        res = self._scan_result
        if res is None:
            ax.text(
                0.5,
                0.5,
                "Click 'Run Full SLM Scan' to compute 2D SLM map.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            self.right_canvas.draw_idle()
            return

        l_scale, l_lbl = unit_scale_and_label(self.ctx.state.units.length_unit)
        raw, label_base, unit_lbl, val_scale = self._extract_right_array(res)
        disp = raw * val_scale

        x_edges = _edges_from_centers(res.x_positions * l_scale)
        y_edges = _edges_from_centers(res.y_positions * l_scale)
        cmap = str(self.cmap_combo.currentData() or "magma")
        cmap_obj = plt.get_cmap(cmap).with_extremes(bad="#edf2f7")

        # Mask uncomputed NaN cells (and uncomputed False cells in converged view during live scans)
        if str(self.right_qty_combo.currentData()) == "converged":
            if isinstance(res, LockInScanResult):
                valid_mask = np.isfinite(res.V_lockin_map)
            else:
                valid_mask = np.isfinite(res.V_map)
            disp_plot = np.where(valid_mask, disp, np.nan)
        else:
            disp_plot = disp

        has_finite = bool(np.any(np.isfinite(disp_plot)))
        vmin = None if self.auto_scale_cb.isChecked() else float(self.vmin_spin.value())
        vmax = None if self.auto_scale_cb.isChecked() else float(self.vmax_spin.value())

        if has_finite:
            mesh = ax.pcolormesh(
                x_edges,
                y_edges,
                np.ma.masked_invalid(disp_plot),
                shading="flat",
                cmap=cmap_obj,
                vmin=vmin,
                vmax=vmax,
            )
            self.right_canvas.figure.colorbar(mesh, ax=ax, label=f"{label_base} [{unit_lbl}]")
        else:
            ax.set_xlim(float(x_edges[0]), float(x_edges[-1]))
            ax.set_ylim(float(y_edges[0]), float(y_edges[-1]))

        if self.outline_cb.isChecked() and self._scan_sim is not None:
            if self.ctx.state.units.length_unit == "um":
                _draw_mask_outline(self._scan_sim.geometry, ax, color="cyan", lw=1.0)
            else:
                g = self._scan_sim.geometry
                ny, nx = g.mask.shape
                pad = np.zeros((ny + 2, nx + 2), dtype=np.float64)
                pad[1:-1, 1:-1] = g.mask.astype(np.float64)
                xc_p = np.concatenate([[g.x_centers[0] - g.dx], g.x_centers, [g.x_centers[-1] + g.dx]]) * l_scale
                yc_p = np.concatenate([[g.y_centers[0] - g.dy], g.y_centers, [g.y_centers[-1] + g.dy]]) * l_scale
                ax.contour(xc_p, yc_p, pad, levels=[0.5], colors=["cyan"], linewidths=1.0)

        # Crosshair showing active spot (x_L, y_L)
        ax.axvline(self._spot_x_L * l_scale, color="white", linestyle=":", lw=0.9, alpha=0.8)
        ax.axhline(self._spot_y_L * l_scale, color="white", linestyle=":", lw=0.9, alpha=0.8)
        ax.plot(self._spot_x_L * l_scale, self._spot_y_L * l_scale, "+", color="cyan", ms=10, mew=1.8)

        ax.set_aspect("equal")
        ax.set_xlabel(f"x_L [{l_lbl}]")
        ax.set_ylabel(f"y_L [{l_lbl}]")
        if self._scan_in_progress:
            if isinstance(res, LockInScanResult):
                n_done = int(np.count_nonzero(np.isfinite(res.V_lockin_map)))
            else:
                n_done = int(np.count_nonzero(np.isfinite(res.V_map)))
            n_tot = int(res.V_map.size if hasattr(res, "V_map") else res.V_lockin_map.size)
            ax.set_title(f"SLM Map: {label_base} (computing {n_done}/{n_tot})")
        else:
            ax.set_title(f"SLM Map: {label_base}")
        self.right_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Exporters (Raw 32-bit TIFF, Multi-Page Stack, PNG)
    # ------------------------------------------------------------------
    def _export_left_tiff(self) -> None:
        if self._spot_result is None:
            QMessageBox.information(self, "Nothing to Export", "Evaluate a single spot first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Left Map (Raw 32-bit Float TIFF)", "spot_map.tiff", "TIFF (*.tiff *.tif)"
        )
        if not path:
            return
        res = self._spot_result
        view = str(self.left_view_combo.currentData())
        if view == "dual_js_jn":
            from pathlib import Path
            p = Path(path)
            base_meta = {
                "unit": "A/m^2",
                "x_L_m": res.x_L,
                "y_L_m": res.y_L,
                "T0_K": res.T0,
                "I_total_A": res.I_total,
                "V_probes_V": res.V_probes,
            }
            save_raw_tiff(p, res.Js_mag, metadata={"quantity": "Js_mag", **base_meta})
            jn_path = p.with_name(f"{p.stem}_Jn{p.suffix}")
            save_raw_tiff(jn_path, res.Jn_mag, metadata={"quantity": "Jn_mag", **base_meta})
            return
        elif view == "T":
            arr, qty, unit = res.T, "T", "K"
        elif view == "phi":
            arr, qty, unit = res.phi, "phi", "V"
        elif view == "J_mag":
            arr, qty, unit = res.J_mag, "J_mag", "A/m^2"
        elif view == "normal_fraction":
            arr, qty, unit = compute_normal_fraction(res), "normal_fraction", "1"
        else:
            arr, qty, unit = res.dissipation, "dissipation", "W/m^3"

        meta = {
            "quantity": qty,
            "unit": unit,
            "x_L_m": res.x_L,
            "y_L_m": res.y_L,
            "T0_K": res.T0,
            "I_total_A": res.I_total,
            "V_probes_V": res.V_probes,
        }
        save_raw_tiff(path, arr, metadata=meta)

    def _export_right_tiff(self) -> None:
        if self._scan_result is None:
            QMessageBox.information(self, "Nothing to Export", "Run a full SLM scan first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save SLM Map (Raw 32-bit Float TIFF)", "slm_map.tiff", "TIFF (*.tiff *.tif)"
        )
        if not path:
            return
        raw, qty, _, _ = self._extract_right_array(self._scan_result)
        meta = {
            "quantity": qty,
            "unit": "V" if qty not in ("max_T", "converged") else qty,
            "x_positions_m": self._scan_result.x_positions,
            "y_positions_m": self._scan_result.y_positions,
            "T0_K": self.ctx.state.results.T0,
            "I_bias_A": self.ctx.state.results.I_bias,
        }
        save_raw_tiff(path, raw, metadata=meta)

    def _export_sweep_stack_tiff(self) -> None:
        self._rebuild_sweep_stack()
        if self._sweep_stack is None:
            QMessageBox.information(self, "Nothing to Export", "Run a 2D Map Sweep first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Sweep Stack (Multi-Page 32-bit TIFF)", "sweep_stack.tiff", "TIFF (*.tiff *.tif)"
        )
        if not path:
            return
        meta = {
            "sweep_parameter": self._sweep_param_name,
            "sweep_values": self._sweep_values,
            "quantity": str(self.right_qty_combo.currentData()),
            "x_positions_m": self._sweep_frames[0].x_positions,
            "y_positions_m": self._sweep_frames[0].y_positions,
        }
        save_tiff_stack(path, self._sweep_stack, metadata=meta)

    def _export_right_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Figure PNG", "slm_map.png", "PNG (*.png)")
        if path:
            save_figure_png(path, self.right_canvas.figure)
