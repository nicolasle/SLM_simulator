"""Tab 4: Measurement Mode, Bias, Interactive Terminals/Probes, and Solver/Screening."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..builder import (
    BoundarySegment,
    build_constitutive_model,
    build_geometry_and_constitutive,
    check_screening_compatibility,
    compute_sample_grid,
    detect_outer_boundary_segments,
    resolve_terminal_nodes,
)
from ..state import ProbeConfig
from ..widgets import MplCanvas, ScientificDoubleSpinBox, unit_scale_and_label
from .base import AppContext, BaseTab


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 0.0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


class MeasurementTab(BaseTab):
    """Tab 4: DC/Lock-In mode, bias mode, interactive I+/I- and V+/V- picking, and Solver/Screening."""

    tab_key = "measurement"

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._updating_ui = False
        self._boundary_segments: list[BoundarySegment] = []
        self._seg_first_pt: tuple[float, float] | None = None

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter = self.splitter
        root = QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.addWidget(splitter)

        left_scroll = QScrollArea(splitter)
        left_scroll.setWidgetResizable(True)
        left_panel = QWidget(left_scroll)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(8)
        left_scroll.setWidget(left_panel)

        # 1) Measurement Mode & Bias
        mode_group = QGroupBox("Measurement & Bias Mode", left_panel)
        mode_form = QFormLayout(mode_group)
        self.meas_mode_combo = QComboBox(mode_group)
        self.meas_mode_combo.addItem("DC Photoresponse", "dc")
        self.meas_mode_combo.addItem("Lock-In Demodulation", "lockin")

        self.bias_mode_combo = QComboBox(mode_group)
        self.bias_mode_combo.addItem("Current Equipotential (I_bias)", "current_equipotential")
        self.bias_mode_combo.addItem("Current Uniform Flux (I_bias)", "current_uniform")
        self.bias_mode_combo.addItem("Voltage Bias (V_bias)", "voltage")

        self.lockin_mod_combo = QComboBox(mode_group)
        self.lockin_mod_combo.addItem("Chopped (ON/OFF)", "chopped")
        self.lockin_mod_combo.addItem("Sinusoidal", "sinusoidal")

        self.lockin_conv_combo = QComboBox(mode_group)
        self.lockin_conv_combo.addItem("Fundamental RMS", "fundamental_rms")
        self.lockin_conv_combo.addItem("Fundamental Amplitude", "fundamental_amp")
        self.lockin_conv_combo.addItem("Peak-to-Peak", "peak_to_peak")

        self.lockin_harm_spin = QSpinBox(mode_group)
        self.lockin_harm_spin.setRange(1, 10)

        self.lockin_phases_spin = QSpinBox(mode_group)
        self.lockin_phases_spin.setRange(2, 128)

        self.dt_dc_cb = QCheckBox("Explicit dT_dc [K]:", mode_group)
        self.dt_dc_spin = QDoubleSpinBox(mode_group)
        self.dt_dc_spin.setRange(0.0, 200.0)
        self.dt_dc_spin.setDecimals(4)
        dc_row = QHBoxLayout()
        dc_row.addWidget(self.dt_dc_cb)
        dc_row.addWidget(self.dt_dc_spin, 1)

        self.dt_ac_cb = QCheckBox("Explicit dT_ac [K]:", mode_group)
        self.dt_ac_spin = QDoubleSpinBox(mode_group)
        self.dt_ac_spin.setRange(0.0, 200.0)
        self.dt_ac_spin.setDecimals(4)
        ac_row = QHBoxLayout()
        ac_row.addWidget(self.dt_ac_cb)
        ac_row.addWidget(self.dt_ac_spin, 1)

        for w in (self.meas_mode_combo, self.bias_mode_combo, self.lockin_mod_combo, self.lockin_conv_combo):
            w.currentIndexChanged.connect(self._on_mode_changed)
        for w in (self.lockin_harm_spin, self.lockin_phases_spin, self.dt_dc_spin, self.dt_ac_spin):
            w.valueChanged.connect(self._on_mode_changed)
        self.dt_dc_cb.toggled.connect(self._on_mode_changed)
        self.dt_ac_cb.toggled.connect(self._on_mode_changed)

        mode_form.addRow("Measurement:", self.meas_mode_combo)
        mode_form.addRow("Bias mode:", self.bias_mode_combo)
        mode_form.addRow("Modulation:", self.lockin_mod_combo)
        mode_form.addRow("Convention:", self.lockin_conv_combo)
        mode_form.addRow("Harmonic:", self.lockin_harm_spin)
        mode_form.addRow("Phase samples:", self.lockin_phases_spin)
        mode_form.addRow(dc_row)
        mode_form.addRow(ac_row)
        left_layout.addWidget(mode_group)

        # 2) Interactive Canvas Tool Selector & Terminals
        term_group = QGroupBox("Terminals (I+ Source, I- Drain)", left_panel)
        term_layout = QVBoxLayout(term_group)

        self.tool_combo = QComboBox(term_group)
        self.tool_combo.addItem("Pick I+ Boundary Edge (Click)", "pick_src_seg")
        self.tool_combo.addItem("Pick I- Boundary Edge (Click)", "pick_drn_seg")
        self.tool_combo.addItem("Box Select I+ Nodes (Drag)", "box_src")
        self.tool_combo.addItem("Box Select I- Nodes (Drag)", "box_drn")
        self.tool_combo.addItem("Place V+ Point Probe (Click)", "place_vpos_pt")
        self.tool_combo.addItem("Place V- Point Probe (Click)", "place_vneg_pt")
        self.tool_combo.addItem("Place V+ Segment Probe (2 Clicks)", "place_vpos_seg")
        self.tool_combo.addItem("Place V- Segment Probe (2 Clicks)", "place_vneg_seg")
        self.tool_combo.currentIndexChanged.connect(self._on_tool_changed)
        term_layout.addWidget(self.tool_combo)

        btn_row = QHBoxLayout()
        self.auto_term_btn = QPushButton("Auto Left/Right", term_group)
        self.clear_src_btn = QPushButton("Clear I+", term_group)
        self.clear_drn_btn = QPushButton("Clear I-", term_group)
        self.auto_term_btn.clicked.connect(self._auto_terminals)
        self.clear_src_btn.clicked.connect(lambda: self._clear_terminal(True))
        self.clear_drn_btn.clicked.connect(lambda: self._clear_terminal(False))
        btn_row.addWidget(self.auto_term_btn)
        btn_row.addWidget(self.clear_src_btn)
        btn_row.addWidget(self.clear_drn_btn)
        term_layout.addLayout(btn_row)

        self.term_status_label = QLabel("I+: — nodes | I-: — nodes", term_group)
        term_layout.addWidget(self.term_status_label)
        left_layout.addWidget(term_group)

        # 3) Voltage Probes Table
        probe_group = QGroupBox("Voltage Probes (V+, V-, Auxiliary)", left_panel)
        probe_layout = QVBoxLayout(probe_group)
        self.probe_table = QTableWidget(0, 6, probe_group)
        self.probe_table.setHorizontalHeaderLabels(["Name", "Kind", "x/x1 [um]", "y/y1 [um]", "x2 [um]", "y2 [um]"])
        self.probe_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.probe_table.itemChanged.connect(self._on_probe_item_changed)
        self.probe_table.setMinimumHeight(110)
        probe_layout.addWidget(self.probe_table)

        p_btns = QHBoxLayout()
        self.add_aux_btn = QPushButton("+ Add Aux Probe", probe_group)
        self.del_aux_btn = QPushButton("- Remove Aux", probe_group)
        self.add_aux_btn.clicked.connect(self._add_aux_probe)
        self.del_aux_btn.clicked.connect(self._remove_aux_probe)
        p_btns.addWidget(self.add_aux_btn)
        p_btns.addWidget(self.del_aux_btn)
        probe_layout.addLayout(p_btns)
        self.probe_status_label = QLabel("Probes valid", probe_group)
        self.probe_status_label.setWordWrap(True)
        probe_layout.addWidget(self.probe_status_label)
        left_layout.addWidget(probe_group)

        # 4) Collapsible Advanced Solver & Screening Panel
        self.adv_toggle_btn = QPushButton("Advanced Solver & Self-Screening >>", left_panel)
        self.adv_toggle_btn.setCheckable(True)
        self.adv_toggle_btn.setChecked(True)
        self.adv_toggle_btn.toggled.connect(self._toggle_advanced_panel)
        left_layout.addWidget(self.adv_toggle_btn)

        self.adv_group = QGroupBox("Solver & Screening Settings", left_panel)
        adv_layout = QVBoxLayout(self.adv_group)
        adv_form = QFormLayout()

        self.solver_preset_combo = QComboBox(self.adv_group)
        self.solver_preset_combo.addItem("Default (rtol=1e-8)", "default")
        self.solver_preset_combo.addItem("Fast Preview (rtol=1e-5)", "fast")
        self.solver_preset_combo.addItem("Strict (rtol=1e-10)", "strict")
        self.solver_preset_combo.currentIndexChanged.connect(self._on_solver_preset_changed)

        self.rtol_edit = ScientificDoubleSpinBox(1e-8, min_value=1e-15, max_value=1e-1)
        self.atol_edit = ScientificDoubleSpinBox(1e-12, min_value=1e-24, max_value=1e-2)
        self.max_iters_spin = QSpinBox(self.adv_group)
        self.max_iters_spin.setRange(5, 500)
        self.use_cont_cb = QCheckBox("Use E0 continuation", self.adv_group)

        self.use_screening_cb = QCheckBox("Enable 2D London-Pearl + Biot-Savart Screening", self.adv_group)
        self.scr_tau_spin = QDoubleSpinBox(self.adv_group)
        self.scr_tau_spin.setRange(0.1, 1000.0)
        self.scr_tau_spin.setDecimals(2)
        self.scr_max_nodes_spin = QSpinBox(self.adv_group)
        self.scr_max_nodes_spin.setRange(50, 100000)
        self.scr_max_nodes_spin.setSingleStep(500)
        self.scr_override_cb = QCheckBox("Unlimited dense nodes", self.adv_group)

        self.screening_compat_label = QLabel("Screening compatibility: checking...", self.adv_group)
        self.screening_compat_label.setWordWrap(True)

        for w in (self.rtol_edit, self.atol_edit):
            w.valueChanged.connect(self._on_solver_settings_changed)
        self.max_iters_spin.valueChanged.connect(self._on_solver_settings_changed)
        self.use_cont_cb.toggled.connect(self._on_solver_settings_changed)
        self.use_screening_cb.toggled.connect(self._on_solver_settings_changed)
        self.scr_tau_spin.valueChanged.connect(self._on_solver_settings_changed)
        self.scr_max_nodes_spin.valueChanged.connect(self._on_solver_settings_changed)
        self.scr_override_cb.toggled.connect(self._on_solver_settings_changed)

        adv_form.addRow("Solver preset:", self.solver_preset_combo)
        adv_form.addRow("Newton rtol:", self.rtol_edit)
        adv_form.addRow("Newton atol:", self.atol_edit)
        adv_form.addRow("Max iterations:", self.max_iters_spin)
        adv_form.addRow(self.use_cont_cb)
        adv_form.addRow(self.use_screening_cb)
        adv_form.addRow("Screening tau_ratio:", self.scr_tau_spin)
        adv_form.addRow("Max dense nodes:", self.scr_max_nodes_spin)
        adv_form.addRow(self.scr_override_cb)
        adv_layout.addLayout(adv_form)
        adv_layout.addWidget(self.screening_compat_label)
        left_layout.addWidget(self.adv_group)
        left_layout.addStretch(1)

        # Right interactive canvas
        right_panel = QWidget(splitter)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = MplCanvas(right_panel)
        self.canvas.clicked.connect(self._on_canvas_clicked)
        self.canvas.box_selected.connect(self._on_canvas_box_selected)
        right_layout.addWidget(self.canvas, 1)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([450, 780])
        splitter.splitterMoved.connect(self._on_splitter_moved)

        self.refresh_from_state()

    def _on_splitter_moved(self) -> None:
        if not self._updating_ui:
            self.ctx.state.ui.splitter_sizes["measurement"] = list(self.splitter.sizes())
            self.ctx.notify_ui_change()

    def _toggle_advanced_panel(self, checked: bool) -> None:
        self.adv_group.setVisible(checked)
        self.adv_toggle_btn.setText(
            "Advanced Solver & Self-Screening <<" if checked else "Advanced Solver & Self-Screening >>"
        )
        if not self._updating_ui:
            self.ctx.state.ui.measurement_adv_expanded = bool(checked)
            self.ctx.notify_ui_change()

    def _apply_canvas_tool_mode(self) -> None:
        tool = str(self.tool_combo.currentData())
        self._seg_first_pt = None
        if tool in ("box_src", "box_drn"):
            self.canvas.set_interaction_mode("box_select")
        else:
            self.canvas.set_interaction_mode("click")

    def _on_tool_changed(self) -> None:
        self._apply_canvas_tool_mode()
        if not self._updating_ui:
            self.ctx.state.ui.measurement_tool = str(self.tool_combo.currentData())
            self.ctx.notify_ui_change()

    def _on_mode_changed(self) -> None:
        if self._updating_ui:
            return
        mc = self.ctx.state.measurement
        mc.mode = str(self.meas_mode_combo.currentData())  # type: ignore[assignment]
        mc.bias_mode = str(self.bias_mode_combo.currentData())  # type: ignore[assignment]
        mc.lockin_modulation = str(self.lockin_mod_combo.currentData())  # type: ignore[assignment]
        mc.lockin_convention = str(self.lockin_conv_combo.currentData())  # type: ignore[assignment]
        mc.lockin_harmonic = int(self.lockin_harm_spin.value())
        mc.n_phase_samples = int(self.lockin_phases_spin.value())
        mc.delta_T_dc = float(self.dt_dc_spin.value()) if self.dt_dc_cb.isChecked() else None
        mc.delta_T_ac = float(self.dt_ac_spin.value()) if self.dt_ac_cb.isChecked() else None
        self._sync_enable_states()
        self._update_status_and_canvas()
        self.ctx.notify_change("measurement")

    def _on_solver_preset_changed(self) -> None:
        if self._updating_ui:
            return
        preset = str(self.solver_preset_combo.currentData())
        self.ctx.state.ui.measurement_solver_preset = preset
        sc = self.ctx.state.measurement.solver_config
        if preset == "fast":
            sc.rtol, sc.atol, sc.max_newton_iters = 1e-5, 1e-9, 40
        elif preset == "strict":
            sc.rtol, sc.atol, sc.max_newton_iters = 1e-10, 1e-14, 120
        else:
            sc.rtol, sc.atol, sc.max_newton_iters = 1e-8, 1e-12, 80
        self.refresh_from_state()
        self.ctx.notify_change("measurement")

    def _on_solver_settings_changed(self) -> None:
        if self._updating_ui:
            return
        mc = self.ctx.state.measurement
        mc.solver_config.rtol = float(self.rtol_edit.value())
        mc.solver_config.atol = float(self.atol_edit.value())
        mc.solver_config.max_newton_iters = int(self.max_iters_spin.value())
        mc.solver_config.use_continuation = self.use_cont_cb.isChecked()
        mc.use_screening = self.use_screening_cb.isChecked()
        mc.screening_config.tau_ratio = float(self.scr_tau_spin.value())
        mc.screening_config.max_dense_nodes = (
            None if self.scr_override_cb.isChecked() else int(self.scr_max_nodes_spin.value())
        )
        self.scr_max_nodes_spin.setEnabled(not self.scr_override_cb.isChecked())
        self._update_status_and_canvas()
        self.ctx.notify_change("measurement")

    def _auto_terminals(self) -> None:
        mc = self.ctx.state.measurement
        mc.source_terminal.mode = "auto_left_right"
        mc.source_terminal.segment_indices.clear()
        mc.source_terminal.boxes.clear()
        mc.source_terminal.nodes_mask = None
        mc.drain_terminal.mode = "auto_left_right"
        mc.drain_terminal.segment_indices.clear()
        mc.drain_terminal.boxes.clear()
        mc.drain_terminal.nodes_mask = None
        self._update_status_and_canvas()
        self.ctx.notify_change("measurement")

    def _clear_terminal(self, is_source: bool) -> None:
        term = (
            self.ctx.state.measurement.source_terminal
            if is_source
            else self.ctx.state.measurement.drain_terminal
        )
        term.mode = "segments"
        term.segment_indices.clear()
        term.boxes.clear()
        term.nodes_mask = None
        self._update_status_and_canvas()
        self.ctx.notify_change("measurement")

    def _on_canvas_clicked(self, x_disp: float, y_disp: float) -> None:
        scale, _ = unit_scale_and_label(self.ctx.state.units.length_unit)
        x_m, y_m = x_disp / scale, y_disp / scale
        tool = str(self.tool_combo.currentData())
        mc = self.ctx.state.measurement

        if tool in ("pick_src_seg", "pick_drn_seg"):
            if not self._boundary_segments:
                return
            best = min(
                self._boundary_segments,
                key=lambda s: _point_to_segment_dist(x_m, y_m, s.x1, s.y1, s.x2, s.y2),
            )
            term = mc.source_terminal if tool == "pick_src_seg" else mc.drain_terminal
            if term.mode != "segments":
                term.mode = "segments"
                term.segment_indices = []
            if best.index in term.segment_indices:
                term.segment_indices.remove(best.index)
            else:
                term.segment_indices.append(best.index)
        elif tool == "place_vpos_pt":
            mc.probe_pos = ProbeConfig(name="V+", kind="point", x=x_m, y=y_m)
        elif tool == "place_vneg_pt":
            mc.probe_neg = ProbeConfig(name="V-", kind="point", x=x_m, y=y_m)
        elif tool in ("place_vpos_seg", "place_vneg_seg"):
            if self._seg_first_pt is None:
                self._seg_first_pt = (x_m, y_m)
                return
            x1, y1 = self._seg_first_pt
            self._seg_first_pt = None
            if math.hypot(x_m - x1, y_m - y1) > 1e-12:
                if tool == "place_vpos_seg":
                    mc.probe_pos = ProbeConfig(
                        name="V+", kind="segment", x1=x1, y1=y1, x2=x_m, y2=y_m
                    )
                else:
                    mc.probe_neg = ProbeConfig(
                        name="V-", kind="segment", x1=x1, y1=y1, x2=x_m, y2=y_m
                    )

        self.refresh_from_state()
        self.ctx.notify_change("measurement")

    def _on_canvas_box_selected(self, x0_d: float, y0_d: float, x1_d: float, y1_d: float) -> None:
        scale, _ = unit_scale_and_label(self.ctx.state.units.length_unit)
        box = (x0_d / scale, x1_d / scale, y0_d / scale, y1_d / scale)
        tool = str(self.tool_combo.currentData())
        mc = self.ctx.state.measurement
        if tool == "box_src":
            mc.source_terminal.mode = "boxes"
            mc.source_terminal.boxes.append(box)
        elif tool == "box_drn":
            mc.drain_terminal.mode = "boxes"
            mc.drain_terminal.boxes.append(box)
        self._update_status_and_canvas()
        self.ctx.notify_change("measurement")

    def _add_aux_probe(self) -> None:
        mc = self.ctx.state.measurement
        idx = len(mc.aux_probes) + 1
        name = f"V_aux{idx}"
        while name in mc.aux_probes:
            idx += 1
            name = f"V_aux{idx}"
        mc.aux_probes[name] = ProbeConfig(
            name=name, kind="point", x=mc.probe_pos.x, y=mc.probe_pos.y
        )
        self.refresh_from_state()
        self.ctx.notify_change("measurement")

    def _remove_aux_probe(self) -> None:
        row = self.probe_table.currentRow()
        if row < 2:
            return
        name_item = self.probe_table.item(row, 0)
        if name_item is None:
            return
        name = name_item.text()
        self.ctx.state.measurement.aux_probes.pop(name, None)
        self.refresh_from_state()
        self.ctx.notify_change("measurement")

    def _on_probe_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_ui:
            return
        row = item.row()
        mc = self.ctx.state.measurement
        probes = [mc.probe_pos, mc.probe_neg, *mc.aux_probes.values()]
        if not (0 <= row < len(probes)):
            return
        pr = probes[row]
        txt = item.text().strip()
        try:
            if item.column() == 1 and txt in ("point", "segment"):
                pr.kind = txt  # type: ignore[assignment]
            elif item.column() == 2:
                val = float(txt) * 1e-6
                if pr.kind == "point":
                    pr.x = val
                else:
                    pr.x1 = val
            elif item.column() == 3:
                val = float(txt) * 1e-6
                if pr.kind == "point":
                    pr.y = val
                else:
                    pr.y1 = val
            elif item.column() == 4:
                pr.x2 = float(txt) * 1e-6
            elif item.column() == 5:
                pr.y2 = float(txt) * 1e-6
        except ValueError:
            pass
        self._update_status_and_canvas()
        self.ctx.notify_change("measurement")

    def _sync_enable_states(self) -> None:
        is_lockin = self.ctx.state.measurement.mode == "lockin"
        is_sin = self.ctx.state.measurement.lockin_modulation == "sinusoidal"
        self.lockin_mod_combo.setEnabled(is_lockin)
        self.lockin_conv_combo.setEnabled(is_lockin)
        self.lockin_harm_spin.setEnabled(is_lockin)
        self.lockin_phases_spin.setEnabled(is_lockin and is_sin)
        self.dt_dc_cb.setEnabled(is_lockin and is_sin)
        self.dt_dc_spin.setEnabled(is_lockin and is_sin and self.dt_dc_cb.isChecked())
        self.dt_ac_cb.setEnabled(is_lockin and is_sin)
        self.dt_ac_spin.setEnabled(is_lockin and is_sin and self.dt_ac_cb.isChecked())

    def flush_to_state(self) -> None:
        for w in (
            self.lockin_harm_spin,
            self.lockin_phases_spin,
            self.dt_dc_spin,
            self.dt_ac_spin,
            self.max_iters_spin,
            self.scr_tau_spin,
            self.scr_max_nodes_spin,
        ):
            if w.lineEdit() is not None and w.lineEdit().isModified():
                w.interpretText()
        for w in (self.rtol_edit, self.atol_edit):
            w.commit_if_modified()

        mc = self.ctx.state.measurement
        mc.mode = str(self.meas_mode_combo.currentData())  # type: ignore[assignment]
        mc.bias_mode = str(self.bias_mode_combo.currentData())  # type: ignore[assignment]
        mc.lockin_modulation = str(self.lockin_mod_combo.currentData())  # type: ignore[assignment]
        mc.lockin_convention = str(self.lockin_conv_combo.currentData())  # type: ignore[assignment]
        mc.lockin_harmonic = int(self.lockin_harm_spin.value())
        mc.n_phase_samples = int(self.lockin_phases_spin.value())
        mc.delta_T_dc = float(self.dt_dc_spin.value()) if self.dt_dc_cb.isChecked() else None
        mc.delta_T_ac = float(self.dt_ac_spin.value()) if self.dt_ac_cb.isChecked() else None

        mc.solver_config.rtol = float(self.rtol_edit.value())
        mc.solver_config.atol = float(self.atol_edit.value())
        mc.solver_config.max_newton_iters = int(self.max_iters_spin.value())
        mc.solver_config.use_continuation = self.use_cont_cb.isChecked()
        mc.use_screening = self.use_screening_cb.isChecked()
        mc.screening_config.tau_ratio = float(self.scr_tau_spin.value())
        mc.screening_config.max_dense_nodes = (
            None if self.scr_override_cb.isChecked() else int(self.scr_max_nodes_spin.value())
        )

        ui = self.ctx.state.ui
        ui.measurement_tool = str(self.tool_combo.currentData())
        ui.measurement_solver_preset = str(self.solver_preset_combo.currentData())
        ui.measurement_adv_expanded = self.adv_toggle_btn.isChecked()
        ui.splitter_sizes["measurement"] = list(self.splitter.sizes())

    def refresh_from_state(self) -> None:
        self._updating_ui = True
        try:
            mc = self.ctx.state.measurement
            ui = self.ctx.state.ui
            self.meas_mode_combo.setCurrentIndex(max(0, self.meas_mode_combo.findData(mc.mode)))
            self.bias_mode_combo.setCurrentIndex(max(0, self.bias_mode_combo.findData(mc.bias_mode)))
            self.lockin_mod_combo.setCurrentIndex(
                max(0, self.lockin_mod_combo.findData(mc.lockin_modulation))
            )
            self.lockin_conv_combo.setCurrentIndex(
                max(0, self.lockin_conv_combo.findData(mc.lockin_convention))
            )
            self.lockin_harm_spin.setValue(mc.lockin_harmonic)
            self.lockin_phases_spin.setValue(mc.n_phase_samples)
            self.dt_dc_cb.setChecked(mc.delta_T_dc is not None)
            self.dt_dc_spin.setValue(mc.delta_T_dc if mc.delta_T_dc is not None else 1.5)
            self.dt_ac_cb.setChecked(mc.delta_T_ac is not None)
            self.dt_ac_spin.setValue(mc.delta_T_ac if mc.delta_T_ac is not None else 1.5)

            self.tool_combo.setCurrentIndex(
                max(0, self.tool_combo.findData(ui.measurement_tool))
            )
            self.solver_preset_combo.setCurrentIndex(
                max(0, self.solver_preset_combo.findData(ui.measurement_solver_preset))
            )
            self.adv_toggle_btn.setChecked(ui.measurement_adv_expanded)
            self._toggle_advanced_panel(ui.measurement_adv_expanded)

            self.rtol_edit.setValue(mc.solver_config.rtol)
            self.atol_edit.setValue(mc.solver_config.atol)
            self.max_iters_spin.setValue(mc.solver_config.max_newton_iters)
            self.use_cont_cb.setChecked(mc.solver_config.use_continuation)
            self.use_screening_cb.setChecked(mc.use_screening)
            self.scr_tau_spin.setValue(mc.screening_config.tau_ratio)
            unlim = mc.screening_config.max_dense_nodes is None
            self.scr_override_cb.setChecked(unlim)
            self.scr_max_nodes_spin.setEnabled(not unlim)
            if not unlim:
                self.scr_max_nodes_spin.setValue(int(mc.screening_config.max_dense_nodes))

            probes = [mc.probe_pos, mc.probe_neg, *mc.aux_probes.values()]
            self.probe_table.setRowCount(len(probes))
            for r, pr in enumerate(probes):
                name_item = QTableWidgetItem(pr.name)
                name_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.probe_table.setItem(r, 0, name_item)
                self.probe_table.setItem(r, 1, QTableWidgetItem(pr.kind))
                if pr.kind == "point":
                    vals = [f"{pr.x * 1e6:.3f}", f"{pr.y * 1e6:.3f}", "—", "—"]
                else:
                    vals = [
                        f"{pr.x1 * 1e6:.3f}",
                        f"{pr.y1 * 1e6:.3f}",
                        f"{pr.x2 * 1e6:.3f}",
                        f"{pr.y2 * 1e6:.3f}",
                    ]
                for c, txt in enumerate(vals, start=2):
                    self.probe_table.setItem(r, c, QTableWidgetItem(txt))

            self._sync_enable_states()
            sizes = ui.splitter_sizes.get("measurement")
            if sizes and len(sizes) == 2 and sum(sizes) > 0:
                self.splitter.setSizes(sizes)
        finally:
            self._updating_ui = False

        self._apply_canvas_tool_mode()
        self._update_status_and_canvas()

    def on_units_changed(self) -> None:
        self.canvas.set_coord_unit_label(self.ctx.state.units.length_unit)
        self._redraw_canvas()

    def _update_status_and_canvas(self) -> None:
        mc = self.ctx.state.measurement
        try:
            x_n, y_n, mask, _, active_cfgs, base_geom = compute_sample_grid(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            self._boundary_segments = detect_outer_boundary_segments(mask, x_n, y_n)
            if base_geom is not None and mc.source_terminal.mode == "auto_left_right":
                src = base_geom.source_nodes
            else:
                src = resolve_terminal_nodes(
                    mc.source_terminal,
                    mask,
                    x_n,
                    y_n,
                    is_source=True,
                    boundary_segments=self._boundary_segments,
                )
            if base_geom is not None and mc.drain_terminal.mode == "auto_left_right":
                drn = base_geom.drain_nodes
            else:
                drn = resolve_terminal_nodes(
                    mc.drain_terminal,
                    mask,
                    x_n,
                    y_n,
                    is_source=False,
                    boundary_segments=self._boundary_segments,
                )
            n_src = int(np.count_nonzero(src))
            n_drn = int(np.count_nonzero(drn))
            self.term_status_label.setText(f"I+: {n_src} nodes | I-: {n_drn} nodes")
        except Exception as exc:
            self._boundary_segments = []
            self.term_status_label.setText(f"Terminals error: {exc}")

        try:
            geom, const, _ = build_geometry_and_constitutive(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            self.probe_status_label.setText("Geometry, terminals & probes valid.")
            self.probe_status_label.setStyleSheet("color: #1f7a1f; font-weight: 600;")
            issues = check_screening_compatibility(geom, const, mc)
            if not issues:
                self.screening_compat_label.setText("ScreeningSolver compatible.")
                self.screening_compat_label.setStyleSheet("color: #1f7a1f;")
            else:
                self.screening_compat_label.setText("Incompatible: " + " | ".join(issues))
                self.screening_compat_label.setStyleSheet("color: #b7791f;")
        except Exception as exc:
            self.probe_status_label.setText(f"Invalid geometry/probes: {exc}")
            self.probe_status_label.setStyleSheet("color: #a94442; font-weight: 600;")
            self.screening_compat_label.setText("Fix geometry/probes first to evaluate screening.")
            self.screening_compat_label.setStyleSheet("color: #a94442;")

        self._redraw_canvas()

    def _redraw_canvas(self) -> None:
        self.canvas.clear()
        ax = self.canvas.figure.add_subplot(111)
        u = self.ctx.state.units.length_unit
        scale, ulabel = unit_scale_and_label(u)
        mc = self.ctx.state.measurement

        try:
            x_n, y_n, mask, lid, _, base_geom = compute_sample_grid(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            disp = np.where(mask, lid.astype(float), np.nan)
            ax.pcolormesh(
                x_n * scale,
                y_n * scale,
                np.ma.masked_invalid(disp),
                shading="flat",
                cmap="Blues",
                alpha=0.55,
                vmin=-0.5,
                vmax=max(1.5, float(np.max(lid)) + 1.0),
            )

            # Plot selectable outer boundary segments
            for seg in self._boundary_segments:
                ax.plot(
                    [seg.x1 * scale, seg.x2 * scale],
                    [seg.y1 * scale, seg.y2 * scale],
                    color="#4a5568",
                    lw=1.2,
                    alpha=0.65,
                )

            if base_geom is not None and mc.source_terminal.mode == "auto_left_right":
                src = base_geom.source_nodes
            else:
                src = resolve_terminal_nodes(
                    mc.source_terminal,
                    mask,
                    x_n,
                    y_n,
                    is_source=True,
                    boundary_segments=self._boundary_segments,
                )
            if base_geom is not None and mc.drain_terminal.mode == "auto_left_right":
                drn = base_geom.drain_nodes
            else:
                drn = resolve_terminal_nodes(
                    mc.drain_terminal,
                    mask,
                    x_n,
                    y_n,
                    is_source=False,
                    boundary_segments=self._boundary_segments,
                )

            sy, sx = np.nonzero(src)
            dy_i, dx_i = np.nonzero(drn)
            if sy.size:
                ax.plot(x_n[sx] * scale, y_n[sy] * scale, "s", ms=5, color="tab:red", label="I+ (source)")
            if dy_i.size:
                ax.plot(x_n[dx_i] * scale, y_n[dy_i] * scale, "s", ms=5, color="tab:green", label="I- (drain)")

            # Plot probes
            for pr, color in (
                (mc.probe_pos, "tab:orange"),
                (mc.probe_neg, "tab:purple"),
                *((p, "tab:brown") for p in mc.aux_probes.values()),
            ):
                if pr.kind == "point":
                    ax.plot(pr.x * scale, pr.y * scale, "o", ms=7, color=color, label=pr.name)
                else:
                    ax.plot(
                        [pr.x1 * scale, pr.x2 * scale],
                        [pr.y1 * scale, pr.y2 * scale],
                        lw=3.0,
                        color=color,
                        label=pr.name,
                    )

            ax.set_aspect("equal")
            ax.set_xlabel(f"x [{ulabel}]")
            ax.set_ylabel(f"y [{ulabel}]")
            ax.set_title("Terminals, Boundary Segments & Voltage Probes")
            ax.legend(loc="best", fontsize=8)
        except Exception as exc:
            ax.text(0.5, 0.5, str(exc), ha="center", va="center", transform=ax.transAxes)

        self.canvas.draw_idle()
