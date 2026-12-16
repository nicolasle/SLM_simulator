"""Tab 2: Multi-Layer Material Assignment, Constitutive Laws, and Defects."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...constitutive import (
    LinearBolometricModel,
    PowerLawTwoFluidModel,
    SmoothTwoFluidModel,
)
from ...materials import MATERIALS, list_materials
from ..builder import build_geometry_and_constitutive, compute_sample_grid
from ..state import DefectSpec, LayerMaterialConfig
from ..widgets import MplCanvas, ScientificDoubleSpinBox, unit_scale_and_label
from .base import AppContext, BaseTab


class MaterialsTab(BaseTab):
    """Tab 2: Per-layer material presets, custom editing, constitutive laws, and defects."""

    tab_key = "materials"

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._updating_ui = False
        self._active_layer_keys: list[tuple[int, int]] = [(0, 0)]
        self._selected_row = 0

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter = self.splitter
        root = QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.addWidget(splitter)

        # Left scrollable controls
        left_scroll = QScrollArea(splitter)
        left_scroll.setWidgetResizable(True)
        left_panel = QWidget(left_scroll)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(8)
        left_scroll.setWidget(left_panel)

        # 1) Layer-to-Material assignment table
        assign_group = QGroupBox("Active Layers -> Material Assignment", left_panel)
        assign_layout = QVBoxLayout(assign_group)
        self.layer_mat_table = QTableWidget(0, 4, assign_group)
        self.layer_mat_table.setHorizontalHeaderLabels(["Layer:DT", "Layer Name", "Preset", "Status"])
        self.layer_mat_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.layer_mat_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.layer_mat_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.layer_mat_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.layer_mat_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.layer_mat_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.layer_mat_table.currentCellChanged.connect(self._on_layer_row_selected)
        self.layer_mat_table.setMinimumHeight(110)
        assign_layout.addWidget(self.layer_mat_table)
        left_layout.addWidget(assign_group)

        # 2) Per-layer parameter editor
        editor_group = QGroupBox("Selected Layer Parameters", left_panel)
        editor_layout = QVBoxLayout(editor_group)

        badge_row = QHBoxLayout()
        self.status_badge = QLabel("Preset: NbN", editor_group)
        self.status_badge.setStyleSheet("font-weight: 700; color: #2b6cb0;")
        self.reset_preset_btn = QPushButton("Reset to Preset", editor_group)
        self.save_preset_btn = QPushButton("Save Custom Preset", editor_group)
        self.reset_preset_btn.clicked.connect(self._reset_to_preset)
        self.save_preset_btn.clicked.connect(self._save_custom_preset)
        badge_row.addWidget(self.status_badge, 1)
        badge_row.addWidget(self.reset_preset_btn)
        badge_row.addWidget(self.save_preset_btn)
        editor_layout.addLayout(badge_row)

        form = QFormLayout()
        self.tc_spin = QDoubleSpinBox(editor_group)
        self.tc_spin.setRange(0.01, 500.0)
        self.tc_spin.setDecimals(4)
        self.tc_spin.setSuffix(" K")

        self.rho_n_edit = ScientificDoubleSpinBox(1.0e-6, min_value=1e-12, max_value=1e3)
        self.jc0_edit = ScientificDoubleSpinBox(1.0e10, min_value=0.0, max_value=1e15)

        self.thickness_spin = QDoubleSpinBox(editor_group)
        self.thickness_spin.setRange(0.1, 100000.0)
        self.thickness_spin.setDecimals(2)
        self.thickness_spin.setSuffix(" nm")

        self.lambda0_cb = QCheckBox("Set lambda0 [nm]:", editor_group)
        self.lambda0_spin = QDoubleSpinBox(editor_group)
        self.lambda0_spin.setRange(0.1, 100000.0)
        self.lambda0_spin.setDecimals(2)
        self.lambda0_spin.setSuffix(" nm")
        lam_row = QHBoxLayout()
        lam_row.addWidget(self.lambda0_cb)
        lam_row.addWidget(self.lambda0_spin, 1)

        self.xi0_cb = QCheckBox("Set xi0 [nm]:", editor_group)
        self.xi0_spin = QDoubleSpinBox(editor_group)
        self.xi0_spin.setRange(0.1, 100000.0)
        self.xi0_spin.setDecimals(2)
        self.xi0_spin.setSuffix(" nm")
        xi_row = QHBoxLayout()
        xi_row.addWidget(self.xi0_cb)
        xi_row.addWidget(self.xi0_spin, 1)

        self.jc_scaling_combo = QComboBox(editor_group)
        for k, lbl in (("gl", "Ginzburg-Landau (1 - T/Tc)^p"), ("bardeen", "Bardeen (1 - (T/Tc)^2)^1.5"), ("linear", "Linear (1 - T/Tc)")):
            self.jc_scaling_combo.addItem(lbl, k)

        self.jc_exp_spin = QDoubleSpinBox(editor_group)
        self.jc_exp_spin.setRange(0.1, 10.0)
        self.jc_exp_spin.setDecimals(3)

        self.const_kind_combo = QComboBox(editor_group)
        self.const_kind_combo.addItem("SmoothTwoFluidModel", "smooth_two_fluid")
        self.const_kind_combo.addItem("PowerLawTwoFluidModel", "power_law")
        self.const_kind_combo.addItem("LinearBolometricModel", "linear_bolometric")

        self.e0_mode_combo = QComboBox(editor_group)
        self.e0_mode_combo.addItem("Auto (e0_ratio * E_char)", "auto")
        self.e0_mode_combo.addItem("Explicit E0 [V/m]", "explicit")
        self.e0_val_edit = ScientificDoubleSpinBox(10.0, min_value=1e-12, max_value=1e12)
        self.e0_ratio_edit = ScientificDoubleSpinBox(1e-3, min_value=1e-10, max_value=1.0)
        e0_row = QHBoxLayout()
        e0_row.addWidget(self.e0_mode_combo)
        e0_row.addWidget(self.e0_val_edit, 1)

        self.pl_n_spin = QDoubleSpinBox(editor_group)
        self.pl_n_spin.setRange(1.0, 200.0)
        self.pl_n_spin.setDecimals(2)
        self.pl_ec_edit = ScientificDoubleSpinBox(1e-4, min_value=1e-12, max_value=1e9)

        self.lb_tw_spin = QDoubleSpinBox(editor_group)
        self.lb_tw_spin.setRange(0.001, 50.0)
        self.lb_tw_spin.setDecimals(4)
        self.lb_tw_spin.setSuffix(" K")
        self.lb_floor_edit = ScientificDoubleSpinBox(1e-6, min_value=1e-12, max_value=0.999)

        self.rsq_label = QLabel("—", editor_group)
        self.echar_label = QLabel("—", editor_group)

        form.addRow("Tc [K]:", self.tc_spin)
        form.addRow("rho_n [Ohm*m]:", self.rho_n_edit)
        form.addRow("Jc0 [A/m^2]:", self.jc0_edit)
        form.addRow("Thickness d:", self.thickness_spin)
        form.addRow(lam_row)
        form.addRow(xi_row)
        form.addRow("Jc(T) scaling:", self.jc_scaling_combo)
        form.addRow("Jc exponent:", self.jc_exp_spin)
        form.addRow("Constitutive model:", self.const_kind_combo)
        form.addRow("E0 mode / val:", e0_row)
        form.addRow("E0 ratio (auto):", self.e0_ratio_edit)
        form.addRow("PowerLaw n:", self.pl_n_spin)
        form.addRow("PowerLaw Ec [V/m]:", self.pl_ec_edit)
        form.addRow("Bolometric dT [K]:", self.lb_tw_spin)
        form.addRow("Bolometric floor:", self.lb_floor_edit)
        form.addRow("Sheet R_sq:", self.rsq_label)
        form.addRow("Char. field E_c:", self.echar_label)
        editor_layout.addLayout(form)
        left_layout.addWidget(editor_group)

        # Wire editor changes
        for w in (self.tc_spin, self.thickness_spin, self.lambda0_spin, self.xi0_spin, self.jc_exp_spin, self.pl_n_spin, self.lb_tw_spin):
            w.valueChanged.connect(self._on_editor_changed)
        for w in (self.rho_n_edit, self.jc0_edit, self.e0_val_edit, self.e0_ratio_edit, self.pl_ec_edit, self.lb_floor_edit):
            w.valueChanged.connect(self._on_editor_changed)
        self.lambda0_cb.toggled.connect(self._on_editor_changed)
        self.xi0_cb.toggled.connect(self._on_editor_changed)
        self.jc_scaling_combo.currentIndexChanged.connect(self._on_editor_changed)
        self.const_kind_combo.currentIndexChanged.connect(self._on_editor_changed)
        self.e0_mode_combo.currentIndexChanged.connect(self._on_editor_changed)

        # 3) Localized Defects table
        def_group = QGroupBox("Localized Defects (on Selected Layer)", left_panel)
        def_layout = QVBoxLayout(def_group)
        self.defect_table = QTableWidget(0, 6, def_group)
        self.defect_table.setHorizontalHeaderLabels(["x [um]", "y [um]", "r [um]", "Jc0*", "Tc*", "Shape"])
        self.defect_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.defect_table.itemChanged.connect(self._on_defect_item_changed)
        self.defect_table.setMinimumHeight(90)
        def_layout.addWidget(self.defect_table)

        def_btns = QHBoxLayout()
        self.add_circ_defect_btn = QPushButton("+ Circular Defect", def_group)
        self.add_sq_defect_btn = QPushButton("+ Square Defect", def_group)
        self.del_defect_btn = QPushButton("- Remove", def_group)
        self.add_circ_defect_btn.clicked.connect(lambda: self._add_defect("circular"))
        self.add_sq_defect_btn.clicked.connect(lambda: self._add_defect("square"))
        self.del_defect_btn.clicked.connect(self._remove_defect)
        def_btns.addWidget(self.add_circ_defect_btn)
        def_btns.addWidget(self.add_sq_defect_btn)
        def_btns.addWidget(self.del_defect_btn)
        def_layout.addLayout(def_btns)
        left_layout.addWidget(def_group)

        left_layout.addStretch(1)

        # Right spatial preview + Jc(T) comparison
        right_panel = QWidget(splitter)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Spatial Map Preview:", right_panel))
        self.map_combo = QComboBox(right_panel)
        for key, lbl in (
            ("layer_id", "Layer ID (material_id_map)"),
            ("Tc_map", "Tc_map [K]"),
            ("Jc0_map", "Jc0_map [A/m^2]"),
            ("rho_n_map", "rho_n_map [Ohm*m]"),
            ("thickness_map", "thickness_map [nm]"),
            ("lambda0_map", "lambda0_map [nm]"),
            ("e0_map", "e0_map [V/m]"),
        ):
            self.map_combo.addItem(lbl, key)
        self.map_combo.currentIndexChanged.connect(self._on_map_combo_changed)
        top_bar.addWidget(self.map_combo, 1)
        right_layout.addLayout(top_bar)

        self.canvas = MplCanvas(right_panel, figsize=(6.5, 6.2))
        right_layout.addWidget(self.canvas, 1)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([460, 770])
        splitter.splitterMoved.connect(self._on_splitter_moved)

        self.refresh_from_state()

    def _current_layer_cfg(self) -> LayerMaterialConfig:
        if not self._active_layer_keys:
            return self.ctx.state.get_or_create_layer_material((0, 0))
        idx = min(max(self._selected_row, 0), len(self._active_layer_keys) - 1)
        return self.ctx.state.get_or_create_layer_material(self._active_layer_keys[idx])

    def _preset_choices(self) -> list[tuple[str, str]]:
        choices: list[tuple[str, str]] = []
        for k in list_materials():
            choices.append((k, MATERIALS[k].name))
        for ck, cd in sorted(self.ctx.state.custom_presets.items()):
            choices.append((ck, str(cd.get("display_name", ck))))
        return choices

    def _on_map_combo_changed(self) -> None:
        if not self._updating_ui:
            self.ctx.state.ui.materials_map_key = str(self.map_combo.currentData())
            self.ctx.notify_ui_change()
        self._redraw_canvas()

    def _on_splitter_moved(self) -> None:
        if not self._updating_ui:
            self.ctx.state.ui.splitter_sizes["materials"] = list(self.splitter.sizes())
            self.ctx.notify_ui_change()

    def flush_to_state(self) -> None:
        for w in (
            self.tc_spin,
            self.thickness_spin,
            self.lambda0_spin,
            self.xi0_spin,
            self.jc_exp_spin,
            self.pl_n_spin,
            self.lb_tw_spin,
        ):
            if w.lineEdit() is not None and w.lineEdit().isModified():
                w.interpretText()
        for w in (
            self.rho_n_edit,
            self.jc0_edit,
            self.e0_val_edit,
            self.e0_ratio_edit,
            self.pl_ec_edit,
            self.lb_floor_edit,
        ):
            w.commit_if_modified()

        ui = self.ctx.state.ui
        ui.materials_selected_row = int(self._selected_row)
        ui.materials_map_key = str(self.map_combo.currentData())
        ui.splitter_sizes["materials"] = list(self.splitter.sizes())

    def refresh_from_state(self) -> None:
        self._updating_ui = True
        try:
            sc = self.ctx.state.sample
            ui = self.ctx.state.ui
            if sc.source == "gds":
                enabled = sc.enabled_layer_keys()
                self._active_layer_keys = enabled if enabled else [(0, 0)]
                name_lookup = {ls.key: (ls.name or ls.key_str) for ls in sc.layers}
            else:
                self._active_layer_keys = [(0, 0)]
                name_lookup = {(0, 0): "Bridge"}

            self._selected_row = int(ui.materials_selected_row)
            if self._selected_row < 0 or self._selected_row >= len(self._active_layer_keys):
                self._selected_row = 0

            choices = self._preset_choices()
            self.layer_mat_table.setRowCount(len(self._active_layer_keys))
            for r, lkey in enumerate(self._active_layer_keys):
                lcfg = self.ctx.state.get_or_create_layer_material(lkey)
                lcfg.refresh_custom_flag(self.ctx.state.custom_presets)

                it_key = QTableWidgetItem(f"{lkey[0]}:{lkey[1]}")
                it_key.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.layer_mat_table.setItem(r, 0, it_key)

                it_name = QTableWidgetItem(name_lookup.get(lkey, f"{lkey[0]}:{lkey[1]}"))
                it_name.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.layer_mat_table.setItem(r, 1, it_name)

                combo = QComboBox(self.layer_mat_table)
                for pkey, plabel in choices:
                    combo.addItem(plabel, pkey)
                idx_p = combo.findData(lcfg.preset_key)
                if idx_p >= 0:
                    combo.setCurrentIndex(idx_p)
                combo.currentIndexChanged.connect(
                    lambda _idx, row=r, cb=combo: self._on_preset_combo_changed(row, cb)
                )
                self.layer_mat_table.setCellWidget(r, 2, combo)

                it_st = QTableWidgetItem(lcfg.display_name)
                it_st.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.layer_mat_table.setItem(r, 3, it_st)

            self.layer_mat_table.selectRow(self._selected_row)
            self._populate_editor(self._current_layer_cfg())

            idx_map = self.map_combo.findData(ui.materials_map_key)
            if idx_map >= 0:
                self.map_combo.setCurrentIndex(idx_map)
            sizes = ui.splitter_sizes.get("materials")
            if sizes and len(sizes) == 2 and sum(sizes) > 0:
                self.splitter.setSizes(sizes)
        finally:
            self._updating_ui = False

        self._redraw_canvas()

    def _populate_editor(self, lcfg: LayerMaterialConfig) -> None:
        lcfg.refresh_custom_flag(self.ctx.state.custom_presets)
        if lcfg.is_custom:
            self.status_badge.setText(lcfg.display_name)
            self.status_badge.setStyleSheet("font-weight: 700; color: #b7791f;")
        else:
            self.status_badge.setText(f"Preset: {lcfg.display_name}")
            self.status_badge.setStyleSheet("font-weight: 700; color: #1f7a1f;")

        self.tc_spin.setValue(lcfg.Tc)
        self.rho_n_edit.setValue(lcfg.rho_n)
        self.jc0_edit.setValue(lcfg.Jc0)
        self.thickness_spin.setValue(lcfg.thickness * 1e9)

        has_lam = lcfg.lambda0 is not None
        self.lambda0_cb.setChecked(has_lam)
        self.lambda0_spin.setEnabled(has_lam)
        if lcfg.lambda0 is not None:
            self.lambda0_spin.setValue(lcfg.lambda0 * 1e9)

        has_xi = lcfg.xi0 is not None
        self.xi0_cb.setChecked(has_xi)
        self.xi0_spin.setEnabled(has_xi)
        if lcfg.xi0 is not None:
            self.xi0_spin.setValue(lcfg.xi0 * 1e9)

        self.jc_scaling_combo.setCurrentIndex(max(0, self.jc_scaling_combo.findData(lcfg.jc_scaling)))
        self.jc_exp_spin.setValue(lcfg.jc_exponent)
        self.jc_exp_spin.setEnabled(lcfg.jc_scaling == "gl")

        self.const_kind_combo.setCurrentIndex(
            max(0, self.const_kind_combo.findData(lcfg.constitutive_kind))
        )
        self.e0_mode_combo.setCurrentIndex(max(0, self.e0_mode_combo.findData(lcfg.e0_mode)))
        eff_e0 = lcfg.effective_e0_value()
        self.e0_val_edit.setValue(lcfg.e0 if lcfg.e0 is not None else (eff_e0 if eff_e0 else 10.0))
        self.e0_ratio_edit.setValue(lcfg.e0_ratio)

        is_pl = lcfg.constitutive_kind == "power_law"
        is_lb = lcfg.constitutive_kind == "linear_bolometric"
        self.e0_mode_combo.setEnabled(not is_lb)
        self.e0_val_edit.setEnabled((not is_lb) and lcfg.e0_mode == "explicit")
        self.e0_ratio_edit.setEnabled((not is_lb) and lcfg.e0_mode == "auto")
        self.pl_n_spin.setEnabled(is_pl)
        self.pl_ec_edit.setEnabled(is_pl)
        self.lb_tw_spin.setEnabled(is_lb)
        self.lb_floor_edit.setEnabled(is_lb)

        self.pl_n_spin.setValue(lcfg.n)
        self.pl_ec_edit.setValue(lcfg.ec)
        self.lb_tw_spin.setValue(lcfg.transition_width)
        self.lb_floor_edit.setValue(lcfg.floor_ratio)

        self.rsq_label.setText(f"{lcfg.sheet_resistance:.3f} Ohm/sq")
        self.echar_label.setText(f"{lcfg.characteristic_field:.3e} V/m")

        # Defects table
        self.defect_table.setRowCount(len(lcfg.defects))
        for row, df in enumerate(lcfg.defects):
            vals = [
                f"{df.x_center * 1e6:.3f}",
                f"{df.y_center * 1e6:.3f}",
                f"{df.radius * 1e6:.3f}",
                f"{df.Jc0_factor:.3f}",
                f"{df.Tc_factor:.3f}",
                df.shape,
            ]
            for col, txt in enumerate(vals):
                self.defect_table.setItem(row, col, QTableWidgetItem(txt))

    def _on_layer_row_selected(self, row: int, _col: int, _pr: int, _pc: int) -> None:
        if self._updating_ui or row < 0 or row >= len(self._active_layer_keys):
            return
        self._selected_row = row
        self.ctx.state.ui.materials_selected_row = row
        self.ctx.notify_ui_change()
        self._updating_ui = True
        try:
            self._populate_editor(self._current_layer_cfg())
        finally:
            self._updating_ui = False

    def _on_preset_combo_changed(self, row: int, combo: QComboBox) -> None:
        if self._updating_ui or not (0 <= row < len(self._active_layer_keys)):
            return
        lkey = self._active_layer_keys[row]
        pkey = str(combo.currentData())
        new_cfg = LayerMaterialConfig.from_preset(
            pkey, layer_key=lkey, custom_presets=self.ctx.state.custom_presets
        )
        # Preserve defects attached to this layer
        old_cfg = self.ctx.state.get_or_create_layer_material(lkey)
        new_cfg.defects = list(old_cfg.defects)
        self.ctx.state.layer_materials[f"{lkey[0]}:{lkey[1]}"] = new_cfg
        self._selected_row = row
        self.ctx.state.ui.materials_selected_row = row
        self.refresh_from_state()
        self.ctx.notify_change("materials")

    def _on_editor_changed(self) -> None:
        if self._updating_ui:
            return
        lcfg = self._current_layer_cfg()
        lcfg.Tc = float(self.tc_spin.value())
        lcfg.rho_n = float(self.rho_n_edit.value())
        lcfg.Jc0 = float(self.jc0_edit.value())
        lcfg.thickness = float(self.thickness_spin.value()) * 1e-9
        lcfg.lambda0 = float(self.lambda0_spin.value()) * 1e-9 if self.lambda0_cb.isChecked() else None
        lcfg.xi0 = float(self.xi0_spin.value()) * 1e-9 if self.xi0_cb.isChecked() else None
        lcfg.jc_scaling = str(self.jc_scaling_combo.currentData())  # type: ignore[assignment]
        lcfg.jc_exponent = float(self.jc_exp_spin.value())
        lcfg.constitutive_kind = str(self.const_kind_combo.currentData())  # type: ignore[assignment]
        lcfg.e0_mode = str(self.e0_mode_combo.currentData())  # type: ignore[assignment]
        lcfg.e0 = float(self.e0_val_edit.value()) if lcfg.e0_mode == "explicit" else None
        lcfg.e0_ratio = float(self.e0_ratio_edit.value())
        lcfg.n = float(self.pl_n_spin.value())
        lcfg.ec = float(self.pl_ec_edit.value())
        lcfg.transition_width = float(self.lb_tw_spin.value())
        lcfg.floor_ratio = float(self.lb_floor_edit.value())
        lcfg.refresh_custom_flag(self.ctx.state.custom_presets)

        self._updating_ui = True
        try:
            self._populate_editor(lcfg)
            if 0 <= self._selected_row < self.layer_mat_table.rowCount():
                st_item = self.layer_mat_table.item(self._selected_row, 3)
                if st_item is not None:
                    st_item.setText(lcfg.display_name)
        finally:
            self._updating_ui = False

        self._redraw_canvas()
        self.ctx.notify_change("materials")

    def _reset_to_preset(self) -> None:
        lcfg = self._current_layer_cfg()
        fresh = LayerMaterialConfig.from_preset(
            lcfg.preset_key, layer_key=lcfg.layer_key, custom_presets=self.ctx.state.custom_presets
        )
        fresh.defects = list(lcfg.defects)
        self.ctx.state.layer_materials[f"{lcfg.layer_key[0]}:{lcfg.layer_key[1]}"] = fresh
        self.refresh_from_state()
        self.ctx.notify_change("materials")

    def _save_custom_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save Custom Preset", "Preset name:")
        if not ok or not name.strip():
            return
        key = f"custom_{name.strip().lower().replace(' ', '_')}"
        lcfg = self._current_layer_cfg()
        d = lcfg.to_dict()
        d["preset_key"] = key
        d["display_name"] = name.strip()
        d["is_custom"] = False
        self.ctx.state.custom_presets[key] = d
        lcfg.preset_key = key
        lcfg.refresh_custom_flag(self.ctx.state.custom_presets)
        self.refresh_from_state()
        self.ctx.notify_change("materials")

    def _add_defect(self, shape: str) -> None:
        lcfg = self._current_layer_cfg()
        lcfg.defects.append(DefectSpec(shape=shape))  # type: ignore[arg-type]
        self._updating_ui = True
        try:
            self._populate_editor(lcfg)
        finally:
            self._updating_ui = False
        self._redraw_canvas()
        self.ctx.notify_change("materials")

    def _remove_defect(self) -> None:
        row = self.defect_table.currentRow()
        lcfg = self._current_layer_cfg()
        if 0 <= row < len(lcfg.defects):
            lcfg.defects.pop(row)
            self._updating_ui = True
            try:
                self._populate_editor(lcfg)
            finally:
                self._updating_ui = False
            self._redraw_canvas()
            self.ctx.notify_change("materials")

    def _on_defect_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_ui:
            return
        row = item.row()
        lcfg = self._current_layer_cfg()
        if not (0 <= row < len(lcfg.defects)):
            return
        df = lcfg.defects[row]
        txt = item.text().strip()
        try:
            if item.column() == 0:
                df.x_center = float(txt) * 1e-6
            elif item.column() == 1:
                df.y_center = float(txt) * 1e-6
            elif item.column() == 2:
                df.radius = max(1e-9, float(txt) * 1e-6)
            elif item.column() == 3:
                df.Jc0_factor = max(0.0, float(txt))
            elif item.column() == 4:
                df.Tc_factor = max(1e-3, float(txt))
            elif item.column() == 5 and txt in ("circular", "square"):
                df.shape = txt  # type: ignore[assignment]
        except ValueError:
            pass
        self._redraw_canvas()
        self.ctx.notify_change("materials")

    def on_units_changed(self) -> None:
        self._redraw_canvas()

    def _redraw_canvas(self) -> None:
        self.canvas.clear()
        gs = self.canvas.figure.add_gridspec(2, 1, height_ratios=[1.35, 1.0])
        ax_map = self.canvas.figure.add_subplot(gs[0, 0])
        ax_jc = self.canvas.figure.add_subplot(gs[1, 0])

        u = self.ctx.state.units.length_unit
        scale, ulabel = unit_scale_and_label(u)
        self.canvas.set_coord_unit_label(u)

        # Top subplot: spatial parameter map
        map_key = str(self.map_combo.currentData())
        try:
            geom, _, lid = build_geometry_and_constitutive(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            if map_key == "layer_id":
                arr = np.where(geom.mask, lid.astype(float), np.nan)
                title = "Active Layer ID"
            elif map_key == "Tc_map" and geom.Tc_map is not None:
                arr = geom.Tc_map
                title = "Critical Temperature Tc [K]"
            elif map_key == "Jc0_map" and geom.Jc0_map is not None:
                arr = geom.Jc0_map
                title = "Jc0 [A/m^2]"
            elif map_key == "rho_n_map" and geom.rho_n_map is not None:
                arr = geom.rho_n_map
                title = "Normal Resistivity rho_n [Ohm*m]"
            elif map_key == "thickness_map" and geom.thickness_map is not None:
                arr = geom.thickness_map * 1e9
                title = "Film Thickness [nm]"
            elif map_key == "lambda0_map":
                if geom.lambda0_map is not None:
                    arr = np.where(np.isfinite(geom.lambda0_map), geom.lambda0_map * 1e9, np.nan)
                    title = "London Penetration Depth lambda0 [nm]"
                else:
                    arr = np.where(geom.mask, np.nan, np.nan)
                    title = "lambda0_map (unset on some SC layers)"
            elif map_key == "e0_map" and geom.e0_map is not None:
                arr = geom.e0_map
                title = "Regularization Field E0 [V/m]"
            else:
                arr = np.where(geom.mask, lid.astype(float), np.nan)
                title = map_key

            cmap = "tab10" if map_key == "layer_id" else "viridis"
            mesh = ax_map.pcolormesh(
                geom.x_nodes * scale,
                geom.y_nodes * scale,
                np.ma.masked_invalid(arr),
                shading="flat",
                cmap=cmap,
            )
            self.canvas.figure.colorbar(mesh, ax=ax_map)
            ax_map.set_aspect("equal")
            ax_map.set_title(title)
            ax_map.set_xlabel(f"x [{ulabel}]")
            ax_map.set_ylabel(f"y [{ulabel}]")
        except Exception as exc:
            ax_map.text(0.5, 0.5, f"Preview unavailable:\n{exc}", ha="center", va="center", transform=ax_map.transAxes)

        # Bottom subplot: Jc(T) comparison across active layers
        max_tc = max(
            (self.ctx.state.get_or_create_layer_material(k).Tc for k in self._active_layer_keys),
            default=10.0,
        )
        T_vec = np.linspace(max(0.05, 0.02 * max_tc), 1.15 * max_tc, 160)
        for lkey in self._active_layer_keys:
            lcfg = self.ctx.state.get_or_create_layer_material(lkey)
            mat = lcfg.to_material_parameters()
            if lcfg.constitutive_kind == "linear_bolometric":
                model = LinearBolometricModel(mat, transition_width=lcfg.transition_width, floor_ratio=lcfg.floor_ratio)
            elif lcfg.constitutive_kind == "power_law":
                model = PowerLawTwoFluidModel(mat, n=lcfg.n, ec=lcfg.ec)
            else:
                model = SmoothTwoFluidModel(mat)
            jc_vals = model.critical_current_density(T_vec)
            ax_jc.plot(
                T_vec,
                jc_vals * 1e-10,
                lw=1.8,
                label=f"{lkey[0]}:{lkey[1]} {lcfg.display_name}",
            )
        ax_jc.set_xlabel("Temperature T [K]")
        ax_jc.set_ylabel(r"$J_c(T)$ [$10^{10}$ A/m$^2$]")
        ax_jc.set_title("Critical Current Density $J_c(T)$ Comparison")
        ax_jc.grid(True, alpha=0.3)
        ax_jc.legend(loc="best", fontsize=8)

        self.canvas.draw_idle()
