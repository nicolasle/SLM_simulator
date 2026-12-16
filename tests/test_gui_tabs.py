from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
import pytest

from slm_sim import (
    GaussianLaser,
    LorentzianLaser,
    MultiMaterialConstitutiveModel,
    UniformTemperature,
)
from slm_sim.gui.builder import (
    build_geometry_and_constitutive,
    build_simulator,
    build_thermal_model,
)
from slm_sim.gui.gds_io import GDSBoundary, GDSCell, write_gds
from slm_sim.gui.main_window import MainWindow


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_sample_gds(path: Path) -> Path:
    top = GDSCell(
        name="BRIDGE",
        boundaries=[
            GDSBoundary(
                layer=1,
                datatype=0,
                points_db=np.array(
                    [[-4000, -1000], [4000, -1000], [4000, 1000], [-4000, 1000]],
                    dtype=np.float64,
                ),
            ),
            GDSBoundary(
                layer=2,
                datatype=0,
                points_db=np.array(
                    [[-6000, -2000], [-4000, -2000], [-4000, 2000], [-6000, 2000]],
                    dtype=np.float64,
                ),
            ),
            GDSBoundary(
                layer=2,
                datatype=0,
                points_db=np.array(
                    [[4000, -2000], [6000, -2000], [6000, 2000], [4000, 2000]],
                    dtype=np.float64,
                ),
            ),
        ],
    )
    return write_gds(path, {"BRIDGE": top})


def test_tab1_gds_import_layer_toggle_roi_and_discretization(tmp_path: Path) -> None:
    _qapp()
    win = MainWindow()
    gds_file = _make_sample_gds(tmp_path / "two_layer.gds")

    win.sample_tab.load_gds(gds_file)
    assert win.ctx.state.sample.source == "gds"
    assert win.sample_tab.layer_table.rowCount() == 2

    geom0, _, _ = build_geometry_and_constitutive(win.ctx.state, win.ctx.polygons_by_layer)
    cells_both = geom0.active_cell_count

    # Move layer 2 up above layer 1 in Z-order
    win.sample_tab.layer_table.selectRow(1)
    win.sample_tab._move_layer(-1)
    assert win.ctx.state.sample.layers[0].layer == 2

    # Uncheck layer 2 (now at row 0) -> only layer 1 remains active
    win.sample_tab.layer_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    assert win.ctx.state.sample.layers[0].enabled is False
    geom1, _, _ = build_geometry_and_constitutive(win.ctx.state, win.ctx.polygons_by_layer)
    assert geom1.active_cell_count < cells_both

    # Re-enable layer 2, resize dx/dy and ROI
    win.sample_tab.layer_table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    win.sample_tab.dx_spin.setValue(0.5)  # 0.5 um (aspect locked -> dy = 0.5 um)
    win.sample_tab.dx_spin.siValueChanged.emit(0.5e-6)
    geom2, _, _ = build_geometry_and_constitutive(win.ctx.state, win.ctx.polygons_by_layer)
    assert geom2.dx == pytest.approx(0.5e-6, rel=1e-2)
    assert geom2.dy == pytest.approx(0.5e-6, rel=1e-2)

    win.close()


def test_tab2_materials_custom_badge_and_multimaterial_propagation(tmp_path: Path) -> None:
    _qapp()
    win = MainWindow()
    gds_file = _make_sample_gds(tmp_path / "two_layer.gds")
    win.sample_tab.load_gds(gds_file)

    win.tabs.setCurrentIndex(1)
    mt = win.materials_tab
    assert mt.layer_mat_table.rowCount() == 2

    # Assign normal_metal to layer 2 (row 1)
    combo_row1 = mt.layer_mat_table.cellWidget(1, 2)
    idx_nm = combo_row1.findData("normal_metal")
    assert idx_nm >= 0
    combo_row1.setCurrentIndex(idx_nm)
    assert win.ctx.state.layer_materials["2:0"].Jc0 == 0.0

    # Select row 0 (NbN) and edit Tc -> badge switches to "Custom (NbN)"
    mt.layer_mat_table.selectRow(0)
    mt._on_layer_row_selected(0, 0, 1, 0)
    mt.tc_spin.setValue(12.5)
    assert mt.status_badge.text() == "Custom (NbN)"
    assert win.ctx.state.layer_materials["1:0"].is_custom is True

    # Set explicit e0 and bardeen scaling on layer 1, and PowerLaw on layer 2
    idx_sc = mt.jc_scaling_combo.findData("bardeen")
    mt.jc_scaling_combo.setCurrentIndex(idx_sc)
    idx_e0 = mt.e0_mode_combo.findData("explicit")
    mt.e0_mode_combo.setCurrentIndex(idx_e0)
    mt.e0_val_edit.setValue(25.0)
    mt.e0_val_edit.valueChanged.emit(25.0)

    mt.layer_mat_table.selectRow(1)
    mt._on_layer_row_selected(1, 0, 0, 0)
    idx_pl = mt.const_kind_combo.findData("power_law")
    mt.const_kind_combo.setCurrentIndex(idx_pl)

    geom, const, _ = build_geometry_and_constitutive(win.ctx.state, win.ctx.polygons_by_layer)
    assert isinstance(const, MultiMaterialConstitutiveModel)
    assert geom.lambda0_map is not None
    assert geom.e0_map is not None
    assert geom.jc_scaling_map is not None
    assert np.any(geom.jc_scaling_map[geom.mask] == 1)  # bardeen == 1
    assert np.any(np.isclose(geom.e0_map[geom.mask], 25.0))

    # Reset row 0 back to preset
    mt.layer_mat_table.selectRow(0)
    mt._on_layer_row_selected(0, 0, 1, 0)
    mt._reset_to_preset()
    assert mt.status_badge.text() == "Preset: NbN"
    assert win.ctx.state.layer_materials["1:0"].is_custom is False

    win.close()


def test_tab3_laser_width_and_power_conversions() -> None:
    _qapp()
    win = MainWindow()
    win.tabs.setCurrentIndex(2)
    lt = win.laser_tab

    # Gaussian 1/e^2 diameter = 4.0 um -> sigma = 1.0 um; optical power 2 mW * 1.5 K/mW -> dT = 3.0 K
    lt.beam_combo.setCurrentIndex(lt.beam_combo.findData("gaussian"))
    lt.width_conv_combo.setCurrentIndex(lt.width_conv_combo.findData("1e2_diameter"))
    lt.width_spin.setValue(4.0)
    lt.width_spin.siValueChanged.emit(4.0e-6)
    lt.amp_power_rb.setChecked(True)
    lt.p_opt_spin.setValue(2.0)
    lt.eta_th_spin.setValue(1.5)

    th_g = build_thermal_model(win.ctx.state.laser)
    assert isinstance(th_g, GaussianLaser)
    assert th_g.sigma == pytest.approx(1.0e-6)
    assert th_g.delta_T_max == pytest.approx(3.0)

    # Lorentzian FWHM = 2.0 um -> radius = 1.0 um
    lt.beam_combo.setCurrentIndex(lt.beam_combo.findData("lorentzian"))
    lt.width_conv_combo.setCurrentIndex(lt.width_conv_combo.findData("fwhm"))
    lt.width_spin.setValue(2.0)
    lt.width_spin.siValueChanged.emit(2.0e-6)
    th_l = build_thermal_model(win.ctx.state.laser)
    assert isinstance(th_l, LorentzianLaser)
    assert th_l.radius == pytest.approx(1.0e-6)

    # Uniform
    lt.beam_combo.setCurrentIndex(lt.beam_combo.findData("uniform"))
    th_u = build_thermal_model(win.ctx.state.laser)
    assert isinstance(th_u, UniformTemperature)
    assert th_u.delta_T_val == pytest.approx(3.0)

    win.close()


def test_tab4_measurement_terminals_probes_and_screening(tmp_path: Path) -> None:
    _qapp()
    win = MainWindow()
    gds_file = _make_sample_gds(tmp_path / "two_layer.gds")
    win.sample_tab.load_gds(gds_file)
    win.sample_tab.dx_spin.setValue(0.5)
    win.sample_tab.dx_spin.siValueChanged.emit(0.5e-6)

    win.tabs.setCurrentIndex(3)
    m4 = win.measurement_tab
    assert len(m4._boundary_segments) >= 4

    # Pick I+ edge near (-6 um, 0 um) and I- edge near (+6 um, 0 um)
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("pick_src_seg"))
    m4._on_canvas_clicked(-6.0, 0.0)
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("pick_drn_seg"))
    m4._on_canvas_clicked(6.0, 0.0)

    # Place V+ and V- point probes via canvas clicks
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("place_vpos_pt"))
    m4._on_canvas_clicked(-3.0, 0.0)
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("place_vneg_pt"))
    m4._on_canvas_clicked(3.0, 0.0)

    # Add an aux probe
    m4._add_aux_probe()
    assert len(win.ctx.state.measurement.aux_probes) == 1

    # Verify simulator builds & runs without screening
    sim = build_simulator(win.ctx.state, win.ctx.polygons_by_layer)
    res = sim.evaluate(0.0, 0.0)
    assert res.convergence.converged

    # Enable screening -> compatible on this simply-connected bridge
    m4.use_screening_cb.setChecked(True)
    assert "ScreeningSolver compatible" in m4.screening_compat_label.text()
    sim_scr = build_simulator(win.ctx.state, win.ctx.polygons_by_layer)
    assert sim_scr.screening_enabled
    res_scr = sim_scr.evaluate(0.0, 0.0)
    assert res_scr.convergence.converged

    # Switch bias mode to voltage -> screening incompatibility flagged automatically
    m4.bias_mode_combo.setCurrentIndex(m4.bias_mode_combo.findData("voltage"))
    assert "Incompatible:" in m4.screening_compat_label.text()
    assert "voltage" in m4.screening_compat_label.text()

    win.close()
