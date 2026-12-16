from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox
import pytest

from slm_sim import LockInScanResult, ScanResult
from slm_sim.gui.gds_io import GDSBoundary, GDSCell, write_gds
from slm_sim.gui.main_window import MainWindow


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_three_layer_gds(path: Path) -> Path:
    top = GDSCell(
        name="DEV_TOP",
        boundaries=[
            # Layer 1: SC bridge x in [-4, 4] um, y in [-1, 1] um
            GDSBoundary(
                layer=1,
                datatype=0,
                points_db=np.array(
                    [[-4000, -1000], [4000, -1000], [4000, 1000], [-4000, 1000]],
                    dtype=np.float64,
                ),
            ),
            # Layer 2: Contact pads
            GDSBoundary(
                layer=2,
                datatype=0,
                points_db=np.array(
                    [[-6000, -1500], [-4000, -1500], [-4000, 1500], [-6000, 1500]],
                    dtype=np.float64,
                ),
            ),
            GDSBoundary(
                layer=2,
                datatype=0,
                points_db=np.array(
                    [[4000, -1500], [6000, -1500], [6000, 1500], [4000, 1500]],
                    dtype=np.float64,
                ),
            ),
            # Layer 3: Auxiliary marker (can be toggled off)
            GDSBoundary(
                layer=3,
                datatype=1,
                points_db=np.array(
                    [[-1000, 2000], [1000, 2000], [1000, 3000], [-1000, 3000]],
                    dtype=np.float64,
                ),
            ),
        ],
    )
    alt = GDSCell(
        name="ALT_CELL",
        boundaries=[
            GDSBoundary(
                layer=1,
                datatype=0,
                points_db=np.array(
                    [[-2000, -500], [2000, -500], [2000, 500], [-2000, 500]],
                    dtype=np.float64,
                ),
            ),
        ],
    )
    return write_gds(path, {"DEV_TOP": top, "ALT_CELL": alt})


def test_full_roundtrip_all_tabs_gds_results_and_ui_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _qapp()
    sess_dir = tmp_path / "session1"
    win1 = MainWindow(session_dir=sess_dir)
    win1.resize(760, 560)

    # 0. Global units via menu actions
    win1._length_unit_actions["nm"].trigger()
    win1._current_unit_actions["mA"].trigger()
    win1._voltage_unit_actions["uV"].trigger()
    assert win1.ctx.state.dirty is True
    assert "*" in win1.windowTitle()

    # 1. Tab 1: GDS import, Z-order reorder, layer rename/disable, ROI, dx/dy, toggles
    gds_path = _make_three_layer_gds(tmp_path / "device.gds")
    win1.sample_tab.load_gds(gds_path)
    st1 = win1.sample_tab

    # Move layer 2:0 (row 1) above layer 1:0 (row 0)
    st1.layer_table.selectRow(1)
    st1._move_layer(-1)
    assert [ls.key for ls in win1.ctx.state.sample.layers] == [(2, 0), (1, 0), (3, 1)]

    # Rename layer 2:0 and disable layer 3:1
    st1.layer_table.item(0, 2).setText("Gold Contacts")
    st1.layer_table.item(2, 0).setCheckState(Qt.CheckState.Unchecked)
    assert win1.ctx.state.sample.layers[0].name == "Gold Contacts"
    assert win1.ctx.state.sample.layers[2].enabled is False

    # ROI, unlinked dx/dy, raster_mode, keep_largest, UI toggles, splitter
    st1.roi_xmin_spin.set_si_value(-6.0e-6)
    st1.roi_xmin_spin.siValueChanged.emit(-6.0e-6)
    st1.roi_xmax_spin.set_si_value(6.0e-6)
    st1.roi_xmax_spin.siValueChanged.emit(6.0e-6)
    st1.roi_ymin_spin.set_si_value(-1.5e-6)
    st1.roi_ymin_spin.siValueChanged.emit(-1.5e-6)
    st1.roi_ymax_spin.set_si_value(1.5e-6)
    st1.roi_ymax_spin.siValueChanged.emit(1.5e-6)

    st1.aspect_lock_cb.setChecked(False)
    st1.dx_spin.set_si_value(0.5e-6)
    st1.dx_spin.siValueChanged.emit(0.5e-6)
    st1.dy_spin.set_si_value(0.5e-6)
    st1.dy_spin.siValueChanged.emit(0.5e-6)
    st1.raster_mode_combo.setCurrentIndex(st1.raster_mode_combo.findData("area_50"))
    st1.keep_largest_cb.setChecked(True)
    st1.show_raster_cb.setChecked(False)
    st1.show_grid_cb.setChecked(True)
    st1.roi_drag_cb.setChecked(False)
    st1.splitter.setSizes([350, 770])

    # 2. Tab 2: Multi-layer materials, custom preset, constitutive laws, defects, map preview
    win1.tabs.setCurrentIndex(1)
    mt1 = win1.materials_tab
    # Row 0 is 2:0 (Gold Contacts)
    combo_r0 = mt1.layer_mat_table.cellWidget(0, 2)
    combo_r0.setCurrentIndex(combo_r0.findData("normal_metal"))
    mt1.const_kind_combo.setCurrentIndex(mt1.const_kind_combo.findData("linear_bolometric"))
    mt1.lb_tw_spin.setValue(0.35)
    mt1.lb_floor_edit.setValue(2.0e-6)
    mt1.lb_floor_edit.valueChanged.emit(2.0e-6)

    # Row 1 is 1:0 (SC bridge)
    mt1.layer_mat_table.selectRow(1)
    mt1._on_layer_row_selected(1, 0, 0, 0)
    mt1.tc_spin.setValue(11.25)
    mt1.jc0_edit.setValue(8.0e9)
    mt1.jc0_edit.valueChanged.emit(8.0e9)
    mt1.thickness_spin.setValue(45.0)
    mt1.lambda0_cb.setChecked(True)
    mt1.lambda0_spin.setValue(280.0)
    mt1.xi0_cb.setChecked(False)
    mt1.jc_scaling_combo.setCurrentIndex(mt1.jc_scaling_combo.findData("bardeen"))
    mt1.jc_exp_spin.setValue(2.0)
    mt1.e0_mode_combo.setCurrentIndex(mt1.e0_mode_combo.findData("explicit"))
    mt1.e0_val_edit.setValue(15.0)
    mt1.e0_val_edit.valueChanged.emit(15.0)
    mt1.e0_ratio_edit.setValue(2.0e-3)
    mt1.e0_ratio_edit.valueChanged.emit(2.0e-3)

    # Save custom preset via dialog mock
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("My NbN", True))
    mt1._save_custom_preset()
    assert "custom_my_nbn" in win1.ctx.state.custom_presets

    # Add circular and square defects
    mt1._add_defect("circular")
    mt1._add_defect("square")
    mt1.defect_table.item(0, 0).setText("0.500")
    mt1.defect_table.item(1, 3).setText("0.400")

    # Select Tc_map preview
    mt1.map_combo.setCurrentIndex(mt1.map_combo.findData("Tc_map"))
    mt1.splitter.setSizes([380, 740])

    # 3. Tab 3: Laser properties
    win1.tabs.setCurrentIndex(2)
    lt1 = win1.laser_tab
    lt1.beam_combo.setCurrentIndex(lt1.beam_combo.findData("lorentzian"))
    lt1.width_conv_combo.setCurrentIndex(lt1.width_conv_combo.findData("1e2_diameter"))
    lt1.width_spin.set_si_value(3.0e-6)
    lt1.width_spin.siValueChanged.emit(3.0e-6)
    lt1.dt_max_spin.setValue(4.2)
    lt1.amp_power_rb.setChecked(True)
    lt1.p_opt_spin.setValue(2.5)
    lt1.eta_th_spin.setValue(1.8)
    lt1.preview_x_spin.set_si_value(0.5e-6)
    lt1.preview_x_spin.siValueChanged.emit(0.5e-6)
    lt1.preview_y_spin.set_si_value(-0.25e-6)
    lt1.preview_y_spin.siValueChanged.emit(-0.25e-6)
    lt1.preview_t0_spin.setValue(7.5)
    lt1.splitter.setSizes([360, 760])

    # 4. Tab 4: Lock-in, bias, custom terminals, aux probe, solver/screening, UI toggles
    win1.tabs.setCurrentIndex(3)
    m4_1 = win1.measurement_tab
    m4_1.meas_mode_combo.setCurrentIndex(m4_1.meas_mode_combo.findData("lockin"))
    m4_1.bias_mode_combo.setCurrentIndex(m4_1.bias_mode_combo.findData("current_uniform"))
    m4_1.lockin_mod_combo.setCurrentIndex(m4_1.lockin_mod_combo.findData("sinusoidal"))
    m4_1.lockin_conv_combo.setCurrentIndex(m4_1.lockin_conv_combo.findData("peak_to_peak"))
    m4_1.lockin_harm_spin.setValue(2)
    m4_1.lockin_phases_spin.setValue(4)
    m4_1.dt_dc_cb.setChecked(True)
    m4_1.dt_dc_spin.setValue(1.25)
    m4_1.dt_ac_cb.setChecked(True)
    m4_1.dt_ac_spin.setValue(0.75)

    # Pick I+ and I- segments and place probes
    m4_1.tool_combo.setCurrentIndex(m4_1.tool_combo.findData("pick_src_seg"))
    m4_1._on_canvas_clicked(-6000.0, 0.0)  # nm units!
    m4_1.tool_combo.setCurrentIndex(m4_1.tool_combo.findData("pick_drn_seg"))
    m4_1._on_canvas_clicked(6000.0, 0.0)
    m4_1.tool_combo.setCurrentIndex(m4_1.tool_combo.findData("place_vpos_pt"))
    m4_1._on_canvas_clicked(-3000.0, 0.0)
    m4_1.tool_combo.setCurrentIndex(m4_1.tool_combo.findData("place_vneg_pt"))
    m4_1._on_canvas_clicked(3000.0, 0.0)
    m4_1._add_aux_probe()
    m4_1.probe_table.item(2, 1).setText("segment")
    m4_1.probe_table.item(2, 2).setText("-1.000")
    m4_1.probe_table.item(2, 3).setText("0.000")
    m4_1.probe_table.item(2, 4).setText("1.000")
    m4_1.probe_table.item(2, 5).setText("0.500")

    m4_1.solver_preset_combo.setCurrentIndex(m4_1.solver_preset_combo.findData("fast"))
    m4_1.rtol_edit.setValue(2.0e-6)
    m4_1.rtol_edit.valueChanged.emit(2.0e-6)
    m4_1.atol_edit.setValue(3.0e-10)
    m4_1.atol_edit.valueChanged.emit(3.0e-10)
    m4_1.max_iters_spin.setValue(55)
    m4_1.use_cont_cb.setChecked(False)
    m4_1.scr_tau_spin.setValue(35.0)
    m4_1.scr_override_cb.setChecked(True)
    m4_1.adv_toggle_btn.setChecked(False)
    m4_1.splitter.setSizes([390, 730])

    # 5. Tab 5: Results, spot evaluation, 2D sweep, view settings
    win1.tabs.setCurrentIndex(4)
    rt1 = win1.results_tab
    rt1.t0_spin.setValue(7.8)
    rt1.ibias_spin.set_si_value(60.0e-6)
    rt1.ibias_spin.siValueChanged.emit(60.0e-6)
    rt1.scan_xmin_spin.set_si_value(-3.0e-6)
    rt1.scan_xmin_spin.siValueChanged.emit(-3.0e-6)
    rt1.scan_xmax_spin.set_si_value(3.0e-6)
    rt1.scan_xmax_spin.siValueChanged.emit(3.0e-6)
    rt1.scan_ymin_spin.set_si_value(-0.5e-6)
    rt1.scan_ymin_spin.siValueChanged.emit(-0.5e-6)
    rt1.scan_ymax_spin.set_si_value(0.5e-6)
    rt1.scan_ymax_spin.siValueChanged.emit(0.5e-6)
    rt1.dx_scan_spin.set_si_value(6.0e-6)
    rt1.dx_scan_spin.siValueChanged.emit(6.0e-6)
    rt1.dy_scan_spin.set_si_value(1.0e-6)
    rt1.dy_scan_spin.siValueChanged.emit(1.0e-6)
    rt1.warm_start_cb.setChecked(False)
    rt1.n_jobs_spin.setValue(-1)

    assert win1.ctx.validation is not None and win1.ctx.validation.ready_to_run

    # Evaluate spot and 2D sweep
    rt1.evaluate_spot(0.5e-6, 0.0)
    assert win1.ctx.workers.wait_for_done(20000)
    app.processEvents()
    assert rt1._spot_result is not None
    assert rt1._spot_dark_result is not None

    rt1.sweep_target_combo.setCurrentIndex(rt1.sweep_target_combo.findData("T0"))
    rt1.sweep_start_spin.setValue(7.5)
    rt1.sweep_stop_spin.setValue(8.0)
    rt1.sweep_steps_spin.setValue(2)
    rt1.run_2d_map_sweep()
    assert win1.ctx.workers.wait_for_done(30000)
    app.processEvents()
    assert len(rt1._sweep_frames) == 2
    assert isinstance(rt1._scan_result, LockInScanResult)
    rt1.frame_slider.setValue(1)

    # View/plot controls
    rt1.left_view_combo.setCurrentIndex(rt1.left_view_combo.findData("T"))
    rt1.vector_combo.setCurrentIndex(rt1.vector_combo.findData("quiver"))
    rt1.right_qty_combo.setCurrentIndex(rt1.right_qty_combo.findData("V_dc"))
    rt1.cmap_combo.setCurrentIndex(rt1.cmap_combo.findData("coolwarm"))
    rt1.auto_scale_cb.setChecked(False)
    rt1.vmin_spin.setValue(-5.0)
    rt1.vmax_spin.setValue(5.0)
    rt1.outline_cb.setChecked(False)
    rt1.splitter.setSizes([540, 580])

    # Uncommitted line-edit edit (no Enter / no focus loss) must be flushed on Save!
    mt1.rho_n_edit.setText("1.75e-6")
    mt1.rho_n_edit.setModified(True)

    # Keep active tab = 2 (Laser) when saving
    win1.tabs.setCurrentIndex(2)

    # Save via Save button
    save_file = tmp_path / "full_project.slm.json"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *a, **k: (str(save_file), "SLM Projects (*.slm.json *.json)"),
    )
    win1.save_btn.click()
    assert save_file.is_file()
    assert (tmp_path / "full_project.slm.npz").is_file()
    assert win1.ctx.state.dirty is False
    assert "*" not in win1.windowTitle()
    assert win1.save_btn.text() == "Save"
    assert win1.ctx.state.layer_materials["1:0"].rho_n == pytest.approx(1.75e-6)

    # Capture pre-save references for comparison
    pre_scalar_text = rt1.scalar_readout.text()
    pre_frame_label = rt1.frame_label.text()
    pre_spot_T = rt1._spot_result.T.copy()
    pre_spot_phi = rt1._spot_result.phi.copy()
    pre_dark_v = rt1._spot_dark_result.V_probes
    pre_scan_vli = rt1._scan_result.V_lockin_map.copy()
    pre_sweep_vals = rt1._sweep_values.copy()
    pre_sweep_stack = rt1._sweep_stack.copy()

    # Load into a fresh MainWindow via Open button
    win2 = MainWindow(session_dir=tmp_path / "session2")
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *a, **k: (str(save_file), "SLM Projects (*.slm.json *.json)"),
    )
    win2.open_btn.click()
    app.processEvents()

    # Assert global & window state
    assert win2.ctx.state.dirty is False
    assert "*" not in win2.windowTitle()
    assert win2.tabs.currentIndex() == 2
    assert win2.ctx.state.units.length_unit == "nm"
    assert win2.ctx.state.units.current_unit == "mA"
    assert win2.ctx.state.units.voltage_unit == "uV"
    assert win2._length_unit_actions["nm"].isChecked()
    assert win2._current_unit_actions["mA"].isChecked()
    assert win2._voltage_unit_actions["uV"].isChecked()
    assert win2.sample_tab.dx_spin.suffix() == " nm"
    assert win2.results_tab.ibias_spin.suffix() == " mA"

    # Assert Tab 1
    st2 = win2.sample_tab
    assert st2.source_combo.currentData() == "gds"
    assert [ls.key for ls in win2.ctx.state.sample.layers] == [(2, 0), (1, 0), (3, 1)]
    assert st2.layer_table.item(0, 2).text() == "Gold Contacts"
    assert st2.layer_table.item(2, 0).checkState() == Qt.CheckState.Unchecked
    assert st2.aspect_lock_cb.isChecked() is False
    assert st2.dx_spin.si_value() == pytest.approx(0.5e-6)
    assert st2.dy_spin.si_value() == pytest.approx(0.5e-6)
    assert st2.raster_mode_combo.currentData() == "area_50"
    assert st2.keep_largest_cb.isChecked() is True
    assert st2.show_raster_cb.isChecked() is False
    assert st2.show_grid_cb.isChecked() is True
    assert st2.roi_drag_cb.isChecked() is False

    # Assert Tab 2
    mt2 = win2.materials_tab
    assert "custom_my_nbn" in win2.ctx.state.custom_presets
    assert mt2.map_combo.currentData() == "Tc_map"
    assert mt2.layer_mat_table.currentRow() == 1
    assert mt2.tc_spin.value() == pytest.approx(11.25)
    assert mt2.rho_n_edit.value() == pytest.approx(1.75e-6)
    assert mt2.jc0_edit.value() == pytest.approx(8.0e9)
    assert mt2.thickness_spin.value() == pytest.approx(45.0)
    assert mt2.lambda0_cb.isChecked() is True
    assert mt2.lambda0_spin.value() == pytest.approx(280.0)
    assert mt2.xi0_cb.isChecked() is False
    assert mt2.jc_scaling_combo.currentData() == "bardeen"
    assert mt2.jc_exp_spin.value() == pytest.approx(2.0)
    assert mt2.e0_mode_combo.currentData() == "explicit"
    assert mt2.e0_val_edit.value() == pytest.approx(15.0)
    assert len(win2.ctx.state.layer_materials["1:0"].defects) == 2
    assert win2.ctx.state.layer_materials["2:0"].constitutive_kind == "linear_bolometric"
    assert win2.ctx.state.layer_materials["2:0"].transition_width == pytest.approx(0.35)

    # Assert Tab 3
    lt2 = win2.laser_tab
    assert lt2.beam_combo.currentData() == "lorentzian"
    assert lt2.width_conv_combo.currentData() == "1e2_diameter"
    assert lt2.width_spin.si_value() == pytest.approx(3.0e-6)
    assert lt2.amp_power_rb.isChecked() is True
    assert lt2.dt_max_spin.value() == pytest.approx(4.2)
    assert lt2.p_opt_spin.value() == pytest.approx(2.5)
    assert lt2.eta_th_spin.value() == pytest.approx(1.8)
    assert lt2.preview_x_spin.si_value() == pytest.approx(0.5e-6)
    assert lt2.preview_y_spin.si_value() == pytest.approx(-0.25e-6)
    assert lt2.preview_t0_spin.value() == pytest.approx(7.5)

    # Assert Tab 4
    m4_2 = win2.measurement_tab
    assert m4_2.meas_mode_combo.currentData() == "lockin"
    assert m4_2.bias_mode_combo.currentData() == "current_uniform"
    assert m4_2.lockin_mod_combo.currentData() == "sinusoidal"
    assert m4_2.lockin_conv_combo.currentData() == "peak_to_peak"
    assert m4_2.lockin_harm_spin.value() == 2
    assert m4_2.lockin_phases_spin.value() == 4
    assert m4_2.dt_dc_cb.isChecked() is True
    assert m4_2.dt_dc_spin.value() == pytest.approx(1.25)
    assert m4_2.dt_ac_cb.isChecked() is True
    assert m4_2.dt_ac_spin.value() == pytest.approx(0.75)
    assert win2.ctx.state.measurement.source_terminal.mode == "segments"
    assert len(win2.ctx.state.measurement.source_terminal.segment_indices) >= 1
    assert "V_aux1" in win2.ctx.state.measurement.aux_probes
    assert win2.ctx.state.measurement.aux_probes["V_aux1"].kind == "segment"
    assert m4_2.tool_combo.currentData() == "place_vneg_pt"
    assert m4_2.solver_preset_combo.currentData() == "fast"
    assert m4_2.adv_toggle_btn.isChecked() is False
    assert m4_2.adv_group.isVisible() is False
    assert m4_2.rtol_edit.value() == pytest.approx(2.0e-6)
    assert m4_2.atol_edit.value() == pytest.approx(3.0e-10)
    assert m4_2.max_iters_spin.value() == 55
    assert m4_2.use_cont_cb.isChecked() is False
    assert m4_2.scr_tau_spin.value() == pytest.approx(35.0)
    assert m4_2.scr_override_cb.isChecked() is True

    # Assert Tab 5 + Restored Results + Simulators + Canvases
    rt2 = win2.results_tab
    assert rt2.t0_spin.value() == pytest.approx(7.8)
    assert rt2.ibias_spin.si_value() == pytest.approx(60.0e-6)
    assert rt2.dx_scan_spin.si_value() == pytest.approx(6.0e-6)
    assert rt2.dy_scan_spin.si_value() == pytest.approx(1.0e-6)
    assert rt2.warm_start_cb.isChecked() is False
    assert rt2.n_jobs_spin.value() == -1
    assert rt2._spot_x_L == pytest.approx(0.5e-6)
    assert rt2._spot_y_L == pytest.approx(0.0)
    assert rt2.left_view_combo.currentData() == "T"
    assert rt2.vector_combo.currentData() == "quiver"
    assert rt2.right_qty_combo.currentData() == "V_dc"
    assert rt2.cmap_combo.currentData() == "coolwarm"
    assert rt2.auto_scale_cb.isChecked() is False
    assert rt2.vmin_spin.value() == pytest.approx(-5.0)
    assert rt2.vmax_spin.value() == pytest.approx(5.0)
    assert rt2.outline_cb.isChecked() is False
    assert rt2.sweep_target_combo.currentData() == "T0"
    assert rt2.sweep_start_spin.value() == pytest.approx(7.5)
    assert rt2.sweep_stop_spin.value() == pytest.approx(8.0)
    assert rt2.sweep_steps_spin.value() == 2

    assert rt2._spot_sim is not None
    assert rt2._scan_sim is not None
    assert rt2._spot_result is not None
    assert rt2._spot_dark_result is not None
    assert np.allclose(rt2._spot_result.T, pre_spot_T, equal_nan=True)
    assert np.allclose(rt2._spot_result.phi, pre_spot_phi, equal_nan=True)
    assert rt2._spot_dark_result.V_probes == pytest.approx(pre_dark_v)
    assert isinstance(rt2._scan_result, LockInScanResult)
    assert np.allclose(rt2._scan_result.V_lockin_map, pre_scan_vli, equal_nan=True)
    assert len(rt2._sweep_frames) == 2
    assert np.allclose(rt2._sweep_values, pre_sweep_vals)
    assert np.allclose(rt2._sweep_stack, pre_sweep_stack, equal_nan=True)
    assert rt2.frame_slider.isEnabled() is True
    assert rt2.frame_slider.value() == 1
    assert rt2.frame_label.text() == pre_frame_label
    assert rt2.scalar_readout.text() == pre_scalar_text
    assert len(rt2.left_canvas.figure.axes) >= 1
    assert len(rt2.right_canvas.figure.axes) >= 1
    assert win2.ctx.state.ui.splitter_sizes["sample"] == win1.sample_tab.splitter.sizes()
    assert win2.ctx.state.ui.splitter_sizes["results"] == win1.results_tab.splitter.sizes()
    assert win2.size().width() == 760 and win2.size().height() == 560
    assert win2.ctx.validation is not None and win2.ctx.validation.ready_to_run

    win1.close()
    win2.close()


def test_builtin_bridge_voltage_bias_masks_and_dc_scan_roundtrip(tmp_path: Path) -> None:
    app = _qapp()
    win1 = MainWindow(session_dir=tmp_path / "sess")

    # Configure four_wire_bridge dimensions
    st1 = win1.sample_tab
    st1.source_combo.setCurrentIndex(st1.source_combo.findData("four_wire_bridge"))
    st1.bridge_L_spin.set_si_value(10.0e-6)
    st1.bridge_L_spin.siValueChanged.emit(10.0e-6)
    st1.bridge_W_spin.set_si_value(3.0e-6)
    st1.bridge_W_spin.siValueChanged.emit(3.0e-6)
    st1.bridge_Lv_spin.set_si_value(6.0e-6)
    st1.bridge_Lv_spin.siValueChanged.emit(6.0e-6)
    st1.tap_width_spin.set_si_value(1.0e-6)
    st1.tap_width_spin.siValueChanged.emit(1.0e-6)
    st1.tap_length_spin.set_si_value(2.0e-6)
    st1.tap_length_spin.siValueChanged.emit(2.0e-6)
    st1.tap_side_combo.setCurrentIndex(st1.tap_side_combo.findData("both"))
    st1.probe_kind_combo.setCurrentIndex(st1.probe_kind_combo.findData("point"))
    st1.dx_spin.set_si_value(0.5e-6)
    st1.dx_spin.siValueChanged.emit(0.5e-6)

    # Switch to voltage bias + custom mask & box terminals
    win1.tabs.setCurrentIndex(3)
    m4 = win1.measurement_tab
    m4.bias_mode_combo.setCurrentIndex(m4.bias_mode_combo.findData("voltage"))
    mask = win1.ctx.state.cached_mask
    assert mask is not None
    ny, nx = mask.shape
    src_mask = np.zeros((ny + 1, nx + 1), dtype=bool)
    src_mask[:, 0] = True
    win1.ctx.state.measurement.source_terminal.mode = "mask"
    win1.ctx.state.measurement.source_terminal.nodes_mask = src_mask
    win1.ctx.state.measurement.drain_terminal.mode = "boxes"
    win1.ctx.state.measurement.drain_terminal.boxes = [(4.5e-6, 5.5e-6, -2.0e-6, 2.0e-6)]
    win1.ctx.notify_change("measurement")

    # Tab 5: voltage bias + full DC scan
    win1.tabs.setCurrentIndex(4)
    rt1 = win1.results_tab
    assert rt1.vbias_spin.isVisibleTo(rt1) or not rt1.vbias_spin.isHidden()
    rt1.vbias_spin.set_si_value(2.5e-3)
    rt1.vbias_spin.siValueChanged.emit(2.5e-3)
    rt1.dx_scan_spin.set_si_value(5.0e-6)
    rt1.dx_scan_spin.siValueChanged.emit(5.0e-6)
    rt1.dy_scan_spin.set_si_value(3.0e-6)
    rt1.dy_scan_spin.siValueChanged.emit(3.0e-6)
    rt1.run_full_scan()
    assert win1.ctx.workers.wait_for_done(20000)
    app.processEvents()
    assert isinstance(rt1._scan_result, ScanResult)
    rt1.right_qty_combo.setCurrentIndex(rt1.right_qty_combo.findData("max_T"))

    save_path = win1.save_project_to_path(tmp_path / "voltage_bridge.slm.json")

    win2 = MainWindow(session_dir=tmp_path / "sess2")
    win2.open_project(save_path)
    app.processEvents()

    assert win2.ctx.state.sample.tap_side == "both"
    assert win2.ctx.state.sample.probe_kind == "point"
    assert win2.ctx.state.measurement.bias_mode == "voltage"
    assert win2.ctx.state.measurement.source_terminal.mode == "mask"
    assert win2.ctx.state.measurement.source_terminal.nodes_mask is not None
    assert np.array_equal(win2.ctx.state.measurement.source_terminal.nodes_mask, src_mask)
    assert win2.ctx.state.measurement.drain_terminal.mode == "boxes"
    assert len(win2.ctx.state.measurement.drain_terminal.boxes) == 1
    assert win2.results_tab.vbias_spin.si_value() == pytest.approx(2.5e-3)
    assert win2.results_tab.right_qty_combo.currentData() == "max_T"
    assert isinstance(win2.results_tab._scan_result, ScanResult)
    assert np.allclose(
        win2.results_tab._scan_result.max_T_map,
        rt1._scan_result.max_T_map,
        equal_nan=True,
    )

    win1.close()
    win2.close()


def test_dirty_prompts_shortcuts_missing_gds_fallback_and_session_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _qapp()
    sess_dir = tmp_path / "app_cfg"
    win = MainWindow(session_dir=sess_dir)

    # Check File menu keyboard shortcuts exist
    file_menu = win.menuBar().actions()[0].menu()
    shortcuts = {a.text(): a.shortcut() for a in file_menu.actions() if not a.isSeparator()}
    assert shortcuts["Save Project"] == QKeySequence.StandardKey.Save
    assert shortcuts["Save Project As..."] == QKeySequence("Ctrl+Shift+S")
    assert shortcuts["Open Project..."] == QKeySequence.StandardKey.Open

    # Load GDS then make dirty
    gds_path = _make_three_layer_gds(tmp_path / "temp_dev.gds")
    win.sample_tab.load_gds(gds_path)
    win.sample_tab.keep_largest_cb.setChecked(True)
    win.laser_tab.dt_max_spin.setValue(4.5)
    assert win.ctx.state.dirty is True
    assert "*" in win.windowTitle()

    # Cancel on New Project keeps current project
    prompt_calls: list[str] = []

    def _cancel_prompt(_parent, _title, text, *_args):
        prompt_calls.append(text)
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", _cancel_prompt)
    assert win.new_project() is False
    assert len(prompt_calls) == 1
    assert win.ctx.state.laser.delta_T_max == pytest.approx(4.5)

    # Cancel on closeEvent when visible prevents close
    win.show()
    app.processEvents()
    assert win.close() is False
    assert len(prompt_calls) == 2

    # Save explicitly and delete original GDS to verify fallback restoration
    proj_path = win.save_project_to_path(tmp_path / "fallback.slm.json")
    assert win.ctx.state.dirty is False
    gds_path.unlink()

    # Clean window should NOT prompt on closeEvent or New Project
    prompt_calls.clear()
    assert win.new_project() is True
    assert prompt_calls == []

    # Open saved project even though original .gds file is gone
    win.open_project(proj_path)
    assert win.ctx.polygons_by_layer is not None
    assert (1, 0) in win.ctx.polygons_by_layer
    assert win.ctx.validation is not None and win.ctx.validation.ready_to_run
    assert win.ctx.state.laser.delta_T_max == pytest.approx(4.5)

    # Modify something (dirty=True), close (Discard unsaved explicit save -> auto-saves session!)
    win.laser_tab.dt_max_spin.setValue(5.75)
    assert win.ctx.state.dirty is True
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard
    )
    assert win.close() is True
    assert (sess_dir / "last_session.slm.json").is_file()

    # Recover session in a brand-new MainWindow
    win_rec = MainWindow(session_dir=sess_dir)
    assert win_rec.has_last_session() is True
    assert win_rec.recover_btn.isEnabled() is True
    assert win_rec.recover_last_session(confirm=False) is True
    assert win_rec.ctx.state.laser.delta_T_max == pytest.approx(5.75)
    assert win_rec.ctx.project_path == str(proj_path)
    assert win_rec.ctx.state.dirty is True
    win_rec.hide()
    win_rec.close()
