from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from slm_sim import LockInScanResult, ScanResult
from slm_sim.gui.export import read_raw_tiff, read_tiff_stack, save_raw_tiff, save_tiff_stack
from slm_sim.gui.gds_io import GDSBoundary, GDSCell, write_gds
from slm_sim.gui.main_window import MainWindow
from slm_sim.gui.tabs.tab_results import IVCurveDialog


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_e2e_gds(path: Path) -> Path:
    top = GDSCell(
        name="E2E_DEV",
        boundaries=[
            # Superconducting bridge on layer 1: x in [-4, 4] um, y in [-1, 1] um
            GDSBoundary(
                layer=1,
                datatype=0,
                points_db=np.array(
                    [[-4000, -1000], [4000, -1000], [4000, 1000], [-4000, 1000]],
                    dtype=np.float64,
                ),
            ),
            # Normal-metal contact pads on layer 2: x in [-6, -4] and [4, 6], y in [-1.5, 1.5]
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
        ],
    )
    return write_gds(path, {"E2E_DEV": top})


def test_end_to_end_gui_gds_dc_lockin_click_sweep_and_tiff(tmp_path: Path) -> None:
    app = _qapp()
    win = MainWindow()

    # 1. GDS import + coarse discretization for fast E2E test
    gds_path = _make_e2e_gds(tmp_path / "e2e.gds")
    win.sample_tab.load_gds(gds_path)
    win.sample_tab.dx_spin.setValue(0.5)
    win.sample_tab.dx_spin.siValueChanged.emit(0.5e-6)
    assert win.ctx.validation is not None and win.ctx.validation.sample_ok

    # 2. Multi-layer materials: layer 1 = Custom NbN, layer 2 = normal_metal
    win.tabs.setCurrentIndex(1)
    mt = win.materials_tab
    mt.layer_mat_table.selectRow(0)
    mt._on_layer_row_selected(0, 0, 0, 0)
    mt.tc_spin.setValue(10.5)
    assert mt.status_badge.text() == "Custom (NbN)"

    combo_row1 = mt.layer_mat_table.cellWidget(1, 2)
    combo_row1.setCurrentIndex(combo_row1.findData("normal_metal"))
    assert win.ctx.state.layer_materials["2:0"].Jc0 == 0.0

    # 3. Laser properties
    win.tabs.setCurrentIndex(2)
    lt = win.laser_tab
    lt.beam_combo.setCurrentIndex(lt.beam_combo.findData("gaussian"))
    lt.width_conv_combo.setCurrentIndex(lt.width_conv_combo.findData("fwhm"))
    lt.width_spin.setValue(1.5)
    lt.width_spin.siValueChanged.emit(1.5e-6)
    lt.dt_max_spin.setValue(3.0)

    # 4. Measurement terminals & probes
    win.tabs.setCurrentIndex(3)
    m4 = win.measurement_tab
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("pick_src_seg"))
    m4._on_canvas_clicked(-6.0, 0.0)
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("pick_drn_seg"))
    m4._on_canvas_clicked(6.0, 0.0)
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("place_vpos_pt"))
    m4._on_canvas_clicked(-3.0, 0.0)
    m4.tool_combo.setCurrentIndex(m4.tool_combo.findData("place_vneg_pt"))
    m4._on_canvas_clicked(3.0, 0.0)
    assert win.ctx.validation is not None and win.ctx.validation.ready_to_run

    # 5. Tab 5: Full DC SLM scan (3x2 grid)
    win.tabs.setCurrentIndex(4)
    rt = win.results_tab
    rt.t0_spin.setValue(8.0)
    rt.ibias_spin.setValue(50.0)
    rt.ibias_spin.siValueChanged.emit(50.0e-6)
    rt.dx_scan_spin.setValue(4.0)
    rt.dx_scan_spin.siValueChanged.emit(4.0e-6)
    rt.dy_scan_spin.setValue(3.0)
    rt.dy_scan_spin.siValueChanged.emit(3.0e-6)

    rt.run_full_scan()
    assert win.ctx.workers.wait_for_done(20000)
    app.processEvents()
    assert isinstance(rt._scan_result, ScanResult)
    assert np.all(rt._scan_result.converged_map)

    # Click on right SLM map -> triggers dynamic left spot recompute (coalescing rapid clicks)
    rt._on_canvas_spot_clicked(-1.0, 0.25)
    rt._on_canvas_spot_clicked(0.5, 0.0)
    for _ in range(5):
        assert win.ctx.workers.wait_for_done(20000)
        app.processEvents()
        if not win.ctx.workers.is_busy and rt._pending_spot is None:
            break
    assert rt._spot_result is not None
    assert rt._spot_result.convergence.converged
    assert rt._spot_result.x_L == pytest.approx(0.5e-6)
    assert "V_probes:" in rt.scalar_readout.text()

    # Export single-frame raw 32-bit float TIFF from scan map and read back
    raw_arr, qty, _, _ = rt._extract_right_array(rt._scan_result)
    tiff_single, _ = save_raw_tiff(tmp_path / "slm_dc.tiff", raw_arr, metadata={"qty": qty})
    back_single = read_raw_tiff(tiff_single)
    assert back_single.dtype == np.float32
    assert np.allclose(back_single, raw_arr.astype(np.float32), equal_nan=True)

    # 6. Lock-in full SLM scan
    m4.meas_mode_combo.setCurrentIndex(m4.meas_mode_combo.findData("lockin"))
    rt.run_full_scan()
    assert win.ctx.workers.wait_for_done(20000)
    app.processEvents()
    assert isinstance(rt._scan_result, LockInScanResult)
    assert np.all(rt._scan_result.converged_map)

    # 7. 2-frame T0 sweep + multi-page float32 TIFF export & read-back
    m4.meas_mode_combo.setCurrentIndex(m4.meas_mode_combo.findData("dc"))
    rt.sweep_target_combo.setCurrentIndex(rt.sweep_target_combo.findData("T0"))
    rt.sweep_start_spin.setValue(7.5)
    rt.sweep_stop_spin.setValue(8.5)
    rt.sweep_steps_spin.setValue(2)
    rt.run_2d_map_sweep()
    assert win.ctx.workers.wait_for_done(30000)
    app.processEvents()
    assert len(rt._sweep_frames) == 2
    assert rt._sweep_stack is not None and rt._sweep_stack.shape[0] == 2

    rt.frame_slider.setValue(1)
    assert "Frame 2/2" in rt.frame_label.text()

    stack_path, _ = save_tiff_stack(
        tmp_path / "t0_sweep.tiff", rt._sweep_stack, metadata={"param": "T0"}
    )
    back_stack = read_tiff_stack(stack_path)
    assert back_stack.shape == rt._sweep_stack.shape
    assert np.allclose(back_stack, rt._sweep_stack.astype(np.float32), equal_nan=True)

    # 8. Spot I-V curve dialog smoke check (no modal blocking via show())
    assert rt._spot_sim is not None
    currents = np.linspace(0.0, 50e-6, 3)
    iv_d = rt._spot_sim.iv_curve(currents, illuminated=False)
    iv_i = rt._spot_sim.iv_curve(currents, x_L=0.0, y_L=0.0, illuminated=True)
    dlg = IVCurveDialog(iv_d, iv_i, "uA", "mV")
    assert dlg.iv_dark.currents.size == 3
    dlg.close()

    win.close()
