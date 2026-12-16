from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from matplotlib.backend_bases import MouseEvent
import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from slm_sim.gui.builder import build_simulator
from slm_sim.gui.main_window import MainWindow
from slm_sim.gui.state import ProjectState
from slm_sim.gui.widgets import LengthSpinBox, MplCanvas
from slm_sim.gui.workers import WorkerManager


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_smoke_and_units() -> None:
    app = _qapp()
    win = MainWindow()
    assert win.tabs.count() == 5
    assert win.ctx.validation is not None
    assert win.ctx.validation.ready_to_run

    win._set_length_unit("nm")
    assert win.ctx.state.units.length_unit == "nm"
    win._set_current_unit("mA")
    assert win.ctx.state.units.current_unit == "mA"
    win._set_voltage_unit("uV")
    assert win.ctx.state.units.voltage_unit == "uV"

    app.processEvents()
    win.close()


def test_mpl_canvas_signals_and_si_spinbox() -> None:
    _qapp()
    canvas = MplCanvas()
    ax = canvas.figure.add_subplot(111)
    ax.set_xlim(-5.0, 5.0)
    ax.set_ylim(-5.0, 5.0)
    canvas.draw()

    clicks: list[tuple[float, float]] = []
    boxes: list[tuple[float, float, float, float]] = []
    canvas.clicked.connect(lambda x, y: clicks.append((x, y)))
    canvas.box_selected.connect(lambda x0, y0, x1, y1: boxes.append((x0, y0, x1, y1)))

    # Simulate click in data coordinates
    px0, py0 = ax.transData.transform((1.5, -2.0))
    ev_press = MouseEvent("button_press_event", canvas.canvas, int(px0), int(py0), button=1)
    ev_rel = MouseEvent("button_release_event", canvas.canvas, int(px0), int(py0), button=1)
    canvas._on_press(ev_press)
    canvas._on_release(ev_rel)
    assert len(clicks) == 1
    assert clicks[0][0] == pytest.approx(1.5, abs=0.2)

    # Simulate box selection
    canvas.set_interaction_mode("box_select")
    px1, py1 = ax.transData.transform((-2.0, -1.0))
    px2, py2 = ax.transData.transform((3.0, 2.5))
    canvas._on_press(MouseEvent("button_press_event", canvas.canvas, int(px1), int(py1), button=1))
    canvas._on_move(MouseEvent("motion_notify_event", canvas.canvas, int(px2), int(py2)))
    canvas._on_release(MouseEvent("button_release_event", canvas.canvas, int(px2), int(py2), button=1))
    assert len(boxes) == 1
    assert boxes[0][0] < boxes[0][2] and boxes[0][1] < boxes[0][3]

    spin = LengthSpinBox("um")
    spin.set_si_value(2.5e-6)
    assert spin.value() == pytest.approx(2.5)
    spin.set_display_unit("nm")
    assert spin.value() == pytest.approx(2500.0)
    assert spin.si_value() == pytest.approx(2.5e-6)


def test_worker_manager_progress_and_cancel() -> None:
    app = _qapp()
    mgr = WorkerManager()
    sim = build_simulator(ProjectState())

    progress_calls: list[tuple[int, int]] = []
    cancelled_flag = [False]
    finished_res: list[object] = []

    mgr.task_progress.connect(lambda _id, c, t, _msg: progress_calls.append((c, t)))
    mgr.task_cancelled.connect(lambda _id: cancelled_flag.__setitem__(0, True))
    mgr.task_finished.connect(lambda _id, r: finished_res.append(r))

    # 1) Normal scan
    xs = np.linspace(-2e-6, 2e-6, 2)
    ys = np.linspace(-1e-6, 1e-6, 2)
    mgr.submit(
        lambda pcb, chk: sim.scan(xs, ys, progress_callback=pcb, cancel_check=chk),
        label="Test scan",
    )
    assert mgr.wait_for_done(10000)
    app.processEvents()
    assert len(finished_res) == 1
    assert len(progress_calls) >= 4

    # 2) Cancelled scan via native ScanCancelledError
    xs_big = np.linspace(-4e-6, 4e-6, 8)
    ys_big = np.linspace(-2e-6, 2e-6, 8)
    mgr.submit(
        lambda pcb, chk: sim.scan(xs_big, ys_big, progress_callback=pcb, cancel_check=chk),
        label="Cancelled scan",
    )
    time.sleep(0.02)
    mgr.cancel_all()
    assert mgr.wait_for_done(10000)
    app.processEvents()
    assert cancelled_flag[0] is True


def test_parallel_scan_n_jobs_and_pythonw(tmp_path: Path) -> None:
    app = _qapp()
    win = MainWindow()
    rt = win.results_tab

    # n_jobs spinbox skips 0 when stepping between 1 and -1
    rt.n_jobs_spin.setValue(1)
    rt.n_jobs_spin.setValue(0)
    assert rt.n_jobs_spin.value() == -1
    assert win.ctx.state.results.n_jobs == -1

    # Parallel scan via WorkerManager (n_jobs=2)
    sim = build_simulator(ProjectState())
    xs = np.linspace(-2e-6, 2e-6, 2)
    ys = np.linspace(-1e-6, 1e-6, 2)
    out_box: list[object] = []
    err_box: list[str] = []
    win.ctx.workers.submit(
        lambda pcb, chk: sim.scan(xs, ys, n_jobs=2, progress_callback=pcb, cancel_check=chk),
        on_finished=out_box.append,
        on_error=err_box.append,
    )
    assert win.ctx.workers.wait_for_done(15000)
    app.processEvents()
    assert err_box == []
    assert len(out_box) == 1
    win.close()

    # On Windows, verify detached pythonw.exe works with joblib n_jobs=2
    if sys.platform == "win32":
        pw = Path(sys.executable).with_name("pythonw.exe")
        if pw.is_file():
            out_file = tmp_path / "pw_ok.txt"
            script = tmp_path / "pw_scan.py"
            script.write_text(
                "import os, numpy as np\n"
                "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
                "from PySide6.QtWidgets import QApplication\n"
                "from slm_sim.gui.workers import WorkerManager\n"
                "from slm_sim.gui.state import ProjectState\n"
                "from slm_sim.gui.builder import build_simulator\n"
                "app = QApplication([])\n"
                "mgr = WorkerManager()\n"
                "sim = build_simulator(ProjectState())\n"
                "xs = np.linspace(-2e-6, 2e-6, 2)\n"
                "ys = np.linspace(-1e-6, 1e-6, 2)\n"
                "errs, res = [], []\n"
                "mgr.submit(lambda p, c: sim.scan(xs, ys, n_jobs=2, progress_callback=p, cancel_check=c), on_finished=res.append, on_error=errs.append)\n"
                "mgr.wait_for_done(15000)\n"
                "app.processEvents()\n"
                f"open(r'{out_file}', 'w').write(f'len={{len(res)}} errs={{len(errs)}}')\n",
                encoding="utf-8",
            )
            subprocess.run([str(pw), str(script)], check=True, timeout=25)
            assert out_file.read_text(encoding="utf-8") == "len=1 errs=0"


def test_progressive_partial_scan_callbacks_and_gui_rendering() -> None:
    app = _qapp()
    sim = build_simulator(ProjectState())
    xs = np.linspace(-3e-6, 3e-6, 3)
    ys = np.linspace(-1e-6, 1e-6, 2)

    # 1) Sequential DC scan emits per-point partial snapshots with increasing finite count
    counts_seq: list[int] = []
    res_seq = sim.scan(
        xs,
        ys,
        n_jobs=1,
        partial_callback=lambda p: counts_seq.append(int(np.count_nonzero(np.isfinite(p.V_map)))),
    )
    assert counts_seq == [1, 2, 3, 4, 5, 6]
    assert np.all(np.isfinite(res_seq.V_map))

    # 2) Parallel DC scan emits per-row partial snapshots as rows complete
    counts_par: list[int] = []
    res_par = sim.scan(
        xs,
        ys,
        n_jobs=2,
        partial_callback=lambda p: counts_par.append(int(np.count_nonzero(np.isfinite(p.V_map)))),
    )
    assert counts_par == [3, 6]
    assert np.allclose(res_par.V_map, res_seq.V_map, rtol=1e-6)

    # 3) Lock-in scan emits partial snapshots
    counts_li: list[int] = []
    sim.lockin_scan(
        xs[:2],
        ys,
        n_jobs=1,
        partial_callback=lambda p: counts_li.append(int(np.count_nonzero(np.isfinite(p.V_lockin_map)))),
    )
    assert counts_li == [1, 2, 3, 4]

    # 4) GUI ResultsTab receives partial frames and renders intermediate NaNs cleanly
    win = MainWindow()
    rt = win.results_tab
    rt._apply_partial_scan_frame(
        sim,
        type(res_seq)(
            x_positions=res_seq.x_positions,
            y_positions=res_seq.y_positions,
            V_map=np.where(np.arange(6).reshape(2, 3) < 2, res_seq.V_map, np.nan),
            V_dark=res_seq.V_dark,
            delta_V_map=np.where(np.arange(6).reshape(2, 3) < 2, res_seq.delta_V_map, np.nan),
            V_source_map=res_seq.V_source_map,
            I_total_map=res_seq.I_total_map,
            max_T_map=res_seq.max_T_map,
            converged_map=res_seq.converged_map,
        ),
    )
    app.processEvents()
    assert rt._scan_in_progress is True
    ax = rt.right_canvas.figure.axes[0]
    assert "computing 2/6" in ax.get_title()
    win.close()
