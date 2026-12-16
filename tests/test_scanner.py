from __future__ import annotations

import math
import numpy as np
import pytest

from slm_sim import (
    LorentzianLaser,
    SLMSimulator,
    SampleGeometry,
    ScanCancelledError,
    SmoothTwoFluidModel,
    SolverConfig,
    nbn_preset,
)


def test_warm_start_vs_cold_start_and_parallel_scan() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=3.5, radius=1.5e-6)
    sim = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=140.0e-6)

    x_pos = np.linspace(-4.0e-6, 4.0e-6, 5)
    y_pos = np.linspace(-1.5e-6, 1.5e-6, 4)

    scan_warm = sim.scan(x_pos, y_pos, warm_start=True, store_full_results=True, n_jobs=1)
    assert np.all(scan_warm.converged_map)
    assert scan_warm.V_map.shape == (4, 5)
    assert scan_warm.delta_V_map.shape == (4, 5)

    for iy, y_val in enumerate(y_pos):
        for ix, x_val in enumerate(x_pos):
            cold = sim.evaluate(float(x_val), float(y_val))
            assert cold.convergence.converged
            v_warm = scan_warm.V_map[iy, ix]
            denom = max(abs(cold.V_probes), 1.0e-12)
            assert abs(v_warm - cold.V_probes) / denom < 1.0e-8

    # Also verify parallel joblib scan on Windows spawn
    scan_par = sim.scan(x_pos, y_pos, warm_start=True, n_jobs=2)
    assert np.all(scan_par.converged_map)
    assert np.allclose(scan_par.V_map, scan_warm.V_map, rtol=1e-8, atol=1e-12)


def test_line_scan_and_photoresponse() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)
    sim = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=100.0e-6)

    dV, on_res, dark_res = sim.photoresponse(0.0, 0.0)
    assert dark_res.x_L is None and dark_res.y_L is None
    assert on_res.x_L == 0.0 and on_res.y_L == 0.0
    assert dV == pytest.approx(on_res.V_probes - dark_res.V_probes)
    assert dV > 0.0

    xs = np.linspace(-5.0e-6, 5.0e-6, 7)
    ys = np.zeros_like(xs)
    v_line, res_list = sim.line_scan(xs, ys)
    assert v_line.shape == (7,)
    assert len(res_list) == 7
    assert np.argmax(v_line) == 3  # peak at x=0


def test_iv_curve_dark_and_illuminated() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.rectangular_bridge(dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=3.5, radius=1.5e-6)
    T0 = 8.0
    sim = SLMSimulator(geom, thermal, model, T0=T0, I_bias=100.0e-6)

    Jc_dark = float(model.critical_current_density(np.array([T0]))[0])
    Ic_dark = Jc_dark * 4.0e-6 * mat.thickness

    currents = np.linspace(0.0, 2.0 * Ic_dark, 17)
    iv_dark = sim.iv_curve(currents, illuminated=False)
    iv_illum = sim.iv_curve(currents, x_L=0.0, y_L=0.0, illuminated=True)

    assert np.all(iv_dark.converged)
    assert np.all(iv_illum.converged)
    # Zero bias -> zero voltage
    assert iv_dark.voltages[0] == 0.0
    # Monotonic voltage with current
    assert np.all(np.diff(iv_dark.voltages) > 0.0)
    assert np.all(np.diff(iv_illum.voltages) > 0.0)
    # Illumination reduces apparent Ic -> higher voltage for intermediate currents
    assert np.all(iv_illum.voltages[1:] > iv_dark.voltages[1:])
    # Dark onset: subcritical (0.5 * Ic) has tiny voltage & dV/dI compared to overcritical (2.0 * Ic)
    idx_sub = int(np.argmin(np.abs(currents - 0.5 * Ic_dark)))
    assert iv_dark.voltages[idx_sub] < 1.0e-2 * iv_dark.voltages[-1]
    R_N_v = mat.sheet_resistance * 8.0e-6 / 4.0e-6
    assert iv_dark.differential_resistance[idx_sub] < 0.05 * R_N_v
    assert abs(iv_dark.differential_resistance[-1] - R_N_v) / R_N_v < 0.05


def test_lockin_chopped_and_sinusoidal_and_scan() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=3.0, radius=1.5e-6)
    sim = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=120.0e-6)

    dV, _, _ = sim.photoresponse(0.0, 0.0)
    res_pp = sim.lockin_response(0.0, 0.0, modulation="chopped", convention="peak_to_peak")
    res_amp = sim.lockin_response(0.0, 0.0, modulation="chopped", convention="fundamental_amp")
    res_rms = sim.lockin_response(0.0, 0.0, modulation="chopped", convention="fundamental_rms")

    assert abs(res_pp.V_lockin - dV) < 1.0e-12
    assert abs(res_amp.V_lockin - (2.0 / math.pi) * dV) < 1.0e-12
    assert abs(res_rms.V_lockin - (math.sqrt(2.0) / math.pi) * dV) < 1.0e-12

    # Small-amplitude sinusoidal modulation matches linear response V(T0 + 2*dT_ac) - V(T0)
    dT_ac = 0.05
    res_sin = sim.lockin_response(
        0.0,
        0.0,
        modulation="sinusoidal",
        convention="fundamental_amp",
        delta_T_dc=dT_ac,
        delta_T_ac=dT_ac,
        n_phase_samples=16,
    )
    v_peak = sim.evaluate(0.0, 0.0, thermal=LorentzianLaser(2.0 * dT_ac, 1.5e-6)).V_probes
    v_zero = sim.dark_state().V_probes
    # For linear V(dT) = V_0 + k * dT, sinusoidal dT_ac * cos(theta) gives fundamental_amp = k * dT_ac = 0.5 * (V(2*dT_ac) - V(0))
    expected_linear_amp = 0.5 * (v_peak - v_zero)
    assert abs(res_sin.V_lockin - expected_linear_amp) / max(abs(expected_linear_amp), 1e-12) < 0.02

    lscan = sim.lockin_scan(
        np.array([-2.0e-6, 0.0, 2.0e-6]),
        np.array([0.0]),
        modulation="chopped",
        convention="fundamental_rms",
    )
    assert lscan.V_lockin_map.shape == (1, 3)
    assert np.all(lscan.converged_map)
    assert lscan.V_lockin_map[0, 1] > lscan.V_lockin_map[0, 0]

    with pytest.raises(ValueError, match="harmonic"):
        sim.lockin_response(0.0, 0.0, harmonic=True)  # type: ignore[arg-type]


def test_parallel_scan_bias_modes_and_negative_bias() -> None:
    """Verify n_jobs=2 parallel scan across bias modes and odd symmetry under negative I_bias."""
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=3.5, radius=1.5e-6)

    x_pos = np.linspace(-2.0e-6, 2.0e-6, 3)
    y_pos = np.linspace(-1.0e-6, 1.0e-6, 2)

    for mode, bias_val in (("voltage", 2.0e-3), ("current_uniform", 120.0e-6)):
        sim = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=bias_val, solver_config=SolverConfig(bias_mode=mode))
        sc_seq = sim.scan(x_pos, y_pos, warm_start=True, store_full_results=True, n_jobs=1)
        sc_par = sim.scan(x_pos, y_pos, warm_start=True, store_full_results=True, n_jobs=2)
        assert np.all(sc_seq.converged_map) and np.all(sc_par.converged_map)
        assert np.allclose(sc_seq.V_map, sc_par.V_map, rtol=1e-8, atol=1e-12)
        assert sc_par.results_grid is not None
        assert sc_par.results_grid[0][0].bias_mode == mode

    # Negative I_bias symmetry in scan, lock-in, and bipolar IV curve across exact 0.0
    sim_pos = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=+120.0e-6)
    sim_neg = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=-120.0e-6)
    sc_p = sim_pos.scan(x_pos, y_pos)
    sc_n = sim_neg.scan(x_pos, y_pos)
    assert np.allclose(sc_n.V_map, -sc_p.V_map, rtol=1e-10, atol=1e-12)
    assert np.allclose(sc_n.delta_V_map, -sc_p.delta_V_map, rtol=1e-10, atol=1e-12)

    lr_p = sim_pos.lockin_response(0.0, 0.0, modulation="sinusoidal")
    lr_n = sim_neg.lockin_response(0.0, 0.0, modulation="sinusoidal")
    assert abs(lr_p.V_lockin + lr_n.V_lockin) < 1.0e-12

    iv = sim_pos.iv_curve(np.array([-150.0e-6, -50.0e-6, 0.0, 50.0e-6, 150.0e-6]), x_L=0.0, y_L=0.0, illuminated=True)
    assert np.all(iv.converged)
    assert iv.voltages[2] == 0.0
    assert iv.voltages[0] == pytest.approx(-iv.voltages[4], rel=1e-10)
    assert iv.voltages[1] == pytest.approx(-iv.voltages[3], rel=1e-10)


def test_lockin_scan_warm_start_and_parallel_modes() -> None:
    """Verify lockin_scan warm_start=True (n_jobs=1) and n_jobs=2 match single-point lockin_response."""
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=3.0, radius=1.5e-6)
    sim = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=120.0e-6)

    x_pos = np.array([-2.0e-6, 0.0, 2.0e-6])
    y_pos = np.array([-1.0e-6, 1.0e-6])

    for mod in ("chopped", "sinusoidal"):
        extra = {"n_phase_samples": 6} if mod == "sinusoidal" else {}
        sc_seq = sim.lockin_scan(x_pos, y_pos, modulation=mod, warm_start=True, n_jobs=1, **extra)
        sc_par = sim.lockin_scan(x_pos, y_pos, modulation=mod, warm_start=True, n_jobs=2, **extra)
        assert np.all(sc_seq.converged_map)
        assert np.all(sc_par.converged_map)
        np.testing.assert_allclose(sc_par.V_lockin_map, sc_seq.V_lockin_map, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(sc_par.V_dc_map, sc_seq.V_dc_map, rtol=1e-8, atol=1e-12)

        for iy, yv in enumerate(y_pos):
            for ix, xv in enumerate(x_pos):
                cold = sim.lockin_response(float(xv), float(yv), modulation=mod, **extra)
                assert sc_seq.V_lockin_map[iy, ix] == pytest.approx(cold.V_lockin, rel=1e-8, abs=1e-12)
                assert sc_seq.V_dc_map[iy, ix] == pytest.approx(cold.V_dc, rel=1e-8, abs=1e-12)


def test_progress_callbacks_and_cooperative_cancellation() -> None:
    """Verify monotonic progress_callback and mid-scan ScanCancelledError across scan methods."""
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=3.0, radius=1.5e-6)
    sim = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=120.0e-6)

    x_pos = np.array([-2.0e-6, 0.0, 2.0e-6])
    y_pos = np.array([-1.0e-6, 0.0, 1.0e-6])

    # 1. Sequential scan progress (1..N)
    events: list[tuple[int, int, str]] = []
    sim.scan(x_pos, y_pos, n_jobs=1, progress_callback=lambda c, t, m: events.append((c, t, m)))
    assert [e[0] for e in events] == list(range(1, 10))
    assert all(e[1] == 9 and isinstance(e[2], str) and e[2] for e in events)

    # 2. Parallel scan progress & cancellation between batches (batch_size=2 for n_jobs=2 on 3 rows)
    events_par: list[tuple[int, int, str]] = []
    sim.scan(x_pos, y_pos, n_jobs=2, progress_callback=lambda c, t, m: events_par.append((c, t, m)))
    assert [e[0] for e in events_par] == [3, 6, 9]
    assert all(e[1] == 9 for e in events_par)

    cancel_flag = {"stop": False}

    def _cb_cancel(c: int, t: int, m: str) -> None:
        if c >= 4:
            cancel_flag["stop"] = True

    with pytest.raises(ScanCancelledError):
        sim.scan(
            x_pos,
            y_pos,
            n_jobs=1,
            progress_callback=_cb_cancel,
            cancel_check=lambda: cancel_flag["stop"],
        )

    cancel_flag["stop"] = False
    with pytest.raises(ScanCancelledError):
        sim.scan(
            x_pos,
            y_pos,
            n_jobs=2,
            progress_callback=lambda c, t, m: cancel_flag.__setitem__("stop", c >= 3),
            cancel_check=lambda: cancel_flag["stop"],
        )

    # 3. lockin_scan progress & cancellation
    li_events: list[tuple[int, int, str]] = []
    sim.lockin_scan(
        x_pos[:2],
        y_pos[:2],
        n_jobs=1,
        progress_callback=lambda c, t, m: li_events.append((c, t, m)),
    )
    assert [e[0] for e in li_events] == [1, 2, 3, 4]

    cancel_flag["stop"] = False
    with pytest.raises(ScanCancelledError):
        sim.lockin_scan(
            x_pos,
            y_pos[:2],
            n_jobs=1,
            progress_callback=lambda c, t, m: cancel_flag.__setitem__("stop", c >= 2),
            cancel_check=lambda: cancel_flag["stop"],
        )

    # 4. line_scan and iv_curve progress & cancellation
    ls_events: list[tuple[int, int, str]] = []
    sim.line_scan(
        x_pos,
        np.zeros_like(x_pos),
        progress_callback=lambda c, t, m: ls_events.append((c, t, m)),
    )
    assert [e[0] for e in ls_events] == [1, 2, 3]

    iv_events: list[tuple[int, int, str]] = []
    sim.iv_curve(
        np.array([0.0, 50.0e-6, 100.0e-6]),
        progress_callback=lambda c, t, m: iv_events.append((c, t, m)),
    )
    assert [e[0] for e in iv_events] == [1, 2, 3]

    cancel_flag["stop"] = False
    with pytest.raises(ScanCancelledError):
        sim.iv_curve(
            np.array([0.0, 50.0e-6, 100.0e-6]),
            progress_callback=lambda c, t, m: cancel_flag.__setitem__("stop", c >= 1),
            cancel_check=lambda: cancel_flag["stop"],
        )
