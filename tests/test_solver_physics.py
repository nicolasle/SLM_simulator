from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from slm_sim.constitutive import (
    LinearBolometricModel,
    MultiMaterialConstitutiveModel,
    PowerLawTwoFluidModel,
    SmoothTwoFluidModel,
    nbn_preset,
)
from slm_sim.materials import normal_metal_preset, ybco_preset
from slm_sim.geometry import SampleGeometry
from slm_sim.measurement import (
    compute_cross_section_current,
    compute_normal_fraction,
    compute_power_dissipation,
    measure_voltage,
    measure_voltage_between_points,
    verify_current_conservation,
)
from slm_sim.scanner import SLMSimulator
from slm_sim.solver import TransportSolver
from slm_sim.thermal import GaussianLaser, LorentzianLaser, UniformTemperature


def _solve_1d_smooth_field(
    I_bias: float, W: float, d: float, sigma_n: float, Jc: float, E0: float
) -> float:
    """Solve exact 1D equation I/(W*d) = sigma_n*E + Jc*E/sqrt(E^2 + E0^2) for E."""
    J_target = I_bias / (W * d)
    if J_target == 0.0:
        return 0.0
    sign = 1.0 if J_target > 0.0 else -1.0
    J_abs = abs(J_target)

    def f(E: float) -> float:
        return sigma_n * E + Jc * E / np.hypot(E, E0) - J_abs

    E_hi = max(J_abs / sigma_n, E0) + 1.0
    while f(E_hi) < 0.0:
        E_hi *= 2.0
    E_abs = brentq(f, 0.0, E_hi, xtol=1e-15, rtol=1e-15)
    return sign * E_abs


def test_exact_1d_uniform_bridge_benchmark() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.rectangular_bridge(L=12.0e-6, W=4.0e-6, L_v=8.0e-6, dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    solver = TransportSolver(geom, model)
    thermal = UniformTemperature(0.0)
    T0 = 8.0

    Jc = float(model.critical_current_density(np.array([T0]))[0])
    A = 4.0e-6 * mat.thickness
    Ic = Jc * A
    E0 = model.effective_e0()

    for frac in (0.0, 0.3, 0.8, 1.0, 1.5, 2.5, -1.5):
        I_bias = frac * Ic
        res = solver.solve_for_laser(thermal, 0.0, 0.0, T0=T0, bias_value=I_bias)
        assert res.convergence.converged
        E_exact = _solve_1d_smooth_field(I_bias, 4.0e-6, mat.thickness, mat.sigma_n, Jc, E0)
        V_exact = E_exact * 8.0e-6
        V_src_exact = E_exact * 12.0e-6
        if I_bias == 0.0:
            assert res.V_probes == 0.0
            assert res.V_source == 0.0
            assert res.convergence.iterations == 0
        else:
            assert abs(res.V_probes - V_exact) / abs(V_exact) < 1.0e-10
            assert abs(res.V_source - V_src_exact) / abs(V_src_exact) < 1.0e-10
            ev_exact = model.evaluate(np.array([E_exact]), np.array([0.0]), np.array([T0]))
            assert np.max(np.abs(res.Jsx - ev_exact.Jsx[0])) / max(abs(ev_exact.Jsx[0]), 1.0) < 1e-10
            assert np.max(np.abs(res.Jnx - ev_exact.Jnx[0])) / max(abs(ev_exact.Jnx[0]), 1.0) < 1e-10
            assert np.max(np.abs(res.Jy)) < 1e-10 * abs(ev_exact.Jx[0])

    # Sharp limit (E0 -> 0) at I = 2 * Ic
    sharp_model = SmoothTwoFluidModel(mat, e0_ratio=1.0e-5)
    sharp_solver = TransportSolver(geom, sharp_model)
    I_sharp = 2.0 * Ic
    res_sharp = sharp_solver.solve_for_laser(thermal, 0.0, 0.0, T0=T0, bias_value=I_sharp)
    assert res_sharp.convergence.converged
    V_ideal_sharp = (8.0e-6 / (A * mat.sigma_n)) * max(0.0, I_sharp - Ic)
    assert abs(res_sharp.V_probes - V_ideal_sharp) / V_ideal_sharp < 1.0e-3


def test_normal_state_ohms_law_limit() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.rectangular_bridge(L=12.0e-6, W=4.0e-6, L_v=8.0e-6, dx=0.5e-6, dy=0.5e-6)
    two_fluid = SmoothTwoFluidModel(mat)
    bolo = LinearBolometricModel(mat)

    s_tf = TransportSolver(geom, two_fluid)
    s_bl = TransportSolver(geom, bolo)
    thermal = UniformTemperature(0.0)
    T0 = 1.2 * mat.Tc
    I_bias = 100.0e-6

    r_tf = s_tf.solve_for_laser(thermal, 0.0, 0.0, T0=T0, bias_value=I_bias)
    r_bl = s_bl.solve_for_laser(thermal, 0.0, 0.0, T0=T0, bias_value=I_bias)
    assert r_tf.convergence.converged
    assert r_bl.convergence.converged
    assert np.max(r_tf.Js_mag) < 1.0e-15

    V_ohm = I_bias * mat.rho_n * 8.0e-6 / (4.0e-6 * mat.thickness)
    assert abs(r_tf.V_probes - V_ohm) / V_ohm < 1.0e-10
    assert abs(r_bl.V_probes - V_ohm) / V_ohm < 1.0e-6
    assert abs(r_tf.V_probes - r_bl.V_probes) / V_ohm < 1.0e-6

    for mode in ("current_equipotential", "current_uniform", "voltage"):
        bias_val = r_tf.V_source if mode == "voltage" else I_bias
        r_m = s_tf.solve_for_laser(thermal, 0.0, 0.0, T0=T0, bias_value=bias_val, bias_mode=mode)
        assert r_m.convergence.converged
        assert abs(r_m.V_probes - V_ohm) / V_ohm < 1.0e-10
        assert abs(r_m.I_total - I_bias) / I_bias < 1.0e-10


def test_four_wire_bridge_realism_and_spatial_selectivity() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge()
    model = SmoothTwoFluidModel(mat)
    solver = TransportSolver(geom, model)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)
    I_bias = 120.0e-6

    res = solver.solve_for_laser(thermal, x_L=0.0, y_L=0.0, T0=8.0, bias_value=I_bias)
    assert res.convergence.converged

    # (a) Current entering each transversal voltage arm across y = +W/2 is negligible (< 1e-3 * I_bias)
    iy_bridge_top = int(np.searchsorted(geom.y_nodes, 2.0e-6))
    ix_pos = np.flatnonzero((geom.x_centers > -4.5e-6) & (geom.x_centers < -3.5e-6))
    ix_neg = np.flatnonzero((geom.x_centers > 3.5e-6) & (geom.x_centers < 4.5e-6))
    I_arm_pos = abs(float(np.sum(res.Jy[iy_bridge_top, ix_pos])) * mat.thickness * geom.dx)
    I_arm_neg = abs(float(np.sum(res.Jy[iy_bridge_top, ix_neg])) * mat.thickness * geom.dx)
    assert I_arm_pos < 1.0e-3 * I_bias
    assert I_arm_neg < 1.0e-3 * I_bias

    # (b) Potential variation across each outer tap tip width is flat
    ix_pos_nodes = np.flatnonzero((geom.x_nodes >= -4.5e-6 - 1e-12) & (geom.x_nodes <= -3.5e-6 + 1e-12))
    ix_neg_nodes = np.flatnonzero((geom.x_nodes >= 3.5e-6 - 1e-12) & (geom.x_nodes <= 4.5e-6 + 1e-12))
    phi_tip_pos = res.phi[-1, ix_pos_nodes]
    phi_tip_neg = res.phi[-1, ix_neg_nodes]
    flat_tol = 1.0e-4 * abs(res.V_probes) + 1.0e-12
    assert np.std(phi_tip_pos) < flat_tol
    assert np.std(phi_tip_neg) < flat_tol

    # (c) Narrow-tap limit (w_v -> 0.4 um) converges toward ideal rectangular bridge voltage within < 5%
    geom_narrow = SampleGeometry.four_wire_bridge(tap_width=0.4e-6, dx=0.2e-6, dy=0.2e-6)
    geom_rect = SampleGeometry.rectangular_bridge(dx=0.2e-6, dy=0.2e-6)
    r_narrow = TransportSolver(geom_narrow, model).solve_for_laser(
        thermal, x_L=0.0, y_L=0.0, T0=8.0, bias_value=I_bias
    )
    r_rect = TransportSolver(geom_rect, model).solve_for_laser(
        thermal, x_L=0.0, y_L=0.0, T0=8.0, bias_value=I_bias
    )
    assert r_narrow.convergence.converged and r_rect.convergence.converged
    assert abs(r_narrow.V_probes - r_rect.V_probes) / abs(r_rect.V_probes) < 0.05

    # (d) Spatial selectivity: hotspot at x_L = +-5.2 um gives > 10x smaller dV than at x_L = 0
    # Use compact Gaussian spot so tail heating inside [-4, +4] um from x_L = +-5.2 um is small
    compact = GaussianLaser.from_hwhm(delta_T_max=4.0, hwhm=0.6e-6)
    r_dark = solver.solve_for_laser(UniformTemperature(0.0), 0.0, 0.0, T0=8.0, bias_value=I_bias)
    r_center = solver.solve_for_laser(compact, x_L=0.0, y_L=0.0, T0=8.0, bias_value=I_bias)
    r_out_l = solver.solve_for_laser(compact, x_L=-5.2e-6, y_L=0.0, T0=8.0, bias_value=I_bias)
    r_out_r = solver.solve_for_laser(compact, x_L=+5.2e-6, y_L=0.0, T0=8.0, bias_value=I_bias)
    dV_center = r_center.V_probes - r_dark.V_probes
    dV_out_l = abs(r_out_l.V_probes - r_dark.V_probes)
    dV_out_r = abs(r_out_r.V_probes - r_dark.V_probes)
    assert dV_center > 10.0 * dV_out_l
    assert dV_center > 10.0 * dV_out_r


def test_kirchhoff_current_conservation_asymmetric_hotspot() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge()
    model = SmoothTwoFluidModel(mat)
    solver = TransportSolver(geom, model)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)
    I_bias = 120.0e-6

    res = solver.solve_for_laser(thermal, x_L=0.0, y_L=1.0e-6, T0=8.0, bias_value=I_bias)
    assert res.convergence.converged

    i_src = float(res.meta["I_source_fem"])
    i_drn = float(res.meta["I_drain_fem"])
    assert abs(i_src - I_bias) / I_bias < 1.0e-9
    assert abs(i_drn - I_bias) / I_bias < 1.0e-9

    x_interior = geom.x_centers[
        (np.abs(geom.x_centers) < 3.2e-6) | (np.abs(geom.x_centers) > 4.8e-6)
    ]
    _, max_err_interior = verify_current_conservation(geom, res, x_positions=x_interior)
    assert max_err_interior < 0.02

    _, max_err_all = verify_current_conservation(geom, res)
    assert max_err_all < 0.03

    assert np.all(np.isnan(res.T[~geom.mask]))
    assert np.all(np.isnan(res.Jx[~geom.mask]))
    assert np.all(np.isfinite(res.Jx[geom.mask]))
    assert np.isclose(measure_voltage(geom, res.phi), res.V_probes)
    assert np.isfinite(compute_power_dissipation(geom, res))
    nf = compute_normal_fraction(res)
    assert np.all(np.isnan(nf[~geom.mask]))
    assert np.isfinite(measure_voltage_between_points(geom, res, (-4e-6, 0.0), (4e-6, 0.0)))
    assert np.isfinite(compute_cross_section_current(geom, res, 0.0))


def test_symmetry_and_invariance() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(tap_side="both", dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    solver = TransportSolver(geom, model)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)
    I_bias = 120.0e-6

    r_pos_i = solver.solve_for_laser(thermal, x_L=1.2e-6, y_L=0.7e-6, T0=8.0, bias_value=I_bias)
    r_neg_i = solver.solve_for_laser(thermal, x_L=1.2e-6, y_L=0.7e-6, T0=8.0, bias_value=-I_bias)
    assert r_pos_i.convergence.converged and r_neg_i.convergence.converged
    assert abs(r_neg_i.V_probes + r_pos_i.V_probes) / abs(r_pos_i.V_probes) < 1.0e-10

    # Mirror across x = 0
    r_mir_x = solver.solve_for_laser(thermal, x_L=-1.2e-6, y_L=0.7e-6, T0=8.0, bias_value=I_bias)
    assert r_mir_x.convergence.converged
    assert abs(r_mir_x.V_probes - r_pos_i.V_probes) / abs(r_pos_i.V_probes) < 1.0e-8

    # Mirror across y = 0 on tap_side="both" symmetric mask:
    # top probes at +y_L match bottom probes at -y_L, and Jy mirrors as Jy(x, -y) = -Jy(x, y)
    r_mir_y = solver.solve_for_laser(thermal, x_L=1.2e-6, y_L=-0.7e-6, T0=8.0, bias_value=I_bias)
    assert r_mir_y.convergence.converged
    v_top_pos = r_pos_i.V_probes
    v_bot_mir = r_mir_y.probe_potentials["V_bottom_pos"] - r_mir_y.probe_potentials["V_bottom_neg"]
    assert abs(v_bot_mir - v_top_pos) / abs(v_top_pos) < 1.0e-8
    jy_top = r_pos_i.Jy[geom.mask]
    jy_bot = r_mir_y.Jy[::-1, :][geom.mask]
    assert np.max(np.abs(jy_top + jy_bot)) / max(float(np.max(np.abs(jy_top))), 1.0) < 1.0e-8

    # At y_L = 0, top and bottom probe voltages are identical and Jy is antisymmetric in y
    r_y0 = solver.solve_for_laser(thermal, x_L=1.2e-6, y_L=0.0, T0=8.0, bias_value=I_bias)
    assert r_y0.convergence.converged
    v_y0_bot = r_y0.probe_potentials["V_bottom_pos"] - r_y0.probe_potentials["V_bottom_neg"]
    assert abs(v_y0_bot - r_y0.V_probes) / abs(r_y0.V_probes) < 1.0e-8


def test_hotspot_current_rerouting_and_ic_threshold() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge()
    model = SmoothTwoFluidModel(mat)
    solver = TransportSolver(geom, model)
    thermal = GaussianLaser.from_hwhm(delta_T_max=4.0, hwhm=0.8e-6)
    T0 = 8.0

    Jc_dark = float(model.critical_current_density(np.array([T0]))[0])
    Ic_dark = Jc_dark * 4.0e-6 * mat.thickness  # ~178.9 uA
    I_low = 0.30 * Ic_dark  # < 0.4 * Ic_dark
    I_high = 0.85 * Ic_dark  # > reduced cross-sectional Ic

    r_dark_low = solver.solve_for_laser(UniformTemperature(0.0), 0.0, 0.0, T0=T0, bias_value=I_low)
    r_hot_low = solver.solve_for_laser(thermal, x_L=0.0, y_L=1.0e-6, T0=T0, bias_value=I_low)
    r_hot_high = solver.solve_for_laser(thermal, x_L=0.0, y_L=1.0e-6, T0=T0, bias_value=I_high)

    assert r_dark_low.convergence.converged
    assert r_hot_low.convergence.converged
    assert r_hot_high.convergence.converged

    # Current visibly diverts around the hot core (0, +1.0 um) into the colder lower half (0, -1.0 um)
    ix_0 = int(np.argmin(np.abs(geom.x_centers - 0.0)))
    iy_hot = int(np.argmin(np.abs(geom.y_centers - 1.0e-6)))
    iy_cold = int(np.argmin(np.abs(geom.y_centers - (-1.0e-6))))
    assert r_hot_low.J_mag[iy_hot, ix_0] < r_hot_low.J_mag[iy_cold, ix_0]

    # At I_low < 0.4 * Ic_dark, V remains near subcritical baseline and rises sharply once > reduced Ic
    assert r_hot_low.V_probes < 3.0 * r_dark_low.V_probes
    assert r_hot_high.V_probes > 10.0 * r_hot_low.V_probes


def test_mesh_e0_convergence_and_defect_sensitivity() -> None:
    mat = nbn_preset()
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)
    I_bias = 120.0e-6
    T0 = 8.0

    # Mesh refinement on exact nested grids: h = 0.5 -> 0.25 -> 0.125 um (4-wire)
    v_mesh_4w: list[float] = []
    for h in (0.5e-6, 0.25e-6, 0.125e-6):
        g = SampleGeometry.four_wire_bridge(dx=h, dy=h)
        r = TransportSolver(g, SmoothTwoFluidModel(mat)).solve_for_laser(
            thermal, x_L=0.0, y_L=0.5e-6, T0=T0, bias_value=I_bias
        )
        assert r.convergence.converged
        v_mesh_4w.append(r.V_probes)
    assert abs(v_mesh_4w[1] - v_mesh_4w[2]) < abs(v_mesh_4w[0] - v_mesh_4w[1])

    # Mesh refinement h = 0.4 -> 0.2 -> 0.1 um on rectangular bridge
    v_mesh_rect: list[float] = []
    for h in (0.4e-6, 0.2e-6, 0.1e-6):
        g = SampleGeometry.rectangular_bridge(dx=h, dy=h)
        r = TransportSolver(g, SmoothTwoFluidModel(mat)).solve_for_laser(
            thermal, x_L=0.0, y_L=0.5e-6, T0=T0, bias_value=I_bias
        )
        assert r.convergence.converged
        v_mesh_rect.append(r.V_probes)
    assert abs(v_mesh_rect[1] - v_mesh_rect[2]) < abs(v_mesh_rect[0] - v_mesh_rect[1])

    # E0 regularization reduction: 1e-2 -> 1e-3 -> 1e-4
    g_coarse = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    v_e0: list[float] = []
    for ratio in (1.0e-2, 1.0e-3, 1.0e-4):
        m = SmoothTwoFluidModel(mat, e0_ratio=ratio)
        r = TransportSolver(g_coarse, m).solve_for_laser(
            thermal, x_L=0.0, y_L=0.5e-6, T0=T0, bias_value=I_bias
        )
        assert r.convergence.converged
        v_e0.append(r.V_probes)
    assert abs(v_e0[1] - v_e0[2]) < abs(v_e0[0] - v_e0[1])

    # Spatial defect sensitivity: SLM scan peak aligns over low-Jc0 defect
    x_def, y_def = -1.5e-6, 0.0
    g_def = SampleGeometry.four_wire_bridge(W=2.0e-6, dx=0.5e-6, dy=0.5e-6).with_defect(
        x_center=x_def,
        y_center=y_def,
        radius=1.0e-6,
        Jc0_factor=0.25,
        base_Jc0=mat.Jc0,
    )
    gentle_laser = GaussianLaser.from_hwhm(delta_T_max=0.8, hwhm=1.0e-6)
    sim_def = SLMSimulator(g_def, gentle_laser, SmoothTwoFluidModel(mat), T0=8.0, I_bias=22.0e-6)
    xs = np.linspace(-3.0e-6, 3.0e-6, 13)
    ys = np.linspace(-1.0e-6, 1.0e-6, 5)
    scan = sim_def.scan(xs, ys)
    assert np.all(scan.converged_map)
    iy_pk, ix_pk = np.unravel_index(np.argmax(scan.delta_V_map), scan.delta_V_map.shape)
    assert abs(xs[ix_pk] - x_def) <= 0.5e-6
    assert abs(ys[iy_pk] - y_def) <= 0.5e-6


def test_edge_cases_and_power_law_solver() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)

    # Laser far outside bridge bounding box & delta_T_max == 0
    s = TransportSolver(geom, SmoothTwoFluidModel(mat))
    r_far = s.solve_for_laser(
        GaussianLaser.from_hwhm(delta_T_max=5.0, hwhm=1.0e-6),
        x_L=50.0e-6,
        y_L=50.0e-6,
        T0=8.0,
        bias_value=100.0e-6,
    )
    r_zero_dt = s.solve_for_laser(
        LorentzianLaser(delta_T_max=0.0, radius=1.0e-6),
        x_L=0.0,
        y_L=0.0,
        T0=8.0,
        bias_value=100.0e-6,
    )
    assert r_far.convergence.converged and r_zero_dt.convergence.converged
    assert abs(r_far.V_probes - r_zero_dt.V_probes) / abs(r_zero_dt.V_probes) < 1.0e-12

    # PowerLawTwoFluidModel solve (explicit and default stiff parameters)
    pl_model = PowerLawTwoFluidModel(mat, n=8.0, ec=1.0e-2, e0=1.0e-4)
    s_pl = TransportSolver(geom, pl_model)
    r_pl = s_pl.solve_for_laser(
        LorentzianLaser(delta_T_max=3.5, radius=1.2e-6),
        x_L=0.0,
        y_L=0.0,
        T0=8.0,
        bias_value=140.0e-6,
    )
    assert r_pl.convergence.converged
    assert r_pl.V_probes > 0.0


def test_power_law_default_stiff_and_bias_modes() -> None:
    """Regression test: default PowerLawTwoFluidModel (ec=1e-4, e0=1e-7) converges across bias modes and signs."""
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    pl_def = PowerLawTwoFluidModel(mat)
    solver = TransportSolver(geom, pl_def)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)

    for bias in (0.0, 50.0e-6, 120.0e-6, 200.0e-6):
        rp = solver.solve_for_laser(thermal, 0.0, 0.0, T0=8.0, bias_value=bias)
        rn = solver.solve_for_laser(thermal, 0.0, 0.0, T0=8.0, bias_value=-bias)
        assert rp.convergence.converged and rn.convergence.converged
        if bias == 0.0:
            assert rp.V_probes == 0.0 and rp.convergence.iterations == 0
        else:
            assert rp.V_probes > 0.0
            assert abs(rp.V_probes + rn.V_probes) / abs(rp.V_probes) < 1.0e-10

    for mode, val in (("current_uniform", 200.0e-6), ("voltage", 1.0e-3)):
        rp = solver.solve_for_laser(thermal, 0.0, 0.0, T0=8.0, bias_value=val, bias_mode=mode)
        rn = solver.solve_for_laser(thermal, 0.0, 0.0, T0=8.0, bias_value=-val, bias_mode=mode)
        assert rp.convergence.converged and rn.convergence.converged
        assert rp.bias_mode == mode
        assert abs(rp.V_probes + rn.V_probes) / abs(rp.V_probes) < 1.0e-10


def test_tap_sides_and_bias_modes_four_wire() -> None:
    """Verify tap_side='bottom'/'both' and bias_mode='voltage'/'current_uniform' on 4-wire bridge."""
    mat = nbn_preset()
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)

    for side in ("bottom", "both"):
        g = SampleGeometry.four_wire_bridge(tap_side=side, dx=0.5e-6, dy=0.5e-6)
        solver = TransportSolver(g, model)
        for mode, val in (
            ("current_equipotential", 120.0e-6),
            ("current_uniform", 120.0e-6),
            ("voltage", 2.0e-3),
        ):
            rp = solver.solve_for_laser(thermal, 0.2e-6, 0.0, T0=8.0, bias_value=val, bias_mode=mode)
            rn = solver.solve_for_laser(thermal, 0.2e-6, 0.0, T0=8.0, bias_value=-val, bias_mode=mode)
            assert rp.convergence.converged and rn.convergence.converged
            assert abs(rp.V_probes + rn.V_probes) / abs(rp.V_probes) < 1.0e-10
            _, cons_err = verify_current_conservation(g, rp)
            assert cons_err < 0.03
            if side == "both":
                v_bot = rp.probe_potentials["V_bottom_pos"] - rp.probe_potentials["V_bottom_neg"]
                assert abs(v_bot - rp.V_probes) / abs(rp.V_probes) < 1.0e-8


def test_tc_defect_localization_square_shape() -> None:
    """Verify SLM scan peak aligns over an off-center Tc-suppression square defect."""
    mat = nbn_preset()
    x_def = 1.5e-6
    g_def = SampleGeometry.four_wire_bridge(W=2.0e-6, dx=0.5e-6, dy=0.5e-6).with_defect(
        x_center=x_def,
        y_center=0.0,
        radius=1.0e-6,
        Jc0_factor=1.0,
        Tc_factor=0.88,
        base_Tc=mat.Tc,
        shape="square",
    )
    laser = GaussianLaser.from_hwhm(delta_T_max=0.8, hwhm=1.0e-6)
    sim = SLMSimulator(g_def, laser, SmoothTwoFluidModel(mat), T0=8.0, I_bias=25.0e-6)
    xs = np.linspace(-3.0e-6, 3.0e-6, 13)
    ys = np.linspace(-1.0e-6, 1.0e-6, 5)
    scan = sim.scan(xs, ys)
    assert np.all(scan.converged_map)
    iy_pk, ix_pk = np.unravel_index(np.argmax(scan.delta_V_map), scan.delta_V_map.shape)
    assert abs(xs[ix_pk] - x_def) <= 0.5e-6
    assert abs(ys[iy_pk]) <= 0.5e-6


def test_multimaterial_bridge_constitutive_laws_and_normal_pad() -> None:
    """Verify multi-material TransportSolver combining SmoothTwoFluid ('gl'), PowerLawTwoFluid ('bardeen'), and normal-metal pad."""
    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    ny, nx = geom.mask.shape
    xc, _ = np.meshgrid(geom.x_centers, geom.y_centers, indexing="xy")

    # Left pad (x < -4.5 um): normal metal; center-left (-4.5 <= x < 0): SmoothTwoFluid ('gl');
    # center-right (x >= 0): PowerLawTwoFluid ('bardeen')
    mat_sc1 = nbn_preset(jc_scaling="gl")
    mat_sc2 = ybco_preset(Tc=12.0, Jc0=1.2e10, rho_n=8.0e-7, jc_scaling="bardeen")
    mat_nm = normal_metal_preset()

    m0 = SmoothTwoFluidModel(mat_sc1, e0=5.0)
    m1 = PowerLawTwoFluidModel(mat_sc2, n=8.0, ec=1.0e-3, e0=1.0e-3)
    m2 = SmoothTwoFluidModel(mat_nm)
    mm = MultiMaterialConstitutiveModel({0: m0, 1: m1, 2: m2})

    pad_mask = xc < -4.5e-6
    right_mask = xc >= 0.0
    mat_id_map = np.where(pad_mask, 2, np.where(right_mask, 1, 0)).astype(np.intp)
    jc_scaling_map = np.where(right_mask, "bardeen", "gl")
    e0_map = np.where(pad_mask, 1.0, np.where(right_mask, 1.0e-3, 5.0))
    jc_exp_map = np.where(right_mask, 1.5, 1.7)

    geom_mm = geom.with_inhomogeneity(
        Tc_map=np.where(pad_mask, mat_nm.Tc, np.where(right_mask, mat_sc2.Tc, mat_sc1.Tc)),
        Jc0_map=np.where(pad_mask, 0.0, np.where(right_mask, mat_sc2.Jc0, mat_sc1.Jc0)),
        rho_n_map=np.where(pad_mask, mat_nm.rho_n, np.where(right_mask, mat_sc2.rho_n, mat_sc1.rho_n)),
        thickness_map=np.where(
            pad_mask, mat_nm.thickness, np.where(right_mask, mat_sc2.thickness, mat_sc1.thickness)
        ),
        e0_map=e0_map,
        jc_scaling_map=jc_scaling_map,
        jc_exponent_map=jc_exp_map,
        material_id_map=mat_id_map,
    )

    solver = TransportSolver(geom_mm, mm)
    thermal = LorentzianLaser(delta_T_max=2.5, radius=1.2e-6)
    I_bias = 80.0e-6
    res = solver.solve_for_laser(thermal, x_L=1.0e-6, y_L=0.0, T0=8.0, bias_value=I_bias)
    assert res.convergence.converged
    assert np.all(np.isfinite(res.Jx[geom_mm.mask]))
    assert float(np.max(res.Js_mag[pad_mask & geom_mm.mask])) == pytest.approx(0.0, abs=1e-12)
    assert float(np.mean(res.Js_mag[(~pad_mask) & geom_mm.mask])) > 0.0

    _, max_err = verify_current_conservation(geom_mm, res)
    assert max_err < 0.03


def test_continuation_activates_when_base_material_has_jc0_zero() -> None:
    """Ensure continuation runs and converges tightly even when nominal base material has Jc0=0."""
    geom = SampleGeometry.rectangular_bridge(L=12.0e-6, W=4.0e-6, L_v=8.0e-6, dx=0.5e-6, dy=0.5e-6)
    xc, _ = np.meshgrid(geom.x_centers, geom.y_centers, indexing="xy")
    sc_region = np.abs(xc) <= 3.0e-6

    nm_base = normal_metal_preset()
    nbn = nbn_preset()
    # Very stiff E0 in the superconducting region requires continuation from high E0
    e0_stiff = 1.0e-5 * nbn.characteristic_field  # 0.1 V/m << 0.05 * 1e4 = 500 V/m
    geom_nm_base = geom.with_inhomogeneity(
        Tc_map=np.where(sc_region, nbn.Tc, nm_base.Tc),
        Jc0_map=np.where(sc_region, nbn.Jc0, 0.0),
        rho_n_map=np.where(sc_region, nbn.rho_n, nm_base.rho_n),
        thickness_map=np.where(sc_region, nbn.thickness, nm_base.thickness),
        e0_map=np.where(sc_region, e0_stiff, 1.0),
    )

    model_nm_base = SmoothTwoFluidModel(nm_base)
    solver = TransportSolver(geom_nm_base, model_nm_base)
    res = solver.solve_for_laser(
        LorentzianLaser(delta_T_max=2.0, radius=1.0e-6),
        x_L=0.0,
        y_L=0.0,
        T0=8.0,
        bias_value=140.0e-6,
    )
    assert res.convergence.converged
    assert res.convergence.continuation_stages > 1
    assert res.convergence.residual_rel < 1.0e-7
    assert float(np.max(res.Js_mag[(~sc_region) & geom_nm_base.mask])) == pytest.approx(0.0, abs=1e-12)
    assert float(np.mean(res.Js_mag[sc_region & geom_nm_base.mask])) > 0.0
    _, max_err = verify_current_conservation(geom_nm_base, res)
    assert max_err < 0.02
