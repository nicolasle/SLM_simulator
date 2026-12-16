from __future__ import annotations

import math
import pickle
import numpy as np
import pytest

from slm_sim import (
    LorentzianLaser,
    MaterialParameters,
    PowerLawTwoFluidModel,
    ProbeSpec,
    SLMSimulator,
    SampleGeometry,
    ScreeningConfig,
    ScreeningSolver,
    SmoothTwoFluidModel,
    get_material,
    verify_current_conservation,
)


def _ybco_screening_setup():
    geom = SampleGeometry.four_wire_bridge(
        L=16.0e-6,
        W=10.0e-6,
        L_v=10.0e-6,
        tap_width=1.0e-6,
        tap_length=3.0e-6,
        dx=0.5e-6,
        dy=0.5e-6,
    )
    ybco = get_material("ybco", thickness=200.0e-9)
    model = SmoothTwoFluidModel(ybco, e0_ratio=1.0e-5)
    laser = LorentzianLaser(delta_T_max=2.1, radius=0.8e-6)
    return geom, ybco, model, laser


def test_screening_config_and_validation_errors() -> None:
    with pytest.raises(ValueError, match="tau_ratio"):
        ScreeningConfig(tau_ratio=0.0)
    with pytest.raises(ValueError, match="reference_t_ratio"):
        ScreeningConfig(reference_t_ratio=1.0)

    geom = SampleGeometry.rectangular_bridge(dx=0.5e-6, dy=0.5e-6)
    mat_no_lam = MaterialParameters(Tc=10.0, rho_n=1.0e-6, Jc0=1.0e10, thickness=50.0e-9)
    with pytest.raises(ValueError, match="lambda0"):
        ScreeningSolver(geom, SmoothTwoFluidModel(mat_no_lam))

    with pytest.raises(NotImplementedError):
        ScreeningSolver(geom, PowerLawTwoFluidModel("ybco"))

    ybco = get_material("ybco")
    solver = ScreeningSolver(geom, SmoothTwoFluidModel(ybco))
    T_g = np.full((solver.mesh.n_active_cells, 4), 85.0)
    with pytest.raises(ValueError, match="current-bias"):
        solver.solve(T_g, bias_value=1.0e-3, bias_mode="voltage")

    # Reject non-simply-connected hole in mask
    mask_hole = np.ones((8, 12), dtype=bool)
    mask_hole[3:5, 5:7] = False
    src = np.zeros((9, 13), dtype=bool)
    drn = np.zeros((9, 13), dtype=bool)
    src[:, 0] = True
    drn[:, -1] = True
    x_n = np.linspace(-3e-6, 3e-6, 13)
    y_n = np.linspace(-2e-6, 2e-6, 9)
    geom_hole = SampleGeometry.from_mask(
        x_n,
        y_n,
        mask_hole,
        src,
        drn,
        ProbeSpec("V+", "point", -2.0e-6, 0.0),
        ProbeSpec("V-", "point", 2.0e-6, 0.0),
    )
    with pytest.raises(ValueError, match="simply-connected"):
        ScreeningSolver(geom_hole, SmoothTwoFluidModel(ybco))

    with pytest.raises(ValueError, match="max_dense_nodes"):
        ScreeningSolver(
            geom,
            SmoothTwoFluidModel(ybco),
            ScreeningConfig(max_dense_nodes=geom.active_cell_count),
        )


def test_edge_crowding_ybco_vs_unscreened_and_nbn() -> None:
    geom, _, model, laser = _ybco_screening_setup()
    T0 = 87.8
    I_bias = 100.0e-6

    sim_scr = SLMSimulator(geom, laser, model, T0=T0, I_bias=I_bias, screening=True)
    sim_un = SLMSimulator(geom, laser, model, T0=T0, I_bias=I_bias, screening=False)
    assert sim_scr.screening_enabled is True
    assert sim_un.screening_enabled is False

    res_scr = sim_scr.dark_state()
    res_un = sim_un.dark_state()
    assert res_scr.convergence.converged
    assert res_scr.V_probes < 1.0e-5

    ix_mid = int(np.argmin(np.abs(geom.x_centers)))
    col_mask = geom.mask[:, ix_mid]
    jx_scr = res_scr.Jx[col_mask, ix_mid]
    jx_un = res_un.Jx[col_mask, ix_mid]

    ratio_scr = float(jx_scr[0] / jx_scr[jx_scr.size // 2])
    ratio_scr_top = float(jx_scr[-1] / jx_scr[jx_scr.size // 2])
    ratio_un = float(jx_un[0] / jx_un[jx_un.size // 2])

    assert ratio_scr > 1.35
    assert ratio_scr_top == pytest.approx(ratio_scr, rel=0.05)
    assert ratio_un < 1.05

    # Narrow/high-Lambda NbN shows much weaker screening than wide YBCO
    geom_nbn = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    sim_nbn = SLMSimulator(geom_nbn, laser, "nbn", T0=8.0, I_bias=50.0e-6, screening=True)
    res_nbn = sim_nbn.dark_state()
    ix_nbn = int(np.argmin(np.abs(geom_nbn.x_centers)))
    jx_nbn = res_nbn.Jx[geom_nbn.mask[:, ix_nbn], ix_nbn]
    ratio_nbn = float(jx_nbn[0] / jx_nbn[jx_nbn.size // 2])
    assert ratio_nbn < ratio_scr


def test_ybco_edge_rail_slm_response_and_conservation() -> None:
    geom, ybco, model, laser = _ybco_screening_setup()
    T0 = 87.8
    I_bias = 100.0e-6
    sim = SLMSimulator(geom, laser, model, T0=T0, I_bias=I_bias, screening=True)

    dark = sim.dark_state()
    center = sim.evaluate(0.0, 0.0)
    edge = sim.evaluate(0.0, 4.0e-6)

    assert center.convergence.converged and edge.convergence.converged
    dV_center = center.V_probes - dark.V_probes
    dV_edge = edge.V_probes - dark.V_probes
    assert dV_edge > 2.0 * dV_center

    # Current conservation across interior columns
    x_cols = np.linspace(-3.5e-6, 3.5e-6, 8)
    _, max_err = verify_current_conservation(geom, edge, x_positions=x_cols)
    assert max_err < 0.02

    # Zero net current into transversal voltage arms (exact stream-function conservation)
    tap_rows = np.flatnonzero(geom.y_centers > 5.0e-6)
    for iy in tap_rows:
        left_cols = geom.mask[iy, :] & (geom.x_centers < 0.0)
        right_cols = geom.mask[iy, :] & (geom.x_centers > 0.0)
        net_left = float(np.sum(edge.Jy[iy, left_cols]) * geom.dx * ybco.thickness)
        net_right = float(np.sum(edge.Jy[iy, right_cols]) * geom.dx * ybco.thickness)
        assert abs(net_left) < 1.0e-12 * I_bias
        assert abs(net_right) < 1.0e-12 * I_bias

    # Outer tap tips carry negligible circulating current relative to main bridge
    mean_jy_tip = float(np.mean(np.abs(edge.Jy[-1, geom.mask[-1, :]])))
    mean_jx_main = float(np.mean(np.abs(edge.Jx[geom.y_centers < 5.0e-6, :])))
    assert mean_jy_tip < 0.05 * mean_jx_main


def test_screening_symmetry_odd_bias_and_zero_bias() -> None:
    geom = SampleGeometry.four_wire_bridge(
        L=12.0e-6,
        W=8.0e-6,
        L_v=8.0e-6,
        tap_width=1.0e-6,
        tap_length=2.0e-6,
        tap_side="both",
        dx=0.5e-6,
        dy=0.5e-6,
    )
    ybco = get_material("ybco", thickness=200.0e-9)
    model = SmoothTwoFluidModel(ybco, e0_ratio=1.0e-5)
    laser = LorentzianLaser(delta_T_max=2.2, radius=1.0e-6)
    sim = SLMSimulator(geom, laser, model, T0=87.8, I_bias=100.0e-6, screening=True)

    r_zero = sim.evaluate(0.0, 2.5e-6, I_bias=0.0)
    assert r_zero.convergence.converged
    assert r_zero.convergence.iterations == 0
    assert r_zero.V_probes == 0.0

    r_pos = sim.evaluate(0.0, 2.5e-6, I_bias=100.0e-6)
    r_neg = sim.evaluate(0.0, 2.5e-6, I_bias=-100.0e-6)
    assert r_neg.V_probes == pytest.approx(-r_pos.V_probes, rel=1e-9, abs=1e-12)

    # Exact mirror symmetry on top/bottom symmetric bridge: V_top(+yL) == V_bottom(-yL)
    r_mir = sim.evaluate(0.0, -2.5e-6, I_bias=100.0e-6)
    v_bot_mir = r_mir.probe_potentials["V_bottom_pos"] - r_mir.probe_potentials["V_bottom_neg"]
    assert v_bot_mir == pytest.approx(r_pos.V_probes, rel=1e-8, abs=1e-12)
    # Also check centered hotspot gives identical top and bottom 4-wire voltages
    r_ctr = sim.evaluate(0.0, 0.0, I_bias=100.0e-6)
    v_bot_ctr = r_ctr.probe_potentials["V_bottom_pos"] - r_ctr.probe_potentials["V_bottom_neg"]
    assert v_bot_ctr == pytest.approx(r_ctr.V_probes, rel=1e-8, abs=1e-12)


def test_screening_normal_state_ohms_law() -> None:
    geom = SampleGeometry.rectangular_bridge(L=16.0e-6, W=10.0e-6, L_v=10.0e-6, dx=0.5e-6, dy=0.5e-6)
    ybco = get_material("ybco", thickness=200.0e-9)
    model = SmoothTwoFluidModel(ybco, e0_ratio=1.0e-5)
    laser = LorentzianLaser(delta_T_max=0.0, radius=1.0e-6)
    I_bias = 100.0e-6
    sim = SLMSimulator(geom, laser, model, T0=95.0, I_bias=I_bias, screening=True)

    res = sim.evaluate(0.0, 0.0)
    assert res.convergence.converged
    assert float(np.nanmax(res.Js_mag)) == pytest.approx(0.0, abs=1e-12)

    R_expected = ybco.sheet_resistance * (10.0e-6 / 10.0e-6)
    V_expected = I_bias * R_expected
    assert res.V_probes == pytest.approx(V_expected, rel=0.02)


def test_screening_scan_warm_start_parallel_and_pickle() -> None:
    geom, _, model, laser = _ybco_screening_setup()
    sim = SLMSimulator(geom, laser, model, T0=87.8, I_bias=100.0e-6, screening=True)

    sim_unp = pickle.loads(pickle.dumps(sim))
    x_scan = np.array([-3.0e-6, 0.0, 3.0e-6])
    y_scan = np.array([-3.5e-6, 0.0, 3.5e-6])

    sc_warm = sim_unp.scan(x_scan, y_scan, warm_start=True, n_jobs=1)
    sc_cold = sim.scan(x_scan, y_scan, warm_start=False, n_jobs=1)
    sc_par = sim.scan(x_scan, y_scan, warm_start=True, n_jobs=2)

    assert np.all(sc_warm.converged_map)
    assert np.all(sc_cold.converged_map)
    assert np.all(sc_par.converged_map)
    np.testing.assert_allclose(sc_warm.V_map, sc_cold.V_map, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(sc_par.V_map, sc_warm.V_map, rtol=1e-6, atol=1e-10)


def test_screening_x_mirror_symmetry() -> None:
    geom = SampleGeometry.four_wire_bridge(
        L=16.0e-6,
        W=10.0e-6,
        L_v=10.0e-6,
        tap_width=1.0e-6,
        tap_length=3.0e-6,
        tap_side="top",
        dx=0.5e-6,
        dy=0.5e-6,
    )
    ybco = get_material("ybco", thickness=200.0e-9)
    model = SmoothTwoFluidModel(ybco, e0_ratio=1.0e-5)
    laser = LorentzianLaser(delta_T_max=2.1, radius=0.8e-6)
    sim = SLMSimulator(geom, laser, model, T0=88.0, I_bias=100.0e-6, screening=True)

    for x_L, y_L in ((4.0e-6, 4.5e-6), (2.0e-6, 0.0)):
        r_left = sim.evaluate(-x_L, y_L, bias_mode="current_equipotential")
        r_right = sim.evaluate(+x_L, y_L, bias_mode="current_equipotential")
        assert r_left.convergence.converged
        assert r_right.convergence.converged
        assert r_left.V_probes == pytest.approx(r_right.V_probes, rel=1e-8, abs=1e-12)


def test_multimaterial_lambda0_map_and_normal_metal_screening() -> None:
    geom = SampleGeometry.rectangular_bridge(
        L=16.0e-6, W=10.0e-6, L_v=10.0e-6, dx=0.5e-6, dy=0.5e-6
    )
    ny, nx = geom.mask.shape
    xc_grid, _ = np.meshgrid(geom.x_centers, geom.y_centers, indexing="xy")
    left_half = xc_grid < 0.0

    # Validation: inf in lambda0_map requires Jc0_map == 0.0
    bad_lam = np.full((ny, nx), 150.0e-9)
    bad_lam[0, 0] = np.inf
    with pytest.raises(ValueError, match="lambda0_map"):
        geom.with_inhomogeneity(lambda0_map=bad_lam)

    # 1. Two-region superconductor: left half high-lambda0 (weak screening), right half low-lambda0 (strong edge crowding)
    # Also verify constitutive.material.lambda0=None is allowed when lambda0_map is provided.
    lam0_map = np.where(left_half, 1.5e-6, 120.0e-9)
    tc_map = np.where(left_half, 90.0, 90.0)
    jc0_map = np.full((ny, nx), 3.0e10)
    rho_map = np.full((ny, nx), 1.0e-6)
    d_map = np.full((ny, nx), 200.0e-9)
    geom_two = geom.with_inhomogeneity(
        Tc_map=tc_map,
        Jc0_map=jc0_map,
        rho_n_map=rho_map,
        thickness_map=d_map,
        lambda0_map=lam0_map,
    )

    mat_no_lam = MaterialParameters(Tc=90.0, rho_n=1.0e-6, Jc0=3.0e10, thickness=200.0e-9)
    model_two = SmoothTwoFluidModel(mat_no_lam, e0_ratio=1.0e-5)
    sim_two = SLMSimulator(
        geom_two, LorentzianLaser(delta_T_max=0.0, radius=1.0e-6), model_two, T0=87.8, I_bias=100.0e-6, screening=True
    )
    res_two = sim_two.dark_state()
    assert res_two.convergence.converged
    assert np.all(np.isfinite(res_two.Jx[geom_two.mask]))
    _, cons_err = verify_current_conservation(geom_two, res_two)
    assert cons_err < 0.02

    # Uniform low-lambda0 reference for comparison
    geom_unif = geom.with_inhomogeneity(
        Tc_map=tc_map,
        Jc0_map=jc0_map,
        rho_n_map=rho_map,
        thickness_map=d_map,
        lambda0_map=np.full((ny, nx), 120.0e-9),
    )
    sim_unif = SLMSimulator(
        geom_unif, LorentzianLaser(delta_T_max=0.0, radius=1.0e-6), model_two, T0=87.8, I_bias=100.0e-6, screening=True
    )
    res_unif = sim_unif.dark_state()
    assert res_unif.convergence.converged

    ix_left = int(np.argmin(np.abs(geom.x_centers - (-4.0e-6))))
    ix_right = int(np.argmin(np.abs(geom.x_centers - (+4.0e-6))))
    jx_left = res_two.Jx[geom.mask[:, ix_left], ix_left]
    jx_right = res_two.Jx[geom.mask[:, ix_right], ix_right]
    ratio_left = float(jx_left[0] / jx_left[jx_left.size // 2])
    ratio_right = float(jx_right[0] / jx_right[jx_right.size // 2])
    # Low-lambda0 right half has much stronger edge crowding than high-lambda0 left half
    assert ratio_right > 1.2 * ratio_left
    assert not np.allclose(res_two.Jx[geom.mask], res_unif.Jx[geom.mask], rtol=1e-2)

    # 2. Superconductor + normal-metal region (Jc0_map = 0.0, lambda0_map = np.inf)
    ybco = get_material("ybco", thickness=200.0e-9)
    normal_strip = np.abs(xc_grid) < 1.5e-6
    jc0_sc_nm = np.where(normal_strip, 0.0, ybco.Jc0)
    lam0_sc_nm = np.where(normal_strip, np.inf, ybco.lambda0)
    rho_sc_nm = np.where(normal_strip, 2.0e-7, ybco.rho_n)
    geom_sc_nm = geom.with_inhomogeneity(
        Jc0_map=jc0_sc_nm,
        lambda0_map=lam0_sc_nm,
        rho_n_map=rho_sc_nm,
    )
    sim_sc_nm = SLMSimulator(
        geom_sc_nm,
        LorentzianLaser(delta_T_max=0.0, radius=1.0e-6),
        SmoothTwoFluidModel(ybco, e0_ratio=1.0e-5),
        T0=87.8,
        I_bias=100.0e-6,
        screening=True,
    )
    res_sc_nm = sim_sc_nm.dark_state()
    assert res_sc_nm.convergence.converged
    assert np.all(np.isfinite(res_sc_nm.Jx[geom_sc_nm.mask]))
    assert np.all(np.isfinite(res_sc_nm.phi[np.isfinite(res_sc_nm.phi)]))
    assert float(np.max(res_sc_nm.Js_mag[normal_strip & geom_sc_nm.mask])) == pytest.approx(0.0, abs=1e-12)
    assert float(np.mean(res_sc_nm.Js_mag[(~normal_strip) & geom_sc_nm.mask])) > 0.0
    _, cons_err_nm = verify_current_conservation(geom_sc_nm, res_sc_nm)
    assert cons_err_nm < 0.02
