from __future__ import annotations

import numpy as np
import pytest

from slm_sim.constitutive import (
    ConstitutiveModel,
    LinearBolometricModel,
    MultiMaterialConstitutiveModel,
    PowerLawTwoFluidModel,
    SmoothTwoFluidModel,
    nb_preset,
    nbn_preset,
    ybco_preset,
)
from slm_sim.materials import normal_metal_preset
from slm_sim.types import MaterialParameters


def test_presets_and_jc_scalings() -> None:
    nbn = nbn_preset()
    assert nbn.Tc == 10.0
    assert nbn.sheet_resistance == pytest.approx(20.0)
    assert nbn.characteristic_field == pytest.approx(1.0e4)

    nb = nb_preset()
    assert nb.Tc == 9.0
    assert nb.sheet_resistance == pytest.approx(2.0)

    ybco = ybco_preset()
    assert ybco.Tc == 90.0
    assert ybco.sheet_resistance == pytest.approx(10.0)

    m = SmoothTwoFluidModel(nbn)
    assert isinstance(m, ConstitutiveModel)
    T = np.array([0.5, 8.0, 10.0, 12.0])
    Jc = m.critical_current_density(T)
    assert Jc[1] == pytest.approx(1.0e10 * (0.2 ** 1.5))
    assert Jc[2] == 0.0
    assert Jc[3] == 0.0

    m_bardeen = SmoothTwoFluidModel(
        MaterialParameters(Tc=10.0, rho_n=1e-6, Jc0=1e10, thickness=50e-9, jc_scaling="bardeen")
    )
    assert m_bardeen.critical_current_density(np.array([8.0]))[0] == pytest.approx(
        1.0e10 * (1.0 - 0.64) ** 1.5
    )

    m_lin = SmoothTwoFluidModel(
        MaterialParameters(Tc=10.0, rho_n=1e-6, Jc0=1e10, thickness=50e-9, jc_scaling="linear")
    )
    assert m_lin.critical_current_density(np.array([8.0]))[0] == pytest.approx(0.2e10)


@pytest.mark.parametrize(
    "model",
    [
        SmoothTwoFluidModel(nbn_preset()),
        PowerLawTwoFluidModel(nbn_preset(), n=10.0, ec=1.0, e0=1.0e-2),
        LinearBolometricModel(nbn_preset()),
    ],
)
def test_finite_difference_gradient_and_hessian(model: ConstitutiveModel) -> None:
    e0 = model.effective_e0()
    e_scale = 1.0 if e0 is None else e0

    # Test points across zero, subcritical, crossover, high-field, and T > Tc
    Ex = np.array([0.0, 0.2 * e_scale, 3.0 * e_scale, -50.0 * e_scale, 2.0e4, 5.0e3])
    Ey = np.array([0.0, -0.3 * e_scale, 4.0 * e_scale, 25.0 * e_scale, -1.5e4, 0.0])
    T = np.array([8.0, 8.0, 8.0, 8.0, 8.0, 12.0])

    ev = model.evaluate(Ex, Ey, T)

    # SPD check for D everywhere
    trace = ev.Dxx + ev.Dyy
    det = ev.Dxx * ev.Dyy - ev.Dxy * ev.Dxy
    disc = np.sqrt(np.maximum(0.0, (ev.Dxx - ev.Dyy) ** 2 + 4.0 * ev.Dxy ** 2))
    lam1 = 0.5 * (trace - disc)
    lam2 = 0.5 * (trace + disc)
    assert np.all(lam1 > 0.0)
    assert np.all(lam2 > 0.0)
    assert np.all(det > 0.0)

    # Central finite difference verification: dE = 1e-7 * max(|E|, E0)
    E_mag = np.hypot(Ex, Ey)
    dE = 1.0e-7 * np.maximum(E_mag, e_scale)

    ev_px = model.evaluate(Ex + dE, Ey, T)
    ev_mx = model.evaluate(Ex - dE, Ey, T)
    ev_py = model.evaluate(Ex, Ey + dE, T)
    ev_my = model.evaluate(Ex, Ey - dE, T)

    dW_dEx = (ev_px.W - ev_mx.W) / (2.0 * dE)
    dW_dEy = (ev_py.W - ev_my.W) / (2.0 * dE)

    # For zero field, J=0 and dW=0
    denom_Jx = np.maximum(np.abs(ev.Jx), 1.0e-12 * np.max(np.abs(ev.Jx)))
    denom_Jy = np.maximum(np.abs(ev.Jy), 1.0e-12 * np.max(np.abs(ev.Jy)))
    assert np.max(np.abs(dW_dEx - ev.Jx) / denom_Jx) < 1.0e-6
    assert np.max(np.abs(dW_dEy - ev.Jy) / denom_Jy) < 1.0e-6

    dJx_dEx = (ev_px.Jx - ev_mx.Jx) / (2.0 * dE)
    dJx_dEy = (ev_py.Jx - ev_my.Jx) / (2.0 * dE)
    dJy_dEx = (ev_px.Jy - ev_mx.Jy) / (2.0 * dE)
    dJy_dEy = (ev_py.Jy - ev_my.Jy) / (2.0 * dE)

    assert np.max(np.abs(dJx_dEx - ev.Dxx) / np.abs(ev.Dxx)) < 1.0e-6
    assert np.max(np.abs(dJy_dEy - ev.Dyy) / np.abs(ev.Dyy)) < 1.0e-6
    denom_Dxy = np.maximum(np.abs(ev.Dxy), 0.1 * np.minimum(ev.Dxx, ev.Dyy))
    assert np.max(np.abs(dJx_dEy - ev.Dxy) / denom_Dxy) < 1.0e-6
    assert np.max(np.abs(dJy_dEx - ev.Dxy) / denom_Dxy) < 1.0e-6


def test_constitutive_validation_errors() -> None:
    m = SmoothTwoFluidModel(nbn_preset())
    with pytest.raises(ValueError, match="> 0 K"):
        m.evaluate(np.array([0.0]), np.array([0.0]), np.array([0.0]))
    with pytest.raises(ValueError, match=">= 1.0"):
        PowerLawTwoFluidModel(nbn_preset(), n=0.5)
    with pytest.raises(ValueError, match="floor_ratio"):
        LinearBolometricModel(nbn_preset(), floor_ratio=1.2)


@pytest.mark.parametrize(
    "model",
    [
        SmoothTwoFluidModel(nbn_preset()),
        PowerLawTwoFluidModel(nbn_preset(), n=8.0, ec=1.0, e0=1.0e-2),
    ],
)
def test_vectorized_array_overrides_and_finite_difference_tangents(
    model: SmoothTwoFluidModel | PowerLawTwoFluidModel,
) -> None:
    Ex = np.array([0.2, 5.0, -30.0, 2.0e3, 1.0e4, -400.0])
    Ey = np.array([-0.3, 4.0, 25.0, -1.5e3, 0.0, 300.0])
    T = np.array([6.0, 7.5, 8.0, 8.5, 11.0, 7.0])
    Tc_arr = np.array([10.0, 10.0, 12.0, 10.0, 10.0, 9.0])
    Jc0_arr = np.array([1e10, 2e10, 1.5e10, 0.5e10, 1e10, 0.0])
    rho_arr = np.array([1e-6, 0.8e-6, 1.2e-6, 1.5e-6, 1e-6, 2.2e-8])
    e0_arr = np.array([0.1, 1.0, 5.0, 20.0, 1.0, 0.5])
    jc_scaling_arr = np.array(["gl", "bardeen", "linear", "gl", "bardeen", "gl"])
    jc_exp_arr = np.array([1.5, 2.0, 1.0, 2.2, 1.5, 1.5])

    ev = model.evaluate(
        Ex,
        Ey,
        T,
        Tc=Tc_arr,
        Jc0=Jc0_arr,
        rho_n=rho_arr,
        e0_override=e0_arr,
        jc_scaling=jc_scaling_arr,
        jc_exponent=jc_exp_arr,
    )

    # Analytical Jc verification for gl, bardeen, linear
    Jc_eval = model.critical_current_density(
        T, Tc=Tc_arr, Jc0=Jc0_arr, jc_scaling=jc_scaling_arr, jc_exponent=jc_exp_arr
    )
    assert Jc_eval[0] == pytest.approx(1e10 * (1.0 - 0.6) ** 1.5)
    assert Jc_eval[1] == pytest.approx(2e10 * (1.0 - 0.75 ** 2) ** 1.5)
    assert Jc_eval[2] == pytest.approx(1.5e10 * (1.0 - 8.0 / 12.0))
    assert Jc_eval[3] == pytest.approx(0.5e10 * (1.0 - 0.85) ** 2.2)
    assert Jc_eval[4] == 0.0
    assert Jc_eval[5] == 0.0

    # Also check integer code array produces identical Jc
    jc_code_arr = np.array([0, 1, 2, 0, 1, 0], dtype=np.int8)
    Jc_code = model.critical_current_density(
        T, Tc=Tc_arr, Jc0=Jc0_arr, jc_scaling=jc_code_arr, jc_exponent=jc_exp_arr
    )
    np.testing.assert_allclose(Jc_code, Jc_eval, rtol=1e-14, atol=0.0)

    # Central finite difference tangent D = dJ/dE check
    dE = 1.0e-7 * np.maximum(np.hypot(Ex, Ey), e0_arr)
    ev_px = model.evaluate(
        Ex + dE, Ey, T, Tc=Tc_arr, Jc0=Jc0_arr, rho_n=rho_arr,
        e0_override=e0_arr, jc_scaling=jc_scaling_arr, jc_exponent=jc_exp_arr,
    )
    ev_mx = model.evaluate(
        Ex - dE, Ey, T, Tc=Tc_arr, Jc0=Jc0_arr, rho_n=rho_arr,
        e0_override=e0_arr, jc_scaling=jc_scaling_arr, jc_exponent=jc_exp_arr,
    )
    ev_py = model.evaluate(
        Ex, Ey + dE, T, Tc=Tc_arr, Jc0=Jc0_arr, rho_n=rho_arr,
        e0_override=e0_arr, jc_scaling=jc_scaling_arr, jc_exponent=jc_exp_arr,
    )
    ev_my = model.evaluate(
        Ex, Ey - dE, T, Tc=Tc_arr, Jc0=Jc0_arr, rho_n=rho_arr,
        e0_override=e0_arr, jc_scaling=jc_scaling_arr, jc_exponent=jc_exp_arr,
    )

    assert np.allclose((ev_px.W - ev_mx.W) / (2.0 * dE), ev.Jx, rtol=1e-6, atol=1e-6)
    assert np.allclose((ev_py.W - ev_my.W) / (2.0 * dE), ev.Jy, rtol=1e-6, atol=1e-6)
    assert np.allclose((ev_px.Jx - ev_mx.Jx) / (2.0 * dE), ev.Dxx, rtol=1e-6, atol=1e-6)
    assert np.allclose((ev_py.Jy - ev_my.Jy) / (2.0 * dE), ev.Dyy, rtol=1e-6, atol=1e-6)
    assert np.allclose((ev_px.Jy - ev_mx.Jy) / (2.0 * dE), ev.Dxy, rtol=1e-5, atol=1e-4)


def test_multi_material_constitutive_model_dispatch() -> None:
    m0 = SmoothTwoFluidModel(nbn_preset())
    m1 = PowerLawTwoFluidModel(ybco_preset(), n=8.0, ec=1.0e-2, e0=1.0e-1)
    m2 = LinearBolometricModel(normal_metal_preset())
    mm = MultiMaterialConstitutiveModel({0: m0, 1: m1, 2: m2})
    assert isinstance(mm, ConstitutiveModel)
    assert mm.material == m0.material

    Ex = np.array([10.0, 20.0, 30.0])
    Ey = np.array([-5.0, 5.0, -10.0])
    T = np.array([8.0, 80.0, 8.0])
    mid = np.array([0, 1, 2], dtype=np.intp)
    ev = mm.evaluate(Ex, Ey, T, material_id=mid)

    ev0 = m0.evaluate(Ex[0:1], Ey[0:1], T[0:1])
    ev1 = m1.evaluate(Ex[1:2], Ey[1:2], T[1:2])
    ev2 = m2.evaluate(Ex[2:3], Ey[2:3], T[2:3])

    assert ev.Jx[0] == pytest.approx(ev0.Jx[0])
    assert ev.Jx[1] == pytest.approx(ev1.Jx[0])
    assert ev.Jx[2] == pytest.approx(ev2.Jx[0])
    assert ev.Jsx[2] == 0.0
    assert ev.Dxx[1] == pytest.approx(ev1.Dxx[0])
