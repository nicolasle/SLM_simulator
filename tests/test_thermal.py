from __future__ import annotations

import numpy as np
import pytest

from slm_sim.thermal import (
    CallableThermalModel,
    GaussianLaser,
    LorentzianLaser,
    ThermalModel,
    UniformTemperature,
)


def test_lorentzian_laser_peak_hwhm_fwhm_and_shape() -> None:
    model = LorentzianLaser(delta_T_max=4.0, radius=1.5e-6)
    assert isinstance(model, ThermalModel)
    assert model.fwhm == pytest.approx(3.0e-6)

    x = np.array([[0.5e-6, 2.0e-6], [0.5e-6, -1.0e-6]])
    y = np.array([[-0.5e-6, -0.5e-6], [1.0e-6, -0.5e-6]])
    dT = model.delta_T(x, y, x_L=0.5e-6, y_L=-0.5e-6)
    assert dT.shape == (2, 2)
    assert dT[0, 0] == pytest.approx(4.0)
    assert dT[0, 1] == pytest.approx(2.0)  # distance = r0 along x
    assert dT[1, 0] == pytest.approx(2.0)  # distance = r0 along y
    assert dT[1, 1] == pytest.approx(2.0)  # distance = r0 along -x

    T = model(x, y, x_L=0.5e-6, y_L=-0.5e-6, T0=8.0)
    assert np.allclose(T, 8.0 + dT)

    scaled = model.with_amplitude(2.0)
    assert scaled.delta_T_max == 2.0
    assert scaled.radius == 1.5e-6


def test_gaussian_laser_from_hwhm_and_fwhm() -> None:
    g1 = GaussianLaser.from_hwhm(delta_T_max=5.0, hwhm=1.2e-6)
    g2 = GaussianLaser.from_fwhm(delta_T_max=5.0, fwhm=2.4e-6)
    assert g1.sigma == pytest.approx(g2.sigma)

    x = np.array([0.0, 1.2e-6, 0.0])
    y = np.array([0.0, 0.0, 1.2e-6])
    dT = g1.delta_T(x, y, x_L=0.0, y_L=0.0)
    assert dT.shape == (3,)
    assert dT[0] == pytest.approx(5.0)
    assert dT[1] == pytest.approx(2.5)
    assert dT[2] == pytest.approx(2.5)


def test_uniform_temperature_and_validation() -> None:
    u = UniformTemperature(delta_T_val=1.5)
    x = np.zeros((4, 3))
    y = np.zeros((4, 3))
    dT = u.delta_T(x, y, 0.0, 0.0)
    assert dT.shape == (4, 3)
    assert np.all(dT == 1.5)
    assert np.all(u(x, y, 0.0, 0.0, T0=4.2) == pytest.approx(5.7))

    with pytest.raises(ValueError, match="> 0 K"):
        u(x, y, 0.0, 0.0, T0=-2.0)

    with pytest.raises(ValueError, match="> 0"):
        LorentzianLaser(delta_T_max=1.0, radius=0.0)
    with pytest.raises(ValueError, match="> 0"):
        GaussianLaser(delta_T_max=1.0, sigma=-1.0)


def _custom_fn(x: np.ndarray, y: np.ndarray, x_L: float, y_L: float) -> np.ndarray:
    return 2.0 * np.exp(-((x - x_L) ** 2 + (y - y_L) ** 2) / (1.0e-6) ** 2)


def test_callable_thermal_model_shape_and_errors() -> None:
    c = CallableThermalModel(_custom_fn)
    x, y = np.meshgrid(np.linspace(-1e-6, 1e-6, 5), np.linspace(-1e-6, 1e-6, 3), indexing="xy")
    T = c(x, y, 0.0, 0.0, T0=5.0)
    assert T.shape == (3, 5)
    assert T[1, 2] == pytest.approx(7.0)

    bad_shape = CallableThermalModel(lambda x, y, xl, yl: np.zeros((2,)))
    with pytest.raises(ValueError, match="shape"):
        bad_shape.delta_T(x, y, 0.0, 0.0)

    neg_fn = CallableThermalModel(lambda x, y, xl, yl: np.full_like(x, -10.0))
    with pytest.raises(ValueError, match="> 0 K"):
        neg_fn(x, y, 0.0, 0.0, T0=5.0)
