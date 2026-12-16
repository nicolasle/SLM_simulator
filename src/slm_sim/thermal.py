from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol, runtime_checkable
import numpy as np
from .types import FloatArray


def _prepare_xy(x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> tuple[FloatArray, FloatArray, float, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    try:
        np.broadcast_shapes(x_arr.shape, y_arr.shape)
    except ValueError as exc:
        raise ValueError(
            f"x and y arrays must have broadcast-compatible shapes; got {x_arr.shape} and {y_arr.shape}."
        ) from exc
    xL_f = float(x_L)
    yL_f = float(y_L)
    if not (math.isfinite(xL_f) and math.isfinite(yL_f)):
        raise ValueError(f"Laser center (x_L, y_L) must be finite; got ({x_L!r}, {y_L!r}).")
    return x_arr, y_arr, xL_f, yL_f


def _combine_temperature(delta_T: FloatArray, T0: float) -> FloatArray:
    T0_f = float(T0)
    if not math.isfinite(T0_f):
        raise ValueError(f"Bath temperature T0 must be finite; got {T0!r}.")
    T = np.asarray(T0_f + delta_T, dtype=np.float64)
    if not np.all(np.isfinite(T)):
        raise ValueError("Computed temperature T contains non-finite values.")
    if np.any(T <= 0.0):
        min_T = float(np.min(T))
        raise ValueError(f"Absolute temperature T must be strictly > 0 K everywhere; got min T={min_T} K.")
    return T


@runtime_checkable
class ThermalModel(Protocol):
    """Protocol for prescribed laser-induced temperature profiles T(x, y; x_L, y_L, T0)."""

    def delta_T(
        self,
        x: FloatArray,
        y: FloatArray,
        x_L: float,
        y_L: float,
    ) -> FloatArray:
        """Return temperature elevation ΔT(x, y) [K] above T0 for laser centered at (x_L, y_L)."""
        ...

    def __call__(
        self,
        x: FloatArray,
        y: FloatArray,
        x_L: float,
        y_L: float,
        T0: float,
    ) -> FloatArray:
        """Return absolute temperature T(x, y) = T0 + ΔT(x, y) [K]; validate T > 0."""
        ...


@dataclass(frozen=True)
class UniformTemperature:
    """Spatially uniform temperature elevation ΔT (independent of laser position)."""

    delta_T_val: float = 0.0

    def __post_init__(self) -> None:
        val = float(self.delta_T_val)
        if not math.isfinite(val):
            raise ValueError(f"UniformTemperature.delta_T_val must be finite; got {self.delta_T_val!r}.")
        object.__setattr__(self, "delta_T_val", val)

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Return uniform array filled with delta_T_val matching shape of x."""
        x_arr, y_arr, _, _ = _prepare_xy(x, y, x_L, y_L)
        shape = np.broadcast_shapes(x_arr.shape, y_arr.shape)
        return np.full(shape, self.delta_T_val, dtype=np.float64)

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T_val everywhere; raise ValueError if T <= 0."""
        return _combine_temperature(self.delta_T(x, y, x_L, y_L), T0)


@dataclass(frozen=True)
class LorentzianLaser:
    """Lorentzian laser-induced temperature elevation profile:
    ΔT(x, y) = delta_T_max / (1 + ((x - x_L)^2 + (y - y_L)^2) / radius^2).
    """

    delta_T_max: float
    radius: float  # HWHM r0 [m]

    def __post_init__(self) -> None:
        """Validate radius > 0 and finite delta_T_max."""
        dt = float(self.delta_T_max)
        r = float(self.radius)
        if not math.isfinite(dt):
            raise ValueError(f"LorentzianLaser.delta_T_max must be finite; got {self.delta_T_max!r}.")
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"LorentzianLaser.radius must be finite and > 0; got {self.radius!r}.")
        object.__setattr__(self, "delta_T_max", dt)
        object.__setattr__(self, "radius", r)

    @property
    def fwhm(self) -> float:
        """Return Full-Width at Half-Maximum 2 * radius [m]."""
        return 2.0 * self.radius

    def with_amplitude(self, delta_T_max: float) -> LorentzianLaser:
        """Return copy with updated peak temperature rise delta_T_max [K]."""
        return LorentzianLaser(delta_T_max=delta_T_max, radius=self.radius)

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Evaluate Lorentzian ΔT(x, y) [K] on arrays x, y."""
        x_arr, y_arr, xL_f, yL_f = _prepare_xy(x, y, x_L, y_L)
        r2 = (x_arr - xL_f) ** 2 + (y_arr - yL_f) ** 2
        return np.asarray(self.delta_T_max / (1.0 + r2 / (self.radius ** 2)), dtype=np.float64)

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T(x, y, x_L, y_L) [K]; raise ValueError if any T <= 0."""
        return _combine_temperature(self.delta_T(x, y, x_L, y_L), T0)


@dataclass(frozen=True)
class GaussianLaser:
    """Gaussian laser-induced temperature elevation profile:
    ΔT(x, y) = delta_T_max * exp(-((x - x_L)^2 + (y - y_L)^2) / (2 * sigma^2)).
    """

    delta_T_max: float
    sigma: float  # standard deviation [m]

    def __post_init__(self) -> None:
        """Validate sigma > 0 and finite delta_T_max."""
        dt = float(self.delta_T_max)
        s = float(self.sigma)
        if not math.isfinite(dt):
            raise ValueError(f"GaussianLaser.delta_T_max must be finite; got {self.delta_T_max!r}.")
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"GaussianLaser.sigma must be finite and > 0; got {self.sigma!r}.")
        object.__setattr__(self, "delta_T_max", dt)
        object.__setattr__(self, "sigma", s)

    @classmethod
    def from_hwhm(cls, delta_T_max: float, hwhm: float) -> GaussianLaser:
        """Construct GaussianLaser from Half-Width at Half-Maximum [m]."""
        h = float(hwhm)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"hwhm must be finite and > 0; got {hwhm!r}.")
        return cls(delta_T_max=delta_T_max, sigma=h / math.sqrt(2.0 * math.log(2.0)))

    @classmethod
    def from_fwhm(cls, delta_T_max: float, fwhm: float) -> GaussianLaser:
        """Construct GaussianLaser from Full-Width at Half-Maximum [m]."""
        f = float(fwhm)
        if not math.isfinite(f) or f <= 0.0:
            raise ValueError(f"fwhm must be finite and > 0; got {fwhm!r}.")
        return cls(delta_T_max=delta_T_max, sigma=f / (2.0 * math.sqrt(2.0 * math.log(2.0))))

    def with_amplitude(self, delta_T_max: float) -> GaussianLaser:
        """Return copy with updated peak temperature rise delta_T_max [K]."""
        return GaussianLaser(delta_T_max=delta_T_max, sigma=self.sigma)

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Evaluate Gaussian ΔT(x, y) [K] on arrays x, y."""
        x_arr, y_arr, xL_f, yL_f = _prepare_xy(x, y, x_L, y_L)
        r2 = (x_arr - xL_f) ** 2 + (y_arr - yL_f) ** 2
        return np.asarray(
            self.delta_T_max * np.exp(-r2 / (2.0 * self.sigma ** 2)), dtype=np.float64
        )

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T(x, y, x_L, y_L) [K]; raise ValueError if any T <= 0."""
        return _combine_temperature(self.delta_T(x, y, x_L, y_L), T0)


@dataclass(frozen=True)
class CallableThermalModel:
    """Adapter wrapping an arbitrary user function fn(x, y, x_L, y_L) -> ΔT [K]."""

    fn: Callable[[FloatArray, FloatArray, float, float], FloatArray]

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise ValueError("CallableThermalModel.fn must be callable.")

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Invoke user callable and validate shape & finiteness."""
        x_arr, y_arr, xL_f, yL_f = _prepare_xy(x, y, x_L, y_L)
        expected_shape = np.broadcast_shapes(x_arr.shape, y_arr.shape)
        out = np.asarray(self.fn(x_arr, y_arr, xL_f, yL_f), dtype=np.float64)
        if out.shape != expected_shape:
            raise ValueError(
                f"CallableThermalModel.fn returned shape {out.shape}; expected {expected_shape}."
            )
        if not np.all(np.isfinite(out)):
            raise ValueError("CallableThermalModel.fn returned NaN or Inf values.")
        return out

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T(x, y, x_L, y_L) [K]; raise ValueError if any T <= 0."""
        return _combine_temperature(self.delta_T(x, y, x_L, y_L), T0)
