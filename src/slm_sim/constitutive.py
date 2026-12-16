from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable
import numpy as np
from numpy.typing import NDArray
from .geometry import JC_SCALING_CODES
from .materials import get_material, nb_preset, nbn_preset, ybco_preset
from .types import FloatArray, JcScaling, MaterialParameters


def _resolve_material(material: MaterialParameters | str) -> MaterialParameters:
    if isinstance(material, str):
        return get_material(material)
    if isinstance(material, MaterialParameters):
        return material
    raise TypeError(
        f"material must be a MaterialParameters instance or material name str; "
        f"got {type(material).__name__}."
    )


@dataclass(frozen=True)
class ConstitutiveEvaluation:
    """Vectorized evaluation of local constitutive response over an arbitrary array shape."""

    W: FloatArray        # Convex power/energy-rate density [W/m^3]
    Jx: FloatArray       # Total current density x [A/m^2]
    Jy: FloatArray       # Total current density y [A/m^2]
    Jsx: FloatArray      # Supercurrent density x [A/m^2]
    Jsy: FloatArray      # Supercurrent density y [A/m^2]
    Jnx: FloatArray      # Normal current density x [A/m^2]
    Jny: FloatArray      # Normal current density y [A/m^2]
    Dxx: FloatArray      # Tangent ∂Jx/∂Ex [S/m]
    Dxy: FloatArray      # Tangent ∂Jx/∂Ey == ∂Jy/∂Ex [S/m]
    Dyy: FloatArray      # Tangent ∂Jy/∂Ey [S/m]


@runtime_checkable
class ConstitutiveModel(Protocol):
    """Protocol for 2D local superconducting + normal constitutive transport laws."""

    material: MaterialParameters

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute J_c(T) [A/m^2] (0 for T >= Tc)."""
        ...

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute normal-channel conductivity σ_n(T) [S/m]."""
        ...

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> ConstitutiveEvaluation:
        """Evaluate W, J, J_s, J_n, and exact 2x2 SPD tangent D = ∂J/∂E elementwise."""
        ...

    def effective_e0(self) -> float | None:
        """Return model regularization field E0 [V/m], or None if purely linear."""
        ...


def _validate_temperature_array(T: FloatArray) -> FloatArray:
    T_arr = np.asarray(T, dtype=np.float64)
    if not np.all(np.isfinite(T_arr)):
        raise ValueError("Temperature array T contains non-finite values.")
    if np.any(T_arr <= 0.0):
        raise ValueError(
            f"Temperature array T must be strictly > 0 K; got min={float(np.min(T_arr))}."
        )
    return T_arr


_CODE_TO_SCALING = ("gl", "bardeen", "linear")


def _encode_jc_scaling_arg(
    jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int,
) -> str | NDArray[np.int8]:
    if isinstance(jc_scaling, str):
        key = jc_scaling.strip().lower()
        if key not in JC_SCALING_CODES:
            raise ValueError(f"Unsupported jc_scaling: {jc_scaling!r}.")
        return key
    if isinstance(jc_scaling, (int, np.integer)) and not isinstance(jc_scaling, bool):
        code = int(jc_scaling)
        if code not in (0, 1, 2):
            raise ValueError(f"Unsupported jc_scaling code: {jc_scaling!r}; expected 0, 1, or 2.")
        return _CODE_TO_SCALING[code]

    arr = np.asarray(jc_scaling)
    if arr.ndim == 0:
        return _encode_jc_scaling_arg(arr.item())
    if arr.dtype.kind in ("i", "u"):
        if not np.all((arr == 0) | (arr == 1) | (arr == 2)):
            raise ValueError("Integer jc_scaling array values must be in {0, 1, 2}.")
        return arr.astype(np.int8, copy=False)
    if arr.dtype.kind in ("U", "S"):
        s_arr = np.char.lower(np.char.strip(arr.astype(str)))
        codes = np.full(arr.shape, -1, dtype=np.int8)
        codes[s_arr == "gl"] = 0
        codes[s_arr == "bardeen"] = 1
        codes[s_arr == "linear"] = 2
        if np.any(codes < 0):
            raise ValueError(
                "String jc_scaling array values must be in {'gl', 'bardeen', 'linear'}."
            )
        return codes
    if arr.dtype.kind == "O":
        flat = np.empty(arr.size, dtype=np.int8)
        for idx, item in enumerate(arr.ravel().tolist()):
            if isinstance(item, str):
                key = item.strip().lower()
                if key not in JC_SCALING_CODES:
                    raise ValueError(f"Unsupported jc_scaling: {item!r}.")
                flat[idx] = JC_SCALING_CODES[key]
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool) and item in (0, 1, 2):
                flat[idx] = int(item)
            else:
                raise ValueError(f"Unsupported jc_scaling entry: {item!r}.")
        return flat.reshape(arr.shape)
    raise ValueError(f"Unsupported jc_scaling dtype: {arr.dtype}.")


def _compute_jc(
    material: MaterialParameters,
    T: FloatArray,
    Tc: FloatArray | float | None = None,
    Jc0: FloatArray | float | None = None,
    jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
    jc_exponent: FloatArray | float | None = None,
) -> FloatArray:
    T_arr = _validate_temperature_array(T)
    tc_arr = np.asarray(material.Tc if Tc is None else Tc, dtype=np.float64)
    jc0_arr = np.asarray(material.Jc0 if Jc0 is None else Jc0, dtype=np.float64)
    exp_arr = np.asarray(material.jc_exponent if jc_exponent is None else jc_exponent, dtype=np.float64)
    if not np.all(np.isfinite(tc_arr)) or np.any(tc_arr <= 0.0):
        raise ValueError("Critical temperature Tc must be finite and > 0 K.")
    if not np.all(np.isfinite(jc0_arr)) or np.any(jc0_arr < 0.0):
        raise ValueError("Critical current density Jc0 must be finite and >= 0 A/m^2.")
    if not np.all(np.isfinite(exp_arr)) or np.any(exp_arr <= 0.0):
        raise ValueError("Critical current exponent jc_exponent must be finite and > 0.")

    scaling_spec: str | NDArray[np.int8]
    if jc_scaling is None:
        scaling_spec = material.jc_scaling
    else:
        scaling_spec = _encode_jc_scaling_arg(jc_scaling)

    if isinstance(scaling_spec, str):
        T_b, tc_b, jc0_b, exp_b = np.broadcast_arrays(T_arr, tc_arr, jc0_arr, exp_arr)
        t = T_b / tc_b
        if scaling_spec == "gl":
            scaled = jc0_b * (np.maximum(0.0, 1.0 - t) ** exp_b)
        elif scaling_spec == "bardeen":
            scaled = jc0_b * (np.maximum(0.0, 1.0 - t * t) ** 1.5)
        elif scaling_spec == "linear":
            scaled = jc0_b * np.maximum(0.0, 1.0 - t)
        else:
            raise ValueError(f"Unsupported jc_scaling: {scaling_spec!r}.")
        return np.asarray(np.where(T_b < tc_b, scaled, 0.0), dtype=np.float64)

    T_b, tc_b, jc0_b, exp_b, sc_b = np.broadcast_arrays(T_arr, tc_arr, jc0_arr, exp_arr, scaling_spec)
    t = T_b / tc_b
    one_minus_t = np.maximum(0.0, 1.0 - t)
    scaled = np.empty_like(T_b, dtype=np.float64)
    m_gl = sc_b == 0
    m_bar = sc_b == 1
    m_lin = sc_b == 2
    if np.any(m_gl):
        scaled[m_gl] = jc0_b[m_gl] * (one_minus_t[m_gl] ** exp_b[m_gl])
    if np.any(m_bar):
        t_bar = t[m_bar]
        scaled[m_bar] = jc0_b[m_bar] * (np.maximum(0.0, 1.0 - t_bar * t_bar) ** 1.5)
    if np.any(m_lin):
        scaled[m_lin] = jc0_b[m_lin] * one_minus_t[m_lin]
    return np.asarray(np.where(T_b < tc_b, scaled, 0.0), dtype=np.float64)


def _compute_rho_n(
    material: MaterialParameters,
    T: FloatArray,
    rho_n: FloatArray | float | None = None,
) -> FloatArray:
    T_arr = _validate_temperature_array(T)
    if rho_n is not None:
        rho_arr = np.asarray(rho_n, dtype=np.float64)
    elif material.rho_n_fn is not None:
        rho_arr = np.asarray(material.rho_n_fn(T_arr), dtype=np.float64)
        if rho_arr.shape != T_arr.shape:
            raise ValueError(
                f"material.rho_n_fn returned shape {rho_arr.shape}; expected {T_arr.shape}."
            )
    else:
        rho_arr = np.asarray(material.rho_n, dtype=np.float64)

    if not np.all(np.isfinite(rho_arr)) or np.any(rho_arr <= 0.0):
        raise ValueError("Normal resistivity rho_n must be finite and > 0 Ohm*m.")
    _, rho_b = np.broadcast_arrays(T_arr, rho_arr)
    return np.asarray(rho_b, dtype=np.float64)


def _broadcast_fields(
    Ex: FloatArray,
    Ey: FloatArray,
    T: FloatArray,
    Jc: FloatArray,
    sigma_n: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    Ex_a = np.asarray(Ex, dtype=np.float64)
    Ey_a = np.asarray(Ey, dtype=np.float64)
    if not (np.all(np.isfinite(Ex_a)) and np.all(np.isfinite(Ey_a))):
        raise ValueError("Electric field components Ex, Ey must be finite.")
    Ex_b, Ey_b, T_b, Jc_b, sig_b = np.broadcast_arrays(Ex_a, Ey_a, T, Jc, sigma_n)
    return (
        np.asarray(Ex_b, dtype=np.float64),
        np.asarray(Ey_b, dtype=np.float64),
        np.asarray(T_b, dtype=np.float64),
        np.asarray(Jc_b, dtype=np.float64),
        np.asarray(sig_b, dtype=np.float64),
    )


def _resolve_e0(
    default_e0: float,
    e0_override: FloatArray | float | None,
    target_shape: tuple[int, ...] | None = None,
) -> float | FloatArray:
    if e0_override is None:
        val = float(default_e0)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Regularization field E0 must be finite and > 0; got {val}.")
        return val
    if np.ndim(e0_override) == 0:
        val = float(e0_override)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Regularization field E0 must be finite and > 0; got {val}.")
        return val
    arr = np.asarray(e0_override, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Regularization field array E0 must be finite and strictly > 0.")
    if target_shape is not None:
        return np.asarray(np.broadcast_to(arr, target_shape), dtype=np.float64)
    return arr


@dataclass(frozen=True)
class SmoothTwoFluidModel:
    """Regularized Nonlinear DC Two-Fluid Model (Default):
    J = σ_n(T) * E + J_c(T) * E / sqrt(|E|^2 + E_0^2).
    """

    material: MaterialParameters | str
    e0: float | None = None
    e0_ratio: float = 1e-3

    def __post_init__(self) -> None:
        """Resolve material name/instance and validate e0 > 0 (if provided) and e0_ratio > 0."""
        object.__setattr__(self, "material", _resolve_material(self.material))
        ratio = float(self.e0_ratio)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(f"SmoothTwoFluidModel.e0_ratio must be finite and > 0; got {self.e0_ratio!r}.")
        object.__setattr__(self, "e0_ratio", ratio)
        if self.e0 is not None:
            e0_f = float(self.e0)
            if not math.isfinite(e0_f) or e0_f <= 0.0:
                raise ValueError(f"SmoothTwoFluidModel.e0 must be finite and > 0; got {self.e0!r}.")
            object.__setattr__(self, "e0", e0_f)

    def effective_e0(self) -> float:
        """Return e0 if given, else e0_ratio * material.characteristic_field [V/m]."""
        if self.e0 is not None:
            return self.e0
        char_e = self.material.characteristic_field
        return self.e0_ratio * (char_e if char_e > 0.0 else 1.0)

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute J_c(T) using material.jc_scaling ('gl', 'bardeen', or 'linear')."""
        return _compute_jc(
            self.material, T, Tc=Tc, Jc0=Jc0, jc_scaling=jc_scaling, jc_exponent=jc_exponent
        )

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute σ_n(T) = 1 / rho_n (or 1 / material.rho_n_fn(T) if provided)."""
        return 1.0 / _compute_rho_n(self.material, T, rho_n=rho_n)

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> ConstitutiveEvaluation:
        """Vectorized evaluation of SmoothTwoFluidModel W, J_s, J_n, J, and exact SPD D."""
        T_arr = _validate_temperature_array(T)
        Jc = self.critical_current_density(
            T_arr, Tc=Tc, Jc0=Jc0, jc_scaling=jc_scaling, jc_exponent=jc_exponent
        )
        sigma_n = self.normal_conductivity(T_arr, rho_n=rho_n)
        Ex_b, Ey_b, _, Jc_b, sig_b = _broadcast_fields(Ex, Ey, T_arr, Jc, sigma_n)

        E0 = _resolve_e0(self.effective_e0(), e0_override, target_shape=Ex_b.shape)
        Ex2 = Ex_b * Ex_b
        Ey2 = Ey_b * Ey_b
        E2 = Ex2 + Ey2
        s = np.hypot(np.sqrt(E2), E0)
        inv_s = 1.0 / s
        inv_s3 = inv_s / (s * s)

        # Cancellation-free s - E0 = |E|^2 / (s + E0)
        W = 0.5 * sig_b * E2 + Jc_b * (E2 / (s + E0))

        Jnx = sig_b * Ex_b
        Jny = sig_b * Ey_b
        jc_over_s = Jc_b * inv_s
        Jsx = jc_over_s * Ex_b
        Jsy = jc_over_s * Ey_b
        Jx = Jnx + Jsx
        Jy = Jny + Jsy

        jc_over_s3 = Jc_b * inv_s3
        E02 = E0 * E0
        Dxx = sig_b + jc_over_s3 * (Ey2 + E02)
        Dyy = sig_b + jc_over_s3 * (Ex2 + E02)
        Dxy = -jc_over_s3 * (Ex_b * Ey_b)

        return ConstitutiveEvaluation(
            W=W,
            Jx=Jx,
            Jy=Jy,
            Jsx=Jsx,
            Jsy=Jsy,
            Jnx=Jnx,
            Jny=Jny,
            Dxx=Dxx,
            Dxy=Dxy,
            Dyy=Dyy,
        )


@dataclass(frozen=True)
class PowerLawTwoFluidModel:
    """Power-law flux-creep + normal shunt two-fluid model:
    J = σ_n(T) * E + J_c(T) * E_c^(-1/n) * (|E|^2 + E_0^2)^((1/n - 1)/2) * E.
    """

    material: MaterialParameters | str
    n: float = 10.0
    ec: float = 1e-4
    e0: float | None = None
    e0_ratio: float = 1e-3

    def __post_init__(self) -> None:
        """Resolve material name/instance and validate n >= 1.0, ec > 0, e0 > 0 / e0_ratio > 0."""
        object.__setattr__(self, "material", _resolve_material(self.material))
        n_f = float(self.n)
        ec_f = float(self.ec)
        ratio = float(self.e0_ratio)
        if not math.isfinite(n_f) or n_f < 1.0:
            raise ValueError(f"PowerLawTwoFluidModel.n must be finite and >= 1.0; got {self.n!r}.")
        if not math.isfinite(ec_f) or ec_f <= 0.0:
            raise ValueError(f"PowerLawTwoFluidModel.ec must be finite and > 0; got {self.ec!r}.")
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(
                f"PowerLawTwoFluidModel.e0_ratio must be finite and > 0; got {self.e0_ratio!r}."
            )
        object.__setattr__(self, "n", n_f)
        object.__setattr__(self, "ec", ec_f)
        object.__setattr__(self, "e0_ratio", ratio)
        if self.e0 is not None:
            e0_f = float(self.e0)
            if not math.isfinite(e0_f) or e0_f <= 0.0:
                raise ValueError(f"PowerLawTwoFluidModel.e0 must be finite and > 0; got {self.e0!r}.")
            object.__setattr__(self, "e0", e0_f)

    def effective_e0(self) -> float:
        """Return e0 if given, else e0_ratio * ec [V/m]."""
        return self.e0 if self.e0 is not None else self.e0_ratio * self.ec

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute J_c(T) [A/m^2]."""
        return _compute_jc(
            self.material, T, Tc=Tc, Jc0=Jc0, jc_scaling=jc_scaling, jc_exponent=jc_exponent
        )

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute σ_n(T) [S/m]."""
        return 1.0 / _compute_rho_n(self.material, T, rho_n=rho_n)

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> ConstitutiveEvaluation:
        """Vectorized evaluation of PowerLawTwoFluidModel W, J_s, J_n, J, and exact SPD D."""
        T_arr = _validate_temperature_array(T)
        Jc = self.critical_current_density(
            T_arr, Tc=Tc, Jc0=Jc0, jc_scaling=jc_scaling, jc_exponent=jc_exponent
        )
        sigma_n = self.normal_conductivity(T_arr, rho_n=rho_n)
        Ex_b, Ey_b, _, Jc_b, sig_b = _broadcast_fields(Ex, Ey, T_arr, Jc, sigma_n)

        E0 = _resolve_e0(self.effective_e0(), e0_override, target_shape=Ex_b.shape)
        p = 1.0 / self.n
        ec_inv_p = self.ec ** (-p)

        Ex2 = Ex_b * Ex_b
        Ey2 = Ey_b * Ey_b
        E2 = Ex2 + Ey2
        E02 = E0 * E0
        s = np.hypot(np.sqrt(E2), E0)
        s2 = s * s

        pref = Jc_b * ec_inv_p * (s ** (p - 1.0))

        # Cancellation-free (s^(1+p) - E0^(1+p)) / (1+p) without overflow in log1p
        u_small = np.where(E2 < E02, E2 / E02, 0.0)
        delta_s_pow = np.where(
            E2 < E02,
            (E0 ** (1.0 + p)) * np.expm1(0.5 * (1.0 + p) * np.log1p(u_small)),
            s ** (1.0 + p) - E0 ** (1.0 + p),
        )
        W = 0.5 * sig_b * E2 + Jc_b * ec_inv_p * (delta_s_pow / (1.0 + p))

        Jnx = sig_b * Ex_b
        Jny = sig_b * Ey_b
        Jsx = pref * Ex_b
        Jsy = pref * Ey_b
        Jx = Jnx + Jsx
        Jy = Jny + Jsy

        inv_s2 = 1.0 / s2
        Dxx = sig_b + pref * (p * Ex2 + Ey2 + E02) * inv_s2
        Dyy = sig_b + pref * (Ex2 + p * Ey2 + E02) * inv_s2
        Dxy = pref * (p - 1.0) * (Ex_b * Ey_b) * inv_s2

        return ConstitutiveEvaluation(
            W=W,
            Jx=Jx,
            Jy=Jy,
            Jsx=Jsx,
            Jsy=Jsy,
            Jnx=Jnx,
            Jny=Jny,
            Dxx=Dxx,
            Dxy=Dxy,
            Dyy=Dyy,
        )


@dataclass(frozen=True)
class LinearBolometricModel:
    """Purely linear ohmic resistive-transition benchmark model (J_s == 0)."""

    material: MaterialParameters | str
    transition_width: float = 0.2
    floor_ratio: float = 1e-6

    def __post_init__(self) -> None:
        """Resolve material name/instance and validate transition_width > 0 and 0 < floor_ratio < 1."""
        object.__setattr__(self, "material", _resolve_material(self.material))
        tw = float(self.transition_width)
        fr = float(self.floor_ratio)
        if not math.isfinite(tw) or tw <= 0.0:
            raise ValueError(
                f"LinearBolometricModel.transition_width must be finite and > 0; got {self.transition_width!r}."
            )
        if not math.isfinite(fr) or not (0.0 < fr < 1.0):
            raise ValueError(
                f"LinearBolometricModel.floor_ratio must be in (0, 1); got {self.floor_ratio!r}."
            )
        object.__setattr__(self, "transition_width", tw)
        object.__setattr__(self, "floor_ratio", fr)

    def effective_e0(self) -> None:
        """Return None (linear constitutive law requires no E0 regularization)."""
        return None

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> FloatArray:
        """Return zeros of same shape as T (no supercurrent channel in linear bolometric limit)."""
        T_arr = _validate_temperature_array(T)
        return np.zeros_like(T_arr, dtype=np.float64)

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Return smooth 1 / ρ(T) across the tanh resistive transition around Tc."""
        T_arr = _validate_temperature_array(T)
        rho_N = _compute_rho_n(self.material, T_arr, rho_n=rho_n)
        rho_floor = self.floor_ratio * rho_N
        rho_T = rho_floor + 0.5 * (rho_N - rho_floor) * (
            1.0 + np.tanh((T_arr - self.material.Tc) / self.transition_width)
        )
        return np.asarray(1.0 / rho_T, dtype=np.float64)

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
    ) -> ConstitutiveEvaluation:
        """Evaluate linear ohmic response with J_s = 0, J = J_n = σ(T)E, D = σ(T) I_2."""
        T_arr = _validate_temperature_array(T)
        if Tc is None:
            sigma_T = self.normal_conductivity(T_arr, rho_n=rho_n)
        else:
            tc_arr = np.asarray(Tc, dtype=np.float64)
            if not np.all(np.isfinite(tc_arr)) or np.any(tc_arr <= 0.0):
                raise ValueError("Critical temperature Tc must be finite and > 0 K.")
            rho_N = _compute_rho_n(self.material, T_arr, rho_n=rho_n)
            rho_floor = self.floor_ratio * rho_N
            rho_T = rho_floor + 0.5 * (rho_N - rho_floor) * (
                1.0 + np.tanh((T_arr - tc_arr) / self.transition_width)
            )
            sigma_T = np.asarray(1.0 / rho_T, dtype=np.float64)

        Jc_zero = np.zeros_like(T_arr, dtype=np.float64)
        Ex_b, Ey_b, _, _, sig_b = _broadcast_fields(Ex, Ey, T_arr, Jc_zero, sigma_T)

        E2 = Ex_b * Ex_b + Ey_b * Ey_b
        W = 0.5 * sig_b * E2
        Jnx = sig_b * Ex_b
        Jny = sig_b * Ey_b
        zeros = np.zeros_like(Ex_b, dtype=np.float64)

        return ConstitutiveEvaluation(
            W=W,
            Jx=Jnx,
            Jy=Jny,
            Jsx=zeros,
            Jsy=zeros.copy(),
            Jnx=Jnx,
            Jny=Jny,
            Dxx=sig_b,
            Dxy=zeros.copy(),
            Dyy=sig_b,
        )


def _slice_optional_arg(arg: object, mask: NDArray[np.bool_], out_shape: tuple[int, ...]) -> object:
    if arg is None or np.ndim(arg) == 0:
        return arg
    return np.broadcast_to(np.asarray(arg), out_shape)[mask]


class MultiMaterialConstitutiveModel:
    """Multi-material constitutive law dispatching by integer material_id to per-region ConstitutiveModels."""

    def __init__(self, models: Mapping[int, ConstitutiveModel] | Sequence[ConstitutiveModel]) -> None:
        resolved: dict[int, ConstitutiveModel] = {}
        if isinstance(models, Mapping):
            items = models.items()
        elif isinstance(models, Sequence) and not isinstance(models, (str, bytes)):
            items = enumerate(models)
        else:
            raise TypeError(
                "models must be a Mapping[int, ConstitutiveModel] or Sequence[ConstitutiveModel]."
            )

        for key, model in items:
            if isinstance(key, bool) or not isinstance(key, (int, np.integer)):
                raise ValueError(f"Material ID keys must be integers >= 0; got {key!r}.")
            mid = int(key)
            if mid < 0:
                raise ValueError(f"Material ID keys must be >= 0; got {mid}.")
            if not isinstance(model, ConstitutiveModel):
                raise TypeError(
                    f"Model for material ID {mid} must implement ConstitutiveModel; got {type(model).__name__}."
                )
            resolved[mid] = model

        if not resolved:
            raise ValueError("MultiMaterialConstitutiveModel requires at least one model.")

        self._models: dict[int, ConstitutiveModel] = resolved
        self._primary_id: int = 0 if 0 in resolved else min(resolved)

    @property
    def models(self) -> dict[int, ConstitutiveModel]:
        """Return shallow copy of material_id -> ConstitutiveModel mapping."""
        return dict(self._models)

    @property
    def primary_id(self) -> int:
        """Return primary material ID (0 if present, otherwise smallest ID)."""
        return self._primary_id

    @property
    def material(self) -> MaterialParameters:
        """Return primary/first material parameters for compatibility."""
        return self._models[self._primary_id].material

    def effective_e0(self) -> float | None:
        """Return minimum effective E0 across superconducting sub-models (or all sub-models if none SC)."""
        sc_e0 = [
            float(e0)
            for m in self._models.values()
            if m.material.Jc0 > 0.0 and (e0 := m.effective_e0()) is not None
        ]
        if sc_e0:
            return min(sc_e0)
        all_e0 = [float(e0) for m in self._models.values() if (e0 := m.effective_e0()) is not None]
        return min(all_e0) if all_e0 else None

    def _validate_material_ids(
        self, material_id: NDArray[np.intp] | int, target_shape: tuple[int, ...]
    ) -> NDArray[np.intp]:
        arr = np.asarray(material_id)
        if arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"material_id must have integer dtype; got {arr.dtype}.")
        mid_b = np.broadcast_to(arr.astype(np.intp, copy=False), target_shape)
        unique_ids = np.unique(mid_b)
        missing = [int(i) for i in unique_ids.tolist() if int(i) not in self._models]
        if missing:
            raise KeyError(
                f"Unknown material ID(s) {missing}; registered IDs: {sorted(self._models)}."
            )
        return mid_b

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
        material_id: NDArray[np.intp] | int | None = None,
    ) -> FloatArray:
        """Compute J_c(T) [A/m^2], dispatching by material_id if provided."""
        T_arr = _validate_temperature_array(T)
        if material_id is None:
            return self._models[self._primary_id].critical_current_density(
                T_arr, Tc=Tc, Jc0=Jc0, jc_scaling=jc_scaling, jc_exponent=jc_exponent
            )

        mid_arr = np.asarray(material_id)
        out_shape = np.broadcast_shapes(T_arr.shape, mid_arr.shape)
        T_b = np.broadcast_to(T_arr, out_shape)
        mid_b = self._validate_material_ids(mid_arr, out_shape)
        out = np.empty(out_shape, dtype=np.float64)
        for mid in np.unique(mid_b).tolist():
            m_mask = mid_b == mid
            out[m_mask] = self._models[int(mid)].critical_current_density(
                T_b[m_mask],
                Tc=_slice_optional_arg(Tc, m_mask, out_shape),
                Jc0=_slice_optional_arg(Jc0, m_mask, out_shape),
                jc_scaling=_slice_optional_arg(jc_scaling, m_mask, out_shape),
                jc_exponent=_slice_optional_arg(jc_exponent, m_mask, out_shape),
            )
        return out

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
        material_id: NDArray[np.intp] | int | None = None,
    ) -> FloatArray:
        """Compute σ_n(T) [S/m], dispatching by material_id if provided."""
        T_arr = _validate_temperature_array(T)
        if material_id is None:
            return self._models[self._primary_id].normal_conductivity(T_arr, rho_n=rho_n)

        mid_arr = np.asarray(material_id)
        out_shape = np.broadcast_shapes(T_arr.shape, mid_arr.shape)
        T_b = np.broadcast_to(T_arr, out_shape)
        mid_b = self._validate_material_ids(mid_arr, out_shape)
        out = np.empty(out_shape, dtype=np.float64)
        for mid in np.unique(mid_b).tolist():
            m_mask = mid_b == mid
            out[m_mask] = self._models[int(mid)].normal_conductivity(
                T_b[m_mask],
                rho_n=_slice_optional_arg(rho_n, m_mask, out_shape),
            )
        return out

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: FloatArray | float | None = None,
        jc_scaling: JcScaling | NDArray[np.int8] | NDArray[np.str_] | int | None = None,
        jc_exponent: FloatArray | float | None = None,
        material_id: NDArray[np.intp] | int | None = None,
    ) -> ConstitutiveEvaluation:
        """Evaluate each material region with its assigned model and assemble unified arrays."""
        if material_id is None:
            return self._models[self._primary_id].evaluate(
                Ex,
                Ey,
                T,
                Tc=Tc,
                Jc0=Jc0,
                rho_n=rho_n,
                e0_override=e0_override,
                jc_scaling=jc_scaling,
                jc_exponent=jc_exponent,
            )

        Ex_a = np.asarray(Ex, dtype=np.float64)
        Ey_a = np.asarray(Ey, dtype=np.float64)
        T_a = _validate_temperature_array(T)
        mid_a = np.asarray(material_id)
        out_shape = np.broadcast_shapes(Ex_a.shape, Ey_a.shape, T_a.shape, mid_a.shape)

        Ex_b = np.broadcast_to(Ex_a, out_shape)
        Ey_b = np.broadcast_to(Ey_a, out_shape)
        T_b = np.broadcast_to(T_a, out_shape)
        mid_b = self._validate_material_ids(mid_a, out_shape)

        W = np.empty(out_shape, dtype=np.float64)
        Jx = np.empty(out_shape, dtype=np.float64)
        Jy = np.empty(out_shape, dtype=np.float64)
        Jsx = np.empty(out_shape, dtype=np.float64)
        Jsy = np.empty(out_shape, dtype=np.float64)
        Jnx = np.empty(out_shape, dtype=np.float64)
        Jny = np.empty(out_shape, dtype=np.float64)
        Dxx = np.empty(out_shape, dtype=np.float64)
        Dxy = np.empty(out_shape, dtype=np.float64)
        Dyy = np.empty(out_shape, dtype=np.float64)

        for mid in np.unique(mid_b).tolist():
            m_mask = mid_b == mid
            ev = self._models[int(mid)].evaluate(
                Ex_b[m_mask],
                Ey_b[m_mask],
                T_b[m_mask],
                Tc=_slice_optional_arg(Tc, m_mask, out_shape),
                Jc0=_slice_optional_arg(Jc0, m_mask, out_shape),
                rho_n=_slice_optional_arg(rho_n, m_mask, out_shape),
                e0_override=_slice_optional_arg(e0_override, m_mask, out_shape),
                jc_scaling=_slice_optional_arg(jc_scaling, m_mask, out_shape),
                jc_exponent=_slice_optional_arg(jc_exponent, m_mask, out_shape),
            )
            W[m_mask] = ev.W
            Jx[m_mask] = ev.Jx
            Jy[m_mask] = ev.Jy
            Jsx[m_mask] = ev.Jsx
            Jsy[m_mask] = ev.Jsy
            Jnx[m_mask] = ev.Jnx
            Jny[m_mask] = ev.Jny
            Dxx[m_mask] = ev.Dxx
            Dxy[m_mask] = ev.Dxy
            Dyy[m_mask] = ev.Dyy

        return ConstitutiveEvaluation(
            W=W,
            Jx=Jx,
            Jy=Jy,
            Jsx=Jsx,
            Jsy=Jsy,
            Jnx=Jnx,
            Jny=Jny,
            Dxx=Dxx,
            Dxy=Dxy,
            Dyy=Dyy,
        )
