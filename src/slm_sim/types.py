from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Callable, Literal
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

BiasMode = Literal["current_equipotential", "current_uniform", "voltage"]
TapSide = Literal["top", "bottom", "both"]
JcScaling = Literal["gl", "bardeen", "linear"]
LockInModulation = Literal["chopped", "sinusoidal"]
LockInConvention = Literal["peak_to_peak", "fundamental_amp", "fundamental_rms"]

_VALID_BIAS_MODES = ("current_equipotential", "current_uniform", "voltage")
_VALID_JC_SCALINGS = ("gl", "bardeen", "linear")


def _require_finite_float(value: float | None, name: str) -> float:
    if value is None:
        raise ValueError(f"{name} must not be None.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return val


@dataclass(frozen=True)
class ProbeSpec:
    """Definition of a voltage probe location on the sample.

    kind="point": evaluates Q1-interpolated potential at (x, y).
    kind="segment": evaluates length-averaged Q1-interpolated potential along (x1, y1)->(x2, y2).
    """

    name: str
    kind: Literal["point", "segment"] = "point"
    x: float | None = None
    y: float | None = None
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None

    def __post_init__(self) -> None:
        """Validate required coordinates for the selected probe kind."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"ProbeSpec.name must be a non-empty string; got {self.name!r}.")
        if self.kind == "point":
            x_val = _require_finite_float(self.x, "ProbeSpec.x")
            y_val = _require_finite_float(self.y, "ProbeSpec.y")
            object.__setattr__(self, "x", x_val)
            object.__setattr__(self, "y", y_val)
        elif self.kind == "segment":
            x1_val = _require_finite_float(self.x1, "ProbeSpec.x1")
            y1_val = _require_finite_float(self.y1, "ProbeSpec.y1")
            x2_val = _require_finite_float(self.x2, "ProbeSpec.x2")
            y2_val = _require_finite_float(self.y2, "ProbeSpec.y2")
            if math.hypot(x2_val - x1_val, y2_val - y1_val) <= 0.0:
                raise ValueError(
                    "ProbeSpec segment endpoints must be distinct (segment length > 0); "
                    f"got ({x1_val}, {y1_val}) -> ({x2_val}, {y2_val})."
                )
            object.__setattr__(self, "x1", x1_val)
            object.__setattr__(self, "y1", y1_val)
            object.__setattr__(self, "x2", x2_val)
            object.__setattr__(self, "y2", y2_val)
        else:
            raise ValueError(
                f"ProbeSpec.kind must be 'point' or 'segment'; got {self.kind!r}."
            )


@dataclass(frozen=True)
class MaterialParameters:
    """Scalar baseline superconducting and normal-state material properties (SI units)."""

    Tc: float
    rho_n: float
    Jc0: float
    thickness: float
    jc_scaling: JcScaling = "gl"
    jc_exponent: float = 1.5
    rho_n_fn: Callable[[FloatArray], FloatArray] | None = None
    name: str = "custom"
    lambda0: float | None = None
    xi0: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        """Validate Tc > 0, rho_n > 0, Jc0 >= 0, thickness > 0, jc_exponent > 0, and optional scales."""
        Tc = _require_finite_float(self.Tc, "MaterialParameters.Tc")
        rho_n = _require_finite_float(self.rho_n, "MaterialParameters.rho_n")
        Jc0 = _require_finite_float(self.Jc0, "MaterialParameters.Jc0")
        thickness = _require_finite_float(self.thickness, "MaterialParameters.thickness")
        jc_exponent = _require_finite_float(self.jc_exponent, "MaterialParameters.jc_exponent")

        if Tc <= 0.0:
            raise ValueError(f"MaterialParameters.Tc must be > 0 K; got {Tc}.")
        if rho_n <= 0.0:
            raise ValueError(f"MaterialParameters.rho_n must be > 0 Ohm*m; got {rho_n}.")
        if Jc0 < 0.0:
            raise ValueError(f"MaterialParameters.Jc0 must be >= 0 A/m^2; got {Jc0}.")
        if thickness <= 0.0:
            raise ValueError(f"MaterialParameters.thickness must be > 0 m; got {thickness}.")
        if jc_exponent <= 0.0:
            raise ValueError(f"MaterialParameters.jc_exponent must be > 0; got {jc_exponent}.")
        if self.jc_scaling not in _VALID_JC_SCALINGS:
            raise ValueError(
                f"MaterialParameters.jc_scaling must be one of {_VALID_JC_SCALINGS}; "
                f"got {self.jc_scaling!r}."
            )
        if self.rho_n_fn is not None and not callable(self.rho_n_fn):
            raise ValueError("MaterialParameters.rho_n_fn must be callable or None.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"MaterialParameters.name must be a non-empty string; got {self.name!r}.")
        if not isinstance(self.description, str):
            raise ValueError(
                f"MaterialParameters.description must be a str; got {type(self.description).__name__}."
            )

        lambda0_val: float | None = None
        if self.lambda0 is not None:
            lambda0_val = _require_finite_float(self.lambda0, "MaterialParameters.lambda0")
            if lambda0_val <= 0.0:
                raise ValueError(f"MaterialParameters.lambda0 must be > 0 m; got {lambda0_val}.")

        xi0_val: float | None = None
        if self.xi0 is not None:
            xi0_val = _require_finite_float(self.xi0, "MaterialParameters.xi0")
            if xi0_val <= 0.0:
                raise ValueError(f"MaterialParameters.xi0 must be > 0 m; got {xi0_val}.")

        object.__setattr__(self, "Tc", Tc)
        object.__setattr__(self, "rho_n", rho_n)
        object.__setattr__(self, "Jc0", Jc0)
        object.__setattr__(self, "thickness", thickness)
        object.__setattr__(self, "jc_exponent", jc_exponent)
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "lambda0", lambda0_val)
        object.__setattr__(self, "xi0", xi0_val)

    @property
    def sigma_n(self) -> float:
        """Return baseline normal-state conductivity 1 / rho_n [S/m]."""
        return 1.0 / self.rho_n

    @property
    def sheet_resistance(self) -> float:
        """Return baseline normal sheet resistance rho_n / thickness [Ohm/sq]."""
        return self.rho_n / self.thickness

    @property
    def characteristic_field(self) -> float:
        """Return rho_n * Jc0 [V/m]."""
        return self.rho_n * self.Jc0

    def penetration_depth(self, T: float) -> float:
        """Return two-fluid London penetration depth λ(T) = λ0 / sqrt(1 - (T/Tc)^4) [m]."""
        if self.lambda0 is None:
            raise ValueError(
                f"MaterialParameters({self.name!r}).lambda0 is None; cannot compute penetration_depth."
            )
        T_val = _require_finite_float(T, "T")
        if T_val < 0.0:
            raise ValueError(f"Temperature T must be >= 0 K; got {T_val}.")
        if T_val >= self.Tc:
            return math.inf
        denom = 1.0 - (T_val / self.Tc) ** 4
        if denom <= 0.0:
            return math.inf
        return self.lambda0 / math.sqrt(denom)

    def pearl_length(self, T: float, thickness: float | None = None) -> float:
        """Return thin-film Pearl length Λ(T) = 2 * λ(T)^2 / d [m]."""
        d_val = self.thickness if thickness is None else _require_finite_float(thickness, "thickness")
        if d_val <= 0.0:
            raise ValueError(f"thickness must be > 0 m; got {d_val}.")
        lam = self.penetration_depth(T)
        if math.isinf(lam):
            return math.inf
        return 2.0 * (lam * lam) / d_val

    def coherence_length(self, T: float) -> float:
        """Return Ginzburg-Landau coherence length ξ(T) = ξ0 / sqrt(1 - T/Tc) [m]."""
        if self.xi0 is None:
            raise ValueError(
                f"MaterialParameters({self.name!r}).xi0 is None; cannot compute coherence_length."
            )
        T_val = _require_finite_float(T, "T")
        if T_val < 0.0:
            raise ValueError(f"Temperature T must be >= 0 K; got {T_val}.")
        if T_val >= self.Tc:
            return math.inf
        denom = 1.0 - (T_val / self.Tc)
        if denom <= 0.0:
            return math.inf
        return self.xi0 / math.sqrt(denom)

    def with_overrides(self, **kwargs: object) -> MaterialParameters:
        """Return a new validated MaterialParameters with specified fields overridden."""
        return replace(self, **kwargs)


@dataclass(frozen=True)
class SolverConfig:
    """Configuration for the Q1-FEM nonlinear Newton-Raphson solver."""

    bias_mode: BiasMode = "current_equipotential"
    rtol: float = 1e-8
    atol: float = 1e-12
    step_rtol: float = 1e-9
    step_atol: float = 1e-12
    max_newton_iters: int = 80
    armijo_c1: float = 1e-4
    max_line_search_steps: int = 25
    use_continuation: bool = True
    continuation_factor: float = 0.1
    continuation_start_ratio: float = 0.1
    continuation_rtol: float = 1e-4
    lm_damping_levels: tuple[float, ...] = (0.0, 1e-8, 1e-6, 1e-4, 1e-2)

    def __post_init__(self) -> None:
        """Validate positive tolerances, iteration limits, and 0 < continuation_factor < 1."""
        if self.bias_mode not in _VALID_BIAS_MODES:
            raise ValueError(
                f"SolverConfig.bias_mode must be one of {_VALID_BIAS_MODES}; "
                f"got {self.bias_mode!r}."
            )
        rtol = _require_finite_float(self.rtol, "SolverConfig.rtol")
        atol = _require_finite_float(self.atol, "SolverConfig.atol")
        step_rtol = _require_finite_float(self.step_rtol, "SolverConfig.step_rtol")
        step_atol = _require_finite_float(self.step_atol, "SolverConfig.step_atol")
        armijo_c1 = _require_finite_float(self.armijo_c1, "SolverConfig.armijo_c1")
        cont_factor = _require_finite_float(
            self.continuation_factor, "SolverConfig.continuation_factor"
        )
        cont_start = _require_finite_float(
            self.continuation_start_ratio, "SolverConfig.continuation_start_ratio"
        )
        cont_rtol = _require_finite_float(
            self.continuation_rtol, "SolverConfig.continuation_rtol"
        )

        if rtol <= 0.0 or atol <= 0.0 or step_rtol <= 0.0 or step_atol <= 0.0:
            raise ValueError(
                "SolverConfig tolerances (rtol, atol, step_rtol, step_atol) must be > 0; "
                f"got ({rtol}, {atol}, {step_rtol}, {step_atol})."
            )
        if self.max_newton_iters < 1:
            raise ValueError(
                f"SolverConfig.max_newton_iters must be >= 1; got {self.max_newton_iters}."
            )
        if not (0.0 < armijo_c1 < 1.0):
            raise ValueError(
                f"SolverConfig.armijo_c1 must be in (0, 1); got {armijo_c1}."
            )
        if self.max_line_search_steps < 1:
            raise ValueError(
                f"SolverConfig.max_line_search_steps must be >= 1; "
                f"got {self.max_line_search_steps}."
            )
        if not (0.0 < cont_factor < 1.0):
            raise ValueError(
                f"SolverConfig.continuation_factor must be in (0, 1); got {cont_factor}."
            )
        if cont_start <= 0.0 or cont_rtol <= 0.0:
            raise ValueError(
                "SolverConfig.continuation_start_ratio and continuation_rtol must be > 0; "
                f"got ({cont_start}, {cont_rtol})."
            )
        if not self.lm_damping_levels:
            raise ValueError("SolverConfig.lm_damping_levels must be non-empty.")
        levels = tuple(float(x) for x in self.lm_damping_levels)
        if any((not math.isfinite(x) or x < 0.0) for x in levels):
            raise ValueError(
                f"SolverConfig.lm_damping_levels must be finite and >= 0; got {levels}."
            )

        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        object.__setattr__(self, "step_rtol", step_rtol)
        object.__setattr__(self, "step_atol", step_atol)
        object.__setattr__(self, "armijo_c1", armijo_c1)
        object.__setattr__(self, "continuation_factor", cont_factor)
        object.__setattr__(self, "continuation_start_ratio", cont_start)
        object.__setattr__(self, "continuation_rtol", cont_rtol)
        object.__setattr__(self, "lm_damping_levels", levels)


@dataclass(frozen=True)
class ScreeningConfig:
    """Configuration for the 2D thin-film London-Pearl + Biot-Savart self-screening solver."""

    tau_ratio: float = 25.0
    rtol: float = 1e-8
    atol: float = 1e-22
    max_newton_iters: int = 40
    armijo_c1: float = 1e-4
    max_line_search_steps: int = 20
    reference_t_ratio: float = 0.8
    max_dense_nodes: int | None = 5000

    def __post_init__(self) -> None:
        """Validate screening solver parameters."""
        tau_ratio = _require_finite_float(self.tau_ratio, "ScreeningConfig.tau_ratio")
        rtol = _require_finite_float(self.rtol, "ScreeningConfig.rtol")
        atol = _require_finite_float(self.atol, "ScreeningConfig.atol")
        armijo_c1 = _require_finite_float(self.armijo_c1, "ScreeningConfig.armijo_c1")
        ref_t = _require_finite_float(self.reference_t_ratio, "ScreeningConfig.reference_t_ratio")

        if tau_ratio <= 0.0:
            raise ValueError(f"ScreeningConfig.tau_ratio must be > 0; got {tau_ratio}.")
        if rtol <= 0.0 or atol <= 0.0:
            raise ValueError(f"ScreeningConfig rtol and atol must be > 0; got ({rtol}, {atol}).")
        if self.max_newton_iters < 1:
            raise ValueError(
                f"ScreeningConfig.max_newton_iters must be >= 1; got {self.max_newton_iters}."
            )
        if not (0.0 < armijo_c1 < 1.0):
            raise ValueError(f"ScreeningConfig.armijo_c1 must be in (0, 1); got {armijo_c1}.")
        if self.max_line_search_steps < 1:
            raise ValueError(
                f"ScreeningConfig.max_line_search_steps must be >= 1; got {self.max_line_search_steps}."
            )
        if not (0.0 <= ref_t < 1.0):
            raise ValueError(
                f"ScreeningConfig.reference_t_ratio must be in [0, 1); got {ref_t}."
            )
        if self.max_dense_nodes is not None:
            if (
                isinstance(self.max_dense_nodes, bool)
                or not isinstance(self.max_dense_nodes, int)
                or self.max_dense_nodes < 1
            ):
                raise ValueError(
                    f"ScreeningConfig.max_dense_nodes must be a positive int or None; "
                    f"got {self.max_dense_nodes!r}."
                )

        object.__setattr__(self, "tau_ratio", tau_ratio)
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        object.__setattr__(self, "armijo_c1", armijo_c1)
        object.__setattr__(self, "reference_t_ratio", ref_t)


@dataclass(frozen=True)
class ConvergenceInfo:
    """Diagnostic metadata returned for every transport solve."""

    converged: bool
    iterations: int
    residual_abs: float
    residual_rel: float
    step_norm: float
    energy: float
    continuation_stages: int = 1
    used_warm_start: bool = False
    message: str = ""


@dataclass
class SimulationResult:
    """Complete physical output for a single thermal & bias evaluation."""

    x_L: float | None
    y_L: float | None
    T0: float
    bias_mode: BiasMode
    bias_value: float
    I_total: float
    V_source: float
    V_probes: float
    probe_potentials: dict[str, float]
    T: FloatArray                  # shape (ny, nx), np.nan outside mask
    phi: FloatArray                # shape (ny + 1, nx + 1), np.nan at inactive nodes
    Ex: FloatArray                 # shape (ny, nx), np.nan outside mask [V/m]
    Ey: FloatArray                 # shape (ny, nx), np.nan outside mask [V/m]
    E_mag: FloatArray              # shape (ny, nx), np.nan outside mask [V/m]
    Jx: FloatArray                 # shape (ny, nx), np.nan outside mask [A/m^2]
    Jy: FloatArray                 # shape (ny, nx), np.nan outside mask [A/m^2]
    J_mag: FloatArray              # shape (ny, nx), np.nan outside mask [A/m^2]
    Jsx: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Jsy: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Js_mag: FloatArray             # shape (ny, nx), np.nan outside mask [A/m^2]
    Jnx: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Jny: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Jn_mag: FloatArray             # shape (ny, nx), np.nan outside mask [A/m^2]
    dissipation: FloatArray        # shape (ny, nx), J·E [W/m^3], np.nan outside mask
    convergence: ConvergenceInfo
    meta: dict[str, object] = field(default_factory=dict)


@dataclass
class ScanResult:
    """2D raster scan output V(x_L, y_L) and ΔV(x_L, y_L)."""

    x_positions: FloatArray        # shape (nx_scan,)
    y_positions: FloatArray        # shape (ny_scan,)
    V_map: FloatArray              # shape (ny_scan, nx_scan) [V]
    V_dark: float                  # dark reference voltage [V]
    delta_V_map: FloatArray        # shape (ny_scan, nx_scan), V_map - V_dark [V]
    V_source_map: FloatArray       # shape (ny_scan, nx_scan) [V]
    I_total_map: FloatArray        # shape (ny_scan, nx_scan) [A]
    max_T_map: FloatArray          # shape (ny_scan, nx_scan) [K]
    converged_map: BoolArray       # shape (ny_scan, nx_scan)
    results_grid: list[list[SimulationResult]] | None = None


@dataclass
class IVCurveResult:
    """Current-voltage characteristic curve at fixed illumination state."""

    currents: FloatArray           # shape (N,) [A]
    voltages: FloatArray           # shape (N,) [V] (between V+ and V-)
    source_voltages: FloatArray    # shape (N,) [V]
    differential_resistance: FloatArray  # shape (N,), dV/dI [Ohm]
    converged: BoolArray           # shape (N,)
    x_L: float | None
    y_L: float | None
    T0: float


@dataclass
class LockInResult:
    """Quasi-static lock-in photoresponse at a single laser position (x_L, y_L)."""

    x_L: float
    y_L: float
    modulation: LockInModulation
    convention: LockInConvention
    harmonic: int
    V_dc: float
    V_lockin: float
    V_on: float
    V_dark: float
    phase_voltages: FloatArray | None = None


@dataclass
class LockInScanResult:
    """2D raster scan of quasi-static lock-in photoresponse."""

    x_positions: FloatArray
    y_positions: FloatArray
    V_lockin_map: FloatArray       # shape (ny_scan, nx_scan)
    V_dc_map: FloatArray           # shape (ny_scan, nx_scan)
    converged_map: BoolArray       # shape (ny_scan, nx_scan)
    modulation: LockInModulation
    convention: LockInConvention
    harmonic: int
