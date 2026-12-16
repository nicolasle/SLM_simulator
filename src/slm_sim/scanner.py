from __future__ import annotations

from collections.abc import Callable
import math
from joblib import Parallel, delayed, effective_n_jobs
import numpy as np
from .constitutive import ConstitutiveModel, SmoothTwoFluidModel
from .geometry import SampleGeometry
from .materials import get_material
from .screening import ScreeningSolver
from .solver import TransportSolver
from .thermal import ThermalModel, UniformTemperature
from .types import (
    BiasMode,
    FloatArray,
    IVCurveResult,
    LockInConvention,
    LockInModulation,
    LockInResult,
    LockInScanResult,
    MaterialParameters,
    ScanResult,
    ScreeningConfig,
    SimulationResult,
    SolverConfig,
)

_VALID_MODULATIONS = ("chopped", "sinusoidal")
_VALID_CONVENTIONS = ("peak_to_peak", "fundamental_amp", "fundamental_rms")


class ScanCancelledError(RuntimeError):
    """Raised when a scan, line_scan, iv_curve, or lockin_scan is cancelled via cancel_check."""


def _check_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise ScanCancelledError("Simulation scan cancelled by caller.")


def _report_progress(
    progress_callback: Callable[[int, int, str], None] | None,
    completed: int,
    total: int,
    status_msg: str,
) -> None:
    if progress_callback is not None:
        progress_callback(completed, total, status_msg)


def _compute_lockin_point(
    solver: TransportSolver | ScreeningSolver,
    thermal: ThermalModel,
    x_L: float,
    y_L: float,
    T0: float,
    I_bias: float,
    *,
    modulation: LockInModulation = "chopped",
    convention: LockInConvention = "fundamental_rms",
    harmonic: int = 1,
    delta_T_dc: float | None = None,
    delta_T_ac: float | None = None,
    n_phase_samples: int = 16,
    V_dark_cache: float | None = None,
    initial_phi: FloatArray | None = None,
    initial_state: object | None = None,
) -> tuple[LockInResult, bool, FloatArray | None, object | None]:
    if modulation not in _VALID_MODULATIONS:
        raise ValueError(
            f"modulation must be one of {_VALID_MODULATIONS}; got {modulation!r}."
        )
    if convention not in _VALID_CONVENTIONS:
        raise ValueError(
            f"convention must be one of {_VALID_CONVENTIONS}; got {convention!r}."
        )
    if isinstance(harmonic, bool) or not isinstance(harmonic, int) or harmonic < 1:
        raise ValueError(f"harmonic must be an integer >= 1; got {harmonic!r}.")

    prev_phi = initial_phi
    prev_state = initial_state
    if V_dark_cache is not None:
        V_dark = float(V_dark_cache)
        dark_ok = True
    else:
        dark_res = solver.solve_for_laser(
            UniformTemperature(0.0),
            0.0,
            0.0,
            T0,
            I_bias,
        )
        V_dark = dark_res.V_probes
        dark_ok = dark_res.convergence.converged
        if prev_phi is None and dark_ok:
            prev_phi = dark_res.phi
        if prev_state is None and dark_ok:
            prev_state = dark_res.meta.get("stream_function")

    if modulation == "chopped":
        on_res = solver.solve_for_laser(
            thermal,
            float(x_L),
            float(y_L),
            T0,
            I_bias,
            initial_phi=prev_phi,
            initial_state=prev_state,
        )
        V_on = on_res.V_probes
        dV_pp = V_on - V_dark
        V_dc = 0.5 * (V_on + V_dark)

        if harmonic == 1:
            if convention == "peak_to_peak":
                V_lockin = dV_pp
            elif convention == "fundamental_amp":
                V_lockin = (2.0 / math.pi) * dV_pp
            else:
                V_lockin = (math.sqrt(2.0) / math.pi) * dV_pp
        else:
            if harmonic % 2 == 0:
                amp = 0.0
            else:
                sign = (-1) ** ((harmonic - 1) // 2)
                amp = (2.0 / (math.pi * harmonic)) * sign * dV_pp
            if convention == "peak_to_peak":
                V_lockin = 2.0 * amp
            elif convention == "fundamental_amp":
                V_lockin = amp
            else:
                V_lockin = amp / math.sqrt(2.0)

        next_phi = on_res.phi if on_res.convergence.converged else initial_phi
        next_state = (
            on_res.meta.get("stream_function") if on_res.convergence.converged else initial_state
        )
        return LockInResult(
            x_L=float(x_L),
            y_L=float(y_L),
            modulation=modulation,
            convention=convention,
            harmonic=harmonic,
            V_dc=V_dc,
            V_lockin=V_lockin,
            V_on=V_on,
            V_dark=V_dark,
            phase_voltages=None,
        ), bool(dark_ok and on_res.convergence.converged), next_phi, next_state

    # Sinusoidal modulation
    if n_phase_samples < 2:
        raise ValueError(f"n_phase_samples must be >= 2; got {n_phase_samples}.")
    if not hasattr(thermal, "with_amplitude"):
        raise ValueError(
            "Sinusoidal lock-in modulation requires a ThermalModel supporting .with_amplitude(delta_T_max)."
        )

    if delta_T_dc is None or delta_T_ac is None:
        dt_max = getattr(thermal, "delta_T_max", None)
        if dt_max is None:
            raise ValueError(
                "delta_T_dc and delta_T_ac must be provided when ThermalModel has no delta_T_max attribute."
            )
        dT_dc_val = 0.5 * float(dt_max) if delta_T_dc is None else float(delta_T_dc)
        dT_ac_val = 0.5 * float(dt_max) if delta_T_ac is None else float(delta_T_ac)
    else:
        dT_dc_val = float(delta_T_dc)
        dT_ac_val = float(delta_T_ac)

    if not (math.isfinite(dT_dc_val) and math.isfinite(dT_ac_val)):
        raise ValueError("delta_T_dc and delta_T_ac must be finite.")

    m_idx = np.arange(n_phase_samples, dtype=np.float64)
    theta = math.pi * (m_idx + 0.5) / n_phase_samples
    dT_samples = dT_dc_val + dT_ac_val * np.cos(theta)

    phase_voltages = np.empty(n_phase_samples, dtype=np.float64)
    all_ok = dark_ok
    for idx in range(n_phase_samples):
        th_m = thermal.with_amplitude(float(dT_samples[idx]))  # type: ignore[attr-defined]
        res = solver.solve_for_laser(
            th_m,
            float(x_L),
            float(y_L),
            T0,
            I_bias,
            initial_phi=prev_phi,
            initial_state=prev_state,
        )
        phase_voltages[idx] = res.V_probes
        all_ok = all_ok and res.convergence.converged
        if res.convergence.converged:
            prev_phi = res.phi
            prev_state = res.meta.get("stream_function")

    V_dc = float(np.mean(phase_voltages))
    V_k_amp = float((2.0 / n_phase_samples) * np.sum(phase_voltages * np.cos(harmonic * theta)))
    if convention == "peak_to_peak":
        V_lockin = 2.0 * V_k_amp
    elif convention == "fundamental_amp":
        V_lockin = V_k_amp
    else:
        V_lockin = V_k_amp / math.sqrt(2.0)

    peak_res = solver.solve_for_laser(
        thermal.with_amplitude(dT_dc_val + dT_ac_val),  # type: ignore[attr-defined]
        float(x_L),
        float(y_L),
        T0,
        I_bias,
        initial_phi=prev_phi,
        initial_state=prev_state,
    )
    all_ok = all_ok and peak_res.convergence.converged
    if peak_res.convergence.converged:
        prev_phi = peak_res.phi
        prev_state = peak_res.meta.get("stream_function")

    return LockInResult(
        x_L=float(x_L),
        y_L=float(y_L),
        modulation=modulation,
        convention=convention,
        harmonic=harmonic,
        V_dc=V_dc,
        V_lockin=V_lockin,
        V_on=peak_res.V_probes,
        V_dark=V_dark,
        phase_voltages=phase_voltages,
    ), bool(all_ok), prev_phi, prev_state


def _solve_lockin_scan_row(
    solver: TransportSolver | ScreeningSolver,
    thermal: ThermalModel,
    x_positions: FloatArray,
    y_val: float,
    T0: float,
    I_bias: float,
    modulation: LockInModulation,
    convention: LockInConvention,
    harmonic: int,
    delta_T_dc: float | None,
    delta_T_ac: float | None,
    n_phase_samples: int,
    V_dark: float,
    dark_converged: bool,
    warm_start: bool,
    initial_phi: FloatArray | None,
    initial_state: object | None = None,
) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """Top-level picklable worker for parallel lock-in scan lines."""
    nx_scan = x_positions.size
    v_lockin_row = np.empty(nx_scan, dtype=np.float64)
    v_dc_row = np.empty(nx_scan, dtype=np.float64)
    conv_row = np.empty(nx_scan, dtype=bool)

    prev_phi = initial_phi if warm_start else None
    prev_state = initial_state if warm_start else None
    for ix in range(nx_scan):
        lres, ok, next_phi, next_state = _compute_lockin_point(
            solver,
            thermal,
            float(x_positions[ix]),
            float(y_val),
            T0,
            I_bias,
            modulation=modulation,
            convention=convention,
            harmonic=harmonic,
            delta_T_dc=delta_T_dc,
            delta_T_ac=delta_T_ac,
            n_phase_samples=n_phase_samples,
            V_dark_cache=V_dark,
            initial_phi=prev_phi if warm_start else None,
            initial_state=prev_state if warm_start else None,
        )
        v_lockin_row[ix] = lres.V_lockin
        v_dc_row[ix] = lres.V_dc
        conv_row[ix] = ok and dark_converged and math.isfinite(lres.V_lockin)
        if warm_start and ok:
            prev_phi = next_phi
            prev_state = next_state

    return v_lockin_row, v_dc_row, conv_row


def _solve_scan_row(
    solver: TransportSolver | ScreeningSolver,
    thermal: ThermalModel,
    x_positions: FloatArray,
    y_val: float,
    T0: float,
    I_bias: float,
    warm_start: bool,
    store_full_results: bool,
    initial_phi: FloatArray | None,
    initial_state: object | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    np.ndarray,
    list[SimulationResult] | None,
]:
    """Top-level picklable worker for parallel scan lines."""
    nx_scan = x_positions.size
    v_row = np.empty(nx_scan, dtype=np.float64)
    vs_row = np.empty(nx_scan, dtype=np.float64)
    it_row = np.empty(nx_scan, dtype=np.float64)
    mt_row = np.empty(nx_scan, dtype=np.float64)
    conv_row = np.empty(nx_scan, dtype=bool)
    res_row: list[SimulationResult] | None = [] if store_full_results else None

    mask = solver.geometry.mask
    prev_phi = initial_phi if warm_start else None
    prev_state = initial_state if warm_start else None
    for ix in range(nx_scan):
        res = solver.solve_for_laser(
            thermal,
            float(x_positions[ix]),
            float(y_val),
            T0,
            I_bias,
            initial_phi=prev_phi if warm_start else None,
            initial_state=prev_state if warm_start else None,
        )
        v_row[ix] = res.V_probes
        vs_row[ix] = res.V_source
        it_row[ix] = res.I_total
        mt_row[ix] = float(np.max(res.T[mask]))
        conv_row[ix] = res.convergence.converged
        if warm_start and res.convergence.converged:
            prev_phi = res.phi
            prev_state = res.meta.get("stream_function")
        if res_row is not None:
            res_row.append(res)

    return v_row, vs_row, it_row, mt_row, conv_row, res_row


def _solve_scan_row_indexed(
    iy: int,
    solver: TransportSolver | ScreeningSolver,
    thermal: ThermalModel,
    x_positions: FloatArray,
    y_val: float,
    T0: float,
    I_bias: float,
    warm_start: bool,
    store_full_results: bool,
    initial_phi: FloatArray | None,
    initial_state: object | None = None,
) -> tuple[
    int,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    np.ndarray,
    list[SimulationResult] | None,
]:
    """Indexed wrapper around `_solve_scan_row` for unordered parallel row streaming."""
    return (
        iy,
        *_solve_scan_row(
            solver,
            thermal,
            x_positions,
            y_val,
            T0,
            I_bias,
            warm_start,
            store_full_results,
            initial_phi,
            initial_state,
        ),
    )


def _solve_lockin_scan_row_indexed(
    iy: int,
    solver: TransportSolver | ScreeningSolver,
    thermal: ThermalModel,
    x_positions: FloatArray,
    y_val: float,
    T0: float,
    I_bias: float,
    modulation: LockInModulation,
    convention: LockInConvention,
    harmonic: int,
    delta_T_dc: float | None,
    delta_T_ac: float | None,
    n_phase_samples: int,
    V_dark: float,
    dark_converged: bool,
    warm_start: bool,
    initial_phi: FloatArray | None,
    initial_state: object | None = None,
) -> tuple[int, FloatArray, FloatArray, np.ndarray]:
    """Indexed wrapper around `_solve_lockin_scan_row` for unordered parallel row streaming."""
    return (
        iy,
        *_solve_lockin_scan_row(
            solver,
            thermal,
            x_positions,
            y_val,
            T0,
            I_bias,
            modulation,
            convention,
            harmonic,
            delta_T_dc,
            delta_T_ac,
            n_phase_samples,
            V_dark,
            dark_converged,
            warm_start,
            initial_phi,
            initial_state,
        ),
    )


class SLMSimulator:
    """High-level coordinator connecting SampleGeometry, ThermalModel, ConstitutiveModel, and TransportSolver."""

    def __init__(
        self,
        geometry: SampleGeometry,
        thermal: ThermalModel,
        constitutive: ConstitutiveModel | MaterialParameters | str,
        T0: float,
        I_bias: float,
        solver_config: SolverConfig | None = None,
        screening: ScreeningConfig | bool | None = None,
    ) -> None:
        """Initialize simulator with default bath temperature T0 [K] and bias value I_bias [A] (or V in voltage mode).

        constitutive accepts a ConstitutiveModel, a MaterialParameters instance, or a material name str
        (resolved via the materials library and wrapped in SmoothTwoFluidModel).
        Set screening=True or pass ScreeningConfig(...) to enable 2D London-Pearl + Biot-Savart self-screening.
        """
        T0_f = float(T0)
        I_f = float(I_bias)
        if not math.isfinite(T0_f) or T0_f <= 0.0:
            raise ValueError(f"SLMSimulator.T0 must be finite and > 0 K; got {T0!r}.")
        if not math.isfinite(I_f):
            raise ValueError(f"SLMSimulator.I_bias must be finite; got {I_bias!r}.")

        if isinstance(constitutive, str):
            resolved_constitutive: ConstitutiveModel = SmoothTwoFluidModel(get_material(constitutive))
        elif isinstance(constitutive, MaterialParameters):
            resolved_constitutive = SmoothTwoFluidModel(constitutive)
        else:
            resolved_constitutive = constitutive

        self._geometry = geometry
        self._thermal = thermal
        self._constitutive = resolved_constitutive
        self._T0 = T0_f
        self._I_bias = I_f
        if isinstance(screening, ScreeningConfig):
            self._solver: TransportSolver | ScreeningSolver = ScreeningSolver(
                geometry, resolved_constitutive, screening
            )
        elif screening:
            self._solver = ScreeningSolver(geometry, resolved_constitutive, ScreeningConfig())
        else:
            self._solver = TransportSolver(geometry, resolved_constitutive, solver_config)

    @property
    def geometry(self) -> SampleGeometry:
        """Return SampleGeometry."""
        return self._geometry

    @property
    def thermal(self) -> ThermalModel:
        """Return default ThermalModel."""
        return self._thermal

    @property
    def constitutive(self) -> ConstitutiveModel:
        """Return ConstitutiveModel."""
        return self._constitutive

    @property
    def solver(self) -> TransportSolver | ScreeningSolver:
        """Return underlying transport/screening solver."""
        return self._solver

    @property
    def screening_enabled(self) -> bool:
        """Return True when 2D Pearl + Biot-Savart self-screening is active."""
        return isinstance(self._solver, ScreeningSolver)

    def evaluate(
        self,
        x_L: float,
        y_L: float,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
        bias_mode: BiasMode | None = None,
        initial_phi: FloatArray | None = None,
        initial_state: object | None = None,
    ) -> SimulationResult:
        """Core single-spot function: given laser center (x_L, y_L) [m], compute T, J_s, J_n, J, E, phi, and V."""
        T0_use = self._T0 if T0 is None else float(T0)
        I_use = self._I_bias if I_bias is None else float(I_bias)
        th_use = self._thermal if thermal is None else thermal
        return self._solver.solve_for_laser(
            th_use,
            float(x_L),
            float(y_L),
            T0_use,
            I_use,
            bias_mode=bias_mode,
            initial_phi=initial_phi,
            initial_state=initial_state,
        )

    def dark_state(
        self,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        bias_mode: BiasMode | None = None,
    ) -> SimulationResult:
        """Solve unilluminated state (ΔT = 0 everywhere at T = T0)."""
        T0_use = self._T0 if T0 is None else float(T0)
        I_use = self._I_bias if I_bias is None else float(I_bias)
        res = self._solver.solve_for_laser(
            UniformTemperature(0.0),
            0.0,
            0.0,
            T0_use,
            I_use,
            bias_mode=bias_mode,
        )
        res.x_L = None
        res.y_L = None
        return res

    def photoresponse(
        self,
        x_L: float,
        y_L: float,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
    ) -> tuple[float, SimulationResult, SimulationResult]:
        """Return (ΔV = V_on - V_dark, on_result, dark_result) at (x_L, y_L)."""
        dark_res = self.dark_state(T0=T0, I_bias=I_bias)
        on_res = self.evaluate(
            x_L,
            y_L,
            T0=T0,
            I_bias=I_bias,
            thermal=thermal,
            initial_phi=dark_res.phi if dark_res.convergence.converged else None,
            initial_state=dark_res.meta.get("stream_function") if dark_res.convergence.converged else None,
        )
        return on_res.V_probes - dark_res.V_probes, on_res, dark_res

    def scan(
        self,
        x_positions: FloatArray,
        y_positions: FloatArray,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
        warm_start: bool = True,
        store_full_results: bool = False,
        n_jobs: int = 1,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        partial_callback: Callable[[ScanResult], None] | None = None,
    ) -> ScanResult:
        """Run a 2D SLM raster scan over (x_positions, y_positions) [m].

        When n_jobs == 1 and warm_start == True, traverses in serpentine order passing prior phi.
        When n_jobs != 1 (uses joblib), runs independent scan lines in parallel with per-line warm start.
        """
        x_arr = np.asarray(x_positions, dtype=np.float64)
        y_arr = np.asarray(y_positions, dtype=np.float64)
        if x_arr.ndim != 1 or x_arr.size == 0 or not np.all(np.isfinite(x_arr)):
            raise ValueError("x_positions must be a non-empty finite 1D array.")
        if y_arr.ndim != 1 or y_arr.size == 0 or not np.all(np.isfinite(y_arr)):
            raise ValueError("y_positions must be a non-empty finite 1D array.")

        _check_cancelled(cancel_check)

        T0_use = self._T0 if T0 is None else float(T0)
        I_use = self._I_bias if I_bias is None else float(I_bias)
        th_use = self._thermal if thermal is None else thermal

        dark_res = self.dark_state(T0=T0_use, I_bias=I_use)
        V_dark = dark_res.V_probes

        ny_scan = y_arr.size
        nx_scan = x_arr.size
        total_steps = ny_scan * nx_scan
        completed = 0
        V_map = np.full((ny_scan, nx_scan), np.nan, dtype=np.float64)
        V_source_map = np.full((ny_scan, nx_scan), np.nan, dtype=np.float64)
        I_total_map = np.full((ny_scan, nx_scan), np.nan, dtype=np.float64)
        max_T_map = np.full((ny_scan, nx_scan), np.nan, dtype=np.float64)
        converged_map = np.zeros((ny_scan, nx_scan), dtype=bool)
        results_grid: list[list[SimulationResult]] | None = (
            [[None] * nx_scan for _ in range(ny_scan)] if store_full_results else None  # type: ignore[list-item]
        )

        def _emit_partial() -> None:
            if partial_callback is None:
                return
            v_copy = V_map.copy()
            partial_callback(
                ScanResult(
                    x_positions=x_arr.copy(),
                    y_positions=y_arr.copy(),
                    V_map=v_copy,
                    V_dark=V_dark,
                    delta_V_map=v_copy - V_dark,
                    V_source_map=V_source_map.copy(),
                    I_total_map=I_total_map.copy(),
                    max_T_map=max_T_map.copy(),
                    converged_map=converged_map.copy(),
                    results_grid=None,
                )
            )

        mask = self._geometry.mask
        if n_jobs == 1:
            prev_phi: FloatArray | None = dark_res.phi if (warm_start and dark_res.convergence.converged) else None
            prev_state: object | None = (
                dark_res.meta.get("stream_function")
                if (warm_start and dark_res.convergence.converged)
                else None
            )
            for iy in range(ny_scan):
                ix_order = (
                    range(nx_scan)
                    if (not warm_start or iy % 2 == 0)
                    else range(nx_scan - 1, -1, -1)
                )
                for ix in ix_order:
                    _check_cancelled(cancel_check)
                    res = self.evaluate(
                        float(x_arr[ix]),
                        float(y_arr[iy]),
                        T0=T0_use,
                        I_bias=I_use,
                        thermal=th_use,
                        initial_phi=prev_phi if warm_start else None,
                        initial_state=prev_state if warm_start else None,
                    )
                    V_map[iy, ix] = res.V_probes
                    V_source_map[iy, ix] = res.V_source
                    I_total_map[iy, ix] = res.I_total
                    max_T_map[iy, ix] = float(np.max(res.T[mask]))
                    converged_map[iy, ix] = res.convergence.converged
                    if warm_start and res.convergence.converged:
                        prev_phi = res.phi
                        prev_state = res.meta.get("stream_function")
                    if results_grid is not None:
                        results_grid[iy][ix] = res
                    completed += 1
                    _report_progress(
                        progress_callback,
                        completed,
                        total_steps,
                        f"Scan point {completed}/{total_steps}",
                    )
                    _emit_partial()
        else:
            init_phi = dark_res.phi if (warm_start and dark_res.convergence.converged) else None
            init_state = (
                dark_res.meta.get("stream_function")
                if (warm_start and dark_res.convergence.converged)
                else None
            )
            rows_done = 0
            with Parallel(n_jobs=n_jobs, return_as="generator_unordered") as parallel:
                for iy, v_row, vs_row, it_row, mt_row, conv_row, res_row in parallel(
                    delayed(_solve_scan_row_indexed)(
                        iy,
                        self._solver,
                        th_use,
                        x_arr,
                        float(y_arr[iy]),
                        T0_use,
                        I_use,
                        warm_start,
                        store_full_results,
                        init_phi,
                        init_state,
                    )
                    for iy in range(ny_scan)
                ):
                    _check_cancelled(cancel_check)
                    V_map[iy, :] = v_row
                    V_source_map[iy, :] = vs_row
                    I_total_map[iy, :] = it_row
                    max_T_map[iy, :] = mt_row
                    converged_map[iy, :] = conv_row
                    if results_grid is not None and res_row is not None:
                        results_grid[iy] = res_row
                    rows_done += 1
                    completed += nx_scan
                    _report_progress(
                        progress_callback,
                        completed,
                        total_steps,
                        f"Scan row {rows_done}/{ny_scan}",
                    )
                    _emit_partial()

        return ScanResult(
            x_positions=x_arr.copy(),
            y_positions=y_arr.copy(),
            V_map=V_map,
            V_dark=V_dark,
            delta_V_map=V_map - V_dark,
            V_source_map=V_source_map,
            I_total_map=I_total_map,
            max_T_map=max_T_map,
            converged_map=converged_map,
            results_grid=results_grid,
        )

    def line_scan(
        self,
        x_positions: FloatArray,
        y_positions: FloatArray,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
        warm_start: bool = True,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[FloatArray, list[SimulationResult]]:
        """Evaluate along a 1D path defined by equal-length arrays (x_positions, y_positions); return (V_array, results)."""
        x_arr = np.asarray(x_positions, dtype=np.float64)
        y_arr = np.asarray(y_positions, dtype=np.float64)
        if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size != y_arr.size or x_arr.size == 0:
            raise ValueError(
                "x_positions and y_positions must be non-empty 1D arrays of equal length; "
                f"got shapes {x_arr.shape} and {y_arr.shape}."
            )
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("x_positions and y_positions must be finite.")

        _check_cancelled(cancel_check)

        T0_use = self._T0 if T0 is None else float(T0)
        I_use = self._I_bias if I_bias is None else float(I_bias)
        th_use = self._thermal if thermal is None else thermal

        total_steps = x_arr.size
        V_arr = np.empty(total_steps, dtype=np.float64)
        results: list[SimulationResult] = []
        prev_phi: FloatArray | None = None
        prev_state: object | None = None
        for idx in range(total_steps):
            _check_cancelled(cancel_check)
            res = self.evaluate(
                float(x_arr[idx]),
                float(y_arr[idx]),
                T0=T0_use,
                I_bias=I_use,
                thermal=th_use,
                initial_phi=prev_phi if warm_start else None,
                initial_state=prev_state if warm_start else None,
            )
            V_arr[idx] = res.V_probes
            results.append(res)
            if warm_start and res.convergence.converged:
                prev_phi = res.phi
                prev_state = res.meta.get("stream_function")
            _report_progress(
                progress_callback,
                idx + 1,
                total_steps,
                f"Line scan point {idx + 1}/{total_steps}",
            )
        return V_arr, results

    def iv_curve(
        self,
        currents: FloatArray,
        *,
        x_L: float | None = None,
        y_L: float | None = None,
        T0: float | None = None,
        thermal: ThermalModel | None = None,
        illuminated: bool = False,
        warm_start: bool = True,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> IVCurveResult:
        """Sweep bias currents in ascending order (with optional laser at x_L, y_L when illuminated=True)."""
        curr_arr = np.asarray(currents, dtype=np.float64)
        if curr_arr.ndim != 1 or curr_arr.size == 0 or not np.all(np.isfinite(curr_arr)):
            raise ValueError("currents must be a non-empty finite 1D array.")

        _check_cancelled(cancel_check)

        T0_use = self._T0 if T0 is None else float(T0)
        if illuminated:
            if x_L is None or y_L is None:
                raise ValueError("x_L and y_L must be provided when illuminated=True.")
            th_use: ThermalModel = self._thermal if thermal is None else thermal
            xL_use = float(x_L)
            yL_use = float(y_L)
        else:
            th_use = UniformTemperature(0.0)
            xL_use = 0.0
            yL_use = 0.0

        order = np.argsort(curr_arr, kind="mergesort")
        curr_sorted = curr_arr[order]
        total_steps = curr_sorted.size

        volt_sorted = np.empty(total_steps, dtype=np.float64)
        src_sorted = np.empty(total_steps, dtype=np.float64)
        conv_sorted = np.empty(total_steps, dtype=bool)
        prev_phi: FloatArray | None = None
        prev_state: object | None = None
        for k, i_val in enumerate(curr_sorted):
            _check_cancelled(cancel_check)
            res = self._solver.solve_for_laser(
                th_use,
                xL_use,
                yL_use,
                T0_use,
                float(i_val),
                initial_phi=prev_phi if warm_start else None,
                initial_state=prev_state if warm_start else None,
            )
            volt_sorted[k] = res.V_probes
            src_sorted[k] = res.V_source
            conv_sorted[k] = res.convergence.converged
            if warm_start and res.convergence.converged:
                prev_phi = res.phi
                prev_state = res.meta.get("stream_function")
            _report_progress(
                progress_callback,
                k + 1,
                total_steps,
                f"IV point {k + 1}/{total_steps} (I={float(i_val):.3e} A)",
            )

        if curr_sorted.size >= 2:
            if np.any(np.diff(curr_sorted) == 0.0):
                dR_sorted = np.full(curr_sorted.size, np.nan, dtype=np.float64)
            else:
                dR_sorted = np.gradient(volt_sorted, curr_sorted)
        else:
            dR_sorted = np.full(1, np.nan, dtype=np.float64)

        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(order.size)

        return IVCurveResult(
            currents=curr_arr.copy(),
            voltages=volt_sorted[inv_order],
            source_voltages=src_sorted[inv_order],
            differential_resistance=dR_sorted[inv_order],
            converged=conv_sorted[inv_order],
            x_L=float(x_L) if illuminated else None,
            y_L=float(y_L) if illuminated else None,
            T0=T0_use,
        )

    def _lockin_response_impl(
        self,
        x_L: float,
        y_L: float,
        *,
        modulation: LockInModulation = "chopped",
        convention: LockInConvention = "fundamental_rms",
        harmonic: int = 1,
        delta_T_dc: float | None = None,
        delta_T_ac: float | None = None,
        n_phase_samples: int = 16,
        T0: float | None = None,
        I_bias: float | None = None,
        V_dark_cache: float | None = None,
        initial_phi: FloatArray | None = None,
        initial_state: object | None = None,
    ) -> tuple[LockInResult, bool]:
        T0_use = self._T0 if T0 is None else float(T0)
        I_use = self._I_bias if I_bias is None else float(I_bias)
        lres, ok, _, _ = _compute_lockin_point(
            self._solver,
            self._thermal,
            x_L,
            y_L,
            T0_use,
            I_use,
            modulation=modulation,
            convention=convention,
            harmonic=harmonic,
            delta_T_dc=delta_T_dc,
            delta_T_ac=delta_T_ac,
            n_phase_samples=n_phase_samples,
            V_dark_cache=V_dark_cache,
            initial_phi=initial_phi,
            initial_state=initial_state,
        )
        return lres, ok

    def lockin_response(
        self,
        x_L: float,
        y_L: float,
        *,
        modulation: LockInModulation = "chopped",
        convention: LockInConvention = "fundamental_rms",
        harmonic: int = 1,
        delta_T_dc: float | None = None,
        delta_T_ac: float | None = None,
        n_phase_samples: int = 16,
        T0: float | None = None,
        I_bias: float | None = None,
        V_dark_cache: float | None = None,
    ) -> LockInResult:
        """Compute quasi-static kHz lock-in voltage response at (x_L, y_L)."""
        lres, _ = self._lockin_response_impl(
            x_L,
            y_L,
            modulation=modulation,
            convention=convention,
            harmonic=harmonic,
            delta_T_dc=delta_T_dc,
            delta_T_ac=delta_T_ac,
            n_phase_samples=n_phase_samples,
            T0=T0,
            I_bias=I_bias,
            V_dark_cache=V_dark_cache,
        )
        return lres

    def lockin_scan(
        self,
        x_positions: FloatArray,
        y_positions: FloatArray,
        *,
        modulation: LockInModulation = "chopped",
        convention: LockInConvention = "fundamental_rms",
        harmonic: int = 1,
        delta_T_dc: float | None = None,
        delta_T_ac: float | None = None,
        n_phase_samples: int = 16,
        T0: float | None = None,
        I_bias: float | None = None,
        warm_start: bool = True,
        n_jobs: int = 1,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        partial_callback: Callable[[LockInScanResult], None] | None = None,
    ) -> LockInScanResult:
        """Run a 2D SLM raster scan returning lock-in harmonic voltage map V_lockin(x_L, y_L)."""
        x_arr = np.asarray(x_positions, dtype=np.float64)
        y_arr = np.asarray(y_positions, dtype=np.float64)
        if x_arr.ndim != 1 or x_arr.size == 0 or not np.all(np.isfinite(x_arr)):
            raise ValueError("x_positions must be a non-empty finite 1D array.")
        if y_arr.ndim != 1 or y_arr.size == 0 or not np.all(np.isfinite(y_arr)):
            raise ValueError("y_positions must be a non-empty finite 1D array.")

        _check_cancelled(cancel_check)

        T0_use = self._T0 if T0 is None else float(T0)
        I_use = self._I_bias if I_bias is None else float(I_bias)

        dark_res = self.dark_state(T0=T0_use, I_bias=I_use)
        V_dark = dark_res.V_probes
        dark_ok = dark_res.convergence.converged

        ny_scan = y_arr.size
        nx_scan = x_arr.size
        total_steps = ny_scan * nx_scan
        completed = 0
        V_lockin_map = np.full((ny_scan, nx_scan), np.nan, dtype=np.float64)
        V_dc_map = np.full((ny_scan, nx_scan), np.nan, dtype=np.float64)
        converged_map = np.zeros((ny_scan, nx_scan), dtype=bool)

        def _emit_partial() -> None:
            if partial_callback is None:
                return
            partial_callback(
                LockInScanResult(
                    x_positions=x_arr.copy(),
                    y_positions=y_arr.copy(),
                    V_lockin_map=V_lockin_map.copy(),
                    V_dc_map=V_dc_map.copy(),
                    converged_map=converged_map.copy(),
                    modulation=modulation,
                    convention=convention,
                    harmonic=harmonic,
                )
            )

        init_phi = dark_res.phi if (warm_start and dark_ok) else None
        init_state = dark_res.meta.get("stream_function") if (warm_start and dark_ok) else None

        if n_jobs == 1:
            prev_phi = init_phi
            prev_state = init_state
            for iy in range(ny_scan):
                ix_order = (
                    range(nx_scan)
                    if (not warm_start or iy % 2 == 0)
                    else range(nx_scan - 1, -1, -1)
                )
                for ix in ix_order:
                    _check_cancelled(cancel_check)
                    lres, ok, next_phi, next_state = _compute_lockin_point(
                        self._solver,
                        self._thermal,
                        float(x_arr[ix]),
                        float(y_arr[iy]),
                        T0_use,
                        I_use,
                        modulation=modulation,
                        convention=convention,
                        harmonic=harmonic,
                        delta_T_dc=delta_T_dc,
                        delta_T_ac=delta_T_ac,
                        n_phase_samples=n_phase_samples,
                        V_dark_cache=V_dark,
                        initial_phi=prev_phi if warm_start else None,
                        initial_state=prev_state if warm_start else None,
                    )
                    V_lockin_map[iy, ix] = lres.V_lockin
                    V_dc_map[iy, ix] = lres.V_dc
                    converged_map[iy, ix] = ok and dark_ok and math.isfinite(lres.V_lockin)
                    if warm_start and ok:
                        prev_phi = next_phi
                        prev_state = next_state
                    completed += 1
                    _report_progress(
                        progress_callback,
                        completed,
                        total_steps,
                        f"Lock-in scan point {completed}/{total_steps}",
                    )
                    _emit_partial()
        else:
            rows_done = 0
            with Parallel(n_jobs=n_jobs, return_as="generator_unordered") as parallel:
                for iy, vl_row, vdc_row, conv_row in parallel(
                    delayed(_solve_lockin_scan_row_indexed)(
                        iy,
                        self._solver,
                        self._thermal,
                        x_arr,
                        float(y_arr[iy]),
                        T0_use,
                        I_use,
                        modulation,
                        convention,
                        harmonic,
                        delta_T_dc,
                        delta_T_ac,
                        n_phase_samples,
                        V_dark,
                        dark_ok,
                        warm_start,
                        init_phi,
                        init_state,
                    )
                    for iy in range(ny_scan)
                ):
                    _check_cancelled(cancel_check)
                    V_lockin_map[iy, :] = vl_row
                    V_dc_map[iy, :] = vdc_row
                    converged_map[iy, :] = conv_row
                    rows_done += 1
                    completed += nx_scan
                    _report_progress(
                        progress_callback,
                        completed,
                        total_steps,
                        f"Lock-in scan row {rows_done}/{ny_scan}",
                    )
                    _emit_partial()

        return LockInScanResult(
            x_positions=x_arr.copy(),
            y_positions=y_arr.copy(),
            V_lockin_map=V_lockin_map,
            V_dc_map=V_dc_map,
            converged_map=converged_map,
            modulation=modulation,
            convention=convention,
            harmonic=harmonic,
        )
