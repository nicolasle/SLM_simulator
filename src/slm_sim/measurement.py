from __future__ import annotations

import numpy as np
from .geometry import SampleGeometry
from .solver import eval_q1_probe
from .types import FloatArray, ProbeSpec, SimulationResult


def _resolve_thickness_grid(
    geometry: SampleGeometry,
    result: SimulationResult,
    thickness: float | None,
) -> FloatArray:
    if thickness is not None:
        t_val = float(thickness)
        if not np.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"thickness must be finite and > 0; got {thickness!r}.")
        return np.full(geometry.mask.shape, t_val, dtype=np.float64)
    if geometry.thickness_map is not None:
        return geometry.thickness_map
    if "thickness" in result.meta:
        t_meta = float(result.meta["thickness"])  # type: ignore[arg-type]
        if np.isfinite(t_meta) and t_meta > 0.0:
            return np.full(geometry.mask.shape, t_meta, dtype=np.float64)
    raise ValueError(
        "Unable to resolve film thickness: pass `thickness`, set `geometry.thickness_map`, "
        "or provide `result.meta['thickness']`."
    )


def measure_probe_potential(
    geometry: SampleGeometry,
    phi_grid: FloatArray,
    probe: ProbeSpec,
) -> float:
    """Measure Q1-interpolated potential [V] at a point or length-averaged segment ProbeSpec."""
    return eval_q1_probe(geometry, phi_grid, probe)


def measure_voltage(
    geometry: SampleGeometry,
    phi_grid: FloatArray,
    probe_pos: ProbeSpec | None = None,
    probe_neg: ProbeSpec | None = None,
) -> float:
    """Return V = phi(probe_pos) - phi(probe_neg) [V], defaulting to geometry's primary V+/V- probes."""
    p_pos = geometry.probe_pos if probe_pos is None else probe_pos
    p_neg = geometry.probe_neg if probe_neg is None else probe_neg
    return eval_q1_probe(geometry, phi_grid, p_pos) - eval_q1_probe(geometry, phi_grid, p_neg)


def measure_voltage_between_points(
    geometry: SampleGeometry,
    result_or_phi: SimulationResult | FloatArray,
    p_pos: tuple[float, float],
    p_neg: tuple[float, float],
) -> float:
    """Convenience wrapper measuring V = phi(x1, y1) - phi(x2, y2) [V] between two (x, y) coordinates."""
    phi_grid = result_or_phi.phi if isinstance(result_or_phi, SimulationResult) else result_or_phi
    pr_pos = ProbeSpec(name="custom_pos", kind="point", x=float(p_pos[0]), y=float(p_pos[1]))
    pr_neg = ProbeSpec(name="custom_neg", kind="point", x=float(p_neg[0]), y=float(p_neg[1]))
    return eval_q1_probe(geometry, phi_grid, pr_pos) - eval_q1_probe(geometry, phi_grid, pr_neg)


def compute_cross_section_current(
    geometry: SampleGeometry,
    result: SimulationResult,
    x_coord: float,
    thickness: float | None = None,
) -> float:
    """Integrate sheet current I(x) = ∫ Jx(x, y) * d(x, y) dy [A] across active cells at nearest column to x_coord.

    Thickness resolution order: explicit `thickness` arg -> `geometry.thickness_map` -> `result.meta["thickness"]`
    (which `TransportSolver.solve()` always populates from `constitutive.material.thickness`).
    """
    d_grid = _resolve_thickness_grid(geometry, result, thickness)
    ix = int(np.argmin(np.abs(geometry.x_centers - float(x_coord))))
    active_col = geometry.mask[:, ix]
    if not np.any(active_col):
        return 0.0
    jx_col = result.Jx[active_col, ix]
    d_col = d_grid[active_col, ix]
    return float(np.sum(jx_col * d_col) * geometry.dy)


def compute_normal_fraction(result: SimulationResult) -> FloatArray:
    """Compute local normal current fraction |J_n| / (|J_n| + |J_s|), shape (ny, nx), NaN where |J|==0 or outside mask."""
    denom = result.Jn_mag + result.Js_mag
    valid = np.isfinite(denom) & (denom > 0.0) & np.isfinite(result.J_mag) & (result.J_mag > 0.0)
    out = np.full(result.J_mag.shape, np.nan, dtype=np.float64)
    out[valid] = result.Jn_mag[valid] / denom[valid]
    return out


def compute_power_dissipation(
    geometry: SampleGeometry,
    result: SimulationResult,
    thickness: float | None = None,
) -> float:
    """Compute total Joule power dissipation P = ∫ d * (J · E) dA [W] over active cells.

    Thickness resolution order: explicit `thickness` arg -> `geometry.thickness_map` -> `result.meta["thickness"]`.
    """
    d_grid = _resolve_thickness_grid(geometry, result, thickness)
    mask = geometry.mask
    dA = geometry.dx * geometry.dy
    return float(np.sum(d_grid[mask] * result.dissipation[mask]) * dA)


def verify_current_conservation(
    geometry: SampleGeometry,
    result: SimulationResult,
    x_positions: FloatArray | None = None,
    thickness: float | None = None,
) -> tuple[FloatArray, float]:
    """Evaluate cross-sectional current I(x) at selected x columns and max relative error |I(x) - I_total| / |I_total|."""
    x_arr = geometry.x_centers if x_positions is None else np.asarray(x_positions, dtype=np.float64)
    I_vals = np.array(
        [compute_cross_section_current(geometry, result, float(xv), thickness=thickness) for xv in x_arr],
        dtype=np.float64,
    )
    I_ref = abs(result.I_total)
    if I_ref == 0.0:
        max_err = float(np.max(np.abs(I_vals))) if I_vals.size > 0 else 0.0
    else:
        max_err = float(np.max(np.abs(I_vals - result.I_total)) / I_ref) if I_vals.size > 0 else 0.0
    return I_vals, max_err
