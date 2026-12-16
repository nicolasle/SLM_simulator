from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from .geometry import SampleGeometry
from .measurement import compute_normal_fraction
from .types import IVCurveResult, LockInScanResult, ProbeSpec, ScanResult, SimulationResult

_CURRENT_SCALES = {"A": 1.0, "mA": 1.0e3, "uA": 1.0e6}
_CURRENT_LABELS = {"A": "A", "mA": "mA", "uA": r"$\mu$A"}
_VOLTAGE_SCALES = {"V": 1.0, "mV": 1.0e3, "uV": 1.0e6}
_VOLTAGE_LABELS = {"V": "V", "mV": "mV", "uV": r"$\mu$V"}


def _ensure_ax(ax: Axes | None, figsize: tuple[float, float] = (7.0, 4.2)) -> tuple[Figure, Axes]:
    if ax is None:
        fig, created_ax = plt.subplots(figsize=figsize, constrained_layout=True)
        return fig, created_ax
    return ax.figure, ax


def _extent_um(geometry: SampleGeometry) -> list[float]:
    xmin, xmax, ymin, ymax = geometry.bounds
    return [xmin * 1e6, xmax * 1e6, ymin * 1e6, ymax * 1e6]


def _draw_mask_outline(geometry: SampleGeometry, ax: Axes, color: str = "white", lw: float = 1.0) -> None:
    # Pad mask with False outside grid so exterior boundary contours close cleanly
    ny, nx = geometry.mask.shape
    padded = np.zeros((ny + 2, nx + 2), dtype=np.float64)
    padded[1:-1, 1:-1] = geometry.mask.astype(np.float64)
    xc_pad = np.concatenate([
        [geometry.x_centers[0] - geometry.dx],
        geometry.x_centers,
        [geometry.x_centers[-1] + geometry.dx],
    ]) * 1e6
    yc_pad = np.concatenate([
        [geometry.y_centers[0] - geometry.dy],
        geometry.y_centers,
        [geometry.y_centers[-1] + geometry.dy],
    ]) * 1e6
    ax.contour(xc_pad, yc_pad, padded, levels=[0.5], colors=[color], linewidths=lw)


def _plot_probe(ax: Axes, probe: ProbeSpec, color: str, label: str | None = None) -> None:
    if probe.kind == "point":
        assert probe.x is not None and probe.y is not None
        ax.plot(probe.x * 1e6, probe.y * 1e6, marker="o", ms=6, color=color, label=label)
    else:
        assert (
            probe.x1 is not None
            and probe.y1 is not None
            and probe.x2 is not None
            and probe.y2 is not None
        )
        ax.plot(
            [probe.x1 * 1e6, probe.x2 * 1e6],
            [probe.y1 * 1e6, probe.y2 * 1e6],
            lw=3.0,
            color=color,
            label=label,
        )


def plot_geometry(
    geometry: SampleGeometry,
    ax: Axes | None = None,
    show_probes: bool = True,
    show_terminals: bool = True,
) -> tuple[Figure, Axes]:
    """Plot 2D bridge geometry mask, I+/I- terminals, and V+/V- probe lines in micrometers."""
    fig, ax = _ensure_ax(ax)
    data = np.where(geometry.mask, 1.0, np.nan)
    cmap = plt.get_cmap("Blues").with_extremes(bad="#f0f0f0")
    ax.imshow(
        data,
        origin="lower",
        extent=_extent_um(geometry),
        aspect="equal",
        cmap=cmap,
        vmin=0.0,
        vmax=1.3,
    )
    _draw_mask_outline(geometry, ax, color="black", lw=1.0)

    if show_terminals:
        sy, sx = np.nonzero(geometry.source_nodes)
        dy_i, dx_i = np.nonzero(geometry.drain_nodes)
        ax.plot(
            geometry.x_nodes[sx] * 1e6,
            geometry.y_nodes[sy] * 1e6,
            "s",
            ms=4,
            color="tab:red",
            label="I+ (source)",
        )
        ax.plot(
            geometry.x_nodes[dx_i] * 1e6,
            geometry.y_nodes[dy_i] * 1e6,
            "s",
            ms=4,
            color="tab:green",
            label="I- (drain)",
        )

    if show_probes:
        _plot_probe(ax, geometry.probe_pos, color="tab:orange", label=geometry.probe_pos.name)
        _plot_probe(ax, geometry.probe_neg, color="tab:purple", label=geometry.probe_neg.name)
        for name, pr in geometry.aux_probes.items():
            _plot_probe(ax, pr, color="tab:brown", label=name)

    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title("Sample Geometry")
    if show_terminals or show_probes:
        ax.legend(loc="best", fontsize=8)
    return fig, ax


def plot_temperature(
    geometry: SampleGeometry,
    result: SimulationResult,
    ax: Axes | None = None,
    cmap: str = "inferno",
) -> tuple[Figure, Axes]:
    """Plot 2D temperature map T(x, y) [K] with sample outline and laser center marker."""
    fig, ax = _ensure_ax(ax)
    cmap_obj = plt.get_cmap(cmap).with_extremes(bad="#e6e6e6")
    im = ax.imshow(
        result.T,
        origin="lower",
        extent=_extent_um(geometry),
        aspect="equal",
        cmap=cmap_obj,
    )
    _draw_mask_outline(geometry, ax, color="white", lw=0.9)
    if result.x_L is not None and result.y_L is not None:
        ax.plot(
            result.x_L * 1e6,
            result.y_L * 1e6,
            marker="+",
            ms=9,
            mew=1.8,
            color="cyan",
            label="Laser center",
        )
        ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, label="$T$ [K]")
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title("Temperature $T(x, y)$")
    return fig, ax


def plot_currents(
    geometry: SampleGeometry,
    result: SimulationResult,
    component: str = "total",
    ax: Axes | None = None,
    show_streamlines: bool = True,
    quiver_stride: int = 2,
) -> tuple[Figure, Axes]:
    """Plot 2D magnitude heatmap and vector/streamline overlay of J, J_s, J_n, or |J_n|/|J|."""
    if component == "total":
        mag = result.J_mag
        fx, fy = result.Jx, result.Jy
        title = r"Total Current $|\mathbf{J}|$"
        cbar_label = r"$|\mathbf{J}|$ [A/m$^2$]"
    elif component == "super":
        mag = result.Js_mag
        fx, fy = result.Jsx, result.Jsy
        title = r"Supercurrent $|\mathbf{J}_s|$"
        cbar_label = r"$|\mathbf{J}_s|$ [A/m$^2$]"
    elif component == "normal":
        mag = result.Jn_mag
        fx, fy = result.Jnx, result.Jny
        title = r"Normal Current $|\mathbf{J}_n|$"
        cbar_label = r"$|\mathbf{J}_n|$ [A/m$^2$]"
    elif component == "normal_fraction":
        mag = compute_normal_fraction(result)
        fx, fy = result.Jx, result.Jy
        title = r"Normal Fraction $|\mathbf{J}_n| / (|\mathbf{J}_n| + |\mathbf{J}_s|)$"
        cbar_label = "Normal fraction"
    else:
        raise ValueError(
            "component must be one of ('total', 'super', 'normal', 'normal_fraction'); "
            f"got {component!r}."
        )

    fig, ax = _ensure_ax(ax)
    cmap_obj = plt.get_cmap("viridis").with_extremes(bad="#e6e6e6")
    im = ax.imshow(
        mag,
        origin="lower",
        extent=_extent_um(geometry),
        aspect="equal",
        cmap=cmap_obj,
    )
    _draw_mask_outline(geometry, ax, color="white", lw=0.9)

    has_flow = bool(np.any(np.isfinite(fx[geometry.mask]) & (np.hypot(fx[geometry.mask], fy[geometry.mask]) > 0.0)))
    if has_flow:
        xc_um = geometry.x_centers * 1e6
        yc_um = geometry.y_centers * 1e6
        if show_streamlines:
            u = np.where(geometry.mask, fx, 0.0)
            v = np.where(geometry.mask, fy, 0.0)
            ax.streamplot(xc_um, yc_um, u, v, color="white", linewidth=0.7, density=1.1, arrowsize=0.8)
        elif quiver_stride >= 1:
            s = quiver_stride
            ax.quiver(
                xc_um[::s],
                yc_um[::s],
                np.where(geometry.mask, fx, np.nan)[::s, ::s],
                np.where(geometry.mask, fy, np.nan)[::s, ::s],
                color="white",
            )

    fig.colorbar(im, ax=ax, label=cbar_label)
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title(title)
    return fig, ax


def plot_potential(
    geometry: SampleGeometry,
    result: SimulationResult,
    ax: Axes | None = None,
    n_contours: int = 15,
) -> tuple[Figure, Axes]:
    """Plot electrostatic potential φ(x, y) [mV or uV] with equipotential contours."""
    fig, ax = _ensure_ax(ax)
    phi_vals = result.phi[np.isfinite(result.phi)]
    max_abs = float(np.max(np.abs(phi_vals))) if phi_vals.size else 0.0
    if max_abs < 1.0e-3:
        scale, unit = 1.0e6, r"$\mu$V"
    else:
        scale, unit = 1.0e3, "mV"

    phi_scaled = result.phi * scale
    x_um = geometry.x_nodes * 1e6
    y_um = geometry.y_nodes * 1e6

    cmap_obj = plt.get_cmap("coolwarm").with_extremes(bad="#e6e6e6")
    mesh = ax.pcolormesh(x_um, y_um, np.ma.masked_invalid(phi_scaled), shading="gouraud", cmap=cmap_obj)
    finite_scaled = phi_scaled[np.isfinite(phi_scaled)]
    if finite_scaled.size > 0 and float(np.max(finite_scaled) - np.min(finite_scaled)) > 0.0 and n_contours > 0:
        ax.contour(x_um, y_um, phi_scaled, levels=n_contours, colors="black", linewidths=0.5, alpha=0.6)
    _draw_mask_outline(geometry, ax, color="black", lw=0.9)
    ax.set_aspect("equal")
    fig.colorbar(mesh, ax=ax, label=rf"$\phi$ [{unit}]")
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title(r"Electrostatic Potential $\phi(x, y)$")
    return fig, ax


def _edges_from_centers(centers: np.ndarray, fallback_width: float = 1.0) -> np.ndarray:
    if centers.size == 1:
        return np.array([centers[0] - 0.5 * fallback_width, centers[0] + 0.5 * fallback_width])
    mids = 0.5 * (centers[:-1] + centers[1:])
    first = centers[0] - 0.5 * (centers[1] - centers[0])
    last = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return np.concatenate([[first], mids, [last]])


def plot_slm_map(
    scan_result: ScanResult | LockInScanResult,
    geometry: SampleGeometry | None = None,
    quantity: str = "delta_V",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot 2D SLM raster response V(x_L, y_L) or ΔV(x_L, y_L), optionally overlaid with bridge outline."""
    if isinstance(scan_result, LockInScanResult):
        if quantity in ("lockin", "delta_V", "V"):
            raw = scan_result.V_lockin_map
            label_base = rf"Lock-in $V_{{{scan_result.harmonic}}}$"
        elif quantity == "V_dc":
            raw = scan_result.V_dc_map
            label_base = r"Lock-in $V_{\mathrm{dc}}$"
        else:
            raise ValueError(f"Unsupported quantity for LockInScanResult: {quantity!r}.")
    else:
        if quantity == "delta_V":
            raw = scan_result.delta_V_map
            label_base = r"$\Delta V(x_L, y_L)$"
        elif quantity == "V":
            raw = scan_result.V_map
            label_base = r"$V(x_L, y_L)$"
        else:
            raise ValueError(f"Unsupported quantity for ScanResult: {quantity!r} (expected 'delta_V' or 'V').")

    max_abs = float(np.nanmax(np.abs(raw))) if raw.size else 0.0
    if max_abs < 1.0e-3:
        scale, unit = 1.0e6, r"$\mu$V"
    else:
        scale, unit = 1.0e3, "mV"

    fig, ax = _ensure_ax(ax)
    x_um = _edges_from_centers(scan_result.x_positions * 1e6)
    y_um = _edges_from_centers(scan_result.y_positions * 1e6)
    mesh = ax.pcolormesh(x_um, y_um, raw * scale, shading="flat", cmap="magma")
    if geometry is not None:
        _draw_mask_outline(geometry, ax, color="cyan", lw=1.0)
    ax.set_aspect("equal")
    fig.colorbar(mesh, ax=ax, label=f"{label_base} [{unit}]")
    ax.set_xlabel(r"$x_L$ [$\mu$m]")
    ax.set_ylabel(r"$y_L$ [$\mu$m]")
    ax.set_title(f"SLM Map: {label_base}")
    return fig, ax


def plot_iv_curve(
    iv_results: IVCurveResult | dict[str, IVCurveResult],
    ax: Axes | None = None,
    current_unit: str = "uA",
    voltage_unit: str = "mV",
) -> tuple[Figure, Axes]:
    """Plot one or more I-V curves (e.g. dark vs. illuminated)."""
    if current_unit not in _CURRENT_SCALES:
        raise ValueError(f"Unsupported current_unit {current_unit!r}; choose from {tuple(_CURRENT_SCALES)}.")
    if voltage_unit not in _VOLTAGE_SCALES:
        raise ValueError(f"Unsupported voltage_unit {voltage_unit!r}; choose from {tuple(_VOLTAGE_SCALES)}.")

    i_scale = _CURRENT_SCALES[current_unit]
    v_scale = _VOLTAGE_SCALES[voltage_unit]
    fig, ax = _ensure_ax(ax, figsize=(6.5, 4.2))

    curves = {"I-V": iv_results} if isinstance(iv_results, IVCurveResult) else iv_results
    for label, curve in curves.items():
        ax.plot(curve.currents * i_scale, curve.voltages * v_scale, marker="o", ms=3.5, label=label)

    ax.set_xlabel(f"Bias Current $I$ [{_CURRENT_LABELS[current_unit]}]")
    ax.set_ylabel(f"Probe Voltage $V$ [{_VOLTAGE_LABELS[voltage_unit]}]")
    ax.set_title("I–V Characteristic")
    ax.grid(True, alpha=0.3)
    if len(curves) > 1:
        ax.legend(loc="best")
    return fig, ax


def plot_summary(
    geometry: SampleGeometry,
    result: SimulationResult,
) -> Figure:
    """Create a 2x2 diagnostic figure showing T(x,y), φ(x,y), J_s(x,y), and J_n(x,y)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.5), constrained_layout=True)
    plot_temperature(geometry, result, ax=axes[0, 0])
    plot_potential(geometry, result, ax=axes[0, 1])
    plot_currents(geometry, result, component="super", ax=axes[1, 0])
    plot_currents(geometry, result, component="normal", ax=axes[1, 1])
    fig.suptitle(
        f"SLM Simulation Summary (T0={result.T0:.2f} K, I={result.I_total*1e6:.1f} uA, "
        f"V_probes={result.V_probes*1e3:.3f} mV)"
    )
    return fig
