"""Pure builder and validation functions bridging `ProjectState` to `slm_sim` physics objects."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..constitutive import (
    ConstitutiveModel,
    LinearBolometricModel,
    MultiMaterialConstitutiveModel,
    PowerLawTwoFluidModel,
    SmoothTwoFluidModel,
)
from ..geometry import SampleGeometry, _active_nodes_from_mask, encode_jc_scaling_map
from ..scanner import SLMSimulator
from ..screening import _extract_insulating_banks
from ..solver import _build_fem_mesh
from ..thermal import GaussianLaser, LorentzianLaser, ThermalModel, UniformTemperature
from ..types import ProbeSpec, ScreeningConfig, SolverConfig
from .gds_io import (
    count_connected_components,
    largest_connected_component,
    rasterize_layers,
)
from .state import (
    BeamType,
    LaserConfig,
    LayerMaterialConfig,
    MeasurementConfig,
    ProjectState,
    TerminalSelection,
    WidthConvention,
    _layer_key_to_str,
)

_SQRT_2_LN2 = math.sqrt(2.0 * math.log(2.0))
_TWO_SQRT_2_LN2 = 2.0 * _SQRT_2_LN2
_LORENTZ_1E2_FACTOR = 2.0 * math.sqrt(math.e * math.e - 1.0)


@dataclass(frozen=True)
class BoundarySegment:
    """Contiguous straight segment along the outer boundary of an active cell mask."""

    index: int
    orientation: str  # "left", "right", "bottom", "top"
    x1: float
    y1: float
    x2: float
    y2: float
    node_ij: tuple[tuple[int, int], ...]

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class ProjectValidation:
    """Readiness and diagnostic report across all 5 GUI workflow stages."""

    sample_ok: bool
    materials_ok: bool
    laser_ok: bool
    measurement_ok: bool
    screening_ok: bool
    errors: list[str]
    warnings: list[str]
    screening_issues: list[str]
    n_components: int = 1
    n_active_cells: int = 0
    n_active_nodes: int = 0

    @property
    def ready_to_run(self) -> bool:
        return (
            self.sample_ok
            and self.materials_ok
            and self.laser_ok
            and self.measurement_ok
            and not self.errors
        )


def convert_beam_width(
    value: float,
    from_conv: WidthConvention,
    to_conv: WidthConvention,
    beam_type: BeamType,
) -> float:
    """Convert laser beam width between 'fwhm', '1e2_diameter', 'hwhm', and 'sigma'."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Beam width must be finite and > 0; got {value!r}.")
    if from_conv == to_conv:
        return val

    if beam_type == "lorentzian":
        # Canonical parameter is HWHM r0
        if from_conv == "hwhm":
            r0 = val
        elif from_conv == "fwhm":
            r0 = 0.5 * val
        elif from_conv == "1e2_diameter":
            r0 = val / _LORENTZ_1E2_FACTOR
        elif from_conv == "sigma":
            r0 = val * _SQRT_2_LN2
        else:
            raise ValueError(f"Unsupported width convention: {from_conv!r}.")

        if to_conv == "hwhm":
            return r0
        elif to_conv == "fwhm":
            return 2.0 * r0
        elif to_conv == "1e2_diameter":
            return r0 * _LORENTZ_1E2_FACTOR
        elif to_conv == "sigma":
            return r0 / _SQRT_2_LN2
        else:
            raise ValueError(f"Unsupported width convention: {to_conv!r}.")

    # Gaussian (and uniform uses same nominal conversion for UI consistency)
    if from_conv == "sigma":
        sigma = val
    elif from_conv == "hwhm":
        sigma = val / _SQRT_2_LN2
    elif from_conv == "fwhm":
        sigma = val / _TWO_SQRT_2_LN2
    elif from_conv == "1e2_diameter":
        sigma = val / 4.0
    else:
        raise ValueError(f"Unsupported width convention: {from_conv!r}.")

    if to_conv == "sigma":
        return sigma
    elif to_conv == "hwhm":
        return sigma * _SQRT_2_LN2
    elif to_conv == "fwhm":
        return sigma * _TWO_SQRT_2_LN2
    elif to_conv == "1e2_diameter":
        return 4.0 * sigma
    else:
        raise ValueError(f"Unsupported width convention: {to_conv!r}.")


def build_thermal_model(laser: LaserConfig) -> ThermalModel:
    """Instantiate `GaussianLaser`, `LorentzianLaser`, or `UniformTemperature` from `LaserConfig`."""
    dT = laser.effective_delta_T_max
    if not math.isfinite(dT):
        raise ValueError(f"Effective delta_T_max must be finite; got {dT!r}.")
    if laser.beam_type == "uniform":
        return UniformTemperature(delta_T_val=dT)
    if laser.beam_type == "gaussian":
        sigma = convert_beam_width(laser.width_value, laser.width_convention, "sigma", "gaussian")
        return GaussianLaser(delta_T_max=dT, sigma=sigma)
    if laser.beam_type == "lorentzian":
        radius = convert_beam_width(laser.width_value, laser.width_convention, "hwhm", "lorentzian")
        return LorentzianLaser(delta_T_max=dT, radius=radius)
    raise ValueError(f"Unsupported beam_type: {laser.beam_type!r}.")


def detect_outer_boundary_segments(
    mask: NDArray[np.bool_],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
) -> list[BoundarySegment]:
    """Detect contiguous collinear outer boundary edge segments for interactive terminal picking."""
    ny, nx = mask.shape
    segments: list[BoundarySegment] = []

    # Left vertical faces (x = x_nodes[ix])
    for ix in range(nx):
        col = mask[:, ix] & (~mask[:, ix - 1] if ix > 0 else True)
        iy = 0
        while iy < ny:
            if not col[iy]:
                iy += 1
                continue
            iy0 = iy
            while iy < ny and col[iy]:
                iy += 1
            nodes = tuple((r, ix) for r in range(iy0, iy + 1))
            segments.append(
                BoundarySegment(
                    index=len(segments),
                    orientation="left",
                    x1=float(x_nodes[ix]),
                    y1=float(y_nodes[iy0]),
                    x2=float(x_nodes[ix]),
                    y2=float(y_nodes[iy]),
                    node_ij=nodes,
                )
            )

    # Right vertical faces (x = x_nodes[ix + 1])
    for ix in range(nx):
        col = mask[:, ix] & (~mask[:, ix + 1] if ix + 1 < nx else True)
        iy = 0
        while iy < ny:
            if not col[iy]:
                iy += 1
                continue
            iy0 = iy
            while iy < ny and col[iy]:
                iy += 1
            nodes = tuple((r, ix + 1) for r in range(iy0, iy + 1))
            segments.append(
                BoundarySegment(
                    index=len(segments),
                    orientation="right",
                    x1=float(x_nodes[ix + 1]),
                    y1=float(y_nodes[iy0]),
                    x2=float(x_nodes[ix + 1]),
                    y2=float(y_nodes[iy]),
                    node_ij=nodes,
                )
            )

    # Bottom horizontal faces (y = y_nodes[iy])
    for iy in range(ny):
        row = mask[iy, :] & (~mask[iy - 1, :] if iy > 0 else True)
        ix = 0
        while ix < nx:
            if not row[ix]:
                ix += 1
                continue
            ix0 = ix
            while ix < nx and row[ix]:
                ix += 1
            nodes = tuple((iy, c) for c in range(ix0, ix + 1))
            segments.append(
                BoundarySegment(
                    index=len(segments),
                    orientation="bottom",
                    x1=float(x_nodes[ix0]),
                    y1=float(y_nodes[iy]),
                    x2=float(x_nodes[ix]),
                    y2=float(y_nodes[iy]),
                    node_ij=nodes,
                )
            )

    # Top horizontal faces (y = y_nodes[iy + 1])
    for iy in range(ny):
        row = mask[iy, :] & (~mask[iy + 1, :] if iy + 1 < ny else True)
        ix = 0
        while ix < nx:
            if not row[ix]:
                ix += 1
                continue
            ix0 = ix
            while ix < nx and row[ix]:
                ix += 1
            nodes = tuple((iy + 1, c) for c in range(ix0, ix + 1))
            segments.append(
                BoundarySegment(
                    index=len(segments),
                    orientation="top",
                    x1=float(x_nodes[ix0]),
                    y1=float(y_nodes[iy + 1]),
                    x2=float(x_nodes[ix]),
                    y2=float(y_nodes[iy + 1]),
                    node_ij=nodes,
                )
            )

    return segments


def resolve_terminal_nodes(
    selection: TerminalSelection,
    mask: NDArray[np.bool_],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
    *,
    is_source: bool,
    boundary_segments: list[BoundarySegment] | None = None,
) -> NDArray[np.bool_]:
    """Resolve a `TerminalSelection` into a boolean node mask of shape `(ny+1, nx+1)`."""
    ny, nx = mask.shape
    active_nodes = _active_nodes_from_mask(mask)
    out = np.zeros((ny + 1, nx + 1), dtype=bool)

    if selection.mode == "mask" and selection.nodes_mask is not None:
        arr = np.asarray(selection.nodes_mask, dtype=bool)
        if arr.shape != (ny + 1, nx + 1):
            raise ValueError(
                f"Terminal nodes_mask shape {arr.shape} does not match grid {(ny + 1, nx + 1)}."
            )
        out = arr & active_nodes
        return out

    if selection.mode == "segments":
        segs = (
            boundary_segments
            if boundary_segments is not None
            else detect_outer_boundary_segments(mask, x_nodes, y_nodes)
        )
        for idx in selection.segment_indices:
            if 0 <= idx < len(segs):
                for r, c in segs[idx].node_ij:
                    out[r, c] = True
        out &= active_nodes
        return out

    if selection.mode == "boxes":
        xn_g, yn_g = np.meshgrid(x_nodes, y_nodes, indexing="xy")
        for xmin, xmax, ymin, ymax in selection.boxes:
            x0, x1 = min(xmin, xmax), max(xmin, xmax)
            y0, y1 = min(ymin, ymax), max(ymin, ymax)
            in_box = (xn_g >= x0) & (xn_g <= x1) & (yn_g >= y0) & (yn_g <= y1)
            out |= in_box
        out &= active_nodes
        return out

    # Default: auto_left_right
    active_cols = np.flatnonzero(np.any(mask, axis=0))
    if active_cols.size == 0:
        return out
    if is_source:
        ix = int(active_cols[0])
        rows = np.flatnonzero(mask[:, ix])
        out[rows, ix] = True
        out[rows + 1, ix] = True
    else:
        ix = int(active_cols[-1])
        rows = np.flatnonzero(mask[:, ix])
        out[rows, ix + 1] = True
        out[rows + 1, ix + 1] = True
    return out


def _single_constitutive_model(cfg: LayerMaterialConfig) -> ConstitutiveModel:
    mat = cfg.to_material_parameters()
    if cfg.constitutive_kind == "smooth_two_fluid":
        return SmoothTwoFluidModel(
            material=mat,
            e0=float(cfg.e0) if (cfg.e0_mode == "explicit" and cfg.e0 is not None) else None,
            e0_ratio=float(cfg.e0_ratio),
        )
    if cfg.constitutive_kind == "power_law":
        return PowerLawTwoFluidModel(
            material=mat,
            n=float(cfg.n),
            ec=float(cfg.ec),
            e0=float(cfg.e0) if (cfg.e0_mode == "explicit" and cfg.e0 is not None) else None,
            e0_ratio=float(cfg.e0_ratio),
        )
    if cfg.constitutive_kind == "linear_bolometric":
        return LinearBolometricModel(
            material=mat,
            transition_width=float(cfg.transition_width),
            floor_ratio=float(cfg.floor_ratio),
        )
    raise ValueError(f"Unsupported constitutive_kind: {cfg.constitutive_kind!r}.")


def build_constitutive_model(
    layer_configs: list[LayerMaterialConfig] | dict[int, LayerMaterialConfig],
) -> ConstitutiveModel:
    """Build either a unified `ConstitutiveModel` or a `MultiMaterialConstitutiveModel`.

    When all active layers share the same constitutive class and model-level hyperparameters
    (e.g., all `SmoothTwoFluidModel`, or all `PowerLawTwoFluidModel` with identical `(n, ec)`,
    or all `LinearBolometricModel` with identical `(transition_width, floor_ratio)`), a single
    `ConstitutiveModel` is returned so per-cell spatial maps on `SampleGeometry` handle layer
    differences while preserving `ScreeningSolver` compatibility. When mixed constitutive laws
    are used across layers, returns `MultiMaterialConstitutiveModel`.
    """
    if isinstance(layer_configs, dict):
        items = sorted(layer_configs.items(), key=lambda kv: kv[0])
    else:
        items = list(enumerate(layer_configs))

    if not items:
        raise ValueError("At least one active LayerMaterialConfig is required.")

    sub_models: dict[int, ConstitutiveModel] = {
        mid: _single_constitutive_model(cfg) for mid, cfg in items
    }

    if len(sub_models) == 1:
        return next(iter(sub_models.values()))

    first_cfg = items[0][1]
    same_kind = all(cfg.constitutive_kind == first_cfg.constitutive_kind for _, cfg in items)
    if same_kind:
        if first_cfg.constitutive_kind == "smooth_two_fluid":
            # Prefer a superconducting sub-model as primary so default material has Jc0 > 0 if any
            for _, cfg in items:
                if cfg.Jc0 > 0.0:
                    return _single_constitutive_model(cfg)
            return sub_models[items[0][0]]
        if first_cfg.constitutive_kind == "power_law":
            same_pl = all(
                math.isclose(cfg.n, first_cfg.n, rel_tol=1e-9, abs_tol=0.0)
                and math.isclose(cfg.ec, first_cfg.ec, rel_tol=1e-9, abs_tol=0.0)
                for _, cfg in items
            )
            if same_pl:
                return sub_models[items[0][0]]
        if first_cfg.constitutive_kind == "linear_bolometric":
            same_lb = all(
                math.isclose(cfg.transition_width, first_cfg.transition_width, rel_tol=1e-9, abs_tol=0.0)
                and math.isclose(cfg.floor_ratio, first_cfg.floor_ratio, rel_tol=1e-9, abs_tol=0.0)
                for _, cfg in items
            )
            if same_lb:
                return sub_models[items[0][0]]

    return MultiMaterialConstitutiveModel(sub_models)


def _apply_defects_per_layer(
    geom: SampleGeometry,
    layer_id_grid: NDArray[np.int32],
    active_layers: list[tuple[int, LayerMaterialConfig]],
) -> SampleGeometry:
    """Apply `DefectSpec`s on each layer using `SampleGeometry.with_defect`, scoped to that layer."""
    out = geom
    for mat_id, lcfg in active_layers:
        if not lcfg.defects:
            continue
        other_mask = out.mask & (layer_id_grid != mat_id)
        for df in lcfg.defects:
            prev_jc0 = out.Jc0_map.copy() if out.Jc0_map is not None else None
            prev_tc = out.Tc_map.copy() if out.Tc_map is not None else None
            updated = out.with_defect(
                x_center=float(df.x_center),
                y_center=float(df.y_center),
                radius=float(df.radius),
                Jc0_factor=float(df.Jc0_factor),
                Tc_factor=float(df.Tc_factor),
                base_Jc0=float(lcfg.Jc0),
                base_Tc=float(lcfg.Tc),
                shape=str(df.shape),
            )
            # Restrict defect modification strictly to cells belonging to mat_id
            if np.any(other_mask):
                new_jc0 = updated.Jc0_map.copy() if updated.Jc0_map is not None else None
                new_tc = updated.Tc_map.copy() if updated.Tc_map is not None else None
                if new_jc0 is not None and prev_jc0 is not None:
                    new_jc0[other_mask] = prev_jc0[other_mask]
                if new_tc is not None and prev_tc is not None:
                    new_tc[other_mask] = prev_tc[other_mask]
                updated = updated.with_inhomogeneity(Jc0_map=new_jc0, Tc_map=new_tc)
            out = updated
    return out


def compute_sample_grid(
    state: ProjectState,
    polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.int32],
    list[LayerMaterialConfig],
    SampleGeometry | None,
]:
    """Compute discrete grid `(x_nodes, y_nodes, mask, layer_id_grid)` and active layer configs.

    For built-in templates, also returns the base `SampleGeometry` (before property maps).
    """
    sc = state.sample
    if sc.source in ("four_wire_bridge", "rectangular_bridge"):
        if sc.source == "four_wire_bridge":
            base_geom = SampleGeometry.four_wire_bridge(
                L=sc.bridge_L,
                W=sc.bridge_W,
                L_v=sc.bridge_L_v,
                tap_width=sc.tap_width,
                tap_length=sc.tap_length,
                tap_side=sc.tap_side,
                dx=sc.dx,
                dy=sc.dy,
                probe_kind=sc.probe_kind,
            )
        else:
            base_geom = SampleGeometry.rectangular_bridge(
                L=sc.bridge_L,
                W=sc.bridge_W,
                L_v=sc.bridge_L_v,
                dx=sc.dx,
                dy=sc.dy,
            )
        layer_id_grid = np.where(base_geom.mask, 0, -1).astype(np.int32)
        lcfg = state.get_or_create_layer_material((0, 0))
        return (
            base_geom.x_nodes,
            base_geom.y_nodes,
            base_geom.mask,
            layer_id_grid,
            [lcfg],
            base_geom,
        )

    # GDS source
    enabled = sc.enabled_layer_keys()
    if not enabled:
        raise ValueError("No GDS layers are enabled. Enable at least one layer in Tab 1.")

    if polygons_by_layer is not None:
        x_nodes, y_nodes, mask, layer_id_grid = rasterize_layers(
            polygons_by_layer=polygons_by_layer,
            layer_priority_order=enabled,
            roi_bounds=sc.roi_bounds,
            dx=sc.dx,
            dy=sc.dy,
            mode=sc.raster_mode,
        )
    elif (
        state.cached_x_nodes is not None
        and state.cached_y_nodes is not None
        and state.cached_mask is not None
        and state.cached_layer_id_grid is not None
    ):
        x_nodes = state.cached_x_nodes
        y_nodes = state.cached_y_nodes
        mask = state.cached_mask.copy()
        layer_id_grid = state.cached_layer_id_grid.copy()
    else:
        raise ValueError("GDS polygons have not been loaded or rasterized yet.")

    if not np.any(mask):
        raise ValueError("Rasterized mask has 0 active cells inside the selected ROI.")

    if sc.keep_largest_component and count_connected_components(mask) > 1:
        mask = largest_connected_component(mask)
        layer_id_grid = np.where(mask, layer_id_grid, -1).astype(np.int32)

    active_layer_cfgs = [state.get_or_create_layer_material(key) for key in enabled]
    return x_nodes, y_nodes, mask, layer_id_grid, active_layer_cfgs, None


def default_probes_for_mask(
    mask: NDArray[np.bool_],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
) -> tuple[ProbeSpec, ProbeSpec]:
    """Compute safe interior default V+ and V- point probes for an arbitrary connected mask."""
    active_iy, active_ix = np.nonzero(mask)
    xc = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    yc = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    x_vals = xc[active_ix]
    y_vals = yc[active_iy]
    idx_left = int(np.argmin(x_vals))
    idx_right = int(np.argmax(x_vals))
    # Move slightly inward if possible
    x_min_c, x_max_c = float(x_vals[idx_left]), float(x_vals[idx_right])
    x_span = x_max_c - x_min_c
    if x_span > 0.0:
        x_target_l = x_min_c + 0.15 * x_span
        x_target_r = x_max_c - 0.15 * x_span
        idx_left = int(np.argmin(np.abs(x_vals - x_target_l)))
        idx_right = int(np.argmin(np.abs(x_vals - x_target_r)))
    return (
        ProbeSpec(name="V+", kind="point", x=float(x_vals[idx_left]), y=float(y_vals[idx_left])),
        ProbeSpec(name="V-", kind="point", x=float(x_vals[idx_right]), y=float(y_vals[idx_right])),
    )


def build_geometry_and_constitutive(
    state: ProjectState,
    polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]] | None = None,
) -> tuple[SampleGeometry, ConstitutiveModel, NDArray[np.int32]]:
    """Build validated `SampleGeometry` (with all spatial maps) and `ConstitutiveModel`."""
    x_nodes, y_nodes, mask, layer_id_grid, active_layer_cfgs, base_geom = compute_sample_grid(
        state, polygons_by_layer=polygons_by_layer
    )

    n_comp = count_connected_components(mask)
    if n_comp != 1:
        raise ValueError(
            f"Active sample domain has {n_comp} disconnected components (requires 1). "
            "Enable 'Keep Largest Component' or adjust ROI / grid spacing."
        )

    meas = state.measurement
    if base_geom is not None and meas.source_terminal.mode == "auto_left_right":
        source_nodes = base_geom.source_nodes
    else:
        source_nodes = resolve_terminal_nodes(
            meas.source_terminal, mask, x_nodes, y_nodes, is_source=True
        )

    if base_geom is not None and meas.drain_terminal.mode == "auto_left_right":
        drain_nodes = base_geom.drain_nodes
    else:
        drain_nodes = resolve_terminal_nodes(
            meas.drain_terminal, mask, x_nodes, y_nodes, is_source=False
        )

    if not np.any(source_nodes):
        raise ValueError("Source terminal (I+) has no active nodes selected.")
    if not np.any(drain_nodes):
        raise ValueError("Drain terminal (I-) has no active nodes selected.")
    if np.any(source_nodes & drain_nodes):
        raise ValueError("Source (I+) and Drain (I-) terminals must be disjoint (overlapping nodes found).")

    probe_pos = meas.probe_pos.to_probe_spec()
    probe_neg = meas.probe_neg.to_probe_spec()
    aux_probes = {name: pc.to_probe_spec() for name, pc in meas.aux_probes.items()}

    # Populate spatial maps on every active cell from layer_id_grid and LayerMaterialConfigs
    shape = mask.shape
    Tc_map = np.full(shape, np.nan, dtype=np.float64)
    Jc0_map = np.full(shape, np.nan, dtype=np.float64)
    rho_n_map = np.full(shape, np.nan, dtype=np.float64)
    thickness_map = np.full(shape, np.nan, dtype=np.float64)
    jc_exponent_map = np.full(shape, np.nan, dtype=np.float64)
    jc_scaling_str = np.full(shape, "", dtype=object)
    material_id_map = np.full(shape, -1, dtype=np.intp)
    e0_map = np.full(shape, np.nan, dtype=np.float64)

    present_ids: list[tuple[int, LayerMaterialConfig]] = []
    for idx, lcfg in enumerate(active_layer_cfgs):
        sel = mask & (layer_id_grid == idx)
        if not np.any(sel):
            continue
        present_ids.append((idx, lcfg))
        Tc_map[sel] = float(lcfg.Tc)
        Jc0_map[sel] = float(lcfg.Jc0)
        rho_n_map[sel] = float(lcfg.rho_n)
        thickness_map[sel] = float(lcfg.thickness)
        jc_exponent_map[sel] = float(lcfg.jc_exponent)
        jc_scaling_str[sel] = lcfg.jc_scaling
        material_id_map[sel] = int(idx)
        e0_val = lcfg.effective_e0_value()
        # LinearBolometricModel ignores e0_override; positive placeholder keeps e0_map valid
        e0_map[sel] = float(e0_val) if e0_val is not None else 1.0

    # Any active cell not covered by present_ids (should not occur, defensive fallback)
    if np.any(mask & (material_id_map < 0)):
        fallback_idx, fallback_cfg = present_ids[0]
        rem = mask & (material_id_map < 0)
        Tc_map[rem] = float(fallback_cfg.Tc)
        Jc0_map[rem] = float(fallback_cfg.Jc0)
        rho_n_map[rem] = float(fallback_cfg.rho_n)
        thickness_map[rem] = float(fallback_cfg.thickness)
        jc_exponent_map[rem] = float(fallback_cfg.jc_exponent)
        jc_scaling_str[rem] = fallback_cfg.jc_scaling
        material_id_map[rem] = int(fallback_idx)
        e0_val = fallback_cfg.effective_e0_value()
        e0_map[rem] = float(e0_val) if e0_val is not None else 1.0

    # Populate lambda0_map when every superconducting layer has lambda0 defined
    all_sc_have_lambda0 = all(
        (lcfg.lambda0 is not None and lcfg.lambda0 > 0.0)
        for _, lcfg in present_ids
        if lcfg.Jc0 > 0.0
    )
    lambda0_map: NDArray[np.float64] | None = None
    if all_sc_have_lambda0 and any(lcfg.Jc0 > 0.0 for _, lcfg in present_ids):
        lambda0_map = np.full(shape, np.nan, dtype=np.float64)
        for idx, lcfg in present_ids:
            sel = mask & (layer_id_grid == idx)
            if lcfg.lambda0 is not None and lcfg.lambda0 > 0.0:
                lambda0_map[sel] = float(lcfg.lambda0)
            else:
                # Normal-metal cell (Jc0 == 0): np.inf is explicitly supported by SampleGeometry
                lambda0_map[sel] = np.inf

    jc_scaling_map = encode_jc_scaling_map(jc_scaling_str, mask=mask)
    any_e0 = any(lcfg.effective_e0_value() is not None for _, lcfg in present_ids)

    geom = SampleGeometry(
        x_nodes=x_nodes,
        y_nodes=y_nodes,
        mask=mask,
        source_nodes=source_nodes,
        drain_nodes=drain_nodes,
        probe_pos=probe_pos,
        probe_neg=probe_neg,
        aux_probes=aux_probes,
        Tc_map=Tc_map,
        Jc0_map=Jc0_map,
        rho_n_map=rho_n_map,
        thickness_map=thickness_map,
        lambda0_map=lambda0_map,
        e0_map=e0_map if any_e0 else None,
        jc_scaling_map=jc_scaling_map,
        jc_exponent_map=jc_exponent_map,
        material_id_map=material_id_map,
    )

    geom = _apply_defects_per_layer(geom, layer_id_grid, present_ids)
    constitutive = build_constitutive_model({idx: lcfg for idx, lcfg in present_ids})
    return geom, constitutive, layer_id_grid


def check_screening_compatibility(
    geometry: SampleGeometry,
    constitutive: ConstitutiveModel,
    measurement: MeasurementConfig,
) -> list[str]:
    """Return a list of reasons if `ScreeningSolver` cannot be used (empty if compatible)."""
    reasons: list[str] = []

    if measurement.bias_mode == "voltage":
        reasons.append(
            "ScreeningSolver requires current bias ('current_equipotential' or 'current_uniform'), not 'voltage'."
        )

    if not isinstance(constitutive, (SmoothTwoFluidModel, LinearBolometricModel)):
        reasons.append(
            f"ScreeningSolver supports SmoothTwoFluidModel and LinearBolometricModel; got {type(constitutive).__name__}."
        )

    # Check lambda0 on all superconducting cells
    if geometry.Jc0_map is not None:
        jc0_active = geometry.Jc0_map[geometry.mask]
    else:
        jc0_active = np.full(geometry.active_cell_count, constitutive.material.Jc0, dtype=np.float64)

    sc_cells = jc0_active > 0.0
    if np.any(sc_cells):
        if geometry.lambda0_map is not None:
            lam0_sc = geometry.lambda0_map[geometry.mask][sc_cells]
            if not np.all(np.isfinite(lam0_sc) & (lam0_sc > 0.0)):
                reasons.append("All superconducting cells (Jc0 > 0) require finite positive lambda0.")
        elif constitutive.material.lambda0 is None:
            reasons.append("Material lambda0 must be set (> 0 nm) for self-screening.")

    # Check dense Biot-Savart matrix node limit
    active_nodes_grid = _active_nodes_from_mask(geometry.mask)
    n_act_nodes = int(np.count_nonzero(active_nodes_grid))
    max_nodes = measurement.screening_config.max_dense_nodes
    if max_nodes is not None and n_act_nodes > max_nodes:
        mem_mb = (n_act_nodes * n_act_nodes * 8) / 1.0e6
        reasons.append(
            f"Active node count ({n_act_nodes}) exceeds max_dense_nodes ({max_nodes}, ~{mem_mb:.1f} MB)."
        )

    # Check simply-connected topology and 2 insulating banks between I+ and I-
    try:
        fem = _build_fem_mesh(geometry, constitutive)
        _extract_insulating_banks(geometry, fem)
    except ValueError as exc:
        reasons.append(str(exc))

    return reasons


def build_simulator(
    state: ProjectState,
    polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]] | None = None,
) -> SLMSimulator:
    """Build a ready-to-run `SLMSimulator` from `ProjectState`."""
    geometry, constitutive, _ = build_geometry_and_constitutive(
        state, polygons_by_layer=polygons_by_layer
    )
    thermal = build_thermal_model(state.laser)
    solver_cfg: SolverConfig = state.measurement.solver_config.to_solver_config(
        state.measurement.bias_mode
    )
    screening_arg: ScreeningConfig | bool = False
    if state.measurement.use_screening:
        reasons = check_screening_compatibility(geometry, constitutive, state.measurement)
        if reasons:
            raise ValueError("ScreeningSolver incompatible: " + " | ".join(reasons))
        screening_arg = state.measurement.screening_config.to_screening_config()

    return SLMSimulator(
        geometry=geometry,
        thermal=thermal,
        constitutive=constitutive,
        T0=float(state.results.T0),
        I_bias=float(state.results.I_bias),
        solver_config=solver_cfg,
        screening=screening_arg,
    )


def validate_project(
    state: ProjectState,
    polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]] | None = None,
) -> ProjectValidation:
    """Validate all 5 tabs and populate readiness flags and user-facing diagnostics."""
    errors: list[str] = []
    warnings: list[str] = []
    screening_issues: list[str] = []

    sample_ok = False
    materials_ok = False
    laser_ok = False
    measurement_ok = False
    screening_ok = True
    n_comp = 0
    n_cells = 0
    n_nodes = 0

    # Tab 3: Laser
    try:
        _ = build_thermal_model(state.laser)
        laser_ok = True
    except Exception as exc:
        errors.append(f"Laser: {exc}")

    # Tab 1: Sample grid
    try:
        x_nodes, y_nodes, mask, layer_id_grid, active_cfgs, _ = compute_sample_grid(
            state, polygons_by_layer=polygons_by_layer
        )
        n_comp = count_connected_components(mask)
        n_cells = int(np.count_nonzero(mask))
        n_nodes = int(np.count_nonzero(_active_nodes_from_mask(mask)))
        if n_comp != 1:
            errors.append(
                f"Sample: {n_comp} disconnected components found; must be 1 connected domain."
            )
        else:
            sample_ok = True
    except Exception as exc:
        errors.append(f"Sample: {exc}")
        active_cfgs = []

    # Tab 2: Materials
    if active_cfgs:
        try:
            _ = build_constitutive_model(active_cfgs)
            materials_ok = True
        except Exception as exc:
            errors.append(f"Materials: {exc}")

    # Tab 4: Measurement + full SampleGeometry assembly
    if sample_ok and materials_ok:
        try:
            geom, constitutive, _ = build_geometry_and_constitutive(
                state, polygons_by_layer=polygons_by_layer
            )
            measurement_ok = True
            screening_issues = check_screening_compatibility(
                geom, constitutive, state.measurement
            )
            screening_ok = len(screening_issues) == 0
            if state.measurement.use_screening and not screening_ok:
                errors.extend(f"Screening: {r}" for r in screening_issues)
                measurement_ok = False
            elif screening_issues:
                warnings.extend(f"Screening unavailable: {r}" for r in screening_issues)
        except Exception as exc:
            errors.append(f"Measurement: {exc}")

    state.validation_errors = list(errors)
    state.validation_warnings = list(warnings)
    return ProjectValidation(
        sample_ok=sample_ok,
        materials_ok=materials_ok,
        laser_ok=laser_ok,
        measurement_ok=measurement_ok,
        screening_ok=screening_ok,
        errors=errors,
        warnings=warnings,
        screening_issues=screening_issues,
        n_components=n_comp,
        n_active_cells=n_cells,
        n_active_nodes=n_nodes,
    )
