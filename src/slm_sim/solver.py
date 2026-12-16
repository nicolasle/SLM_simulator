from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from .constitutive import (
    ConstitutiveEvaluation,
    ConstitutiveModel,
    MultiMaterialConstitutiveModel,
)
from .geometry import SampleGeometry, _active_nodes_from_mask
from .thermal import ThermalModel
from .types import (
    BiasMode,
    BoolArray,
    ConvergenceInfo,
    FloatArray,
    ProbeSpec,
    SimulationResult,
    SolverConfig,
)

_VALID_BIAS_MODES = ("current_equipotential", "current_uniform", "voltage")


@dataclass(frozen=True)
class FEMMeshData:
    """Precomputed Q1 bilinear finite-element topology, quadrature data, and prolongation operators."""

    n_active_cells: int
    n_active_nodes: int
    active_cell_iy: NDArray[np.intp]      # shape (N_e,)
    active_cell_ix: NDArray[np.intp]      # shape (N_e,)
    node_to_active: NDArray[np.intp]      # shape (ny + 1, nx + 1), -1 for inactive
    active_node_iy: NDArray[np.intp]      # shape (N_act,)
    active_node_ix: NDArray[np.intp]      # shape (N_act,)
    elem_nodes: NDArray[np.intp]          # shape (N_e, 4), CCW local node active indices
    coo_rows: NDArray[np.intp]            # shape (16 * N_e,)
    coo_cols: NDArray[np.intp]            # shape (16 * N_e,)
    gauss_x: FloatArray                   # shape (N_e, 4) [m]
    gauss_y: FloatArray                   # shape (N_e, 4) [m]
    gauss_weight: float                   # dx * dy / 4 [m^2]
    Gx: FloatArray                        # shape (4, 4), dN_a/dx at Gauss points [1/m]
    Gy: FloatArray                        # shape (4, 4), dN_a/dy at Gauss points [1/m]
    Gx_center: FloatArray                 # shape (4,), dN_a/dx at cell center (0, 0) [1/m]
    Gy_center: FloatArray                 # shape (4,), dN_a/dy at cell center (0, 0) [1/m]
    elem_thickness: FloatArray            # shape (N_e,) [m]
    elem_Tc: FloatArray | None            # shape (N_e,) [K] or None
    elem_Jc0: FloatArray | None           # shape (N_e,) [A/m^2] or None
    elem_rho_n: FloatArray | None         # shape (N_e,) [Ohm*m] or None
    elem_lambda0: FloatArray | None       # shape (N_e,) [m] or None
    elem_e0: FloatArray | None            # shape (N_e,) [V/m] or None
    elem_jc_scaling: NDArray[np.int8] | None  # shape (N_e,) or None
    elem_jc_exponent: FloatArray | None   # shape (N_e,) or None
    elem_material_id: NDArray[np.intp] | None  # shape (N_e,) or None
    source_active_mask: BoolArray         # shape (N_act,)
    drain_active_mask: BoolArray          # shape (N_act,)
    source_flux_weights: FloatArray       # shape (N_act,), normalized boundary integral weights summing to 1


@dataclass(frozen=True)
class _DOFMapping:
    bias_mode: BiasMode
    P: sp.csr_matrix
    PT: sp.csr_matrix
    n_dof: int
    free_active_mask: BoolArray
    src_dof_idx: int | None
    source_flux_weights: FloatArray


def _build_source_flux_weights(
    geometry: SampleGeometry,
    node_to_active: NDArray[np.intp],
    n_active_nodes: int,
    source_active_mask: BoolArray,
) -> FloatArray:
    """Integrate 1/W_src along boundary edges whose endpoints both belong to source_nodes."""
    weights = np.zeros(n_active_nodes, dtype=np.float64)
    mask = geometry.mask
    src = geometry.source_nodes
    ny, nx = mask.shape
    dx = geometry.dx
    dy = geometry.dy

    # Left boundary edges of active cells (x = x_nodes[ix])
    left_boundary = mask.copy()
    left_boundary[:, 1:] &= ~mask[:, :-1]
    left_src = left_boundary & src[:-1, :-1] & src[1:, :-1]
    if np.any(left_src):
        iy, ix = np.nonzero(left_src)
        np.add.at(weights, node_to_active[iy, ix], 0.5 * dy)
        np.add.at(weights, node_to_active[iy + 1, ix], 0.5 * dy)

    # Right boundary edges of active cells (x = x_nodes[ix + 1])
    right_boundary = mask.copy()
    right_boundary[:, :-1] &= ~mask[:, 1:]
    right_src = right_boundary & src[:-1, 1:] & src[1:, 1:]
    if np.any(right_src):
        iy, ix = np.nonzero(right_src)
        np.add.at(weights, node_to_active[iy, ix + 1], 0.5 * dy)
        np.add.at(weights, node_to_active[iy + 1, ix + 1], 0.5 * dy)

    # Bottom boundary edges of active cells (y = y_nodes[iy])
    bot_boundary = mask.copy()
    bot_boundary[1:, :] &= ~mask[:-1, :]
    bot_src = bot_boundary & src[:-1, :-1] & src[:-1, 1:]
    if np.any(bot_src):
        iy, ix = np.nonzero(bot_src)
        np.add.at(weights, node_to_active[iy, ix], 0.5 * dx)
        np.add.at(weights, node_to_active[iy, ix + 1], 0.5 * dx)

    # Top boundary edges of active cells (y = y_nodes[iy + 1])
    top_boundary = mask.copy()
    top_boundary[:-1, :] &= ~mask[1:, :]
    top_src = top_boundary & src[1:, :-1] & src[1:, 1:]
    if np.any(top_src):
        iy, ix = np.nonzero(top_src)
        np.add.at(weights, node_to_active[iy + 1, ix], 0.5 * dx)
        np.add.at(weights, node_to_active[iy + 1, ix + 1], 0.5 * dx)

    total = float(np.sum(weights))
    if total > 0.0:
        weights /= total
    else:
        n_src = int(np.count_nonzero(source_active_mask))
        weights[source_active_mask] = 1.0 / n_src
    weights.setflags(write=False)
    return weights


def _build_fem_mesh(geometry: SampleGeometry, constitutive: ConstitutiveModel) -> FEMMeshData:
    active_iy, active_ix = np.nonzero(geometry.mask)
    n_e = int(active_iy.size)

    active_node_grid = _active_nodes_from_mask(geometry.mask)
    active_node_iy, active_node_ix = np.nonzero(active_node_grid)
    n_act = int(active_node_iy.size)

    node_to_active = np.full(active_node_grid.shape, -1, dtype=np.intp)
    node_to_active[active_node_iy, active_node_ix] = np.arange(n_act, dtype=np.intp)

    # Exact CCW local node ordering: (0,0), (0,1), (1,1), (1,0)
    elem_nodes = np.stack(
        [
            node_to_active[active_iy, active_ix],
            node_to_active[active_iy, active_ix + 1],
            node_to_active[active_iy + 1, active_ix + 1],
            node_to_active[active_iy + 1, active_ix],
        ],
        axis=1,
    )

    coo_rows = np.broadcast_to(elem_nodes[:, :, None], (n_e, 4, 4)).ravel().copy()
    coo_cols = np.broadcast_to(elem_nodes[:, None, :], (n_e, 4, 4)).ravel().copy()

    dx = geometry.dx
    dy = geometry.dy
    g = 1.0 / math.sqrt(3.0)
    xi_q = np.array([-g, g, g, -g], dtype=np.float64)
    eta_q = np.array([-g, -g, g, g], dtype=np.float64)
    xi_a = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    eta_a = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    # Gx[q, a] = dN_a/dx(xi_q, eta_q) = (0.5 / dx) * xi_a * (1 + eta_a * eta_q)
    Gx = (0.5 / dx) * xi_a[None, :] * (1.0 + eta_a[None, :] * eta_q[:, None])
    Gy = (0.5 / dy) * eta_a[None, :] * (1.0 + xi_a[None, :] * xi_q[:, None])
    Gx_center = (0.5 / dx) * xi_a
    Gy_center = (0.5 / dy) * eta_a

    xc = geometry.x_centers[active_ix]
    yc = geometry.y_centers[active_iy]
    gauss_x = xc[:, None] + 0.5 * dx * xi_q[None, :]
    gauss_y = yc[:, None] + 0.5 * dy * eta_q[None, :]
    gauss_weight = 0.25 * dx * dy

    if geometry.thickness_map is not None:
        elem_thickness = np.asarray(geometry.thickness_map[active_iy, active_ix], dtype=np.float64)
    else:
        elem_thickness = np.full(n_e, constitutive.material.thickness, dtype=np.float64)

    elem_Tc = (
        None
        if geometry.Tc_map is None
        else np.asarray(geometry.Tc_map[active_iy, active_ix], dtype=np.float64)
    )
    elem_Jc0 = (
        None
        if geometry.Jc0_map is None
        else np.asarray(geometry.Jc0_map[active_iy, active_ix], dtype=np.float64)
    )
    elem_rho_n = (
        None
        if geometry.rho_n_map is None
        else np.asarray(geometry.rho_n_map[active_iy, active_ix], dtype=np.float64)
    )
    elem_lambda0 = (
        None
        if geometry.lambda0_map is None
        else np.asarray(geometry.lambda0_map[active_iy, active_ix], dtype=np.float64)
    )
    elem_e0 = (
        None
        if geometry.e0_map is None
        else np.asarray(geometry.e0_map[active_iy, active_ix], dtype=np.float64)
    )
    elem_jc_scaling = (
        None
        if geometry.jc_scaling_map is None
        else np.asarray(geometry.jc_scaling_map[active_iy, active_ix], dtype=np.int8)
    )
    elem_jc_exponent = (
        None
        if geometry.jc_exponent_map is None
        else np.asarray(geometry.jc_exponent_map[active_iy, active_ix], dtype=np.float64)
    )
    elem_material_id = (
        None
        if geometry.material_id_map is None
        else np.asarray(geometry.material_id_map[active_iy, active_ix], dtype=np.intp)
    )

    source_active_mask = np.asarray(geometry.source_nodes[active_node_iy, active_node_ix], dtype=bool)
    drain_active_mask = np.asarray(geometry.drain_nodes[active_node_iy, active_node_ix], dtype=bool)
    source_flux_weights = _build_source_flux_weights(
        geometry, node_to_active, n_act, source_active_mask
    )

    return FEMMeshData(
        n_active_cells=n_e,
        n_active_nodes=n_act,
        active_cell_iy=active_iy,
        active_cell_ix=active_ix,
        node_to_active=node_to_active,
        active_node_iy=active_node_iy,
        active_node_ix=active_node_ix,
        elem_nodes=elem_nodes,
        coo_rows=coo_rows,
        coo_cols=coo_cols,
        gauss_x=gauss_x,
        gauss_y=gauss_y,
        gauss_weight=gauss_weight,
        Gx=Gx,
        Gy=Gy,
        Gx_center=Gx_center,
        Gy_center=Gy_center,
        elem_thickness=elem_thickness,
        elem_Tc=elem_Tc,
        elem_Jc0=elem_Jc0,
        elem_rho_n=elem_rho_n,
        elem_lambda0=elem_lambda0,
        elem_e0=elem_e0,
        elem_jc_scaling=elem_jc_scaling,
        elem_jc_exponent=elem_jc_exponent,
        elem_material_id=elem_material_id,
        source_active_mask=source_active_mask,
        drain_active_mask=drain_active_mask,
        source_flux_weights=source_flux_weights,
    )


def _build_dof_mapping(mesh: FEMMeshData, bias_mode: BiasMode) -> _DOFMapping:
    n_act = mesh.n_active_nodes
    src = mesh.source_active_mask
    drn = mesh.drain_active_mask

    if bias_mode == "current_equipotential":
        free_mask = ~(src | drn)
        free_nodes = np.flatnonzero(free_mask)
        src_nodes = np.flatnonzero(src)
        n_free = int(free_nodes.size)
        src_dof_idx = n_free
        n_dof = n_free + 1
        rows = np.concatenate([free_nodes, src_nodes])
        cols = np.concatenate(
            [np.arange(n_free, dtype=np.intp), np.full(src_nodes.size, src_dof_idx, dtype=np.intp)]
        )
        data = np.ones(rows.size, dtype=np.float64)
        P = sp.coo_matrix((data, (rows, cols)), shape=(n_act, n_dof)).tocsr()
    elif bias_mode == "current_uniform":
        free_mask = ~drn
        free_nodes = np.flatnonzero(free_mask)
        n_dof = int(free_nodes.size)
        src_dof_idx = None
        rows = free_nodes
        cols = np.arange(n_dof, dtype=np.intp)
        data = np.ones(n_dof, dtype=np.float64)
        P = sp.coo_matrix((data, (rows, cols)), shape=(n_act, n_dof)).tocsr()
    elif bias_mode == "voltage":
        free_mask = ~(src | drn)
        free_nodes = np.flatnonzero(free_mask)
        n_dof = int(free_nodes.size)
        src_dof_idx = None
        rows = free_nodes
        cols = np.arange(n_dof, dtype=np.intp)
        data = np.ones(n_dof, dtype=np.float64)
        P = sp.coo_matrix((data, (rows, cols)), shape=(n_act, n_dof)).tocsr()
    else:
        raise ValueError(f"Unsupported bias_mode: {bias_mode!r}.")

    return _DOFMapping(
        bias_mode=bias_mode,
        P=P,
        PT=P.T.tocsr(),
        n_dof=n_dof,
        free_active_mask=free_mask,
        src_dof_idx=src_dof_idx,
        source_flux_weights=mesh.source_flux_weights,
    )


def eval_q1_point(geometry: SampleGeometry, phi_grid: FloatArray, x: float, y: float) -> float:
    """Evaluate exact Q1 bilinear interpolation of nodal phi_grid at (x, y) inside active mask."""
    ny, nx = geometry.mask.shape
    if phi_grid.shape != (ny + 1, nx + 1):
        raise ValueError(
            f"phi_grid must have shape ({ny + 1}, {nx + 1}); got {phi_grid.shape}."
        )
    tol = 1e-12
    x_nodes = geometry.x_nodes
    y_nodes = geometry.y_nodes
    if (
        not (math.isfinite(x) and math.isfinite(y))
        or x < float(x_nodes[0]) - tol
        or x > float(x_nodes[-1]) + tol
        or y < float(y_nodes[0]) - tol
        or y > float(y_nodes[-1]) + tol
    ):
        raise ValueError(f"Point ({x}, {y}) lies outside the active sample domain.")

    dx = geometry.dx
    dy = geometry.dy
    ix_nom = min(max(math.floor((x - float(x_nodes[0])) / dx), 0), nx - 1)
    iy_nom = min(max(math.floor((y - float(y_nodes[0])) / dy), 0), ny - 1)

    found_iy = -1
    found_ix = -1
    for iy_c in (iy_nom, iy_nom - 1, iy_nom + 1):
        if iy_c < 0 or iy_c >= ny:
            continue
        if y < float(y_nodes[iy_c]) - tol or y > float(y_nodes[iy_c + 1]) + tol:
            continue
        for ix_c in (ix_nom, ix_nom - 1, ix_nom + 1):
            if ix_c < 0 or ix_c >= nx:
                continue
            if not geometry.mask[iy_c, ix_c]:
                continue
            if float(x_nodes[ix_c]) - tol <= x <= float(x_nodes[ix_c + 1]) + tol:
                found_iy = iy_c
                found_ix = ix_c
                break
        if found_iy >= 0:
            break

    if found_iy < 0:
        raise ValueError(f"Point ({x}, {y}) lies outside the active sample domain.")

    x0 = float(x_nodes[found_ix])
    y0 = float(y_nodes[found_iy])
    xi = float(np.clip(2.0 * (x - x0) / dx - 1.0, -1.0, 1.0))
    eta = float(np.clip(2.0 * (y - y0) / dy - 1.0, -1.0, 1.0))

    n0 = 0.25 * (1.0 - xi) * (1.0 - eta)
    n1 = 0.25 * (1.0 + xi) * (1.0 - eta)
    n2 = 0.25 * (1.0 + xi) * (1.0 + eta)
    n3 = 0.25 * (1.0 - xi) * (1.0 + eta)

    val = (
        n0 * float(phi_grid[found_iy, found_ix])
        + n1 * float(phi_grid[found_iy, found_ix + 1])
        + n2 * float(phi_grid[found_iy + 1, found_ix + 1])
        + n3 * float(phi_grid[found_iy + 1, found_ix])
    )
    if not math.isfinite(val):
        raise ValueError(f"Interpolated potential at ({x}, {y}) is non-finite.")
    return val


def eval_q1_probe(geometry: SampleGeometry, phi_grid: FloatArray, probe: ProbeSpec) -> float:
    """Evaluate exact Q1-interpolated scalar potential for a point or segment ProbeSpec."""
    if probe.kind == "point":
        assert probe.x is not None and probe.y is not None
        return eval_q1_point(geometry, phi_grid, probe.x, probe.y)

    assert (
        probe.x1 is not None
        and probe.y1 is not None
        and probe.x2 is not None
        and probe.y2 is not None
    )
    x1, y1, x2, y2 = probe.x1, probe.y1, probe.x2, probe.y2
    dx_seg = x2 - x1
    dy_seg = y2 - y1

    t_breaks = [0.0, 1.0]
    if abs(dx_seg) > 0.0:
        tx = (geometry.x_nodes - x1) / dx_seg
        t_breaks.extend(tx[(tx > 0.0) & (tx < 1.0)].tolist())
    if abs(dy_seg) > 0.0:
        ty = (geometry.y_nodes - y1) / dy_seg
        t_breaks.extend(ty[(ty > 0.0) & (ty < 1.0)].tolist())

    t_arr = np.sort(np.asarray(t_breaks, dtype=np.float64))
    keep = np.ones(t_arr.size, dtype=bool)
    keep[1:] = np.diff(t_arr) > 1e-13
    t_arr = t_arr[keep]
    if t_arr[-1] < 1.0:
        t_arr = np.append(t_arr, 1.0)

    # 2-point Gauss-Legendre quadrature on each sub-interval integrates quadratic phi(t) exactly
    gp = 1.0 / math.sqrt(3.0)
    total_int = 0.0
    total_t = 0.0
    for k in range(t_arr.size - 1):
        t0 = float(t_arr[k])
        t1 = float(t_arr[k + 1])
        dt = t1 - t0
        if dt <= 0.0:
            continue
        tm = 0.5 * (t0 + t1)
        half = 0.5 * dt
        ta = tm - half * gp
        tb = tm + half * gp
        va = eval_q1_point(geometry, phi_grid, x1 + ta * dx_seg, y1 + ta * dy_seg)
        vb = eval_q1_point(geometry, phi_grid, x1 + tb * dx_seg, y1 + tb * dy_seg)
        total_int += half * (va + vb)
        total_t += dt

    if total_t <= 0.0:
        raise ValueError(f"Segment probe {probe.name!r} has zero active integration length.")
    return total_int / total_t


class TransportSolver:
    """2D Q1-FEM nonlinear solver for ∇·(d J(-∇φ, T)) = 0 with damped Newton & continuation."""

    def __init__(
        self,
        geometry: SampleGeometry,
        constitutive: ConstitutiveModel,
        config: SolverConfig | None = None,
    ) -> None:
        """Build precomputed Q1-FEM mesh data and DOF reduction operators."""
        self._geometry = geometry
        self._constitutive = constitutive
        self._config = SolverConfig() if config is None else config
        self._mesh = _build_fem_mesh(geometry, constitutive)
        self._dof_mappings: dict[BiasMode, _DOFMapping] = {
            mode: _build_dof_mapping(self._mesh, mode) for mode in _VALID_BIAS_MODES
        }

        # Precompute reference geometry scales for scale-invariant stopping criteria
        d_mean = float(np.mean(self._mesh.elem_thickness))
        x_min, x_max, y_min, y_max = geometry.bounds
        self._L_typ = max(x_max - x_min, geometry.dx)
        # Source edge width (exact W for rectangular/4-wire bridges)
        src_len = self._estimate_source_width()
        self._W_typ = max(src_len, geometry.dy)
        self._d_mean = d_mean

        n_e = self._mesh.n_active_cells
        if self._mesh.elem_rho_n is not None:
            rho_arr = self._mesh.elem_rho_n
        elif (
            self._mesh.elem_material_id is not None
            and isinstance(constitutive, MultiMaterialConstitutiveModel)
        ):
            rho_arr = np.empty(n_e, dtype=np.float64)
            for mid, sub in constitutive.models.items():
                rho_arr[self._mesh.elem_material_id == mid] = sub.material.rho_n
        else:
            rho_arr = np.full(n_e, constitutive.material.rho_n, dtype=np.float64)

        if self._mesh.elem_Jc0 is not None:
            jc0_arr = self._mesh.elem_Jc0
        elif (
            self._mesh.elem_material_id is not None
            and isinstance(constitutive, MultiMaterialConstitutiveModel)
        ):
            jc0_arr = np.empty(n_e, dtype=np.float64)
            for mid, sub in constitutive.models.items():
                jc0_arr[self._mesh.elem_material_id == mid] = sub.material.Jc0
        else:
            jc0_arr = np.full(n_e, constitutive.material.Jc0, dtype=np.float64)

        # Robust median conductivity so tiny high-rho barriers or low-rho pads do not skew scales
        self._sigma_typ = float(np.median(1.0 / rho_arr))
        sc_mask = jc0_arr > 0.0
        self._Jc_typ = float(np.mean(jc0_arr[sc_mask])) if np.any(sc_mask) else 0.0
        self._e_char_eff = float(np.max((rho_arr * jc0_arr)[sc_mask])) if np.any(sc_mask) else 0.0

        # Precompute flattened Q1 stiffness basis products (4, 16) and active cell centers
        Gx = self._mesh.Gx
        Gy = self._mesh.Gy
        self._B_xx = (Gx[:, :, None] * Gx[:, None, :]).reshape(4, 16)
        self._B_xy_sym = (
            Gx[:, :, None] * Gy[:, None, :] + Gy[:, :, None] * Gx[:, None, :]
        ).reshape(4, 16)
        self._B_yy = (Gy[:, :, None] * Gy[:, None, :]).reshape(4, 16)
        self._xc_active, self._yc_active = geometry.element_centers()

        # Inspect constitutive.evaluate capabilities and precompute per-element target E0
        try:
            eval_params = inspect.signature(constitutive.evaluate).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in eval_params.values())
            self._accepts_jc_scaling = has_var_kw or ("jc_scaling" in eval_params)
            self._accepts_jc_exponent = has_var_kw or ("jc_exponent" in eval_params)
            self._accepts_material_id = has_var_kw or ("material_id" in eval_params)
        except (TypeError, ValueError):
            self._accepts_jc_scaling = False
            self._accepts_jc_exponent = False
            self._accepts_material_id = False

        if self._mesh.elem_material_id is not None and isinstance(
            constitutive, MultiMaterialConstitutiveModel
        ):
            constitutive._validate_material_ids(
                self._mesh.elem_material_id, (self._mesh.n_active_cells,)
            )

        self._elem_target_e0: FloatArray | None = None
        if self._mesh.elem_e0 is not None:
            self._elem_target_e0 = self._mesh.elem_e0[:, None]
        elif (
            self._mesh.elem_material_id is not None
            and isinstance(constitutive, MultiMaterialConstitutiveModel)
        ):
            e0_per_elem = np.zeros(self._mesh.n_active_cells, dtype=np.float64)
            any_e0 = False
            for mid, sub in constitutive.models.items():
                sub_e0 = sub.effective_e0()
                if sub_e0 is not None:
                    e0_per_elem[self._mesh.elem_material_id == mid] = float(sub_e0)
                    any_e0 = True
            if any_e0:
                self._elem_target_e0 = e0_per_elem[:, None]

        if self._elem_target_e0 is not None:
            e0_flat = self._elem_target_e0.ravel()
            e0_sc = e0_flat[sc_mask & (e0_flat > 0.0)] if np.any(sc_mask) else e0_flat[e0_flat > 0.0]
            self._e0_eff_target: float | None = (
                float(np.min(e0_sc)) if e0_sc.size > 0 else constitutive.effective_e0()
            )
        else:
            self._e0_eff_target = constitutive.effective_e0()

    def _estimate_source_width(self) -> float:
        mask = self._geometry.mask
        src = self._geometry.source_nodes
        dx = self._geometry.dx
        dy = self._geometry.dy
        left = mask.copy()
        left[:, 1:] &= ~mask[:, :-1]
        right = mask.copy()
        right[:, :-1] &= ~mask[:, 1:]
        bot = mask.copy()
        bot[1:, :] &= ~mask[:-1, :]
        top = mask.copy()
        top[:-1, :] &= ~mask[1:, :]
        length = (
            float(np.count_nonzero(left & src[:-1, :-1] & src[1:, :-1])) * dy
            + float(np.count_nonzero(right & src[:-1, 1:] & src[1:, 1:])) * dy
            + float(np.count_nonzero(bot & src[:-1, :-1] & src[:-1, 1:])) * dx
            + float(np.count_nonzero(top & src[1:, :-1] & src[1:, 1:])) * dx
        )
        return length if length > 0.0 else float(np.count_nonzero(src)) * dy

    @property
    def geometry(self) -> SampleGeometry:
        """Return associated SampleGeometry."""
        return self._geometry

    @property
    def constitutive(self) -> ConstitutiveModel:
        """Return associated ConstitutiveModel."""
        return self._constitutive

    @property
    def config(self) -> SolverConfig:
        """Return SolverConfig."""
        return self._config

    @property
    def mesh(self) -> FEMMeshData:
        """Return precomputed FEMMeshData."""
        return self._mesh

    def evaluate_temperature_at_gauss(
        self,
        thermal: ThermalModel,
        x_L: float,
        y_L: float,
        T0: float,
    ) -> FloatArray:
        """Evaluate T(x, y) [K] at all (N_e, 4) Gauss quadrature points."""
        return thermal(self._mesh.gauss_x, self._mesh.gauss_y, x_L, y_L, T0)

    def _phi_dirichlet(self, bias_mode: BiasMode, bias_value: float) -> FloatArray | None:
        if bias_mode != "voltage":
            return None
        phi_dir = np.zeros(self._mesh.n_active_nodes, dtype=np.float64)
        phi_dir[self._mesh.source_active_mask] = bias_value
        return phi_dir

    def _expand_u(
        self, u: FloatArray, mapping: _DOFMapping, phi_dir: FloatArray | None
    ) -> FloatArray:
        phi_act = mapping.P @ u if mapping.n_dof > 0 else np.zeros(self._mesh.n_active_nodes, dtype=np.float64)
        if phi_dir is not None:
            phi_act = phi_act + phi_dir
        return phi_act

    def _project_phi(
        self, phi_act: FloatArray, mapping: _DOFMapping
    ) -> FloatArray:
        if mapping.n_dof == 0:
            return np.zeros(0, dtype=np.float64)
        if mapping.bias_mode == "current_equipotential":
            u = np.empty(mapping.n_dof, dtype=np.float64)
            u[:-1] = phi_act[mapping.free_active_mask]
            u[-1] = float(np.mean(phi_act[self._mesh.source_active_mask]))
            return u
        return phi_act[mapping.free_active_mask].copy()

    def _eval_constitutive_gauss(
        self,
        phi_act: FloatArray,
        T_gauss: FloatArray,
        e0_override: float | None = None,
    ) -> ConstitutiveEvaluation:
        mesh = self._mesh
        phi_e = phi_act[mesh.elem_nodes]  # (N_e, 4)
        Ex = -(phi_e @ mesh.Gx.T)         # (N_e, 4)
        Ey = -(phi_e @ mesh.Gy.T)         # (N_e, 4)
        Tc = None if mesh.elem_Tc is None else mesh.elem_Tc[:, None]
        Jc0 = None if mesh.elem_Jc0 is None else mesh.elem_Jc0[:, None]
        rho_n = None if mesh.elem_rho_n is None else mesh.elem_rho_n[:, None]
        if e0_override is None:
            e0_eval: FloatArray | float | None = None if mesh.elem_e0 is None else mesh.elem_e0[:, None]
        elif self._elem_target_e0 is not None:
            e0_eval = np.maximum(self._elem_target_e0, float(e0_override))
        else:
            e0_eval = float(e0_override)

        extra_kwargs: dict[str, object] = {}
        if mesh.elem_jc_scaling is not None and self._accepts_jc_scaling:
            extra_kwargs["jc_scaling"] = mesh.elem_jc_scaling[:, None]
        if mesh.elem_jc_exponent is not None and self._accepts_jc_exponent:
            extra_kwargs["jc_exponent"] = mesh.elem_jc_exponent[:, None]
        if mesh.elem_material_id is not None and self._accepts_material_id:
            extra_kwargs["material_id"] = mesh.elem_material_id[:, None]

        return self._constitutive.evaluate(
            Ex,
            Ey,
            T_gauss,
            Tc=Tc,
            Jc0=Jc0,
            rho_n=rho_n,
            e0_override=e0_eval,
            **extra_kwargs,
        )

    def _assemble(
        self,
        phi_act: FloatArray,
        T_gauss: FloatArray,
        bias_value: float,
        mapping: _DOFMapping,
        e0_override: float | None = None,
        *,
        need_hessian: bool = True,
    ) -> tuple[float, FloatArray, FloatArray, sp.csr_matrix | None]:
        mesh = self._mesh
        ev = self._eval_constitutive_gauss(phi_act, T_gauss, e0_override=e0_override)
        dw = mesh.elem_thickness[:, None] * mesh.gauss_weight  # (N_e, 1)

        F_free = float(np.sum(dw * ev.W))

        # r_e[e, a] = -sum_q d_e w_q (Jx * Gx[q, a] + Jy * Gy[q, a])
        r_e = -(
            (dw * ev.Jx) @ mesh.Gx + (dw * ev.Jy) @ mesh.Gy
        )  # (N_e, 4)
        g_act = np.bincount(
            mesh.elem_nodes.ravel(),
            weights=r_e.ravel(),
            minlength=mesh.n_active_nodes,
        ).astype(np.float64, copy=False)

        if mapping.bias_mode == "current_equipotential":
            assert mapping.src_dof_idx is not None
            u_src = float(np.mean(phi_act[mesh.source_active_mask]))
            F_red = F_free - bias_value * u_src
            g_red = mapping.PT @ g_act
            g_red[mapping.src_dof_idx] -= bias_value
        elif mapping.bias_mode == "current_uniform":
            f_ext = bias_value * mapping.source_flux_weights
            F_red = F_free - float(np.dot(f_ext, phi_act))
            g_red = mapping.PT @ (g_act - f_ext)
        else:
            F_red = F_free
            g_red = mapping.PT @ g_act

        if not need_hessian or mapping.n_dof == 0:
            return F_red, g_act, g_red, None

        # Vectorized element stiffness K_e flattened to (N_e, 16)
        wDxx = dw * ev.Dxx  # (N_e, 4)
        wDxy = dw * ev.Dxy
        wDyy = dw * ev.Dyy
        K_e_flat = wDxx @ self._B_xx + wDxy @ self._B_xy_sym + wDyy @ self._B_yy

        n_act = mesh.n_active_nodes
        K_act = sp.coo_matrix(
            (K_e_flat.ravel(), (mesh.coo_rows, mesh.coo_cols)),
            shape=(n_act, n_act),
        ).tocsr()
        K_red = (mapping.PT @ K_act @ mapping.P).tocsr()
        return F_red, g_act, g_red, K_red

    def evaluate_functional(
        self,
        phi_active: FloatArray,
        T_gauss: FloatArray,
        bias_value: float,
        bias_mode: BiasMode,
        e0_override: float | None = None,
    ) -> float:
        """Evaluate total convex energy functional F[phi] for given nodal potentials and T_gauss."""
        phi_arr = np.asarray(phi_active, dtype=np.float64)
        if phi_arr.shape != (self._mesh.n_active_nodes,):
            raise ValueError(
                f"phi_active must have shape ({self._mesh.n_active_nodes},); got {phi_arr.shape}."
            )
        T_arr = self._validate_T_gauss(T_gauss)
        if bias_mode not in _VALID_BIAS_MODES:
            raise ValueError(f"Unsupported bias_mode: {bias_mode!r}.")
        mapping = self._dof_mappings[bias_mode]
        F_red, _, _, _ = self._assemble(
            phi_arr, T_arr, float(bias_value), mapping, e0_override=e0_override, need_hessian=False
        )
        return F_red

    def _validate_T_gauss(self, T_gauss: FloatArray) -> FloatArray:
        T_arr = np.asarray(T_gauss, dtype=np.float64)
        expected = (self._mesh.n_active_cells, 4)
        if T_arr.shape != expected:
            raise ValueError(
                f"T_gauss must have shape {expected}; got {T_arr.shape}."
            )
        if not np.all(np.isfinite(T_arr)) or np.any(T_arr <= 0.0):
            raise ValueError("T_gauss must be finite and strictly > 0 K everywhere.")
        return T_arr

    def _compute_scales(
        self,
        bias_mode: BiasMode,
        bias_value: float,
        phi_act: FloatArray,
        e0_val: float | None,
    ) -> tuple[float, float]:
        e0_use = 0.0 if e0_val is None else e0_val
        I_c_typ = self._Jc_typ * self._d_mean * self._W_typ
        I_e0 = self._sigma_typ * self._d_mean * self._W_typ * e0_use
        if bias_mode == "voltage":
            I_v = self._sigma_typ * self._d_mean * self._W_typ * abs(bias_value) / self._L_typ
            I_scale = max(I_v, I_c_typ, I_e0, 1.0e-15)
            V_scale = max(abs(bias_value), e0_use * self._L_typ, 1.0e-15)
        else:
            I_scale = max(abs(bias_value), I_c_typ, I_e0, 1.0e-15)
            R_N_typ = (self._L_typ / self._W_typ) / (self._sigma_typ * self._d_mean)
            v_src_est = float(np.max(np.abs(phi_act[self._mesh.source_active_mask]))) if phi_act.size else 0.0
            V_scale = max(v_src_est, R_N_typ * abs(bias_value), e0_use * self._L_typ, 1.0e-15)
        return I_scale, V_scale

    def _run_newton_stage(
        self,
        u_init: FloatArray,
        T_gauss: FloatArray,
        bias_value: float,
        mapping: _DOFMapping,
        phi_dir: FloatArray | None,
        e0_override: float | None,
        rtol: float,
        atol: float,
        step_rtol: float,
        step_atol: float,
        max_iters: int,
    ) -> tuple[FloatArray, ConvergenceInfo, FloatArray]:
        cfg = self._config
        u = u_init.copy()
        e0_eff = e0_override if e0_override is not None else self._e0_eff_target

        if mapping.n_dof == 0:
            phi_act = self._expand_u(u, mapping, phi_dir)
            F_red, g_act, _, _ = self._assemble(
                phi_act, T_gauss, bias_value, mapping, e0_override=e0_override, need_hessian=False
            )
            return u, ConvergenceInfo(
                converged=True,
                iterations=0,
                residual_abs=0.0,
                residual_rel=0.0,
                step_norm=0.0,
                energy=F_red,
                message="Zero unconstrained DOFs.",
            ), g_act

        step_norm = math.inf
        iterations = 0
        converged = False
        message = ""
        res_abs = math.inf
        res_rel = math.inf
        F_red = math.inf
        g_act = np.zeros(self._mesh.n_active_nodes, dtype=np.float64)

        for it in range(max_iters):
            phi_act = self._expand_u(u, mapping, phi_dir)
            F_red, g_act, g_red, K_red = self._assemble(
                phi_act, T_gauss, bias_value, mapping, e0_override=e0_override, need_hessian=True
            )
            assert K_red is not None
            I_scale, V_scale = self._compute_scales(mapping.bias_mode, bias_value, phi_act, e0_eff)

            res_abs = float(np.linalg.norm(g_red, ord=np.inf))
            res_rel = res_abs / I_scale
            res_tol = rtol * I_scale + atol
            step_tol = step_rtol * V_scale + step_atol

            if res_abs <= res_tol:
                if (it == 0 and res_abs <= min(atol, 1e-12 * I_scale)) or step_norm <= step_tol:
                    converged = True
                    message = "Converged."
                    break

            # Linear solve with Levenberg-Marquardt safeguard
            du = None
            slope = 0.0
            lam_used = 0.0
            diag_K = K_red.diagonal()
            diag_K = np.where(diag_K > 0.0, diag_K, 1.0)
            for lam in cfg.lm_damping_levels:
                if lam == 0.0:
                    K_sys = K_red
                else:
                    K_sys = K_red + sp.diags(lam * diag_K, format="csr")
                cand = spla.spsolve(K_sys, -g_red)
                cand_arr = np.asarray(cand, dtype=np.float64)
                if np.all(np.isfinite(cand_arr)):
                    s_val = float(np.dot(g_red, cand_arr))
                    if s_val < 0.0:
                        du = cand_arr
                        slope = s_val
                        lam_used = lam
                        break

            if du is None:
                # If residual is already small and step cannot descend due to machine precision
                if res_abs <= res_tol:
                    converged = True
                    message = "Converged at machine-precision gradient plateau."
                    break
                message = "Linear solver failed to find a finite descent direction."
                break

            # IEEE-754 float64 ULP floor guard: in stiff regimes (e.g., PowerLawTwoFluidModel with tiny E0),
            # a 1-ULP quantization step in u near the exact minimizer produces gradient noise K_red * ulp(u)
            # larger than res_tol while the full un-damped Newton step ||du||_inf is already <= 8 * eps * max(|u|).
            u_max = float(np.max(np.abs(u))) if u.size > 0 else 0.0
            du_inf = float(np.linalg.norm(du, ord=np.inf))
            ulp_step_floor = 8.0 * float(np.finfo(np.float64).eps) * max(u_max, V_scale)
            ulp_grad_floor = 8.0 * float(np.max(diag_K * np.spacing(np.abs(u)))) if u.size > 0 else 0.0
            if (
                it >= 1
                and lam_used == 0.0
                and du_inf <= ulp_step_floor
                and res_abs <= max(res_tol, ulp_grad_floor)
                and res_rel <= max(rtol, 1.0e-4)
            ):
                converged = True
                message = "Converged at float64 ULP floor."
                break

            # Armijo backtracking line search
            alpha = 1.0
            accepted = False
            hit_ulp_floor = False
            for _ in range(cfg.max_line_search_steps):
                u_trial = u + alpha * du
                if np.array_equal(u_trial, u):
                    if res_abs <= max(res_tol, ulp_grad_floor) and res_rel <= max(rtol, 1.0e-4):
                        hit_ulp_floor = True
                    break
                phi_trial = self._expand_u(u_trial, mapping, phi_dir)
                F_trial, g_act_trial, g_red_trial, _ = self._assemble(
                    phi_trial,
                    T_gauss,
                    bias_value,
                    mapping,
                    e0_override=e0_override,
                    need_hessian=False,
                )
                if math.isfinite(F_trial) and F_trial <= F_red + cfg.armijo_c1 * alpha * slope:
                    u = u_trial
                    F_red = F_trial
                    g_act = g_act_trial
                    accepted = True
                    break
                # Roundoff plateau guard when near minimum
                if (
                    math.isfinite(F_trial)
                    and abs(alpha * slope) <= 1e-14 * max(abs(F_red), 1.0)
                    and float(np.linalg.norm(g_red_trial, ord=np.inf)) < res_abs
                ):
                    u = u_trial
                    F_red = F_trial
                    g_act = g_act_trial
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted:
                if res_abs <= res_tol or hit_ulp_floor:
                    converged = True
                    message = (
                        "Converged at float64 ULP floor."
                        if hit_ulp_floor
                        else "Converged at line-search roundoff floor."
                    )
                else:
                    message = "Armijo line search failed to decrease functional."
                break

            step_norm = float(np.linalg.norm(alpha * du, ord=np.inf))
            iterations = it + 1

            # Check convergence immediately after accepting a tiny step
            if step_norm <= step_tol:
                phi_act = self._expand_u(u, mapping, phi_dir)
                F_red, g_act, g_red, _ = self._assemble(
                    phi_act,
                    T_gauss,
                    bias_value,
                    mapping,
                    e0_override=e0_override,
                    need_hessian=False,
                )
                I_scale, _ = self._compute_scales(mapping.bias_mode, bias_value, phi_act, e0_eff)
                res_abs = float(np.linalg.norm(g_red, ord=np.inf))
                res_rel = res_abs / I_scale
                if res_abs <= rtol * I_scale + atol:
                    converged = True
                    message = "Converged."
                    break
        else:
            # Final check after max_iters
            phi_act = self._expand_u(u, mapping, phi_dir)
            F_red, g_act, g_red, _ = self._assemble(
                phi_act, T_gauss, bias_value, mapping, e0_override=e0_override, need_hessian=False
            )
            I_scale, V_scale = self._compute_scales(mapping.bias_mode, bias_value, phi_act, e0_eff)
            res_abs = float(np.linalg.norm(g_red, ord=np.inf))
            res_rel = res_abs / I_scale
            if res_abs <= rtol * I_scale + atol and step_norm <= step_rtol * V_scale + step_atol:
                converged = True
                message = "Converged."
            else:
                message = f"Did not converge within {max_iters} Newton iterations."

        info = ConvergenceInfo(
            converged=converged,
            iterations=iterations,
            residual_abs=res_abs,
            residual_rel=res_rel,
            step_norm=0.0 if not math.isfinite(step_norm) else step_norm,
            energy=F_red,
            continuation_stages=1,
            used_warm_start=False,
            message=message,
        )
        return u, info, g_act

    def _build_continuation_ladder(self, e0_target: float) -> list[float]:
        e_char = self._e_char_eff
        if e_char <= 0.0:
            return [e0_target]
        e0_start = self._config.continuation_start_ratio * e_char
        if e0_start <= e0_target:
            return [e0_target]
        ladder: list[float] = []
        curr = e0_start
        factor = self._config.continuation_factor
        for _ in range(20):
            if curr <= e0_target * (1.0 + 1e-12):
                break
            ladder.append(curr)
            curr *= factor
        ladder.append(e0_target)
        return ladder

    def solve(
        self,
        T_gauss: FloatArray,
        bias_value: float,
        T_centers: FloatArray | None = None,
        bias_mode: BiasMode | None = None,
        initial_phi: FloatArray | None = None,
        x_L: float | None = None,
        y_L: float | None = None,
        T0: float = 0.0,
    ) -> SimulationResult:
        """Solve nonlinear transport problem for given Gauss-point temperature array T_gauss [K].

        Raises RuntimeError only if solver configuration forbids fallback and Newton diverges;
        otherwise always attaches ConvergenceInfo (check result.convergence.converged).
        """
        T_g = self._validate_T_gauss(T_gauss)
        bias_f = float(bias_value)
        if not math.isfinite(bias_f):
            raise ValueError(f"bias_value must be finite; got {bias_value!r}.")

        mode: BiasMode = self._config.bias_mode if bias_mode is None else bias_mode
        if mode not in _VALID_BIAS_MODES:
            raise ValueError(f"Unsupported bias_mode: {mode!r}.")
        mapping = self._dof_mappings[mode]
        phi_dir = self._phi_dirichlet(mode, bias_f)

        mesh = self._mesh
        ny, nx = self._geometry.mask.shape
        if T_centers is None:
            T_c_active = np.mean(T_g, axis=1)
        else:
            T_c_arr = np.asarray(T_centers, dtype=np.float64)
            if T_c_arr.shape != (ny, nx):
                raise ValueError(
                    f"T_centers must have shape ({ny}, {nx}); got {T_c_arr.shape}."
                )
            T_c_active = T_c_arr[mesh.active_cell_iy, mesh.active_cell_ix]
            if not np.all(np.isfinite(T_c_active)) or np.any(T_c_active <= 0.0):
                raise ValueError("T_centers must be finite and > 0 K inside active mask.")

        used_warm_start = initial_phi is not None
        if initial_phi is not None:
            phi_in = np.asarray(initial_phi, dtype=np.float64)
            if phi_in.shape != (ny + 1, nx + 1):
                raise ValueError(
                    f"initial_phi must have shape ({ny + 1}, {nx + 1}); got {phi_in.shape}."
                )
            phi_init_act = phi_in[mesh.active_node_iy, mesh.active_node_ix]
            if not np.all(np.isfinite(phi_init_act)):
                raise ValueError("initial_phi contains non-finite values at active nodes.")
            u0 = self._project_phi(phi_init_act, mapping)
        else:
            u0 = np.zeros(mapping.n_dof, dtype=np.float64)

        cfg = self._config
        e0_target = self._e0_eff_target

        # Trivial zero-bias guard (independent of warm start when u=0 is exact)
        zero_solved = False
        if bias_f == 0.0:
            u_zero = np.zeros(mapping.n_dof, dtype=np.float64)
            phi_zero = np.zeros(mesh.n_active_nodes, dtype=np.float64)
            F_zero, g_act_zero, g_red_zero, _ = self._assemble(
                phi_zero, T_g, 0.0, mapping, e0_override=None, need_hessian=False
            )
            if mapping.n_dof == 0 or float(np.linalg.norm(g_red_zero, ord=np.inf)) == 0.0:
                u_sol = u_zero
                g_act = g_act_zero
                conv = ConvergenceInfo(
                    converged=True,
                    iterations=0,
                    residual_abs=0.0,
                    residual_rel=0.0,
                    step_norm=0.0,
                    energy=F_zero,
                    continuation_stages=1,
                    used_warm_start=used_warm_start,
                    message="Zero bias trivial solution.",
                )
                zero_solved = True

        if not zero_solved:
            e_char = self._e_char_eff
            need_cont = (
                cfg.use_continuation
                and not used_warm_start
                and e0_target is not None
                and e_char > 0.0
                and e0_target < 0.05 * e_char
            )

            if not need_cont:
                u_sol, conv, g_act = self._run_newton_stage(
                    u0,
                    T_g,
                    bias_f,
                    mapping,
                    phi_dir,
                    e0_override=None,
                    rtol=cfg.rtol,
                    atol=cfg.atol,
                    step_rtol=cfg.step_rtol,
                    step_atol=cfg.step_atol,
                    max_iters=cfg.max_newton_iters,
                )
                if not conv.converged and cfg.use_continuation and e0_target is not None and e_char > 0.0:
                    need_cont = True
                else:
                    conv = ConvergenceInfo(
                        converged=conv.converged,
                        iterations=conv.iterations,
                        residual_abs=conv.residual_abs,
                        residual_rel=conv.residual_rel,
                        step_norm=conv.step_norm,
                        energy=conv.energy,
                        continuation_stages=1,
                        used_warm_start=used_warm_start,
                        message=conv.message,
                    )

            if need_cont:
                assert e0_target is not None
                ladder = self._build_continuation_ladder(e0_target)
                u_curr = np.zeros(mapping.n_dof, dtype=np.float64)
                total_iters = 0
                stages_run = 0
                stage_rtol = max(10.0 * cfg.rtol, cfg.continuation_rtol)
                for idx, e0_stage in enumerate(ladder):
                    is_final = idx == len(ladder) - 1
                    u_curr, stage_conv, g_act = self._run_newton_stage(
                        u_curr,
                        T_g,
                        bias_f,
                        mapping,
                        phi_dir,
                        e0_override=None if is_final else e0_stage,
                        rtol=cfg.rtol if is_final else stage_rtol,
                        atol=cfg.atol,
                        step_rtol=cfg.step_rtol if is_final else max(10.0 * cfg.step_rtol, 1e-6),
                        step_atol=cfg.step_atol,
                        max_iters=cfg.max_newton_iters,
                    )
                    total_iters += stage_conv.iterations
                    stages_run += 1
                u_sol = u_curr
                conv = ConvergenceInfo(
                    converged=stage_conv.converged,
                    iterations=total_iters,
                    residual_abs=stage_conv.residual_abs,
                    residual_rel=stage_conv.residual_rel,
                    step_norm=stage_conv.step_norm,
                    energy=stage_conv.energy,
                    continuation_stages=stages_run,
                    used_warm_start=used_warm_start,
                    message=stage_conv.message,
                )

        phi_act = self._expand_u(u_sol, mapping, phi_dir)

        # Build full (ny+1, nx+1) phi grid with NaN at inactive nodes
        phi_grid = np.full((ny + 1, nx + 1), np.nan, dtype=np.float64)
        phi_grid[mesh.active_node_iy, mesh.active_node_ix] = phi_act

        # Reconstruct cell-center fields at (xi=0, eta=0)
        phi_e = phi_act[mesh.elem_nodes]
        Ex_c = -(phi_e @ mesh.Gx_center)
        Ey_c = -(phi_e @ mesh.Gy_center)
        center_kwargs: dict[str, object] = {}
        if mesh.elem_jc_scaling is not None and self._accepts_jc_scaling:
            center_kwargs["jc_scaling"] = mesh.elem_jc_scaling
        if mesh.elem_jc_exponent is not None and self._accepts_jc_exponent:
            center_kwargs["jc_exponent"] = mesh.elem_jc_exponent
        if mesh.elem_material_id is not None and self._accepts_material_id:
            center_kwargs["material_id"] = mesh.elem_material_id
        ev_c = self._constitutive.evaluate(
            Ex_c,
            Ey_c,
            T_c_active,
            Tc=mesh.elem_Tc,
            Jc0=mesh.elem_Jc0,
            rho_n=mesh.elem_rho_n,
            e0_override=mesh.elem_e0,
            **center_kwargs,
        )

        def _scatter_cell(vals: FloatArray) -> FloatArray:
            arr = np.full((ny, nx), np.nan, dtype=np.float64)
            arr[mesh.active_cell_iy, mesh.active_cell_ix] = vals
            return arr

        T_grid = _scatter_cell(T_c_active)
        Ex_grid = _scatter_cell(Ex_c)
        Ey_grid = _scatter_cell(Ey_c)
        E_mag_grid = _scatter_cell(np.hypot(Ex_c, Ey_c))
        Jx_grid = _scatter_cell(ev_c.Jx)
        Jy_grid = _scatter_cell(ev_c.Jy)
        J_mag_grid = _scatter_cell(np.hypot(ev_c.Jx, ev_c.Jy))
        Jsx_grid = _scatter_cell(ev_c.Jsx)
        Jsy_grid = _scatter_cell(ev_c.Jsy)
        Js_mag_grid = _scatter_cell(np.hypot(ev_c.Jsx, ev_c.Jsy))
        Jnx_grid = _scatter_cell(ev_c.Jnx)
        Jny_grid = _scatter_cell(ev_c.Jny)
        Jn_mag_grid = _scatter_cell(np.hypot(ev_c.Jnx, ev_c.Jny))
        dissipation_grid = _scatter_cell(ev_c.Jx * Ex_c + ev_c.Jy * Ey_c)

        # Terminal diagnostics
        I_src_fem = float(np.sum(g_act[mesh.source_active_mask]))
        I_drain_fem = float(-np.sum(g_act[mesh.drain_active_mask]))
        if mode == "voltage":
            I_total = I_src_fem
            V_source = bias_f
        elif mode == "current_equipotential":
            assert mapping.src_dof_idx is not None
            I_total = bias_f
            V_source = float(u_sol[mapping.src_dof_idx]) if mapping.n_dof > 0 else 0.0
        else:
            I_total = bias_f
            V_source = float(np.dot(mesh.source_flux_weights, phi_act))

        # Probe evaluation
        probe_potentials: dict[str, float] = {}
        phi_pos = self.probe_potential(phi_grid, self._geometry.probe_pos)
        phi_neg = self.probe_potential(phi_grid, self._geometry.probe_neg)
        probe_potentials[self._geometry.probe_pos.name] = phi_pos
        probe_potentials[self._geometry.probe_neg.name] = phi_neg
        for name, probe in self._geometry.aux_probes.items():
            probe_potentials[name] = self.probe_potential(phi_grid, probe)
        V_probes = phi_pos - phi_neg

        return SimulationResult(
            x_L=x_L,
            y_L=y_L,
            T0=float(T0),
            bias_mode=mode,
            bias_value=bias_f,
            I_total=I_total,
            V_source=V_source,
            V_probes=V_probes,
            probe_potentials=probe_potentials,
            T=T_grid,
            phi=phi_grid,
            Ex=Ex_grid,
            Ey=Ey_grid,
            E_mag=E_mag_grid,
            Jx=Jx_grid,
            Jy=Jy_grid,
            J_mag=J_mag_grid,
            Jsx=Jsx_grid,
            Jsy=Jsy_grid,
            Js_mag=Js_mag_grid,
            Jnx=Jnx_grid,
            Jny=Jny_grid,
            Jn_mag=Jn_mag_grid,
            dissipation=dissipation_grid,
            convergence=conv,
            meta={
                "thickness": self._constitutive.material.thickness,
                "I_source_fem": I_src_fem,
                "I_drain_fem": I_drain_fem,
            },
        )

    def solve_for_laser(
        self,
        thermal: ThermalModel,
        x_L: float,
        y_L: float,
        T0: float,
        bias_value: float,
        bias_mode: BiasMode | None = None,
        initial_phi: FloatArray | None = None,
        initial_state: object | None = None,
    ) -> SimulationResult:
        """Evaluate thermal(x_L, y_L, T0) at Gauss points and cell centers, then call solve()."""
        T_gauss = self.evaluate_temperature_at_gauss(thermal, x_L, y_L, T0)
        T_centers = np.full(self._geometry.mask.shape, np.nan, dtype=np.float64)
        mesh = self._mesh
        T_centers[mesh.active_cell_iy, mesh.active_cell_ix] = thermal(
            self._xc_active, self._yc_active, x_L, y_L, T0
        )
        return self.solve(
            T_gauss=T_gauss,
            bias_value=bias_value,
            T_centers=T_centers,
            bias_mode=bias_mode,
            initial_phi=initial_phi,
            x_L=float(x_L),
            y_L=float(y_L),
            T0=float(T0),
        )

    def probe_potential(self, phi_grid: FloatArray, probe: ProbeSpec) -> float:
        """Extract exact Q1-interpolated scalar potential [V] for a point or segment ProbeSpec."""
        return eval_q1_probe(self._geometry, phi_grid, probe)
