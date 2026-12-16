from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .constitutive import ConstitutiveModel, LinearBolometricModel, SmoothTwoFluidModel
from .geometry import SampleGeometry
from .solver import FEMMeshData, _DOFMapping, _build_dof_mapping, _build_fem_mesh, eval_q1_probe
from .thermal import ThermalModel
from .types import (
    BiasMode,
    BoolArray,
    ConvergenceInfo,
    FloatArray,
    ProbeSpec,
    ScreeningConfig,
    SimulationResult,
)

_MU0 = 4.0e-7 * math.pi


@dataclass(frozen=True)
class ScreeningMeshData:
    """Precomputed stream-function topology, Biot-Savart inductance, and Helmholtz projection data."""

    fem: FEMMeshData
    top_bank: NDArray[np.intp]
    bot_bank: NDArray[np.intp]
    free_stream_mask: BoolArray
    L_mag: FloatArray                  # (N_act, N_act) Biot-Savart inductance matrix [H]
    L_mag_ff: FloatArray               # (N_free, N_free) cached free-DOF Biot-Savart matrix [H]
    n_free: int                        # Number of free stream-function DOFs
    ke_keep_idx: NDArray[np.intp]      # Indices into flattened Ke (16*N_e,) for free-free entries
    h_ff_flat_idx: NDArray[np.intp]    # Target flat indices into H_ff (N_free*N_free,)
    S_yy: FloatArray                   # (4, 16) Gy_a * Gy_b basis products
    S_xy_sym: FloatArray               # (4, 16) -(Gy_a * Gx_b + Gx_a * Gy_b) basis products
    S_xx: FloatArray                   # (4, 16) Gx_a * Gx_b basis products
    Cx_center: FloatArray              # (N_e, N_act) Ky = Cx_center @ g [1/m]
    Cy_center: FloatArray              # (N_e, N_act) Kx = Cy_center @ g [1/m]
    phi_mappings: dict[BiasMode, _DOFMapping]  # Reduced DOF mappings per current bias mode
    phi_lap_csc: dict[BiasMode, sp.csc_matrix]  # Reduced Q1 Laplacians (picklable)
    tau_diss: float                    # Screening relaxation timescale [s]
    W_eff: float                       # Effective bridge width [m]


def _extract_insulating_banks(
    geometry: SampleGeometry,
    mesh: FEMMeshData,
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Walk the outer boundary of active cells and split into top and bottom insulating banks."""
    mask = geometry.mask
    ny, nx = mask.shape
    n_act = mesh.n_active_nodes
    n2a = mesh.node_to_active

    adj: list[list[int]] = [[] for _ in range(n_act)]
    for iy in range(ny + 1):
        for ix in range(nx):
            up = bool(mask[iy, ix]) if iy < ny else False
            dn = bool(mask[iy - 1, ix]) if iy > 0 else False
            if up != dn:
                u = int(n2a[iy, ix])
                v = int(n2a[iy, ix + 1])
                adj[u].append(v)
                adj[v].append(u)

    for iy in range(ny):
        for ix in range(nx + 1):
            rt = bool(mask[iy, ix]) if ix < nx else False
            lf = bool(mask[iy, ix - 1]) if ix > 0 else False
            if rt != lf:
                u = int(n2a[iy, ix])
                v = int(n2a[iy + 1, ix])
                adj[u].append(v)
                adj[v].append(u)

    bnd_nodes = [u for u, nbrs in enumerate(adj) if nbrs]
    if not bnd_nodes or any(len(adj[u]) != 2 for u in bnd_nodes):
        raise ValueError(
            "ScreeningSolver requires a simply-connected 2D domain without interior holes or pinch points."
        )

    # Walk closed loop and confirm single outer boundary component
    loop = [bnd_nodes[0]]
    prev = -1
    cur = bnd_nodes[0]
    while True:
        n0, n1 = adj[cur]
        nxt = n1 if n0 == prev else n0
        if nxt == loop[0]:
            break
        loop.append(nxt)
        prev, cur = cur, nxt

    if len(loop) != len(bnd_nodes):
        raise ValueError(
            "ScreeningSolver requires a simply-connected domain with a single closed outer boundary."
        )

    src_set = set(int(i) for i in np.flatnonzero(mesh.source_active_mask))
    drn_set = set(int(i) for i in np.flatnonzero(mesh.drain_active_mask))

    ins_adj: dict[int, list[int]] = {u: [] for u in bnd_nodes}
    for k in range(len(loop)):
        u = loop[k]
        v = loop[(k + 1) % len(loop)]
        if (u in src_set and v in src_set) or (u in drn_set and v in drn_set):
            continue
        ins_adj[u].append(v)
        ins_adj[v].append(u)

    seen: set[int] = set()
    banks: list[list[int]] = []
    for u in bnd_nodes:
        if u not in seen and ins_adj[u]:
            comp: list[int] = []
            stack = [u]
            seen.add(u)
            while stack:
                node = stack.pop()
                comp.append(node)
                for nb in ins_adj[node]:
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            banks.append(comp)

    if len(banks) != 2:
        raise ValueError(
            f"ScreeningSolver expects exactly 2 insulating boundary banks between source and drain; found {len(banks)}."
        )

    y_b0 = float(np.mean(geometry.y_nodes[mesh.active_node_iy[banks[0]]]))
    y_b1 = float(np.mean(geometry.y_nodes[mesh.active_node_iy[banks[1]]]))
    top_list, bot_list = (banks[0], banks[1]) if y_b0 >= y_b1 else (banks[1], banks[0])
    return np.asarray(top_list, dtype=np.intp), np.asarray(bot_list, dtype=np.intp)


def _build_screening_mesh(
    geometry: SampleGeometry,
    constitutive: ConstitutiveModel,
    config: ScreeningConfig,
) -> ScreeningMeshData:
    fem = _build_fem_mesh(geometry, constitutive)
    if config.max_dense_nodes is not None and fem.n_active_nodes > config.max_dense_nodes:
        mem_mb = (fem.n_active_nodes * fem.n_active_nodes * 8) / 1.0e6
        raise ValueError(
            f"ScreeningSolver requires {fem.n_active_nodes} active nodes "
            f"(dense Biot-Savart matrix ~{mem_mb:.1f} MB), which exceeds "
            f"ScreeningConfig.max_dense_nodes={config.max_dense_nodes}. "
            "Use a coarser grid or set ScreeningConfig(max_dense_nodes=None) to override."
        )
    top_bank, bot_bank = _extract_insulating_banks(geometry, fem)

    n_e = fem.n_active_cells
    n_act = fem.n_active_nodes
    dx = geometry.dx
    dy = geometry.dy
    area = dx * dy

    # Cell-center curl operators: Kx = +dg/dy, Ky = -dg/dx
    rows_k = np.repeat(np.arange(n_e, dtype=np.intp), 4)
    cols_k = fem.elem_nodes.ravel()
    Cx_c = sp.coo_matrix(
        (np.tile(-fem.Gx_center, n_e), (rows_k, cols_k)), shape=(n_e, n_act)
    ).toarray()
    Cy_c = sp.coo_matrix(
        (np.tile(fem.Gy_center, n_e), (rows_k, cols_k)), shape=(n_e, n_act)
    ).toarray()

    # Exact rectangular self-integral + 1/r Biot-Savart mutual inductance matrix
    xc = geometry.x_centers[fem.active_cell_ix]
    yc = geometry.y_centers[fem.active_cell_iy]
    dist = np.hypot(xc[:, None] - xc[None, :], yc[:, None] - yc[None, :])
    I_self = 2.0 * dx * math.asinh(dy / dx) + 2.0 * dy * math.asinh(dx / dy)
    with np.errstate(divide="ignore"):
        M = (_MU0 / (4.0 * math.pi)) * (area * area / dist)
    np.fill_diagonal(M, (_MU0 / (4.0 * math.pi)) * area * I_self)
    L_mag = Cx_c.T @ M @ Cx_c + Cy_c.T @ M @ Cy_c
    L_mag = 0.5 * (L_mag + L_mag.T)

    fixed_mask = np.zeros(n_act, dtype=bool)
    fixed_mask[top_bank] = True
    fixed_mask[bot_bank] = True
    free_stream_mask = ~fixed_mask

    # Precompute free-DOF inductance slice, scatter map, and vectorized element Hessian bases
    free_idx = np.flatnonzero(free_stream_mask)
    n_free = int(free_idx.size)
    L_mag_ff = np.ascontiguousarray(L_mag[np.ix_(free_idx, free_idx)])
    act_to_free = np.full(n_act, -1, dtype=np.intp)
    act_to_free[free_idx] = np.arange(n_free, dtype=np.intp)
    r_free = act_to_free[fem.coo_rows]
    c_free = act_to_free[fem.coo_cols]
    ke_keep_idx = np.flatnonzero((r_free >= 0) & (c_free >= 0))
    h_ff_flat_idx = np.asarray(r_free[ke_keep_idx] * n_free + c_free[ke_keep_idx], dtype=np.intp)

    Gx = fem.Gx
    Gy = fem.Gy
    S_yy = np.ascontiguousarray((Gy[:, :, None] * Gy[:, None, :]).reshape(4, 16))
    S_xy_sym = np.ascontiguousarray(
        -(Gy[:, :, None] * Gx[:, None, :] + Gx[:, :, None] * Gy[:, None, :]).reshape(4, 16)
    )
    S_xx = np.ascontiguousarray((Gx[:, :, None] * Gx[:, None, :]).reshape(4, 16))

    # Pre-built reduced Q1 Laplacians for Helmholtz potential extraction
    Ke_lap = fem.gauss_weight * (fem.Gx.T @ fem.Gx + fem.Gy.T @ fem.Gy)
    K_lap = sp.coo_matrix(
        (np.tile(Ke_lap.ravel(), n_e), (fem.coo_rows, fem.coo_cols)),
        shape=(n_act, n_act),
    ).tocsc()
    phi_mappings: dict[BiasMode, _DOFMapping] = {}
    phi_lap_csc: dict[BiasMode, sp.csc_matrix] = {}
    for bmode in ("current_equipotential", "current_uniform"):
        mapping = _build_dof_mapping(fem, bmode)
        phi_mappings[bmode] = mapping
        if mapping.n_dof > 0:
            phi_lap_csc[bmode] = (mapping.PT @ K_lap @ mapping.P).tocsc()
        else:
            phi_lap_csc[bmode] = sp.csc_matrix((0, 0), dtype=np.float64)

    mat = constitutive.material
    W_eff = float(np.median(np.sum(geometry.mask, axis=0)) * dy)
    elem_d = fem.elem_thickness
    elem_Tc = fem.elem_Tc if fem.elem_Tc is not None else np.full(n_e, mat.Tc, dtype=np.float64)
    elem_Jc0 = fem.elem_Jc0 if fem.elem_Jc0 is not None else np.full(n_e, mat.Jc0, dtype=np.float64)
    elem_rho = fem.elem_rho_n if fem.elem_rho_n is not None else np.full(n_e, mat.rho_n, dtype=np.float64)
    if fem.elem_lambda0 is not None:
        elem_lam0 = fem.elem_lambda0
    else:
        lam0_scalar = float(mat.lambda0) if mat.lambda0 is not None else math.inf
        elem_lam0 = np.full(n_e, lam0_scalar, dtype=np.float64)

    sc_mask = (elem_Jc0 > 0.0) & np.isfinite(elem_lam0) & (elem_lam0 > 0.0)
    if np.any(sc_mask):
        d_rep = float(np.median(elem_d[sc_mask]))
        rho_rep = float(np.median(elem_rho[sc_mask]))
        lam0_rep = float(np.median(elem_lam0[sc_mask]))
        R_sq_rep = rho_rep / d_rep
        lam_ref = lam0_rep / math.sqrt(1.0 - config.reference_t_ratio ** 4)
        tau_em = _MU0 * (lam_ref * lam_ref / d_rep + W_eff / (2.0 * math.pi)) / R_sq_rep
    else:
        d_rep = float(np.median(elem_d))
        rho_rep = float(np.median(elem_rho))
        R_sq_rep = rho_rep / d_rep
        if mat.lambda0 is not None:
            lam_ref = mat.penetration_depth(config.reference_t_ratio * mat.Tc)
            tau_em = _MU0 * (lam_ref * lam_ref / d_rep + W_eff / (2.0 * math.pi)) / R_sq_rep
        else:
            tau_em = _MU0 * (W_eff / (2.0 * math.pi)) / R_sq_rep
    tau_diss = config.tau_ratio * tau_em

    return ScreeningMeshData(
        fem=fem,
        top_bank=top_bank,
        bot_bank=bot_bank,
        free_stream_mask=free_stream_mask,
        L_mag=L_mag,
        L_mag_ff=L_mag_ff,
        n_free=n_free,
        ke_keep_idx=ke_keep_idx,
        h_ff_flat_idx=h_ff_flat_idx,
        S_yy=S_yy,
        S_xy_sym=S_xy_sym,
        S_xx=S_xx,
        Cx_center=Cx_c,
        Cy_center=Cy_c,
        phi_mappings=phi_mappings,
        phi_lap_csc=phi_lap_csc,
        tau_diss=tau_diss,
        W_eff=W_eff,
    )


class ScreeningSolver:
    """2D thin-film London-Pearl + Biot-Savart self-screening solver using stream functions."""

    def __init__(
        self,
        geometry: SampleGeometry,
        constitutive: ConstitutiveModel,
        config: ScreeningConfig | None = None,
    ) -> None:
        if not isinstance(constitutive, (SmoothTwoFluidModel, LinearBolometricModel)):
            raise NotImplementedError(
                "ScreeningSolver supports SmoothTwoFluidModel and LinearBolometricModel; "
                f"got {type(constitutive).__name__}."
            )
        if geometry.lambda0_map is None and constitutive.material.lambda0 is None:
            raise ValueError(
                f"MaterialParameters({constitutive.material.name!r}).lambda0 must be set for "
                "self-screening when geometry.lambda0_map is None (all built-in library materials include lambda0)."
            )
        if geometry.Jc0_map is not None:
            jc0_active = geometry.Jc0_map[geometry.mask]
        else:
            jc0_active = np.full(
                geometry.active_cell_count, constitutive.material.Jc0, dtype=np.float64
            )
        if geometry.lambda0_map is not None:
            lam0_active = geometry.lambda0_map[geometry.mask]
        else:
            lam0_active = np.full(
                geometry.active_cell_count, float(constitutive.material.lambda0), dtype=np.float64
            )
        sc_cells = jc0_active > 0.0
        if np.any(sc_cells):
            lam0_sc = lam0_active[sc_cells]
            if not np.all(np.isfinite(lam0_sc) & (lam0_sc > 0.0)):
                raise ValueError(
                    "All active superconducting cells (Jc0 > 0) must have finite positive lambda0."
                )
        self._geometry = geometry
        self._constitutive = constitutive
        self._config = ScreeningConfig() if config is None else config
        self._smesh = _build_screening_mesh(geometry, constitutive, self._config)
        self._xc_active = geometry.x_centers[self._smesh.fem.active_cell_ix]
        self._yc_active = geometry.y_centers[self._smesh.fem.active_cell_iy]
        self._phi_lap_lu: dict[BiasMode, spla.SuperLU] = {}

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_phi_lap_lu"] = {}
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        self.__dict__.update(state)
        self._phi_lap_lu = {}

    def _get_phi_lu(self, bias_mode: BiasMode) -> spla.SuperLU:
        lu = self._phi_lap_lu.get(bias_mode)
        if lu is None:
            lu = spla.splu(self._smesh.phi_lap_csc[bias_mode])
            self._phi_lap_lu[bias_mode] = lu
        return lu

    @property
    def geometry(self) -> SampleGeometry:
        return self._geometry

    @property
    def constitutive(self) -> ConstitutiveModel:
        return self._constitutive

    @property
    def config(self) -> ScreeningConfig:
        return self._config

    @property
    def mesh(self) -> FEMMeshData:
        return self._smesh.fem

    def evaluate_temperature_at_gauss(
        self,
        thermal: ThermalModel,
        x_L: float,
        y_L: float,
        T0: float,
    ) -> FloatArray:
        fem = self._smesh.fem
        return np.asarray(thermal(fem.gauss_x, fem.gauss_y, x_L, y_L, T0), dtype=np.float64)

    def _eval_screening_envelope(
        self,
        K_mag: FloatArray,
        T_arr: FloatArray,
        d_arr: FloatArray,
        Tc_arr: FloatArray | float | None,
        Jc0_arr: FloatArray | float | None,
        rho_n_arr: FloatArray | float | None,
        lam0_arr: FloatArray | float | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Evaluate convex screening energy Phi(K), gradient E_scr(K), and exact dE_scr/dK."""
        mat = self._constitutive.material
        tau = self._smesh.tau_diss
        d_b = np.broadcast_to(d_arr, K_mag.shape)
        J_tot = K_mag / d_b
        sig_n = self._constitutive.normal_conductivity(T_arr, rho_n=rho_n_arr)
        rho_n = 1.0 / sig_n
        Jc = self._constitutive.critical_current_density(T_arr, Tc=Tc_arr, Jc0=Jc0_arr)

        if isinstance(self._constitutive, LinearBolometricModel):
            E_scr = tau * rho_n * J_tot
            dE_dK = tau * rho_n / d_b
            Phi = 0.5 * tau * d_b * rho_n * J_tot * J_tot
            return Phi, E_scr, dE_dK

        assert isinstance(self._constitutive, SmoothTwoFluidModel)
        E0 = self._constitutive.effective_e0()
        tc_b = np.asarray(mat.Tc if Tc_arr is None else Tc_arr, dtype=np.float64)
        tc_b, _ = np.broadcast_arrays(tc_b, T_arr)
        ns = np.maximum(0.0, 1.0 - (T_arr / tc_b) ** 4)
        lam0_val = mat.lambda0 if lam0_arr is None else lam0_arr
        lam0_b = np.broadcast_to(np.asarray(lam0_val, dtype=np.float64), T_arr.shape)
        lam0_valid = np.isfinite(lam0_b) & (lam0_b > 0.0)
        lam0_safe = np.where(lam0_valid, lam0_b, 1.0)
        sc_ns = (ns > 1e-12) & lam0_valid & (Jc > 0.0)

        rho_k = np.where(
            sc_ns,
            _MU0 * (lam0_safe * lam0_safe) / (tau * np.maximum(ns, 1e-12)),
            1.0e30,
        )

        active_sc = sc_ns & (J_tot > 0.0)
        Js = np.zeros_like(J_tot)
        st_all = np.zeros_like(J_tot)
        ct_all = np.ones_like(J_tot)

        if np.any(active_sc):
            a = (rho_n[active_sc] + rho_k[active_sc]) * Jc[active_sc]
            b = np.full_like(a, E0)
            rhs = rho_n[active_sc] * J_tot[active_sc]
            lo = np.zeros_like(a)
            hi = np.full_like(a, 0.5 * math.pi - 1.0e-12)
            theta = np.minimum(np.arctan2(rhs, a + b), 0.5 * math.pi - 1.0e-4)
            for _ in range(35):
                st = np.sin(theta)
                ct = np.cos(theta)
                f = a * st + b * (st / ct) - rhs
                lo = np.where(f < 0.0, theta, lo)
                hi = np.where(f > 0.0, theta, hi)
                cand = theta - f / (a * ct + b / (ct * ct))
                theta = np.where((cand <= lo) | (cand >= hi), 0.5 * (lo + hi), cand)
                if float(np.max(np.abs(f) / np.maximum(rhs, 1e-30))) < 1e-15:
                    break
            st = np.sin(theta)
            ct = np.cos(theta)
            st_all[active_sc] = st
            ct_all[active_sc] = ct
            Js[active_sc] = Jc[active_sc] * st

        Jn = J_tot - Js
        E_scr = tau * rho_n * Jn
        dE_dK = tau * rho_n / d_b
        if np.any(active_sc):
            ct3 = np.maximum(ct_all[active_sc], 1e-12) ** 3
            dJs_dJ = rho_n[active_sc] / (
                rho_n[active_sc] + rho_k[active_sc] + (E0 / Jc[active_sc]) / ct3
            )
            dE_dK[active_sc] = (tau * rho_n[active_sc] / d_b[active_sc]) * (1.0 - dJs_dJ)

        W_ff = np.where(active_sc, Jc * E0 * (st_all * st_all) / (1.0 + ct_all), 0.0)
        Phi = tau * d_b * (
            0.5 * np.where(active_sc, rho_k * Js * Js, 0.0) + 0.5 * rho_n * Jn * Jn + W_ff
        )
        return Phi, E_scr, dE_dK

    def _invert_dc_constitutive(
        self,
        K_mag: FloatArray,
        T_arr: FloatArray,
        d_arr: FloatArray,
        Tc_arr: FloatArray | float | None,
        Jc0_arr: FloatArray | float | None,
        rho_n_arr: FloatArray | float | None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Recover true DC electric field E_mag, Js_mag, Jn_mag, and dE/dK from screened |K|."""
        J_tot = K_mag / d_arr
        sig_n = self._constitutive.normal_conductivity(T_arr, rho_n=rho_n_arr)
        rho_n = 1.0 / sig_n
        Jc = self._constitutive.critical_current_density(T_arr, Tc=Tc_arr, Jc0=Jc0_arr)

        if isinstance(self._constitutive, LinearBolometricModel):
            E = rho_n * J_tot
            return E, np.zeros_like(E), J_tot.copy(), rho_n / d_arr

        assert isinstance(self._constitutive, SmoothTwoFluidModel)
        E0 = self._constitutive.effective_e0()
        E = rho_n * J_tot
        sc = (Jc > 0.0) & (J_tot > 0.0)
        if np.any(sc):
            J_s = J_tot[sc]
            sig_s = sig_n[sc]
            Jc_s = Jc[sc]
            E_sc = np.maximum(
                np.where(J_s > Jc_s, (J_s - Jc_s) / sig_s + E0, E0 * J_s / (sig_s * E0 + Jc_s)),
                0.0,
            )
            for _ in range(25):
                s = np.hypot(E_sc, E0)
                f = sig_s * E_sc + Jc_s * (E_sc / s) - J_s
                if float(np.max(np.abs(f) / np.maximum(J_s, 1e-30))) < 1e-12:
                    break
                df = sig_s + Jc_s * (E0 * E0) / (s ** 3)
                E_sc = np.maximum(0.0, E_sc - f / df)
            E[sc] = E_sc

        s_all = np.hypot(E, E0)
        Js = np.where(Jc > 0.0, Jc * (E / s_all), 0.0)
        Jn = sig_n * E
        dE_dK = 1.0 / (d_arr * (sig_n + Jc * (E0 * E0) / (s_all ** 3)))
        return E, Js, Jn, dE_dK

    def solve(
        self,
        T_gauss: FloatArray,
        bias_value: float,
        T_centers: FloatArray | None = None,
        bias_mode: BiasMode | None = None,
        initial_phi: FloatArray | None = None,
        initial_state: object | None = None,
        x_L: float | None = None,
        y_L: float | None = None,
        T0: float = 0.0,
    ) -> SimulationResult:
        mode: BiasMode = "current_equipotential" if bias_mode is None else bias_mode
        if mode == "voltage":
            raise ValueError(
                "ScreeningSolver requires a current-bias mode ('current_equipotential' or 'current_uniform'); "
                "got 'voltage'."
            )
        if mode not in ("current_equipotential", "current_uniform"):
            raise ValueError(f"Unsupported bias_mode: {mode!r}.")

        bias_f = float(bias_value)
        if not math.isfinite(bias_f):
            raise ValueError(f"bias_value must be finite; got {bias_value!r}.")

        sm = self._smesh
        fem = sm.fem
        cfg = self._config
        n_e = fem.n_active_cells
        n_act = fem.n_active_nodes
        ny, nx = self._geometry.mask.shape

        if T_gauss.shape != (n_e, 4):
            raise ValueError(f"T_gauss must have shape ({n_e}, 4); got {T_gauss.shape}.")

        d_g = fem.elem_thickness[:, None]
        Tc_g = None if fem.elem_Tc is None else fem.elem_Tc[:, None]
        Jc0_g = None if fem.elem_Jc0 is None else fem.elem_Jc0[:, None]
        rho_g = None if fem.elem_rho_n is None else fem.elem_rho_n[:, None]
        lam0_g = None if fem.elem_lambda0 is None else fem.elem_lambda0[:, None]

        if T_centers is None:
            T_c_active = np.mean(T_gauss, axis=1)
        else:
            T_c_active = np.asarray(T_centers[fem.active_cell_iy, fem.active_cell_ix], dtype=np.float64)

        g_fixed = np.zeros(n_act, dtype=np.float64)
        g_fixed[sm.top_bank] = +0.5 * bias_f
        g_fixed[sm.bot_bank] = -0.5 * bias_f
        free = sm.free_stream_mask

        used_warm_start = False
        if bias_f == 0.0:
            g = np.zeros(n_act, dtype=np.float64)
            conv = ConvergenceInfo(
                converged=True,
                iterations=0,
                residual_abs=0.0,
                residual_rel=0.0,
                step_norm=0.0,
                energy=0.0,
                continuation_stages=1,
                used_warm_start=False,
                message="Zero bias trivial solution.",
            )
        else:
            if (
                isinstance(initial_state, np.ndarray)
                and initial_state.shape == (n_act,)
                and np.all(np.isfinite(initial_state))
            ):
                g = np.asarray(initial_state, dtype=np.float64).copy()
                g[~free] = g_fixed[~free]
                used_warm_start = True
            else:
                mat = self._constitutive.material
                area = self._geometry.dx * self._geometry.dy
                d_e = fem.elem_thickness
                Tc_e = fem.elem_Tc if fem.elem_Tc is not None else np.full(n_e, mat.Tc, dtype=np.float64)
                Jc0_e = fem.elem_Jc0 if fem.elem_Jc0 is not None else np.full(n_e, mat.Jc0, dtype=np.float64)
                rho_e = fem.elem_rho_n if fem.elem_rho_n is not None else np.full(n_e, mat.rho_n, dtype=np.float64)
                if fem.elem_lambda0 is not None:
                    lam0_e = fem.elem_lambda0
                else:
                    lam0_scalar = float(mat.lambda0) if mat.lambda0 is not None else math.inf
                    lam0_e = np.full(n_e, lam0_scalar, dtype=np.float64)

                sc_seed = (Jc0_e > 0.0) & np.isfinite(lam0_e) & (lam0_e > 0.0)
                T_min_g = float(np.min(T_gauss))
                T_seed_e = np.minimum(T_min_g, 0.99 * Tc_e)
                t_seed_e = T_seed_e / Tc_e
                lam_safe = np.where(sc_seed, lam0_e, 1.0)
                lam_seed_e = lam_safe / np.sqrt(np.maximum(1.0 - t_seed_e ** 4, 1e-12))
                Lk_seed_e = np.where(
                    sc_seed,
                    (_MU0 * lam_seed_e * lam_seed_e / d_e) * area,
                    (sm.tau_diss * rho_e / d_e) * area,
                )
                L_seed = (
                    (sm.Cx_center.T * Lk_seed_e[None, :]) @ sm.Cx_center
                    + (sm.Cy_center.T * Lk_seed_e[None, :]) @ sm.Cy_center
                    + sm.L_mag
                )
                g = g_fixed.copy()
                if np.any(free):
                    L_seed_ff = L_seed[np.ix_(free, free)]
                    rhs_seed = -L_seed[np.ix_(free, ~free)] @ g_fixed[~free]
                    try:
                        c_seed = la.cho_factor(L_seed_ff, overwrite_a=False, check_finite=False)
                        g[free] = la.cho_solve(c_seed, rhs_seed, check_finite=False)
                    except la.LinAlgError:
                        g[free] = la.solve(L_seed_ff, rhs_seed, assume_a="pos")

            def _eval_obj(g_vec: FloatArray):
                g_e = g_vec[fem.elem_nodes]
                kxg = g_e @ fem.Gy.T
                kyg = -(g_e @ fem.Gx.T)
                km = np.hypot(kxg, kyg)
                Phi, E_scr, dE_dK = self._eval_screening_envelope(
                    km, T_gauss, d_g, Tc_g, Jc0_g, rho_g, lam0_g
                )
                Lg = sm.L_mag @ g_vec
                F = 0.5 * float(g_vec @ Lg) + float(np.sum(fem.gauss_weight * Phi))
                reff = np.where(km > 1e-30, E_scr / np.maximum(km, 1e-30), dE_dK)
                re = fem.gauss_weight * ((reff * kxg) @ fem.Gy - (reff * kyg) @ fem.Gx)
                grad = np.bincount(fem.elem_nodes.ravel(), weights=re.ravel(), minlength=n_act) + Lg
                return F, grad, kxg, kyg, km, reff, dE_dK

            converged = False
            iterations = 0
            step_norm = 0.0
            res_abs = 0.0
            res_rel = 0.0
            F = 0.0
            message = ""

            for it in range(cfg.max_newton_iters):
                F, grad, kxg, kyg, km, reff, dE_dK = _eval_obj(g)
                gf = grad[free]
                res_abs = float(np.linalg.norm(gf, ord=np.inf)) if gf.size else 0.0
                g_scale = max(float(np.linalg.norm(grad, ord=np.inf)), 1e-25)
                res_rel = res_abs / g_scale
                if res_abs <= cfg.rtol * g_scale + cfg.atol:
                    converged = True
                    message = "Converged."
                    break

                with np.errstate(divide="ignore", invalid="ignore"):
                    ux = np.where(km > 1e-30, kxg / np.maximum(km, 1e-30), 1.0)
                    uy = np.where(km > 1e-30, kyg / np.maximum(km, 1e-30), 0.0)
                diff = dE_dK - reff
                Dxx = reff + diff * ux * ux
                Dyy = reff + diff * uy * uy
                Dxy = diff * ux * uy

                Ke_flat = fem.gauss_weight * (Dxx @ sm.S_yy + Dxy @ sm.S_xy_sym + Dyy @ sm.S_xx)
                H_ff = sm.L_mag_ff + np.bincount(
                    sm.h_ff_flat_idx,
                    weights=Ke_flat.ravel()[sm.ke_keep_idx],
                    minlength=sm.n_free * sm.n_free,
                ).reshape(sm.n_free, sm.n_free)

                try:
                    c_fac = la.cho_factor(H_ff, overwrite_a=False, check_finite=False)
                    dg = la.cho_solve(c_fac, -gf, check_finite=False)
                    slope = float(gf @ dg)
                except la.LinAlgError:
                    slope = math.nan
                if not math.isfinite(slope) or slope >= 0.0:
                    diag_h = np.maximum(np.diag(H_ff), 1e-30)
                    H_reg = H_ff.copy()
                    H_reg.flat[:: sm.n_free + 1] += 1e-6 * diag_h
                    try:
                        c_fac = la.cho_factor(H_reg, overwrite_a=True, check_finite=False)
                        dg = la.cho_solve(c_fac, -gf, check_finite=False)
                    except la.LinAlgError:
                        dg = la.solve(H_reg, -gf, assume_a="sym")
                    slope = float(gf @ dg)

                alpha = 1.0
                accepted = False
                for _ in range(cfg.max_line_search_steps):
                    g_try = g.copy()
                    g_try[free] += alpha * dg
                    if np.array_equal(g_try, g):
                        converged = res_rel <= max(cfg.rtol, 1e-4)
                        message = "Converged at float64 ULP floor." if converged else "ULP stall."
                        break
                    F_try, grad_try, *_ = _eval_obj(g_try)
                    if math.isfinite(F_try) and (
                        F_try <= F + cfg.armijo_c1 * alpha * slope
                        or float(np.linalg.norm(grad_try[free], ord=np.inf)) < res_abs
                        or (
                            abs(alpha * slope) <= 1e-12 * max(abs(F), 1e-30)
                            and float(np.linalg.norm(grad_try[free], ord=np.inf)) <= 1.05 * res_abs
                        )
                    ):
                        g = g_try
                        F = F_try
                        accepted = True
                        break
                    alpha *= 0.5

                if not accepted:
                    if not converged and res_rel <= 5.0e-5 and abs(slope) <= 1e-11 * max(abs(F), 1e-30):
                        converged = True
                        message = "Converged at functional roundoff floor."
                    if converged:
                        break
                    message = "Line search failed to decrease screening functional."
                    break

                step_norm = float(np.linalg.norm(alpha * dg, ord=np.inf))
                iterations = it + 1
                g_inf = max(float(np.linalg.norm(g, ord=np.inf)), 1e-30)
                if (
                    res_rel <= 5.0e-5
                    and step_norm <= 1.0e-8 * g_inf
                    and abs(alpha * slope) <= 1.0e-11 * max(abs(F), 1.0e-30)
                ):
                    converged = True
                    message = "Converged at functional roundoff floor."
                    break
            else:
                F, grad, *_ = _eval_obj(g)
                gf = grad[free]
                res_abs = float(np.linalg.norm(gf, ord=np.inf)) if gf.size else 0.0
                g_scale = max(float(np.linalg.norm(grad, ord=np.inf)), 1e-25)
                res_rel = res_abs / g_scale
                converged = res_abs <= cfg.rtol * g_scale + cfg.atol
                message = "Converged." if converged else f"Did not converge within {cfg.max_newton_iters} iterations."

            conv = ConvergenceInfo(
                converged=converged,
                iterations=iterations,
                residual_abs=res_abs,
                residual_rel=res_rel,
                step_norm=step_norm,
                energy=F,
                continuation_stages=1,
                used_warm_start=used_warm_start,
                message=message,
            )

        # Reconstruct cell-center fields and project true DC E onto potential phi
        Kx_c = sm.Cy_center @ g
        Ky_c = sm.Cx_center @ g
        K_c = np.hypot(Kx_c, Ky_c)

        d_c = fem.elem_thickness
        E_c, Js_c_mag, Jn_c_mag, dE_c = self._invert_dc_constitutive(
            K_c, T_c_active, d_c, fem.elem_Tc, fem.elem_Jc0, fem.elem_rho_n
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            ux_c = np.where(K_c > 1e-30, Kx_c / np.maximum(K_c, 1e-30), 0.0)
            uy_c = np.where(K_c > 1e-30, Ky_c / np.maximum(K_c, 1e-30), 0.0)

        Ex_c = E_c * ux_c
        Ey_c = E_c * uy_c
        Jx_c = Kx_c / d_c
        Jy_c = Ky_c / d_c
        Jsx_c = Js_c_mag * ux_c
        Jsy_c = Js_c_mag * uy_c
        Jnx_c = Jn_c_mag * ux_c
        Jny_c = Jn_c_mag * uy_c

        if bias_f == 0.0:
            phi_act = np.zeros(n_act, dtype=np.float64)
        else:
            g_e = g[fem.elem_nodes]
            kxg = g_e @ fem.Gy.T
            kyg = -(g_e @ fem.Gx.T)
            kmg = np.hypot(kxg, kyg)
            Eg, _, _, _ = self._invert_dc_constitutive(
                kmg, T_gauss, d_g, Tc_g, Jc0_g, rho_g
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                uxg = np.where(kmg > 1e-30, kxg / np.maximum(kmg, 1e-30), 0.0)
                uyg = np.where(kmg > 1e-30, kyg / np.maximum(kmg, 1e-30), 0.0)
            Exg = Eg * uxg
            Eyg = Eg * uyg
            rhs_e = -fem.gauss_weight * (Exg @ fem.Gx + Eyg @ fem.Gy)
            rhs_phi = np.bincount(fem.elem_nodes.ravel(), weights=rhs_e.ravel(), minlength=n_act)
            mapping = sm.phi_mappings[mode]
            if mapping.n_dof > 0:
                rhs_red = mapping.PT @ rhs_phi
                u_phi = self._get_phi_lu(mode).solve(rhs_red)
                phi_act = mapping.P @ u_phi
            else:
                phi_act = np.zeros(n_act, dtype=np.float64)

        phi_grid = np.full((ny + 1, nx + 1), np.nan, dtype=np.float64)
        phi_grid[fem.active_node_iy, fem.active_node_ix] = phi_act

        def _scatter_cell(vals: FloatArray) -> FloatArray:
            arr = np.full((ny, nx), np.nan, dtype=np.float64)
            arr[fem.active_cell_iy, fem.active_cell_ix] = vals
            return arr

        T_grid = _scatter_cell(T_c_active)
        Ex_grid = _scatter_cell(Ex_c)
        Ey_grid = _scatter_cell(Ey_c)
        E_mag_grid = _scatter_cell(E_c)
        Jx_grid = _scatter_cell(Jx_c)
        Jy_grid = _scatter_cell(Jy_c)
        J_mag_grid = _scatter_cell(np.hypot(Jx_c, Jy_c))
        Jsx_grid = _scatter_cell(Jsx_c)
        Jsy_grid = _scatter_cell(Jsy_c)
        Js_mag_grid = _scatter_cell(Js_c_mag)
        Jnx_grid = _scatter_cell(Jnx_c)
        Jny_grid = _scatter_cell(Jny_c)
        Jn_mag_grid = _scatter_cell(Jn_c_mag)
        dissipation_grid = _scatter_cell(Jx_c * Ex_c + Jy_c * Ey_c)

        V_source = float(np.dot(fem.source_flux_weights, phi_act))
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
            I_total=bias_f,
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
                "screening": True,
                "stream_function": g,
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
        T_gauss = self.evaluate_temperature_at_gauss(thermal, x_L, y_L, T0)
        T_centers = np.full(self._geometry.mask.shape, np.nan, dtype=np.float64)
        fem = self._smesh.fem
        T_centers[fem.active_cell_iy, fem.active_cell_ix] = thermal(
            self._xc_active, self._yc_active, x_L, y_L, T0
        )
        return self.solve(
            T_gauss=T_gauss,
            bias_value=bias_value,
            T_centers=T_centers,
            bias_mode=bias_mode,
            initial_phi=initial_phi,
            initial_state=initial_state,
            x_L=float(x_L),
            y_L=float(y_L),
            T0=float(T0),
        )

    def probe_potential(self, phi_grid: FloatArray, probe: ProbeSpec) -> float:
        return eval_q1_probe(self._geometry, phi_grid, probe)
