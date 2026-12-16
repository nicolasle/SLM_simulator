from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .types import BoolArray, FloatArray, ProbeSpec, TapSide

_VALID_TAP_SIDES = ("top", "bottom", "both")
_VALID_PROBE_KINDS = ("point", "segment")
_VALID_DEFECT_SHAPES = ("circular", "square")

JC_SCALING_CODES: dict[str, int] = {"gl": 0, "bardeen": 1, "linear": 2}


def _active_nodes_from_mask(mask: BoolArray) -> BoolArray:
    """Return boolean array of shape (ny + 1, nx + 1) marking nodes touching >= 1 active cell."""
    ny, nx = mask.shape
    active = np.zeros((ny + 1, nx + 1), dtype=bool)
    active[:-1, :-1] |= mask
    active[:-1, 1:] |= mask
    active[1:, :-1] |= mask
    active[1:, 1:] |= mask
    return active


def _validate_grid_1d(arr: FloatArray, name: str) -> FloatArray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.size < 2:
        raise ValueError(f"{name} must be a 1D array with at least 2 entries; got shape {out.shape}.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values.")
    diffs = np.diff(out)
    if np.any(diffs <= 0.0):
        raise ValueError(f"{name} must be strictly monotonically increasing.")
    mean_d = float(np.mean(diffs))
    if not np.allclose(diffs, mean_d, rtol=1e-6, atol=0.0):
        raise ValueError(
            f"{name} must have uniform spacing (max deviation {np.max(np.abs(diffs - mean_d)):.3e} "
            f"vs mean {mean_d:.3e})."
        )
    out.setflags(write=False)
    return out


def _validate_property_map(
    arr: FloatArray | None,
    mask: BoolArray,
    name: str,
    *,
    strictly_positive: bool = True,
) -> FloatArray | None:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.shape != mask.shape:
        raise ValueError(
            f"{name} must have shape {mask.shape} matching mask; got {out.shape}."
        )
    active_vals = out[mask]
    if not np.all(np.isfinite(active_vals)):
        raise ValueError(f"{name} contains NaN or Inf values inside active mask.")
    if strictly_positive:
        if np.any(active_vals <= 0.0):
            raise ValueError(
                f"{name} must be strictly > 0 inside active mask; "
                f"found min={float(np.min(active_vals))}."
            )
    else:
        if np.any(active_vals < 0.0):
            raise ValueError(
                f"{name} must be >= 0 inside active mask; "
                f"found min={float(np.min(active_vals))}."
            )
    out[~mask] = np.nan
    out.setflags(write=False)
    return out


def encode_jc_scaling_map(
    arr: NDArray[np.int8] | NDArray[np.str_] | NDArray[np.object_],
    mask: BoolArray | None = None,
) -> NDArray[np.int8]:
    """Encode a 2D array of jc_scaling names ('gl', 'bardeen', 'linear') or int codes (0, 1, 2) to int8."""
    raw = np.asarray(arr)
    if raw.ndim != 2:
        raise ValueError(f"jc_scaling_map must be 2D; got shape {raw.shape}.")
    eval_mask = np.ones(raw.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if eval_mask.shape != raw.shape:
        raise ValueError(
            f"jc_scaling_map must have shape {eval_mask.shape} matching mask; got {raw.shape}."
        )

    out = np.full(raw.shape, -1, dtype=np.int8)
    active = raw[eval_mask]
    if raw.dtype.kind in ("i", "u"):
        if not np.all((active == 0) | (active == 1) | (active == 2)):
            raise ValueError(
                "Integer jc_scaling_map values inside mask must be in {0 ('gl'), 1 ('bardeen'), 2 ('linear')}."
            )
        out[eval_mask] = active.astype(np.int8)
    elif raw.dtype.kind in ("U", "S"):
        s_arr = np.char.lower(np.char.strip(active.astype(str)))
        codes = np.full(active.size, -1, dtype=np.int8)
        codes[s_arr == "gl"] = 0
        codes[s_arr == "bardeen"] = 1
        codes[s_arr == "linear"] = 2
        if np.any(codes < 0):
            raise ValueError(
                "String jc_scaling_map values inside mask must be in {'gl', 'bardeen', 'linear'}."
            )
        out[eval_mask] = codes
    elif raw.dtype.kind == "O":
        codes = np.empty(active.size, dtype=np.int8)
        for idx, item in enumerate(active.tolist()):
            if isinstance(item, str):
                key = item.strip().lower()
                if key not in JC_SCALING_CODES:
                    raise ValueError(
                        f"Invalid jc_scaling_map string {item!r}; expected one of {tuple(JC_SCALING_CODES)}."
                    )
                codes[idx] = JC_SCALING_CODES[key]
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool) and item in (0, 1, 2):
                codes[idx] = int(item)
            else:
                raise ValueError(
                    f"Invalid jc_scaling_map entry {item!r}; expected 'gl'/'bardeen'/'linear' or 0/1/2."
                )
        out[eval_mask] = codes
    else:
        raise ValueError(
            f"jc_scaling_map must have integer or string dtype; got {raw.dtype}."
        )
    out.setflags(write=False)
    return out


def _validate_jc_scaling_map(
    arr: NDArray[np.int8] | NDArray[np.str_] | None,
    mask: BoolArray,
) -> NDArray[np.int8] | None:
    if arr is None:
        return None
    return encode_jc_scaling_map(arr, mask=mask)


def _validate_material_id_map(
    arr: NDArray[np.intp] | None,
    mask: BoolArray,
) -> NDArray[np.intp] | None:
    if arr is None:
        return None
    raw = np.asarray(arr)
    if raw.shape != mask.shape:
        raise ValueError(
            f"material_id_map must have shape {mask.shape} matching mask; got {raw.shape}."
        )
    if raw.dtype.kind not in ("i", "u"):
        raise ValueError(f"material_id_map must have integer dtype; got {raw.dtype}.")
    active = raw[mask]
    if np.any(active < 0):
        raise ValueError(
            f"material_id_map must be >= 0 inside active mask; found min={int(np.min(active))}."
        )
    out = np.full(mask.shape, -1, dtype=np.intp)
    out[mask] = active.astype(np.intp)
    out.setflags(write=False)
    return out


def _validate_lambda0_map(
    arr: FloatArray | None,
    mask: BoolArray,
    jc0_map: FloatArray | None,
) -> FloatArray | None:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.shape != mask.shape:
        raise ValueError(
            f"lambda0_map must have shape {mask.shape} matching mask; got {out.shape}."
        )
    active_vals = out[mask]
    if np.any(np.isnan(active_vals)):
        raise ValueError("lambda0_map contains NaN values inside active mask.")
    if np.any(active_vals <= 0.0):
        raise ValueError(
            f"lambda0_map must be strictly > 0 inside active mask; found min={float(np.min(active_vals))}."
        )
    if np.any(np.isinf(active_vals)):
        if jc0_map is None:
            raise ValueError(
                "lambda0_map contains Inf inside active mask without Jc0_map == 0.0."
            )
        jc0_active = jc0_map[mask]
        if np.any(np.isinf(active_vals) & (jc0_active > 0.0)):
            raise ValueError(
                "lambda0_map must be finite and > 0 for all superconducting cells (Jc0_map > 0)."
            )
    out[~mask] = np.nan
    out.setflags(write=False)
    return out


def _check_mask_connected(mask: BoolArray) -> None:
    """Verify that all active cells in mask form a single 4-connected component."""
    active_iy, active_ix = np.nonzero(mask)
    n_active = active_iy.size
    if n_active == 0:
        raise ValueError("SampleGeometry.mask must contain at least one active cell.")
    if n_active == 1:
        return

    ny, nx = mask.shape
    cell_id = np.full((ny, nx), -1, dtype=np.intp)
    cell_id[active_iy, active_ix] = np.arange(n_active, dtype=np.intp)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []

    # Horizontal edge-sharing pairs
    h_mask = mask[:, :-1] & mask[:, 1:]
    if np.any(h_mask):
        u = cell_id[:, :-1][h_mask]
        v = cell_id[:, 1:][h_mask]
        rows.extend([u, v])
        cols.extend([v, u])

    # Vertical edge-sharing pairs
    v_mask = mask[:-1, :] & mask[1:, :]
    if np.any(v_mask):
        u = cell_id[:-1, :][v_mask]
        v = cell_id[1:, :][v_mask]
        rows.extend([u, v])
        cols.extend([v, u])

    if not rows:
        raise ValueError(
            f"SampleGeometry.mask has {n_active} active cells with no edge-sharing neighbors "
            "(disconnected domain)."
        )

    r_arr = np.concatenate(rows)
    c_arr = np.concatenate(cols)
    adj = coo_matrix(
        (np.ones(r_arr.size, dtype=np.int8), (r_arr, c_arr)),
        shape=(n_active, n_active),
    ).tocsr()
    n_components, _ = connected_components(adj, directed=False)
    if n_components != 1:
        raise ValueError(
            f"SampleGeometry.mask must be topologically connected (1 component); "
            f"found {n_components} disconnected components."
        )


def _segment_grid_samples(
    x_nodes: FloatArray,
    y_nodes: FloatArray,
    mask: BoolArray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tol: float = 1e-12,
) -> tuple[bool, float]:
    """Check whether segment (x1, y1)->(x2, y2) lies inside active cells over its full length.

    Splits the segment at all grid-line crossings so every sub-interval lies inside a single
    grid cell (or along a shared cell boundary) and checks that each sub-interval midpoint
    is contained in an active cell.
    """
    dx_seg = x2 - x1
    dy_seg = y2 - y1
    seg_len = math.hypot(dx_seg, dy_seg)
    if seg_len <= 0.0:
        return False, 0.0

    t_breaks = [0.0, 1.0]
    if abs(dx_seg) > 0.0:
        tx = (x_nodes - x1) / dx_seg
        tx = tx[(tx > 0.0) & (tx < 1.0)]
        t_breaks.extend(tx.tolist())
    if abs(dy_seg) > 0.0:
        ty = (y_nodes - y1) / dy_seg
        ty = ty[(ty > 0.0) & (ty < 1.0)]
        t_breaks.extend(ty.tolist())

    t_arr = np.sort(np.asarray(t_breaks, dtype=np.float64))
    # Deduplicate nearly identical parameter values
    keep = np.ones(t_arr.size, dtype=bool)
    keep[1:] = np.diff(t_arr) > 1e-13
    t_arr = t_arr[keep]
    if t_arr[-1] < 1.0:
        t_arr = np.append(t_arr, 1.0)

    active_iy, active_ix = np.nonzero(mask)
    x_min_c = x_nodes[active_ix] - tol
    x_max_c = x_nodes[active_ix + 1] + tol
    y_min_c = y_nodes[active_iy] - tol
    y_max_c = y_nodes[active_iy + 1] + tol

    active_frac = 0.0
    for k in range(t_arr.size - 1):
        t_mid = 0.5 * (t_arr[k] + t_arr[k + 1])
        xm = x1 + t_mid * dx_seg
        ym = y1 + t_mid * dy_seg
        in_cell = (xm >= x_min_c) & (xm <= x_max_c) & (ym >= y_min_c) & (ym <= y_max_c)
        if np.any(in_cell):
            active_frac += float(t_arr[k + 1] - t_arr[k])

    return active_frac >= 1.0 - 1e-9, active_frac * seg_len


@dataclass(frozen=True)
class SampleGeometry:
    """2D Cartesian masked thin-film geometry with terminals, voltage probes, and optional property maps.

    Grid convention:
        - Cell arrays (mask and optional *_map fields) have shape (ny, nx), axis 0 = y, axis 1 = x.
        - Node arrays (source_nodes, drain_nodes) have shape (ny + 1, nx + 1).

    Property map conventions:
        - Optional spatial property maps use ``np.nan`` outside ``mask``.
        - ``lambda0_map`` values inside ``mask`` must be finite and strictly > 0, except for
          normal-metal cells where ``Jc0_map == 0.0`` (if ``Jc0_map`` is provided), which may
          use ``np.inf`` or a finite positive placeholder.
        - ``jc_scaling_map`` accepts either strings (``'gl'``, ``'bardeen'``, ``'linear'``) or
          integer codes (``0``, ``1``, ``2``) inside ``mask``, stored canonically as ``int8`` with
          ``-1`` outside ``mask``.
        - ``material_id_map`` stores non-negative integer material IDs inside ``mask`` and
          ``-1`` outside ``mask``.
    """

    x_nodes: FloatArray
    y_nodes: FloatArray
    mask: BoolArray
    source_nodes: BoolArray
    drain_nodes: BoolArray
    probe_pos: ProbeSpec
    probe_neg: ProbeSpec
    aux_probes: dict[str, ProbeSpec] = field(default_factory=dict)
    Tc_map: FloatArray | None = None
    Jc0_map: FloatArray | None = None
    rho_n_map: FloatArray | None = None
    thickness_map: FloatArray | None = None
    lambda0_map: FloatArray | None = None
    e0_map: FloatArray | None = None
    jc_scaling_map: NDArray[np.int8] | NDArray[np.str_] | None = None
    jc_exponent_map: FloatArray | None = None
    material_id_map: NDArray[np.intp] | None = None

    def __post_init__(self) -> None:
        """Validate grid monotonicity, shapes, disjoint terminals, connectivity, probe containment, and maps."""
        x_nodes = _validate_grid_1d(self.x_nodes, "SampleGeometry.x_nodes")
        y_nodes = _validate_grid_1d(self.y_nodes, "SampleGeometry.y_nodes")
        nx = x_nodes.size - 1
        ny = y_nodes.size - 1

        mask = np.asarray(self.mask)
        if mask.dtype != np.bool_:
            mask = mask.astype(bool)
        else:
            mask = mask.copy()
        if mask.shape != (ny, nx):
            raise ValueError(
                f"SampleGeometry.mask must have shape ({ny}, {nx}); got {mask.shape}."
            )
        mask.setflags(write=False)

        _check_mask_connected(mask)
        active_nodes = _active_nodes_from_mask(mask)

        source_nodes = np.asarray(self.source_nodes, dtype=bool).copy()
        drain_nodes = np.asarray(self.drain_nodes, dtype=bool).copy()
        node_shape = (ny + 1, nx + 1)
        if source_nodes.shape != node_shape:
            raise ValueError(
                f"SampleGeometry.source_nodes must have shape {node_shape}; got {source_nodes.shape}."
            )
        if drain_nodes.shape != node_shape:
            raise ValueError(
                f"SampleGeometry.drain_nodes must have shape {node_shape}; got {drain_nodes.shape}."
            )
        if not np.any(source_nodes):
            raise ValueError("SampleGeometry.source_nodes must contain at least one node.")
        if not np.any(drain_nodes):
            raise ValueError("SampleGeometry.drain_nodes must contain at least one node.")
        if np.any(source_nodes & ~active_nodes):
            raise ValueError("SampleGeometry.source_nodes contains inactive nodes outside mask.")
        if np.any(drain_nodes & ~active_nodes):
            raise ValueError("SampleGeometry.drain_nodes contains inactive nodes outside mask.")
        if np.any(source_nodes & drain_nodes):
            raise ValueError("SampleGeometry.source_nodes and drain_nodes must be disjoint.")

        source_nodes.setflags(write=False)
        drain_nodes.setflags(write=False)

        object.__setattr__(self, "x_nodes", x_nodes)
        object.__setattr__(self, "y_nodes", y_nodes)
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "source_nodes", source_nodes)
        object.__setattr__(self, "drain_nodes", drain_nodes)

        aux_copy = dict(self.aux_probes)
        object.__setattr__(self, "aux_probes", aux_copy)

        self._validate_probe(self.probe_pos, "probe_pos")
        self._validate_probe(self.probe_neg, "probe_neg")
        for key, probe in aux_copy.items():
            self._validate_probe(probe, f"aux_probes[{key!r}]")

        Tc_map = _validate_property_map(self.Tc_map, mask, "Tc_map", strictly_positive=True)
        Jc0_map = _validate_property_map(self.Jc0_map, mask, "Jc0_map", strictly_positive=False)
        rho_n_map = _validate_property_map(
            self.rho_n_map, mask, "rho_n_map", strictly_positive=True
        )
        thickness_map = _validate_property_map(
            self.thickness_map, mask, "thickness_map", strictly_positive=True
        )
        lambda0_map = _validate_lambda0_map(self.lambda0_map, mask, Jc0_map)
        e0_map = _validate_property_map(self.e0_map, mask, "e0_map", strictly_positive=True)
        jc_scaling_map = _validate_jc_scaling_map(self.jc_scaling_map, mask)
        jc_exponent_map = _validate_property_map(
            self.jc_exponent_map, mask, "jc_exponent_map", strictly_positive=True
        )
        material_id_map = _validate_material_id_map(self.material_id_map, mask)
        object.__setattr__(self, "Tc_map", Tc_map)
        object.__setattr__(self, "Jc0_map", Jc0_map)
        object.__setattr__(self, "rho_n_map", rho_n_map)
        object.__setattr__(self, "thickness_map", thickness_map)
        object.__setattr__(self, "lambda0_map", lambda0_map)
        object.__setattr__(self, "e0_map", e0_map)
        object.__setattr__(self, "jc_scaling_map", jc_scaling_map)
        object.__setattr__(self, "jc_exponent_map", jc_exponent_map)
        object.__setattr__(self, "material_id_map", material_id_map)

    def _validate_probe(self, probe: ProbeSpec, label: str) -> None:
        if not isinstance(probe, ProbeSpec):
            raise ValueError(f"{label} must be a ProbeSpec; got {type(probe).__name__}.")
        if probe.kind == "point":
            assert probe.x is not None and probe.y is not None
            if not self.contains_point(probe.x, probe.y, tol=1e-12):
                raise ValueError(
                    f"Point probe {label} ({probe.name!r}) at ({probe.x}, {probe.y}) "
                    "lies outside the active sample domain."
                )
        else:
            assert (
                probe.x1 is not None
                and probe.y1 is not None
                and probe.x2 is not None
                and probe.y2 is not None
            )
            p1_ok = self.contains_point(probe.x1, probe.y1, tol=1e-12)
            p2_ok = self.contains_point(probe.x2, probe.y2, tol=1e-12)
            full_ok, active_len = _segment_grid_samples(
                self.x_nodes,
                self.y_nodes,
                self.mask,
                probe.x1,
                probe.y1,
                probe.x2,
                probe.y2,
                tol=1e-12,
            )
            if not (p1_ok and p2_ok and full_ok and active_len > 0.0):
                raise ValueError(
                    f"Segment probe {label} ({probe.name!r}) from "
                    f"({probe.x1}, {probe.y1}) to ({probe.x2}, {probe.y2}) "
                    "is not fully contained in the active sample domain."
                )

    @property
    def nx(self) -> int:
        """Number of grid columns along x."""
        return int(self.x_nodes.size - 1)

    @property
    def ny(self) -> int:
        """Number of grid rows along y."""
        return int(self.y_nodes.size - 1)

    @property
    def dx(self) -> float:
        """Uniform x cell width [m]."""
        return float((self.x_nodes[-1] - self.x_nodes[0]) / self.nx)

    @property
    def dy(self) -> float:
        """Uniform y cell height [m]."""
        return float((self.y_nodes[-1] - self.y_nodes[0]) / self.ny)

    @property
    def x_centers(self) -> FloatArray:
        """1D array of cell-center x coordinates, shape (nx,)."""
        return 0.5 * (self.x_nodes[:-1] + self.x_nodes[1:])

    @property
    def y_centers(self) -> FloatArray:
        """1D array of cell-center y coordinates, shape (ny,)."""
        return 0.5 * (self.y_nodes[:-1] + self.y_nodes[1:])

    @property
    def active_cell_count(self) -> int:
        """Total number of active cells (mask == True)."""
        return int(np.count_nonzero(self.mask))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) of full grid bounding box [m]."""
        return (
            float(self.x_nodes[0]),
            float(self.x_nodes[-1]),
            float(self.y_nodes[0]),
            float(self.y_nodes[-1]),
        )

    @classmethod
    def four_wire_bridge(
        cls,
        L: float = 12.0e-6,
        W: float = 4.0e-6,
        L_v: float = 8.0e-6,
        tap_width: float = 1.0e-6,
        tap_length: float = 3.0e-6,
        tap_side: TapSide = "top",
        dx: float = 0.25e-6,
        dy: float = 0.25e-6,
        probe_kind: str = "segment",
    ) -> SampleGeometry:
        """Construct a centered 4-wire superconducting bridge with transversal voltage lines.

        Bridge spans x in [-L/2, +L/2], y in [-W/2, +W/2].
        Source I+ is at x = -L/2; Drain I- is at x = +L/2.
        Voltage taps of width tap_width and length tap_length sit centered at x = -L_v/2 (V+)
        and x = +L_v/2 (V-). Probes sit at the outer tips of the taps (point at tip center or
        segment across the full outer tip edge).
        Raises ValueError if tap_width + L_v >= L, L_v <= tap_width, or grid resolves taps < 2 cells.
        """
        L = float(L)
        W = float(W)
        L_v = float(L_v)
        tap_width = float(tap_width)
        tap_length = float(tap_length)
        dx = float(dx)
        dy = float(dy)

        if L <= 0.0 or W <= 0.0 or L_v <= 0.0 or tap_width <= 0.0 or tap_length <= 0.0:
            raise ValueError(
                "All geometric dimensions (L, W, L_v, tap_width, tap_length) must be > 0."
            )
        if dx <= 0.0 or dy <= 0.0:
            raise ValueError(f"Grid spacings dx, dy must be > 0; got ({dx}, {dy}).")
        if tap_side not in _VALID_TAP_SIDES:
            raise ValueError(
                f"tap_side must be one of {_VALID_TAP_SIDES}; got {tap_side!r}."
            )
        if probe_kind not in _VALID_PROBE_KINDS:
            raise ValueError(
                f"probe_kind must be one of {_VALID_PROBE_KINDS}; got {probe_kind!r}."
            )
        if tap_width + L_v >= L:
            raise ValueError(
                f"Voltage taps must fit strictly inside bridge length L: "
                f"tap_width + L_v = {tap_width + L_v:.3e} >= L = {L:.3e}."
            )
        if L_v <= tap_width:
            raise ValueError(
                f"Voltage taps must not overlap: L_v = {L_v:.3e} <= tap_width = {tap_width:.3e}."
            )

        nx = max(6, round(L / dx))
        dx_actual = L / nx
        ny_bridge = max(2, round(W / dy))
        dy_actual = W / ny_bridge

        if tap_width < 1.5 * dx_actual:
            raise ValueError(
                f"Tap width {tap_width:.3e} m is too narrow for dx_actual={dx_actual:.3e} m "
                "(requires at least 2 cells, tap_width >= 1.5 * dx_actual)."
            )
        if tap_length < 1.5 * dy_actual:
            raise ValueError(
                f"Tap length {tap_length:.3e} m is too short for dy_actual={dy_actual:.3e} m "
                "(requires at least 2 cells, tap_length >= 1.5 * dy_actual)."
            )

        ny_tap = max(2, round(tap_length / dy_actual))
        ny_bottom = ny_tap if tap_side in ("bottom", "both") else 0
        ny_top = ny_tap if tap_side in ("top", "both") else 0
        ny = ny_bottom + ny_bridge + ny_top

        x_nodes = np.linspace(-0.5 * L, 0.5 * L, nx + 1, dtype=np.float64)
        y_min = -0.5 * W - ny_bottom * dy_actual
        y_max = 0.5 * W + ny_top * dy_actual
        y_nodes = np.linspace(y_min, y_max, ny + 1, dtype=np.float64)

        mask = np.zeros((ny, nx), dtype=bool)
        iy_b0 = ny_bottom
        iy_b1 = ny_bottom + ny_bridge
        mask[iy_b0:iy_b1, :] = True

        xc = 0.5 * (x_nodes[:-1] + x_nodes[1:])
        tol_x = 1e-12 * dx_actual
        tap_pos_cols = np.abs(xc - (-0.5 * L_v)) <= 0.5 * tap_width + tol_x
        tap_neg_cols = np.abs(xc - (+0.5 * L_v)) <= 0.5 * tap_width + tol_x

        ix_pos = np.flatnonzero(tap_pos_cols)
        ix_neg = np.flatnonzero(tap_neg_cols)
        if ix_pos.size < 2 or ix_neg.size < 2:
            raise ValueError(
                f"Grid resolution dx={dx_actual:.3e} m resolves taps with fewer than 2 cells "
                f"(got {ix_pos.size} and {ix_neg.size})."
            )
        if ix_pos[-1] >= ix_neg[0]:
            raise ValueError("Voltage taps overlap or touch on the discrete grid.")

        if ny_top > 0:
            mask[iy_b1 : iy_b1 + ny_top, ix_pos] = True
            mask[iy_b1 : iy_b1 + ny_top, ix_neg] = True
        if ny_bottom > 0:
            mask[0:ny_bottom, ix_pos] = True
            mask[0:ny_bottom, ix_neg] = True

        source_nodes = np.zeros((ny + 1, nx + 1), dtype=bool)
        drain_nodes = np.zeros((ny + 1, nx + 1), dtype=bool)
        source_nodes[iy_b0 : iy_b1 + 1, 0] = True
        drain_nodes[iy_b0 : iy_b1 + 1, -1] = True

        def _make_tip_probe(name: str, ix_cols: np.ndarray, y_tip: float) -> ProbeSpec:
            x_left = float(x_nodes[ix_cols[0]])
            x_right = float(x_nodes[ix_cols[-1] + 1])
            if probe_kind == "segment":
                return ProbeSpec(
                    name=name,
                    kind="segment",
                    x1=x_left,
                    y1=y_tip,
                    x2=x_right,
                    y2=y_tip,
                )
            return ProbeSpec(
                name=name,
                kind="point",
                x=0.5 * (x_left + x_right),
                y=y_tip,
            )

        y_top_tip = float(y_nodes[-1])
        y_bot_tip = float(y_nodes[0])
        aux_probes: dict[str, ProbeSpec] = {}
        if tap_side == "top":
            probe_pos = _make_tip_probe("V+", ix_pos, y_top_tip)
            probe_neg = _make_tip_probe("V-", ix_neg, y_top_tip)
        elif tap_side == "bottom":
            probe_pos = _make_tip_probe("V+", ix_pos, y_bot_tip)
            probe_neg = _make_tip_probe("V-", ix_neg, y_bot_tip)
        else:
            probe_pos = _make_tip_probe("V+", ix_pos, y_top_tip)
            probe_neg = _make_tip_probe("V-", ix_neg, y_top_tip)
            aux_probes["V_bottom_pos"] = _make_tip_probe("V_bottom_pos", ix_pos, y_bot_tip)
            aux_probes["V_bottom_neg"] = _make_tip_probe("V_bottom_neg", ix_neg, y_bot_tip)

        return cls(
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            mask=mask,
            source_nodes=source_nodes,
            drain_nodes=drain_nodes,
            probe_pos=probe_pos,
            probe_neg=probe_neg,
            aux_probes=aux_probes,
        )

    @classmethod
    def rectangular_bridge(
        cls,
        L: float = 12.0e-6,
        W: float = 4.0e-6,
        L_v: float = 8.0e-6,
        dx: float = 0.25e-6,
        dy: float = 0.25e-6,
    ) -> SampleGeometry:
        """Construct a simple rectangular bridge (no taps) with internal point probes at (±L_v/2, 0)."""
        L = float(L)
        W = float(W)
        L_v = float(L_v)
        dx = float(dx)
        dy = float(dy)

        if L <= 0.0 or W <= 0.0 or L_v <= 0.0:
            raise ValueError(f"L, W, L_v must be > 0; got ({L}, {W}, {L_v}).")
        if L_v > L:
            raise ValueError(f"L_v ({L_v}) must be <= L ({L}).")
        if dx <= 0.0 or dy <= 0.0:
            raise ValueError(f"dx and dy must be > 0; got ({dx}, {dy}).")

        nx = max(6, round(L / dx))
        ny = max(2, round(W / dy))
        x_nodes = np.linspace(-0.5 * L, 0.5 * L, nx + 1, dtype=np.float64)
        y_nodes = np.linspace(-0.5 * W, 0.5 * W, ny + 1, dtype=np.float64)
        mask = np.ones((ny, nx), dtype=bool)
        source_nodes = np.zeros((ny + 1, nx + 1), dtype=bool)
        drain_nodes = np.zeros((ny + 1, nx + 1), dtype=bool)
        source_nodes[:, 0] = True
        drain_nodes[:, -1] = True

        probe_pos = ProbeSpec(name="V+", kind="point", x=-0.5 * L_v, y=0.0)
        probe_neg = ProbeSpec(name="V-", kind="point", x=+0.5 * L_v, y=0.0)
        return cls(
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            mask=mask,
            source_nodes=source_nodes,
            drain_nodes=drain_nodes,
            probe_pos=probe_pos,
            probe_neg=probe_neg,
        )

    @classmethod
    def from_mask(
        cls,
        x_nodes: FloatArray,
        y_nodes: FloatArray,
        mask: BoolArray,
        source_nodes: BoolArray,
        drain_nodes: BoolArray,
        probe_pos: ProbeSpec,
        probe_neg: ProbeSpec,
        aux_probes: dict[str, ProbeSpec] | None = None,
    ) -> SampleGeometry:
        """Construct a custom SampleGeometry from arbitrary user-supplied grid and mask."""
        return cls(
            x_nodes=x_nodes,
            y_nodes=y_nodes,
            mask=mask,
            source_nodes=source_nodes,
            drain_nodes=drain_nodes,
            probe_pos=probe_pos,
            probe_neg=probe_neg,
            aux_probes={} if aux_probes is None else dict(aux_probes),
        )

    def element_centers(self) -> tuple[FloatArray, FloatArray]:
        """Return (xc_active, yc_active) 1D arrays of shape (N_e,) for active cells in row-major order."""
        active_iy, active_ix = np.nonzero(self.mask)
        return self.x_centers[active_ix], self.y_centers[active_iy]

    def contains_point(self, x: float, y: float, tol: float = 1e-12) -> bool:
        """Return True if (x, y) falls inside or on the boundary of at least one active cell."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        if tol < 0.0:
            raise ValueError(f"tol must be >= 0; got {tol}.")
        active_iy, active_ix = np.nonzero(self.mask)
        x_min = self.x_nodes[active_ix] - tol
        x_max = self.x_nodes[active_ix + 1] + tol
        y_min = self.y_nodes[active_iy] - tol
        y_max = self.y_nodes[active_iy + 1] + tol
        return bool(np.any((x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)))

    def with_defect(
        self,
        x_center: float,
        y_center: float,
        radius: float,
        Jc0_factor: float = 0.2,
        Tc_factor: float = 1.0,
        base_Jc0: float | None = None,
        base_Tc: float | None = None,
        shape: str = "circular",
    ) -> SampleGeometry:
        """Return a new SampleGeometry with a localized Jc0/Tc suppression defect inside mask.

        Note: If Jc0_map / Tc_map is not yet set on self, base_Jc0 / base_Tc must be provided
        so the returned map stores absolute SI values [A/m^2] and [K].
        """
        if not (math.isfinite(x_center) and math.isfinite(y_center) and math.isfinite(radius)):
            raise ValueError("Defect center and radius must be finite.")
        if radius <= 0.0:
            raise ValueError(f"Defect radius must be > 0; got {radius}.")
        if not (math.isfinite(Jc0_factor) and Jc0_factor >= 0.0):
            raise ValueError(f"Jc0_factor must be finite and >= 0; got {Jc0_factor}.")
        if not (math.isfinite(Tc_factor) and Tc_factor > 0.0):
            raise ValueError(f"Tc_factor must be finite and > 0; got {Tc_factor}.")
        if shape not in _VALID_DEFECT_SHAPES:
            raise ValueError(
                f"Defect shape must be one of {_VALID_DEFECT_SHAPES}; got {shape!r}."
            )

        xc_grid, yc_grid = np.meshgrid(self.x_centers, self.y_centers, indexing="xy")
        if shape == "circular":
            defect_region = ((xc_grid - x_center) ** 2 + (yc_grid - y_center) ** 2) <= radius ** 2
        else:
            defect_region = (np.abs(xc_grid - x_center) <= radius) & (
                np.abs(yc_grid - y_center) <= radius
            )
        defect_region &= self.mask

        new_Jc0_map = self.Jc0_map
        if Jc0_factor != 1.0 or base_Jc0 is not None:
            if self.Jc0_map is not None:
                arr_jc = self.Jc0_map.copy()
            else:
                if base_Jc0 is None:
                    raise ValueError(
                        "base_Jc0 must be provided when self.Jc0_map is None and Jc0_factor != 1.0."
                    )
                if not (math.isfinite(base_Jc0) and base_Jc0 >= 0.0):
                    raise ValueError(f"base_Jc0 must be finite and >= 0; got {base_Jc0}.")
                arr_jc = np.full(self.mask.shape, float(base_Jc0), dtype=np.float64)
            arr_jc[defect_region] *= Jc0_factor
            arr_jc[~self.mask] = np.nan
            new_Jc0_map = arr_jc

        new_Tc_map = self.Tc_map
        if Tc_factor != 1.0 or base_Tc is not None:
            if self.Tc_map is not None:
                arr_tc = self.Tc_map.copy()
            else:
                if base_Tc is None:
                    raise ValueError(
                        "base_Tc must be provided when self.Tc_map is None and Tc_factor != 1.0."
                    )
                if not (math.isfinite(base_Tc) and base_Tc > 0.0):
                    raise ValueError(f"base_Tc must be finite and > 0; got {base_Tc}.")
                arr_tc = np.full(self.mask.shape, float(base_Tc), dtype=np.float64)
            arr_tc[defect_region] *= Tc_factor
            arr_tc[~self.mask] = np.nan
            new_Tc_map = arr_tc

        return replace(self, Jc0_map=new_Jc0_map, Tc_map=new_Tc_map)

    def with_inhomogeneity(
        self,
        Tc_map: FloatArray | None = None,
        Jc0_map: FloatArray | None = None,
        rho_n_map: FloatArray | None = None,
        thickness_map: FloatArray | None = None,
        lambda0_map: FloatArray | None = None,
        e0_map: FloatArray | None = None,
        jc_scaling_map: NDArray[np.int8] | NDArray[np.str_] | None = None,
        jc_exponent_map: FloatArray | None = None,
        material_id_map: NDArray[np.intp] | None = None,
    ) -> SampleGeometry:
        """Return a copy of SampleGeometry with updated 2D spatial property maps."""
        return replace(
            self,
            Tc_map=self.Tc_map if Tc_map is None else Tc_map,
            Jc0_map=self.Jc0_map if Jc0_map is None else Jc0_map,
            rho_n_map=self.rho_n_map if rho_n_map is None else rho_n_map,
            thickness_map=self.thickness_map if thickness_map is None else thickness_map,
            lambda0_map=self.lambda0_map if lambda0_map is None else lambda0_map,
            e0_map=self.e0_map if e0_map is None else e0_map,
            jc_scaling_map=self.jc_scaling_map if jc_scaling_map is None else jc_scaling_map,
            jc_exponent_map=self.jc_exponent_map if jc_exponent_map is None else jc_exponent_map,
            material_id_map=self.material_id_map if material_id_map is None else material_id_map,
        )
