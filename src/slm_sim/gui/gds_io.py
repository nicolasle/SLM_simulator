"""Pure-Python GDSII binary stream parser, polygon utilities, and rasterizer.

Supports standard GDSII stream records (BGNLIB, UNITS, BGNSTR, ENDSTR, BOUNDARY, PATH,
SREF, AREF, LAYER, DATATYPE, XY, STRANS, MAG, ANGLE, COLROW, WIDTH, PATHTYPE,
BGNEXTN, ENDEXTN, ENDLIB, etc.) with optional `gdstk` fast-path if installed.
All flattened polygon coordinates are returned in SI meters [m].
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
from typing import Iterable, Literal

from matplotlib.path import Path as MplPath
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label as nd_label

try:  # Optional fast-path
    import gdstk as _gdstk  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _gdstk = None

RasterMode = Literal["center", "overlap", "area_50"]

# GDSII Record Type constants (high byte = record id, low byte = data type)
_REC_HEADER = 0x0002
_REC_BGNLIB = 0x0102
_REC_LIBNAME = 0x0206
_REC_UNITS = 0x0305
_REC_ENDLIB = 0x0400
_REC_BGNSTR = 0x0502
_REC_STRNAME = 0x0606
_REC_ENDSTR = 0x0700
_REC_BOUNDARY = 0x0800
_REC_PATH = 0x0900
_REC_SREF = 0x0A00
_REC_AREF = 0x0B00
_REC_TEXT = 0x0C00
_REC_LAYER = 0x0D02
_REC_DATATYPE = 0x0E02
_REC_WIDTH = 0x0F03
_REC_XY = 0x1003
_REC_ENDEL = 0x1100
_REC_SNAME = 0x1206
_REC_COLROW = 0x1302
_REC_NODE = 0x1500
_REC_TEXTTYPE = 0x1602
_REC_STRANS = 0x1A01
_REC_MAG = 0x1B05
_REC_ANGLE = 0x1C05
_REC_PATHTYPE = 0x2102
_REC_BOX = 0x2D00
_REC_BGNEXTN = 0x3003
_REC_ENDEXTN = 0x3103


def _gds_real8_to_float(raw: bytes) -> float:
    """Decode an 8-byte GDSII Excess-64 base-16 floating-point number to IEEE float64."""
    if len(raw) != 8:
        raise ValueError(f"Expected 8 bytes for GDSII REAL8; got {len(raw)}.")
    if raw == b"\x00" * 8:
        return 0.0
    sign = -1.0 if (raw[0] & 0x80) else 1.0
    exponent = (raw[0] & 0x7F) - 64
    mantissa = int.from_bytes(raw[1:8], "big")
    if mantissa == 0:
        return 0.0
    # Value = sign * (mantissa / 2^56) * 16^exponent = sign * mantissa * 2^(4*exponent - 56)
    return sign * math.ldexp(float(mantissa), 4 * exponent - 56)


def _float_to_gds_real8(val: float) -> bytes:
    """Encode an IEEE float64 into an 8-byte GDSII Excess-64 base-16 floating-point number."""
    if val == 0.0:
        return b"\x00" * 8
    sign_bit = 0x80 if val < 0.0 else 0x00
    aval = abs(float(val))
    # Find exponent e such that 16^(e-1) <= aval < 16^e, i.e., mantissa in [1/16, 1)
    m, exp2 = math.frexp(aval)  # aval = m * 2^exp2, m in [0.5, 1)
    # exp2 = 4 * exp16 - rem, rem in {0, 1, 2, 3}
    exp16 = math.ceil(exp2 / 4.0)
    shift = exp2 - 4 * exp16  # in {-3, -2, -1, 0}
    mant_f = math.ldexp(m, 56 + shift)
    mant_i = int(round(mant_f))
    if mant_i >= (1 << 56):
        mant_i >>= 4
        exp16 += 1
    exp_byte = (exp16 + 64) & 0x7F
    return bytes([sign_bit | exp_byte]) + mant_i.to_bytes(7, "big")


@dataclass
class GDSBoundary:
    """Closed polygon boundary in raw GDS database units."""

    layer: int
    datatype: int
    points_db: NDArray[np.float64]  # shape (N, 2), closed or unclosed


@dataclass
class GDSPath:
    """Polyline path with width and end-cap type in raw GDS database units."""

    layer: int
    datatype: int
    points_db: NDArray[np.float64]  # shape (N, 2)
    width_db: float = 0.0
    pathtype: int = 0
    bgnextn_db: float = 0.0
    endextn_db: float = 0.0


@dataclass
class GDSSRef:
    """Structure (cell) reference with optional reflection, magnification, rotation, and translation."""

    sname: str
    origin_db: tuple[float, float]
    reflect_x: bool = False
    mag: float = 1.0
    angle_deg: float = 0.0


@dataclass
class GDSARef:
    """2D array of structure references."""

    sname: str
    origin_db: tuple[float, float]
    col_vec_db: tuple[float, float]
    row_vec_db: tuple[float, float]
    cols: int
    rows: int
    reflect_x: bool = False
    mag: float = 1.0
    angle_deg: float = 0.0


@dataclass
class GDSCell:
    """Single GDSII structure (cell)."""

    name: str
    boundaries: list[GDSBoundary] = field(default_factory=list)
    paths: list[GDSPath] = field(default_factory=list)
    srefs: list[GDSSRef] = field(default_factory=list)
    arefs: list[GDSARef] = field(default_factory=list)


@dataclass
class GDSLibrary:
    """Parsed GDSII library containing cell hierarchy and unit scale."""

    name: str
    user_unit_per_db: float
    db_unit_m: float
    cells: dict[str, GDSCell]

    @property
    def top_cells(self) -> list[str]:
        """Return cell names that are not referenced by any other cell."""
        referenced: set[str] = set()
        for cell in self.cells.values():
            for sr in cell.srefs:
                referenced.add(sr.sname)
            for ar in cell.arefs:
                referenced.add(ar.sname)
        tops = [name for name in self.cells if name not in referenced]
        return tops if tops else list(self.cells.keys())

    def layers_in_cell(self, cell_name: str) -> list[tuple[int, int]]:
        """Return sorted list of unique (layer, datatype) pairs reachable from cell_name."""
        visited: set[str] = set()
        found: set[tuple[int, int]] = set()

        def _walk(cname: str) -> None:
            if cname in visited or cname not in self.cells:
                return
            visited.add(cname)
            cell = self.cells[cname]
            for b in cell.boundaries:
                found.add((b.layer, b.datatype))
            for p in cell.paths:
                found.add((p.layer, p.datatype))
            for sr in cell.srefs:
                _walk(sr.sname)
            for ar in cell.arefs:
                _walk(ar.sname)

        _walk(cell_name)
        return sorted(found)


def _decode_ascii(payload: bytes) -> str:
    return payload.rstrip(b"\x00").decode("ascii", errors="replace").strip()


def _parse_gds_pure_python(data: bytes) -> GDSLibrary:
    pos = 0
    n_bytes = len(data)
    lib_name = "LIB"
    user_unit_per_db = 1e-3
    db_unit_m = 1e-9
    cells: dict[str, GDSCell] = {}

    cur_cell: GDSCell | None = None
    elem_kind: str | None = None
    cur_layer = 0
    cur_datatype = 0
    cur_width = 0.0
    cur_pathtype = 0
    cur_bgnextn = 0.0
    cur_endextn = 0.0
    cur_xy: NDArray[np.float64] | None = None
    cur_sname = ""
    cur_cols = 1
    cur_rows = 1
    cur_reflect = False
    cur_mag = 1.0
    cur_angle = 0.0

    def _reset_elem() -> None:
        nonlocal elem_kind, cur_layer, cur_datatype, cur_width, cur_pathtype
        nonlocal cur_bgnextn, cur_endextn, cur_xy, cur_sname, cur_cols, cur_rows
        nonlocal cur_reflect, cur_mag, cur_angle
        elem_kind = None
        cur_layer = 0
        cur_datatype = 0
        cur_width = 0.0
        cur_pathtype = 0
        cur_bgnextn = 0.0
        cur_endextn = 0.0
        cur_xy = None
        cur_sname = ""
        cur_cols = 1
        cur_rows = 1
        cur_reflect = False
        cur_mag = 1.0
        cur_angle = 0.0

    while pos + 4 <= n_bytes:
        rec_len, rec_type = struct.unpack_from(">HH", data, pos)
        if rec_len < 4 or pos + rec_len > n_bytes:
            raise ValueError(f"Invalid GDSII record length {rec_len} at byte offset {pos}.")
        payload = data[pos + 4 : pos + rec_len]
        pos += rec_len

        if rec_type == _REC_ENDLIB:
            break
        elif rec_type in (_REC_HEADER, _REC_BGNLIB):
            continue
        elif rec_type == _REC_LIBNAME:
            lib_name = _decode_ascii(payload) or "LIB"
        elif rec_type == _REC_UNITS:
            if len(payload) != 16:
                raise ValueError(f"UNITS record must have 16-byte payload; got {len(payload)}.")
            user_unit_per_db = _gds_real8_to_float(payload[0:8])
            db_unit_m = _gds_real8_to_float(payload[8:16])
        elif rec_type == _REC_BGNSTR:
            cur_cell = GDSCell(name="")
        elif rec_type == _REC_STRNAME:
            if cur_cell is not None:
                cur_cell.name = _decode_ascii(payload)
        elif rec_type == _REC_ENDSTR:
            if cur_cell is not None:
                cname = cur_cell.name or f"CELL_{len(cells)}"
                cur_cell.name = cname
                cells[cname] = cur_cell
                cur_cell = None
        elif rec_type == _REC_BOUNDARY:
            _reset_elem()
            elem_kind = "BOUNDARY"
        elif rec_type == _REC_PATH:
            _reset_elem()
            elem_kind = "PATH"
        elif rec_type == _REC_SREF:
            _reset_elem()
            elem_kind = "SREF"
        elif rec_type == _REC_AREF:
            _reset_elem()
            elem_kind = "AREF"
        elif rec_type in (_REC_TEXT, _REC_NODE, _REC_BOX):
            _reset_elem()
            elem_kind = "SKIP"
        elif rec_type == _REC_LAYER:
            cur_layer = struct.unpack_from(">h", payload, 0)[0]
        elif rec_type in (_REC_DATATYPE, _REC_TEXTTYPE):
            cur_datatype = struct.unpack_from(">h", payload, 0)[0]
        elif rec_type == _REC_WIDTH:
            cur_width = float(struct.unpack_from(">i", payload, 0)[0])
        elif rec_type == _REC_PATHTYPE:
            cur_pathtype = struct.unpack_from(">h", payload, 0)[0]
        elif rec_type == _REC_BGNEXTN:
            cur_bgnextn = float(struct.unpack_from(">i", payload, 0)[0])
        elif rec_type == _REC_ENDEXTN:
            cur_endextn = float(struct.unpack_from(">i", payload, 0)[0])
        elif rec_type == _REC_XY:
            n_ints = len(payload) // 4
            if n_ints % 2 != 0:
                raise ValueError("XY record must contain an even number of int32 coordinates.")
            coords = np.frombuffer(payload, dtype=">i4").astype(np.float64).reshape(-1, 2)
            cur_xy = coords.copy()
        elif rec_type == _REC_SNAME:
            cur_sname = _decode_ascii(payload)
        elif rec_type == _REC_COLROW:
            cur_cols, cur_rows = struct.unpack_from(">hh", payload, 0)
        elif rec_type == _REC_STRANS:
            flags = struct.unpack_from(">H", payload, 0)[0]
            cur_reflect = bool(flags & 0x8000)
        elif rec_type == _REC_MAG:
            cur_mag = _gds_real8_to_float(payload[:8])
        elif rec_type == _REC_ANGLE:
            cur_angle = _gds_real8_to_float(payload[:8])
        elif rec_type == _REC_ENDEL:
            if cur_cell is not None and cur_xy is not None:
                if elem_kind == "BOUNDARY":
                    cur_cell.boundaries.append(
                        GDSBoundary(layer=cur_layer, datatype=cur_datatype, points_db=cur_xy)
                    )
                elif elem_kind == "PATH":
                    cur_cell.paths.append(
                        GDSPath(
                            layer=cur_layer,
                            datatype=cur_datatype,
                            points_db=cur_xy,
                            width_db=abs(cur_width),
                            pathtype=cur_pathtype,
                            bgnextn_db=cur_bgnextn,
                            endextn_db=cur_endextn,
                        )
                    )
                elif elem_kind == "SREF":
                    ox, oy = float(cur_xy[0, 0]), float(cur_xy[0, 1])
                    cur_cell.srefs.append(
                        GDSSRef(
                            sname=cur_sname,
                            origin_db=(ox, oy),
                            reflect_x=cur_reflect,
                            mag=cur_mag,
                            angle_deg=cur_angle,
                        )
                    )
                elif elem_kind == "AREF":
                    if cur_xy.shape[0] >= 3 and cur_cols > 0 and cur_rows > 0:
                        ox, oy = float(cur_xy[0, 0]), float(cur_xy[0, 1])
                        cx, cy = float(cur_xy[1, 0]), float(cur_xy[1, 1])
                        rx, ry = float(cur_xy[2, 0]), float(cur_xy[2, 1])
                        cur_cell.arefs.append(
                            GDSARef(
                                sname=cur_sname,
                                origin_db=(ox, oy),
                                col_vec_db=((cx - ox) / cur_cols, (cy - oy) / cur_cols),
                                row_vec_db=((rx - ox) / cur_rows, (ry - oy) / cur_rows),
                                cols=int(cur_cols),
                                rows=int(cur_rows),
                                reflect_x=cur_reflect,
                                mag=cur_mag,
                                angle_deg=cur_angle,
                            )
                        )
            _reset_elem()

    return GDSLibrary(
        name=lib_name,
        user_unit_per_db=user_unit_per_db,
        db_unit_m=db_unit_m,
        cells=cells,
    )


def read_gds(path: str | Path, *, use_gdstk: bool = True) -> GDSLibrary:
    """Read a GDSII `.gds` file into a `GDSLibrary`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"GDSII file not found: {p}")
    if use_gdstk and _gdstk is not None:  # pragma: no cover - optional fast-path
        lib_g = _gdstk.read_gds(str(p))
        db_unit_m = float(lib_g.precision)
        user_unit = float(lib_g.unit)
        cells: dict[str, GDSCell] = {}
        inv_db = 1.0 / db_unit_m
        # Convert units from gdstk (which uses lib_g.unit) into raw db units for uniform interface
        scale = user_unit * inv_db
        for c in lib_g.cells:
            gcell = GDSCell(name=c.name)
            for poly in c.polygons:
                gcell.boundaries.append(
                    GDSBoundary(
                        layer=int(poly.layer),
                        datatype=int(poly.datatype),
                        points_db=np.asarray(poly.points, dtype=np.float64) * scale,
                    )
                )
            for path_el in c.paths:
                for idx, poly in enumerate(path_el.to_polygons()):
                    layer = int(path_el.layers[min(idx, len(path_el.layers) - 1)])
                    dtype = int(path_el.datatypes[min(idx, len(path_el.datatypes) - 1)])
                    gcell.boundaries.append(
                        GDSBoundary(
                            layer=layer,
                            datatype=dtype,
                            points_db=np.asarray(poly.points, dtype=np.float64) * scale,
                        )
                    )
            for ref in c.references:
                ox, oy = float(ref.origin[0]) * scale, float(ref.origin[1]) * scale
                ang = math.degrees(float(ref.rotation or 0.0))
                mag = float(ref.magnification or 1.0)
                if ref.repetition.size > 1 and ref.repetition.columns and ref.repetition.rows:
                    cols = int(ref.repetition.columns)
                    rows = int(ref.repetition.rows)
                    sp_x = float(ref.repetition.spacing[0]) * scale
                    sp_y = float(ref.repetition.spacing[1]) * scale
                    rad = float(ref.rotation or 0.0)
                    ca, sa = math.cos(rad), math.sin(rad)
                    gcell.arefs.append(
                        GDSARef(
                            sname=ref.cell.name,
                            origin_db=(ox, oy),
                            col_vec_db=(sp_x * ca, sp_x * sa),
                            row_vec_db=(-sp_y * sa, sp_y * ca),
                            cols=cols,
                            rows=rows,
                            reflect_x=bool(ref.x_reflection),
                            mag=mag,
                            angle_deg=ang,
                        )
                    )
                else:
                    gcell.srefs.append(
                        GDSSRef(
                            sname=ref.cell.name,
                            origin_db=(ox, oy),
                            reflect_x=bool(ref.x_reflection),
                            mag=mag,
                            angle_deg=ang,
                        )
                    )
            cells[c.name] = gcell
        return GDSLibrary(
            name=lib_g.name or "LIB",
            user_unit_per_db=db_unit_m / user_unit,
            db_unit_m=db_unit_m,
            cells=cells,
        )

    return _parse_gds_pure_python(p.read_bytes())


def _pack_record(rec_type: int, payload: bytes = b"") -> bytes:
    return struct.pack(">HH", 4 + len(payload), rec_type) + payload


def _pack_ascii_record(rec_type: int, text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return _pack_record(rec_type, raw)


def write_gds(
    path: str | Path,
    cells: dict[str, GDSCell],
    *,
    lib_name: str = "SLM_LIB",
    user_unit_per_db: float = 1e-3,
    db_unit_m: float = 1e-9,
) -> Path:
    """Write a pure-Python GDSII binary stream `.gds` file (useful for tests & fixtures)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts: list[bytes] = [
        _pack_record(_REC_HEADER, struct.pack(">h", 600)),
        _pack_record(_REC_BGNLIB, struct.pack(">12h", *([2026, 1, 1, 0, 0, 0] * 2))),
        _pack_ascii_record(_REC_LIBNAME, lib_name),
        _pack_record(_REC_UNITS, _float_to_gds_real8(user_unit_per_db) + _float_to_gds_real8(db_unit_m)),
    ]

    for cname, cell in cells.items():
        parts.append(_pack_record(_REC_BGNSTR, struct.pack(">12h", *([2026, 1, 1, 0, 0, 0] * 2))))
        parts.append(_pack_ascii_record(_REC_STRNAME, cname))
        for b in cell.boundaries:
            pts = np.asarray(b.points_db, dtype=np.float64)
            if pts.shape[0] >= 3 and not np.allclose(pts[0], pts[-1]):
                pts = np.vstack([pts, pts[0:1]])
            pts_i32 = np.rint(pts).astype(">i4")
            parts.extend([
                _pack_record(_REC_BOUNDARY),
                _pack_record(_REC_LAYER, struct.pack(">h", int(b.layer))),
                _pack_record(_REC_DATATYPE, struct.pack(">h", int(b.datatype))),
                _pack_record(_REC_XY, pts_i32.tobytes()),
                _pack_record(_REC_ENDEL),
            ])
        for p in cell.paths:
            pts_i32 = np.rint(np.asarray(p.points_db, dtype=np.float64)).astype(">i4")
            parts.extend([
                _pack_record(_REC_PATH),
                _pack_record(_REC_LAYER, struct.pack(">h", int(p.layer))),
                _pack_record(_REC_DATATYPE, struct.pack(">h", int(p.datatype))),
                _pack_record(_REC_PATHTYPE, struct.pack(">h", int(p.pathtype))),
                _pack_record(_REC_WIDTH, struct.pack(">i", int(round(p.width_db)))),
                _pack_record(_REC_XY, pts_i32.tobytes()),
                _pack_record(_REC_ENDEL),
            ])
        for sr in cell.srefs:
            parts.extend([
                _pack_record(_REC_SREF),
                _pack_ascii_record(_REC_SNAME, sr.sname),
            ])
            if sr.reflect_x or sr.mag != 1.0 or sr.angle_deg != 0.0:
                parts.append(_pack_record(_REC_STRANS, struct.pack(">H", 0x8000 if sr.reflect_x else 0)))
                if sr.mag != 1.0:
                    parts.append(_pack_record(_REC_MAG, _float_to_gds_real8(sr.mag)))
                if sr.angle_deg != 0.0:
                    parts.append(_pack_record(_REC_ANGLE, _float_to_gds_real8(sr.angle_deg)))
            ox, oy = int(round(sr.origin_db[0])), int(round(sr.origin_db[1]))
            parts.append(_pack_record(_REC_XY, struct.pack(">2i", ox, oy)))
            parts.append(_pack_record(_REC_ENDEL))
        for ar in cell.arefs:
            parts.extend([
                _pack_record(_REC_AREF),
                _pack_ascii_record(_REC_SNAME, ar.sname),
            ])
            if ar.reflect_x or ar.mag != 1.0 or ar.angle_deg != 0.0:
                parts.append(_pack_record(_REC_STRANS, struct.pack(">H", 0x8000 if ar.reflect_x else 0)))
                if ar.mag != 1.0:
                    parts.append(_pack_record(_REC_MAG, _float_to_gds_real8(ar.mag)))
                if ar.angle_deg != 0.0:
                    parts.append(_pack_record(_REC_ANGLE, _float_to_gds_real8(ar.angle_deg)))
            parts.append(_pack_record(_REC_COLROW, struct.pack(">2h", ar.cols, ar.rows)))
            ox, oy = ar.origin_db
            cx = ox + ar.cols * ar.col_vec_db[0]
            cy = oy + ar.cols * ar.col_vec_db[1]
            rx = ox + ar.rows * ar.row_vec_db[0]
            ry = oy + ar.rows * ar.row_vec_db[1]
            pts_i32 = np.rint(np.array([[ox, oy], [cx, cy], [rx, ry]])).astype(">i4")
            parts.append(_pack_record(_REC_XY, pts_i32.tobytes()))
            parts.append(_pack_record(_REC_ENDEL))
        parts.append(_pack_record(_REC_ENDSTR))

    parts.append(_pack_record(_REC_ENDLIB))
    out_path.write_bytes(b"".join(parts))
    return out_path


def _clean_polygon(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Strip duplicate closing vertex if present and ensure shape (N, 2)."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] >= 2 and np.allclose(arr[0], arr[-1], rtol=0.0, atol=1e-12):
        arr = arr[:-1]
    return arr


def _expand_path_to_polygon(path_el: GDSPath) -> NDArray[np.float64] | None:
    """Expand a GDSPath polyline with width into a closed 2D polygon in db units."""
    pts = np.asarray(path_el.points_db, dtype=np.float64)
    # Remove consecutive duplicate points
    if pts.shape[0] < 2 or path_el.width_db <= 0.0:
        return None
    keep = np.ones(pts.shape[0], dtype=bool)
    keep[1:] = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) > 1e-9
    pts = pts[keep]
    if pts.shape[0] < 2:
        return None

    hw = 0.5 * float(path_el.width_db)
    # Apply end extensions
    pts = pts.copy()
    if path_el.pathtype == 2:
        bext, eext = hw, hw
    elif path_el.pathtype == 4:
        bext, eext = float(path_el.bgnextn_db), float(path_el.endextn_db)
    else:
        bext, eext = 0.0, 0.0

    if bext != 0.0:
        d0 = pts[1] - pts[0]
        n0 = float(np.hypot(d0[0], d0[1]))
        if n0 > 0.0:
            pts[0] = pts[0] - (bext / n0) * d0
    if eext != 0.0:
        d1 = pts[-1] - pts[-2]
        n1 = float(np.hypot(d1[0], d1[1]))
        if n1 > 0.0:
            pts[-1] = pts[-1] + (eext / n1) * d1

    n_pts = pts.shape[0]
    seg_dirs = np.diff(pts, axis=0)
    seg_lens = np.hypot(seg_dirs[:, 0], seg_dirs[:, 1])
    u = seg_dirs / seg_lens[:, None]
    # Left-hand normal (-uy, ux)
    normals = np.column_stack([-u[:, 1], u[:, 0]])

    left_side: list[NDArray[np.float64]] = []
    right_side: list[NDArray[np.float64]] = []

    if path_el.pathtype == 1:
        # Semicircular start cap (5 segments)
        ang0 = math.atan2(normals[0, 1], normals[0, 0])
        for a in np.linspace(ang0 + math.pi, ang0, 6)[1:-1]:
            left_side.append(pts[0] + hw * np.array([math.cos(a), math.sin(a)]))

    left_side.append(pts[0] + hw * normals[0])
    right_side.append(pts[0] - hw * normals[0])

    for i in range(1, n_pts - 1):
        n_prev = normals[i - 1]
        n_next = normals[i]
        bis = n_prev + n_next
        bis_len = float(np.hypot(bis[0], bis[1]))
        if bis_len < 1e-9:
            left_side.append(pts[i] + hw * n_prev)
            left_side.append(pts[i] + hw * n_next)
            right_side.append(pts[i] - hw * n_prev)
            right_side.append(pts[i] - hw * n_next)
        else:
            bis_u = bis / bis_len
            denom = float(np.dot(bis_u, n_prev))
            miter = hw / denom if abs(denom) > 0.25 else hw
            miter = min(miter, 3.0 * hw)
            left_side.append(pts[i] + miter * bis_u)
            right_side.append(pts[i] - miter * bis_u)

    left_side.append(pts[-1] + hw * normals[-1])
    right_side.append(pts[-1] - hw * normals[-1])

    if path_el.pathtype == 1:
        ang1 = math.atan2(normals[-1, 1], normals[-1, 0])
        for a in np.linspace(ang1, ang1 - math.pi, 6)[1:-1]:
            left_side.append(pts[-1] + hw * np.array([math.cos(a), math.sin(a)]))

    poly = np.vstack([np.array(left_side), np.array(right_side)[::-1]])
    return poly


def _make_affine(
    origin: tuple[float, float],
    reflect_x: bool,
    mag: float,
    angle_deg: float,
) -> NDArray[np.float64]:
    """Return 3x3 homogeneous 2D transform matrix for GDSII SREF/AREF."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    sy = -mag if reflect_x else mag
    sx = mag
    return np.array(
        [
            [sx * ca, -sy * sa, origin[0]],
            [sx * sa, sy * ca, origin[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _apply_affine(mat: NDArray[np.float64], pts: NDArray[np.float64]) -> NDArray[np.float64]:
    return pts @ mat[:2, :2].T + mat[:2, 2]


def flatten_cell(
    lib: GDSLibrary,
    cell_name: str,
    *,
    unit: Literal["m", "um"] = "m",
) -> dict[tuple[int, int], list[NDArray[np.float64]]]:
    """Flatten cell hierarchy starting at `cell_name` into `(layer, datatype) -> list[polygon (N,2)]`."""
    if cell_name not in lib.cells:
        raise KeyError(f"Cell {cell_name!r} not found in GDS library (available: {list(lib.cells)}).")

    scale = lib.db_unit_m if unit == "m" else lib.db_unit_m * 1e6
    out: dict[tuple[int, int], list[NDArray[np.float64]]] = defaultdict(list)

    def _recurse(cname: str, mat: NDArray[np.float64], stack: set[str]) -> None:
        if cname in stack or cname not in lib.cells:
            return
        stack.add(cname)
        cell = lib.cells[cname]
        for b in cell.boundaries:
            poly = _clean_polygon(b.points_db)
            if poly.shape[0] >= 3:
                out[(b.layer, b.datatype)].append(_apply_affine(mat, poly) * scale)
        for p in cell.paths:
            poly = _expand_path_to_polygon(p)
            if poly is not None and poly.shape[0] >= 3:
                out[(p.layer, p.datatype)].append(_apply_affine(mat, poly) * scale)
        for sr in cell.srefs:
            child_mat = mat @ _make_affine(sr.origin_db, sr.reflect_x, sr.mag, sr.angle_deg)
            _recurse(sr.sname, child_mat, stack)
        for ar in cell.arefs:
            ox, oy = ar.origin_db
            cvx, cvy = ar.col_vec_db
            rvx, rvy = ar.row_vec_db
            for ic in range(ar.cols):
                for ir in range(ar.rows):
                    pos = (ox + ic * cvx + ir * rvx, oy + ic * cvy + ir * rvy)
                    child_mat = mat @ _make_affine(pos, ar.reflect_x, ar.mag, ar.angle_deg)
                    _recurse(ar.sname, child_mat, stack)
        stack.remove(cname)

    _recurse(cell_name, np.eye(3, dtype=np.float64), set())
    return dict(out)


def compute_polygons_bounds(
    polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]],
    selected_layers: Iterable[tuple[int, int]] | None = None,
) -> tuple[float, float, float, float]:
    """Return `(xmin, xmax, ymin, ymax)` across all polygons in selected layers."""
    layers = list(selected_layers) if selected_layers is not None else list(polygons_by_layer.keys())
    xmin, xmax = math.inf, -math.inf
    ymin, ymax = math.inf, -math.inf
    found = False
    for key in layers:
        for poly in polygons_by_layer.get(key, ()):
            if poly.size == 0:
                continue
            found = True
            xmin = min(xmin, float(np.min(poly[:, 0])))
            xmax = max(xmax, float(np.max(poly[:, 0])))
            ymin = min(ymin, float(np.min(poly[:, 1])))
            ymax = max(ymax, float(np.max(poly[:, 1])))
    if not found:
        raise ValueError("No polygons found in selected layers to compute bounds.")
    return xmin, xmax, ymin, ymax


def _sutherland_hodgman_clip_rect(
    poly: NDArray[np.float64],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> NDArray[np.float64]:
    """Clip a 2D polygon against axis-aligned rectangle [xmin, xmax] x [ymin, ymax]."""
    pts = poly
    if pts.shape[0] < 3:
        return np.empty((0, 2), dtype=np.float64)

    def _clip_edge(
        vertices: NDArray[np.float64],
        axis: int,
        bound: float,
        keep_greater: bool,
    ) -> NDArray[np.float64]:
        if vertices.shape[0] < 3:
            return np.empty((0, 2), dtype=np.float64)
        out_pts: list[NDArray[np.float64]] = []
        n = vertices.shape[0]
        for i in range(n):
            curr = vertices[i]
            prev = vertices[i - 1]
            c_in = (curr[axis] >= bound) if keep_greater else (curr[axis] <= bound)
            p_in = (prev[axis] >= bound) if keep_greater else (prev[axis] <= bound)
            if c_in:
                if not p_in:
                    denom = curr[axis] - prev[axis]
                    t = 0.0 if abs(denom) < 1e-30 else (bound - prev[axis]) / denom
                    out_pts.append(prev + t * (curr - prev))
                out_pts.append(curr)
            elif p_in:
                denom = curr[axis] - prev[axis]
                t = 0.0 if abs(denom) < 1e-30 else (bound - prev[axis]) / denom
                out_pts.append(prev + t * (curr - prev))
        if len(out_pts) < 3:
            return np.empty((0, 2), dtype=np.float64)
        return np.array(out_pts, dtype=np.float64)

    pts = _clip_edge(pts, 0, xmin, True)
    pts = _clip_edge(pts, 0, xmax, False)
    pts = _clip_edge(pts, 1, ymin, True)
    pts = _clip_edge(pts, 1, ymax, False)
    return pts


def _polygon_area(pts: NDArray[np.float64]) -> float:
    if pts.shape[0] < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _rasterize_single_polygon(
    poly: NDArray[np.float64],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
    mode: RasterMode,
) -> NDArray[np.bool_]:
    ny = y_nodes.size - 1
    nx = x_nodes.size - 1
    out = np.zeros((ny, nx), dtype=bool)
    if poly.shape[0] < 3:
        return out

    px_min = float(np.min(poly[:, 0]))
    px_max = float(np.max(poly[:, 0]))
    py_min = float(np.min(poly[:, 1]))
    py_max = float(np.max(poly[:, 1]))

    # Candidate index range overlapping polygon bounding box
    ix0 = max(0, int(np.searchsorted(x_nodes, px_min, side="right")) - 1)
    ix1 = min(nx, int(np.searchsorted(x_nodes, px_max, side="left")) + 1)
    iy0 = max(0, int(np.searchsorted(y_nodes, py_min, side="right")) - 1)
    iy1 = min(ny, int(np.searchsorted(y_nodes, py_max, side="left")) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return out

    if mode == "center":
        xc = 0.5 * (x_nodes[ix0:ix1] + x_nodes[ix0 + 1 : ix1 + 1])
        yc = 0.5 * (y_nodes[iy0:iy1] + y_nodes[iy0 + 1 : iy1 + 1])
        xg, yg = np.meshgrid(xc, yc, indexing="xy")
        pts = np.column_stack([xg.ravel(), yg.ravel()])
        inside = MplPath(poly).contains_points(pts).reshape(iy1 - iy0, ix1 - ix0)
        out[iy0:iy1, ix0:ix1] = inside
        return out

    dx = float(x_nodes[1] - x_nodes[0])
    dy = float(y_nodes[1] - y_nodes[0])
    cell_area = dx * dy
    thresh = 0.0 if mode == "overlap" else 0.5 * cell_area

    # Fast pre-classification: check all cell corners via MplPath to skip fully outside/inside cells
    gx, gy = np.meshgrid(x_nodes[ix0 : ix1 + 1], y_nodes[iy0 : iy1 + 1], indexing="xy")
    corners_in = MplPath(poly).contains_points(
        np.column_stack([gx.ravel(), gy.ravel()])
    ).reshape(iy1 - iy0 + 1, ix1 - ix0 + 1)
    all_4_in = (
        corners_in[:-1, :-1]
        & corners_in[:-1, 1:]
        & corners_in[1:, :-1]
        & corners_in[1:, 1:]
    )
    any_corner_in = (
        corners_in[:-1, :-1]
        | corners_in[:-1, 1:]
        | corners_in[1:, :-1]
        | corners_in[1:, 1:]
    )

    sub = np.zeros((iy1 - iy0, ix1 - ix0), dtype=bool)
    sub[all_4_in] = True
    if mode == "overlap":
        sub[any_corner_in] = True

    for dy_i in range(iy1 - iy0):
        iy = iy0 + dy_i
        y0, y1 = float(y_nodes[iy]), float(y_nodes[iy + 1])
        for dx_i in range(ix1 - ix0):
            if sub[dy_i, dx_i]:
                continue
            ix = ix0 + dx_i
            x0, x1 = float(x_nodes[ix]), float(x_nodes[ix + 1])
            clipped = _sutherland_hodgman_clip_rect(poly, x0, x1, y0, y1)
            area = _polygon_area(clipped)
            if mode == "overlap":
                if area > 1e-18 * cell_area:
                    sub[dy_i, dx_i] = True
            else:
                if area >= thresh * (1.0 - 1e-9):
                    sub[dy_i, dx_i] = True

    out[iy0:iy1, ix0:ix1] = sub
    return out


def rasterize_layers(
    polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]],
    layer_priority_order: list[tuple[int, int]],
    roi_bounds: tuple[float, float, float, float],
    dx: float,
    dy: float,
    mode: RasterMode = "center",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.int32]]:
    """Rasterize selected layers onto a uniform Cartesian grid.

    `layer_priority_order` lists `(layer, datatype)` pairs from highest Z-priority (index 0)
    to lowest Z-priority (last index). Returns `(x_nodes, y_nodes, mask, layer_id_grid)` where
    `layer_id_grid` holds the index into `layer_priority_order` (`0 .. K-1`) inside `mask` and
    `-1` outside `mask`.
    """
    if mode not in ("center", "overlap", "area_50"):
        raise ValueError(f"Unsupported rasterization mode: {mode!r}.")
    xmin, xmax, ymin, ymax = (float(v) for v in roi_bounds)
    dx_f, dy_f = float(dx), float(dy)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid ROI bounds {roi_bounds}; require xmax > xmin and ymax > ymin.")
    if dx_f <= 0.0 or dy_f <= 0.0:
        raise ValueError(f"Grid steps dx, dy must be > 0; got ({dx}, {dy}).")

    nx = max(2, int(round((xmax - xmin) / dx_f)))
    ny = max(2, int(round((ymax - ymin) / dy_f)))
    x_nodes = np.linspace(xmin, xmax, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(ymin, ymax, ny + 1, dtype=np.float64)

    layer_id_grid = np.full((ny, nx), -1, dtype=np.int32)
    mask = np.zeros((ny, nx), dtype=bool)

    # Iterate lowest-to-highest priority so higher priority layers overwrite lower ones
    for priority_idx in range(len(layer_priority_order) - 1, -1, -1):
        key = layer_priority_order[priority_idx]
        polys = polygons_by_layer.get(key, ())
        if not polys:
            continue
        layer_mask = np.zeros((ny, nx), dtype=bool)
        for poly in polys:
            layer_mask |= _rasterize_single_polygon(poly, x_nodes, y_nodes, mode)
        mask |= layer_mask
        layer_id_grid[layer_mask] = priority_idx

    return x_nodes, y_nodes, mask, layer_id_grid


def count_connected_components(mask: NDArray[np.bool_]) -> int:
    """Return number of 4-connected active components in boolean `mask`."""
    arr = np.asarray(mask, dtype=bool)
    if not np.any(arr):
        return 0
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    _, n_comp = nd_label(arr, structure=structure)
    return int(n_comp)


def largest_connected_component(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return boolean mask containing only the largest 4-connected component of `mask`."""
    arr = np.asarray(mask, dtype=bool)
    if not np.any(arr):
        return np.zeros_like(arr, dtype=bool)
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    labels, n_comp = nd_label(arr, structure=structure)
    if n_comp <= 1:
        return arr.copy()
    counts = np.bincount(labels.ravel())
    counts[0] = 0  # exclude background
    best_label = int(np.argmax(counts))
    return np.asarray(labels == best_label, dtype=bool)
