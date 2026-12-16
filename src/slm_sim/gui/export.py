"""Scientific exporters for raw 32-bit IEEE float TIFFs, JSON sidecars, CSV curves, and PNG figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageSequence

from ..types import IVCurveResult

try:  # Optional tifffile backend
    import tifffile as _tifffile  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _tifffile = None


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_sidecar(tiff_path: Path, metadata: dict[str, Any] | None) -> Path | None:
    if metadata is None:
        return None
    sidecar = tiff_path.with_suffix(".json")
    sidecar.write_text(json.dumps(_json_safe(metadata), indent=2), encoding="utf-8")
    return sidecar


def save_raw_tiff(
    path: str | Path,
    array_2d: NDArray[np.floating],
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path | None]:
    """Write a raw 32-bit IEEE float TIFF preserving physical values and NaNs, plus JSON sidecar."""
    arr = np.asarray(array_2d, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"save_raw_tiff expects a 2D array; got shape {arr.shape}.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _tifffile is not None:  # pragma: no cover
        _tifffile.imwrite(str(out_path), arr, dtype=np.float32)
    else:
        img = Image.fromarray(arr, mode="F")
        img.save(out_path, format="TIFF")

    sidecar = _write_sidecar(out_path, metadata)
    return out_path, sidecar


def read_raw_tiff(path: str | Path) -> NDArray[np.float32]:
    """Read back a 32-bit float TIFF into a float32 2D numpy array."""
    in_path = Path(path)
    if _tifffile is not None:  # pragma: no cover
        return np.asarray(_tifffile.imread(str(in_path)), dtype=np.float32)
    with Image.open(in_path) as img:
        return np.asarray(img, dtype=np.float32)


def save_tiff_stack(
    path: str | Path,
    array_3d: NDArray[np.floating],
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path | None]:
    """Write a multi-page 32-bit IEEE float TIFF stack of shape `(n_frames, ny, nx)`."""
    arr = np.asarray(array_3d, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 1:
        raise ValueError(f"save_tiff_stack expects a non-empty 3D array; got shape {arr.shape}.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _tifffile is not None:  # pragma: no cover
        _tifffile.imwrite(str(out_path), arr, dtype=np.float32)
    else:
        frames = [Image.fromarray(arr[i], mode="F") for i in range(arr.shape[0])]
        frames[0].save(
            out_path,
            format="TIFF",
            save_all=True,
            append_images=frames[1:],
        )

    sidecar = _write_sidecar(out_path, metadata)
    return out_path, sidecar


def read_tiff_stack(path: str | Path) -> NDArray[np.float32]:
    """Read back a multi-page 32-bit float TIFF stack into `(n_frames, ny, nx)` float32 array."""
    in_path = Path(path)
    if _tifffile is not None:  # pragma: no cover
        arr = np.asarray(_tifffile.imread(str(in_path)), dtype=np.float32)
        return arr[None, :, :] if arr.ndim == 2 else arr
    with Image.open(in_path) as img:
        frames = [np.asarray(page, dtype=np.float32) for page in ImageSequence.Iterator(img)]
    return np.stack(frames, axis=0)


def save_iv_csv(
    path: str | Path,
    iv_dark: IVCurveResult,
    iv_illum: IVCurveResult | None = None,
) -> Path:
    """Export dark (and optionally illuminated) I-V curves and dV/dI to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = [
            "I_A",
            "V_dark_V",
            "V_source_dark_V",
            "dVdI_dark_Ohm",
            "converged_dark",
        ]
        if iv_illum is not None:
            header.extend(
                [
                    "V_illum_V",
                    "V_source_illum_V",
                    "dVdI_illum_Ohm",
                    "delta_V_V",
                    "converged_illum",
                ]
            )
        writer.writerow(header)
        for i in range(iv_dark.currents.size):
            row: list[Any] = [
                float(iv_dark.currents[i]),
                float(iv_dark.voltages[i]),
                float(iv_dark.source_voltages[i]),
                float(iv_dark.differential_resistance[i]),
                bool(iv_dark.converged[i]),
            ]
            if iv_illum is not None:
                row.extend(
                    [
                        float(iv_illum.voltages[i]),
                        float(iv_illum.source_voltages[i]),
                        float(iv_illum.differential_resistance[i]),
                        float(iv_illum.voltages[i] - iv_dark.voltages[i]),
                        bool(iv_illum.converged[i]),
                    ]
                )
            writer.writerow(row)
    return out_path


def save_1d_sweep_csv(
    path: str | Path,
    columns: list[tuple[str, NDArray[Any]]],
) -> Path:
    """Export arbitrary 1D sweep columns to CSV."""
    if not columns:
        raise ValueError("columns must be non-empty.")
    n = len(columns[0][1])
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([name for name, _ in columns])
        for i in range(n):
            writer.writerow([columns[c][1][i] for c in range(len(columns))])
    return out_path


def save_figure_png(path: str | Path, figure: Figure, *, dpi: int = 300) -> Path:
    """Export a Matplotlib `Figure` to PNG."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=dpi, bbox_inches="tight")
    return out_path
