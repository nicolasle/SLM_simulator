"""2D SLM raster scan demo comparing a pristine bridge vs. one with a localized Jc0 defect."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import matplotlib
if os.environ.get("MPLBACKEND"):
    matplotlib.use(os.environ["MPLBACKEND"])
import matplotlib.pyplot as plt
import numpy as np

from slm_sim import (
    GaussianLaser,
    SLMSimulator,
    SampleGeometry,
    SmoothTwoFluidModel,
    nbn_preset,
    plot_slm_map,
)


def main() -> None:
    mat = nbn_preset()
    geom_base = SampleGeometry.four_wire_bridge(W=2.0e-6, dx=0.5e-6, dy=0.5e-6)
    geom_defect = geom_base.with_defect(
        x_center=-1.5e-6,
        y_center=0.0,
        radius=1.0e-6,
        Jc0_factor=0.25,
        base_Jc0=mat.Jc0,
    )
    constitutive = SmoothTwoFluidModel(mat)
    thermal = GaussianLaser.from_hwhm(delta_T_max=0.8, hwhm=1.0e-6)

    sim = SLMSimulator(geom_defect, thermal, constitutive, T0=8.0, I_bias=22.0e-6)

    x_scan = np.linspace(-5.5e-6, 5.5e-6, 23)
    y_scan = np.linspace(-1.0e-6, 1.0e-6, 5)
    scan_res = sim.scan(x_scan, y_scan, warm_start=True)

    iy_peak, ix_peak = np.unravel_index(np.argmax(scan_res.delta_V_map), scan_res.delta_V_map.shape)
    print(f"Scan grid shape    : {scan_res.delta_V_map.shape}")
    print(f"All converged      : {bool(np.all(scan_res.converged_map))}")
    print(f"Dark V_probes      : {scan_res.V_dark * 1e6:.3f} uV")
    print(
        f"Peak dV            : {scan_res.delta_V_map[iy_peak, ix_peak] * 1e3:.4f} mV "
        f"at ({scan_res.x_positions[ix_peak] * 1e6:.2f} um, {scan_res.y_positions[iy_peak] * 1e6:.2f} um)"
    )

    lscan = sim.lockin_scan(
        x_scan[::2],
        y_scan[::2],
        modulation="chopped",
        convention="fundamental_rms",
    )

    out_dir = Path(tempfile.gettempdir()) / "slm_sim_demos"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_dc, _ = plot_slm_map(scan_res, geometry=geom_defect, quantity="delta_V")
    fig_dc.savefig(out_dir / "slm_raster_delta_v.png", dpi=150)

    fig_li, _ = plot_slm_map(lscan, geometry=geom_defect, quantity="lockin")
    fig_li.savefig(out_dir / "slm_raster_lockin.png", dpi=150)

    plt.close("all")
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
