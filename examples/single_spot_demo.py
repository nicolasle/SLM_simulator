"""Single-spot SLM simulation demo on the default 4-wire NbN microbridge."""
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
    LorentzianLaser,
    SLMSimulator,
    SampleGeometry,
    SmoothTwoFluidModel,
    compute_power_dissipation,
    nbn_preset,
    plot_currents,
    plot_geometry,
    plot_iv_curve,
    plot_summary,
    verify_current_conservation,
)


def main() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge()
    constitutive = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)

    T0 = 8.0
    I_bias = 120.0e-6
    sim = SLMSimulator(geom, thermal, constitutive, T0=T0, I_bias=I_bias)

    dV, on_res, dark_res = sim.photoresponse(x_L=0.0, y_L=0.8e-6)
    _, max_cons_err = verify_current_conservation(geom, on_res)
    power = compute_power_dissipation(geom, on_res)

    print(f"Dark V_probes      : {dark_res.V_probes * 1e6:.3f} uV")
    print(f"Illuminated V_probes: {on_res.V_probes * 1e3:.4f} mV")
    print(f"Photoresponse dV   : {dV * 1e3:.4f} mV")
    print(f"Max conservation err: {max_cons_err * 100:.3f} %")
    print(f"Joule dissipation P: {power * 1e9:.4f} nW")

    currents = np.linspace(0.0, 220.0e-6, 15)
    iv_dark = sim.iv_curve(currents, illuminated=False)
    iv_illum = sim.iv_curve(currents, x_L=0.0, y_L=0.8e-6, illuminated=True)

    out_dir = Path(tempfile.gettempdir()) / "slm_sim_demos"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_geom, _ = plot_geometry(geom)
    fig_geom.savefig(out_dir / "single_spot_geometry.png", dpi=150)

    fig_sum = plot_summary(geom, on_res)
    fig_sum.savefig(out_dir / "single_spot_summary.png", dpi=150)

    fig_nf, _ = plot_currents(geom, on_res, component="normal_fraction")
    fig_nf.savefig(out_dir / "single_spot_normal_fraction.png", dpi=150)

    fig_iv, _ = plot_iv_curve({"Dark": iv_dark, "Laser on (0, 0.8 um)": iv_illum})
    fig_iv.savefig(out_dir / "single_spot_iv.png", dpi=150)

    plt.close("all")
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
