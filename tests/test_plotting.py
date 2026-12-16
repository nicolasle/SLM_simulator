from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from slm_sim import (
    LorentzianLaser,
    SLMSimulator,
    SampleGeometry,
    SmoothTwoFluidModel,
    nbn_preset,
    plot_currents,
    plot_geometry,
    plot_iv_curve,
    plot_potential,
    plot_slm_map,
    plot_summary,
    plot_temperature,
)


def test_all_plotting_functions_headless() -> None:
    mat = nbn_preset()
    geom = SampleGeometry.four_wire_bridge(tap_side="both", dx=0.5e-6, dy=0.5e-6)
    model = SmoothTwoFluidModel(mat)
    thermal = LorentzianLaser(delta_T_max=4.0, radius=1.2e-6)
    sim = SLMSimulator(geom, thermal, model, T0=8.0, I_bias=130.0e-6)

    res = sim.evaluate(0.0, 0.5e-6)
    scan_res = sim.scan(np.linspace(-3.0e-6, 3.0e-6, 4), np.linspace(-1.5e-6, 1.5e-6, 3))
    lscan_res = sim.lockin_scan(np.linspace(-2.0e-6, 2.0e-6, 3), np.array([0.0]))
    iv_dark = sim.iv_curve(np.linspace(0.0, 200.0e-6, 6), illuminated=False)
    iv_on = sim.iv_curve(np.linspace(0.0, 200.0e-6, 6), x_L=0.0, y_L=0.0, illuminated=True)

    figs: list[Figure] = []

    fig, ax = plot_geometry(geom)
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    figs.append(fig)

    fig, ax = plot_temperature(geom, res)
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    figs.append(fig)

    for comp, stream in [("total", True), ("super", True), ("normal", False), ("normal_fraction", True)]:
        fig, ax = plot_currents(geom, res, component=comp, show_streamlines=stream)
        assert isinstance(fig, Figure) and isinstance(ax, Axes)
        figs.append(fig)

    fig, ax = plot_potential(geom, res)
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    figs.append(fig)

    fig, ax = plot_slm_map(scan_res, geometry=geom, quantity="delta_V")
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    figs.append(fig)

    fig, ax = plot_slm_map(lscan_res, geometry=geom, quantity="lockin")
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    figs.append(fig)

    fig, ax = plot_iv_curve({"Dark": iv_dark, "Illuminated": iv_on})
    assert isinstance(fig, Figure) and isinstance(ax, Axes)
    figs.append(fig)

    fig = plot_summary(geom, res)
    assert isinstance(fig, Figure)
    assert len(fig.axes) >= 4
    figs.append(fig)

    for f in figs:
        f.canvas.draw()
        plt.close(f)
