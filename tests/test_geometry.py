from __future__ import annotations

import numpy as np
import pytest

from slm_sim.geometry import SampleGeometry
from slm_sim.types import ProbeSpec


def test_four_wire_bridge_default_dimensions_and_counts() -> None:
    geom = SampleGeometry.four_wire_bridge()
    assert geom.nx == 48
    assert geom.ny == 28
    assert geom.mask.shape == (28, 48)
    assert geom.active_cell_count == 864
    assert np.isclose(geom.dx, 0.25e-6)
    assert np.isclose(geom.dy, 0.25e-6)
    assert geom.bounds == pytest.approx((-6.0e-6, 6.0e-6, -2.0e-6, 5.0e-6))
    assert geom.probe_pos.kind == "segment"
    assert geom.probe_neg.kind == "segment"
    assert geom.probe_pos.y1 == pytest.approx(5.0e-6)
    assert geom.probe_neg.y1 == pytest.approx(5.0e-6)
    assert geom.probe_pos.x1 == pytest.approx(-4.5e-6)
    assert geom.probe_pos.x2 == pytest.approx(-3.5e-6)
    assert geom.probe_neg.x1 == pytest.approx(3.5e-6)
    assert geom.probe_neg.x2 == pytest.approx(4.5e-6)
    assert geom.aux_probes == {}


def test_four_wire_bridge_tap_sides() -> None:
    g_bot = SampleGeometry.four_wire_bridge(tap_side="bottom", probe_kind="point")
    assert g_bot.nx == 48
    assert g_bot.ny == 28
    assert g_bot.active_cell_count == 864
    assert g_bot.bounds == pytest.approx((-6.0e-6, 6.0e-6, -5.0e-6, 2.0e-6))
    assert g_bot.probe_pos.kind == "point"
    assert g_bot.probe_pos.x == pytest.approx(-4.0e-6)
    assert g_bot.probe_pos.y == pytest.approx(-5.0e-6)
    assert g_bot.probe_neg.x == pytest.approx(4.0e-6)
    assert g_bot.probe_neg.y == pytest.approx(-5.0e-6)

    g_both = SampleGeometry.four_wire_bridge(tap_side="both")
    assert g_both.nx == 48
    assert g_both.ny == 40
    assert g_both.active_cell_count == 960
    assert g_both.bounds == pytest.approx((-6.0e-6, 6.0e-6, -5.0e-6, 5.0e-6))
    assert set(g_both.aux_probes.keys()) == {"V_bottom_pos", "V_bottom_neg"}
    assert g_both.aux_probes["V_bottom_pos"].y1 == pytest.approx(-5.0e-6)
    assert g_both.aux_probes["V_bottom_neg"].y1 == pytest.approx(-5.0e-6)


def test_rectangular_bridge_and_element_centers() -> None:
    geom = SampleGeometry.rectangular_bridge()
    assert geom.nx == 48
    assert geom.ny == 16
    assert geom.active_cell_count == 768
    xc, yc = geom.element_centers()
    assert xc.shape == (768,)
    assert yc.shape == (768,)
    assert geom.contains_point(-4.0e-6, 0.0)
    assert geom.contains_point(6.0e-6, 2.0e-6)
    assert not geom.contains_point(6.1e-6, 0.0)


def test_rejects_disconnected_mask() -> None:
    x_nodes = np.linspace(0.0, 4.0e-6, 5)
    y_nodes = np.linspace(0.0, 2.0e-6, 3)
    mask = np.ones((2, 4), dtype=bool)
    mask[:, 1] = False  # splits domain into x=[0,1] and x=[2,4]
    src = np.zeros((3, 5), dtype=bool)
    drn = np.zeros((3, 5), dtype=bool)
    src[:, 0] = True
    drn[:, -1] = True
    p_pos = ProbeSpec("V+", kind="point", x=0.5e-6, y=1.0e-6)
    p_neg = ProbeSpec("V-", kind="point", x=3.5e-6, y=1.0e-6)

    with pytest.raises(ValueError, match="connected"):
        SampleGeometry.from_mask(x_nodes, y_nodes, mask, src, drn, p_pos, p_neg)


def test_rejects_overlapping_or_inactive_terminals() -> None:
    x_nodes = np.linspace(0.0, 4.0e-6, 5)
    y_nodes = np.linspace(0.0, 2.0e-6, 3)
    mask = np.ones((2, 4), dtype=bool)
    src = np.zeros((3, 5), dtype=bool)
    drn = np.zeros((3, 5), dtype=bool)
    src[:, 0] = True
    drn[:, 0] = True
    p_pos = ProbeSpec("V+", kind="point", x=1.0e-6, y=1.0e-6)
    p_neg = ProbeSpec("V-", kind="point", x=3.0e-6, y=1.0e-6)

    with pytest.raises(ValueError, match="disjoint"):
        SampleGeometry.from_mask(x_nodes, y_nodes, mask, src, drn, p_pos, p_neg)

    mask_corner = np.ones((2, 4), dtype=bool)
    mask_corner[0, 0] = False
    mask_corner[1, 0] = False
    drn[:, 0] = False
    drn[:, -1] = True
    with pytest.raises(ValueError, match="inactive"):
        SampleGeometry.from_mask(x_nodes, y_nodes, mask_corner, src, drn, p_pos, p_neg)


def test_rejects_sub_2_cell_taps_and_invalid_tap_dimensions() -> None:
    # dx = 0.8 um -> tap_width = 1.0 um < 1.5 * 0.8 um
    with pytest.raises(ValueError):
        SampleGeometry.four_wire_bridge(tap_width=1.0e-6, dx=0.8e-6)
    # dy = 2.5 um -> tap_length = 3.0 um < 1.5 * 2.0 um (W=4/2 -> dy_actual=2.0 -> 3.0 >= 3.0? Use dy=2.0, tap_length=2.5)
    with pytest.raises(ValueError):
        SampleGeometry.four_wire_bridge(tap_length=2.5e-6, dy=2.0e-6)
    with pytest.raises(ValueError):
        SampleGeometry.four_wire_bridge(L=10.0e-6, L_v=9.0e-6, tap_width=1.0e-6)
    with pytest.raises(ValueError):
        SampleGeometry.four_wire_bridge(L_v=1.0e-6, tap_width=1.0e-6)


def test_rejects_out_of_domain_probes() -> None:
    x_nodes = np.linspace(-2.0e-6, 2.0e-6, 5)
    y_nodes = np.linspace(-1.0e-6, 1.0e-6, 3)
    mask = np.ones((2, 4), dtype=bool)
    src = np.zeros((3, 5), dtype=bool)
    drn = np.zeros((3, 5), dtype=bool)
    src[:, 0] = True
    drn[:, -1] = True

    with pytest.raises(ValueError, match="outside"):
        SampleGeometry.from_mask(
            x_nodes,
            y_nodes,
            mask,
            src,
            drn,
            ProbeSpec("V+", kind="point", x=0.0, y=2.0e-6),
            ProbeSpec("V-", kind="point", x=1.0e-6, y=0.0),
        )

    with pytest.raises(ValueError, match="active sample domain"):
        SampleGeometry.from_mask(
            x_nodes,
            y_nodes,
            mask,
            src,
            drn,
            ProbeSpec("V+", kind="segment", x1=-1.0e-6, y1=0.0, x2=-1.0e-6, y2=2.0e-6),
            ProbeSpec("V-", kind="point", x=1.0e-6, y=0.0),
        )


def test_with_defect_and_with_inhomogeneity() -> None:
    geom = SampleGeometry.four_wire_bridge()
    with pytest.raises(ValueError, match="base_Jc0"):
        geom.with_defect(0.0, 0.0, 0.6e-6, Jc0_factor=0.2)

    g_def = geom.with_defect(
        x_center=0.0,
        y_center=0.0,
        radius=0.6e-6,
        Jc0_factor=0.2,
        Tc_factor=0.8,
        base_Jc0=1.0e10,
        base_Tc=10.0,
    )
    assert g_def.Jc0_map is not None
    assert g_def.Tc_map is not None
    assert np.all(np.isnan(g_def.Jc0_map[~g_def.mask]))
    assert np.all(np.isnan(g_def.Tc_map[~g_def.mask]))

    xc, yc = np.meshgrid(g_def.x_centers, g_def.y_centers, indexing="xy")
    r2 = xc**2 + yc**2
    inside = (r2 <= (0.6e-6) ** 2) & g_def.mask
    outside = (r2 > (0.6e-6) ** 2) & g_def.mask
    assert np.any(inside)
    assert np.allclose(g_def.Jc0_map[inside], 0.2e10)
    assert np.allclose(g_def.Jc0_map[outside], 1.0e10)
    assert np.allclose(g_def.Tc_map[inside], 8.0)
    assert np.allclose(g_def.Tc_map[outside], 10.0)

    # Validation of negative/NaN map entries inside mask
    bad_rho = np.full(geom.mask.shape, 1.0e-6)
    bad_rho[geom.mask][0] = -1.0
    iy0, ix0 = np.nonzero(geom.mask)
    bad_rho[iy0[0], ix0[0]] = -1.0e-6
    with pytest.raises(ValueError):
        geom.with_inhomogeneity(rho_n_map=bad_rho)
