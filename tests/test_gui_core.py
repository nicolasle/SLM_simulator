from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from slm_sim import (
    GaussianLaser,
    LinearBolometricModel,
    LorentzianLaser,
    MultiMaterialConstitutiveModel,
    PowerLawTwoFluidModel,
    SmoothTwoFluidModel,
    UniformTemperature,
)
from slm_sim.gui.builder import (
    build_geometry_and_constitutive,
    build_simulator,
    build_thermal_model,
    check_screening_compatibility,
    convert_beam_width,
    default_probes_for_mask,
    validate_project,
)
from slm_sim.gui.export import (
    read_raw_tiff,
    read_tiff_stack,
    save_iv_csv,
    save_raw_tiff,
    save_tiff_stack,
)
from slm_sim.gui.gds_io import (
    GDSARef,
    GDSBoundary,
    GDSCell,
    GDSPath,
    GDSSRef,
    compute_polygons_bounds,
    count_connected_components,
    flatten_cell,
    largest_connected_component,
    rasterize_layers,
    read_gds,
    write_gds,
)
from slm_sim.gui.state import (
    DefectSpec,
    LayerMaterialConfig,
    LayerSpec,
    ProbeConfig,
    ProjectState,
    load_project,
    save_project,
)


def _create_two_layer_bridge_gds(path: Path) -> Path:
    """Create a synthetic two-layer GDS: NbN bridge (layer 1) + Au contact pads (layer 2)."""
    # db unit = 1 nm -> 1 um = 1000 db units
    pad_cell = GDSCell(
        name="PAD",
        boundaries=[
            GDSBoundary(
                layer=2,
                datatype=0,
                points_db=np.array(
                    [[-1000, -2000], [1000, -2000], [1000, 2000], [-1000, 2000]],
                    dtype=np.float64,
                ),
            )
        ],
    )
    top_cell = GDSCell(
        name="TOP",
        boundaries=[
            # Main bridge x in [-5, +5] um, y in [-1, +1] um on layer (1, 0)
            GDSBoundary(
                layer=1,
                datatype=0,
                points_db=np.array(
                    [[-5000, -1000], [5000, -1000], [5000, 1000], [-5000, 1000]],
                    dtype=np.float64,
                ),
            ),
        ],
        paths=[
            # Voltage tap path extending upward at x = -2.5 um, y from +1 to +3 um, width 1 um
            GDSPath(
                layer=1,
                datatype=0,
                points_db=np.array([[-2500, 1000], [-2500, 3000]], dtype=np.float64),
                width_db=1000.0,
                pathtype=0,
            ),
            GDSPath(
                layer=1,
                datatype=0,
                points_db=np.array([[2500, 1000], [2500, 3000]], dtype=np.float64),
                width_db=1000.0,
                pathtype=0,
            ),
        ],
        srefs=[
            GDSSRef(sname="PAD", origin_db=(-6000.0, 0.0)),
            GDSSRef(sname="PAD", origin_db=(6000.0, 0.0), reflect_x=True, angle_deg=0.0),
        ],
    )
    return write_gds(path, {"PAD": pad_cell, "TOP": top_cell})


def test_gds_parse_flatten_hierarchy_and_rasterize(tmp_path: Path) -> None:
    gds_file = _create_two_layer_bridge_gds(tmp_path / "device.gds")
    lib = read_gds(gds_file, use_gdstk=False)
    assert lib.db_unit_m == pytest.approx(1e-9, rel=1e-6)
    assert lib.top_cells == ["TOP"]
    assert lib.layers_in_cell("TOP") == [(1, 0), (2, 0)]

    polys = flatten_cell(lib, "TOP", unit="m")
    assert len(polys[(1, 0)]) == 3  # 1 boundary + 2 expanded PATH taps
    assert len(polys[(2, 0)]) == 2  # 2 SREF pads

    bounds = compute_polygons_bounds(polys)
    assert bounds[0] == pytest.approx(-7.0e-6, rel=1e-6)
    assert bounds[1] == pytest.approx(7.0e-6, rel=1e-6)
    assert bounds[2] == pytest.approx(-2.0e-6, rel=1e-6)
    assert bounds[3] == pytest.approx(3.0e-6, rel=1e-6)

    # Layer (1, 0) has higher Z-priority than (2, 0)
    x_n, y_n, mask, lid = rasterize_layers(
        polys,
        layer_priority_order=[(1, 0), (2, 0)],
        roi_bounds=bounds,
        dx=0.5e-6,
        dy=0.5e-6,
        mode="center",
    )
    assert mask.shape == (y_n.size - 1, x_n.size - 1)
    assert count_connected_components(mask) == 1
    assert np.all(lid[~mask] == -1)
    assert np.any(lid == 0)  # NbN bridge + overlap
    assert np.any(lid == 1)  # Au pads outside bridge

    # Test overlap and area_50 modes on same GDS
    _, _, mask_ov, _ = rasterize_layers(
        polys, [(1, 0), (2, 0)], bounds, dx=0.5e-6, dy=0.5e-6, mode="overlap"
    )
    _, _, mask_50, _ = rasterize_layers(
        polys, [(1, 0), (2, 0)], bounds, dx=0.5e-6, dy=0.5e-6, mode="area_50"
    )
    assert np.count_nonzero(mask_ov) >= np.count_nonzero(mask_50)


def test_gds_aref_and_connected_components(tmp_path: Path) -> None:
    unit_cell = GDSCell(
        name="BOX",
        boundaries=[
            GDSBoundary(
                layer=1,
                datatype=0,
                points_db=np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], dtype=np.float64),
            )
        ],
    )
    top = GDSCell(
        name="ARR_TOP",
        arefs=[
            GDSARef(
                sname="BOX",
                origin_db=(0.0, 0.0),
                col_vec_db=(3000.0, 0.0),
                row_vec_db=(0.0, 3000.0),
                cols=2,
                rows=2,
            )
        ],
    )
    gds_file = write_gds(tmp_path / "aref.gds", {"BOX": unit_cell, "ARR_TOP": top})
    lib = read_gds(gds_file, use_gdstk=False)
    polys = flatten_cell(lib, "ARR_TOP", unit="m")
    assert len(polys[(1, 0)]) == 4
    _, _, mask, _ = rasterize_layers(
        polys, [(1, 0)], (0.0, 4.0e-6, 0.0, 4.0e-6), dx=0.5e-6, dy=0.5e-6
    )
    assert count_connected_components(mask) == 4
    largest = largest_connected_component(mask)
    assert count_connected_components(largest) == 1


def test_state_persistence_and_custom_material_badge(tmp_path: Path) -> None:
    state = ProjectState()
    nbn_cfg = LayerMaterialConfig.from_preset("nbn", layer_key=(1, 0))
    assert not nbn_cfg.is_custom
    assert nbn_cfg.display_name == "NbN"
    nbn_cfg.Tc = 11.5
    nbn_cfg.defects.append(DefectSpec(x_center=0.0, y_center=0.0, radius=0.5e-6, Jc0_factor=0.3))
    nbn_cfg.refresh_custom_flag()
    assert nbn_cfg.is_custom
    assert nbn_cfg.display_name == "Custom (NbN)"

    state.layer_materials["1:0"] = nbn_cfg
    state.measurement.source_terminal.mode = "mask"
    state.measurement.source_terminal.nodes_mask = np.ones((5, 5), dtype=bool)

    json_path, npz_path = save_project(state, tmp_path / "proj.slm.json")
    assert json_path.is_file() and npz_path.is_file()

    loaded = load_project(json_path)
    assert loaded.layer_materials["1:0"].Tc == pytest.approx(11.5)
    assert loaded.layer_materials["1:0"].is_custom
    assert loaded.layer_materials["1:0"].display_name == "Custom (NbN)"
    assert len(loaded.layer_materials["1:0"].defects) == 1
    assert loaded.measurement.source_terminal.nodes_mask is not None
    assert loaded.measurement.source_terminal.nodes_mask.shape == (5, 5)


def test_multilayer_gds_build_solve_screening_and_mixed_models(tmp_path: Path) -> None:
    gds_file = _create_two_layer_bridge_gds(tmp_path / "device.gds")
    lib = read_gds(gds_file, use_gdstk=False)
    polys = flatten_cell(lib, "TOP", unit="m")
    bounds = compute_polygons_bounds(polys)

    state = ProjectState()
    state.sample.source = "gds"
    state.sample.gds_path = str(gds_file)
    state.sample.top_cell = "TOP"
    state.sample.layers = [
        LayerSpec(layer=1, datatype=0, name="SC Bridge", enabled=True, polygon_count=3),
        LayerSpec(layer=2, datatype=0, name="Au Pads", enabled=True, polygon_count=2),
    ]
    state.sample.roi_bounds = bounds
    state.sample.dx = 0.5e-6
    state.sample.dy = 0.5e-6

    sc_cfg = LayerMaterialConfig.from_preset("nbn", layer_key=(1, 0))
    sc_cfg.defects.append(DefectSpec(x_center=0.0, y_center=0.0, radius=0.6e-6, Jc0_factor=0.5))
    au_cfg = LayerMaterialConfig.from_preset("normal_metal", layer_key=(2, 0))
    state.layer_materials["1:0"] = sc_cfg
    state.layer_materials["2:0"] = au_cfg

    _, _, mask_tmp, _ = rasterize_layers(polys, [(1, 0), (2, 0)], bounds, 0.5e-6, 0.5e-6)
    x_n, y_n, mask, _ = rasterize_layers(polys, [(1, 0), (2, 0)], bounds, 0.5e-6, 0.5e-6)
    assert mask.shape == mask_tmp.shape
    p_pos, p_neg = default_probes_for_mask(mask, x_n, y_n)
    state.measurement.probe_pos = ProbeConfig.from_probe_spec(p_pos)
    state.measurement.probe_neg = ProbeConfig.from_probe_spec(p_neg)
    state.results.T0 = 8.0
    state.results.I_bias = 50.0e-6

    # 1) Unified SmoothTwoFluidModel (supports ScreeningSolver too!)
    geom, const, _ = build_geometry_and_constitutive(state, polygons_by_layer=polys)
    assert isinstance(const, SmoothTwoFluidModel)
    assert geom.Tc_map is not None
    assert geom.Jc0_map is not None
    assert geom.lambda0_map is not None
    assert geom.e0_map is not None
    assert geom.jc_scaling_map is not None
    assert geom.jc_exponent_map is not None
    assert geom.material_id_map is not None
    # Au pads have Jc0 == 0 and lambda0 == inf
    au_cells = geom.material_id_map == 1
    assert np.all(geom.Jc0_map[au_cells] == 0.0)
    assert np.all(np.isinf(geom.lambda0_map[au_cells]))
    # Defect lowered Jc0 at center of bridge
    assert np.min(geom.Jc0_map[geom.material_id_map == 0]) == pytest.approx(0.5 * sc_cfg.Jc0)

    issues = check_screening_compatibility(geom, const, state.measurement)
    assert issues == []

    sim = build_simulator(state, polygons_by_layer=polys)
    spot = sim.evaluate(0.0, 0.0)
    assert spot.convergence.converged
    assert math.isfinite(spot.V_probes)

    # Enable screening and verify spot solve succeeds
    state.measurement.use_screening = True
    sim_scr = build_simulator(state, polygons_by_layer=polys)
    assert sim_scr.screening_enabled
    spot_scr = sim_scr.evaluate(0.0, 0.0)
    assert spot_scr.convergence.converged

    # 2) Mixed constitutive laws -> MultiMaterialConstitutiveModel & screening warning
    state.measurement.use_screening = False
    state.layer_materials["2:0"].constitutive_kind = "linear_bolometric"
    geom_m, const_m, _ = build_geometry_and_constitutive(state, polygons_by_layer=polys)
    assert isinstance(const_m, MultiMaterialConstitutiveModel)
    issues_m = check_screening_compatibility(geom_m, const_m, state.measurement)
    assert any("MultiMaterialConstitutiveModel" in msg for msg in issues_m)

    val = validate_project(state, polygons_by_layer=polys)
    assert val.ready_to_run
    assert not val.screening_ok

    sim_m = build_simulator(state, polygons_by_layer=polys)
    res_m = sim_m.evaluate(0.0, 0.0)
    assert res_m.convergence.converged


def test_laser_width_and_power_conversions() -> None:
    state = ProjectState()
    state.laser.beam_type = "gaussian"
    state.laser.width_convention = "1e2_diameter"
    state.laser.width_value = 4.0e-6
    state.laser.amplitude_mode = "optical_power"
    state.laser.optical_power_mW = 2.0
    state.laser.eta_th_K_per_mW = 1.5

    th_g = build_thermal_model(state.laser)
    assert isinstance(th_g, GaussianLaser)
    assert th_g.sigma == pytest.approx(1.0e-6)
    assert th_g.delta_T_max == pytest.approx(3.0)
    assert convert_beam_width(1.0e-6, "sigma", "fwhm", "gaussian") == pytest.approx(
        2.0 * math.sqrt(2.0 * math.log(2.0)) * 1.0e-6
    )

    state.laser.beam_type = "lorentzian"
    state.laser.width_convention = "fwhm"
    state.laser.width_value = 2.0e-6
    state.laser.amplitude_mode = "delta_T_max"
    state.laser.delta_T_max = 2.5
    th_l = build_thermal_model(state.laser)
    assert isinstance(th_l, LorentzianLaser)
    assert th_l.radius == pytest.approx(1.0e-6)
    assert th_l.delta_T_max == pytest.approx(2.5)

    state.laser.beam_type = "uniform"
    th_u = build_thermal_model(state.laser)
    assert isinstance(th_u, UniformTemperature)
    assert th_u.delta_T_val == pytest.approx(2.5)


def test_raw_float32_tiff_and_csv_exports(tmp_path: Path) -> None:
    arr = np.array([[1.5e-4, np.nan, -2.5e-5], [0.0, 3.14159, np.nan]], dtype=np.float64)
    tiff_path, sidecar = save_raw_tiff(
        tmp_path / "map.tiff",
        arr,
        metadata={"quantity": "delta_V", "unit": "V", "T0": 8.0},
    )
    assert tiff_path.is_file() and sidecar is not None and sidecar.is_file()
    back = read_raw_tiff(tiff_path)
    assert back.dtype == np.float32
    assert np.allclose(back, arr.astype(np.float32), equal_nan=True)
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["quantity"] == "delta_V"

    stack = np.stack([arr, arr * 2.0, arr - 1.0], axis=0)
    stack_path, _ = save_tiff_stack(tmp_path / "sweep.tiff", stack, metadata={"frames": 3})
    back_stack = read_tiff_stack(stack_path)
    assert back_stack.shape == (3, 2, 3)
    assert np.allclose(back_stack, stack.astype(np.float32), equal_nan=True)

    # CSV export
    sim = build_simulator(ProjectState())
    iv = sim.iv_curve(np.linspace(0.0, 50e-6, 4))
    csv_path = save_iv_csv(tmp_path / "iv.csv", iv)
    assert csv_path.is_file()
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
