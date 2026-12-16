from __future__ import annotations

import math
import pickle
import pytest

import slm_sim
from slm_sim import (
    MATERIALS,
    LinearBolometricModel,
    LorentzianLaser,
    MaterialLibrary,
    MaterialParameters,
    PowerLawTwoFluidModel,
    SLMSimulator,
    SampleGeometry,
    SmoothTwoFluidModel,
    al_preset,
    au_preset,
    clean_nb_preset,
    describe_materials,
    get_material,
    list_materials,
    mgb2_preset,
    mosi_preset,
    nb_preset,
    nbn_preset,
    nbtin_preset,
    normal_metal_preset,
    pb_preset,
    tin_preset,
    wsi_preset,
    ybco_preset,
)

_EXPECTED_KEYS = (
    "al",
    "clean_nb",
    "mgb2",
    "mosi",
    "nb",
    "nbn",
    "nbtin",
    "normal_metal",
    "pb",
    "tin",
    "wsi",
    "ybco",
)


def test_builtin_materials_completeness_and_presets() -> None:
    keys = list_materials()
    assert keys == _EXPECTED_KEYS
    assert len(MATERIALS) == 12

    for key in _EXPECTED_KEYS:
        mat = MATERIALS[key]
        assert isinstance(mat, MaterialParameters)
        assert math.isfinite(mat.Tc) and mat.Tc > 0.0
        assert math.isfinite(mat.rho_n) and mat.rho_n > 0.0
        assert math.isfinite(mat.Jc0) and mat.Jc0 >= 0.0
        assert math.isfinite(mat.thickness) and mat.thickness > 0.0
        if key == "normal_metal":
            assert mat.Jc0 == 0.0
            assert mat.lambda0 is None
            assert mat.xi0 is None
        else:
            assert mat.Jc0 > 0.0
            assert mat.lambda0 is not None and math.isfinite(mat.lambda0) and mat.lambda0 > 0.0
            assert mat.xi0 is not None and math.isfinite(mat.xi0) and mat.xi0 > 0.0

    # Backwards compatibility for original presets & all preset functions
    assert nbn_preset() == get_material("nbn")
    assert nb_preset() == get_material("nb")
    assert clean_nb_preset() == get_material("clean_nb")
    assert nbtin_preset() == get_material("nbtin")
    assert ybco_preset() == get_material("ybco")
    assert al_preset() == get_material("al")
    assert mosi_preset() == get_material("mosi")
    assert wsi_preset() == get_material("wsi")
    assert mgb2_preset() == get_material("mgb2")
    assert tin_preset() == get_material("tin")
    assert pb_preset() == get_material("pb")
    assert normal_metal_preset() == get_material("normal_metal")
    assert au_preset() == get_material("au")


@pytest.mark.parametrize(
    ("query", "expected_key"),
    [
        ("YBCO", "ybco"),
        ("ybco", "ybco"),
        ("YBa2Cu3O7", "ybco"),
        ("Nb", "nb"),
        ("niobium", "nb"),
        ("clean Nb", "clean_nb"),
        ("Clean-Nb", "clean_nb"),
        ("clean_nb", "clean_nb"),
        ("NbTiN", "nbtin"),
        ("a-MoSi", "mosi"),
        ("lead", "pb"),
    ],
)
def test_alias_and_normalized_lookup(query: str, expected_key: str) -> None:
    assert query in MATERIALS
    assert MATERIALS.resolve_name(query) == expected_key
    assert get_material(query) == MATERIALS[expected_key]


def test_unknown_and_invalid_lookup_errors() -> None:
    with pytest.raises(KeyError, match="Available materials:"):
        get_material("unobtanium")
    with pytest.raises(ValueError, match="non-empty"):
        get_material("   ")
    assert 123 not in MATERIALS
    assert "" not in MATERIALS


def test_overrides_and_immutability() -> None:
    orig_ybco = MATERIALS["ybco"]
    custom = get_material("ybco", thickness=150.0e-9, Tc=88.0)
    assert custom.thickness == pytest.approx(150.0e-9)
    assert custom.Tc == pytest.approx(88.0)
    assert custom.rho_n == orig_ybco.rho_n
    # Global registry remains unmodified
    assert MATERIALS["ybco"].thickness == pytest.approx(100.0e-9)
    assert MATERIALS["ybco"].Tc == pytest.approx(90.0)

    custom2 = orig_ybco.with_overrides(Jc0=2.0e10)
    assert custom2.Jc0 == pytest.approx(2.0e10)
    assert MATERIALS["ybco"].Jc0 == pytest.approx(3.0e10)

    with pytest.raises(ValueError, match="Tc must be > 0"):
        get_material("ybco", Tc=-5.0)
    with pytest.raises(TypeError):
        get_material("ybco", nonexistent_field=1.0)


def test_length_scale_helpers_and_pearl_regime() -> None:
    clean_nb = get_material("clean Nb")
    assert clean_nb.penetration_depth(0.0) == pytest.approx(clean_nb.lambda0)
    assert clean_nb.coherence_length(0.0) == pytest.approx(clean_nb.xi0)

    T_test = 0.8 * clean_nb.Tc
    expected_lam = clean_nb.lambda0 / math.sqrt(1.0 - 0.8 ** 4)
    expected_xi = clean_nb.xi0 / math.sqrt(1.0 - 0.8)
    expected_pearl = 2.0 * expected_lam ** 2 / clean_nb.thickness
    assert clean_nb.penetration_depth(T_test) == pytest.approx(expected_lam)
    assert clean_nb.coherence_length(T_test) == pytest.approx(expected_xi)
    assert clean_nb.pearl_length(T_test) == pytest.approx(expected_pearl)

    assert math.isinf(clean_nb.penetration_depth(clean_nb.Tc))
    assert math.isinf(clean_nb.pearl_length(clean_nb.Tc + 1.0))
    assert math.isinf(clean_nb.coherence_length(clean_nb.Tc))

    # Pearl screening check for a 4 um wide bridge
    W = 4.0e-6
    nbn = get_material("NbN")
    assert clean_nb.pearl_length(4.2) < 0.1 * W
    assert nbn.pearl_length(8.0) > W

    custom_no_scales = MaterialParameters(Tc=10.0, rho_n=1e-6, Jc0=1e10, thickness=50e-9)
    with pytest.raises(ValueError, match="lambda0"):
        custom_no_scales.penetration_depth(4.0)
    with pytest.raises(ValueError, match="xi0"):
        custom_no_scales.coherence_length(4.0)
    with pytest.raises(ValueError, match=">= 0 K"):
        clean_nb.penetration_depth(-1.0)


def test_constitutive_and_simulator_string_integration_and_pickle() -> None:
    m_smooth = SmoothTwoFluidModel("clean Nb")
    assert m_smooth.material == get_material("clean_nb")

    m_power = PowerLawTwoFluidModel("ybco")
    assert m_power.material == get_material("ybco")

    m_bolo = LinearBolometricModel("NbTiN")
    assert m_bolo.material == get_material("nbtin")

    geom = SampleGeometry.four_wire_bridge(dx=0.5e-6, dy=0.5e-6)
    laser = LorentzianLaser(delta_T_max=4.0, radius=1.5e-6)
    nbtin = get_material("NbTiN")
    T0 = 12.0
    Ic_approx = (
        nbtin.Jc0 * ((1.0 - T0 / nbtin.Tc) ** nbtin.jc_exponent) * 4.0e-6 * nbtin.thickness
    )

    sim_str = SLMSimulator(geom, laser, "NbTiN", T0=T0, I_bias=0.7 * Ic_approx)
    res_str = sim_str.evaluate(0.0, 0.0)
    assert res_str.convergence.converged
    assert math.isfinite(res_str.V_probes)
    assert res_str.V_probes > 0.0

    # Also test passing MaterialParameters directly & pickling
    sim_mat = SLMSimulator(geom, laser, nbtin, T0=T0, I_bias=0.7 * Ic_approx)
    res_mat = sim_mat.evaluate(0.0, 0.0)
    assert res_str.V_probes == pytest.approx(res_mat.V_probes)

    unpickled_sim = pickle.loads(pickle.dumps(sim_str))
    res_unpickled = unpickled_sim.evaluate(0.0, 0.0)
    assert res_unpickled.V_probes == pytest.approx(res_str.V_probes)


def test_custom_library_registration_and_describe() -> None:
    lib = MaterialLibrary()
    mat1 = MaterialParameters(
        name="Bi2223",
        Tc=108.0,
        rho_n=5.0e-6,
        Jc0=1.0e10,
        thickness=200.0e-9,
        lambda0=200.0e-9,
        xi0=1.5e-9,
    )
    lib.register("bi2223", mat1, aliases=("BSCCO", "bi-2223"))
    assert "bscco" in lib
    assert "bi 2223" in lib
    assert lib["BSCCO"] == mat1

    with pytest.raises(ValueError, match="already registered"):
        lib.register("bi2223", mat1)
    with pytest.raises(ValueError, match="conflicts"):
        lib.register("other", mat1, aliases=("bscco",))

    mat2 = mat1.with_overrides(Tc=110.0)
    lib.register("bi2223", mat2, aliases=("BSCCO-2223",), overwrite=True)
    assert lib["bi2223"].Tc == pytest.approx(110.0)
    assert "bscco" not in lib
    assert "bscco_2223" in lib

    table = describe_materials()
    for name in ("NbN", "Clean Nb", "NbTiN", "YBCO", "MoSi", "WSi", "MgB2", "TiN", "Pb", "Al"):
        assert name in table
    table_80 = slm_sim.describe_materials(T_ratio=0.8)
    assert "Lambda(0.80Tc) [um]" in table_80
