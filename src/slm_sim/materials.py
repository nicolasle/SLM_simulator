from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace
import math
import re

from .types import MaterialParameters

_KEY_SEP_RE = re.compile(r"[\s\-]+")


def _normalize_material_key(name: str) -> str:
    """Normalize a material name/alias to lowercase underscore-separated form."""
    if not isinstance(name, str):
        raise ValueError(f"Material name must be a string; got {type(name).__name__}.")
    stripped = name.strip()
    if not stripped:
        raise ValueError("Material name must be a non-empty string.")
    return _KEY_SEP_RE.sub("_", stripped.lower())


class MaterialLibrary(Mapping[str, MaterialParameters]):
    """Registry of superconducting thin-film materials with alias resolution."""

    def __init__(self) -> None:
        self._materials: dict[str, MaterialParameters] = {}
        self._aliases: dict[str, str] = {}

    def resolve_name(self, name: str) -> str:
        """Resolve a user-supplied name or alias to its canonical library key."""
        norm = _normalize_material_key(name)
        if norm in self._materials:
            return norm
        if norm in self._aliases:
            return self._aliases[norm]
        available = ", ".join(self.list_materials())
        raise KeyError(f"Unknown material {name!r}. Available materials: {available}.")

    def __getitem__(self, key: str) -> MaterialParameters:
        return self._materials[self.resolve_name(key)]

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._materials))

    def __len__(self) -> int:
        return len(self._materials)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str) or not key.strip():
            return False
        norm = _KEY_SEP_RE.sub("_", key.strip().lower())
        return norm in self._materials or norm in self._aliases

    def list_materials(self) -> tuple[str, ...]:
        """Return a sorted tuple of canonical material keys."""
        return tuple(sorted(self._materials))

    def get_material(self, name: str, **overrides: object) -> MaterialParameters:
        """Fetch a MaterialParameters entry by name/alias and apply optional overrides."""
        mat = self[name]
        if not overrides:
            return mat
        return replace(mat, **overrides)

    def register(
        self,
        key: str,
        material: MaterialParameters,
        *,
        aliases: tuple[str, ...] = (),
        overwrite: bool = False,
    ) -> None:
        """Register a MaterialParameters entry and optional aliases in the library."""
        if not isinstance(material, MaterialParameters):
            raise TypeError(
                f"material must be a MaterialParameters instance; got {type(material).__name__}."
            )
        canon = _normalize_material_key(key)
        if not overwrite and (canon in self._materials or canon in self._aliases):
            raise ValueError(
                f"Material key {canon!r} is already registered (pass overwrite=True to replace)."
            )

        norm_aliases: list[str] = []
        for alias in aliases:
            a_norm = _normalize_material_key(alias)
            if a_norm == canon:
                continue
            if not overwrite:
                if a_norm in self._materials or (
                    a_norm in self._aliases and self._aliases[a_norm] != canon
                ):
                    raise ValueError(
                        f"Material alias {alias!r} (normalized {a_norm!r}) conflicts with an existing entry."
                    )
            norm_aliases.append(a_norm)

        if overwrite:
            self._aliases.pop(canon, None)
            stale = [a for a, target in self._aliases.items() if target == canon]
            for a in stale:
                del self._aliases[a]

        self._materials[canon] = material
        for a_norm in norm_aliases:
            self._aliases[a_norm] = canon

    def describe(self, T_ratio: float | None = None) -> str:
        """Return a formatted Markdown summary table of all registered materials."""
        if T_ratio is not None:
            tr = float(T_ratio)
            if not math.isfinite(tr) or not (0.0 <= tr < 1.0):
                raise ValueError(f"T_ratio must be finite and in [0, 1); got {T_ratio!r}.")
            lambda_col = f"Lambda({tr:.2f}Tc) [um]"
        else:
            tr = 0.0
            lambda_col = "Lambda(0) [um]"

        headers = (
            "Key",
            "Name",
            "Tc [K]",
            "rho_n [Ohm*m]",
            "Jc0 [A/m^2]",
            "d [nm]",
            "R_sq [Ohm/sq]",
            "lambda0 [nm]",
            "xi0 [nm]",
            lambda_col,
        )
        rows: list[tuple[str, ...]] = []
        for key in self.list_materials():
            m = self._materials[key]
            lam0_str = f"{m.lambda0 * 1e9:.1f}" if m.lambda0 is not None else "-"
            xi0_str = f"{m.xi0 * 1e9:.1f}" if m.xi0 is not None else "-"
            if m.lambda0 is not None:
                pearl_um = m.pearl_length(tr * m.Tc) * 1e6
                pearl_str = f"{pearl_um:.3f}" if math.isfinite(pearl_um) else "inf"
            else:
                pearl_str = "-"
            rows.append(
                (
                    key,
                    m.name,
                    f"{m.Tc:.2f}",
                    f"{m.rho_n:.2e}",
                    f"{m.Jc0:.2e}",
                    f"{m.thickness * 1e9:.1f}",
                    f"{m.sheet_resistance:.2f}",
                    lam0_str,
                    xi0_str,
                    pearl_str,
                )
            )

        widths = [
            max(len(headers[i]), *(len(r[i]) for r in rows)) if rows else len(headers[i])
            for i in range(len(headers))
        ]
        sep = "| " + " | ".join("-" * w for w in widths) + " |"
        head_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        body_lines = [
            "| "
            + " | ".join(
                r[i].ljust(widths[i]) if i < 2 else r[i].rjust(widths[i])
                for i in range(len(headers))
            )
            + " |"
            for r in rows
        ]
        return "\n".join([head_line, sep, *body_lines])


MATERIALS = MaterialLibrary()

_BUILTIN_MATERIALS: tuple[tuple[str, tuple[str, ...], MaterialParameters], ...] = (
    (
        "nbn",
        ("NbN",),
        MaterialParameters(
            name="NbN",
            Tc=10.0,
            rho_n=1.0e-6,
            Jc0=1.0e10,
            thickness=50.0e-9,
            lambda0=300.0e-9,
            xi0=5.0e-9,
            description="Disordered NbN thin film",
        ),
    ),
    (
        "nb",
        ("Nb", "niobium", "sputtered_nb"),
        MaterialParameters(
            name="Nb",
            Tc=9.0,
            rho_n=1.0e-7,
            Jc0=5.0e10,
            thickness=50.0e-9,
            lambda0=85.0e-9,
            xi0=15.0e-9,
            description="Sputtered Nb thin film",
        ),
    ),
    (
        "clean_nb",
        ("clean nb", "clean-nb", "nb_clean", "epitaxial_nb"),
        MaterialParameters(
            name="Clean Nb",
            Tc=9.25,
            rho_n=1.5e-8,
            Jc0=1.0e11,
            thickness=100.0e-9,
            lambda0=45.0e-9,
            xi0=38.0e-9,
            description="High-RRR clean / epitaxial Nb film",
        ),
    ),
    (
        "nbtin",
        ("NbTiN",),
        MaterialParameters(
            name="NbTiN",
            Tc=14.5,
            rho_n=1.2e-6,
            Jc0=1.5e10,
            thickness=50.0e-9,
            lambda0=280.0e-9,
            xi0=5.0e-9,
            description="Disordered NbTiN thin film",
        ),
    ),
    (
        "ybco",
        ("YBCO", "yba2cu3o7"),
        MaterialParameters(
            name="YBCO",
            Tc=90.0,
            rho_n=1.0e-6,
            Jc0=3.0e10,
            thickness=100.0e-9,
            lambda0=150.0e-9,
            xi0=2.0e-9,
            description="Epitaxial c-axis YBa2Cu3O7-x thin film",
        ),
    ),
    (
        "al",
        ("Al", "aluminum", "aluminium"),
        MaterialParameters(
            name="Al",
            Tc=1.2,
            rho_n=1.5e-8,
            Jc0=2.0e9,
            thickness=50.0e-9,
            lambda0=50.0e-9,
            xi0=150.0e-9,
            description="Thin-film Al",
        ),
    ),
    (
        "mosi",
        ("MoSi", "a_mosi", "a-mosi"),
        MaterialParameters(
            name="MoSi",
            Tc=7.0,
            rho_n=2.0e-6,
            Jc0=5.0e9,
            thickness=20.0e-9,
            lambda0=500.0e-9,
            xi0=7.0e-9,
            description="Amorphous MoSi thin film",
        ),
    ),
    (
        "wsi",
        ("WSi", "a_wsi", "a-wsi"),
        MaterialParameters(
            name="WSi",
            Tc=4.5,
            rho_n=2.2e-6,
            Jc0=3.0e9,
            thickness=20.0e-9,
            lambda0=650.0e-9,
            xi0=9.0e-9,
            description="Amorphous WSi thin film",
        ),
    ),
    (
        "mgb2",
        ("MgB2",),
        MaterialParameters(
            name="MgB2",
            Tc=39.0,
            rho_n=1.0e-7,
            Jc0=4.0e10,
            thickness=100.0e-9,
            lambda0=110.0e-9,
            xi0=6.0e-9,
            description="Epitaxial MgB2 thin film",
        ),
    ),
    (
        "tin",
        ("TiN",),
        MaterialParameters(
            name="TiN",
            Tc=4.5,
            rho_n=1.0e-6,
            Jc0=6.0e9,
            thickness=50.0e-9,
            lambda0=350.0e-9,
            xi0=10.0e-9,
            description="Stoichiometric TiN thin film",
        ),
    ),
    (
        "pb",
        ("Pb", "lead"),
        MaterialParameters(
            name="Pb",
            Tc=7.2,
            rho_n=2.0e-8,
            Jc0=2.0e10,
            thickness=100.0e-9,
            lambda0=40.0e-9,
            xi0=80.0e-9,
            description="Clean Pb thin film",
        ),
    ),
    (
        "normal_metal",
        ("au", "gold", "normal", "normal-metal", "normal metal"),
        MaterialParameters(
            name="Normal Metal (Au)",
            Tc=1.0,
            rho_n=2.2e-8,
            Jc0=0.0,
            thickness=100.0e-9,
            lambda0=None,
            xi0=None,
            description="Ohmic normal-metal film (Au, Jc0=0)",
        ),
    ),
)

for _key, _aliases, _mat in _BUILTIN_MATERIALS:
    MATERIALS.register(_key, _mat, aliases=_aliases)


def get_material(name: str, **overrides: object) -> MaterialParameters:
    """Return a MaterialParameters entry from MATERIALS by name/alias, with optional overrides."""
    return MATERIALS.get_material(name, **overrides)


def list_materials() -> tuple[str, ...]:
    """Return all canonical material keys registered in MATERIALS."""
    return MATERIALS.list_materials()


def describe_materials(T_ratio: float | None = None) -> str:
    """Return a formatted Markdown summary table for MATERIALS."""
    return MATERIALS.describe(T_ratio=T_ratio)


def register_material(
    key: str,
    material: MaterialParameters,
    *,
    aliases: tuple[str, ...] = (),
    overwrite: bool = False,
) -> None:
    """Register a material into the global MATERIALS library."""
    MATERIALS.register(key, material, aliases=aliases, overwrite=overwrite)


def nbn_preset(**overrides: object) -> MaterialParameters:
    """NbN thin-film parameters: Tc=10 K, rho_n=1e-6 Ohm*m, Jc0=1e10 A/m^2, d=50 nm."""
    return get_material("nbn", **overrides)


def nb_preset(**overrides: object) -> MaterialParameters:
    """Sputtered Nb thin-film parameters: Tc=9 K, rho_n=1e-7 Ohm*m, Jc0=5e10 A/m^2, d=50 nm."""
    return get_material("nb", **overrides)


def clean_nb_preset(**overrides: object) -> MaterialParameters:
    """Clean/epitaxial Nb thin-film parameters: Tc=9.25 K, rho_n=1.5e-8 Ohm*m, Jc0=1e11 A/m^2, d=100 nm."""
    return get_material("clean_nb", **overrides)


def nbtin_preset(**overrides: object) -> MaterialParameters:
    """NbTiN thin-film parameters: Tc=14.5 K, rho_n=1.2e-6 Ohm*m, Jc0=1.5e10 A/m^2, d=50 nm."""
    return get_material("nbtin", **overrides)


def ybco_preset(**overrides: object) -> MaterialParameters:
    """YBCO thin-film parameters: Tc=90 K, rho_n=1e-6 Ohm*m, Jc0=3e10 A/m^2, d=100 nm."""
    return get_material("ybco", **overrides)


def al_preset(**overrides: object) -> MaterialParameters:
    """Thin-film Al parameters: Tc=1.2 K, rho_n=1.5e-8 Ohm*m, Jc0=2e9 A/m^2, d=50 nm."""
    return get_material("al", **overrides)


def mosi_preset(**overrides: object) -> MaterialParameters:
    """Amorphous MoSi thin-film parameters: Tc=7.0 K, rho_n=2e-6 Ohm*m, Jc0=5e9 A/m^2, d=20 nm."""
    return get_material("mosi", **overrides)


def wsi_preset(**overrides: object) -> MaterialParameters:
    """Amorphous WSi thin-film parameters: Tc=4.5 K, rho_n=2.2e-6 Ohm*m, Jc0=3e9 A/m^2, d=20 nm."""
    return get_material("wsi", **overrides)


def mgb2_preset(**overrides: object) -> MaterialParameters:
    """Epitaxial MgB2 thin-film parameters: Tc=39 K, rho_n=1e-7 Ohm*m, Jc0=4e10 A/m^2, d=100 nm."""
    return get_material("mgb2", **overrides)


def tin_preset(**overrides: object) -> MaterialParameters:
    """TiN thin-film parameters: Tc=4.5 K, rho_n=1e-6 Ohm*m, Jc0=6e9 A/m^2, d=50 nm."""
    return get_material("tin", **overrides)


def pb_preset(**overrides: object) -> MaterialParameters:
    """Clean Pb thin-film parameters: Tc=7.2 K, rho_n=2e-8 Ohm*m, Jc0=2e10 A/m^2, d=100 nm."""
    return get_material("pb", **overrides)


def normal_metal_preset(**overrides: object) -> MaterialParameters:
    """Normal-metal (Au) thin-film parameters: Jc0=0 A/m^2, rho_n=2.2e-8 Ohm*m, d=100 nm."""
    return get_material("normal_metal", **overrides)


def au_preset(**overrides: object) -> MaterialParameters:
    """Alias for normal_metal_preset (Au normal-metal thin film, Jc0=0)."""
    return get_material("normal_metal", **overrides)
