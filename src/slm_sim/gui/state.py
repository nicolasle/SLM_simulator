"""Decoupled project state dataclasses and JSON + NPZ persistence for `slm_sim.gui`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..materials import MATERIALS, get_material
from ..types import (
    BiasMode,
    ConvergenceInfo,
    JcScaling,
    LockInConvention,
    LockInModulation,
    LockInScanResult,
    MaterialParameters,
    ProbeSpec,
    ScanResult,
    ScreeningConfig,
    SimulationResult,
    SolverConfig,
    TapSide,
)

SampleSource = Literal["gds", "four_wire_bridge", "rectangular_bridge"]
RasterMode = Literal["center", "overlap", "area_50"]
ConstitutiveKind = Literal["smooth_two_fluid", "power_law", "linear_bolometric"]
BeamType = Literal["gaussian", "lorentzian", "uniform"]
WidthConvention = Literal["fwhm", "1e2_diameter", "hwhm", "sigma"]
AmplitudeMode = Literal["delta_T_max", "optical_power"]
MeasurementMode = Literal["dc", "lockin"]
TerminalMode = Literal["auto_left_right", "segments", "boxes", "mask"]


def _layer_key_to_str(key: tuple[int, int]) -> str:
    return f"{int(key[0])}:{int(key[1])}"


def _str_to_layer_key(text: str) -> tuple[int, int]:
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid layer key string {text!r}; expected 'layer:datatype'.")
    return int(parts[0]), int(parts[1])


@dataclass
class DefectSpec:
    """Localized Jc0/Tc suppression defect inside a layer or sample."""

    x_center: float = 0.0
    y_center: float = 0.0
    radius: float = 0.5e-6
    Jc0_factor: float = 0.2
    Tc_factor: float = 1.0
    shape: Literal["circular", "square"] = "circular"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DefectSpec:
        return cls(
            x_center=float(data.get("x_center", 0.0)),
            y_center=float(data.get("y_center", 0.0)),
            radius=float(data.get("radius", 0.5e-6)),
            Jc0_factor=float(data.get("Jc0_factor", 0.2)),
            Tc_factor=float(data.get("Tc_factor", 1.0)),
            shape=str(data.get("shape", "circular")),  # type: ignore[arg-type]
        )


@dataclass
class LayerSpec:
    """Single GDS layer/datatype entry in Z-priority order."""

    layer: int
    datatype: int = 0
    name: str = ""
    enabled: bool = True
    polygon_count: int = 0

    @property
    def key(self) -> tuple[int, int]:
        return (int(self.layer), int(self.datatype))

    @property
    def key_str(self) -> str:
        return _layer_key_to_str(self.key)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerSpec:
        return cls(
            layer=int(data["layer"]),
            datatype=int(data.get("datatype", 0)),
            name=str(data.get("name", "")),
            enabled=bool(data.get("enabled", True)),
            polygon_count=int(data.get("polygon_count", 0)),
        )


@dataclass
class SampleConfig:
    """Tab 1 configuration: sample source, GDS layers, ROI, and discretization."""

    source: SampleSource = "four_wire_bridge"
    gds_path: str = ""
    top_cell: str = ""
    layers: list[LayerSpec] = field(
        default_factory=lambda: [LayerSpec(layer=0, datatype=0, name="Bridge", enabled=True)]
    )
    roi_bounds: tuple[float, float, float, float] = (-6.0e-6, 6.0e-6, -5.0e-6, 5.0e-6)
    dx: float = 0.25e-6
    dy: float = 0.25e-6
    aspect_locked: bool = True
    raster_mode: RasterMode = "center"
    keep_largest_component: bool = False
    # Built-in bridge template dimensions
    bridge_L: float = 12.0e-6
    bridge_W: float = 4.0e-6
    bridge_L_v: float = 8.0e-6
    tap_width: float = 1.0e-6
    tap_length: float = 3.0e-6
    tap_side: TapSide = "top"
    probe_kind: Literal["point", "segment"] = "segment"

    def enabled_layer_keys(self) -> list[tuple[int, int]]:
        return [ls.key for ls in self.layers if ls.enabled]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["roi_bounds"] = list(self.roi_bounds)
        d["layers"] = [ls.to_dict() for ls in self.layers]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SampleConfig:
        roi = data.get("roi_bounds", (-6.0e-6, 6.0e-6, -5.0e-6, 5.0e-6))
        layers_raw = data.get("layers", [])
        layers = [LayerSpec.from_dict(item) for item in layers_raw]
        if not layers:
            layers = [LayerSpec(layer=0, datatype=0, name="Bridge", enabled=True)]
        return cls(
            source=data.get("source", "four_wire_bridge"),
            gds_path=str(data.get("gds_path", "")),
            top_cell=str(data.get("top_cell", "")),
            layers=layers,
            roi_bounds=(float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])),
            dx=float(data.get("dx", 0.25e-6)),
            dy=float(data.get("dy", 0.25e-6)),
            aspect_locked=bool(data.get("aspect_locked", True)),
            raster_mode=data.get("raster_mode", "center"),
            keep_largest_component=bool(data.get("keep_largest_component", False)),
            bridge_L=float(data.get("bridge_L", 12.0e-6)),
            bridge_W=float(data.get("bridge_W", 4.0e-6)),
            bridge_L_v=float(data.get("bridge_L_v", 8.0e-6)),
            tap_width=float(data.get("tap_width", 1.0e-6)),
            tap_length=float(data.get("tap_length", 3.0e-6)),
            tap_side=data.get("tap_side", "top"),
            probe_kind=data.get("probe_kind", "segment"),
        )


@dataclass
class LayerMaterialConfig:
    """Tab 2 per-layer material, constitutive law, and optional defect configuration."""

    layer_key: tuple[int, int] = (0, 0)
    preset_key: str = "nbn"
    is_custom: bool = False
    display_name: str = "NbN"
    Tc: float = 10.0
    rho_n: float = 1.0e-6
    Jc0: float = 1.0e10
    thickness: float = 50.0e-9
    lambda0: float | None = 300.0e-9
    xi0: float | None = 5.0e-9
    constitutive_kind: ConstitutiveKind = "smooth_two_fluid"
    jc_scaling: JcScaling = "gl"
    jc_exponent: float = 1.5
    e0_mode: Literal["auto", "explicit"] = "auto"
    e0: float | None = None
    e0_ratio: float = 1e-3
    n: float = 10.0
    ec: float = 1e-4
    transition_width: float = 0.2
    floor_ratio: float = 1e-6
    defects: list[DefectSpec] = field(default_factory=list)

    @classmethod
    def from_preset(
        cls,
        preset_key: str,
        layer_key: tuple[int, int] = (0, 0),
        custom_presets: dict[str, dict[str, Any]] | None = None,
    ) -> LayerMaterialConfig:
        if custom_presets and preset_key in custom_presets:
            cfg = cls.from_dict(custom_presets[preset_key])
            cfg.layer_key = layer_key
            cfg.preset_key = preset_key
            cfg.is_custom = False
            return cfg
        mat = get_material(preset_key)
        canon = MATERIALS.resolve_name(preset_key)
        return cls(
            layer_key=layer_key,
            preset_key=canon,
            is_custom=False,
            display_name=mat.name,
            Tc=float(mat.Tc),
            rho_n=float(mat.rho_n),
            Jc0=float(mat.Jc0),
            thickness=float(mat.thickness),
            lambda0=float(mat.lambda0) if mat.lambda0 is not None else None,
            xi0=float(mat.xi0) if mat.xi0 is not None else None,
            constitutive_kind="smooth_two_fluid",
            jc_scaling=mat.jc_scaling,
            jc_exponent=float(mat.jc_exponent),
            e0_mode="auto",
            e0=None,
            e0_ratio=1e-3,
        )

    def _base_preset_material(self) -> MaterialParameters | None:
        if self.preset_key in MATERIALS:
            return MATERIALS[self.preset_key]
        return None

    def refresh_custom_flag(self, custom_presets: dict[str, dict[str, Any]] | None = None) -> None:
        """Update `is_custom` and `display_name` by comparing parameters against base preset."""
        base_mat: MaterialParameters | None = None
        base_name = self.preset_key
        if custom_presets and self.preset_key in custom_presets:
            ref = LayerMaterialConfig.from_dict(custom_presets[self.preset_key])
            base_name = ref.display_name
            differs = (
                not math.isclose(self.Tc, ref.Tc, rel_tol=1e-9, abs_tol=0.0)
                or not math.isclose(self.rho_n, ref.rho_n, rel_tol=1e-9, abs_tol=0.0)
                or not math.isclose(self.Jc0, ref.Jc0, rel_tol=1e-9, abs_tol=1e-30)
                or not math.isclose(self.thickness, ref.thickness, rel_tol=1e-9, abs_tol=0.0)
                or self.jc_scaling != ref.jc_scaling
                or not math.isclose(self.jc_exponent, ref.jc_exponent, rel_tol=1e-9, abs_tol=0.0)
                or (self.lambda0 is None) != (ref.lambda0 is None)
                or (
                    self.lambda0 is not None
                    and ref.lambda0 is not None
                    and not math.isclose(self.lambda0, ref.lambda0, rel_tol=1e-9, abs_tol=0.0)
                )
                or (self.xi0 is None) != (ref.xi0 is None)
                or (
                    self.xi0 is not None
                    and ref.xi0 is not None
                    and not math.isclose(self.xi0, ref.xi0, rel_tol=1e-9, abs_tol=0.0)
                )
            )
            self.is_custom = differs
            self.display_name = f"Custom ({base_name})" if differs else base_name
            return

        base_mat = self._base_preset_material()
        if base_mat is None:
            self.is_custom = True
            if not self.display_name.startswith("Custom"):
                self.display_name = f"Custom ({self.preset_key})"
            return

        base_name = base_mat.name
        differs = (
            not math.isclose(self.Tc, base_mat.Tc, rel_tol=1e-9, abs_tol=0.0)
            or not math.isclose(self.rho_n, base_mat.rho_n, rel_tol=1e-9, abs_tol=0.0)
            or not math.isclose(self.Jc0, base_mat.Jc0, rel_tol=1e-9, abs_tol=1e-30)
            or not math.isclose(self.thickness, base_mat.thickness, rel_tol=1e-9, abs_tol=0.0)
            or self.jc_scaling != base_mat.jc_scaling
            or not math.isclose(self.jc_exponent, base_mat.jc_exponent, rel_tol=1e-9, abs_tol=0.0)
            or (self.lambda0 is None) != (base_mat.lambda0 is None)
            or (
                self.lambda0 is not None
                and base_mat.lambda0 is not None
                and not math.isclose(self.lambda0, base_mat.lambda0, rel_tol=1e-9, abs_tol=0.0)
            )
            or (self.xi0 is None) != (base_mat.xi0 is None)
            or (
                self.xi0 is not None
                and base_mat.xi0 is not None
                and not math.isclose(self.xi0, base_mat.xi0, rel_tol=1e-9, abs_tol=0.0)
            )
        )
        self.is_custom = differs
        self.display_name = f"Custom ({base_name})" if differs else base_name

    @property
    def sheet_resistance(self) -> float:
        return self.rho_n / self.thickness if self.thickness > 0.0 else math.nan

    @property
    def characteristic_field(self) -> float:
        return self.rho_n * self.Jc0

    def effective_e0_value(self) -> float | None:
        if self.constitutive_kind == "linear_bolometric":
            return None
        if self.e0_mode == "explicit" and self.e0 is not None:
            return float(self.e0)
        if self.constitutive_kind == "power_law":
            return float(self.e0_ratio * self.ec)
        char_e = self.rho_n * self.Jc0
        return float(self.e0_ratio * (char_e if char_e > 0.0 else 1.0))

    def to_material_parameters(self) -> MaterialParameters:
        return MaterialParameters(
            Tc=float(self.Tc),
            rho_n=float(self.rho_n),
            Jc0=float(self.Jc0),
            thickness=float(self.thickness),
            jc_scaling=self.jc_scaling,
            jc_exponent=float(self.jc_exponent),
            name=self.display_name or "custom",
            lambda0=float(self.lambda0) if self.lambda0 is not None else None,
            xi0=float(self.xi0) if self.xi0 is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layer_key"] = list(self.layer_key)
        d["defects"] = [df.to_dict() for df in self.defects]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerMaterialConfig:
        lk = data.get("layer_key", [0, 0])
        defects = [DefectSpec.from_dict(df) for df in data.get("defects", [])]
        return cls(
            layer_key=(int(lk[0]), int(lk[1])),
            preset_key=str(data.get("preset_key", "nbn")),
            is_custom=bool(data.get("is_custom", False)),
            display_name=str(data.get("display_name", "NbN")),
            Tc=float(data.get("Tc", 10.0)),
            rho_n=float(data.get("rho_n", 1.0e-6)),
            Jc0=float(data.get("Jc0", 1.0e10)),
            thickness=float(data.get("thickness", 50.0e-9)),
            lambda0=float(data["lambda0"]) if data.get("lambda0") is not None else None,
            xi0=float(data["xi0"]) if data.get("xi0") is not None else None,
            constitutive_kind=data.get("constitutive_kind", "smooth_two_fluid"),
            jc_scaling=data.get("jc_scaling", "gl"),
            jc_exponent=float(data.get("jc_exponent", 1.5)),
            e0_mode=data.get("e0_mode", "auto"),
            e0=float(data["e0"]) if data.get("e0") is not None else None,
            e0_ratio=float(data.get("e0_ratio", 1e-3)),
            n=float(data.get("n", 10.0)),
            ec=float(data.get("ec", 1e-4)),
            transition_width=float(data.get("transition_width", 0.2)),
            floor_ratio=float(data.get("floor_ratio", 1e-6)),
            defects=defects,
        )


@dataclass
class LaserConfig:
    """Tab 3 configuration: laser beam shape, width convention, amplitude, and preview."""

    beam_type: BeamType = "gaussian"
    width_value: float = 1.0e-6
    width_convention: WidthConvention = "fwhm"
    amplitude_mode: AmplitudeMode = "delta_T_max"
    delta_T_max: float = 3.0
    optical_power_mW: float = 1.0
    eta_th_K_per_mW: float = 3.0
    preview_x_L: float = 0.0
    preview_y_L: float = 0.0
    preview_T0: float = 8.0

    @property
    def effective_delta_T_max(self) -> float:
        if self.amplitude_mode == "optical_power":
            return float(self.optical_power_mW) * float(self.eta_th_K_per_mW)
        return float(self.delta_T_max)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LaserConfig:
        return cls(
            beam_type=data.get("beam_type", "gaussian"),
            width_value=float(data.get("width_value", 1.0e-6)),
            width_convention=data.get("width_convention", "fwhm"),
            amplitude_mode=data.get("amplitude_mode", "delta_T_max"),
            delta_T_max=float(data.get("delta_T_max", 3.0)),
            optical_power_mW=float(data.get("optical_power_mW", 1.0)),
            eta_th_K_per_mW=float(data.get("eta_th_K_per_mW", 3.0)),
            preview_x_L=float(data.get("preview_x_L", 0.0)),
            preview_y_L=float(data.get("preview_y_L", 0.0)),
            preview_T0=float(data.get("preview_T0", 8.0)),
        )


@dataclass
class TerminalSelection:
    """Selection specification for I+ (source) or I- (drain) boundary nodes."""

    mode: TerminalMode = "auto_left_right"
    segment_indices: list[int] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    nodes_mask: NDArray[np.bool_] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "segment_indices": [int(i) for i in self.segment_indices],
            "boxes": [[float(v) for v in b] for b in self.boxes],
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], nodes_mask: NDArray[np.bool_] | None = None
    ) -> TerminalSelection:
        return cls(
            mode=data.get("mode", "auto_left_right"),
            segment_indices=[int(i) for i in data.get("segment_indices", [])],
            boxes=[
                (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                for b in data.get("boxes", [])
            ],
            nodes_mask=nodes_mask,
        )


@dataclass
class ProbeConfig:
    """Editable voltage probe definition (point or segment)."""

    name: str
    kind: Literal["point", "segment"] = "point"
    x: float = 0.0
    y: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0

    def to_probe_spec(self) -> ProbeSpec:
        if self.kind == "point":
            return ProbeSpec(name=self.name, kind="point", x=float(self.x), y=float(self.y))
        return ProbeSpec(
            name=self.name,
            kind="segment",
            x1=float(self.x1),
            y1=float(self.y1),
            x2=float(self.x2),
            y2=float(self.y2),
        )

    @classmethod
    def from_probe_spec(cls, spec: ProbeSpec) -> ProbeConfig:
        if spec.kind == "point":
            return cls(
                name=spec.name,
                kind="point",
                x=float(spec.x or 0.0),
                y=float(spec.y or 0.0),
            )
        return cls(
            name=spec.name,
            kind="segment",
            x1=float(spec.x1 or 0.0),
            y1=float(spec.y1 or 0.0),
            x2=float(spec.x2 or 0.0),
            y2=float(spec.y2 or 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeConfig:
        return cls(
            name=str(data["name"]),
            kind=data.get("kind", "point"),
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            x1=float(data.get("x1", 0.0)),
            y1=float(data.get("y1", 0.0)),
            x2=float(data.get("x2", 0.0)),
            y2=float(data.get("y2", 0.0)),
        )


@dataclass
class SolverSettings:
    """Mutable GUI mirror of `SolverConfig`."""

    rtol: float = 1e-8
    atol: float = 1e-12
    step_rtol: float = 1e-9
    step_atol: float = 1e-12
    max_newton_iters: int = 80
    use_continuation: bool = True
    continuation_factor: float = 0.1
    continuation_start_ratio: float = 0.1
    continuation_rtol: float = 1e-4

    def to_solver_config(self, bias_mode: BiasMode) -> SolverConfig:
        return SolverConfig(
            bias_mode=bias_mode,
            rtol=float(self.rtol),
            atol=float(self.atol),
            step_rtol=float(self.step_rtol),
            step_atol=float(self.step_atol),
            max_newton_iters=int(self.max_newton_iters),
            use_continuation=bool(self.use_continuation),
            continuation_factor=float(self.continuation_factor),
            continuation_start_ratio=float(self.continuation_start_ratio),
            continuation_rtol=float(self.continuation_rtol),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SolverSettings:
        return cls(
            rtol=float(data.get("rtol", 1e-8)),
            atol=float(data.get("atol", 1e-12)),
            step_rtol=float(data.get("step_rtol", 1e-9)),
            step_atol=float(data.get("step_atol", 1e-12)),
            max_newton_iters=int(data.get("max_newton_iters", 80)),
            use_continuation=bool(data.get("use_continuation", True)),
            continuation_factor=float(data.get("continuation_factor", 0.1)),
            continuation_start_ratio=float(data.get("continuation_start_ratio", 0.1)),
            continuation_rtol=float(data.get("continuation_rtol", 1e-4)),
        )


@dataclass
class ScreeningSettings:
    """Mutable GUI mirror of `ScreeningConfig`."""

    tau_ratio: float = 25.0
    rtol: float = 1e-8
    atol: float = 1e-22
    max_newton_iters: int = 40
    reference_t_ratio: float = 0.8
    max_dense_nodes: int | None = 5000

    def to_screening_config(self) -> ScreeningConfig:
        return ScreeningConfig(
            tau_ratio=float(self.tau_ratio),
            rtol=float(self.rtol),
            atol=float(self.atol),
            max_newton_iters=int(self.max_newton_iters),
            reference_t_ratio=float(self.reference_t_ratio),
            max_dense_nodes=int(self.max_dense_nodes) if self.max_dense_nodes is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScreeningSettings:
        mdn = data.get("max_dense_nodes", 5000)
        return cls(
            tau_ratio=float(data.get("tau_ratio", 25.0)),
            rtol=float(data.get("rtol", 1e-8)),
            atol=float(data.get("atol", 1e-22)),
            max_newton_iters=int(data.get("max_newton_iters", 40)),
            reference_t_ratio=float(data.get("reference_t_ratio", 0.8)),
            max_dense_nodes=int(mdn) if mdn is not None else None,
        )


@dataclass
class MeasurementConfig:
    """Tab 4 configuration: measurement mode, bias, terminals, probes, solver, and screening."""

    mode: MeasurementMode = "dc"
    bias_mode: BiasMode = "current_equipotential"
    lockin_modulation: LockInModulation = "chopped"
    lockin_convention: LockInConvention = "fundamental_rms"
    lockin_harmonic: int = 1
    delta_T_dc: float | None = None
    delta_T_ac: float | None = None
    n_phase_samples: int = 16
    source_terminal: TerminalSelection = field(default_factory=TerminalSelection)
    drain_terminal: TerminalSelection = field(default_factory=TerminalSelection)
    probe_pos: ProbeConfig = field(
        default_factory=lambda: ProbeConfig(name="V+", kind="point", x=-4.0e-6, y=0.0)
    )
    probe_neg: ProbeConfig = field(
        default_factory=lambda: ProbeConfig(name="V-", kind="point", x=4.0e-6, y=0.0)
    )
    aux_probes: dict[str, ProbeConfig] = field(default_factory=dict)
    solver_config: SolverSettings = field(default_factory=SolverSettings)
    use_screening: bool = False
    screening_config: ScreeningSettings = field(default_factory=ScreeningSettings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "bias_mode": self.bias_mode,
            "lockin_modulation": self.lockin_modulation,
            "lockin_convention": self.lockin_convention,
            "lockin_harmonic": int(self.lockin_harmonic),
            "delta_T_dc": self.delta_T_dc,
            "delta_T_ac": self.delta_T_ac,
            "n_phase_samples": int(self.n_phase_samples),
            "source_terminal": self.source_terminal.to_dict(),
            "drain_terminal": self.drain_terminal.to_dict(),
            "probe_pos": self.probe_pos.to_dict(),
            "probe_neg": self.probe_neg.to_dict(),
            "aux_probes": {k: v.to_dict() for k, v in self.aux_probes.items()},
            "solver_config": self.solver_config.to_dict(),
            "use_screening": bool(self.use_screening),
            "screening_config": self.screening_config.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        source_mask: NDArray[np.bool_] | None = None,
        drain_mask: NDArray[np.bool_] | None = None,
    ) -> MeasurementConfig:
        aux = {
            k: ProbeConfig.from_dict(v) for k, v in data.get("aux_probes", {}).items()
        }
        return cls(
            mode=data.get("mode", "dc"),
            bias_mode=data.get("bias_mode", "current_equipotential"),
            lockin_modulation=data.get("lockin_modulation", "chopped"),
            lockin_convention=data.get("lockin_convention", "fundamental_rms"),
            lockin_harmonic=int(data.get("lockin_harmonic", 1)),
            delta_T_dc=float(data["delta_T_dc"]) if data.get("delta_T_dc") is not None else None,
            delta_T_ac=float(data["delta_T_ac"]) if data.get("delta_T_ac") is not None else None,
            n_phase_samples=int(data.get("n_phase_samples", 16)),
            source_terminal=TerminalSelection.from_dict(
                data.get("source_terminal", {}), nodes_mask=source_mask
            ),
            drain_terminal=TerminalSelection.from_dict(
                data.get("drain_terminal", {}), nodes_mask=drain_mask
            ),
            probe_pos=ProbeConfig.from_dict(
                data.get("probe_pos", {"name": "V+", "kind": "point", "x": -4e-6, "y": 0.0})
            ),
            probe_neg=ProbeConfig.from_dict(
                data.get("probe_neg", {"name": "V-", "kind": "point", "x": 4e-6, "y": 0.0})
            ),
            aux_probes=aux,
            solver_config=SolverSettings.from_dict(data.get("solver_config", {})),
            use_screening=bool(data.get("use_screening", False)),
            screening_config=ScreeningSettings.from_dict(data.get("screening_config", {})),
        )


@dataclass
class ResultsConfig:
    """Tab 5 configuration: operating point, scan grid, and parallel execution."""

    T0: float = 8.0
    I_bias: float = 100.0e-6
    scan_bounds: tuple[float, float, float, float] | None = None
    dx_scan: float = 0.5e-6
    dy_scan: float = 0.5e-6
    warm_start: bool = True
    n_jobs: int = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["scan_bounds"] = list(self.scan_bounds) if self.scan_bounds is not None else None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResultsConfig:
        sb = data.get("scan_bounds")
        scan_bounds = (
            (float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])) if sb is not None else None
        )
        return cls(
            T0=float(data.get("T0", 8.0)),
            I_bias=float(data.get("I_bias", 100.0e-6)),
            scan_bounds=scan_bounds,
            dx_scan=float(data.get("dx_scan", 0.5e-6)),
            dy_scan=float(data.get("dy_scan", 0.5e-6)),
            warm_start=bool(data.get("warm_start", True)),
            n_jobs=int(data.get("n_jobs", 1)),
        )


@dataclass
class UnitPreferences:
    """Global GUI display unit preferences (physics engine always runs in SI)."""

    length_unit: Literal["um", "nm"] = "um"
    current_unit: Literal["uA", "mA", "A"] = "uA"
    voltage_unit: Literal["uV", "mV", "V"] = "mV"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UnitPreferences:
        return cls(
            length_unit=data.get("length_unit", "um"),
            current_unit=data.get("current_unit", "uA"),
            voltage_unit=data.get("voltage_unit", "mV"),
        )


@dataclass
class UIState:
    """Window layout and UI-only view/control settings across all 5 tabs."""

    active_tab_index: int = 0
    window_geometry_b64: str = ""
    window_maximized: bool = False
    splitter_sizes: dict[str, list[int]] = field(default_factory=dict)

    # Tab 1 (Sample)
    sample_show_raster: bool = True
    sample_show_grid: bool = False
    sample_roi_drag: bool = True

    # Tab 2 (Materials)
    materials_selected_row: int = 0
    materials_map_key: str = "layer_id"

    # Tab 4 (Measurement)
    measurement_tool: str = "pick_src_seg"
    measurement_solver_preset: str = "default"
    measurement_adv_expanded: bool = True

    # Tab 5 (Results)
    results_spot_x_L: float = 0.0
    results_spot_y_L: float = 0.0
    results_left_view: str = "dual_js_jn"
    results_vector_overlay: str = "none"
    results_right_qty: str = "delta_V"
    results_cmap: str = "magma"
    results_auto_scale: bool = True
    results_vmin: float = 0.0
    results_vmax: float = 1.0
    results_outline: bool = True
    results_sweep_target: str = "T0"
    results_sweep_start: float = 7.0
    results_sweep_stop: float = 9.0
    results_sweep_steps: int = 4
    results_frame_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["splitter_sizes"] = {k: [int(x) for x in v] for k, v in self.splitter_sizes.items()}
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UIState:
        raw_split = data.get("splitter_sizes", {})
        splitters = {
            str(k): [int(x) for x in v]
            for k, v in raw_split.items()
            if isinstance(v, (list, tuple))
        }
        return cls(
            active_tab_index=int(data.get("active_tab_index", 0)),
            window_geometry_b64=str(data.get("window_geometry_b64", "")),
            window_maximized=bool(data.get("window_maximized", False)),
            splitter_sizes=splitters,
            sample_show_raster=bool(data.get("sample_show_raster", True)),
            sample_show_grid=bool(data.get("sample_show_grid", False)),
            sample_roi_drag=bool(data.get("sample_roi_drag", True)),
            materials_selected_row=int(data.get("materials_selected_row", 0)),
            materials_map_key=str(data.get("materials_map_key", "layer_id")),
            measurement_tool=str(data.get("measurement_tool", "pick_src_seg")),
            measurement_solver_preset=str(data.get("measurement_solver_preset", "default")),
            measurement_adv_expanded=bool(data.get("measurement_adv_expanded", True)),
            results_spot_x_L=float(data.get("results_spot_x_L", 0.0)),
            results_spot_y_L=float(data.get("results_spot_y_L", 0.0)),
            results_left_view=str(data.get("results_left_view", "dual_js_jn")),
            results_vector_overlay=str(data.get("results_vector_overlay", "none")),
            results_right_qty=str(data.get("results_right_qty", "delta_V")),
            results_cmap=str(data.get("results_cmap", "magma")),
            results_auto_scale=bool(data.get("results_auto_scale", True)),
            results_vmin=float(data.get("results_vmin", 0.0)),
            results_vmax=float(data.get("results_vmax", 1.0)),
            results_outline=bool(data.get("results_outline", True)),
            results_sweep_target=str(data.get("results_sweep_target", "T0")),
            results_sweep_start=float(data.get("results_sweep_start", 7.0)),
            results_sweep_stop=float(data.get("results_sweep_stop", 9.0)),
            results_sweep_steps=int(data.get("results_sweep_steps", 4)),
            results_frame_index=int(data.get("results_frame_index", 0)),
        )


_SIM_RESULT_ARRAY_FIELDS = (
    "T",
    "phi",
    "Ex",
    "Ey",
    "E_mag",
    "Jx",
    "Jy",
    "J_mag",
    "Jsx",
    "Jsy",
    "Js_mag",
    "Jnx",
    "Jny",
    "Jn_mag",
    "dissipation",
)


def _is_json_scalar_or_container(val: Any) -> bool:
    if val is None or isinstance(val, (bool, int, float, str)):
        return True
    if isinstance(val, list):
        return all(_is_json_scalar_or_container(x) for x in val)
    if isinstance(val, dict):
        return all(isinstance(k, str) and _is_json_scalar_or_container(v) for k, v in val.items())
    return False


def _serialize_sim_result(
    res: SimulationResult, prefix: str, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    for fname in _SIM_RESULT_ARRAY_FIELDS:
        arrays[f"{prefix}__{fname}"] = np.asarray(getattr(res, fname), dtype=np.float64)

    meta_json: dict[str, Any] = {}
    meta_array_keys: list[str] = []
    for k, v in res.meta.items():
        if isinstance(v, np.ndarray):
            arrays[f"{prefix}__meta__{k}"] = np.asarray(v)
            meta_array_keys.append(str(k))
        elif _is_json_scalar_or_container(v):
            meta_json[str(k)] = v

    return {
        "x_L": float(res.x_L) if res.x_L is not None else None,
        "y_L": float(res.y_L) if res.y_L is not None else None,
        "T0": float(res.T0),
        "bias_mode": res.bias_mode,
        "bias_value": float(res.bias_value),
        "I_total": float(res.I_total),
        "V_source": float(res.V_source),
        "V_probes": float(res.V_probes),
        "probe_potentials": {str(k): float(v) for k, v in res.probe_potentials.items()},
        "convergence": {
            "converged": bool(res.convergence.converged),
            "iterations": int(res.convergence.iterations),
            "residual_abs": float(res.convergence.residual_abs),
            "residual_rel": float(res.convergence.residual_rel),
            "step_norm": float(res.convergence.step_norm),
            "energy": float(res.convergence.energy),
            "continuation_stages": int(res.convergence.continuation_stages),
            "used_warm_start": bool(res.convergence.used_warm_start),
            "message": str(res.convergence.message),
        },
        "meta_json": meta_json,
        "meta_array_keys": meta_array_keys,
    }


def _deserialize_sim_result(
    meta: dict[str, Any], prefix: str, arrays: dict[str, np.ndarray]
) -> SimulationResult | None:
    if not all(f"{prefix}__{f}" in arrays for f in _SIM_RESULT_ARRAY_FIELDS):
        return None
    conv_d = meta.get("convergence", {})
    conv = ConvergenceInfo(
        converged=bool(conv_d.get("converged", False)),
        iterations=int(conv_d.get("iterations", 0)),
        residual_abs=float(conv_d.get("residual_abs", math.nan)),
        residual_rel=float(conv_d.get("residual_rel", math.nan)),
        step_norm=float(conv_d.get("step_norm", math.nan)),
        energy=float(conv_d.get("energy", math.nan)),
        continuation_stages=int(conv_d.get("continuation_stages", 1)),
        used_warm_start=bool(conv_d.get("used_warm_start", False)),
        message=str(conv_d.get("message", "")),
    )
    res_meta: dict[str, object] = dict(meta.get("meta_json", {}))
    for k in meta.get("meta_array_keys", []):
        arr_key = f"{prefix}__meta__{k}"
        if arr_key in arrays:
            res_meta[str(k)] = np.array(arrays[arr_key])

    arr_kwargs = {
        fname: np.array(arrays[f"{prefix}__{fname}"], dtype=np.float64)
        for fname in _SIM_RESULT_ARRAY_FIELDS
    }
    return SimulationResult(
        x_L=float(meta["x_L"]) if meta.get("x_L") is not None else None,
        y_L=float(meta["y_L"]) if meta.get("y_L") is not None else None,
        T0=float(meta.get("T0", 0.0)),
        bias_mode=meta.get("bias_mode", "current_equipotential"),
        bias_value=float(meta.get("bias_value", 0.0)),
        I_total=float(meta.get("I_total", 0.0)),
        V_source=float(meta.get("V_source", 0.0)),
        V_probes=float(meta.get("V_probes", 0.0)),
        probe_potentials={str(k): float(v) for k, v in meta.get("probe_potentials", {}).items()},
        convergence=conv,
        meta=res_meta,
        **arr_kwargs,
    )


def _serialize_scan_result(
    res: ScanResult | LockInScanResult, prefix: str, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    arrays[f"{prefix}__x_positions"] = np.asarray(res.x_positions, dtype=np.float64)
    arrays[f"{prefix}__y_positions"] = np.asarray(res.y_positions, dtype=np.float64)
    arrays[f"{prefix}__converged_map"] = np.asarray(res.converged_map, dtype=np.bool_)
    if isinstance(res, LockInScanResult):
        arrays[f"{prefix}__V_lockin_map"] = np.asarray(res.V_lockin_map, dtype=np.float64)
        arrays[f"{prefix}__V_dc_map"] = np.asarray(res.V_dc_map, dtype=np.float64)
        return {
            "type": "LockInScanResult",
            "modulation": res.modulation,
            "convention": res.convention,
            "harmonic": int(res.harmonic),
        }
    arrays[f"{prefix}__V_map"] = np.asarray(res.V_map, dtype=np.float64)
    arrays[f"{prefix}__delta_V_map"] = np.asarray(res.delta_V_map, dtype=np.float64)
    arrays[f"{prefix}__V_source_map"] = np.asarray(res.V_source_map, dtype=np.float64)
    arrays[f"{prefix}__I_total_map"] = np.asarray(res.I_total_map, dtype=np.float64)
    arrays[f"{prefix}__max_T_map"] = np.asarray(res.max_T_map, dtype=np.float64)
    return {
        "type": "ScanResult",
        "V_dark": float(res.V_dark),
    }


def _deserialize_scan_result(
    meta: dict[str, Any], prefix: str, arrays: dict[str, np.ndarray]
) -> ScanResult | LockInScanResult | None:
    if (
        f"{prefix}__x_positions" not in arrays
        or f"{prefix}__y_positions" not in arrays
        or f"{prefix}__converged_map" not in arrays
    ):
        return None
    kind = meta.get("type")
    xs = np.array(arrays[f"{prefix}__x_positions"], dtype=np.float64)
    ys = np.array(arrays[f"{prefix}__y_positions"], dtype=np.float64)
    conv = np.array(arrays[f"{prefix}__converged_map"], dtype=bool)
    if kind == "LockInScanResult":
        req = (f"{prefix}__V_lockin_map", f"{prefix}__V_dc_map")
        if not all(k in arrays for k in req):
            return None
        return LockInScanResult(
            x_positions=xs,
            y_positions=ys,
            V_lockin_map=np.array(arrays[f"{prefix}__V_lockin_map"], dtype=np.float64),
            V_dc_map=np.array(arrays[f"{prefix}__V_dc_map"], dtype=np.float64),
            converged_map=conv,
            modulation=meta.get("modulation", "chopped"),
            convention=meta.get("convention", "fundamental_rms"),
            harmonic=int(meta.get("harmonic", 1)),
        )
    if kind == "ScanResult":
        req = (
            f"{prefix}__V_map",
            f"{prefix}__delta_V_map",
            f"{prefix}__V_source_map",
            f"{prefix}__I_total_map",
            f"{prefix}__max_T_map",
        )
        if not all(k in arrays for k in req):
            return None
        return ScanResult(
            x_positions=xs,
            y_positions=ys,
            V_map=np.array(arrays[f"{prefix}__V_map"], dtype=np.float64),
            V_dark=float(meta.get("V_dark", 0.0)),
            delta_V_map=np.array(arrays[f"{prefix}__delta_V_map"], dtype=np.float64),
            V_source_map=np.array(arrays[f"{prefix}__V_source_map"], dtype=np.float64),
            I_total_map=np.array(arrays[f"{prefix}__I_total_map"], dtype=np.float64),
            max_T_map=np.array(arrays[f"{prefix}__max_T_map"], dtype=np.float64),
            converged_map=conv,
        )
    return None


@dataclass
class ComputedResultsState:
    """Computed spot, scan, and 2D sweep outputs persisted in JSON + NPZ."""

    spot_result: SimulationResult | None = None
    spot_dark_result: SimulationResult | None = None
    scan_result: ScanResult | LockInScanResult | None = None
    sweep_frames: list[ScanResult | LockInScanResult] = field(default_factory=list)
    sweep_values: NDArray[np.float64] | None = None
    sweep_param_name: str = ""
    sweep_stack: NDArray[np.float64] | None = None

    def clear(self) -> None:
        self.spot_result = None
        self.spot_dark_result = None
        self.scan_result = None
        self.sweep_frames = []
        self.sweep_values = None
        self.sweep_param_name = ""
        self.sweep_stack = None

    def serialize(self, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "spot_result": (
                _serialize_sim_result(self.spot_result, "res_spot", arrays)
                if self.spot_result is not None
                else None
            ),
            "spot_dark_result": (
                _serialize_sim_result(self.spot_dark_result, "res_spot_dark", arrays)
                if self.spot_dark_result is not None
                else None
            ),
            "scan_result": (
                _serialize_scan_result(self.scan_result, "res_scan", arrays)
                if self.scan_result is not None
                else None
            ),
            "sweep_param_name": str(self.sweep_param_name),
            "sweep_frames": [
                _serialize_scan_result(fr, f"res_sweep_{i}", arrays)
                for i, fr in enumerate(self.sweep_frames)
            ],
        }
        if self.sweep_values is not None:
            arrays["res_sweep_values"] = np.asarray(self.sweep_values, dtype=np.float64)
        if self.sweep_stack is not None:
            arrays["res_sweep_stack"] = np.asarray(self.sweep_stack, dtype=np.float64)
        return out

    @classmethod
    def deserialize(
        cls, data: dict[str, Any] | None, arrays: dict[str, np.ndarray]
    ) -> ComputedResultsState:
        if not data:
            return cls()
        spot_m = data.get("spot_result")
        dark_m = data.get("spot_dark_result")
        scan_m = data.get("scan_result")
        frames: list[ScanResult | LockInScanResult] = []
        for idx, fm in enumerate(data.get("sweep_frames", [])):
            if isinstance(fm, dict):
                fr = _deserialize_scan_result(fm, f"res_sweep_{idx}", arrays)
                if fr is not None:
                    frames.append(fr)
        return cls(
            spot_result=(
                _deserialize_sim_result(spot_m, "res_spot", arrays)
                if isinstance(spot_m, dict)
                else None
            ),
            spot_dark_result=(
                _deserialize_sim_result(dark_m, "res_spot_dark", arrays)
                if isinstance(dark_m, dict)
                else None
            ),
            scan_result=(
                _deserialize_scan_result(scan_m, "res_scan", arrays)
                if isinstance(scan_m, dict)
                else None
            ),
            sweep_frames=frames,
            sweep_values=(
                np.array(arrays["res_sweep_values"], dtype=np.float64)
                if "res_sweep_values" in arrays
                else None
            ),
            sweep_param_name=str(data.get("sweep_param_name", "")),
            sweep_stack=(
                np.array(arrays["res_sweep_stack"], dtype=np.float64)
                if "res_sweep_stack" in arrays
                else None
            ),
        )


@dataclass
class ProjectState:
    """Top-level project state spanning all 5 GUI tabs, validation state, and persistence."""

    sample: SampleConfig = field(default_factory=SampleConfig)
    layer_materials: dict[str, LayerMaterialConfig] = field(
        default_factory=lambda: {"0:0": LayerMaterialConfig.from_preset("nbn", (0, 0))}
    )
    laser: LaserConfig = field(default_factory=LaserConfig)
    measurement: MeasurementConfig = field(default_factory=MeasurementConfig)
    results: ResultsConfig = field(default_factory=ResultsConfig)
    units: UnitPreferences = field(default_factory=UnitPreferences)
    ui: UIState = field(default_factory=UIState)
    computed_results: ComputedResultsState = field(default_factory=ComputedResultsState)
    project_path: str | None = None
    custom_presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    dirty: bool = False
    stale_flags: dict[str, bool] = field(
        default_factory=lambda: {
            "sample": False,
            "materials": False,
            "laser": False,
            "measurement": False,
            "results": False,
        }
    )
    validation_errors: list[str] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)
    # Optional cached raster arrays and flattened polygons persisted to companion NPZ
    cached_x_nodes: NDArray[np.float64] | None = None
    cached_y_nodes: NDArray[np.float64] | None = None
    cached_mask: NDArray[np.bool_] | None = None
    cached_layer_id_grid: NDArray[np.int32] | None = None
    cached_polygons_by_layer: dict[tuple[int, int], list[NDArray[np.float64]]] | None = None

    def get_or_create_layer_material(
        self, layer_key: tuple[int, int], default_preset: str = "nbn"
    ) -> LayerMaterialConfig:
        k_str = _layer_key_to_str(layer_key)
        if k_str not in self.layer_materials:
            self.layer_materials[k_str] = LayerMaterialConfig.from_preset(
                default_preset, layer_key=layer_key, custom_presets=self.custom_presets
            )
        return self.layer_materials[k_str]

    def mark_dirty(self, source_tab: str = "sample") -> None:
        self.dirty = True
        order = ("sample", "materials", "laser", "measurement", "results")
        if source_tab in order:
            idx = order.index(source_tab)
            for tab in order[idx:]:
                self.stale_flags[tab] = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": 2,
            "project_path": self.project_path,
            "sample": self.sample.to_dict(),
            "layer_materials": {k: v.to_dict() for k, v in self.layer_materials.items()},
            "laser": self.laser.to_dict(),
            "measurement": self.measurement.to_dict(),
            "results": self.results.to_dict(),
            "units": self.units.to_dict(),
            "ui": self.ui.to_dict(),
            "custom_presets": self.custom_presets,
            "dirty": bool(self.dirty),
            "stale_flags": dict(self.stale_flags),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        arrays: dict[str, np.ndarray] | None = None,
    ) -> ProjectState:
        arr = arrays or {}
        src_mask = arr.get("source_nodes_mask")
        drn_mask = arr.get("drain_nodes_mask")
        layer_mats = {
            k: LayerMaterialConfig.from_dict(v)
            for k, v in data.get("layer_materials", {}).items()
        }
        if not layer_mats:
            layer_mats = {"0:0": LayerMaterialConfig.from_preset("nbn", (0, 0))}
        custom_presets = dict(data.get("custom_presets", {}))
        for lm in layer_mats.values():
            lm.refresh_custom_flag(custom_presets)

        cached_polys: dict[tuple[int, int], list[NDArray[np.float64]]] | None = None
        if "polygons_manifest" in data:
            cached_polys = {}
            all_coords = arr.get("poly_all_coords")
            offset = 0
            for entry in data.get("polygons_manifest", []):
                lk = _str_to_layer_key(str(entry["key"]))
                poly_list: list[NDArray[np.float64]] = []
                for cnt in entry.get("counts", []):
                    c = int(cnt)
                    if all_coords is not None and offset + c <= all_coords.shape[0]:
                        poly_list.append(np.array(all_coords[offset : offset + c], dtype=np.float64))
                    offset += c
                cached_polys[lk] = poly_list

        return cls(
            sample=SampleConfig.from_dict(data.get("sample", {})),
            layer_materials=layer_mats,
            laser=LaserConfig.from_dict(data.get("laser", {})),
            measurement=MeasurementConfig.from_dict(
                data.get("measurement", {}),
                source_mask=src_mask.astype(bool) if src_mask is not None else None,
                drain_mask=drn_mask.astype(bool) if drn_mask is not None else None,
            ),
            results=ResultsConfig.from_dict(data.get("results", {})),
            units=UnitPreferences.from_dict(data.get("units", {})),
            ui=UIState.from_dict(data.get("ui", {})),
            computed_results=ComputedResultsState.deserialize(
                data.get("computed_results"), arr
            ),
            project_path=(
                str(data["project_path"]) if data.get("project_path") is not None else None
            ),
            custom_presets=custom_presets,
            dirty=bool(data.get("dirty", False)),
            stale_flags=dict(
                data.get(
                    "stale_flags",
                    {
                        "sample": False,
                        "materials": False,
                        "laser": False,
                        "measurement": False,
                        "results": False,
                    },
                )
            ),
            cached_x_nodes=np.array(arr["cached_x_nodes"], dtype=np.float64)
            if "cached_x_nodes" in arr
            else None,
            cached_y_nodes=np.array(arr["cached_y_nodes"], dtype=np.float64)
            if "cached_y_nodes" in arr
            else None,
            cached_mask=arr["cached_mask"].astype(bool) if "cached_mask" in arr else None,
            cached_layer_id_grid=(
                arr["cached_layer_id_grid"].astype(np.int32)
                if "cached_layer_id_grid" in arr
                else None
            ),
            cached_polygons_by_layer=cached_polys,
        )


def default_session_dir() -> Path:
    """Return user app configuration directory for automatic session recovery."""
    override = os.environ.get("SLM_SIM_CONFIG_DIR")
    if override:
        return Path(override)
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        root = Path(base) if base else (Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME")
        root = Path(base) if base else (Path.home() / ".config")
    return root / "slm_sim"


def session_project_path(session_dir: str | Path | None = None) -> Path:
    """Return the path of the automatic last-session `.slm.json` file."""
    base = Path(session_dir) if session_dir is not None else default_session_dir()
    return base / "last_session.slm.json"


def _companion_npz_path(json_path: Path) -> Path:
    name = json_path.name
    if name.endswith(".slm.json"):
        return json_path.with_name(name[: -len(".slm.json")] + ".slm.npz")
    return json_path.with_suffix(".npz")


def save_project(
    state: ProjectState,
    path: str | Path,
    *,
    clear_dirty: bool = True,
    is_session: bool = False,
) -> tuple[Path, Path]:
    """Save `ProjectState` as JSON + companion NPZ array bundle."""
    json_path = Path(path)
    if json_path.suffix.lower() != ".json":
        json_path = json_path.with_suffix(".slm.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = _companion_npz_path(json_path)

    if clear_dirty:
        state.dirty = False
    if not is_session:
        state.project_path = str(json_path)

    payload = state.to_dict()
    payload["is_session"] = bool(is_session)
    arrays: dict[str, np.ndarray] = {}
    if state.measurement.source_terminal.nodes_mask is not None:
        arrays["source_nodes_mask"] = np.asarray(
            state.measurement.source_terminal.nodes_mask, dtype=np.bool_
        )
    if state.measurement.drain_terminal.nodes_mask is not None:
        arrays["drain_nodes_mask"] = np.asarray(
            state.measurement.drain_terminal.nodes_mask, dtype=np.bool_
        )
    if state.cached_x_nodes is not None:
        arrays["cached_x_nodes"] = np.asarray(state.cached_x_nodes, dtype=np.float64)
    if state.cached_y_nodes is not None:
        arrays["cached_y_nodes"] = np.asarray(state.cached_y_nodes, dtype=np.float64)
    if state.cached_mask is not None:
        arrays["cached_mask"] = np.asarray(state.cached_mask, dtype=np.bool_)
    if state.cached_layer_id_grid is not None:
        arrays["cached_layer_id_grid"] = np.asarray(state.cached_layer_id_grid, dtype=np.int32)

    if state.cached_polygons_by_layer is not None:
        poly_manifest: list[dict[str, Any]] = []
        poly_chunks: list[NDArray[np.float64]] = []
        for lkey in sorted(state.cached_polygons_by_layer.keys()):
            counts: list[int] = []
            for poly in state.cached_polygons_by_layer[lkey]:
                arr_p = np.asarray(poly, dtype=np.float64)
                if arr_p.ndim == 2 and arr_p.shape[1] == 2 and arr_p.shape[0] > 0:
                    counts.append(int(arr_p.shape[0]))
                    poly_chunks.append(arr_p)
            poly_manifest.append({"key": _layer_key_to_str(lkey), "counts": counts})
        payload["polygons_manifest"] = poly_manifest
        if poly_chunks:
            arrays["poly_all_coords"] = np.concatenate(poly_chunks, axis=0)

    payload["computed_results"] = state.computed_results.serialize(arrays)

    if arrays:
        np.savez_compressed(npz_path, **arrays)
        payload["npz_companion"] = npz_path.name
    else:
        payload["npz_companion"] = None
        if npz_path.exists():
            npz_path.unlink()

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return json_path, npz_path


def load_project(path: str | Path) -> ProjectState:
    """Load `ProjectState` from JSON + companion NPZ (if present)."""
    json_path = Path(path)
    if not json_path.is_file():
        raise FileNotFoundError(f"Project file not found: {json_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    comp_name = data.get("npz_companion")
    if comp_name:
        npz_path = json_path.parent / str(comp_name)
    else:
        npz_path = _companion_npz_path(json_path)
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as npz_data:
            arrays = {k: npz_data[k] for k in npz_data.files}
    state = ProjectState.from_dict(data, arrays=arrays)
    if not data.get("is_session", False):
        state.project_path = str(json_path)
        state.dirty = False
    return state
