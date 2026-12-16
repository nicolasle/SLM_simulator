"""Tab 3: Laser Beam Profile, Width Conversions, Optical Heating, and Preview."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..builder import build_thermal_model, compute_sample_grid, convert_beam_width
from ..widgets import LengthSpinBox, MplCanvas, unit_scale_and_label
from .base import AppContext, BaseTab


class LaserTab(BaseTab):
    """Tab 3: Laser profile, width convention conversions, amplitude mode, and 2D/1D T preview."""

    tab_key = "laser"

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._updating_ui = False

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter = self.splitter
        root = QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.addWidget(splitter)

        left_scroll = QScrollArea(splitter)
        left_scroll.setWidgetResizable(True)
        left_panel = QWidget(left_scroll)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(8)
        left_scroll.setWidget(left_panel)

        u_len = self.ctx.state.units.length_unit

        # 1) Beam Profile & Width
        beam_group = QGroupBox("Beam Profile & Spatial Width", left_panel)
        beam_form = QFormLayout(beam_group)
        self.beam_combo = QComboBox(beam_group)
        self.beam_combo.addItem("Gaussian", "gaussian")
        self.beam_combo.addItem("Lorentzian", "lorentzian")
        self.beam_combo.addItem("Uniform (Full Sample)", "uniform")

        self.width_conv_combo = QComboBox(beam_group)
        self.width_conv_combo.addItem("FWHM", "fwhm")
        self.width_conv_combo.addItem("1/e^2 Diameter", "1e2_diameter")
        self.width_conv_combo.addItem("HWHM", "hwhm")
        self.width_conv_combo.addItem("Sigma", "sigma")

        self.width_spin = LengthSpinBox(u_len, si_min=1e-9, si_max=1e-3, decimals=4, si_step=0.1e-6)
        self.equiv_widths_label = QLabel("—", beam_group)
        self.equiv_widths_label.setWordWrap(True)

        self.beam_combo.currentIndexChanged.connect(self._on_controls_changed)
        self.width_conv_combo.currentIndexChanged.connect(self._on_convention_changed)
        self.width_spin.siValueChanged.connect(self._on_controls_changed)

        beam_form.addRow("Profile:", self.beam_combo)
        beam_form.addRow("Width convention:", self.width_conv_combo)
        beam_form.addRow("Width value:", self.width_spin)
        beam_form.addRow("Equivalents:", self.equiv_widths_label)
        left_layout.addWidget(beam_group)

        # 2) Heating Amplitude Mode
        amp_group = QGroupBox("Thermal Amplitude", left_panel)
        amp_layout = QVBoxLayout(amp_group)
        self.amp_direct_rb = QRadioButton("Direct Delta T_max [K]", amp_group)
        self.amp_power_rb = QRadioButton("Optical Power [mW] x Coupling [K/mW]", amp_group)
        self.amp_direct_rb.toggled.connect(self._on_controls_changed)

        amp_form = QFormLayout()
        self.dt_max_spin = QDoubleSpinBox(amp_group)
        self.dt_max_spin.setRange(-200.0, 500.0)
        self.dt_max_spin.setDecimals(4)
        self.dt_max_spin.setSuffix(" K")

        self.p_opt_spin = QDoubleSpinBox(amp_group)
        self.p_opt_spin.setRange(0.0, 1e5)
        self.p_opt_spin.setDecimals(4)
        self.p_opt_spin.setSuffix(" mW")

        self.eta_th_spin = QDoubleSpinBox(amp_group)
        self.eta_th_spin.setRange(0.0, 1e4)
        self.eta_th_spin.setDecimals(4)
        self.eta_th_spin.setSuffix(" K/mW")

        self.eff_dt_label = QLabel("—", amp_group)

        for sp in (self.dt_max_spin, self.p_opt_spin, self.eta_th_spin):
            sp.valueChanged.connect(self._on_controls_changed)

        amp_form.addRow("Delta T_max:", self.dt_max_spin)
        amp_form.addRow("Optical Power P_opt:", self.p_opt_spin)
        amp_form.addRow("Coupling eta_th:", self.eta_th_spin)
        amp_form.addRow("Effective Delta T_max:", self.eff_dt_label)
        amp_layout.addWidget(self.amp_direct_rb)
        amp_layout.addWidget(self.amp_power_rb)
        amp_layout.addLayout(amp_form)
        left_layout.addWidget(amp_group)

        # 3) Preview Spot & Bath Temperature
        prev_group = QGroupBox("Preview Laser Spot & Bath T0", left_panel)
        prev_form = QFormLayout(prev_group)
        self.preview_x_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.25e-6)
        self.preview_y_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.25e-6)
        self.preview_t0_spin = QDoubleSpinBox(prev_group)
        self.preview_t0_spin.setRange(0.01, 400.0)
        self.preview_t0_spin.setDecimals(4)
        self.preview_t0_spin.setSuffix(" K")

        self.preview_x_spin.siValueChanged.connect(self._on_controls_changed)
        self.preview_y_spin.siValueChanged.connect(self._on_controls_changed)
        self.preview_t0_spin.valueChanged.connect(self._on_controls_changed)

        prev_form.addRow("Preview x_L:", self.preview_x_spin)
        prev_form.addRow("Preview y_L:", self.preview_y_spin)
        prev_form.addRow("Preview T0:", self.preview_t0_spin)
        left_layout.addWidget(prev_group)
        left_layout.addStretch(1)

        # Right canvas: 2D T(x,y) + 1D radial profile T(r)
        right_panel = QWidget(splitter)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Tip: Click or drag on the 2D temperature map to move the preview laser center (x_L, y_L).", right_panel)
        right_layout.addWidget(hint)
        self.canvas = MplCanvas(right_panel, figsize=(6.5, 6.2))
        self.canvas.set_interaction_mode("drag_spot")
        self.canvas.dragged.connect(self._on_canvas_spot_moved)
        self.canvas.clicked.connect(self._on_canvas_spot_moved)
        right_layout.addWidget(self.canvas, 1)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([410, 820])
        splitter.splitterMoved.connect(self._on_splitter_moved)

        self.refresh_from_state()

    def _on_convention_changed(self) -> None:
        if self._updating_ui:
            return
        lc = self.ctx.state.laser
        new_conv = str(self.width_conv_combo.currentData())
        old_conv = lc.width_convention
        try:
            converted = convert_beam_width(lc.width_value, old_conv, new_conv, lc.beam_type)  # type: ignore[arg-type]
        except ValueError:
            converted = lc.width_value
        lc.width_convention = new_conv  # type: ignore[assignment]
        lc.width_value = converted
        self._updating_ui = True
        self.width_spin.set_si_value(converted)
        self._updating_ui = False
        self._update_readouts_and_canvas()
        self.ctx.notify_change("laser")

    def _on_controls_changed(self) -> None:
        if self._updating_ui:
            return
        lc = self.ctx.state.laser
        lc.beam_type = str(self.beam_combo.currentData())  # type: ignore[assignment]
        lc.width_convention = str(self.width_conv_combo.currentData())  # type: ignore[assignment]
        lc.width_value = self.width_spin.si_value()
        lc.amplitude_mode = "delta_T_max" if self.amp_direct_rb.isChecked() else "optical_power"
        lc.delta_T_max = float(self.dt_max_spin.value())
        lc.optical_power_mW = float(self.p_opt_spin.value())
        lc.eta_th_K_per_mW = float(self.eta_th_spin.value())
        lc.preview_x_L = self.preview_x_spin.si_value()
        lc.preview_y_L = self.preview_y_spin.si_value()
        lc.preview_T0 = float(self.preview_t0_spin.value())

        self._sync_enable_states()
        self._update_readouts_and_canvas()
        self.ctx.notify_change("laser")

    def _on_canvas_spot_moved(self, x_disp: float, y_disp: float) -> None:
        scale, _ = unit_scale_and_label(self.ctx.state.units.length_unit)
        lc = self.ctx.state.laser
        lc.preview_x_L = x_disp / scale
        lc.preview_y_L = y_disp / scale
        self._updating_ui = True
        self.preview_x_spin.set_si_value(lc.preview_x_L)
        self.preview_y_spin.set_si_value(lc.preview_y_L)
        self._updating_ui = False
        self._update_readouts_and_canvas()
        self.ctx.notify_change("laser")

    def _sync_enable_states(self) -> None:
        lc = self.ctx.state.laser
        is_uniform = lc.beam_type == "uniform"
        self.width_conv_combo.setEnabled(not is_uniform)
        self.width_spin.setEnabled(not is_uniform)
        is_direct = lc.amplitude_mode == "delta_T_max"
        self.dt_max_spin.setEnabled(is_direct)
        self.p_opt_spin.setEnabled(not is_direct)
        self.eta_th_spin.setEnabled(not is_direct)

    def _on_splitter_moved(self) -> None:
        if not self._updating_ui:
            self.ctx.state.ui.splitter_sizes["laser"] = list(self.splitter.sizes())
            self.ctx.notify_ui_change()

    def flush_to_state(self) -> None:
        for sp in (
            self.width_spin,
            self.dt_max_spin,
            self.p_opt_spin,
            self.eta_th_spin,
            self.preview_x_spin,
            self.preview_y_spin,
            self.preview_t0_spin,
        ):
            if sp.lineEdit() is not None and sp.lineEdit().isModified():
                sp.interpretText()

        lc = self.ctx.state.laser
        lc.beam_type = str(self.beam_combo.currentData())  # type: ignore[assignment]
        lc.width_convention = str(self.width_conv_combo.currentData())  # type: ignore[assignment]
        lc.width_value = self.width_spin.si_value()
        lc.amplitude_mode = "delta_T_max" if self.amp_direct_rb.isChecked() else "optical_power"
        lc.delta_T_max = float(self.dt_max_spin.value())
        lc.optical_power_mW = float(self.p_opt_spin.value())
        lc.eta_th_K_per_mW = float(self.eta_th_spin.value())
        lc.preview_x_L = self.preview_x_spin.si_value()
        lc.preview_y_L = self.preview_y_spin.si_value()
        lc.preview_T0 = float(self.preview_t0_spin.value())
        self.ctx.state.ui.splitter_sizes["laser"] = list(self.splitter.sizes())

    def refresh_from_state(self) -> None:
        self._updating_ui = True
        try:
            lc = self.ctx.state.laser
            self.beam_combo.setCurrentIndex(max(0, self.beam_combo.findData(lc.beam_type)))
            self.width_conv_combo.setCurrentIndex(
                max(0, self.width_conv_combo.findData(lc.width_convention))
            )
            self.width_spin.set_si_value(lc.width_value)
            if lc.amplitude_mode == "delta_T_max":
                self.amp_direct_rb.setChecked(True)
            else:
                self.amp_power_rb.setChecked(True)
            self.dt_max_spin.setValue(lc.delta_T_max)
            self.p_opt_spin.setValue(lc.optical_power_mW)
            self.eta_th_spin.setValue(lc.eta_th_K_per_mW)
            self.preview_x_spin.set_si_value(lc.preview_x_L)
            self.preview_y_spin.set_si_value(lc.preview_y_L)
            self.preview_t0_spin.setValue(lc.preview_T0)
            self._sync_enable_states()
            sizes = self.ctx.state.ui.splitter_sizes.get("laser")
            if sizes and len(sizes) == 2 and sum(sizes) > 0:
                self.splitter.setSizes(sizes)
        finally:
            self._updating_ui = False
        self._update_readouts_and_canvas()

    def on_units_changed(self) -> None:
        u = self.ctx.state.units.length_unit
        self.canvas.set_coord_unit_label(u)
        for sp in (self.width_spin, self.preview_x_spin, self.preview_y_spin):
            sp.set_display_unit(u)
        self._update_readouts_and_canvas()

    def _update_readouts_and_canvas(self) -> None:
        lc = self.ctx.state.laser
        u = self.ctx.state.units.length_unit
        scale, ulabel = unit_scale_and_label(u)
        if lc.beam_type == "uniform":
            self.equiv_widths_label.setText("Uniform profile (spatially invariant)")
        else:
            try:
                fwhm = convert_beam_width(lc.width_value, lc.width_convention, "fwhm", lc.beam_type)
                d1e2 = convert_beam_width(lc.width_value, lc.width_convention, "1e2_diameter", lc.beam_type)
                hwhm = convert_beam_width(lc.width_value, lc.width_convention, "hwhm", lc.beam_type)
                sigma = convert_beam_width(lc.width_value, lc.width_convention, "sigma", lc.beam_type)
                self.equiv_widths_label.setText(
                    f"FWHM: {fwhm * scale:.3f} {ulabel} | 1/e^2 D: {d1e2 * scale:.3f} {ulabel}\n"
                    f"HWHM: {hwhm * scale:.3f} {ulabel} | sigma: {sigma * scale:.3f} {ulabel}"
                )
            except ValueError as exc:
                self.equiv_widths_label.setText(str(exc))

        self.eff_dt_label.setText(f"{lc.effective_delta_T_max:.4f} K")
        self._redraw_canvas()

    def _redraw_canvas(self) -> None:
        self.canvas.clear()
        gs = self.canvas.figure.add_gridspec(2, 1, height_ratios=[1.35, 1.0])
        ax_2d = self.canvas.figure.add_subplot(gs[0, 0])
        ax_1d = self.canvas.figure.add_subplot(gs[1, 0])

        u = self.ctx.state.units.length_unit
        scale, ulabel = unit_scale_and_label(u)
        lc = self.ctx.state.laser

        try:
            thermal = build_thermal_model(lc)
        except Exception as exc:
            ax_2d.text(0.5, 0.5, str(exc), ha="center", va="center", transform=ax_2d.transAxes)
            self.canvas.draw_idle()
            return

        # 2D temperature map over active sample grid
        r_max = 5.0e-6
        try:
            x_n, y_n, mask, _, active_cfgs, _ = compute_sample_grid(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            xc = 0.5 * (x_n[:-1] + x_n[1:])
            yc = 0.5 * (y_n[:-1] + y_n[1:])
            xg, yg = np.meshgrid(xc, yc, indexing="xy")
            T_grid = thermal(xg, yg, lc.preview_x_L, lc.preview_y_L, lc.preview_T0)
            T_masked = np.where(mask, T_grid, np.nan)
            mesh = ax_2d.pcolormesh(
                x_n * scale,
                y_n * scale,
                np.ma.masked_invalid(T_masked),
                shading="flat",
                cmap="inferno",
            )
            self.canvas.figure.colorbar(mesh, ax=ax_2d, label="T [K]")
            ax_2d.plot(
                lc.preview_x_L * scale,
                lc.preview_y_L * scale,
                marker="+",
                ms=10,
                mew=2.0,
                color="cyan",
                label="Laser center",
            )
            ax_2d.set_aspect("equal")
            ax_2d.set_title(
                f"2D Temperature T(x, y) at T0={lc.preview_T0:.2f} K, dT_max={lc.effective_delta_T_max:.2f} K"
            )
            ax_2d.set_xlabel(f"x [{ulabel}]")
            ax_2d.set_ylabel(f"y [{ulabel}]")
            ax_2d.legend(loc="upper right", fontsize=8)
            r_max = max(0.5 * float(x_n[-1] - x_n[0]), 2.0 * lc.width_value, 1.0e-6)
        except Exception as exc:
            active_cfgs = list(self.ctx.state.layer_materials.values())
            ax_2d.text(0.5, 0.5, f"Grid preview unavailable:\n{exc}", ha="center", va="center", transform=ax_2d.transAxes)

        # 1D radial profile T(r) with Tc markers
        r_arr = np.linspace(-r_max, r_max, 240)
        T_rad = thermal(r_arr, np.zeros_like(r_arr), 0.0, 0.0, lc.preview_T0)
        ax_1d.plot(r_arr * scale, T_rad, color="#c53030", lw=2.0, label="T(r)")
        seen_tc: set[str] = set()
        for lcfg in active_cfgs:
            if lcfg.Jc0 <= 0.0:
                continue
            lbl = f"{lcfg.display_name} Tc={lcfg.Tc:.2f} K"
            if lbl not in seen_tc:
                ax_1d.axhline(lcfg.Tc, linestyle="--", lw=1.2, label=lbl)
                seen_tc.add(lbl)
        ax_1d.axhline(lc.preview_T0, linestyle=":", color="gray", lw=1.0, label=f"T0={lc.preview_T0:.2f} K")
        ax_1d.set_xlabel(f"Radial offset r [{ulabel}]")
        ax_1d.set_ylabel("Temperature T [K]")
        ax_1d.set_title("1D Radial Temperature Profile vs Layer Tc")
        ax_1d.grid(True, alpha=0.3)
        ax_1d.legend(loc="best", fontsize=8)

        self.canvas.draw_idle()
