"""SI-unit-aware Qt input widgets for lengths, currents, voltages, and scientific numbers."""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDoubleSpinBox, QLineEdit, QWidget

_UNIT_TABLE: dict[str, tuple[float, str]] = {
    "m": (1.0, "m"),
    "um": (1.0e6, "um"),
    "nm": (1.0e9, "nm"),
    "A": (1.0, "A"),
    "mA": (1.0e3, "mA"),
    "uA": (1.0e6, "uA"),
    "V": (1.0, "V"),
    "mV": (1.0e3, "mV"),
    "uV": (1.0e6, "uV"),
}


def unit_scale_and_label(unit: str) -> tuple[float, str]:
    """Return `(multiplier_from_SI, display_label)` for a unit key."""
    if unit not in _UNIT_TABLE:
        raise ValueError(f"Unsupported unit {unit!r}.")
    return _UNIT_TABLE[unit]


class _ScaledSISpinBox(QDoubleSpinBox):
    """QDoubleSpinBox storing internal SI value while displaying scaled unit."""

    siValueChanged = Signal(float)

    def __init__(
        self,
        unit: str,
        *,
        si_min: float = -1e6,
        si_max: float = 1e6,
        decimals: int = 4,
        si_step: float = 1e-6,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._unit = unit
        self._scale, label = unit_scale_and_label(unit)
        self._si_min = float(si_min)
        self._si_max = float(si_max)
        self._si_val = 0.0
        self.setDecimals(decimals)
        self.setSuffix(f" {label}")
        self._sync_bounds()
        self.setSingleStep(si_step * self._scale)
        self.valueChanged.connect(self._on_display_changed)

    def _sync_bounds(self) -> None:
        self.setRange(self._si_min * self._scale, self._si_max * self._scale)

    def _on_display_changed(self, disp_val: float) -> None:
        self._si_val = float(disp_val) / self._scale
        self.siValueChanged.emit(self._si_val)

    def si_value(self) -> float:
        return self._si_val

    def set_si_value(self, val_si: float) -> None:
        self._si_val = float(val_si)
        self.blockSignals(True)
        self.setValue(self._si_val * self._scale)
        self.blockSignals(False)

    def set_display_unit(self, unit: str) -> None:
        if unit == self._unit:
            return
        cur_si = self._si_val
        step_si = self.singleStep() / self._scale
        self._unit = unit
        self._scale, label = unit_scale_and_label(unit)
        self.blockSignals(True)
        self.setSuffix(f" {label}")
        self._sync_bounds()
        self.setSingleStep(step_si * self._scale)
        self.setValue(cur_si * self._scale)
        self.blockSignals(False)


class LengthSpinBox(_ScaledSISpinBox):
    """SI meter spinbox displaying `um` or `nm`."""

    def __init__(
        self,
        unit: str = "um",
        *,
        si_min: float = -1e-2,
        si_max: float = 1e-2,
        decimals: int = 3,
        si_step: float = 0.1e-6,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            unit,
            si_min=si_min,
            si_max=si_max,
            decimals=decimals,
            si_step=si_step,
            parent=parent,
        )


class CurrentSpinBox(_ScaledSISpinBox):
    """SI Ampere spinbox displaying `uA`, `mA`, or `A`."""

    def __init__(
        self,
        unit: str = "uA",
        *,
        si_min: float = -10.0,
        si_max: float = 10.0,
        decimals: int = 3,
        si_step: float = 10e-6,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            unit,
            si_min=si_min,
            si_max=si_max,
            decimals=decimals,
            si_step=si_step,
            parent=parent,
        )


class VoltageSpinBox(_ScaledSISpinBox):
    """SI Volt spinbox displaying `uV`, `mV`, or `V`."""

    def __init__(
        self,
        unit: str = "mV",
        *,
        si_min: float = -100.0,
        si_max: float = 100.0,
        decimals: int = 4,
        si_step: float = 0.1e-3,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            unit,
            si_min=si_min,
            si_max=si_max,
            decimals=decimals,
            si_step=si_step,
            parent=parent,
        )


class ScientificDoubleSpinBox(QLineEdit):
    """Compact float line-edit supporting scientific notation (e.g. `1.0e10`, `1e-6`)."""

    valueChanged = Signal(float)

    def __init__(
        self,
        value: float = 0.0,
        *,
        min_value: float = -math.inf,
        max_value: float = math.inf,
        fmt: str = ".4g",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(min_value)
        self._max = float(max_value)
        self._fmt = fmt
        self._value = float(value)
        self.setText(format(self._value, self._fmt))
        self.editingFinished.connect(self._commit_text)

    def value(self) -> float:
        return self._value

    def commit_if_modified(self) -> None:
        """Commit pending text edits if the line edit was modified by the user."""
        if self.isModified():
            self._commit_text()

    def setValue(self, val: float) -> None:
        v = float(val)
        if not math.isfinite(v):
            return
        v = min(max(v, self._min), self._max)
        self._value = v
        self.blockSignals(True)
        self.setText(format(v, self._fmt))
        self.blockSignals(False)

    def _commit_text(self) -> None:
        raw = self.text().strip()
        try:
            v = float(raw)
            if not math.isfinite(v) or v < self._min or v > self._max:
                raise ValueError("Out of bounds")
        except ValueError:
            self.blockSignals(True)
            self.setText(format(self._value, self._fmt))
            self.blockSignals(False)
            return
        if not math.isclose(v, self._value, rel_tol=1e-12, abs_tol=0.0):
            self._value = v
            self.valueChanged.emit(self._value)
        self.blockSignals(True)
        self.setText(format(self._value, self._fmt))
        self.blockSignals(False)
