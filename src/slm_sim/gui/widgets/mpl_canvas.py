"""Interactive Matplotlib QtAgg canvas widget with click, drag, box ROI, and hover readout."""

from __future__ import annotations

from typing import Literal

import matplotlib
matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

InteractionMode = Literal["none", "click", "drag_spot", "box_select"]


class MplCanvas(QWidget):
    """Reusable Matplotlib Qt canvas + navigation toolbar with coordinate interaction signals."""

    clicked = Signal(float, float)
    box_selected = Signal(float, float, float, float)
    dragged = Signal(float, float)
    hovered = Signal(float, float)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        figsize: tuple[float, float] = (6.0, 4.5),
        dpi: int = 100,
        show_toolbar: bool = True,
        show_coord_label: bool = True,
    ) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, dpi=dpi, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self._coord_label = QLabel("x: —, y: —", self)
        self._coord_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._mode: InteractionMode = "click"
        self._pressing = False
        self._press_xy: tuple[float, float] | None = None
        self._press_ax = None
        self._rubber_patch: Rectangle | None = None
        self._unit_label = "um"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 0)
        if show_toolbar:
            top_bar.addWidget(self.toolbar, 1)
        else:
            self.toolbar.setVisible(False)
        if show_coord_label:
            top_bar.addWidget(self._coord_label, 0)
        else:
            self._coord_label.setVisible(False)

        if show_toolbar or show_coord_label:
            layout.addLayout(top_bar)
        layout.addWidget(self.canvas, 1)

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_move)
        self.canvas.mpl_connect("button_release_event", self._on_release)

    @property
    def interaction_mode(self) -> InteractionMode:
        return self._mode

    def set_interaction_mode(self, mode: InteractionMode) -> None:
        self._mode = mode
        self._clear_rubber_band()

    def set_coord_unit_label(self, unit_label: str) -> None:
        self._unit_label = unit_label

    def clear(self) -> None:
        self._clear_rubber_band()
        self.figure.clear()

    def draw_idle(self) -> None:
        self.canvas.draw_idle()

    def draw(self) -> None:
        self.canvas.draw()

    def _toolbar_busy(self) -> bool:
        return bool(getattr(self.toolbar, "mode", ""))

    def _clear_rubber_band(self) -> None:
        if self._rubber_patch is not None:
            try:
                self._rubber_patch.remove()
            except ValueError:
                pass
            self._rubber_patch = None

    def _on_press(self, event) -> None:
        if self._toolbar_busy() or event.inaxes is None or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        self._pressing = True
        self._press_xy = (x, y)
        self._press_ax = event.inaxes
        if self._mode == "box_select":
            self._clear_rubber_band()
            self._rubber_patch = Rectangle(
                (x, y),
                0.0,
                0.0,
                fill=False,
                edgecolor="cyan",
                linestyle="--",
                linewidth=1.4,
                zorder=50,
            )
            event.inaxes.add_patch(self._rubber_patch)
            self.canvas.draw_idle()

    def _on_move(self, event) -> None:
        if event.inaxes is not None and event.xdata is not None and event.ydata is not None:
            x, y = float(event.xdata), float(event.ydata)
            self._coord_label.setText(f"x: {x:.3f} {self._unit_label}, y: {y:.3f} {self._unit_label}")
            self.hovered.emit(x, y)
            if self._pressing and not self._toolbar_busy():
                if self._mode == "drag_spot":
                    self.dragged.emit(x, y)
                elif self._mode == "box_select" and self._rubber_patch is not None and self._press_xy is not None:
                    x0, y0 = self._press_xy
                    self._rubber_patch.set_xy((min(x0, x), min(y0, y)))
                    self._rubber_patch.set_width(abs(x - x0))
                    self._rubber_patch.set_height(abs(y - y0))
                    self.canvas.draw_idle()
        else:
            self._coord_label.setText("x: —, y: —")

    def _on_release(self, event) -> None:
        was_pressing = self._pressing
        press_xy = self._press_xy
        press_ax = self._press_ax
        self._pressing = False
        self._press_xy = None
        self._press_ax = None

        if not was_pressing or self._toolbar_busy() or event.button != 1:
            self._clear_rubber_band()
            return
        if event.xdata is None or event.ydata is None:
            self._clear_rubber_band()
            return

        x, y = float(event.xdata), float(event.ydata)
        if self._mode == "click":
            self.clicked.emit(x, y)
        elif self._mode == "drag_spot":
            self.dragged.emit(x, y)
            self.clicked.emit(x, y)
        elif self._mode == "box_select" and press_xy is not None and event.inaxes is press_ax:
            x0, y0 = press_xy
            xmin, xmax = min(x0, x), max(x0, x)
            ymin, ymax = min(y0, y), max(y0, y)
            self._clear_rubber_band()
            self.canvas.draw_idle()
            if (xmax - xmin) > 1e-9 and (ymax - ymin) > 1e-9:
                self.box_selected.emit(xmin, ymin, xmax, ymax)
            else:
                self.clicked.emit(x, y)
        else:
            self._clear_rubber_band()
