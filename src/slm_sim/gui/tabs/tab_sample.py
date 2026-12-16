"""Tab 1: Sample Import, GDS Layer Selection, ROI, and Discretization."""

from __future__ import annotations

from pathlib import Path

from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..builder import compute_sample_grid, default_probes_for_mask
from ..gds_io import compute_polygons_bounds, count_connected_components, flatten_cell, read_gds
from ..state import LayerSpec, ProbeConfig
from ..widgets import LengthSpinBox, MplCanvas, unit_scale_and_label
from .base import AppContext, BaseTab

_LAYER_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
]


class SampleTab(BaseTab):
    """Tab 1: GDSII / Template geometry import, layer Z-ordering, ROI, and discretization."""

    tab_key = "sample"

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._updating_ui = False

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter = self.splitter
        root = QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.addWidget(splitter)

        # Left scrollable control panel
        left_scroll = QScrollArea(splitter)
        left_scroll.setWidgetResizable(True)
        left_panel = QWidget(left_scroll)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(8)
        left_scroll.setWidget(left_panel)

        # 1) Source selector
        src_group = QGroupBox("Sample Source", left_panel)
        src_form = QFormLayout(src_group)
        self.source_combo = QComboBox(src_group)
        self.source_combo.addItem("Built-in 4-Wire Bridge", "four_wire_bridge")
        self.source_combo.addItem("Built-in Rectangular Bridge", "rectangular_bridge")
        self.source_combo.addItem("GDSII File (.gds)", "gds")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        src_form.addRow("Source:", self.source_combo)
        left_layout.addWidget(src_group)

        # Stacked source-specific controls
        self.source_stack = QStackedWidget(left_panel)
        left_layout.addWidget(self.source_stack)

        # Page 0: Built-in bridge dimensions
        tmpl_page = QWidget(self.source_stack)
        tmpl_layout = QFormLayout(tmpl_page)
        u_len = self.ctx.state.units.length_unit
        self.bridge_L_spin = LengthSpinBox(u_len, si_min=0.5e-6, si_max=1e-3, si_step=0.5e-6)
        self.bridge_W_spin = LengthSpinBox(u_len, si_min=0.2e-6, si_max=1e-3, si_step=0.25e-6)
        self.bridge_Lv_spin = LengthSpinBox(u_len, si_min=0.2e-6, si_max=1e-3, si_step=0.5e-6)
        self.tap_width_spin = LengthSpinBox(u_len, si_min=0.1e-6, si_max=1e-3, si_step=0.1e-6)
        self.tap_length_spin = LengthSpinBox(u_len, si_min=0.1e-6, si_max=1e-3, si_step=0.25e-6)
        self.tap_side_combo = QComboBox(tmpl_page)
        for s in ("top", "bottom", "both"):
            self.tap_side_combo.addItem(s, s)
        self.probe_kind_combo = QComboBox(tmpl_page)
        self.probe_kind_combo.addItem("Segment (tap tip)", "segment")
        self.probe_kind_combo.addItem("Point (tip center)", "point")

        for spin in (
            self.bridge_L_spin,
            self.bridge_W_spin,
            self.bridge_Lv_spin,
            self.tap_width_spin,
            self.tap_length_spin,
        ):
            spin.siValueChanged.connect(self._on_template_param_changed)
        self.tap_side_combo.currentIndexChanged.connect(self._on_template_param_changed)
        self.probe_kind_combo.currentIndexChanged.connect(self._on_template_param_changed)

        tmpl_layout.addRow("Length L:", self.bridge_L_spin)
        tmpl_layout.addRow("Width W:", self.bridge_W_spin)
        tmpl_layout.addRow("Voltage spacing L_v:", self.bridge_Lv_spin)
        tmpl_layout.addRow("Tap width:", self.tap_width_spin)
        tmpl_layout.addRow("Tap length:", self.tap_length_spin)
        tmpl_layout.addRow("Tap side:", self.tap_side_combo)
        tmpl_layout.addRow("Probe kind:", self.probe_kind_combo)
        self.source_stack.addWidget(tmpl_page)

        # Page 1: GDS import & layers
        gds_page = QWidget(self.source_stack)
        gds_layout = QVBoxLayout(gds_page)
        gds_layout.setContentsMargins(0, 0, 0, 0)

        file_row = QHBoxLayout()
        self.gds_path_label = QLabel("No GDS file loaded", gds_page)
        self.gds_path_label.setWordWrap(True)
        self.load_gds_btn = QPushButton("Browse GDS...", gds_page)
        self.load_gds_btn.clicked.connect(self._browse_gds)
        file_row.addWidget(self.gds_path_label, 1)
        file_row.addWidget(self.load_gds_btn)
        gds_layout.addLayout(file_row)

        cell_row = QHBoxLayout()
        cell_row.addWidget(QLabel("Top Cell:", gds_page))
        self.top_cell_combo = QComboBox(gds_page)
        self.top_cell_combo.currentIndexChanged.connect(self._on_top_cell_changed)
        cell_row.addWidget(self.top_cell_combo, 1)
        gds_layout.addLayout(cell_row)

        self.layer_table = QTableWidget(0, 4, gds_page)
        self.layer_table.setHorizontalHeaderLabels(["On", "Layer:DT", "Name", "Polys"])
        self.layer_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.layer_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.layer_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.layer_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.layer_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.layer_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.layer_table.itemChanged.connect(self._on_layer_item_changed)
        self.layer_table.setMinimumHeight(130)
        gds_layout.addWidget(self.layer_table)

        z_row = QHBoxLayout()
        self.move_up_btn = QPushButton("Move Up (Higher Z)", gds_page)
        self.move_down_btn = QPushButton("Move Down (Lower Z)", gds_page)
        self.move_up_btn.clicked.connect(lambda: self._move_layer(-1))
        self.move_down_btn.clicked.connect(lambda: self._move_layer(+1))
        z_row.addWidget(self.move_up_btn)
        z_row.addWidget(self.move_down_btn)
        gds_layout.addLayout(z_row)

        # ROI group inside GDS page
        roi_group = QGroupBox("Region of Interest (ROI)", gds_page)
        roi_form = QFormLayout(roi_group)
        self.roi_xmin_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        self.roi_xmax_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        self.roi_ymin_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        self.roi_ymax_spin = LengthSpinBox(u_len, si_min=-1e-2, si_max=1e-2, si_step=0.5e-6)
        for sp in (self.roi_xmin_spin, self.roi_xmax_spin, self.roi_ymin_spin, self.roi_ymax_spin):
            sp.siValueChanged.connect(self._on_roi_changed)
        self.fit_roi_btn = QPushButton("Fit to Selected Layers", roi_group)
        self.fit_roi_btn.clicked.connect(self.fit_roi_to_selected_layers)
        roi_form.addRow("x_min:", self.roi_xmin_spin)
        roi_form.addRow("x_max:", self.roi_xmax_spin)
        roi_form.addRow("y_min:", self.roi_ymin_spin)
        roi_form.addRow("y_max:", self.roi_ymax_spin)
        roi_form.addRow(self.fit_roi_btn)
        gds_layout.addWidget(roi_group)

        self.source_stack.addWidget(gds_page)

        # Discretization group (shared)
        disc_group = QGroupBox("Discretization", left_panel)
        disc_form = QFormLayout(disc_group)
        self.dx_spin = LengthSpinBox(u_len, si_min=1e-9, si_max=1e-3, decimals=4, si_step=0.05e-6)
        self.dy_spin = LengthSpinBox(u_len, si_min=1e-9, si_max=1e-3, decimals=4, si_step=0.05e-6)
        self.aspect_lock_cb = QCheckBox("Lock dx = dy", disc_group)
        self.raster_mode_combo = QComboBox(disc_group)
        self.raster_mode_combo.addItem("Cell Center", "center")
        self.raster_mode_combo.addItem("Any Overlap", "overlap")
        self.raster_mode_combo.addItem("Area >= 50%", "area_50")
        self.mesh_readout = QLabel("Grid: —", disc_group)

        self.dx_spin.siValueChanged.connect(self._on_dx_changed)
        self.dy_spin.siValueChanged.connect(self._on_dy_changed)
        self.aspect_lock_cb.toggled.connect(self._on_aspect_lock_toggled)
        self.raster_mode_combo.currentIndexChanged.connect(self._on_raster_mode_changed)

        disc_form.addRow("Cell dx:", self.dx_spin)
        disc_form.addRow("Cell dy:", self.dy_spin)
        disc_form.addRow(self.aspect_lock_cb)
        disc_form.addRow("Raster mode:", self.raster_mode_combo)
        disc_form.addRow(self.mesh_readout)
        left_layout.addWidget(disc_group)

        # Connectivity banner
        conn_group = QGroupBox("Topology & Connectivity", left_panel)
        conn_layout = QVBoxLayout(conn_group)
        self.conn_banner = QLabel("Checking connectivity...", conn_group)
        self.conn_banner.setWordWrap(True)
        self.keep_largest_cb = QCheckBox("Keep Largest Component", conn_group)
        self.keep_largest_cb.toggled.connect(self._on_keep_largest_toggled)
        conn_layout.addWidget(self.conn_banner)
        conn_layout.addWidget(self.keep_largest_cb)
        left_layout.addWidget(conn_group)

        left_layout.addStretch(1)

        # Right preview canvas + toggles
        right_panel = QWidget(splitter)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        toggles_row = QHBoxLayout()
        self.show_raster_cb = QCheckBox("Show Raster Mask", right_panel)
        self.show_raster_cb.setChecked(True)
        self.show_grid_cb = QCheckBox("Show Grid Lines", right_panel)
        self.show_grid_cb.setChecked(False)
        self.roi_drag_cb = QCheckBox("Drag ROI Box on Canvas", right_panel)
        self.roi_drag_cb.setChecked(True)
        self.show_raster_cb.toggled.connect(self._on_view_toggle_changed)
        self.show_grid_cb.toggled.connect(self._on_view_toggle_changed)
        self.roi_drag_cb.toggled.connect(self._on_roi_drag_toggled)
        toggles_row.addWidget(self.show_raster_cb)
        toggles_row.addWidget(self.show_grid_cb)
        toggles_row.addWidget(self.roi_drag_cb)
        toggles_row.addStretch(1)
        right_layout.addLayout(toggles_row)

        self.canvas = MplCanvas(right_panel)
        self.canvas.box_selected.connect(self._on_canvas_box_selected)
        right_layout.addWidget(self.canvas, 1)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([410, 820])
        splitter.splitterMoved.connect(self._on_splitter_moved)

        self.ctx.gds_loaded.connect(self.refresh_from_state)
        self.refresh_from_state()

    def _browse_gds(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open GDSII File",
            "",
            "GDSII Files (*.gds *.gds2);;All Files (*)",
        )
        if path:
            self.load_gds(path)

    def load_gds(self, path: str | Path) -> None:
        """Load and flatten a GDSII file, syncing layers, ROI, and safe default probes."""
        lib = read_gds(path)
        self.ctx.gds_library = lib
        top = lib.top_cells[0] if lib.top_cells else ""
        polys = flatten_cell(lib, top, unit="m") if top else {}
        self.ctx.polygons_by_layer = polys
        self.ctx.state.cached_polygons_by_layer = polys

        sc = self.ctx.state.sample
        sc.source = "gds"
        sc.gds_path = str(path)
        sc.top_cell = top
        sc.layers = [
            LayerSpec(
                layer=layer,
                datatype=dtype,
                name=f"Layer {layer}:{dtype}",
                enabled=True,
                polygon_count=len(polys[(layer, dtype)]),
            )
            for layer, dtype in sorted(polys.keys())
        ]
        for ls in sc.layers:
            self.ctx.state.get_or_create_layer_material(ls.key)
        if polys:
            sc.roi_bounds = compute_polygons_bounds(polys)

        self._rerasterize_and_update_defaults()
        self.refresh_from_state()
        self.ctx.notify_change("sample")

    def _rerasterize_and_update_defaults(self) -> None:
        try:
            x_n, y_n, mask, lid, _, base_geom = compute_sample_grid(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            self.ctx.state.cached_x_nodes = x_n
            self.ctx.state.cached_y_nodes = y_n
            self.ctx.state.cached_mask = mask
            self.ctx.state.cached_layer_id_grid = lid

            if base_geom is not None:
                self.ctx.state.measurement.probe_pos = ProbeConfig.from_probe_spec(base_geom.probe_pos)
                self.ctx.state.measurement.probe_neg = ProbeConfig.from_probe_spec(base_geom.probe_neg)
                self.ctx.state.measurement.aux_probes = {
                    k: ProbeConfig.from_probe_spec(v) for k, v in base_geom.aux_probes.items()
                }
            elif np.any(mask):
                # Ensure probes lie inside the active GDS mask
                p_pos, p_neg = default_probes_for_mask(mask, x_n, y_n)
                cur_pos = self.ctx.state.measurement.probe_pos
                cur_neg = self.ctx.state.measurement.probe_neg
                if not _point_in_mask(cur_pos, x_n, y_n, mask):
                    self.ctx.state.measurement.probe_pos = ProbeConfig.from_probe_spec(p_pos)
                if not _point_in_mask(cur_neg, x_n, y_n, mask):
                    self.ctx.state.measurement.probe_neg = ProbeConfig.from_probe_spec(p_neg)
        except Exception:
            pass

    def fit_roi_to_selected_layers(self) -> None:
        if self.ctx.polygons_by_layer is None:
            return
        enabled = self.ctx.state.sample.enabled_layer_keys()
        if not enabled:
            return
        try:
            bounds = compute_polygons_bounds(self.ctx.polygons_by_layer, enabled)
            self.ctx.state.sample.roi_bounds = bounds
            self._rerasterize_and_update_defaults()
            self.refresh_from_state()
            self.ctx.notify_change("sample")
        except ValueError:
            pass

    def _on_source_changed(self) -> None:
        if self._updating_ui:
            return
        src = str(self.source_combo.currentData())
        self.ctx.state.sample.source = src  # type: ignore[assignment]
        if src != "gds":
            self.ctx.gds_library = None
            self.ctx.polygons_by_layer = None
            self.ctx.state.cached_polygons_by_layer = None
            self.ctx.state.sample.layers = [
                LayerSpec(layer=0, datatype=0, name="Bridge", enabled=True)
            ]
            self.ctx.state.get_or_create_layer_material((0, 0))
            self.ctx.state.measurement.source_terminal.mode = "auto_left_right"
            self.ctx.state.measurement.drain_terminal.mode = "auto_left_right"
        self._rerasterize_and_update_defaults()
        self.refresh_from_state()
        self.ctx.notify_change("sample")

    def _on_top_cell_changed(self) -> None:
        if self._updating_ui or self.ctx.gds_library is None:
            return
        cname = str(self.top_cell_combo.currentData() or self.top_cell_combo.currentText())
        if not cname or cname not in self.ctx.gds_library.cells:
            return
        polys = flatten_cell(self.ctx.gds_library, cname, unit="m")
        self.ctx.polygons_by_layer = polys
        self.ctx.state.cached_polygons_by_layer = polys
        sc = self.ctx.state.sample
        sc.top_cell = cname
        sc.layers = [
            LayerSpec(
                layer=layer,
                datatype=dtype,
                name=f"Layer {layer}:{dtype}",
                enabled=True,
                polygon_count=len(polys[(layer, dtype)]),
            )
            for layer, dtype in sorted(polys.keys())
        ]
        for ls in sc.layers:
            self.ctx.state.get_or_create_layer_material(ls.key)
        if polys:
            sc.roi_bounds = compute_polygons_bounds(polys)
        self._rerasterize_and_update_defaults()
        self.refresh_from_state()
        self.ctx.notify_change("sample")

    def _on_layer_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_ui:
            return
        row = item.row()
        layers = self.ctx.state.sample.layers
        if not (0 <= row < len(layers)):
            return
        if item.column() == 0:
            layers[row].enabled = item.checkState() == Qt.CheckState.Checked
        elif item.column() == 2:
            layers[row].name = item.text().strip() or layers[row].key_str
        self._rerasterize_and_update_defaults()
        self._update_readouts_and_canvas()
        self.ctx.notify_change("sample")

    def _move_layer(self, delta: int) -> None:
        row = self.layer_table.currentRow()
        layers = self.ctx.state.sample.layers
        new_row = row + delta
        if not (0 <= row < len(layers) and 0 <= new_row < len(layers)):
            return
        layers[row], layers[new_row] = layers[new_row], layers[row]
        self._rerasterize_and_update_defaults()
        self.refresh_from_state()
        self.layer_table.selectRow(new_row)
        self.ctx.notify_change("sample")

    def _on_template_param_changed(self) -> None:
        if self._updating_ui:
            return
        sc = self.ctx.state.sample
        sc.bridge_L = self.bridge_L_spin.si_value()
        sc.bridge_W = self.bridge_W_spin.si_value()
        sc.bridge_L_v = self.bridge_Lv_spin.si_value()
        sc.tap_width = self.tap_width_spin.si_value()
        sc.tap_length = self.tap_length_spin.si_value()
        sc.tap_side = str(self.tap_side_combo.currentData())  # type: ignore[assignment]
        sc.probe_kind = str(self.probe_kind_combo.currentData())  # type: ignore[assignment]
        self._rerasterize_and_update_defaults()
        self._update_readouts_and_canvas()
        self.ctx.notify_change("sample")

    def _on_roi_changed(self) -> None:
        if self._updating_ui:
            return
        xmin = self.roi_xmin_spin.si_value()
        xmax = self.roi_xmax_spin.si_value()
        ymin = self.roi_ymin_spin.si_value()
        ymax = self.roi_ymax_spin.si_value()
        if xmax > xmin and ymax > ymin:
            self.ctx.state.sample.roi_bounds = (xmin, xmax, ymin, ymax)
            self._rerasterize_and_update_defaults()
            self._update_readouts_and_canvas()
            self.ctx.notify_change("sample")

    def _on_dx_changed(self, val: float) -> None:
        if self._updating_ui:
            return
        self.ctx.state.sample.dx = val
        if self.ctx.state.sample.aspect_locked:
            self.ctx.state.sample.dy = val
            self._updating_ui = True
            self.dy_spin.set_si_value(val)
            self._updating_ui = False
        self._rerasterize_and_update_defaults()
        self._update_readouts_and_canvas()
        self.ctx.notify_change("sample")

    def _on_dy_changed(self, val: float) -> None:
        if self._updating_ui:
            return
        self.ctx.state.sample.dy = val
        if self.ctx.state.sample.aspect_locked:
            self.ctx.state.sample.dx = val
            self._updating_ui = True
            self.dx_spin.set_si_value(val)
            self._updating_ui = False
        self._rerasterize_and_update_defaults()
        self._update_readouts_and_canvas()
        self.ctx.notify_change("sample")

    def _on_aspect_lock_toggled(self, checked: bool) -> None:
        if self._updating_ui:
            return
        self.ctx.state.sample.aspect_locked = checked
        if checked:
            self.ctx.state.sample.dy = self.ctx.state.sample.dx
            self._updating_ui = True
            self.dy_spin.set_si_value(self.ctx.state.sample.dx)
            self._updating_ui = False
            self._rerasterize_and_update_defaults()
            self._update_readouts_and_canvas()
            self.ctx.notify_change("sample")

    def _on_raster_mode_changed(self) -> None:
        if self._updating_ui:
            return
        self.ctx.state.sample.raster_mode = str(self.raster_mode_combo.currentData())  # type: ignore[assignment]
        self._rerasterize_and_update_defaults()
        self._update_readouts_and_canvas()
        self.ctx.notify_change("sample")

    def _on_keep_largest_toggled(self, checked: bool) -> None:
        if self._updating_ui:
            return
        self.ctx.state.sample.keep_largest_component = checked
        self._rerasterize_and_update_defaults()
        self._update_readouts_and_canvas()
        self.ctx.notify_change("sample")

    def _on_canvas_box_selected(self, x0_d: float, y0_d: float, x1_d: float, y1_d: float) -> None:
        if self.ctx.state.sample.source != "gds":
            return
        scale, _ = unit_scale_and_label(self.ctx.state.units.length_unit)
        self.ctx.state.sample.roi_bounds = (
            x0_d / scale,
            x1_d / scale,
            y0_d / scale,
            y1_d / scale,
        )
        self._rerasterize_and_update_defaults()
        self.refresh_from_state()
        self.ctx.notify_change("sample")

    def _on_view_toggle_changed(self) -> None:
        if not self._updating_ui:
            ui = self.ctx.state.ui
            ui.sample_show_raster = self.show_raster_cb.isChecked()
            ui.sample_show_grid = self.show_grid_cb.isChecked()
            self.ctx.notify_ui_change()
        self._redraw_canvas()

    def _on_roi_drag_toggled(self) -> None:
        if not self._updating_ui:
            self.ctx.state.ui.sample_roi_drag = self.roi_drag_cb.isChecked()
            self.ctx.notify_ui_change()
        self._update_canvas_mode()

    def _on_splitter_moved(self) -> None:
        if not self._updating_ui:
            self.ctx.state.ui.splitter_sizes["sample"] = list(self.splitter.sizes())
            self.ctx.notify_ui_change()

    def _update_canvas_mode(self) -> None:
        if self.ctx.state.sample.source == "gds" and self.roi_drag_cb.isChecked():
            self.canvas.set_interaction_mode("box_select")
        else:
            self.canvas.set_interaction_mode("none")

    def flush_to_state(self) -> None:
        for sp in (
            self.bridge_L_spin,
            self.bridge_W_spin,
            self.bridge_Lv_spin,
            self.tap_width_spin,
            self.tap_length_spin,
            self.roi_xmin_spin,
            self.roi_xmax_spin,
            self.roi_ymin_spin,
            self.roi_ymax_spin,
            self.dx_spin,
            self.dy_spin,
        ):
            sp.interpretText()

        sc = self.ctx.state.sample
        sc.source = str(self.source_combo.currentData())  # type: ignore[assignment]
        sc.bridge_L = self.bridge_L_spin.si_value()
        sc.bridge_W = self.bridge_W_spin.si_value()
        sc.bridge_L_v = self.bridge_Lv_spin.si_value()
        sc.tap_width = self.tap_width_spin.si_value()
        sc.tap_length = self.tap_length_spin.si_value()
        sc.tap_side = str(self.tap_side_combo.currentData())  # type: ignore[assignment]
        sc.probe_kind = str(self.probe_kind_combo.currentData())  # type: ignore[assignment]

        if self.top_cell_combo.count() > 0:
            tc = str(self.top_cell_combo.currentData() or self.top_cell_combo.currentText())
            if tc:
                sc.top_cell = tc

        for row in range(min(self.layer_table.rowCount(), len(sc.layers))):
            chk = self.layer_table.item(row, 0)
            if chk is not None:
                sc.layers[row].enabled = chk.checkState() == Qt.CheckState.Checked
            nm = self.layer_table.item(row, 2)
            if nm is not None:
                sc.layers[row].name = nm.text().strip() or sc.layers[row].key_str

        xmin = self.roi_xmin_spin.si_value()
        xmax = self.roi_xmax_spin.si_value()
        ymin = self.roi_ymin_spin.si_value()
        ymax = self.roi_ymax_spin.si_value()
        if xmax > xmin and ymax > ymin:
            sc.roi_bounds = (xmin, xmax, ymin, ymax)

        sc.aspect_locked = self.aspect_lock_cb.isChecked()
        sc.dx = self.dx_spin.si_value()
        sc.dy = sc.dx if sc.aspect_locked else self.dy_spin.si_value()
        sc.raster_mode = str(self.raster_mode_combo.currentData())  # type: ignore[assignment]
        sc.keep_largest_component = self.keep_largest_cb.isChecked()

        if self.ctx.polygons_by_layer is not None:
            self.ctx.state.cached_polygons_by_layer = self.ctx.polygons_by_layer

        ui = self.ctx.state.ui
        ui.sample_show_raster = self.show_raster_cb.isChecked()
        ui.sample_show_grid = self.show_grid_cb.isChecked()
        ui.sample_roi_drag = self.roi_drag_cb.isChecked()
        ui.splitter_sizes["sample"] = list(self.splitter.sizes())

    def refresh_from_state(self) -> None:
        self._updating_ui = True
        try:
            sc = self.ctx.state.sample
            ui = self.ctx.state.ui
            idx_src = self.source_combo.findData(sc.source)
            if idx_src >= 0:
                self.source_combo.setCurrentIndex(idx_src)
            is_gds = sc.source == "gds"
            self.source_stack.setCurrentIndex(1 if is_gds else 0)
            self.roi_drag_cb.setEnabled(is_gds)

            self.bridge_L_spin.set_si_value(sc.bridge_L)
            self.bridge_W_spin.set_si_value(sc.bridge_W)
            self.bridge_Lv_spin.set_si_value(sc.bridge_L_v)
            self.tap_width_spin.set_si_value(sc.tap_width)
            self.tap_length_spin.set_si_value(sc.tap_length)
            self.tap_side_combo.setCurrentIndex(max(0, self.tap_side_combo.findData(sc.tap_side)))
            self.probe_kind_combo.setCurrentIndex(
                max(0, self.probe_kind_combo.findData(sc.probe_kind))
            )

            self.gds_path_label.setText(Path(sc.gds_path).name if sc.gds_path else "No GDS file loaded")
            self.top_cell_combo.clear()
            if self.ctx.gds_library is not None:
                for cname in self.ctx.gds_library.cells:
                    self.top_cell_combo.addItem(cname, cname)
                idx_c = self.top_cell_combo.findData(sc.top_cell)
                if idx_c >= 0:
                    self.top_cell_combo.setCurrentIndex(idx_c)
            elif is_gds and sc.top_cell:
                self.top_cell_combo.addItem(sc.top_cell, sc.top_cell)
                self.top_cell_combo.setCurrentIndex(0)

            self.layer_table.setRowCount(len(sc.layers))
            for r, ls in enumerate(sc.layers):
                chk = QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(Qt.CheckState.Checked if ls.enabled else Qt.CheckState.Unchecked)
                self.layer_table.setItem(r, 0, chk)

                key_item = QTableWidgetItem(ls.key_str)
                key_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.layer_table.setItem(r, 1, key_item)

                name_item = QTableWidgetItem(ls.name or ls.key_str)
                self.layer_table.setItem(r, 2, name_item)

                cnt_item = QTableWidgetItem(str(ls.polygon_count))
                cnt_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.layer_table.setItem(r, 3, cnt_item)

            self.roi_xmin_spin.set_si_value(sc.roi_bounds[0])
            self.roi_xmax_spin.set_si_value(sc.roi_bounds[1])
            self.roi_ymin_spin.set_si_value(sc.roi_bounds[2])
            self.roi_ymax_spin.set_si_value(sc.roi_bounds[3])
            self.dx_spin.set_si_value(sc.dx)
            self.dy_spin.set_si_value(sc.dy)
            self.aspect_lock_cb.setChecked(sc.aspect_locked)
            self.raster_mode_combo.setCurrentIndex(
                max(0, self.raster_mode_combo.findData(sc.raster_mode))
            )
            self.keep_largest_cb.setChecked(sc.keep_largest_component)

            self.show_raster_cb.setChecked(ui.sample_show_raster)
            self.show_grid_cb.setChecked(ui.sample_show_grid)
            self.roi_drag_cb.setChecked(ui.sample_roi_drag)
            sizes = ui.splitter_sizes.get("sample")
            if sizes and len(sizes) == 2 and sum(sizes) > 0:
                self.splitter.setSizes(sizes)
        finally:
            self._updating_ui = False

        self._update_canvas_mode()
        self._update_readouts_and_canvas()

    def on_units_changed(self) -> None:
        u = self.ctx.state.units.length_unit
        self.canvas.set_coord_unit_label(u)
        for sp in (
            self.bridge_L_spin,
            self.bridge_W_spin,
            self.bridge_Lv_spin,
            self.tap_width_spin,
            self.tap_length_spin,
            self.roi_xmin_spin,
            self.roi_xmax_spin,
            self.roi_ymin_spin,
            self.roi_ymax_spin,
            self.dx_spin,
            self.dy_spin,
        ):
            sp.set_display_unit(u)
        self._redraw_canvas()

    def _update_readouts_and_canvas(self) -> None:
        try:
            x_n, y_n, mask, lid, _, _ = compute_sample_grid(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            ny, nx = mask.shape
            n_cells = int(np.count_nonzero(mask))
            n_comp = count_connected_components(mask)
            self.mesh_readout.setText(f"Grid: {nx} x {ny} cells ({n_cells} active)")
            if n_comp == 1:
                self.conn_banner.setText("Connected: 1 single component (valid)")
                self.conn_banner.setStyleSheet("color: #1f7a1f; font-weight: 600;")
            else:
                self.conn_banner.setText(
                    f"Disconnected: {n_comp} components detected. Enable 'Keep Largest Component' or refine ROI/dx."
                )
                self.conn_banner.setStyleSheet("color: #b7791f; font-weight: 600;")
        except Exception as exc:
            self.mesh_readout.setText("Grid: —")
            self.conn_banner.setText(str(exc))
            self.conn_banner.setStyleSheet("color: #a94442; font-weight: 600;")

        self._redraw_canvas()

    def _redraw_canvas(self) -> None:
        self.canvas.clear()
        ax = self.canvas.figure.add_subplot(111)
        u = self.ctx.state.units.length_unit
        scale, ulabel = unit_scale_and_label(u)
        sc = self.ctx.state.sample

        # Plot GDS polygons if loaded
        if sc.source == "gds" and self.ctx.polygons_by_layer:
            for idx, ls in enumerate(sc.layers):
                polys = self.ctx.polygons_by_layer.get(ls.key, ())
                if not polys:
                    continue
                color = _LAYER_COLORS[idx % len(_LAYER_COLORS)]
                alpha = 0.45 if ls.enabled else 0.12
                patches = [MplPolygon(poly * scale, closed=True) for poly in polys]
                pc = PatchCollection(
                    patches,
                    facecolor=color,
                    edgecolor=color,
                    alpha=alpha,
                    linewidth=1.0,
                    label=f"{ls.name or ls.key_str}" + ("" if ls.enabled else " (off)"),
                )
                ax.add_collection(pc)

            # Draw ROI rectangle
            xmin, xmax, ymin, ymax = (v * scale for v in sc.roi_bounds)
            roi_rect = Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                fill=False,
                edgecolor="black",
                linestyle="--",
                linewidth=1.3,
                label="ROI",
            )
            ax.add_patch(roi_rect)

        # Overlay rasterized mask
        try:
            x_n, y_n, mask, lid, _, _ = compute_sample_grid(
                self.ctx.state, polygons_by_layer=self.ctx.polygons_by_layer
            )
            if self.show_raster_cb.isChecked():
                x_disp = x_n * scale
                y_disp = y_n * scale
                disp = np.where(mask, lid.astype(float), np.nan)
                ax.pcolormesh(
                    x_disp,
                    y_disp,
                    np.ma.masked_invalid(disp),
                    shading="flat",
                    cmap="tab10",
                    alpha=0.45 if sc.source == "gds" else 0.75,
                    vmin=0.0,
                    vmax=max(1.0, float(np.max(lid))),
                )
            if self.show_grid_cb.isChecked():
                x_disp = x_n * scale
                y_disp = y_n * scale
                for xv in x_disp:
                    ax.axvline(xv, color="gray", lw=0.35, alpha=0.5)
                for yv in y_disp:
                    ax.axhline(yv, color="gray", lw=0.35, alpha=0.5)

            if sc.source != "gds":
                ax.set_xlim(float(x_n[0] * scale), float(x_n[-1] * scale))
                ax.set_ylim(float(y_n[0] * scale), float(y_n[-1] * scale))
        except Exception:
            pass

        if sc.source == "gds" and self.ctx.polygons_by_layer:
            try:
                bx0, bx1, by0, by1 = compute_polygons_bounds(self.ctx.polygons_by_layer)
                pad_x = 0.08 * max(bx1 - bx0, 1e-6)
                pad_y = 0.08 * max(by1 - by0, 1e-6)
                ax.set_xlim((bx0 - pad_x) * scale, (bx1 + pad_x) * scale)
                ax.set_ylim((by0 - pad_y) * scale, (by1 + pad_y) * scale)
            except ValueError:
                pass

        ax.set_aspect("equal")
        ax.set_xlabel(f"x [{ulabel}]")
        ax.set_ylabel(f"y [{ulabel}]")
        ax.set_title("Sample Layout & Discretized Mesh")
        if sc.source == "gds" and sc.layers:
            ax.legend(loc="upper right", fontsize=8)
        self.canvas.draw_idle()


def _point_in_mask(
    probe: ProbeConfig,
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    mask: np.ndarray,
) -> bool:
    if probe.kind != "point":
        return True
    if x_nodes.size < 2 or y_nodes.size < 2:
        return False
    dx = float(x_nodes[1] - x_nodes[0])
    dy = float(y_nodes[1] - y_nodes[0])
    ix = int(round((probe.x - float(x_nodes[0])) / dx - 0.5))
    iy = int(round((probe.y - float(y_nodes[0])) / dy - 0.5))
    if not (0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1]):
        return False
    return bool(mask[iy, ix])
