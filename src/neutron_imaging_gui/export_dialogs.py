"""Qt option dialogs for current-image and batch exports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from .exporting import (
    crop_image,
    plot_roi_trace,
    populate_raster_preview,
    populate_styled_figure,
    write_png,
    write_styled_figure,
)


_IMAGE_EXPORT_FORMATS = {
    "tiff": ("TIFF · full-resolution data", ".tif", "TIFF image (*.tif *.tiff)"),
    "png_image": ("PNG · image only", ".png", "PNG image (*.png)"),
    "png_styled": ("PNG · styled figure", ".png", "PNG figure (*.png)"),
    "pdf_styled": ("PDF · styled figure", ".pdf", "PDF figure (*.pdf)"),
    "svg_styled": ("SVG · styled figure", ".svg", "SVG figure (*.svg)"),
    "profile_csv": ("CSV · ROI profile", ".csv", "CSV profile (*.csv)"),
}
FIGURE_EXPORT_FORMATS = ("png_styled", "pdf_styled", "svg_styled")


def format_export_bytes(count):
    """Format a byte estimate for the scientific export dialogs."""
    if count < 1024:
        return f"{count:,} B"
    value = float(count)
    for unit in ("KiB", "MiB", "GiB"):
        value /= 1024
        if value < 1024:
            return f"{value:,.1f} {unit}"
    return f"{value / 1024:,.1f} TiB"


@dataclass(frozen=True)
class CurrentExportOptions:
    path: Path
    format: str
    crop_bounds: tuple[int, int, int, int] | None
    cmap: str
    use_viewer_levels: bool
    manual_levels: tuple[float, float]
    colorbar: bool
    title: str
    dpi: int
    embed_tiff_metadata: bool
    companion_json: bool
    show_axis_labels: bool = True
    show_ticks: bool = True
    figure_size: tuple[float, float] = (6.0, 5.0)
    colorbar_label: str = "Intensity"


@dataclass(frozen=True)
class BatchExportOptions:
    directory: Path
    categories: tuple[str, ...]
    use_subfolders: bool
    embed_tiff_metadata: bool
    companion_json: bool
    overwrite: bool


class CurrentImageExportDialog(QtWidgets.QDialog):
    directorySelected = QtCore.Signal(str)

    def __init__(
        self,
        *,
        image_shape=None,
        image=None,
        image_name,
        initial_directory,
        colormap="gray",
        viewer_levels=None,
        profile_bounds=None,
        image_extent=None,
        coordinate_labels=("X (px)", "Y (px)"),
        intensity_label="Intensity",
        gamma=1.0,
        profile=None,
        analysis=False,
        batch_names=(),
        initial_format="tiff",
        allowed_formats=None,
        allow_crop=True,
        allow_metadata_options=True,
        companion_json=True,
        parent=None,
    ):
        super().__init__(parent)
        self._batch_names = tuple(batch_names)
        self._analysis = analysis
        self.setWindowTitle("Export sample figures" if batch_names else "Export current image")
        self.resize(1120, 720)
        self.setMinimumSize(980, 590)
        if image is None:
            if image_shape is None:
                raise ValueError("Current-image export requires an image or image shape.")
            image = np.zeros(tuple(int(value) for value in image_shape), dtype=np.float32)
        self._image = np.asarray(image)
        if self._image.ndim != 2:
            raise ValueError("Current-image export preview requires a 2D image.")
        self._image_shape = self._image.shape
        self._viewer_levels = viewer_levels
        self._profile_bounds = profile_bounds
        self._image_extent = image_extent
        self._coordinate_labels = coordinate_labels
        self._gamma = float(gamma)
        self._profile = profile
        self._allow_crop = allow_crop
        formats = tuple(allowed_formats) if allowed_formats is not None else (
            "tiff", "png_image", *FIGURE_EXPORT_FORMATS,
        )
        if not formats or any(kind not in _IMAGE_EXPORT_FORMATS for kind in formats):
            raise ValueError("Select at least one supported image export format.")
        if "profile_csv" in formats and profile is None:
            raise ValueError("A profile is required for CSV export.")
        if initial_format not in formats:
            initial_format = formats[0]
        root = QtWidgets.QVBoxLayout(self)
        body = QtWidgets.QHBoxLayout()
        root.addLayout(body, 1)
        controls_widget = QtWidgets.QWidget()
        control_scroll = QtWidgets.QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        control_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        control_scroll.setWidget(controls_widget)
        controls = QtWidgets.QVBoxLayout(controls_widget)
        controls.setContentsMargins(0, 0, 0, 0)
        body.addWidget(control_scroll)

        destination_group = QtWidgets.QGroupBox("Destination and format")
        destination_form = QtWidgets.QFormLayout(destination_group)
        destination_row = QtWidgets.QWidget()
        destination_layout = QtWidgets.QHBoxLayout(destination_row)
        destination_layout.setContentsMargins(0, 0, 0, 0)
        self.path_edit = QtWidgets.QLineEdit(
            str(initial_directory) if batch_names else
            str(Path(initial_directory) / f"{image_name}{_IMAGE_EXPORT_FORMATS[initial_format][1]}")
        )
        self.browse_button = QtWidgets.QPushButton("Browse…")
        destination_layout.addWidget(self.path_edit, 1)
        destination_layout.addWidget(self.browse_button)
        self.format_combo = QtWidgets.QComboBox()
        for kind in formats:
            self.format_combo.addItem(_IMAGE_EXPORT_FORMATS[kind][0], kind)
        self.format_combo.setCurrentIndex(self.format_combo.findData(initial_format))
        destination_form.addRow("Folder" if batch_names else "Output", destination_row)
        destination_form.addRow("File type", self.format_combo)
        if batch_names:
            self.batch_note = QtWidgets.QLabel()
            self.batch_note.setWordWrap(True)
            self.batch_note.setToolTip("\n".join(self._batch_names))
            destination_form.addRow(self.batch_note)
        if analysis:
            self.area = QtWidgets.QComboBox()
            self.area.addItem(f"Full image · {self._image_shape[1]} × {self._image_shape[0]} px", "full")
            self.area.addItem(f"Selected ROI only · {profile_bounds[2]} × {profile_bounds[3]} px", "roi")
            self.area.addItem("Custom crop…", "custom")
            self.area_label = QtWidgets.QLabel("Image area")
            destination_form.addRow(self.area_label, self.area)
            self.area.currentIndexChanged.connect(self._area_changed)
        controls.addWidget(destination_group)

        self.crop_group = QtWidgets.QGroupBox("Crop image")
        crop_form = QtWidgets.QFormLayout(self.crop_group)
        self.crop_check = QtWidgets.QCheckBox("Enable crop")
        self.crop_check.setChecked(False)
        crop_form.addRow(self.crop_check)
        crop_row = QtWidgets.QWidget()
        crop_layout = QtWidgets.QGridLayout(crop_row)
        crop_layout.setContentsMargins(0, 0, 0, 0)
        height, width = self._image_shape
        self.crop_x_spin = self._integer_spin(0, max(0, width - 1), 0)
        self.crop_y_spin = self._integer_spin(0, max(0, height - 1), 0)
        self.crop_width_spin = self._integer_spin(1, max(1, width), max(1, width))
        self.crop_height_spin = self._integer_spin(1, max(1, height), max(1, height))
        for row, first, second in (
            (0, ("X", self.crop_x_spin), ("Y", self.crop_y_spin)),
            (1, ("Width", self.crop_width_spin), ("Height", self.crop_height_spin)),
        ):
            for column, (label, widget) in enumerate((first, second)):
                crop_layout.addWidget(QtWidgets.QLabel(label), row, 2 * column)
                crop_layout.addWidget(widget, row, 2 * column + 1)
        crop_layout.setColumnStretch(1, 1)
        crop_layout.setColumnStretch(3, 1)
        self.use_profile_roi_button = QtWidgets.QPushButton("Use profile ROI")
        self.use_profile_roi_button.setEnabled(bool(profile_bounds and profile_bounds[2] > 0))
        crop_form.addRow(crop_row)
        crop_form.addRow(self.use_profile_roi_button)
        controls.addWidget(self.crop_group)
        self.crop_group.setVisible(allow_crop)

        self.appearance_group = QtWidgets.QGroupBox("Appearance")
        appearance_form = QtWidgets.QFormLayout(self.appearance_group)
        self.colormap_combo = QtWidgets.QComboBox()
        for label, name in (
            ("Gray", "gray"),
            ("Viridis", "viridis"),
            ("Magma", "magma"),
            ("Inferno", "inferno"),
            ("Plasma", "plasma"),
            ("Cividis", "cividis"),
            ("Gray reversed", "gray_r"),
            ("Coolwarm", "coolwarm"),
            ("Blue–white–red", "RdBu_r"),
        ):
            self.colormap_combo.addItem(label, name)
        cmap_index = self.colormap_combo.findData(colormap)
        if cmap_index >= 0:
            self.colormap_combo.setCurrentIndex(cmap_index)
        self.viewer_levels_check = QtWidgets.QCheckBox("Use current viewer min/max")
        self.viewer_levels_check.setChecked(True)
        stride = max(1, (max(self._image_shape) + 1199) // 1200)
        sample = self._image[::stride, ::stride]
        finite = sample[np.isfinite(sample)]
        if viewer_levels is not None:
            initial_low, initial_high = (float(value) for value in viewer_levels)
        elif finite.size:
            initial_low, initial_high = (
                float(value) for value in np.percentile(finite, (1.0, 99.7))
            )
        else:
            initial_low, initial_high = 0.0, 1.0
        if not np.isfinite(initial_low):
            initial_low = 0.0
        if not np.isfinite(initial_high) or initial_high <= initial_low:
            initial_high = initial_low + 1.0
        manual_levels_row = QtWidgets.QWidget()
        manual_levels_layout = QtWidgets.QHBoxLayout(manual_levels_row)
        manual_levels_layout.setContentsMargins(0, 0, 0, 0)
        self.minimum_spin = self._level_spin(initial_low)
        self.maximum_spin = self._level_spin(initial_high)
        manual_levels_layout.addWidget(QtWidgets.QLabel("Min"))
        manual_levels_layout.addWidget(self.minimum_spin)
        manual_levels_layout.addWidget(QtWidgets.QLabel("Max"))
        manual_levels_layout.addWidget(self.maximum_spin)
        self.colorbar_check = QtWidgets.QCheckBox("Colorbar")
        self.colorbar_check.setChecked(True)
        self.colorbar_label_edit = QtWidgets.QLineEdit(intensity_label)
        self.colorbar_label_edit.setAccessibleName("Colorbar label")
        self.axis_labels_check = QtWidgets.QCheckBox("Axis labels")
        self.axis_labels_check.setChecked(True)
        self.tick_labels_check = QtWidgets.QCheckBox("Ticks and tick labels")
        self.tick_labels_check.setChecked(True)
        axis_options = QtWidgets.QWidget()
        axis_layout = QtWidgets.QHBoxLayout(axis_options)
        axis_layout.setContentsMargins(0, 0, 0, 0)
        axis_layout.addWidget(self.axis_labels_check)
        axis_layout.addWidget(self.tick_labels_check)
        axis_layout.addStretch()
        self.profile_check = QtWidgets.QCheckBox("Include ROI profile")
        self.profile_check.setChecked(profile is not None and not analysis)
        if analysis:
            self.profile_check.setText("Show ROI outline and profile below image")
        self.title_edit = QtWidgets.QLineEdit(str(image_name))
        if batch_names:
            self.title_edit.setToolTip("Keep the default for individual sample titles. A custom title applies to all.")
        self.dpi_spin = self._integer_spin(72, 600, 200 if profile else 150)
        self.figure_width_spin = self._dimension_spin(7.5 if profile else 6.0)
        self.figure_height_spin = self._dimension_spin(7.0 if profile else 5.0)
        self.figure_width_spin.setAccessibleName("Figure width in inches")
        self.figure_height_spin.setAccessibleName("Figure height in inches")
        size_row = QtWidgets.QWidget()
        size_layout = QtWidgets.QHBoxLayout(size_row)
        size_layout.setContentsMargins(0, 0, 0, 0)
        size_layout.addWidget(self.figure_width_spin)
        size_layout.addWidget(QtWidgets.QLabel("×"))
        size_layout.addWidget(self.figure_height_spin)
        appearance_form.addRow("Color map", self.colormap_combo)
        appearance_form.addRow(self.viewer_levels_check)
        appearance_form.addRow("Manual range", manual_levels_row)
        appearance_form.addRow(self.colorbar_check, self.colorbar_label_edit)
        appearance_form.addRow(axis_options)
        if analysis:
            destination_form.addRow(self.profile_check)
        else:
            appearance_form.addRow(self.profile_check)
        self.profile_check.setVisible(profile is not None)
        appearance_form.addRow("Figure title", self.title_edit)
        appearance_form.addRow("Size (inches)", size_row)
        appearance_form.addRow("DPI", self.dpi_spin)
        controls.addWidget(self.appearance_group)

        metadata_group = QtWidgets.QGroupBox("Metadata")
        metadata_layout = QtWidgets.QVBoxLayout(metadata_group)
        self.embed_metadata_check = QtWidgets.QCheckBox("Embed provenance in TIFF tags")
        self.embed_metadata_check.setChecked(True)
        self.companion_json_check = QtWidgets.QCheckBox("Write companion JSON")
        self.companion_json_check.setChecked(companion_json and allow_metadata_options)
        metadata_layout.addWidget(self.embed_metadata_check)
        metadata_layout.addWidget(self.companion_json_check)
        controls.addWidget(metadata_group)
        metadata_group.setVisible(allow_metadata_options)
        controls.addStretch(1)

        preview_group = QtWidgets.QGroupBox("Output preview")
        preview_layout = QtWidgets.QVBoxLayout(preview_group)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.preview_figure = Figure(figsize=(6.0, 5.2), dpi=100)
        self.preview_canvas = FigureCanvasQTAgg(self.preview_figure)
        from .view_navigation import fit_matplotlib, install_view_all
        install_view_all(self.preview_canvas, lambda: fit_matplotlib(self.preview_canvas))
        self.preview_area = QtWidgets.QWidget()
        self.preview_area.setMinimumSize(410, 340)
        self.preview_area.installEventFilter(self)
        self.preview_canvas.setParent(self.preview_area)
        preview_layout.addWidget(self.preview_area, 1)
        self.preview_note = QtWidgets.QLabel()
        self.preview_note.setWordWrap(True)
        self.preview_note.setProperty("muted", True)
        preview_layout.addWidget(self.preview_note)
        self.estimate_note = QtWidgets.QLabel()
        self.estimate_note.setWordWrap(True)
        preview_layout.addWidget(self.estimate_note)
        body.addWidget(preview_group, 1)

        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(75)
        self._preview_timer.timeout.connect(self._refresh_preview)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        if batch_names:
            buttons.button(QtWidgets.QDialogButtonBox.Save).setText(f"Save {len(batch_names)} figures")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.browse_button.clicked.connect(self._browse)
        self.format_combo.currentIndexChanged.connect(self._format_changed)
        self.crop_x_spin.valueChanged.connect(self._update_crop_limits)
        self.crop_y_spin.valueChanged.connect(self._update_crop_limits)
        self.use_profile_roi_button.clicked.connect(self._use_profile_roi)
        self.crop_check.toggled.connect(self._set_crop_controls_enabled)
        self.crop_check.toggled.connect(self._schedule_preview)
        for spin in (
            self.crop_x_spin,
            self.crop_y_spin,
            self.crop_width_spin,
            self.crop_height_spin,
        ):
            spin.valueChanged.connect(self._schedule_preview)
        self.colormap_combo.currentIndexChanged.connect(self._schedule_preview)
        self.viewer_levels_check.toggled.connect(self._schedule_preview)
        self.viewer_levels_check.toggled.connect(self._set_level_controls_enabled)
        self.minimum_spin.valueChanged.connect(self._schedule_preview)
        self.maximum_spin.valueChanged.connect(self._schedule_preview)
        self.colorbar_check.toggled.connect(self._schedule_preview)
        self.colorbar_check.toggled.connect(self._update_style_controls)
        self.colorbar_label_edit.textChanged.connect(self._schedule_preview)
        self.axis_labels_check.toggled.connect(self._schedule_preview)
        self.tick_labels_check.toggled.connect(self._schedule_preview)
        self.profile_check.toggled.connect(self._schedule_preview)
        self.title_edit.textChanged.connect(self._schedule_preview)
        self.dpi_spin.valueChanged.connect(self._schedule_preview)
        self.figure_width_spin.valueChanged.connect(self._schedule_preview)
        self.figure_height_spin.valueChanged.connect(self._schedule_preview)
        self.companion_json_check.toggled.connect(self._schedule_preview)
        self._set_crop_controls_enabled(False)
        self._set_level_controls_enabled(True)
        control_width = max(
            445, controls_widget.minimumSizeHint().width()
            + control_scroll.verticalScrollBar().sizeHint().width(),
        )
        control_scroll.setMinimumWidth(control_width)
        control_scroll.setMaximumWidth(max(510, control_width))
        self._format_changed()
        self._refresh_preview()

    @staticmethod
    def _integer_spin(minimum, maximum, value):
        spin = QtWidgets.QSpinBox()
        spin.setRange(int(minimum), int(maximum))
        spin.setValue(int(value))
        return spin

    @staticmethod
    def _level_spin(value):
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(-1.0e15, 1.0e15)
        spin.setDecimals(6)
        spin.setFixedWidth(104)
        spin.setValue(float(value))
        spin.setKeyboardTracking(False)
        return spin

    @staticmethod
    def _dimension_spin(value):
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(2.0, 16.0)
        spin.setDecimals(1)
        spin.setSingleStep(0.5)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        return spin

    def _format_changed(self, *_args):
        kind = str(self.format_combo.currentData())
        suffix = _IMAGE_EXPORT_FORMATS[kind][1]
        path = Path(self.path_edit.text().strip())
        if self._batch_names:
            self.batch_note.setText(
                f"{len(self._batch_names)} files · sample_product{suffix}\n"
                "Each sample uses this color scale and image area."
            )
        elif path.suffix.lower() in {".tif", ".tiff", ".png", ".pdf", ".svg", ".csv"}:
            self.path_edit.setText(str(path.with_suffix(suffix)))
        self.crop_group.setVisible(self._allow_crop and kind != "profile_csv")
        self.appearance_group.setVisible(kind != "profile_csv" and (not self._analysis or kind != "tiff"))
        if self._analysis:
            self._area_changed()
            self.profile_check.setVisible(kind in FIGURE_EXPORT_FORMATS)
        self.colormap_combo.setEnabled(kind != "tiff")
        self.embed_metadata_check.setEnabled(kind == "tiff")
        self._update_style_controls()
        notes = {
            "tiff": "TIFF preserves full-resolution numeric data. The grayscale preview uses the display range.",
            "png_image": "Image-only PNG applies the color map and display range.",
            "profile_csv": "The CSV includes positions, values, and profile provenance.",
        }
        self.preview_note.setText(notes.get(kind, "The export uses the selected figure layout and display range."))
        self._schedule_preview()

    def _area_changed(self, *_):
        image = self.format_combo.currentData() != "profile_csv"
        self.area.setVisible(image)
        self.area_label.setVisible(image)
        custom = self.area.currentData() == "custom"
        self.crop_group.setVisible(image and custom)
        self.crop_check.hide()
        self.crop_check.setChecked(custom)
        self._schedule_preview()

    def _update_style_controls(self, *_args):
        styled = self.format_combo.currentData() in FIGURE_EXPORT_FORMATS
        for widget in (
            self.colorbar_check, self.axis_labels_check, self.tick_labels_check,
            self.title_edit, self.profile_check, self.dpi_spin,
            self.figure_width_spin, self.figure_height_spin,
        ):
            widget.setEnabled(styled)
        self.colorbar_label_edit.setEnabled(styled and self.colorbar_check.isChecked())

    def _browse(self):
        if self._batch_names:
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Save sample figures", self.path_edit.text())
            if folder:
                self.path_edit.setText(folder)
            return
        kind = str(self.format_combo.currentData())
        file_filter = _IMAGE_EXPORT_FORMATS[kind][2]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export current image",
            self.path_edit.text(),
            file_filter,
            options=QtWidgets.QFileDialog.DontConfirmOverwrite,
        )
        if path:
            self.path_edit.setText(path)
            self.directorySelected.emit(str(Path(path).expanduser().resolve().parent))

    def _update_crop_limits(self, *_args):
        height, width = self._image_shape
        self.crop_width_spin.setMaximum(max(1, width - self.crop_x_spin.value()))
        self.crop_height_spin.setMaximum(max(1, height - self.crop_y_spin.value()))

    def _set_crop_controls_enabled(self, enabled):
        for widget in (
            self.crop_x_spin,
            self.crop_y_spin,
            self.crop_width_spin,
            self.crop_height_spin,
        ):
            widget.setEnabled(bool(enabled))

    def _set_level_controls_enabled(self, use_viewer_levels):
        manual = not bool(use_viewer_levels)
        self.minimum_spin.setEnabled(manual)
        self.maximum_spin.setEnabled(manual)

    def _selected_levels(self):
        if self.viewer_levels_check.isChecked() and self._viewer_levels is not None:
            return tuple(float(value) for value in self._viewer_levels)
        return self._manual_levels()

    def _manual_levels(self):
        low = float(self.minimum_spin.value())
        high = float(self.maximum_spin.value())
        if high <= low:
            high = low + max(1.0e-6, abs(low) * 1.0e-9)
        return low, high

    def _schedule_preview(self, *_args):
        self._preview_timer.start()

    def _preview_crop_bounds(self):
        if self._analysis and self.area.currentData() == "roi":
            return self._profile_bounds
        if not self._allow_crop or not self.crop_check.isChecked():
            return None
        return (
            self.crop_x_spin.value(),
            self.crop_y_spin.value(),
            self.crop_width_spin.value(),
            self.crop_height_spin.value(),
        )

    def _crop_extent(self, bounds):
        if self._image_extent is None or bounds is None:
            return self._image_extent
        x, y, width, height = bounds
        ny, nx = self._image_shape
        left, right, bottom, top = self._image_extent
        dx, dy = (right - left) / nx, (bottom - top) / ny
        return left + x * dx, left + (x + width) * dx, top + (y + height) * dy, top + y * dy

    def _appearance(self):
        return {
            "cmap": str(self.colormap_combo.currentData()),
            "levels": self._selected_levels(),
            "title": self.title_edit.text().strip(),
            "colorbar": self.colorbar_check.isChecked(),
            "colorbar_label": self.colorbar_label_edit.text().strip(),
            "coordinate_labels": self._coordinate_labels,
            "show_axis_labels": self.axis_labels_check.isChecked(),
            "show_ticks": self.tick_labels_check.isChecked(),
            "gamma": self._gamma,
            "profile": self._profile if self.profile_check.isChecked() else None,
        }

    def _figure_size(self):
        return self.figure_width_spin.value(), self.figure_height_spin.value()

    def eventFilter(self, watched, event):
        if watched is getattr(self, "preview_area", None) and event.type() == QtCore.QEvent.Resize:
            self._fit_preview_canvas()
        return super().eventFilter(watched, event)

    def _fit_preview_canvas(self):
        if self.format_combo.currentData() in FIGURE_EXPORT_FORMATS:
            width, height = self._figure_size()
            ratio = width / height
        else:
            ratio = 0
        area = self.preview_area
        area_width, area_height = area.width(), area.height()
        if not area.isVisible():
            area_width, area_height = area.minimumWidth(), area.minimumHeight()
        canvas_width = min(area_width, round(area_height * ratio)) if ratio else area_width
        canvas_height = min(area_height, round(area_width / ratio)) if ratio else area_height
        self.preview_canvas.setGeometry(
            (area_width - canvas_width) // 2, (area_height - canvas_height) // 2,
            max(1, canvas_width), max(1, canvas_height),
        )
        scale = self.preview_canvas.device_pixel_ratio
        if ratio:
            # Keep font and margin proportions representative of the saved figure.
            preview_dpi = max(1, min(canvas_width / width, canvas_height / height)) * scale
            self.preview_figure.set_dpi(preview_dpi)
            self.preview_figure.set_size_inches(width, height, forward=False)
        else:
            self.preview_figure.set_dpi(100 * scale)
            self.preview_figure.set_size_inches(
                max(1, canvas_width) / 100, max(1, canvas_height) / 100, forward=False,
            )

    def _refresh_preview(self):
        bounds = self._preview_crop_bounds()
        cropped = crop_image(self._image, bounds)
        height, width = cropped.shape
        stride = max(1, int(np.ceil(max(height, width) / 1200.0)))
        displayed = cropped[::stride, ::stride]
        kind = str(self.format_combo.currentData())
        extent = self._crop_extent(bounds)
        if extent is None and stride > 1:
            extent = (-0.5, width - 0.5, height - 0.5, -0.5)
        self._fit_preview_canvas()
        if kind == "profile_csv":
            self.preview_figure.clear()
            axes = self.preview_figure.add_subplot(111)
            plot_roi_trace(axes, self._profile, self.colorbar_label_edit.text())
            self.preview_figure.tight_layout(pad=1)
        elif kind in {"tiff", "png_image"}:
            populate_raster_preview(
                self.preview_figure,
                displayed,
                cmap="gray" if kind == "tiff" else str(self.colormap_combo.currentData()),
                levels=self._selected_levels(),
                extent=extent,
            )
        else:
            populate_styled_figure(
                self.preview_figure,
                displayed,
                extent=extent,
                **self._appearance(),
            )
        self._update_estimate(kind, cropped)
        self.preview_canvas.draw_idle()

    def _update_estimate(self, kind, image):
        height, width = image.shape
        companion = self.companion_json_check.isChecked()
        files = "2 files including companion JSON" if companion else "1 file"
        if kind == "profile_csv":
            detail = f"{self._profile.values.size:,} data rows · size depends on textual values"
        elif kind in FIGURE_EXPORT_FORMATS:
            inches_x, inches_y = self._figure_size()
            dpi = self.dpi_spin.value()
            nx, ny = round(inches_x * dpi), round(inches_y * dpi)
            if kind == "png_styled":
                size = format_export_bytes(4 * nx * ny)
                detail = f"{nx:,} × {ny:,} px · {size} canvas before PNG compression"
            else:
                size = format_export_bytes(4 * nx * ny)
                detail = f"{inches_x:g} × {inches_y:g} in · {size} raster equivalent at {dpi} DPI"
        elif kind == "png_image":
            size = format_export_bytes(4 * width * height)
            detail = f"{width:,} × {height:,} px · {size} before PNG compression"
        else:
            size = format_export_bytes(image.nbytes)
            detail = f"{width:,} × {height:,} px · about {size} plus TIFF metadata"
        if self._batch_names:
            files = f"{len(self._batch_names)} figures · each"
        self.estimate_note.setText(f"{files} · {detail}")

    def write_figure(self, path=None):
        """Save a PNG image or styled figure using the preview options."""
        options = self.options()
        image = crop_image(self._image, options.crop_bounds)
        if options.format == "png_image":
            write_png(path or options.path, image, cmap=options.cmap, levels=self._selected_levels())
            return
        if options.format not in FIGURE_EXPORT_FORMATS:
            raise ValueError("Choose a styled figure format.")
        write_styled_figure(
            path or options.path, image,
            figure_size=options.figure_size, dpi=options.dpi,
            extent=self._crop_extent(options.crop_bounds), **self._appearance(),
        )

    def accept(self):
        entered = self.path_edit.text().strip()
        if not entered:
            self.path_edit.setFocus()
            return
        try:
            if self._batch_names:
                if Path(entered).expanduser().is_file():
                    raise ValueError("Choose a folder.")
            elif Path(entered).expanduser().is_dir():
                raise ValueError("Choose a file name.")
            options = self.options()
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid export path", str(exc))
            return
        targets = self.batch_paths() if self._batch_names else [options.path]
        if options.companion_json:
            targets.append(options.path.with_suffix(".json"))
        if any(path.is_dir() for path in targets):
            QtWidgets.QMessageBox.warning(self, "Invalid export path", "Choose a file name.")
            return
        existing = [str(path) for path in targets if path.exists()]
        conflicts = "\n".join(existing[:5])
        if len(existing) > 5:
            conflicts += f"\n… and {len(existing) - 5} more files"
        if existing and QtWidgets.QMessageBox.question(
            self, "Replace existing export?", conflicts,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        ) != QtWidgets.QMessageBox.Yes:
            return
        super().accept()

    def figure_settings(self, source_title, units):
        options = self.options()
        return {
            "format": options.format, "cmap": options.cmap, "area": self.area.currentData(),
            "crop": options.crop_bounds if self.area.currentData() == "custom" else None,
            "profile": self.profile_check.isChecked(), "dpi": options.dpi,
            "size": options.figure_size, "colorbar": options.colorbar,
            "labels": options.show_axis_labels, "ticks": options.show_ticks,
            "title": options.title if options.title != source_title else None,
            "units": units, "colorbar_label": options.colorbar_label,
            "limits": None if options.use_viewer_levels else options.manual_levels,
        }

    def restore_figure_settings(self, prefs, source_title, units):
        self.title_edit.setText(source_title)
        if not prefs:
            return
        for combo, key in ((self.format_combo, "format"), (self.colormap_combo, "cmap"), (self.area, "area")):
            index = combo.findData(prefs.get(key))
            if index >= 0:
                combo.setCurrentIndex(index)
        if prefs.get("crop"):
            x, y, w, h = prefs["crop"]
            if x + w <= self._image_shape[1] and y + h <= self._image_shape[0]:
                for spin, value in zip((self.crop_x_spin, self.crop_y_spin, self.crop_width_spin,
                                        self.crop_height_spin), (x, y, w, h)):
                    spin.setValue(value)
            else:
                self.area.setCurrentIndex(0)
        for check, key in ((self.profile_check, "profile"), (self.colorbar_check, "colorbar"),
                           (self.axis_labels_check, "labels"), (self.tick_labels_check, "ticks")):
            check.setChecked(prefs[key])
        self.dpi_spin.setValue(prefs["dpi"])
        self.figure_width_spin.setValue(prefs["size"][0])
        self.figure_height_spin.setValue(prefs["size"][1])
        if prefs.get("title") is not None:
            self.title_edit.setText(prefs["title"])
        if prefs.get("units") == units:
            self.colorbar_label_edit.setText(prefs["colorbar_label"])
            if prefs.get("limits"):
                self.viewer_levels_check.setChecked(False)
                self.minimum_spin.setValue(prefs["limits"][0])
                self.maximum_spin.setValue(prefs["limits"][1])

    def batch_paths(self):
        folder = Path(self.path_edit.text().strip()).expanduser()
        suffix = _IMAGE_EXPORT_FORMATS[self.format_combo.currentData()][1]
        return [folder / (name + suffix) for name in self._batch_names]

    def _use_profile_roi(self):
        if self._analysis:
            self.area.setCurrentIndex(self.area.findData("roi"))
            return
        if not self._profile_bounds:
            return
        x, y, width, height = self._profile_bounds
        self.crop_x_spin.setValue(int(x))
        self.crop_y_spin.setValue(int(y))
        self.crop_width_spin.setValue(max(1, int(width)))
        self.crop_height_spin.setValue(max(1, int(height)))
        self.crop_check.setChecked(True)

    def options(self):
        kind = str(self.format_combo.currentData())
        path = Path(self.path_edit.text().strip()).expanduser()
        expected_suffix = _IMAGE_EXPORT_FORMATS[kind][1]
        suffixes = {".tif", ".tiff"} if kind == "tiff" else {expected_suffix}
        if self._batch_names:
            path = self.batch_paths()[0]
        elif path.suffix.lower() not in suffixes:
            path = path.with_suffix(expected_suffix)
        crop = self._preview_crop_bounds() if kind != "profile_csv" else None
        return CurrentExportOptions(
            path=path.resolve(),
            format=kind,
            crop_bounds=crop,
            cmap=str(self.colormap_combo.currentData()),
            use_viewer_levels=self.viewer_levels_check.isChecked(),
            manual_levels=self._manual_levels(),
            colorbar=self.colorbar_check.isChecked(),
            title=self.title_edit.text().strip(),
            dpi=self.dpi_spin.value(),
            embed_tiff_metadata=self.embed_metadata_check.isChecked(),
            companion_json=self.companion_json_check.isChecked(),
            show_axis_labels=self.axis_labels_check.isChecked(),
            show_ticks=self.tick_labels_check.isChecked(),
            figure_size=self._figure_size(),
            colorbar_label=self.colorbar_label_edit.text().strip(),
        )


class BatchExportDialog(QtWidgets.QDialog):
    directorySelected = QtCore.Signal(str)

    def __init__(self, *, initial_directory, parent=None, has_denoised=False, result=None):
        super().__init__(parent)
        self.setWindowTitle("Export processed TIFFs")
        self.resize(560, 420)
        root = QtWidgets.QVBoxLayout(self)

        destination_group = QtWidgets.QGroupBox("Destination")
        destination_layout = QtWidgets.QHBoxLayout(destination_group)
        self.directory_edit = QtWidgets.QLineEdit(
            str(initial_directory)
        )
        self.browse_button = QtWidgets.QPushButton("Browse…")
        destination_layout.addWidget(self.directory_edit, 1)
        destination_layout.addWidget(self.browse_button)
        root.addWidget(destination_group)

        products_group = QtWidgets.QGroupBox("Products")
        products_layout = QtWidgets.QVBoxLayout(products_group)
        if result is not None:
            products = list(result.products.values())
            has_denoised = any(p.denoised_transmission is not None for p in products)
        availability = {
            "background": result is None or result.white is not None,
            "combined": True,
            "transmission": result is None or any(p.transmission is not None for p in products),
            "attenuation": result is None or any(p.attenuation is not None for p in products),
            "denoised_transmission": has_denoised,
            "denoising_difference": has_denoised,
        }
        self.category_checks = {}
        for key, label in (
            ("background", "Background references · white and dark"),
            ("combined", "Merged counts · before normalization"),
            ("transmission", "Original normalized transmission"),
            ("denoised_transmission", "Denoised transmission"),
            ("denoising_difference", "Denoised minus original transmission"),
            ("attenuation", "Attenuation · −log(transmission)"),
        ):
            checkbox = QtWidgets.QCheckBox(label)
            available = availability[key]
            checkbox.setChecked(available)
            checkbox.setEnabled(available)
            self.category_checks[key] = checkbox
            products_layout.addWidget(checkbox)
        root.addWidget(products_group)

        organization_group = QtWidgets.QGroupBox("Organization and metadata")
        organization_layout = QtWidgets.QVBoxLayout(organization_group)
        self.wrapper_check = QtWidgets.QCheckBox("Create neutron_imaging_export folder")
        self.destination_note = QtWidgets.QLabel()
        self.destination_note.setWordWrap(True)
        self.directory_edit.textChanged.connect(self._show_destination)
        self.wrapper_check.toggled.connect(self._show_destination)
        self._show_destination()
        self.subfolders_check = QtWidgets.QCheckBox(
            "Create a subfolder for each product category"
        )
        self.subfolders_check.setChecked(True)
        self.embed_metadata_check = QtWidgets.QCheckBox("Embed provenance in every TIFF")
        self.embed_metadata_check.setChecked(True)
        self.companion_json_check = QtWidgets.QCheckBox("Write metadata.json manifest")
        self.companion_json_check.setChecked(True)
        self.overwrite_check = QtWidgets.QCheckBox("Overwrite existing files")
        self.overwrite_check.setChecked(False)
        organization_layout.addWidget(self.wrapper_check)
        organization_layout.addWidget(self.subfolders_check)
        organization_layout.addWidget(self.destination_note)
        organization_layout.addWidget(self.embed_metadata_check)
        organization_layout.addWidget(self.companion_json_check)
        organization_layout.addWidget(self.overwrite_check)
        root.addWidget(organization_group)

        note = QtWidgets.QLabel(
            "Exports are float32 TIFFs. Metadata includes source filenames and tags, "
            "known exposures, total known exposure time, processing settings and time, "
            "and software versions."
        )
        note.setWordWrap(True)
        root.addWidget(note)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.browse_button.clicked.connect(self._browse)

    def _browse(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Choose TIFF export directory",
            str(Path(self.directory_edit.text()).expanduser()),
        )
        if directory:
            self.directory_edit.setText(directory)
            self.directorySelected.emit(str(Path(directory).expanduser().resolve()))

    def _destination(self):
        directory = Path(self.directory_edit.text().strip()).expanduser().resolve()
        return directory / "neutron_imaging_export" if self.wrapper_check.isChecked() else directory

    def _show_destination(self, *_):
        try:
            path = str(self._destination()) if self.directory_edit.text().strip() else ""
        except (ValueError, OSError, RuntimeError):
            path = ""
        self._valid_destination = bool(path)
        self.destination_note.setToolTip(path)
        self.destination_note.setText("Save to " + path.replace("/", "/\u200b") if path else "Choose an output folder.")

    def accept(self):
        if not self._valid_destination or self._destination().is_file():
            QtWidgets.QMessageBox.warning(self, "Invalid destination", "Choose an output folder.")
            return
        if not self.options().categories:
            QtWidgets.QMessageBox.warning(self, "No products", "Select at least one product.")
            return
        super().accept()

    def options(self):
        categories = tuple(
            key for key, checkbox in self.category_checks.items() if checkbox.isChecked()
        )
        return BatchExportOptions(
            directory=self._destination(),
            categories=categories,
            use_subfolders=self.subfolders_check.isChecked(),
            embed_tiff_metadata=self.embed_metadata_check.isChecked(),
            companion_json=self.companion_json_check.isChecked(),
            overwrite=self.overwrite_check.isChecked(),
        )
