"""Analyze and export scientific radiography images from Review."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets
import tifffile

from .export_dialogs import CurrentImageExportDialog, FIGURE_EXPORT_FORMATS
from .exporting import image_export_metadata, protect_input_files, safe_name
from .image_analysis import (
    ProfileFigureData,
    image_extent,
    roi_profile,
    write_profile_csv,
    write_profile_figure,
)
from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .workspace_widgets import COLORS, ImageCanvas, plot_widget


_PRODUCTS = {
    "Combined sample": ("combined", "Detector counts"),
    "White field": ("white", "Detector counts"),
    "Dark field": ("dark", "Detector counts"),
    "Transmission": ("transmission", "Transmission"),
    "Denoised transmission": ("denoised_transmission", "Transmission"),
    "Denoising difference": ("denoising_difference", "Δ transmission"),
    "Attenuation": ("attenuation", "Attenuation"),
}
@dataclass(frozen=True)
class RadiographyAnalysisSource:
    pane: str
    label: str
    image: np.ndarray
    product_name: str
    units: str
    metadata: Callable[[], dict]
    origin_xy: tuple[int, int] = (0, 0)
    spacing_mm: tuple[float, float] | None = None
    initial_roi: tuple[int, int, int, int] | None = None

    @classmethod
    def from_reduction(cls, pane, group, product, image, manifest, *, crop=None, **kwargs):
        code, units = _PRODUCTS[product]
        reference = code in {"white", "dark"}
        name = f"reference_{code}" if reference else f"{group}_{code}"
        label = product if reference else f"{group} · {product}"
        origin = (crop[2], crop[0]) if crop is not None else (0, 0)
        return cls(pane, label, image, name, units, manifest, origin_xy=origin, **kwargs)

    @property
    def coordinate_units(self):
        return "mm" if self.spacing_mm is not None else "px"

    @property
    def spacing(self):
        return self.spacing_mm or (1, 1)

    def extent(self, bounds):
        origin = tuple(index * pitch for index, pitch in zip(self.origin_xy, self.spacing))
        return image_extent(bounds, origin, self.spacing)

    def native_bounds(self, bounds):
        x, y, width, height = bounds
        return self.origin_xy[0] + x, self.origin_xy[1] + y, width, height


class RadiographyAnalysisDialog(QtWidgets.QDialog):
    """Measure a rectangle in a selected image and export the original values or a figure."""

    def __init__(self, sources, *, output_dir, source_groups, protected_paths=(), display=None, parent=None):
        super().__init__(parent)
        self._sources = tuple(sources)
        if not self._sources:
            raise ValueError("Open a radiography result before analyzing it.")
        self._output_dir = Path(output_dir).expanduser()
        self._source_groups = tuple(tuple(group) for group in source_groups)
        self._protected_paths = tuple(Path(path).expanduser().resolve() for path in protected_paths)
        self.setWindowTitle("Analyze radiography")
        self.resize(930, 740)
        layout = QtWidgets.QVBoxLayout(self)
        if len(self._sources) > 1:
            source_layout = QtWidgets.QHBoxLayout()
            source_layout.addWidget(QtWidgets.QLabel("Image"))
            self.source_choice = QtWidgets.QComboBox()
            for source in self._sources:
                self.source_choice.addItem(f"{source.pane} · {source.label}")
            source_layout.addWidget(self.source_choice, 1)
            layout.addLayout(source_layout)
            self.source_choice.currentIndexChanged.connect(self._show_source)
        else:
            self.source_choice = None

        self._display = display or {}
        self._display_by_quantity = {}
        self._display_quantity = None
        self.levels = ReconstructionLevels()
        self.canvas = ImageCanvas("Radiography image")
        layout.addWidget(ReconstructionLevelControls(self.levels, self.canvas.fit))
        layout.addWidget(self.canvas, 1)
        self.canvas.roi.addScaleHandle((0, 0), (1, 1))
        self.canvas.roi.translateSnap = self.canvas.roi.scaleSnap = True
        self.canvas.roi.setToolTip("Drag or resize the rectangle to measure the selected region.")

        options = QtWidgets.QHBoxLayout()
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["X", "Y"])
        self.statistic = QtWidgets.QComboBox()
        self.statistic.addItem("Mean", "mean")
        self.statistic.addItem("Sum", "sum")
        options.addWidget(QtWidgets.QLabel("Profile along"))
        options.addWidget(self.axis)
        options.addWidget(self.statistic)
        self.roi_label = QtWidgets.QLabel()
        options.addWidget(self.roi_label, 1)
        layout.addLayout(options)

        self.trace = plot_widget("ROI profile", "X", self.source.units)
        self.trace.setMaximumHeight(175)
        self.curve = self.trace.plot(pen=COLORS["teal"])
        layout.addWidget(self.trace)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        actions = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        export_data = actions.addButton("Export data…", QtWidgets.QDialogButtonBox.ActionRole)
        export_figure = actions.addButton("Export figure…", QtWidgets.QDialogButtonBox.ActionRole)
        export_data.clicked.connect(lambda: self._export(figure=False))
        export_figure.clicked.connect(lambda: self._export(figure=True))
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)

        self.levels.changed.connect(self._apply_display)
        self.canvas.roi.sigRegionChangeFinished.connect(self._update_profile)
        self.axis.currentTextChanged.connect(self._update_profile)
        self.statistic.currentIndexChanged.connect(self._update_profile)
        self._show_source()

    @property
    def source(self):
        return self._sources[self.source_choice.currentIndex() if self.source_choice is not None else 0]

    def _show_source(self, *_):
        source = self.source
        self.canvas.view_box.setAspectLocked(True, ratio=source.spacing[0] / source.spacing[1])
        with QtCore.QSignalBlocker(self.canvas.roi):
            self.canvas.set_image(source.image, title=source.label, reset=True)
            self.canvas.set_roi_visible(True, "profile")
            if source.initial_roi is not None:
                x, y, width, height = source.initial_roi
                self.canvas.roi.setPos((x, y))
                self.canvas.roi.setSize((width, height))
        if self._display_quantity != source.units:
            if self._display_quantity is not None:
                self._display_by_quantity[self._display_quantity] = self.levels.snapshot()
            initial = (self._display if source.units == self._sources[0].units
                       else {**self._display, "limits": None, "raw": False})
            self.levels.restore(self._display_by_quantity.get(source.units, initial))
            self._display_quantity = source.units
        self.levels.set_images(other.image for other in self._sources if other.units == source.units)
        self.status.clear()
        self._update_profile()

    def _limits(self):
        low, high = self.levels.limits
        if not self.levels.raw and self.source.product_name.endswith("_denoising_difference"):
            bound = max(abs(low), abs(high))
            return -bound, bound
        return low, high

    def _apply_display(self):
        self.canvas.set_display(colormap=self.levels.colormap, gamma=self.levels.gamma,
                                levels=self._limits())

    def _profile(self):
        x, y, width, height = self.canvas.roi_bounds()
        axis = self.axis.currentText()
        roi = self.source.image[y:y + height, x:x + width]
        native_x, native_y, _, _ = self.source.native_bounds((x, y, width, height))
        dimension = 0 if axis == "X" else 1
        start, length = (native_x, width) if axis == "X" else (native_y, height)
        indices = np.arange(start, start + length)
        coordinates = indices * self.source.spacing[dimension]
        return coordinates, indices, roi_profile(roi, axis, self.statistic.currentData()), roi

    def _update_profile(self, *_):
        coordinates, _, profile, _ = self._profile()
        self.curve.setData(coordinates, profile)
        self.trace.setLabel("bottom", f"{self.axis.currentText()} ({self.source.coordinate_units})")
        self.trace.setLabel("left", self.source.units)
        x, y, width, height = self.source.native_bounds(self.canvas.roi_bounds())
        self.roi_label.setText(f"ROI x={x}, y={y} · {width} × {height} px")

    def _export(self, *, figure):
        source = self.source
        height, width = source.image.shape
        bounds = self.canvas.roi_bounds()
        coordinates, _, profile, _ = self._profile()
        formats = FIGURE_EXPORT_FORMATS if figure else ("tiff", "profile_csv")
        dialog = CurrentImageExportDialog(
            image=source.image, image_name=safe_name(source.product_name),
            initial_directory=self._output_dir, colormap=self.levels.colormap,
            viewer_levels=self._limits(), profile_bounds=bounds,
            image_extent=source.extent((0, 0, width, height)),
            coordinate_labels=(f"X ({source.coordinate_units})", f"Y ({source.coordinate_units})"),
            intensity_label=source.units, gamma=self.levels.gamma,
            profile=ProfileFigureData(
                coordinates, profile, self.axis.currentText(), self.statistic.currentData(),
                source.extent(bounds), source.coordinate_units,
            ),
            initial_format=formats[0], allowed_formats=formats,
            companion_json=False, allow_metadata_options=False, parent=self,
        )
        dialog.title_edit.setText(source.label)
        try:
            if dialog.exec_() != QtWidgets.QDialog.Accepted:
                return
            options = dialog.options()
            if figure:
                self._protect_output(options.path)
                dialog.write_figure()
            elif options.format == "profile_csv":
                self._write_export(options.path, "profile")
            elif options.crop_bounds is not None:
                self._write_export(options.path, "roi", crop_bounds=options.crop_bounds)
            else:
                self._write_export(options.path, "image")
        except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
            self.status.setText(f"Export failed. {exc}")
        else:
            self.status.setText(f"Saved {options.path.name}")
        finally:
            dialog.deleteLater()

    def _protect_output(self, path):
        path = Path(path).expanduser()
        if any(path.resolve().is_relative_to(root) for root in self._protected_paths):
            raise ValueError("Choose a location outside the immutable checkpoints.")
        protect_input_files((path,), self._source_groups)
        return path

    def _write_export(self, path, kind, *, crop_bounds=None):
        path = self._protect_output(path)
        source = self.source
        bounds = self.canvas.roi_bounds()
        height, width = source.image.shape
        full_bounds = (0, 0, width, height)
        if kind in {"image", "roi"}:
            crop = (crop_bounds if crop_bounds is not None else bounds) if kind == "roi" else None
            x, y, w, h = crop or full_bounds
            image = source.image[y:y + h, x:x + w]
            metadata = image_export_metadata(source.metadata(), source.product_name, image, crop_bounds=crop)
            metadata.update(dtype=str(image.dtype), pane=source.pane, quantity=source.units,
                            native_pixel_origin_xy=list(source.native_bounds((x, y, w, h))[:2]),
                            detector_spacing_mm_xy=source.spacing_mm,
                            extent=source.extent((x, y, w, h)), coordinate_units=source.coordinate_units)
            path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(path, image, photometric="minisblack", metadata=None,
                             description=json.dumps(metadata, ensure_ascii=True, allow_nan=False))
            return

        coordinates, indices, profile, roi = self._profile()
        axis, statistic = self.axis.currentText(), self.statistic.currentData()
        if kind == "profile":
            write_profile_csv(path, coordinates, indices, profile, axis=axis, units=source.units,
                              statistic=statistic, coordinate_units=source.coordinate_units,
                              counts=np.count_nonzero(np.isfinite(roi), axis=0 if axis == "X" else 1),
                              provenance={"source_product": source.product_name, "source_pane": source.pane,
                                          "roi_native_xywh": " ".join(map(str, source.native_bounds(bounds)))})
        elif kind == "figure":
            write_profile_figure(path, source.image, source.extent(full_bounds), coordinates, profile,
                                 title=source.label, units=source.units, axis=axis, cmap=self.levels.colormap,
                                 levels=self._limits(), gamma=self.levels.gamma, coordinate_units=source.coordinate_units,
                                 roi_extent=source.extent(bounds), statistic=statistic)
        else:
            raise ValueError("Select a supported radiography export format.")
