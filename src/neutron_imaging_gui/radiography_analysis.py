"""Analyze and export scientific radiography images from Review."""

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets
import tifffile

from .export_dialogs import CurrentImageExportDialog, FIGURE_EXPORT_FORMATS
from .exporting import crop_image, image_export_metadata, protect_input_files, safe_name, write_styled_figure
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
    "Merged counts": ("combined", "Detector counts"),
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
    product: str = ""

    @classmethod
    def from_reduction(cls, pane, group, product, image, manifest, *, crop=None, **kwargs):
        code, units = _PRODUCTS[product]
        reference = code in {"white", "dark"}
        name = f"reference_{code}" if reference else f"{group}_{code}"
        label = product if reference else f"{group} · {product}"
        origin = (crop[2], crop[0]) if crop is not None else (0, 0)
        return cls(pane, label, image, name, units, manifest, origin_xy=origin, product=product, **kwargs)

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

    figureSaved = QtCore.Signal()

    def __init__(self, sources, *, output_dir, source_groups, protected_paths=(), display=None,
                 products=None, figure_settings=None, parent=None):
        super().__init__(parent)
        self._products = products or {}
        self._figure_settings = figure_settings if figure_settings is not None else {}
        self._sources = tuple(sources)
        if not self._sources:
            raise ValueError("Open a radiography result before analyzing it.")
        self._output_dir = Path(output_dir).expanduser()
        self._source_groups = tuple(tuple(group) for group in source_groups)
        self._protected_paths = tuple(Path(path).expanduser().resolve() for path in protected_paths)
        self.setWindowTitle("Radiography · Analysis and export")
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
        self.axis.setCurrentText(self._figure_settings.get("axis", "X"))
        self.statistic.setCurrentIndex(max(0, self.statistic.findData(self._figure_settings.get("statistic"))))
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
        export_data = actions.addButton("Save TIFF or profile CSV…", QtWidgets.QDialogButtonBox.ActionRole)
        export_figure = actions.addButton("Save one figure…", QtWidgets.QDialogButtonBox.ActionRole)
        self.batch_button = actions.addButton("Save figures for all samples…", QtWidgets.QDialogButtonBox.ActionRole)
        self.batch_button.clicked.connect(lambda: self._export(figure=True, batch=True))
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
            if source.initial_roi is not None and self._display_quantity is None:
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
        self.levels.set_images([source.image])
        count = len(self._batch_groups())
        self.batch_button.setEnabled(count > 0)
        self.batch_button.setText(f"Save all sample figures ({count})…" if count else "Save all sample figures…")
        self.batch_button.setToolTip(f"Save {source.product} for each sample using the same style and ROI."
                                     if count else "Choose a sample product instead of a reference image.")
        self.status.setText("The rectangle defines the profile. Choose the image area when saving.")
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

    def _batch_groups(self):
        code = _PRODUCTS.get(self.source.product, (None,))[0]
        if code in (None, "dark", "white"):
            return []
        attr = "denoised_transmission" if code == "denoising_difference" else code
        return [name for name, product in self._products.items() if getattr(product, attr) is not None]

    def _export(self, *, figure, batch=False):
        source = self.source
        height, width = source.image.shape
        bounds = self.canvas.roi_bounds()
        coordinates, _, profile, _ = self._profile()
        formats = FIGURE_EXPORT_FORMATS if figure else ("tiff", "profile_csv")
        groups = self._batch_groups() if batch else []
        names = [safe_name(f"{group}_{_PRODUCTS[source.product][0]}") for group in groups]
        dialog = CurrentImageExportDialog(
            analysis=True, batch_names=names,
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
        try:
            if figure:
                dialog.restore_figure_settings(self._figure_settings, source.label, source.units)
            else:
                dialog.setWindowTitle("Save scientific TIFF or ROI profile")
            if dialog.exec_() != QtWidgets.QDialog.Accepted:
                return
            options = dialog.options()
            if figure:
                if batch:
                    if not self._write_batch(dialog, groups, bounds):
                        return
                else:
                    self._protect_outputs([options.path])
                    dialog.write_figure()
                self._figure_settings.update(dialog.figure_settings(source.label, source.units))
                self._figure_settings.update(axis=self.axis.currentText(), statistic=self.statistic.currentData())
                self.figureSaved.emit()
            elif options.format == "profile_csv":
                self._write_export(options.path, "profile")
            elif options.crop_bounds is not None:
                self._write_export(options.path, "roi", crop_bounds=options.crop_bounds)
            else:
                self._write_export(options.path, "image")
        except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
            self.status.setText(f"Export failed. {exc}")
        else:
            self.status.setText(f"Saved {len(groups)} figures in {options.path.parent}" if batch
                                else f"Saved {options.path}")
        finally:
            dialog.deleteLater()

    def _write_batch(self, dialog, groups, bounds):
        paths = dialog.batch_paths()
        if len({str(path.resolve()).casefold() for path in paths}) != len(paths):
            raise ValueError("Sample names produce duplicate filenames. Rename the groups before exporting.")
        self._protect_outputs(paths)
        source = self.source
        code = _PRODUCTS[source.product][0]
        options = dialog.options()
        x, y, w, h = bounds
        progress = QtWidgets.QProgressDialog("Saving figures…", "Cancel", 0, len(paths), self)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumDuration(0)
        try:
            for index, (group, path) in enumerate(zip(groups, paths)):
                progress.setLabelText(f"Saving {index + 1} of {len(paths)} · {group}")
                progress.setValue(index)
                if progress.wasCanceled():
                    self.status.setText(f"Canceled after saving {index} of {len(paths)} figures.")
                    return False
                product = self._products[group]
                image = (product.denoised_transmission - product.transmission
                         if code == "denoising_difference" else getattr(product, code))
                appearance = dialog._appearance()
                if options.title == source.label:
                    appearance["title"] = f"{group} · {source.product}"
                if (profile := appearance["profile"]) is not None:
                    values = roi_profile(image[y:y+h, x:x+w], profile.axis, profile.statistic)
                    appearance["profile"] = replace(profile, values=values)
                write_styled_figure(path, crop_image(image, options.crop_bounds),
                                    figure_size=options.figure_size, dpi=options.dpi,
                                    extent=dialog._crop_extent(options.crop_bounds), **appearance)
                del image
            progress.setValue(len(paths))
            return True
        finally:
            progress.close()
            progress.deleteLater()

    def _protect_outputs(self, paths):
        for path in paths:
            if any(path.resolve().is_relative_to(root) for root in self._protected_paths):
                raise ValueError("Choose a location outside the immutable checkpoints.")
        protect_input_files(paths, self._source_groups)

    def _write_export(self, path, kind, *, crop_bounds=None):
        path = Path(path).expanduser()
        self._protect_outputs([path])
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
