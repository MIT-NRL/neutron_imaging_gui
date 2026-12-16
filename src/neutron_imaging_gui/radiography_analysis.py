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


class ReviewExport(QtCore.QObject):
    """Snapshot one visible pane and its measurement for a save operation."""

    figureSaved = QtCore.Signal()

    def __init__(self, source, *, output_dir, source_groups, protected_paths=(), display,
                 products=None, figure_settings=None, axis="X", statistic="mean", parent=None):
        super().__init__(parent)
        self.source = source
        self.axis = axis
        self.statistic = statistic
        self.display = display
        self.status = ""
        height, width = source.image.shape
        self.bounds = source.initial_roi or (0, 0, width, height)
        self._products = products or {}
        self._figure_settings = figure_settings if figure_settings is not None else {}
        self._output_dir = Path(output_dir).expanduser()
        self._source_groups = tuple(tuple(group) for group in source_groups)
        self._protected_paths = tuple(Path(path).expanduser().resolve() for path in protected_paths)

    def _profile(self):
        x, y, width, height = self.bounds
        axis = self.axis
        roi = self.source.image[y:y + height, x:x + width]
        native_x, native_y, _, _ = self.source.native_bounds((x, y, width, height))
        dimension = 0 if axis == "X" else 1
        start, length = (native_x, width) if axis == "X" else (native_y, height)
        indices = np.arange(start, start + length)
        coordinates = indices * self.source.spacing[dimension]
        return coordinates, indices, roi_profile(roi, axis, self.statistic), roi

    def _batch_groups(self):
        code = _PRODUCTS.get(self.source.product, (None,))[0]
        if code in (None, "dark", "white"):
            return []
        attr = "denoised_transmission" if code == "denoising_difference" else code
        return [name for name, product in self._products.items() if getattr(product, attr) is not None]

    def _export(self, *, figure, batch=False):
        source = self.source
        height, width = source.image.shape
        bounds = self.bounds
        coordinates, _, profile, _ = self._profile()
        formats = FIGURE_EXPORT_FORMATS if figure else ("tiff", "profile_csv")
        groups = self._batch_groups() if batch else []
        names = [safe_name(f"{group}_{_PRODUCTS[source.product][0]}") for group in groups]
        dialog = CurrentImageExportDialog(
            analysis=True, batch_names=names,
            image=source.image, image_name=safe_name(source.product_name),
            initial_directory=self._output_dir, colormap=self.display["colormap"],
            viewer_levels=self.display["levels"], profile_bounds=bounds,
            image_extent=source.extent((0, 0, width, height)),
            coordinate_labels=(f"X ({source.coordinate_units})", f"Y ({source.coordinate_units})"),
            intensity_label=source.units, gamma=self.display["gamma"],
            profile=ProfileFigureData(
                coordinates, profile, self.axis, self.statistic,
                source.extent(bounds), source.coordinate_units,
            ),
            initial_format=formats[0], allowed_formats=formats,
            companion_json=False, allow_metadata_options=False, parent=self.parent(),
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
                self._figure_settings.update(axis=self.axis, statistic=self.statistic)
                self.figureSaved.emit()
            elif options.format == "profile_csv":
                self._write_export(options.path, "profile")
            elif options.crop_bounds is not None:
                self._write_export(options.path, "roi", crop_bounds=options.crop_bounds)
            else:
                self._write_export(options.path, "image")
        except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
            self.status = f"Export failed. {exc}"
        else:
            self.status = (f"Saved {len(groups)} figures in {options.path.parent}" if batch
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
        progress = QtWidgets.QProgressDialog("Saving figures…", "Cancel", 0, len(paths), self.parent())
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumDuration(0)
        try:
            for index, (group, path) in enumerate(zip(groups, paths)):
                progress.setLabelText(f"Saving {index + 1} of {len(paths)} · {group}")
                progress.setValue(index)
                if progress.wasCanceled():
                    self.status = f"Canceled after saving {index} of {len(paths)} figures."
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
        bounds = self.bounds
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
        axis, statistic = self.axis, self.statistic
        if kind == "profile":
            write_profile_csv(path, coordinates, indices, profile, axis=axis, units=source.units,
                              statistic=statistic, coordinate_units=source.coordinate_units,
                              counts=np.count_nonzero(np.isfinite(roi), axis=0 if axis == "X" else 1),
                              provenance={"source_product": source.product_name, "source_pane": source.pane,
                                          "roi_native_xywh": " ".join(map(str, source.native_bounds(bounds)))})
        elif kind == "figure":
            write_profile_figure(path, source.image, source.extent(full_bounds), coordinates, profile,
                                 title=source.label, units=source.units, axis=axis, cmap=self.display["colormap"],
                                 levels=self.display["levels"], gamma=self.display["gamma"], coordinate_units=source.coordinate_units,
                                 roi_extent=source.extent(bounds), statistic=statistic)
        else:
            raise ValueError("Select a supported radiography export format.")
