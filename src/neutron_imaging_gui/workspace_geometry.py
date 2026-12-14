"""Measured geometry, reconstructed-volume views and an explicit demo mode."""

from __future__ import annotations

import math
from threading import Event

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .workspace_widgets import COLORS, ImageCanvas, plot_widget


_COLORS = ("#69b6ff", "#e7b768", "#b393ef")
_VIEW_AXES = ((2, 1), (1, 0), (2, 0))  # Horizontal, vertical in axial, sagittal, coronal.
_SLICE_AXES = (0, 2, 1)  # Axis normal to each view.
_TILT_MAX_PIXELS = 6_000_000
_TILT_MAX_BYTES = 128 * 1024**2
_SLICE_READ_BATCH_BYTES = 128 * 1024**2
_AXIAL_CACHE_BYTES = 64 * 1024**2


def _tilt_matrix(shape, spacing, degrees):
    """Map centered output Z,Y indices to source indices at physical X tilt."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    ratio = spacing[0] / spacing[1]
    matrix = np.array([[c, -s / ratio], [s * ratio, c]])
    midpoint = (np.asarray(shape[:2]) - 1) / 2
    return matrix, midpoint - matrix @ midpoint


def _max_volume_tilt(volume, shape, spacing):
    """Bound first-render work, including checkpoint chunk decompression."""
    z, y, x = shape
    if min(shape) < 2 or y * x + z * x + z * y > _TILT_MAX_PIXELS:
        return 0
    ratio = spacing[0] / spacing[1]
    if not ratio or not math.isfinite(ratio) or not math.isfinite(1 / ratio):
        return 0
    dtype_size = max(4, np.dtype(getattr(volume, "dtype", np.float32)).itemsize)
    chunks = getattr(volume, "chunks", None) or (1, 1, 1)

    def read_size(extents):
        # A requested span may start at the last voxel of a chunk. Include the
        # resulting edge chunk and account for all the voxels a codec decodes.
        return math.prod(min(size, math.ceil((span + chunk - 1) / chunk) * chunk)
                         for span, chunk, size in zip(extents, chunks, shape))

    for degrees in (15, 10, 5, 2, 1):
        s = math.sin(math.radians(degrees))
        axial_z = math.ceil(min(z, s * (y - 1) / ratio + 2))
        coronal_y = math.ceil(min(y, s * (z - 1) * ratio + 2))
        if axial_z == z or coronal_y == y:
            continue
        total = read_size((axial_z, y, x)) + read_size((z, coronal_y, x)) + read_size((z, y, 1))
        if total * dtype_size <= _TILT_MAX_BYTES:
            return degrees
    return 0


def _tilted_plane(volume, shape, matrix, offset, axis, position):
    """Read a sagittal plane or an axial/coronal bounding slab for X tilt."""
    if axis == 2:
        from scipy.ndimage import affine_transform

        plane = np.asarray(volume[:, :, position], dtype=np.float32)
        return affine_transform(plane, matrix, offset, order=1, cval=np.nan, prefilter=False)

    other = 1 - axis
    coords = matrix[:, other, None] * np.arange(shape[other])
    coords += (matrix[:, axis] * position + offset)[:, None]
    limits = np.asarray(shape[:2])[:, None] - 1
    valid = np.all((coords >= -1e-7) & (coords <= limits + 1e-7), axis=0)
    result = np.full((shape[other], shape[2]), np.nan, dtype=np.float32)
    if not valid.any():
        return result
    coords = np.clip(coords[:, valid], 0, limits)
    lower = np.floor(coords).astype(np.intp)
    upper = np.minimum(lower + 1, limits)
    start = lower.min(axis=1, keepdims=True)
    stop = upper.max(axis=1) + 1
    slab = np.asarray(volume[tuple(slice(int(lo), int(hi)) for lo, hi in zip(start[:, 0], stop))
                             + (slice(None),)], dtype=np.float32)
    dz, dy = (coords - lower).astype(np.float32)[:, :, None]
    z0, y0 = lower - start
    z1, y1 = upper - start
    values = slab[z0, y0] * ((1 - dz) * (1 - dy))
    values += slab[z1, y0] * (dz * (1 - dy))
    values += slab[z0, y1] * ((1 - dz) * dy)
    values += slab[z1, y1] * (dz * dy)
    result[valid] = values
    return result


def _orthogonal_plane(volume, axis, position, cancelled):
    selection = [slice(None)] * 3
    selection[axis] = position
    chunks = getattr(volume, "chunks", None)
    if axis == 0 or not chunks:
        return np.asarray(volume[tuple(selection)])

    # A side view may touch thousands of compressed chunks. Read at chunk-aligned
    # Z boundaries so obsolete requests can stop without decoding a full plane.
    depth = volume.shape[0]
    width = volume.shape[3 - axis]
    chunks_across = math.ceil(width / chunks[3 - axis])
    bytes_per_chunk_row = chunks_across * math.prod(chunks) * volume.dtype.itemsize
    step = chunks[0] * max(1, _SLICE_READ_BATCH_BYTES // bytes_per_chunk_row)
    if step >= depth:
        return np.asarray(volume[tuple(selection)])

    image = np.empty((depth, width), dtype=volume.dtype)
    for start in range(0, depth, step):
        if cancelled.is_set():
            return None
        stop = min(start + step, depth)
        selection[0] = slice(start, stop)
        image[start:stop] = volume[tuple(selection)]
    return image


class _SliceSignals(QtCore.QObject):
    finished = QtCore.Signal(object, object, object, str)


class _SliceRead(QtCore.QRunnable):
    def __init__(self, volume, request, transform):
        super().__init__()
        self.volume = volume
        self.request = request
        self.transform = transform
        self.cancelled = Event()
        self.signals = _SliceSignals()

    def run(self):
        _, view, position = self.request
        axis = _SLICE_AXES[view]
        try:
            image = None
            axial_cache = None
            if not self.cancelled.is_set():
                if self.transform is not None:
                    image = _tilted_plane(self.volume, self.volume.shape, *self.transform, axis, position)
                else:
                    chunks = getattr(self.volume, "chunks", None)
                    depth = chunks[0] if chunks and axis == 0 else 1
                    # Respect both the interactive read limit and the retained
                    # cache budget. A large chunk still allows a single plane.
                    if 1 < depth < self.volume.shape[0] and (
                        depth * math.prod(self.volume.shape[1:]) * self.volume.dtype.itemsize
                        <= min(_AXIAL_CACHE_BYTES, _SLICE_READ_BATCH_BYTES)
                    ):
                        start = position // depth * depth
                        slab = np.asarray(self.volume[start:start + depth])
                        image = slab[position - start]
                        axial_cache = (start, slab)
                    else:
                        image = _orthogonal_plane(self.volume, axis, position, self.cancelled)
        except Exception as exc:
            self.signals.finished.emit(self.request, None, None, str(exc) or type(exc).__name__)
        else:
            self.signals.finished.emit(self.request, image, axial_cache, "")


def _label(text: str, *, muted: bool = False) -> QtWidgets.QLabel:
    widget = QtWidgets.QLabel(text)
    widget.setWordWrap(True)
    if muted:
        widget.setProperty("muted", True)
    return widget


def _clear(canvas: ImageCanvas) -> None:
    canvas.set_image(None)
    canvas.set_crosshair()


def _shared_percentile_levels(arrays, low, high):
    samples = np.concatenate([array.ravel() for array in arrays])
    samples = samples[np.isfinite(samples)]
    if not samples.size:
        return (0.0, 1.0)
    bottom, top = map(float, np.percentile(samples, [low, high]))
    if top <= bottom:
        top = bottom + max(1e-6, abs(bottom) * 1e-6)
    return bottom, top


def _positive_pitch(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be positive and finite") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _coordinate_triplet(values, name, *, positive=False):
    try:
        values = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain three finite Z,Y,X values") from exc
    if len(values) != 3 or any(not math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain three finite Z,Y,X values")
    if positive and any(value <= 0 for value in values):
        raise ValueError(f"{name} must contain positive pitches")
    return values


def _set_pixel_aspect(canvas, ratio):
    if canvas.view_box.state["aspectLocked"] != ratio:
        canvas.view_box.setAspectLocked(True, ratio=ratio)


class GeometryPanel(QtWidgets.QWidget):
    """Compare geometry at three independently selected sample heights."""

    rowsChanged = QtCore.Signal(list)

    def __init__(self, demo, parent=None):
        super().__init__(parent)
        self.demo = demo
        self.center = float(demo.center)
        self.roll = float(demo.roll)
        self._available = True
        self._updating = False
        self._depth = int(demo.volume.shape[0])
        self._real = False
        self._projection = None
        self._geometry = {}
        self._real_slices = {}
        self._pixel_size_mm = float(demo.pixel_size_mm)
        self._pixel_height_mm = self._pixel_size_mm
        self._slice_arrays = []
        self._display = {"colormap": "gray", "gamma": 1.0, "low": 0.5, "high": 99.5}
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.notice = _label(
            "DEMO · Synthetic geometry and reconstruction previews. "
            "Compare the top, middle and bottom of the sample together.",
            muted=True,
        )
        root.addWidget(self.notice)
        toolbar = QtWidgets.QHBoxLayout()
        toolbar.addWidget(_label("Slice comparison"))
        self.comparison_combo = QtWidgets.QComboBox()
        self.comparison_combo.addItems(["Current settings", "Uncorrected reference"])
        toolbar.addWidget(self.comparison_combo)
        toolbar.addStretch(1)
        self.shared_levels = QtWidgets.QCheckBox("Shared levels")
        self.shared_levels.setChecked(True)
        self.shared_zoom = QtWidgets.QCheckBox("Shared zoom")
        self.shared_zoom.setChecked(True)
        toolbar.addWidget(self.shared_levels)
        toolbar.addWidget(self.shared_zoom)
        self.fit_button = QtWidgets.QPushButton("Fit views")
        self.fit_button.setToolTip("Fit all three slices to their panels.")
        toolbar.addWidget(self.fit_button)
        root.addLayout(toolbar)

        self.content = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.content.setChildrenCollapsible(False)
        overview = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        overview.setChildrenCollapsible(False)
        self.projection_canvas = ImageCanvas("Projection · rotation axis and slice heights")
        overview.addWidget(self.projection_canvas)
        self.fit_plot = plot_widget(
            title="Rotation center by detector row", x_label="Center (px)", y_label="Row (z)"
        )
        self.fit_plot.getViewBox().invertY(True)
        self.fit_plot.setMinimumHeight(150)
        self.score_plot = plot_widget(
            title="Learned center sweep", x_label="Candidate center (prepared px)", y_label="Model score"
        )
        self.score_curve = self.score_plot.plot(pen=pg.mkPen("#69b6ff", width=2), symbol="o")
        self.score_marker = pg.InfiniteLine(angle=90, pen=pg.mkPen("#f3cf85", width=1.5))
        self.score_plot.addItem(self.score_marker)
        self.diagnostic_plots = QtWidgets.QStackedWidget()
        self.diagnostic_plots.addWidget(self.fit_plot)
        self.diagnostic_plots.addWidget(self.score_plot)
        overview.addWidget(self.diagnostic_plots)
        overview.setStretchFactor(0, 3)
        overview.setStretchFactor(1, 2)
        self.content.addWidget(overview)

        slices = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        slices.setChildrenCollapsible(False)
        self.slice_canvases = []
        self.row_spins = []
        self.position_labels = []
        self._row_lines = []
        default_rows = [round((self._depth - 1) * fraction) for fraction in (0.1, 0.5, 0.9)]
        for name, row, color in zip(("Top", "Middle", "Bottom"), default_rows, _COLORS):
            card = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(card)
            layout.setContentsMargins(4, 4, 4, 4)
            heading = QtWidgets.QHBoxLayout()
            title = _label(name)
            title.setStyleSheet(f"font-weight: 600; color: {color};")
            heading.addWidget(title)
            heading.addStretch(1)
            heading.addWidget(_label("z"))
            spin = QtWidgets.QSpinBox()
            spin.setRange(0, self._depth - 1)
            spin.setValue(row)
            spin.setKeyboardTracking(False)
            spin.setToolTip("Detector row / reconstruction depth, counted from the top")
            heading.addWidget(spin)
            layout.addLayout(heading)
            position = _label("", muted=True)
            layout.addWidget(position)
            canvas = ImageCanvas(f"{name} · axial reconstruction")
            canvas.setMinimumHeight(220)
            layout.addWidget(canvas, 1)
            slices.addWidget(card)
            self.slice_canvases.append(canvas)
            self.row_spins.append(spin)
            self.position_labels.append(position)
            line = pg.InfiniteLine(pos=row, angle=0, movable=False, pen=pg.mkPen(color, width=1.5))
            self.projection_canvas.plot.addItem(line)
            self._row_lines.append(line)
            spin.valueChanged.connect(self._rows_changed)
        self.content.addWidget(slices)
        self.content.setStretchFactor(0, 2)
        self.content.setStretchFactor(1, 3)
        root.addWidget(self.content, 1)
        self.empty_label = _label(
            "Geometry previews are available for the synthetic demo only. "
            "Imported TIFFs have no reconstruction preview in this GUI phase.",
            muted=True,
        )
        self.empty_label.setAlignment(QtCore.Qt.AlignCenter)
        self.empty_label.hide()
        root.addWidget(self.empty_label, 1)

        self._axis_curve = self.projection_canvas.plot.plot(pen=pg.mkPen("#f3cf85", width=2))
        # ImageItem places the center of detector pixel (0, 0) at (0.5, 0.5).
        self._axis_curve.setPos(.5, .5)
        self._fit_curve = self.fit_plot.plot(pen=pg.mkPen("#69b6ff", width=2))
        self._fit_points = self.fit_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=8,
            symbolBrush=[pg.mkBrush(color) for color in _COLORS],
            symbolPen=None,
        )
        self.comparison_combo.currentIndexChanged.connect(self._refresh)
        self.shared_levels.toggled.connect(self._apply_slice_display)
        self.shared_zoom.toggled.connect(self._link_zoom)
        self.fit_button.clicked.connect(self.fit)
        self._link_zoom(True)
        self._refresh()

    @property
    def rows(self) -> list[int]:
        return [spin.value() for spin in self.row_spins]

    def _rows_changed(self, _value=None):
        if self._updating:
            return
        self._refresh()
        self.rowsChanged.emit(self.rows)

    def update_geometry(self, center, roll, rows=None, show_uncorrected=False):
        center, roll = float(center), float(roll)
        if not math.isfinite(center) or not math.isfinite(roll):
            raise ValueError("Geometry values must be finite")
        if rows is not None and len(rows) != 3:
            raise ValueError("Select exactly three detector rows: top, middle and bottom")
        if self._real and (center != self.center or roll != self.roll):
            # Reconstructions belong to the geometry that produced them.
            self._real_slices.clear()
        self.center, self.roll = center, roll
        self._updating = True
        try:
            if rows is not None:
                for spin, row in zip(self.row_spins, rows):
                    spin.setValue(int(row))
            self.comparison_combo.setCurrentIndex(1 if show_uncorrected else 0)
        finally:
            self._updating = False
        self._refresh()

    def set_real_data(
        self,
        projection,
        geometry=None,
        slices=None,
        rows=None,
        pixel_size_mm=0.05,
        pixel_height_mm=None,
    ):
        """Show one measured projection and optional actual reconstruction slices.

        ``geometry`` is an ``advanced.estimate_geometry`` result. ``slices`` is a
        mapping from detector row to a 2-D reconstruction, or three arrays in
        the order of ``rows``. Changing geometry invalidates these reconstructions;
        moving a row displays only a reconstruction already available for it.
        No synthetic reconstruction is generated in this mode.
        ``pixel_size_mm`` calibrates detector columns; ``pixel_height_mm``
        calibrates detector rows and defaults to the column pitch.
        """
        pixel_size_mm = _positive_pitch(pixel_size_mm, "Pixel width")
        pixel_height_mm = _positive_pitch(
            pixel_size_mm if pixel_height_mm is None else pixel_height_mm, "Pixel height"
        )
        if projection is None:
            self._real = True
            self._projection = None
            self._real_slices.clear()
            self.set_available(False)
            return
        projection = np.asarray(projection)
        if projection.ndim != 2 or min(projection.shape) < 1:
            raise ValueError("A nonempty measured 2-D projection is required")
        geometry = dict(geometry or {})
        # Geometry estimates may carry their own detector pitch ratio. Keep
        # this ratio for the fitted axis while calibrating labels separately.
        geometry["pixel_width"] = _positive_pitch(
            geometry.get("pixel_width", pixel_size_mm), "Geometry pixel width"
        )
        geometry["pixel_height"] = _positive_pitch(
            geometry.get("pixel_height", pixel_height_mm), "Geometry pixel height"
        )
        center = float(
            geometry.get("center_col", geometry.get("center", (projection.shape[1] - 1) / 2))
        )
        roll = float(geometry.get("roll_deg") or 0)
        if not math.isfinite(center) or not math.isfinite(roll):
            raise ValueError("Geometry values must be finite")
        selected_rows = (
            [round((projection.shape[0] - 1) * f) for f in (0.1, 0.5, 0.9)]
            if rows is None
            else [int(row) for row in rows]
        )
        if len(selected_rows) != 3 or any(
            row < 0 or row >= projection.shape[0] for row in selected_rows
        ):
            raise ValueError("Select three detector rows within the measured projection")
        if slices is None:
            real_slices = {}
        elif hasattr(slices, "items"):
            real_slices = {int(row): np.asarray(array) for row, array in slices.items()}
        else:
            if len(slices) != 3:
                raise ValueError(
                    "Supply three actual reconstruction slices, or a row-to-array mapping"
                )
            real_slices = {row: np.asarray(array) for row, array in zip(selected_rows, slices)}
        if any(array.ndim != 2 or min(array.shape) < 1 for array in real_slices.values()):
            raise ValueError("Actual reconstruction slices must be nonempty 2-D arrays")
        self._real = True
        self._projection = projection
        self._geometry = geometry
        self._real_slices = real_slices
        self._pixel_size_mm = float(pixel_size_mm)
        self._pixel_height_mm = float(pixel_height_mm)
        self._depth = projection.shape[0]
        self.center, self.roll = center, roll
        self._updating = True
        try:
            for spin, row in zip(self.row_spins, selected_rows):
                spin.setRange(0, self._depth - 1)
                spin.setValue(row)
            self.comparison_combo.setCurrentIndex(0)
        finally:
            self._updating = False
        self.set_available(True)

    def _refresh(self, *_args):
        if self._updating or not self._available:
            return
        corrected = self.comparison_combo.currentIndex() == 0
        rows = self.rows
        for position, row, line in zip(self.position_labels, rows, self._row_lines):
            position.setText(
                f"{100 * row / max(1, self._depth - 1):.0f}% height · "
                f"{row * self._pixel_height_mm:.2f} mm from top"
            )
            line.setValue(row + .5)
        detector_rows = np.arange(self._depth, dtype=float)
        reference_row = (
            float(self._geometry.get("reference_row", (self._depth - 1) / 2))
            if self._real
            else (self._depth - 1) / 2
        )
        pitch_ratio = (
            (
                float(self._geometry.get("pixel_height", 1))
                / float(self._geometry.get("pixel_width", 1))
            )
            if self._real
            else 1
        )
        axis = (
            self.center
            + (detector_rows - reference_row) * np.tan(np.deg2rad(self.roll)) * pitch_ratio
        )
        self.projection_canvas.set_image(
            self._projection if self._real else self.demo.projection(corrected=corrected)
        )
        _set_pixel_aspect(self.projection_canvas, self._pixel_size_mm / self._pixel_height_mm)
        self._axis_curve.setData(axis, detector_rows)
        self._fit_curve.setData(axis, detector_rows)
        candidates = self._geometry.get("candidate_centers", []) if self._real else []
        scores = self._geometry.get("candidate_scores", []) if self._real else []
        if len(candidates) > 1 and len(candidates) == len(scores):
            self.score_curve.setData(candidates, scores)
            self.score_marker.setValue(self.center)
            self.score_plot.setTitle(f"Learned center sweep · working center {self.center:.2f} px")
            self.score_plot.setXRange(min(candidates), max(candidates), padding=.05)
            self.score_plot.setYRange(0, 1, padding=.03)
            self.diagnostic_plots.setCurrentWidget(self.score_plot)
        else:
            self.diagnostic_plots.setCurrentWidget(self.fit_plot)
        if self._real:
            measured_centers = self._geometry.get("centers")
            measured_rows = self._geometry.get("rows")
            if (
                measured_centers is not None
                and measured_rows is not None
                and len(measured_centers)
                and len(measured_rows)
            ):
                inliers = self._geometry.get("inliers")
                brushes = (pg.mkBrush("#69b6ff") if inliers is None else
                           [pg.mkBrush("#69b6ff" if keep else "#df8770") for keep in inliers])
                self._fit_points.setData(measured_centers, measured_rows, symbolBrush=brushes)
                self.fit_plot.setTitle("Measured centers and working axis")
            else:
                self._fit_points.clear()
                self.fit_plot.setTitle("Working axis model (not measured)")
        else:
            self._fit_points.setData(axis[rows], rows)
        self.fit_plot.setYRange(-0.5, self._depth - 0.5, padding=0)
        extent = max(1.5, float(np.ptp(axis)) * 0.75)
        left, right = self.center - extent, self.center + extent
        if self._real and self._fit_points.xData is not None:
            left = min(left, float(np.min(self._fit_points.xData)) - .2)
            right = max(right, float(np.max(self._fit_points.xData)) + .2)
        self.fit_plot.setXRange(left, right, padding=0)
        self._slice_arrays = (
            [self._real_slices.get(row) for row in rows]
            if self._real
            else [
                self.demo.slice(row, center=self.center, roll=self.roll, corrected=corrected)
                for row in rows
            ]
        )
        for canvas, array in zip(self.slice_canvases, self._slice_arrays):
            canvas.set_image(array)
        if self._real:
            readout = f"Prepared center {self.center:.3f} px at row {reference_row:g} · apparent roll {self.roll:+.4f}°"
            loading = self._geometry.get("loading")
            if loading:
                by, bx = loading["binning"]
                y0, _, x0, _ = loading.get("crop") or (0, 0, 0, 0)
                native_x = x0 + (self.center + .5) * bx - .5
                native_y = y0 + (reference_row + .5) * by - .5
                readout += f" · native column {native_x:.3f} at row {native_y:g}"
            pairs = self._geometry.get("pair_measurements")
            if pairs:
                centers = [pair["center"] for pair in pairs]
                rolls = [pair["roll_deg"] for pair in pairs]
                readout += (f"\n{len(pairs)} LEAP pairs · centers {min(centers):.3f} to {max(centers):.3f} px"
                            f" · rolls {min(rolls):+.4f}° to {max(rolls):+.4f}°")
            residuals = self._geometry.get("residuals")
            if residuals is not None and len(residuals):
                accepted = np.asarray(residuals)
                if self._geometry.get("inliers") is not None:
                    accepted = accepted[np.asarray(self._geometry["inliers"], dtype=bool)]
                if accepted.size:
                    rms = np.sqrt(np.mean(accepted ** 2))
                    readout += f"\nFit RMS {rms:.3f} px · {accepted.size}/{len(residuals)} observations accepted"
                    if accepted.size < len(residuals):
                        readout += " · orange points excluded"
            self.notice.setText(
                readout + "\n"
                + (
                    "Actual reconstruction previews shown at available rows."
                    if any(array is not None for array in self._slice_arrays)
                    else "Run reconstruction previews to inspect the selected geometry."
                )
            )
        self._apply_slice_display()

    def _apply_slice_display(self, *_args):
        if not self._available or not self._slice_arrays:
            return
        arrays = [array for array in self._slice_arrays if array is not None]
        if not arrays:
            return
        options = dict(self._display)
        if self.shared_levels.isChecked() and options.get("levels") is None:
            options["levels"] = _shared_percentile_levels(
                arrays, options.get("low", 0.5), options.get("high", 99.5)
            )
        for canvas in self.slice_canvases:
            canvas.set_display(**options)

    def set_display(self, **kwargs):
        self._display.update(kwargs)
        if self._available:
            self.projection_canvas.set_display(**self._display)
            self._apply_slice_display()

    def _link_zoom(self, enabled):
        anchor = self.slice_canvases[0].view_box if enabled else None
        for canvas in self.slice_canvases[1:]:
            canvas.view_box.setXLink(anchor)
            canvas.view_box.setYLink(anchor)

    def fit(self):
        for canvas in [self.projection_canvas, *self.slice_canvases]:
            canvas.fit()

    def set_available(self, available: bool):
        self._available = bool(available)
        if self._real and self._projection is None:
            self._available = False
        self.content.setVisible(self._available)
        self.empty_label.setVisible(not self._available)
        for widget in [
            self.comparison_combo,
            self.shared_levels,
            self.shared_zoom,
            self.fit_button,
        ]:
            widget.setEnabled(self._available)
        if self._real:
            self.comparison_combo.setEnabled(False)
        self.notice.setText(
            "DEMO · Synthetic geometry and reconstruction previews. "
            "Compare the top, middle and bottom of the sample together."
            if self._available and not self._real
            else "Imported data · No geometry projection is available."
        )
        self.empty_label.setText(
            "Select measured projection data to inspect detector geometry."
            if self._real
            else "Geometry previews are available for the synthetic demo only. "
            "Imported TIFFs have no reconstruction preview in this GUI phase."
        )
        if self._available:
            self._refresh()
        else:
            for canvas in [self.projection_canvas, *self.slice_canvases]:
                _clear(canvas)
            for curve in (self._axis_curve, self._fit_curve, self._fit_points):
                curve.clear()
            self._slice_arrays = []


class VolumePanel(QtWidgets.QWidget):
    """Axial, sagittal and coronal slices from a lazy Z,Y,X volume."""

    viewChanged = QtCore.Signal()
    sliceDisplayed = QtCore.Signal(int)

    def __init__(self, demo, parent=None, *, allow_tilt=True):
        super().__init__(parent)
        self.demo = demo
        self._shape = demo.volume.shape
        self._volume = demo.volume
        self._real = False
        self._pixel_size_mm = float(demo.pixel_size_mm)
        self._pixel_spacing_mm = (self._pixel_size_mm,) * 3
        self._index_origin = (0.0, 0.0, 0.0)
        self._world_origin_mm = (0.0, 0.0, 0.0)
        self._label = "DEMO · Synthetic volume"
        self._plane_indices = [None] * 3
        self._axial_cache = None
        self._slice_generation = 0
        self._slice_errors = {}
        self._slice_tasks = {}
        # A long side-plane read must not block an independent axial request,
        # even if another operation initialized Qt's global pool on one core.
        self._slice_pool = QtCore.QThreadPool(self)
        self._slice_pool.setMaxThreadCount(3)
        self._slice_timer = QtCore.QTimer(self)
        self._slice_timer.setSingleShot(True)
        self._slice_timer.timeout.connect(self._start_slice_reads)
        self.indices = tuple(size // 2 for size in self._shape)
        self._available = True
        self._updating = False
        self._allow_tilt = allow_tilt
        self._tilt_deg = 0.0
        self._drag_crosshairs = False
        self.levels = ReconstructionLevels()
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.notice = _label(
            "DEMO · Synthetic volume · Click a view to position all crosshairs; "
            "use the sliders to browse each axis.",
            muted=True,
        )
        root.addWidget(self.notice)
        self.level_controls = ReconstructionLevelControls(self.levels, self.fit_views)
        root.addWidget(self.level_controls)
        self.navigation = QtWidgets.QWidget()
        tools = QtWidgets.QHBoxLayout(self.navigation)
        tools.setContentsMargins(0, 0, 0, 0)
        self.drag_crosshairs = QtWidgets.QCheckBox("Drag crosshairs")
        self.drag_crosshairs.setToolTip("Drag either line and release to update the linked slices.")
        self.drag_crosshairs.toggled.connect(self._set_drag_crosshairs)
        tools.addWidget(self.drag_crosshairs)
        self.slice_status = _label("", muted=True)
        tools.addWidget(self.slice_status)
        tools.addStretch(1)
        self.tilt_label = _label("Tilt about X", muted=True)
        self.tilt = QtWidgets.QDoubleSpinBox()
        self.tilt.setDecimals(1)
        self.tilt.setSingleStep(0.5)
        self.tilt.setSuffix("°")
        self.tilt.setKeyboardTracking(False)
        self.tilt.setAccessibleName("Volume display tilt about X")
        self.tilt.valueChanged.connect(self._tilt_changed)
        self.tilt_label.setBuddy(self.tilt)
        tools.addWidget(self.tilt_label)
        tools.addWidget(self.tilt)
        self.tilt_label.setVisible(allow_tilt)
        self.tilt.setVisible(allow_tilt)
        root.addWidget(self.navigation)
        self.content = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.content.setChildrenCollapsible(False)
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.setChildrenCollapsible(False)
        self.canvases = []
        self.sliders = []
        self.position_labels = []
        self._hovered_slider_axis = None
        self._highlighted_slider_axis = None
        for index, (title, dimension) in enumerate(zip(("Axial", "Sagittal", "Coronal"), _SLICE_AXES)):
            axis = "ZYX"[dimension]
            card = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(card)
            layout.setContentsMargins(4, 4, 4, 4)
            heading = QtWidgets.QHBoxLayout()
            heading.addWidget(_label(title))
            heading.addStretch(1)
            position = _label("", muted=True)
            heading.addWidget(position)
            layout.addLayout(heading)
            canvas = ImageCanvas(f"{title} · demo")
            canvas.setMinimumSize(120, 120)
            layout.addWidget(canvas, 1)
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, self._shape[dimension] - 1)
            slider.setValue(self.indices[dimension])
            slider.setTracking(False)
            slider.setAccessibleName(f"{title} slice along {axis}")
            slider.setToolTip(
                f"Browse {axis} positions. The highlighted crosshairs show the selected "
                "position in the linked views. Release to load the slice."
            )
            slider.valueChanged.connect(
                lambda value, dim=dimension: self._slider_changed(dim, value)
            )
            slider.sliderMoved.connect(self._preview_slider_position)
            slider.sliderPressed.connect(self._highlight_slider_axis)
            slider.sliderReleased.connect(self._highlight_slider_axis)
            slider_row = QtWidgets.QHBoxLayout()
            axis_label = _label(f"{axis} axis")
            axis_label.setBuddy(slider)
            slider_row.addWidget(axis_label)
            slider_row.addWidget(slider, 1)
            layout.addLayout(slider_row)
            self.canvases.append(canvas)
            self.sliders.append(slider)
            slider.installEventFilter(self)
            self.position_labels.append(position)
            canvas.plot.scene().sigMouseClicked.connect(
                lambda event, view=index: self._view_clicked(view, event)
            )
            for line, dimension in zip((canvas.crosshair_x, canvas.crosshair_y), _VIEW_AXES[index]):
                line.sigPositionChangeFinished.connect(
                    lambda moved, dim=dimension: self._crosshair_moved(dim, moved.value())
                )
            if index == 0:
                self.content.addWidget(card)
            else:
                right.addWidget(card)
        self.content.addWidget(right)
        self.content.setStretchFactor(0, 3)
        self.content.setStretchFactor(1, 2)
        root.addWidget(self.content, 1)
        self.empty_label = _label(
            "Importing TIFF previews does not create a reconstructed volume. "
            "The volume viewer is available for the synthetic demo only.",
            muted=True,
        )
        self.empty_label.setAlignment(QtCore.Qt.AlignCenter)
        self.empty_label.hide()
        root.addWidget(self.empty_label, 1)
        self.levels.changed.connect(self._apply_display)
        self.levels.settingsChanged.connect(self.viewChanged)
        self._configure_tilt()
        self._configure_crosshairs()
        self._render()

    def fit_views(self):
        for canvas in self.canvases:
            canvas.fit()

    def workspace_view(self):
        return {"display": self.levels.snapshot(), "drag_crosshairs": self._drag_crosshairs,
                "tilt_deg": self._tilt_deg}

    def restore_workspace_view(self, state):
        state = state if isinstance(state, dict) else {}
        angle = state.get("tilt_deg", 0)
        if type(angle) not in (int, float) or abs(angle) > 15 or not math.isfinite(angle):
            angle = 0
        with QtCore.QSignalBlocker(self):
            self.levels.restore(state.get("display"))
            self.levels.set_images([canvas.image for canvas in self.canvases])
            self.drag_crosshairs.setChecked(state.get("drag_crosshairs") is True)
            self.tilt.setValue(angle if abs(angle) <= self.tilt.maximum() else 0)

    def _configure_tilt(self):
        limit = _max_volume_tilt(self._volume, self._shape, self._pixel_spacing_mm) if self._allow_tilt else 0
        with QtCore.QSignalBlocker(self.tilt):
            self.tilt.setRange(-limit, limit)
            if abs(self._tilt_deg) > limit:
                self.tilt.setValue(0)
                self._tilt_deg = 0
        self.tilt.setEnabled(bool(limit))
        tip = (
            f"Tilt the display up to ±{limit}° about X. The saved volume stays in its original grid."
            if limit else "Oblique sampling exceeds the interactive budget for this volume."
        )
        self.tilt_label.setToolTip(tip)
        self.tilt.setToolTip(tip)

    def _tilt_changed(self, value):
        self._tilt_deg = value
        self._reset_slice_reads()
        self._describe_volume()
        self._render()
        self.viewChanged.emit()

    def _set_drag_crosshairs(self, enabled):
        self._drag_crosshairs = enabled
        self._configure_crosshairs()
        self.viewChanged.emit()

    def _configure_crosshairs(self):
        for canvas, (horizontal, vertical) in zip(self.canvases, _VIEW_AXES):
            for line, dim in ((canvas.crosshair_x, horizontal), (canvas.crosshair_y, vertical)):
                line.setBounds((.5, self._shape[dim] - .5))
                line.setMovable(self._drag_crosshairs)

    def _crosshair_moved(self, dimension, position):
        if self._drag_crosshairs and self._available:
            self._slider_changed(dimension, math.floor(position))
            self._render_crosshairs()

    def _slider_changed(self, dimension, value):
        if self._updating:
            return
        indices = list(self.indices)
        indices[dimension] = value
        self.set_indices(*indices)

    def eventFilter(self, watched, event):
        if event.type() in (QtCore.QEvent.Enter, QtCore.QEvent.Leave) and watched in self.sliders:
            dimension = _SLICE_AXES[self.sliders.index(watched)]
            if event.type() == QtCore.QEvent.Enter:
                self._hovered_slider_axis = dimension
            elif self._hovered_slider_axis == dimension:
                self._hovered_slider_axis = None
            self._highlight_slider_axis()
        return super().eventFilter(watched, event)

    def _highlight_slider_axis(self):
        dimension = next(
            (dim for slider, dim in zip(self.sliders, _SLICE_AXES) if slider.isSliderDown()),
            self._hovered_slider_axis,
        )
        previous = self._highlighted_slider_axis
        if dimension == previous:
            return
        self._highlighted_slider_axis = dimension
        for canvas, axes in zip(self.canvases, _VIEW_AXES):
            lines = (canvas.crosshair_x, canvas.crosshair_y)
            for line, axis in zip(lines, axes):
                if axis in (previous, dimension):
                    active = axis == dimension
                    line.setPen(COLORS["amber" if active else "blue"], width=2 if active else 1)

    def _navigation_indices(self):
        positions = list(self.indices)
        for slider, dimension in zip(self.sliders, _SLICE_AXES):
            if slider.isSliderDown():
                positions[dimension] = slider.sliderPosition()
        return positions

    def _preview_slider_position(self, _position):
        if self._available and not self._updating:
            self._render_navigation()

    def set_volume(
        self,
        array,
        pixel_size_mm=0.05,
        label="Reconstruction",
        *,
        pixel_spacing_mm=None,
        index_origin=(0, 0, 0),
        world_origin_mm=None,
        indices=None,
    ):
        """Attach a NumPy/Zarr-like Z,Y,X source without loading the volume.

        Read the displayed planes on demand and reuse a bounded axial chunk
        when browsing neighboring slices. ``None`` clears the real source.
        Callers own any underlying store's lifetime.
        Spacing and origins use Z,Y,X order. ``world_origin_mm`` is the
        physical location of local voxel zero; without it, source indices
        multiplied by spacing define physical coordinates. Reattaching the
        same source retains selected indices and already loaded planes.
        New sources open at their midpoint unless initial indices are supplied.
        """
        pixel_size_mm = _positive_pitch(pixel_size_mm, "Pixel size")
        spacing = _coordinate_triplet(
            (pixel_size_mm,) * 3 if pixel_spacing_mm is None else pixel_spacing_mm,
            "Pixel spacing",
            positive=True,
        )
        origin = _coordinate_triplet(index_origin, "Index origin")
        world = _coordinate_triplet(
            tuple(index * pitch for index, pitch in zip(origin, spacing))
            if world_origin_mm is None
            else world_origin_mm,
            "World origin",
        )
        if array is None:
            self._real = True
            self._volume = None
            self.set_available(False)
            return
        shape = tuple(int(size) for size in array.shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("A nonempty Z,Y,X reconstructed volume is required")
        positions = tuple(indices) if indices is not None else tuple(size // 2 for size in shape)
        if len(positions) != 3:
            raise ValueError("Initial volume indices must specify Z, Y and X.")
        same_source = self._real and self._volume is array and self._shape == shape
        recalibrate = spacing != self._pixel_spacing_mm
        self._real = True
        self._volume = array
        self._shape = shape
        self._pixel_size_mm = float(pixel_size_mm)
        self._pixel_spacing_mm = spacing
        self._index_origin = origin
        self._world_origin_mm = world
        self._label = str(label)
        if not same_source:
            self.indices = tuple(max(0, min(size - 1, int(index))) for index, size in zip(positions, shape))
            self._reset_slice_reads(clear_images=True)
            self._configure_crosshairs()
        if not same_source or recalibrate:
            was_tilted = bool(self._tilt_deg)
            self._configure_tilt()
            if same_source and was_tilted:
                self._reset_slice_reads()
        self._updating = True
        try:
            for slider, dimension in zip(self.sliders, _SLICE_AXES):
                slider.setRange(0, shape[dimension] - 1)
                slider.setValue(self.indices[dimension])
        finally:
            self._updating = False
        self.set_available(True)

    def set_indices(self, z=None, y=None, x=None):
        requested = (z, y, x)
        positions = tuple(
            old if value is None else max(0, min(size - 1, int(value)))
            for old, value, size in zip(self.indices, requested, self._shape)
        )
        if self.indices == positions:
            return
        for view, axis in enumerate(_SLICE_AXES):
            if self.indices[axis] != positions[axis]:
                self._slice_errors.pop(view, None)
        self.indices = positions
        self._updating = True
        try:
            for slider, dimension in zip(self.sliders, _SLICE_AXES):
                slider.setValue(self.indices[dimension])
        finally:
            self._updating = False
        if self._available:
            self._render()
        self.viewChanged.emit()

    def native_indices(self):
        """Nearest native voxel to the selected display crosshair intersection."""
        if not self._tilt_deg:
            return self.indices
        matrix, offset = _tilt_matrix(self._shape, self._pixel_spacing_mm, self._tilt_deg)
        positions = matrix @ self.indices[:2] + offset
        native_zy = tuple(max(0, min(size - 1, round(value)))
                          for size, value in zip(self._shape, positions))
        return (*native_zy, self.indices[2])

    def native_axial_slice(self, *, load=True):
        """Return the original axial slice for export in native coordinates."""
        if not self._available or self._volume is None:
            return None
        if not self._tilt_deg and self._plane_indices[0] == self.indices[0]:
            return self.canvases[0].image
        if load:
            return np.asarray(self._volume[self.native_indices()[0], :, :])
        return None

    def _view_clicked(self, index, event):
        if not self._available or event.button() != QtCore.Qt.LeftButton:
            return
        canvas = self.canvases[index]
        if not canvas.view_box.sceneBoundingRect().contains(event.scenePos()):
            return
        position = canvas.view_box.mapSceneToView(event.scenePos())
        horizontal, vertical = _VIEW_AXES[index]
        indices = list(self.indices)
        indices[horizontal], indices[vertical] = math.floor(position.x()), math.floor(position.y())
        self.set_indices(*indices)

    def _render(self):
        if not self._available or self._volume is None:
            return
        sz, sy, sx = self._pixel_spacing_mm
        for canvas, ratio in zip(self.canvases, (sx / sy, sy / sz, sx / sz)):
            _set_pixel_aspect(canvas, ratio)
        self._render_navigation()
        if self._real:
            self._schedule_slice_reads()
            return
        # The small synthetic demo is already in memory.
        transform = self._slice_transform()
        for view, axis in enumerate(_SLICE_AXES):
            position = self.indices[axis]
            if self._plane_indices[view] != position:
                image = (_tilted_plane(self._volume, self._shape, *transform, axis, position)
                         if transform is not None else _orthogonal_plane(self._volume, axis, position, None))
                self._display_slice(view, position, image)

    def _slice_transform(self):
        if self._tilt_deg:
            return _tilt_matrix(self._shape, self._pixel_spacing_mm, self._tilt_deg)
        return None

    def _reset_slice_reads(self, *, clear_images=False):
        self._slice_generation += 1
        self._slice_timer.stop()
        for task in self._slice_tasks.values():
            task.cancelled.set()
        self._plane_indices = [None] * 3
        self._axial_cache = None
        self._slice_errors.clear()
        if clear_images:
            for canvas in self.canvases:
                _clear(canvas)

    def _slice_needed(self, request):
        generation, view, position = request
        return (self._available and generation == self._slice_generation
                and position == self.indices[_SLICE_AXES[view]])

    def _schedule_slice_reads(self):
        missing = [view for view, axis in enumerate(_SLICE_AXES)
                   if self._plane_indices[view] != self.indices[axis] and view not in self._slice_errors]
        axes = ", ".join("ZYX"[_SLICE_AXES[view]] for view in missing)
        status = f"Loading slices ({axes})…" if axes else ""
        if self._slice_errors:
            failed_axes = ", ".join("ZYX"[_SLICE_AXES[view]] for view in self._slice_errors)
            status = " · ".join(filter(None, (status, f"Slice read failed ({failed_axes})")))
        self.slice_status.setText(status)
        self.slice_status.setToolTip("\n".join(self._slice_errors.values()))
        for task in self._slice_tasks.values():
            if not self._slice_needed(task.request):
                task.cancelled.set()
        if any(view not in self._slice_tasks for view in missing):
            self._slice_timer.start(0)

    def _start_slice_reads(self):
        transform = self._slice_transform()
        used_cache = False
        for view, axis in enumerate(_SLICE_AXES):
            position = self.indices[axis]
            if (self._plane_indices[view] != position and view not in self._slice_errors
                    and view not in self._slice_tasks):
                if axis == 0 and self._axial_cache is not None and transform is None:
                    start, slab = self._axial_cache
                    if start <= position < start + len(slab):
                        self._display_slice(view, position, slab[position - start])
                        used_cache = True
                        continue
                request = (self._slice_generation, view, position)
                task = self._slice_tasks[view] = _SliceRead(self._volume, request, transform)
                task.signals.finished.connect(self._slice_ready, QtCore.Qt.QueuedConnection)
                self._slice_pool.start(task)
        if used_cache:
            self._schedule_slice_reads()

    @QtCore.Slot(object, object, object, str)
    def _slice_ready(self, request, image, axial_cache, error):
        generation, view, position = request
        self._slice_tasks.pop(view)
        if not self._available:
            return
        if axial_cache is not None and generation == self._slice_generation:
            self._axial_cache = axial_cache
        if self._slice_needed(request):
            if error:
                self._slice_errors[view] = error
            elif image is not None:
                self._display_slice(view, position, image)
        self._schedule_slice_reads()

    def _display_slice(self, view, position, image):
        images = [canvas.image for canvas in self.canvases]
        images[view] = image
        self.levels.set_images(images)
        canvas = self.canvases[view]
        was_empty = canvas.image is None
        canvas.set_image(image, levels=self.levels.limits)
        self._plane_indices[view] = position
        if was_empty:
            self._render_crosshairs()
            self.sliceDisplayed.emit(view)

    def _render_navigation(self):
        if not self._available:
            return
        self._render_crosshairs()
        indices = self._navigation_indices()
        for label, dimension in zip(self.position_labels, _SLICE_AXES):
            axis = "zyx"[dimension]
            value = indices[dimension]
            pitch = self._pixel_spacing_mm[dimension]
            if self._tilt_deg:
                offset = (value - (self._shape[dimension] - 1) / 2) * pitch
                label.setText(f"{axis}′ {value} · {offset:+.2f} mm")
                label.setToolTip("Offset from the center in the tilted display grid")
            else:
                source = self._index_origin[dimension] + value
                position = self._world_origin_mm[dimension] + value * pitch
                label.setText(f"{axis} {source:g} · {position:.2f} mm")
                label.setToolTip("")

    def _render_crosshairs(self):
        indices = self._navigation_indices()
        for canvas, (horizontal, vertical) in zip(self.canvases, _VIEW_AXES):
            # A different plane can finish loading while a line is being dragged.
            x = canvas.crosshair_x.value() if canvas.crosshair_x.moving else indices[horizontal] + .5
            y = canvas.crosshair_y.value() if canvas.crosshair_y.moving else indices[vertical] + .5
            canvas.set_crosshair(x, y)

    def _apply_display(self):
        if not self._available:
            return
        for canvas in self.canvases:
            self.levels.apply(canvas)

    def set_display(self, **kwargs):
        with QtCore.QSignalBlocker(self):
            if "levels" in kwargs:
                if kwargs["levels"] is None:
                    self.levels.set_raw(False)
                else:
                    self.levels.set_limits(*kwargs["levels"])
            low, high = self.levels.percentiles
            self.levels.set_percentiles(kwargs.get("low", low), kwargs.get("high", high))
            self.levels.set_colormap(kwargs.get("colormap", self.levels.colormap))
            self.levels.set_gamma(kwargs.get("gamma", self.levels.gamma))

    def set_available(self, available: bool):
        self._available = bool(available)
        if self._volume is None:
            self._available = False
        self.content.setVisible(self._available)
        self.level_controls.setVisible(self._available)
        self.navigation.setVisible(self._available)
        self.empty_label.setVisible(not self._available)
        self._describe_volume()
        self.empty_label.setText(
            "Run a reconstruction to display its volume."
            if self._real
            else "Importing TIFF previews does not create a reconstructed volume. "
            "The volume viewer is available for the synthetic demo only."
        )
        if self._available:
            self._render()
        else:
            self._reset_slice_reads(clear_images=True)
            self.slice_status.clear()
            self.slice_status.setToolTip("")

    def _describe_volume(self):
        self.notice.setText(
            "DEMO · Synthetic volume · Click a view to position all crosshairs; "
            "use the sliders to browse each axis."
            if self._available and not self._real
            else "Imported data · No reconstructed volume is available."
        )
        alignment = f" · X tilt {self._tilt_deg:+.1f}°" if self._tilt_deg else ""
        if self._real and self._available:
            self.notice.setText(
                f"{self._label} · {' × '.join(map(str, self._shape))} voxels{alignment}"
            )
            for canvas, title in zip(self.canvases, ("Axial", "Sagittal", "Coronal")):
                canvas.title_label.setText(f"{title} · {self._label}{alignment}")
