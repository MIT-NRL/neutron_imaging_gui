"""Interactive Z/Y/X box editor for a computed volume."""

from math import prod

from qtpy import QtCore, QtWidgets

from .workspace import button
from .workspace_geometry import VolumePanel


class VolumeCropEditor(QtWidgets.QWidget):
    """Edit a checkpoint's crop bounds and request a save from its owner."""

    saveRequested = QtCore.Signal()

    # Horizontal and vertical dimensions of the axial, sagittal and coronal views.
    VIEW_AXES = ((2, 1), (1, 0), (2, 0))

    def __init__(self, handle, demo, indices, parent=None, *, embedded=False):
        super().__init__(parent)
        self.handle = handle
        self.shape = handle.volume.shape
        self.itemsize = handle.volume.dtype.itemsize
        self.full_bounds = [[0, length] for length in self.shape]
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        instructions = QtWidgets.QLabel(
            "Drag or resize the box in any view, or enter exact voxel bounds. "
            "Indices are local to this volume. Stop excludes that voxel."
        )
        instructions.setWordWrap(True)
        self.controls = QtWidgets.QGroupBox("Crop bounds", self)
        controls = QtWidgets.QVBoxLayout(self.controls)
        controls.addWidget(instructions)
        fields = QtWidgets.QGridLayout()
        controls.addLayout(fields)
        if not embedded:
            layout.addWidget(self.controls)
        fields.addWidget(QtWidgets.QLabel("Start"), 0, 1)
        fields.addWidget(QtWidgets.QLabel("Stop"), 0, 2)
        self.fields = []
        for i, (axis, extent) in enumerate(zip("ZYX", self.shape)):
            fields.addWidget(QtWidgets.QLabel(axis), i + 1, 0)
            start, stop = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
            start.setRange(0, extent - 1)
            stop.setRange(1, extent)
            stop.setValue(extent)
            start.setAccessibleName(f"{axis} crop start")
            stop.setAccessibleName(f"{axis} crop stop")
            start.valueChanged.connect(lambda value, d=i: self._edge_changed(d, False, value))
            stop.valueChanged.connect(lambda value, d=i: self._edge_changed(d, True, value))
            fields.addWidget(start, i + 1, 1)
            fields.addWidget(stop, i + 1, 2)
            self.fields.append((start, stop))
        reset = QtWidgets.QPushButton("Reset to full volume")
        reset.clicked.connect(lambda: self.set_bounds(self.full_bounds))
        controls.addWidget(reset)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setProperty("muted", True)
        if not embedded:
            controls.addWidget(self.summary)
        self.viewer = VolumePanel(demo, allow_tilt=False)
        layout.addWidget(self.viewer, 1)
        self.viewer.set_volume(
            handle.volume, handle.pixel_size_mm,
            pixel_spacing_mm=handle.volume_spacing_mm,
            index_origin=handle.volume_index_origin,
            world_origin_mm=handle.volume_world_origin_mm,
            indices=indices,
        )
        for i, canvas in enumerate(self.viewer.canvases):
            canvas.set_roi_visible(True, "crop")
            canvas.roi.translateSnap = True
            canvas.roi.scaleSnap = True
            canvas.roi.addScaleHandle((0, 0), (1, 1))
            canvas.roi.setToolTip("Drag the box or resize it by a corner.")
            canvas.roi.sigRegionChangeFinished.connect(lambda _roi, view=i: self._box_changed(view))
        if embedded:
            self.preview_button = button("Preview", self.preview, symbol="play",
                                         tip="Show the three slices through the center of the crop box.")
            self.save_button = button("Process all", primary=True,
                                      tip="Update the working volume with this box and continue to Denoise.")
            self.save_button.clicked.connect(self.saveRequested)
        else:
            self.buttons = QtWidgets.QDialogButtonBox()
            self.save_button = self.buttons.addButton(
                "Save volume crop", QtWidgets.QDialogButtonBox.AcceptRole
            )
            self.buttons.accepted.connect(self.saveRequested)
            layout.addWidget(self.buttons)
        self.viewer.sliceDisplayed.connect(self._refresh_box)
        self._refresh_box()

    def preview(self):
        self.viewer.set_indices(*((lo + hi) // 2 for lo, hi in self.bounds()))

    def bounds(self):
        return [[start.value(), stop.value()] for start, stop in self.fields]

    def set_bounds(self, bounds):
        for (start, stop), (lo, hi) in zip(self.fields, bounds):
            with QtCore.QSignalBlocker(start), QtCore.QSignalBlocker(stop):
                start.setValue(lo)
                stop.setValue(hi)
        self._refresh_box()

    def _edge_changed(self, axis, is_stop, value):
        start, stop = self.fields[axis]
        if start.value() >= stop.value():
            other = start if is_stop else stop
            with QtCore.QSignalBlocker(other):
                other.setValue(value - 1 if is_stop else value + 1)
        self._refresh_box()

    def _box_changed(self, view):
        x, y, width, height = self.viewer.canvases[view].roi_bounds()
        horizontal, vertical = self.VIEW_AXES[view]
        bounds = self.bounds()
        bounds[horizontal] = [x, x + width]
        bounds[vertical] = [y, y + height]
        self.set_bounds(bounds)

    def _refresh_box(self, view=None):
        bounds = self.bounds()
        for index, (canvas, (horizontal, vertical)) in enumerate(zip(self.viewer.canvases, self.VIEW_AXES)):
            if view is not None and index != view:
                continue
            x0, x1 = bounds[horizontal]
            y0, y1 = bounds[vertical]
            with QtCore.QSignalBlocker(canvas.roi):
                canvas.roi.setPos((x0, y0))
                canvas.roi.setSize((x1 - x0, y1 - y0))
        shape = [stop - start for start, stop in bounds]
        size = prod(shape) * self.itemsize / (1024**2)
        self.summary.setText(f"{shape[0]} × {shape[1]} × {shape[2]} voxels · {size:.3g} MiB uncompressed")
        self.save_button.setEnabled(bounds != self.full_bounds)


class VolumeCropDialog(QtWidgets.QDialog):
    """Present the same crop editor in a modal dialog."""

    VIEW_AXES = VolumeCropEditor.VIEW_AXES

    def __init__(self, handle, demo, indices, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Crop reconstructed volume")
        self.resize(1050, 780)
        self.editor = VolumeCropEditor(handle, demo, indices, self)
        self.shape = self.editor.shape
        self.itemsize = self.editor.itemsize
        self.full_bounds = self.editor.full_bounds
        self.fields = self.editor.fields
        self.summary = self.editor.summary
        self.viewer = self.editor.viewer
        self.save_button = self.editor.save_button
        self.editor.buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        self.editor.buttons.rejected.connect(self.reject)
        self.editor.saveRequested.connect(self.accept)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.editor)

    def bounds(self):
        return self.editor.bounds()

    def done(self, result):
        self.viewer.set_available(False)
        super().done(result)
