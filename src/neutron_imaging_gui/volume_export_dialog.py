"""Preview and choose a scientific single-file volume export."""

from dataclasses import dataclass
from importlib.util import find_spec
from io import BytesIO
import math
from os.path import expanduser
from pathlib import Path
import zlib

import numpy as np
from qtpy import QtCore, QtWidgets

from .export_dialogs import format_export_bytes
from .volume_export import protect_volume_export
from .workspace_widgets import ImageCanvas


_PREVIEW_BUDGET = 64 * 1024**2
_FORMATS = {
    "ome-tiff": ("OME-TIFF stack", ".ome.tif", "TIFF (*.tif *.tiff)"),
    "tiff": ("TIFF stack (plain)", ".tif", "TIFF (*.tif *.tiff)"),
    "hdf5": ("HDF5 volume", ".h5", "HDF5 (*.h5 *.hdf5)"),
}
_SUFFIXES = (".ome.tiff", ".ome.tif", ".tiff", ".tif", ".hdf5", ".h5")
_FORMAT_SUFFIXES = {
    "ome-tiff": (".ome.tif", ".ome.tiff", ".tif", ".tiff"),
    "tiff": (".tif", ".tiff"),
    "hdf5": (".h5", ".hdf5"),
}


@dataclass(frozen=True)
class VolumeExportOptions:
    destination: Path
    format_name: str
    compression: str | None


def _preview(volume, index):
    """Read one axial view within a bounded source decode budget."""
    _, ny, nx = volume.shape
    cz, cy, cx = getattr(volume, "chunks", None) or (1, 1, 1)
    tile_bytes = math.prod((cz, cy, cx)) * np.dtype(volume.dtype).itemsize
    capacity = _PREVIEW_BUDGET // tile_bytes
    if not capacity:
        raise ValueError("A single stored chunk exceeds the preview read budget.")
    count_y = math.ceil(ny / cy)
    count_x = math.ceil(nx / cx)
    scale = min(1, math.sqrt(capacity / (count_y * count_x)))
    use_y = min(count_y, capacity, max(1, int(count_y * scale)))
    use_x = min(count_x, max(1, capacity // use_y))
    y = (count_y - use_y) // 2 * cy
    x = (count_x - use_x) // 2 * cx
    source = np.asarray(volume[index, y:y + use_y * cy, x:x + use_x * cx])
    cropped = source.shape != (ny, nx)
    stride = max(1, math.ceil(max(source.shape) / 800))
    image = np.ascontiguousarray(source[::stride, ::stride])
    # Retain a small native-resolution sample for estimates with the chosen codec.
    sy, sx = (max(0, (n - 512) // 2) for n in source.shape)
    sample = np.ascontiguousarray(source[sy:sy + 512, sx:sx + 512])
    return image, sample, cropped, stride


def _compressed_ratio(sample, compression):
    if compression == "deflate":
        stored = len(zlib.compress(sample))
    elif compression == "lzw":
        from imagecodecs import lzw_encode

        stored = len(lzw_encode(sample))
    else:
        import h5py

        chunks = (1, *(min(n, 256) for n in sample.shape))
        with h5py.File(BytesIO(), "w") as handle:
            dataset = handle.create_dataset(
                "sample", data=sample[None, :, :], chunks=chunks, compression=compression,
                shuffle=True, fletcher32=True,
                **({"compression_opts": 4} if compression == "gzip" else {}),
            )
            handle.flush()
            stored = dataset.id.get_storage_size()
    return stored / sample.nbytes


class _ReadSignals(QtCore.QObject):
    finished = QtCore.Signal(object, object, str)


class _ReadExportPreview(QtCore.QRunnable):
    def __init__(self, key, read, *args):
        super().__init__()
        self.signals = _ReadSignals()
        self.key, self.read, self.args = key, read, args

    def run(self):
        try:
            result = self.read(*self.args)
        except Exception as exc:
            self.signals.finished.emit(self.key, None, str(exc) or type(exc).__name__)
        else:
            self.signals.finished.emit(self.key, result, "")


class VolumeExportDialog(QtWidgets.QDialog):
    """Choose export settings with a lazy axial preview and estimated size."""

    def __init__(self, handle, *, index=0, initial_format="ome-tiff", initial_compression=None,
                 destination=None, output_layout=None, parent=None):
        super().__init__(parent)
        self._deferred = output_layout is not None
        self.setWindowTitle("Export when postprocessing completes" if self._deferred
                            else "Export reconstructed volume")
        self.resize(920, 560)
        self._handle = handle
        volume = handle.volume
        self._index = min(volume.shape[0] - 1, max(0, int(index)))
        shape, dtype = output_layout or (volume.shape, volume.dtype)
        self._raw_bytes = math.prod(shape) * np.dtype(dtype).itemsize
        self._sample = None
        self._preview_failed = False
        self._ratios = {}
        self._closed = False

        root = QtWidgets.QVBoxLayout(self)
        body = QtWidgets.QHBoxLayout()
        root.addLayout(body, 1)
        controls = QtWidgets.QVBoxLayout()
        body.addLayout(controls, 1)

        destination_group = QtWidgets.QGroupBox("Destination and format")
        form = QtWidgets.QFormLayout(destination_group)
        row = QtWidgets.QHBoxLayout()
        self.path_edit = QtWidgets.QLineEdit(str(destination or "reconstructed-volume.ome.tif"))
        self.path_edit.setToolTip(self.path_edit.text())
        self.path_edit.textChanged.connect(self.path_edit.setToolTip)
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        form.addRow("Output", row)
        self.format_combo = QtWidgets.QComboBox()
        for name, (label, _, _) in _FORMATS.items():
            if name != "hdf5" or find_spec("h5py") is not None:
                self.format_combo.addItem(label, name)
        self.format_combo.setCurrentIndex(max(0, self.format_combo.findData(initial_format)))
        self.compression_combo = QtWidgets.QComboBox()
        form.addRow("File type", self.format_combo)
        form.addRow("Compression", self.compression_combo)
        controls.addWidget(destination_group)

        information = QtWidgets.QGroupBox("Volume details")
        detail = QtWidgets.QFormLayout(information)
        nz, ny, nx = shape
        detail.addRow("Dimensions", QtWidgets.QLabel(f"X {nx:,} × Y {ny:,} × Z {nz:,}"))
        detail.addRow("Data type", QtWidgets.QLabel(str(np.dtype(dtype))))
        dz, dy, dx = (1000 * value for value in handle.volume_spacing_mm)
        spacing = QtWidgets.QLabel(f"X {dx:.8g} · Y {dy:.8g} · Z {dz:.8g} µm")
        spacing.setWordWrap(True)
        spacing.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        detail.addRow("Voxel size", spacing)
        detail.addRow("Output files", QtWidgets.QLabel("1"))
        self.size_label = QtWidgets.QLabel()
        self.size_label.setWordWrap(True)
        detail.addRow("Estimated size", self.size_label)
        controls.addWidget(information)
        controls.addStretch(1)

        preview_panel = QtWidgets.QVBoxLayout()
        body.addLayout(preview_panel, 2)
        self.preview = ImageCanvas("Axial input preview" if self._deferred else "Axial preview")
        self.preview.view_box.setAspectLocked(True, ratio=dx / dy)
        preview_panel.addWidget(self.preview, 1)
        self.preview_note = QtWidgets.QLabel("Loading axial preview…")
        self.preview_note.setWordWrap(True)
        preview_panel.addWidget(self.preview_note)

        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        root.addWidget(self.message)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save
                                             | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Save).setText(
            "Use export settings" if self._deferred else "Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.format_combo.currentIndexChanged.connect(self._format_changed)
        self.compression_combo.currentIndexChanged.connect(self._update_size)
        self._format_changed()
        initial = self.compression_combo.findData(initial_compression)
        if initial >= 0:
            self.compression_combo.setCurrentIndex(initial)
        self._start_read("preview", _preview, volume, self._index)

    def _format_changed(self, index=None):
        format_name = self.format_combo.currentData()
        previous = self.compression_combo.currentData()
        with QtCore.QSignalBlocker(self.compression_combo):
            self.compression_combo.clear()
            self.compression_combo.addItem("None", None)
            if format_name == "hdf5":
                self.compression_combo.addItem("GZIP (portable)", "gzip")
                self.compression_combo.addItem("LZF (fast, h5py)", "lzf")
            else:
                if find_spec("imagecodecs") is not None:
                    self.compression_combo.addItem("LZW (Dragonfly)", "lzw")
                self.compression_combo.addItem("Deflate", "deflate")
            self.compression_combo.setCurrentIndex(max(0, self.compression_combo.findData(previous)))
        self.path_edit.setText(str(self._destination(normalize=index is not None)))
        self._update_size()

    def _destination(self, *, normalize=False):
        path = Path(expanduser(self.path_edit.text().strip()))
        format_name = self.format_combo.currentData()
        extension = _FORMATS[format_name][1]
        name = path.name or "reconstructed-volume"
        existing = next((end for end in _SUFFIXES if name.lower().endswith(end)), None)
        if not normalize and existing in _FORMAT_SUFFIXES[format_name]:
            return path
        if existing:
            name = name[:-len(existing)]
        return path.parent / (name + extension)

    def _browse(self):
        file_filter = _FORMATS[self.format_combo.currentData()][2]
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, self.windowTitle(), str(self._destination()), file_filter,
            options=QtWidgets.QFileDialog.DontConfirmOverwrite,
        )
        if selected:
            self.path_edit.setText(selected)

    def _start_read(self, key, reader, *args):
        read = _ReadExportPreview(key, reader, *args)
        read.signals.finished.connect(self._read_finished, QtCore.Qt.QueuedConnection)
        QtCore.QThreadPool.globalInstance().start(read)

    @QtCore.Slot(object, object, str)
    def _read_finished(self, key, result, error):
        if self._closed:
            return
        if key == "preview":
            if error:
                self._preview_failed = True
                self.preview_note.setText(f"Preview unavailable. {error}")
            else:
                image, self._sample, cropped, stride = result
                self.preview.pixel_stride = (stride, stride)
                self.preview.set_image(image, reset=True)
                index = self._index + self._handle.volume_index_origin[0]
                extent = " · central region" if cropped else ""
                suffix = "input before processing" if self._deferred else "export includes all slices"
                self.preview_note.setText(f"Axial Z {index:g}{extent} · {suffix}")
        else:
            self._ratios[key] = result if not error else False
        self._update_size()

    def _update_size(self):
        codec = self.compression_combo.currentData()
        raw = format_export_bytes(self._raw_bytes)
        if codec is None:
            self.size_label.setText(f"{raw} of voxels, plus file headers")
            return
        if self._deferred:
            self.size_label.setText(f"{raw} before compression. Compressed size depends on the result.")
            return
        if codec not in self._ratios and self._sample is not None:
            self._ratios[codec] = None
            self._start_read(codec, _compressed_ratio, self._sample, codec)
        estimate = self._ratios.get(codec)
        if estimate is False or self._preview_failed:
            text = f"{raw} before compression. Compressed size depends on the volume."
        elif estimate is None:
            text = f"{raw} before compression. Estimating from the axial sample…"
        else:
            size = format_export_bytes(round(self._raw_bytes * estimate))
            text = f"About {size} from one axial sample. {raw} before compression."
        self.size_label.setText(text)

    def options(self):
        return VolumeExportOptions(
            self._destination(), self.format_combo.currentData(), self.compression_combo.currentData(),
        )

    def accept(self):
        entered = self.path_edit.text().strip()
        if not entered:
            self.message.setText("Choose a destination for the export.")
            return
        path = self.options().destination
        try:
            protect_volume_export(path, self._handle)
            if Path(entered).expanduser().is_dir() or path.is_dir():
                raise ValueError("Choose a filename for the output file.")
        except (OSError, RuntimeError, ValueError) as exc:
            self.message.setText(str(exc))
            return
        if path.exists():
            if self._deferred:
                self.message.setText("Choose a new filename for the queued export.")
                return
            if QtWidgets.QMessageBox.question(
                self, "Replace existing file?", str(path),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
            ) != QtWidgets.QMessageBox.Yes:
                return
        super().accept()

    def done(self, result):
        self._closed = True
        super().done(result)
