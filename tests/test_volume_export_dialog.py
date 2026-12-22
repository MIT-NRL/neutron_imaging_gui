"""Verify volume previews and export settings without materializing a volume."""

import os
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
from qtpy import QtTest, QtWidgets

from neutron_imaging_gui import volume_export_dialog


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _Volume:
    def __init__(self):
        self.data = np.arange(6 * 40 * 50, dtype=np.float32).reshape(6, 40, 50)
        self.shape = self.data.shape
        self.dtype = self.data.dtype
        self.chunks = (2, 8, 8)
        self.reads = []

    def __getitem__(self, coordinates):
        self.reads.append(coordinates)
        return self.data[coordinates]


def test_preview_reads_only_selected_slice_under_decode_budget(monkeypatch):
    volume = _Volume()
    monkeypatch.setattr(volume_export_dialog, "_PREVIEW_BUDGET", 2048)

    image, sample, cropped, stride = volume_export_dialog._preview(volume, 4)

    assert cropped and stride == 1
    assert len(volume.reads) == 1
    selection = volume.reads[0]
    assert selection[0] == 4
    assert image.nbytes * volume.chunks[0] <= 2048
    np.testing.assert_array_equal(image, volume.data[selection])
    np.testing.assert_array_equal(sample, image)


@pytest.mark.parametrize("codec", ["deflate", "lzw", "gzip", "lzf"])
def test_size_estimate_uses_selected_codec(codec):
    if codec == "lzw":
        pytest.importorskip("imagecodecs")
    if codec in {"gzip", "lzf"}:
        pytest.importorskip("h5py")
    sample = np.zeros((64, 64), dtype=np.float32)
    assert 0 < volume_export_dialog._compressed_ratio(sample, codec) < 1


def test_volume_dialog_previews_slice_and_returns_protected_destination(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    volume = _Volume()
    handle = SimpleNamespace(
        volume=volume, volume_index_origin=(7, 0, 0), volume_spacing_mm=(0.2, 0.1, 0.05),
        run_dir=tmp_path, recipe=None,
    )
    dialog = volume_export_dialog.VolumeExportDialog(
        handle, index=3, initial_compression="deflate", destination=tmp_path / "volume.ome.tif",
    )
    try:
        deadline = monotonic() + 5
        while "About" not in dialog.size_label.text() and monotonic() < deadline:
            QtTest.QTest.qWait(5)
        assert "from one axial sample" in dialog.size_label.text()
        assert "Axial Z 10" in dialog.preview_note.text()
        np.testing.assert_array_equal(dialog.preview.image, volume.data[3])
        assert len(volume.reads) == 1

        dialog.format_combo.setCurrentIndex(dialog.format_combo.findData("tiff"))
        assert dialog.path_edit.text().endswith("volume.tif")
        assert dialog.options().compression == "deflate"
        dialog.path_edit.setText(str(tmp_path / "checkpoints" / "volume.tiff"))
        dialog.accept()
        assert "immutable checkpoints" in dialog.message.text()
        assert dialog.result() != QtWidgets.QDialog.Accepted

        selected = tmp_path / "volume.tiff"
        dialog.path_edit.setText(str(selected))
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.Accepted
        assert dialog.options().destination == selected
    finally:
        dialog.deleteLater()
        app.processEvents()


def test_queued_volume_options_show_cropped_shape_and_require_new_filename(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    handle = SimpleNamespace(
        volume=_Volume(), volume_index_origin=(0, 0, 0), volume_spacing_mm=(0.2, 0.1, 0.05),
        run_dir=tmp_path, recipe=None,
    )
    destination = tmp_path / "existing.ome.tif"
    destination.touch()
    dialog = volume_export_dialog.VolumeExportDialog(
        handle, destination=destination, output_layout=((4, 12, 14), np.float64),
    )
    try:
        assert "X 14 × Y 12 × Z 4" in [item.text() for item in dialog.findChildren(QtWidgets.QLabel)]
        dialog.accept()
        assert "new filename" in dialog.message.text()
        assert dialog.result() != QtWidgets.QDialog.Accepted
        destination = tmp_path / "postprocessed.ome.tif"
        dialog.path_edit.setText(str(destination))
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.Accepted
        assert dialog.options().destination == destination
    finally:
        dialog.deleteLater()
        app.processEvents()
