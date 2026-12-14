import csv
from concurrent.futures import CancelledError
import json
import os
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from qtpy import QtTest, QtWidgets
import tifffile

from neutron_imaging_gui.volume_analysis import (
    VolumeAnalysisDialog, VolumeAnalysisPanel, _coordinates, project_volume_roi,
)
from neutron_imaging_gui.oblique_slice import oblique_plane, read_oblique_slice

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _TrackedVolume:
    def __init__(self, images):
        self.images = images
        self.shape = images.shape
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        assert isinstance(key[0], (int, np.integer))
        return self.images[key]


def test_projection_reads_only_roi_and_handles_all_invalid_columns():
    source = np.arange(3 * 5 * 6, dtype=np.float32).reshape(3, 5, 6)
    source[1:, 2, 2] = np.nan
    source[1, 2, 3] = np.inf
    volume = _TrackedVolume(source)
    for method in ("sum", "mean"):
        result = project_volume_roi(volume, (1, 3), (2, 2, 3, 2), method)
        assert np.isnan(result[0, 0])
        assert result[0, 1] == source[2, 2, 3]
        expected = source[1:, 3, 2:5].sum(axis=0) if method == "sum" else source[1:, 3, 2:5].mean(axis=0)
        np.testing.assert_array_equal(result[1], expected)
    assert volume.reads == [(z, slice(2, 4), slice(2, 5)) for z in (1, 2, 1, 2)]


def test_dialog_exports_raw_slice_figure_and_projected_tiff(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    source = np.arange(3 * 8 * 10, dtype=np.float64).reshape(3, 8, 10)
    volume = _TrackedVolume(source)
    handle = SimpleNamespace(
        volume=volume, volume_metadata={"units": "inverse_mm"}, recipe={},
        volume_spacing_mm=(0.5, 0.25, 0.2), volume_world_origin_mm=(4.0, -1.0, -0.5),
        volume_index_origin=(8, 3, 5), run_dir=tmp_path, reconstruction_stage="reconstruction-fixture",
    )
    dialog = VolumeAnalysisDialog(handle, (1, 0, 0))
    try:
        axial = dialog._source()
        tiff = tmp_path / "axial.tif"
        dialog._write_export(tiff, axial, figure=False)
        with tifffile.TiffFile(tiff) as tif:
            np.testing.assert_array_equal(tif.asarray(), source[1])
            assert tif.asarray().dtype == source.dtype
            meta = json.loads(tif.pages[0].description)
            assert meta["z_start_stop"] == [1, 2]
            assert meta["z_acquisition_start_stop"] == [9, 10]
            assert meta["z_first_last_position_mm"] == [4.5, 4.5]
            assert meta["source_stage"] == handle.reconstruction_stage
        unsafe_path = tmp_path / "checkpoints" / "axial.tif"
        with pytest.raises(ValueError, match="outside"):
            dialog._write_export(unsafe_path, axial, figure=False)
        x, extent = _coordinates(handle, (0, 0, 10, 8))
        assert x[0] == -0.5
        np.testing.assert_allclose(extent, [-0.6, 1.4, 0.875, -1.125])
        for suffix, header in [("png", b"\x89PNG"), ("pdf", b"%PDF"), ("svg", b"<?xml")]:
            figure = tmp_path / f"analysis.{suffix}"
            dialog._write_export(figure, axial, figure=True)
            assert figure.read_bytes().startswith(header)
        dialog.profile_axis.setCurrentText("Y")
        x, y, width, height = dialog.axial.roi_bounds()
        np.testing.assert_allclose(dialog.curve.getData()[0][0], -1 + 0.25 * y)
        dialog.profile_statistic.setCurrentIndex(dialog.profile_statistic.findData("sum"))
        dialog.export_roi_only.setChecked(True)
        cropped = tmp_path / "axial-roi.tiff"
        sample = source[1, y:y + height, x:x + width]
        dialog._write_export(cropped, axial, figure=False)
        with tifffile.TiffFile(cropped) as tif:
            np.testing.assert_array_equal(tif.asarray(), sample)
            meta = json.loads(tif.pages[0].description)
            assert meta["roi_acquisition_xywh"] == [5 + x, 3 + y, width, height]
            assert meta["reconstruction_metadata"] == {"units": "inverse_mm"}
        csv_path = tmp_path / "axial-profile.csv"
        dialog._write_profile_export(csv_path, axial)
        with csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        np.testing.assert_array_equal([int(row["acquisition_index"]) for row in rows], 3 + y + np.arange(height))
        np.testing.assert_allclose([float(row["position_mm"]) for row in rows], -1 + 0.25 * (y + np.arange(height)))
        np.testing.assert_array_equal([float(row["value"]) for row in rows], sample.sum(axis=1))
        assert {int(row["finite_pixels"]) for row in rows} == {width}
        assert {(row["axis"], row["statistic"], row["z_acquisition_start"]) for row in rows} == {("Y", "sum", "9")}

        dialog.start.setValue(0)
        dialog.stop.setValue(3)
        dialog.method.setCurrentIndex(dialog.method.findData("sum"))
        roi = dialog.axial.roi_bounds()
        dialog.project.click()
        for _ in range(150):
            if dialog._task is None:
                break
            QtTest.QTest.qWait(10)
        assert dialog.tabs.currentWidget() is dialog.projection, dialog.status.text()
        assert not dialog.export_roi_only.isEnabled()
        projection = dialog._source()
        path = tmp_path / "projection.tif"
        dialog._write_export(path, projection, figure=False)
        x, y, width, height = roi
        with tifffile.TiffFile(path) as tif:
            np.testing.assert_array_equal(
                tif.asarray(), source[:, y:y + height, x:x + width].sum(axis=0),
            )
            meta = json.loads(tif.pages[0].description)
            assert meta["operation"] == "sum"
            assert meta["roi_xywh"] == list(roi)
        dialog.stop.setValue(2)
        assert dialog.tabs.currentWidget() is dialog.axial
    finally:
        dialog.reject()
        dialog.deleteLater()
        app.processEvents()


def test_filtered_preview_exports_native_values_and_source_index(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    source = np.zeros((4, 8, 10), np.float32)
    filtered = np.arange(80, dtype=np.float32).reshape(8, 10)
    handle = SimpleNamespace(
        volume=source, volume_metadata={}, recipe={}, volume_spacing_mm=(0.5, 1.0, 1.0),
        volume_world_origin_mm=(0.0, 0.0, 0.0), volume_index_origin=(0, 0, 0),
        run_dir=tmp_path, reconstruction_stage="reconstruction-fixture",
    )
    settings = {"method": "gaussian", "parameters": {"sigma": 1}}
    dialog = VolumeAnalysisDialog(handle, (3, 0, 0), preview=(filtered, settings))
    try:
        path = tmp_path / "preview.tif"
        dialog._write_export(path, dialog._source(), figure=False)
        with tifffile.TiffFile(path) as tif:
            np.testing.assert_array_equal(tif.asarray(), filtered)
            meta = json.loads(tif.pages[0].description)
            assert meta["z_start_stop"] == [3, 4]
            assert meta["postprocessing_preview"] == settings
        profile = tmp_path / "preview.csv"
        dialog._write_profile_export(profile, dialog._source())
        with profile.open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        assert row["filter"] == settings["method"]
        assert json.loads(row["filter_parameters"]) == settings["parameters"]
    finally:
        dialog.reject()
        dialog.deleteLater()
        app.processEvents()


def test_embedded_analysis_reads_the_latest_axial_slice_in_background(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    source = np.arange(4 * 8 * 10, dtype=np.float32).reshape(4, 8, 10)
    started = Event()
    release = Event()

    class DelayedVolume(_TrackedVolume):
        def __getitem__(self, key):
            if key[0] == 0:
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release the first read.")
            return super().__getitem__(key)

    volume = DelayedVolume(source)
    handle = SimpleNamespace(
        volume=volume, volume_metadata={}, volume_spacing_mm=(0.5, 1.0, 1.0),
        volume_world_origin_mm=(0.0, 0.0, 0.0), volume_index_origin=(0, 0, 0),
        run_dir=tmp_path, reconstruction_stage="reconstruction-fixture",
    )
    panel = VolumeAnalysisPanel(handle)
    try:
        assert started.wait(2)
        panel.z.setValue(1)
        panel.z.setValue(3)
        assert "Loading" in panel.slice_label.text()
        assert not panel.export_tiff.isEnabled()
        assert not panel.project.isEnabled()
        release.set()
        for _ in range(150):
            if panel._slice_task is None:
                break
            QtTest.QTest.qWait(10)
        assert panel._slice_task is None
        assert [key[0] for key in volume.reads] == [0, 3]
        np.testing.assert_array_equal(panel.axial.image, source[3])
        assert panel._source()[2] == (3, 4)
        assert panel.export_tiff.isEnabled()
    finally:
        release.set()
        panel.stop()
        panel.deleteLater()
        app.processEvents()


def test_oblique_plane_samples_a_physical_ramp_with_bounded_lazy_reads(monkeypatch):
    import neutron_imaging_gui.oblique_slice as sampler

    shape = (17, 11, 15)
    spacing = (0.7, 0.3, 0.2)
    pivot = (8, 5, 6)
    z, y, x = np.indices(shape) * np.asarray(spacing)[:, None, None, None]
    ramp = (2 * z + 3 * y - x).astype(np.float32)
    plane = oblique_plane(shape, spacing, pivot, (36, -22))
    monkeypatch.setattr(sampler, "_MAX_DECODE_BYTES", 800)

    class LazyVolume:
        shape = ramp.shape
        dtype = ramp.dtype
        reads = []

        def __getitem__(self, selection):
            self.reads.append(selection)
            block = ramp[selection]
            assert block.nbytes <= 800
            return block

    volume = LazyVolume()
    result = read_oblique_slice(volume, spacing, plane)
    assert len(volume.reads) > 1
    u = plane.origin_uv[0] + np.arange(plane.shape[1]) * plane.spacing_uv[0]
    v = plane.origin_uv[1] + np.arange(plane.shape[0]) * plane.spacing_uv[1]
    world = np.asarray(pivot)[:, None, None] * np.asarray(spacing)[:, None, None]
    world = (world + np.asarray(plane.direction_u_zyx)[:, None, None] * u[None, None, :]
             + np.asarray(plane.direction_v_zyx)[:, None, None] * v[None, :, None])
    valid = np.all((world >= -1e-8) & (world <= (np.asarray(shape) - 1)[:, None, None]
                                        * np.asarray(spacing)[:, None, None] + 1e-8), axis=0)
    np.testing.assert_array_equal(np.isfinite(result), valid)
    np.testing.assert_allclose(result[valid], (2 * world[0] + 3 * world[1] - world[2])[valid], atol=2e-6)
    cancel = Event()
    cancel.set()
    previous_reads = len(volume.reads)
    with pytest.raises(CancelledError):
        read_oblique_slice(volume, spacing, plane, cancel=cancel)
    assert len(volume.reads) == previous_reads


def test_oblique_cardinal_angles_cover_the_true_volume_intersection():
    volume = np.arange(19 * 5 * 7, dtype=np.float32).reshape(19, 5, 7)
    spacing = (0.6, 0.2, 0.15)
    pivot = (10, 2, 3)
    axial = oblique_plane(volume.shape, spacing, pivot, (0, 0))
    np.testing.assert_array_equal(read_oblique_slice(volume, spacing, axial), volume[10, :, :])
    coronal = oblique_plane(volume.shape, spacing, pivot, (90, 0))
    np.testing.assert_allclose(coronal.spacing_uv, (spacing[2], spacing[0]))
    np.testing.assert_allclose(read_oblique_slice(volume, spacing, coronal), volume[:, 2, :], atol=1e-6)
    sagittal = oblique_plane(volume.shape, spacing, pivot, (0, 90))
    np.testing.assert_allclose(sagittal.spacing_uv, (spacing[0], spacing[1]))
    np.testing.assert_allclose(read_oblique_slice(volume, spacing, sagittal), volume[::-1, :, 3].T, atol=1e-6)


def test_analysis_xyz_and_oblique_share_export_previews(tmp_path, monkeypatch):
    from neutron_imaging_gui.export_dialogs import CurrentImageExportDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    volume = np.arange(8 * 5 * 11, dtype=np.float32).reshape(8, 5, 11)
    handle = SimpleNamespace(
        volume=volume, volume_metadata={}, recipe={}, volume_spacing_mm=(0.5, 0.3, 0.2),
        volume_world_origin_mm=(1.0, -2.0, 3.0), volume_index_origin=(2, 3, 4),
        run_dir=tmp_path, reconstruction_stage="reconstruction-fixture",
    )
    panel = VolumeAnalysisPanel(handle, (4, 2, 5), crosshair=lambda: (3, 1, 6))
    previews = []

    def accept_preview(dialog):
        options = dialog.options()
        previews.append((options.format, dialog._coordinate_labels, dialog._image.shape))
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(CurrentImageExportDialog, "exec_", accept_preview)

    def wait_until_ready(mode):
        for _ in range(150):
            if panel._source() is not None:
                break
            QtTest.QTest.qWait(10)
        assert panel._source() is not None, panel.slice_label.toolTip()
        assert panel._source()[3] == mode

    try:
        wait_until_ready("slice")
        panel.slice_view.setCurrentIndex(panel.slice_view.findData("coronal"))
        wait_until_ready("coronal")
        assert panel.z.maximum() == volume.shape[1] - 1
        assert panel.z.value() == 2
        np.testing.assert_array_equal(panel.axial.image, volume[:, 2, :])
        panel.slice_view.setCurrentIndex(panel.slice_view.findData("sagittal"))
        wait_until_ready("sagittal")
        assert panel.z.maximum() == volume.shape[2] - 1
        np.testing.assert_array_equal(panel.axial.image, volume[:, :, 5])
        tiff = panel._open_export(panel._source(), "tiff")
        with tifffile.TiffFile(tiff) as file:
            np.testing.assert_array_equal(file.asarray(), volume[:, :, 5])
            metadata = json.loads(file.pages[0].description)
        assert metadata["slice_spacing_horizontal_vertical_mm"] == [0.3, 0.5]
        assert metadata["section_plane"]["first_pixel_world_zyx_mm"] == [1.0, -2.0, 4.0]

        panel.slice_view.setCurrentIndex(panel.slice_view.findData("oblique"))
        panel.oblique_angles[0].setValue(90)
        panel._use_crosshair()
        wait_until_ready("oblique")
        np.testing.assert_allclose(panel.axial.image, volume[:, 1, :], atol=1e-6)
        assert panel.profile_axis.itemText(0) == "U"
        assert panel.profile_axis.itemText(1) == "V"
        panel.export_roi_only.setChecked(True)
        selection = panel._source()
        figure = panel._open_export(selection, "figure")
        assert figure.read_bytes().startswith(b"\x89PNG")
        csv_path = panel._open_export(selection, "csv")
        with csv_path.open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        assert row["axis"] == "U"
        assert "plane_index" in row
        assert json.loads(row["section_plane"])["pivot_index_zyx"] == [3, 1, 6]
        assert previews == [
            ("tiff", ("Y (mm)", "Z (mm)"), volume[:, :, 5].shape),
            ("png_styled", ("U (mm)", "V (mm)"), selection[-1].shape),
            ("profile_csv", ("U (mm)", "V (mm)"), selection[-1].shape),
        ]
        panel.slice_view.setCurrentIndex(panel.slice_view.findData("slice"))
        wait_until_ready("slice")
        assert panel.project.isEnabled()
        assert panel.profile_axis.itemText(0) == "X"
    finally:
        panel.stop()
        panel.deleteLater()
        app.processEvents()
