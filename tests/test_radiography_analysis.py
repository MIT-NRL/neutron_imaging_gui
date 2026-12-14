import csv
import json
import os

import numpy as np
import pytest
from qtpy import QtGui, QtWidgets
import tifffile

from neutron_imaging_gui.export_dialogs import CurrentImageExportDialog
from neutron_imaging_gui.radiography_analysis import RadiographyAnalysisDialog, RadiographyAnalysisSource

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def analysis(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    image = np.arange(7 * 9, dtype=np.float64).reshape(7, 9)
    image[1, 2] = np.nan
    path = tmp_path / "raw.tif"
    tifffile.imwrite(path, image)

    def manifest():
        return {
            "processing": {"crop": [6, 13, 10, 19], "merge_method": "median"},
            "inputs": {"samples": [{"path": str(path), "filename": path.name}]},
            "products": {"sample": {"source_files": [str(path)]}},
        }

    source = RadiographyAnalysisSource.from_reduction(
        "B", "sample", "Transmission", image, manifest, crop=[6, 13, 10, 19],
        spacing_mm=(0.25, 0.5), initial_roi=(2, 1, 3, 2),
    )
    counts = RadiographyAnalysisSource.from_reduction(
        "A", "sample", "Combined sample", 50 * image, manifest, crop=[6, 13, 10, 19],
    )
    dialog = RadiographyAnalysisDialog(
        (source, counts), output_dir=tmp_path, source_groups=((path,),),
        protected_paths=(tmp_path / "reductions",),
    )
    try:
        yield dialog, image, path
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_profiles_follow_detector_origin_and_ignore_invalid_values(analysis):
    dialog, image, _ = analysis
    assert dialog.canvas.roi_bounds() == (2, 1, 3, 2)
    x, profile = dialog.curve.getData()
    np.testing.assert_allclose(x, [3, 3.25, 3.5])
    np.testing.assert_allclose(profile, np.nanmean(image[1:3, 2:5], axis=0))
    dialog.axis.setCurrentText("Y")
    dialog.statistic.setCurrentText("Sum")
    y, profile = dialog.curve.getData()
    np.testing.assert_allclose(y, [3.5, 4])
    np.testing.assert_allclose(profile, np.nansum(image[1:3, 2:5], axis=1))
    dialog.levels.set_limits(0, 40)
    dialog.source_choice.setCurrentIndex(1)
    assert dialog.source.coordinate_units == "px"
    assert not dialog.levels.raw
    dialog.source_choice.setCurrentIndex(0)
    assert dialog.levels.raw and dialog.levels.limits == (0, 40)


def test_exports_preserve_values_coordinates_and_provenance(analysis, tmp_path):
    dialog, image, source = analysis
    for kind, region in (("image", image), ("roi", image[1:3, 2:5])):
        path = tmp_path / f"{kind}.tif"
        dialog._write_export(path, kind)
        with tifffile.TiffFile(path) as saved:
            np.testing.assert_array_equal(saved.asarray(), region)
            assert saved.asarray().dtype == image.dtype
            metadata = json.loads(saved.pages[0].description)
        assert metadata["source_inputs"]["sample"][0]["path"] == str(source)
        assert metadata["native_pixel_origin_xy"] == ([12, 7] if kind == "roi" else [10, 6])
        assert metadata["coordinate_units"] == "mm"

    profile = tmp_path / "profile.csv"
    dialog._write_export(profile, "profile")
    with profile.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["position_mm"] == "3.0"
    assert rows[0]["finite_pixels"] == "1"
    assert rows[0]["source_product"] == "sample_transmission"

    for suffix, header in (("png", b"\x89PNG"), ("pdf", b"%PDF"), ("svg", b"<?xml")):
        destination = tmp_path / f"figure.{suffix}"
        dialog._write_export(destination, "figure")
        assert destination.read_bytes().startswith(header)


def test_analysis_protects_acquisitions_and_checkpoint_directories(analysis, tmp_path):
    dialog, image, path = analysis
    alias = tmp_path / "alias.tif"
    os.link(path, alias)
    for target in (path, alias):
        with pytest.raises(ValueError, match="overwrite an input"):
            dialog._write_export(target, "image")
    with pytest.raises(ValueError, match="outside the immutable checkpoints"):
        dialog._write_export(tmp_path / "reductions" / "latest" / "source.tif", "roi")
    np.testing.assert_array_equal(tifffile.imread(path), image)


def test_analysis_figure_dialog_exports_the_preview_settings(analysis, tmp_path, monkeypatch):
    dialog, _, _ = analysis
    output = tmp_path / "styled.png"

    def confirm(export):
        assert export.format_combo.currentData() == "png_styled"
        export.path_edit.setText(str(output))
        export.use_profile_roi_button.click()
        export.colormap_combo.setCurrentIndex(export.colormap_combo.findData("magma"))
        export.colorbar_check.setChecked(False)
        export.axis_labels_check.setChecked(False)
        export.tick_labels_check.setChecked(False)
        export.profile_check.setChecked(False)
        export.figure_width_spin.setValue(4)
        export.figure_height_spin.setValue(3)
        export.dpi_spin.setValue(120)
        export._refresh_preview()
        assert len(export.preview_figure.axes) == 1
        axes = export.preview_figure.axes[0]
        assert axes.images[0].get_cmap().name == "magma"
        np.testing.assert_allclose(axes.images[0].get_extent(), [2.875, 3.625, 4.25, 3.25])
        assert axes.get_xlabel() == axes.get_ylabel() == ""
        assert not len(axes.get_xticks()) and not len(axes.get_yticks())
        assert "1 file" in export.estimate_note.text()
        assert "480 × 360 px" in export.estimate_note.text()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(CurrentImageExportDialog, "exec_", confirm)
    dialog._export(figure=True)
    assert output.exists()
    exported = QtGui.QImage(str(output))
    assert (exported.width(), exported.height()) == (480, 360)


def test_export_dialog_confirms_existing_companion_once(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog = CurrentImageExportDialog(
        image=np.zeros((3, 5), dtype=np.float64), image_name="sample", initial_directory=tmp_path,
    )
    companion = tmp_path / "sample.json"
    companion.write_text("{}")
    prompts = []

    def respond(_parent, _title, paths, _buttons, _default):
        prompts.append(paths)
        return QtWidgets.QMessageBox.No if len(prompts) == 1 else QtWidgets.QMessageBox.Yes

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", respond)
    try:
        assert "120 B" in dialog.estimate_note.text()
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.Rejected
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.Accepted
        assert prompts == [str(companion), str(companion)]
    finally:
        dialog.deleteLater()
        app.processEvents()
