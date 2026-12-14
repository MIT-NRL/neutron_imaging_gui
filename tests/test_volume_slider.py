"""Volume sliders preview linked crosshairs before committing a slice."""

import os
from time import monotonic

import numpy as np
import pytest
from qtpy import QtCore, QtTest, QtWidgets

from neutron_imaging_gui.workspace_geometry import VolumePanel
from neutron_imaging_gui.workspace_model import DemoData
from neutron_imaging_gui.workspace_widgets import COLORS

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def volume_panel():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = VolumePanel(DemoData())
    yield panel
    panel.deleteLater()
    app.sendPostedEvents(panel, QtCore.QEvent.DeferredDelete)


@pytest.mark.parametrize(
    "slider_index, axis, dimension, linked_lines",
    [
        (0, "Z", 0, ((1, "y"), (2, "y"))),
        (1, "X", 2, ((0, "x"), (2, "x"))),
        (2, "Y", 1, ((0, "y"), (1, "x"))),
    ],
)
def test_slider_highlights_and_previews_only_its_axis(
    volume_panel, slider_index, axis, dimension, linked_lines
):
    panel = volume_panel
    slider = panel.sliders[slider_index]
    assert any(
        label.buddy() is slider and label.text() == f"{axis} axis"
        for label in panel.findChildren(QtWidgets.QLabel)
    )
    lines = [
        getattr(canvas, f"crosshair_{direction}")
        for canvas in panel.canvases
        for direction in ("x", "y")
    ]
    linked = [getattr(panel.canvases[i], f"crosshair_{line}") for i, line in linked_lines]
    original_positions = [line.value() for line in lines]
    original_indices = panel.indices
    original_image = panel.canvases[slider_index].image
    position = original_indices[dimension] + 2

    QtCore.QCoreApplication.sendEvent(slider, QtCore.QEvent(QtCore.QEvent.Enter))
    for line in lines:
        assert line.pen.color().name() == COLORS["amber" if line in linked else "blue"]

    slider.setSliderDown(True)
    slider.setSliderPosition(position)
    QtCore.QCoreApplication.sendEvent(slider, QtCore.QEvent(QtCore.QEvent.Leave))
    assert slider.value() == original_indices[dimension]
    assert panel.indices == original_indices
    assert panel.canvases[slider_index].image is original_image
    assert panel.position_labels[slider_index].text().startswith(f"{axis.lower()} {position} ")
    for line, original_position in zip(lines, original_positions):
        assert line.value() == (position + .5 if line in linked else original_position)
        assert line.pen.color().name() == COLORS["amber" if line in linked else "blue"]

    slider.setSliderDown(False)
    assert panel.indices[dimension] == position
    assert panel.canvases[slider_index].image is not original_image
    assert all(line.value() == position + .5 for line in linked)
    assert all(line.pen.color().name() == COLORS["blue"] for line in lines)


def test_axial_slider_reuses_the_current_decoded_chunk():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    data = np.arange(8 * 12 * 16, dtype=np.float32).reshape((8, 12, 16))

    class Volume:
        shape = data.shape
        dtype = data.dtype
        chunks = (4, 8, 8)

        def __init__(self):
            self.reads = []

        def __getitem__(self, selection):
            self.reads.append(selection)
            return data[selection]

    panel = VolumePanel(DemoData())
    volume = Volume()
    try:
        panel.set_volume(volume, indices=(4, 6, 8))
        limit = monotonic() + 5
        while panel._plane_indices != [4, 8, 6] and monotonic() < limit:
            QtTest.QTest.qWait(5)
        assert panel._plane_indices == [4, 8, 6]
        assert slice(4, 8) in volume.reads
        np.testing.assert_array_equal(panel.canvases[0].image, data[4])

        completed_reads = list(volume.reads)
        panel.set_indices(5, 6, 8)
        panel._start_slice_reads()
        np.testing.assert_array_equal(panel.canvases[0].image, data[5])
        assert volume.reads == completed_reads
    finally:
        panel.deleteLater()
        app.sendPostedEvents(panel, QtCore.QEvent.DeferredDelete)
