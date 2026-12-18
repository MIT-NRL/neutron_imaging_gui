"""Photometric comparison controls preserve scientific arrays and picture scales."""

import numpy as np
import pytest
from qtpy import QtCore, QtWidgets

from neutron_imaging_gui.comparison_display import ComparisonDisplay
from neutron_imaging_gui.workspace_widgets import COLORS, ImageCanvas


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def display(qapp):
    comparison = ComparisonDisplay()
    canvases = [ImageCanvas() for _ in range(3)]
    yield comparison, canvases
    comparison.clear()
    for canvas in canvases:
        canvas.close()
    comparison.close()


def levels(canvas):
    return tuple(canvas.image_item.levels)


def show(comparison, canvases, left, right, diff, **kwargs):
    kwargs.setdefault("titles", ("A", "B", "B − A"))
    comparison.set_images(canvases, left, right, diff, **kwargs)


def test_disparate_units_use_independent_percentile_levels(display):
    comparison, (a, b, delta) = display
    counts = np.arange(100, 125, dtype=float).reshape(5, 5)
    transmission = (counts - 100) / 40
    show(comparison, (a, b, delta), counts, transmission, None, comparable=False)
    assert levels(a)[0] >= 100
    assert levels(b)[1] < 1
    assert not comparison.diff_row.isVisibleTo(comparison)
    assert delta.isHidden() and delta.image is None
    comparison.sliders["low"].setValue(0)
    comparison.sliders["high"].setValue(1000)
    assert levels(a) == (100, 124)
    assert levels(b) == (0, 0.6)
    show(comparison, (a, b, delta), transmission, transmission + 0.1,
         np.full_like(transmission, 0.1), units="transmission")
    assert levels(a) == levels(b) == pytest.approx((0, 0.7))
    assert comparison.diff_row.isVisibleTo(comparison)
    assert not delta.isHidden()


def test_sliders_have_fixed_size_and_no_inline_value_text(display):
    comparison, _ = display
    widths = {key: s.width() for key, s in comparison.sliders.items()}
    for key, slider in comparison.sliders.items():
        assert slider.minimumWidth() == slider.maximumWidth()
        slider.setValue(slider.maximum() // 3)
        assert slider.width() == widths[key]
        assert slider.toolTip()  # Exact value is a tooltip, not row text.
    assert not hasattr(comparison, "scale")  # No percentile/raw dropdown.


def test_difference_span_slider_stretch_and_raw(display):
    comparison, (a, b, delta) = display
    original = np.ones((100, 100), dtype=float)
    diff = np.zeros_like(original)
    diff[0, 0], diff[1, 0], diff[2, 0] = -12, 0.5, 2
    show(comparison, (a, b, delta), original, original + diff, diff, units="counts")
    # Default ± span: 90th percentile of the nonzero |changes|, asinh stretch on.
    assert levels(delta) == pytest.approx((-10, 10))
    assert delta._signed_asinh
    comparison.stretch.setChecked(False)
    assert not delta._signed_asinh
    comparison.sliders["span"].setValue(1000)
    assert levels(delta) == pytest.approx((-12, 12))
    comparison.raw_toggle.setChecked(True)
    comparison.sliders["span"].setValue(250)
    assert levels(delta) == pytest.approx((-3, 3))
    np.testing.assert_array_equal(delta.image, diff)

    unchanged = np.zeros_like(original)
    comparison.reset()
    show(comparison, (a, b, delta), original, original, unchanged, units="counts")
    assert levels(delta) == (-1, 1)
    assert np.all(np.isfinite(levels(a))) and levels(a)[0] < levels(a)[1]


def test_outlier_switch_preserves_signed_changes_and_block_map(display):
    comparison, canvases = display
    before = np.array([[0, 20]], dtype=np.uint16)
    after = np.array([[10, 10]], dtype=np.uint16)
    mask = np.array([[2, 1]], dtype=np.uint8)
    show(comparison, canvases, before, after, None, outlier_map=mask, outlier_stride=2)
    assert comparison.signed_change.isVisibleTo(comparison)
    comparison.signed_change.click()
    np.testing.assert_array_equal(canvases[2].image, [[10, -10]])
    assert "sampled" in canvases[2].title_label.text()
    assert comparison.diff_row.isVisibleTo(comparison)
    assert comparison.outlier_legend.isHidden()
    comparison.signed_change.click()
    np.testing.assert_array_equal(canvases[2].image, mask)
    assert "Replacement blocks" in canvases[2].title_label.text()
    comparison.clear()
    assert comparison.signed_change.isHidden()


def test_outlier_colors_are_fixed_and_the_legend_follows_the_image(display):
    comparison, canvases = display
    delta = canvases[2]
    image = np.ones((2, 4), np.float32)
    mask = np.tile(np.arange(4, dtype=np.uint8), (2, 1))
    show(comparison, canvases, image, image, None, outlier_map=mask)
    assert comparison.outlier_legend.isVisibleTo(comparison)
    assert comparison.mixed_outliers.isVisibleTo(comparison)
    assert not comparison.diff_row.isVisibleTo(comparison)
    comparison.cmap.setCurrentText("magma")
    comparison.reset()
    delta.image_item.render()
    rendered = delta.image_item.qimage
    assert [rendered.pixelColor(x, 0).name() for x in range(4)] == [
        COLORS[name] for name in ("canvas", "amber", "blue", "violet")
    ]
    assert not delta.image_item.autoDownsample

    mask = mask.copy()
    mask[mask == 3] = 0
    show(comparison, canvases, image, image, None, outlier_map=mask)
    assert not comparison.mixed_outliers.isVisibleTo(comparison)
    show(comparison, canvases, image, image, np.zeros_like(image))
    assert not comparison.outlier_legend.isVisibleTo(comparison)
    assert comparison.diff_row.isVisibleTo(comparison)
    assert delta.image_item.autoDownsample


def test_percentile_raw_and_gamma_sliders_with_reset(display):
    comparison, (a, b, delta) = display
    image = np.linspace(0, 100, 10_000).reshape(100, 100)
    show(comparison, (a, b, delta), image, image + 1, np.ones_like(image), units="counts")
    low, high, gamma = (comparison.sliders[k] for k in ("low", "high", "gamma"))
    high.setValue(500)  # 50th percentile
    assert comparison.percentiles[1] == pytest.approx(50)
    assert levels(a)[1] == pytest.approx(np.percentile(comparison._samples[0], 50))
    assert levels(a) == levels(b)
    gamma.setValue(int(comparison._gamma_to_fraction(2.0) * 1000))
    assert a._gamma == pytest.approx(2.0, rel=0.01)
    previous = a.image_item.lut.copy()
    comparison.cmap.setCurrentText("viridis")
    assert np.any(previous != a.image_item.lut)
    np.testing.assert_array_equal(a.image, image)  # Display only.

    comparison.raw_toggle.setChecked(True)
    low.setValue(250)
    lo, hi = comparison._raw_bounds()
    assert levels(a)[0] == pytest.approx(lo + 0.25 * (hi - lo))
    assert "counts" in low.toolTip()
    low.setValue(high.value())  # Crossing handles stay ordered.
    assert levels(a)[0] < levels(a)[1]

    comparison.reset()
    assert not comparison.raw_toggle.isChecked()
    assert comparison.percentiles == [1.0, 99.0]
    assert a._gamma == 1.0
    assert levels(a) == pytest.approx(tuple(np.percentile(comparison._samples[0], [1, 99])))
    comparison.clear()
    assert a.image is b.image is delta.image is None


@pytest.mark.parametrize("review", [False, True])
def test_radiography_typed_limits_are_independent_of_slider_resolution(qapp, review):
    from neutron_imaging_gui.reconstruction_levels import (
        ReconstructionLevelControls, ReconstructionLevels,
    )

    image = np.arange(100, dtype=float).reshape(10, 10)
    if review:
        state = ReconstructionLevels()
        state.set_images([image])
        controls = ReconstructionLevelControls(state, lambda: None, editable=True)
    else:
        controls = state = ComparisonDisplay(editable=True)
        show(controls, [ImageCanvas() for _ in range(3)], image, image, image * 0)

    fields = controls.editors.fields

    def enter(key, value):
        fields[key].setText(value)
        fields[key].editingFinished.emit()

    enter("low", "1.234567")
    controls.sliders["high"].setValue(950)
    assert tuple(state.percentiles) == (1.234567, 95)
    assert fields["high"].text() == "95"
    enter("high", "-1")
    assert fields["high"].text() == "95"
    enter("gamma", "2.25")
    enter("gamma", "nan")
    assert state.gamma == 2.25
    controls.raw_toggle.click()
    enter("low", "-3.456789")
    enter("high", "112.25")
    assert (state.limits if review else state.raw_levels) == (-3.456789, 112.25)
    controls.sliders["low"].setValue(300)
    assert float(fields["high"].text()) == 112.25
    controls.reset_button.click()
    assert [field.text() for field in fields.values()] == ["1", "99", "1"]
    np.testing.assert_array_equal(image, np.arange(100).reshape(10, 10))
    controls.close()


@pytest.mark.parametrize("stride", [1, 2])
def test_replacement_dialog_only_for_sampled_blocks(display, qapp, stride):
    from types import SimpleNamespace

    from neutron_imaging_gui.image_analysis import PixelBlocks

    canvas = display[1][0]
    before = np.ones((8, 8))
    after = before.copy()
    before[3, 3] = 300
    canvas.resize(600, 450)
    canvas.show()
    canvas.set_image(before[::stride, ::stride], reset=True)
    canvas.pixel_blocks = PixelBlocks((before, after), stride)
    qapp.processEvents()
    point = canvas.view_box.mapViewToScene(QtCore.QPointF(3.5 / stride, 3.5 / stride))
    canvas._hover(point)
    assert ("click" in canvas.readout_label.text()) == (stride > 1)
    if stride == 1:
        assert "300 → 1" in canvas.readout_label.text()
    canvas._inspect_block(SimpleNamespace(button=lambda: QtCore.Qt.LeftButton, scenePos=lambda: point))
    assert bool(canvas.findChildren(QtWidgets.QDialog)) == (stride > 1)
