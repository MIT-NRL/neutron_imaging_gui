"""Preview settings match a production stripe pass on exactly the requested rows."""

from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
from qtpy import QtCore, QtWidgets

from neutron_imaging_gui.stripe_preview import StripePreviewPanel, compare_stripes


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_preview_matches_production_stripe_filter_and_reads_one_complete_row():
    from neutron_imaging_tools.advanced import preprocess_projections

    source = np.broadcast_to(
        np.linspace(0.82, 0.9, 30, dtype=np.float32)[:, None, None], (30, 7, 31)
    ).copy()
    source[:, 4, 8] *= 0.6
    source[:, 4, 19] *= 1.2
    reads = []

    def read(start, stop):
        reads.append((start, stop))
        return source[:, start:stop, :]

    request = {
        "shape": source.shape,
        "row": 4,
        "baseline": ("None", {}),
        "candidate": ("Sorting", {"size": 5}),
    }
    result = compare_stripes(request, read)
    expected, _ = preprocess_projections(
        source, {"ring_method": "sorting", "ring_params": {"size": 5}}
    )
    assert reads == [(4, 5)]
    np.testing.assert_array_equal(result["baseline"]["sinogram"], source[:, 4, :])
    np.testing.assert_array_equal(result["candidate"]["sinogram"], expected[:, 4, :])
    assert result["candidate"]["metrics"]["change_rms"] > 0
    assert (
        result["candidate"]["metrics"]["stripe_indicator"]
        < result["input_metrics"]["stripe_indicator"]
    )


def test_stripe_preview_rejects_shortened_angle_selection():
    request = {
        "shape": (30, 7, 31),
        "row": 4,
        "baseline": ("None", {}),
        "candidate": ("Sorting", {"size": 5}),
    }
    with pytest.raises(ValueError, match="all angles"):
        compare_stripes(request, lambda start, stop: np.zeros((29, stop - start, 31)))


def test_padded_stripe_preview_uses_the_cpu_budget(monkeypatch):
    from neutron_imaging_gui import stripe_preview
    from neutron_imaging_tools import advanced, reconstruction

    source = np.random.default_rng(42).uniform(.6, .93, (30, 7, 31)).astype(np.float32)
    request = {
        "shape": source.shape, "row": 3, "baseline": ("None", {}),
        "candidate": ("Sorting", {"size": 5}), "reconstruct": True,
    }
    base = advanced._stripe_rows
    rendezvous = Barrier(3, timeout=10)

    def overlapping(data, *args, **kwargs):
        assert data.shape[1] == 1
        rendezvous.wait()
        return base(data, *args, **kwargs)

    def assemble(model, projections, **kwargs):
        attenuation = projections[:, 2:5, :]
        return SimpleNamespace(recon_core=attenuation[:1, 1, :])

    monkeypatch.setattr(advanced, "_stripe_rows", overlapping)
    monkeypatch.setattr(stripe_preview, "_slice_model", lambda *args: object())
    monkeypatch.setattr(reconstruction, "reconstruct_leap_chunk", assemble)
    result = compare_stripes(
        request, lambda start, stop: source[:, start:stop],
        reconstruction_recipe={"reconstruction": {"pad_each": 1}},
        angles_deg=np.arange(30), cpus=3,
    )
    expected = source[:, 2:5].copy()
    base(expected, "sorting", {"size": 5})
    np.testing.assert_array_equal(result["candidate"]["sinogram"], expected[:, 1])


def test_single_row_comparison_can_run_two_cpu_methods_at_once(monkeypatch):
    from neutron_imaging_tools import advanced

    source = np.random.default_rng(43).uniform(.6, .93, (30, 7, 31)).astype(np.float32)
    request = {
        "shape": source.shape, "row": 3,
        "baseline": ("Sorting", {"size": 3}), "candidate": ("Sorting", {"size": 5}),
    }
    base = advanced._stripe_rows
    rendezvous = Barrier(2, timeout=10)

    def overlapping(*args, **kwargs):
        rendezvous.wait()
        return base(*args, **kwargs)

    monkeypatch.setattr(advanced, "_stripe_rows", overlapping)
    result = compare_stripes(request, lambda start, stop: source[:, start:stop], cpus=4)
    for side, size in (("baseline", 3), ("candidate", 5)):
        expected = source[:, 3:4].copy()
        base(expected, "sorting", {"size": size})
        np.testing.assert_array_equal(result[side]["sinogram"], expected[:, 0])


def test_panel_restores_parameters_and_applies_only_a_reviewed_candidate(qapp):
    panel = StripePreviewPanel()
    panel.set_source((30, 7, 31), {"crop": [11, 25, 1, 32], "binning": [2, 1]})
    panel.set_recipe("Sorting", {"size": 5})
    panel.baseline.set_selection("Vo · combined", {"la_size": 27, "sm_size": 7})
    panel.row.setValue(4)
    assert panel.row_readout.text() == "Native rows 19–20"
    assert not panel.use_buttons[1].isEnabled()
    requests, applied = [], []
    panel.runRequested.connect(requests.append)
    panel.applyRequested.connect(lambda label, params: applied.append((label, params)))
    panel.run_button.click()
    assert requests[0]["baseline"][1]["la_size"] == 27
    # Use the production baseline path without requiring the optional Vo
    # dependency in the GUI regression test.
    requests[0]["baseline"] = ("None", {})
    panel.show_result(compare_stripes(requests[0], lambda *_: np.ones((30, 1, 31))))
    panel.use_buttons[1].click()
    assert applied == [("Sorting", {"size": 5})]
    assert panel.images[0].image_item.levels.tolist() == panel.images[1].image_item.levels.tolist()
    assert not panel.images[2].image.any()
    displayed = [canvas.image for canvas in panel.images]
    metrics = panel.metrics.text()
    panel.candidate._controls["size"].setValue(7)
    panel.reconstruct.setChecked(True)
    panel.set_busy(True)
    panel.set_busy(False)
    assert all(canvas.image is image for canvas, image in zip(panel.images, displayed))
    assert panel.metrics.text() == metrics
    assert not panel.use_buttons[1].isEnabled()
    assert "Settings changed" in panel.status.text()


@pytest.mark.parametrize("value", [None, "21", float("nan"), 2**60, 2.5])
def test_malformed_expert_value_recovers_in_method_controls(qapp, value):
    panel = StripePreviewPanel()
    panel.set_recipe("Sorting", {"size": value, "dim": 2})
    assert panel.candidate.selection() == ("Sorting", {"size": 21, "dim": 2})
    assert panel.candidate.invalid_parameters == ["Sorting window (px)"]


def test_inspector_controls_stay_available_when_detector_locator_collapses(qapp):
    window = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(window)
    panel = StripePreviewPanel(inspector_controls=True)
    layout.addWidget(panel)
    layout.addWidget(panel.test_controls)
    panel.set_source((30, 7, 31))
    panel.set_projection(np.ones((7, 31)))
    window.show()
    qapp.processEvents()
    assert panel.projection.isVisible()
    assert panel.run_button.isVisible()
    panel.edit_settings.setChecked(False)
    assert not panel.projection.isVisible()
    assert panel.run_button.isVisible()
    assert panel.run_button.isEnabled()
    window.close()


def test_row_slider_keeps_spin_locator_and_preview_in_sync(qapp):
    panel = StripePreviewPanel()
    assert not panel.row_slider.isEnabled()
    panel.resize(900, 750)
    panel.set_source((30, 7, 31), {"crop": [11, 25, 1, 32], "binning": [2, 1]})
    panel.set_recipe("None", {})
    assert panel.row_slider.maximum() == 6
    assert panel.row_slider.value() == panel.row.value() == 3

    panel.row.setValue(5)
    assert panel.row_slider.value() == 5
    panel.row_slider.setValue(4)
    assert panel.row.value() == 4
    assert panel.row_readout.text() == "Native rows 19–20"
    tried = []
    panel.runRequested.connect(tried.append)
    panel.run_button.click()
    assert tried[0]["row"] == 4
    assert tried[0]["reconstruct"] is False
    panel.show_result(compare_stripes(tried[0], lambda *_: np.ones((30, 1, 31))))
    assert panel.images[0].image is not None

    panel.set_projection(np.ones((7, 31)))
    panel.show()
    qapp.processEvents()
    view = panel.projection.view_box

    class DetectorClick:
        def button(self):
            return QtCore.Qt.LeftButton

        def scenePos(self):
            return view.mapViewToScene(QtCore.QPointF(8.5, 2.5))

    panel.set_busy(True)
    assert not panel.row_slider.isEnabled()
    panel._clicked(DetectorClick())
    assert panel.row_slider.value() == 4
    panel.set_busy(False)
    panel._clicked(DetectorClick())
    assert panel.row.value() == panel.row_slider.value() == 2
    assert panel.images[0].image is not None
    assert "row 4" in panel.status.text()
    assert not panel.use_buttons[1].isEnabled()
    panel.run_button.click()
    assert tried[-1]["row"] == 2
    panel.show_result(compare_stripes(tried[-1], lambda *_: np.full((30, 1, 31), .75)))
    assert panel.use_buttons[1].isEnabled()
    np.testing.assert_allclose(panel.images[0].image, .75)
    panel.set_source((30, 2, 31))
    assert panel.images[0].image is None
    assert panel.row_slider.maximum() == 1
    assert panel.row.value() == panel.row_slider.value() == 1
    assert panel.projection.image is None
    panel.set_source(None)
    assert panel.row_slider.maximum() == 0
    assert not panel.row_slider.isEnabled()
    panel.close()


def test_manual_sorting_candidate_keeps_baseline(qapp):
    panel = StripePreviewPanel()
    panel.set_source((100, 24, 32))
    baseline = panel.baseline.selection()
    panel.candidate.method.setCurrentText("Sorting")
    panel.candidate._controls["size"].setValue(7)
    assert panel.candidate.selection() == ("Sorting", {"size": 7})
    assert panel.baseline.selection() == baseline
    assert not panel.use_buttons[1].isEnabled()
    panel.close()
