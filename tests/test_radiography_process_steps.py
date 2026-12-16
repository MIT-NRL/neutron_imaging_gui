"""Check the step comparison contract independently of scientific workers."""

from types import SimpleNamespace

import numpy as np
import pytest
from qtpy import QtWidgets

from neutron_imaging_gui.radiography_process import RadiographyProcess


@pytest.fixture
def step_panel():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = SimpleNamespace(
        mode="Radiography", stage="Process", _live_ready=True, _updating=False,
        session={"demo": False, "display": {}, "sources": {
            "projections": ["sample_001.tif"], "white": ["white_001.tif"], "dark": [],
        }},
        views=QtWidgets.QStackedWidget(),
        radio_grouping=QtWidgets.QComboBox(), radio_group_summary=QtWidgets.QLabel(), expert_toggle=QtWidgets.QCheckBox(),
        _radio_dose_widgets=[QtWidgets.QCheckBox()],
        radio_crop_check=QtWidgets.QCheckBox(), raw_filter_check=QtWidgets.QCheckBox(),
        normalized_filter_check=QtWidgets.QCheckBox(), dose_check=QtWidgets.QCheckBox(),
        radiography_denoise_method=QtWidgets.QComboBox(),
        _radio_normalizes=lambda: True,
        test_radiography_settings=lambda: None,
        compare_radiography_variants=lambda: None,
        preview_radiography_step=lambda *_, **kwargs: None,
        load_radiography_settings=lambda: None,
        save_radiography_settings=lambda: None,
        use_radiography_step_settings=lambda *_: None,
        mark_dirty=lambda: None,
    )
    for name in ("radio_crop_group", "_radio_reference_group", "raw_filter_group", "radiography_dose_group",
                 "normalized_filter_group", "radiography_denoise_group", "processing_flow_note",
                 "radio_save_checkpoint", "expert_group", "radio_output_combo"):
        setattr(window, name, QtWidgets.QGroupBox())
    panel = RadiographyProcess(window)
    panel.sync_actions(ready=True, busy=False, real=True)
    panel.sync_settings()
    yield panel
    window.views.deleteLater()
    app.processEvents()


def _open_step(panel, step):
    index = next(i for i in range(panel.tabs.count()) if panel.tabs.tabData(i) == step)
    panel.tabs.setCurrentIndex(index)


def _result(value, *, identity="input-1", origin=(0, 0), comparable=True):
    before, after = (np.full((3, 4), item, np.float32) for item in (3, value))
    return SimpleNamespace(
        before=before, after=after, before_title="Before", after_title="After",
        input_identity=identity, before_shape=before.shape, after_shape=after.shape,
        before_origin=(0, 0), after_origin=origin, before_stride=1, after_stride=1,
        comparable=comparable, message="Test result",
    )


def test_stage_comparison_requires_matching_input_and_output_grid(step_panel):
    panel = step_panel
    _open_step(panel, "raw_filter")
    sample, files = panel.selected_files()
    assert files == ("sample_001.tif",)
    assert panel.source.findData("white") >= 0
    first = _result(4)
    panel.stage_result(sample, "raw_filter", "sample", first, settings={"method": "median"})
    np.testing.assert_array_equal(panel.canvases[2].image, np.ones((3, 4)))
    panel.stage_result(sample, "raw_filter", "sample", _result(6))
    panel.view_mode.setCurrentIndex(panel.view_mode.findData("previous"))
    np.testing.assert_array_equal(panel.canvases[2].image, np.full((3, 4), 2))
    assert panel.use_previous.isEnabled()

    panel.stage_result(sample, "raw_filter", "sample", _result(7, origin=(10, 0)))
    assert panel.canvases[2].image is None
    panel.stage_result(sample, "raw_filter", "sample", _result(8, identity="input-2", origin=(10, 0)))
    assert panel.canvases[2].image is None
    assert not panel.use_previous.isEnabled()


def test_step_controls_follow_the_active_tab_and_counts_mode(step_panel):
    panel = step_panel
    window = panel.window
    _open_step(panel, "normalize")
    assert window.radio_crop_group.isHidden()
    assert not window.radio_output_combo.isHidden()
    assert window._radio_dose_widgets[0].isHidden()
    assert panel.source.isHidden()
    assert window.session["display"]["radiography_process_step"] == "normalize"

    window._radio_normalizes = lambda: False
    _open_step(panel, "dose")
    assert not window._radio_dose_widgets[0].isHidden()
    assert window.radio_output_combo.isHidden()
    assert not panel.preview_step.isEnabled()
    assert panel.next_step.isEnabled()
    assert "normalized transmission" in panel.status.text()


def test_repeating_preview_keeps_the_previous_candidate(step_panel):
    panel = step_panel
    sample, _ = panel.selected_files()
    _open_step(panel, "merge")
    first = {"method": "median"}
    second = {"method": "mean"}
    panel.stage_result(sample, "merge", "sample", _result(4), settings=first)
    panel.stage_result(sample, "merge", "sample", _result(6), settings=second)
    panel.stage_result(sample, "merge", "sample", _result(6), settings=second)
    panel.view_mode.setCurrentIndex(panel.view_mode.findData("previous"))
    np.testing.assert_array_equal(panel.canvases[2].image, np.full((3, 4), 2))
    _open_step(panel, "summary")
    assert panel.tabs.currentIndex() == 0
    assert panel.preview_step.isHidden()
    panel.summary.itemWidget(panel.summary.topLevelItem(1), 2).click()
    assert panel.selected_stage() == "merge"
    _open_step(panel, "attenuation")
    assert not panel.next_step.isEnabled()
    panel.mode.setCurrentIndex(1)
    panel.next_step.click()
    assert panel.selected_stage() == "summary"


def test_counts_return_to_overview_after_normalize(step_panel):
    step_panel.window._radio_normalizes = lambda: False
    _open_step(step_panel, "normalize")
    step_panel.next_step.click()
    assert step_panel.selected_stage() == "summary"


def test_counts_steps_are_available_before_white_fields(step_panel):
    panel = step_panel
    panel.window.session["sources"]["white"] = []
    panel.sync_actions(ready=False, busy=False, real=True)
    for step in ("crop", "merge", "raw_filter"):
        _open_step(panel, step)
        assert panel.preview_step.isEnabled()
    _open_step(panel, "normalize")
    assert not panel.preview_step.isEnabled()
    assert "white-field exposure" in panel.status.text()
