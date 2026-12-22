"""Timing starts with measured progress in the current processing stage."""

from datetime import datetime
from types import SimpleNamespace

import pytest
from qtpy import QtCore, QtGui, QtWidgets

from neutron_imaging_gui import stage_progress


@pytest.fixture(scope="session")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def bar(monkeypatch, app):
    clock = SimpleNamespace(now=0)
    midnight = datetime(2026, 12, 20, 23, 59).timestamp()
    monkeypatch.setattr(stage_progress, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: midnight + clock.now,
    ))
    widget = stage_progress.StageProgressBar()
    yield widget, clock
    widget.close()
    app.processEvents()


def test_stage_only_and_local_midnight(bar):
    widget, clock = bar
    widget.report("Hashed source 12 of 18")
    assert widget.toolTip() == ""
    clock.now = 30
    widget.report("Denoising projection 1/101 · 20 Rayon threads")
    assert "Estimating" in widget.toolTip()
    clock.now = 40
    widget.report("Denoising projection 11/101 · 20 Rayon threads")
    assert "about 2 min" in widget.toolTip()
    assert "Dec 21, 12:01 AM" in widget.toolTip()
    clock.now = 80
    widget.report("Denoising projection 11/101 · 20 Rayon threads")
    assert "about 50 s" in widget.toolTip()
    widget.report("Attenuation conversion 1/101 · 8 workers")
    assert "Estimated completion" not in widget.toolTip()
    clock.now = 82
    widget.report("Attenuation conversion 3/101 · 8 workers")
    assert "Estimated completion" in widget.toolTip()
    widget.report("Attenuation conversion 101/101 · 8 workers")
    assert not widget.toolTip()


def test_stripe_blocks_and_job_switch(bar):
    widget, clock = bar
    widget.report("Ring correction 10/200 detector rows", source=1)
    clock.now = 10
    widget.report("Ring correction 20/200 detector rows", source=1)
    widget.report("Ring correction rows 21–40/200 · CUDA GPU", source=1)
    assert "about 3 min" in widget.toolTip()
    widget.report("Ring correction 50/200 detector rows", source=2)
    assert "Estimating" in widget.toolTip()
    clock.now = 20
    widget.report("Ring correction 60/200 detector rows", source=2)
    assert "Estimated completion" in widget.toolTip()
    widget.report("Slices 3:4 · LEAP RWLS iteration 2/4", note="Overall progress")
    assert widget.toolTip() == "Overall progress"


def test_reconstruction_uses_only_slice_phase_and_ignores_iteration_reset(bar):
    widget, clock = bar
    widget.report("Opening saved deskewed attenuation checkpoint…", fraction=.1)
    clock.now = 600
    widget.report("Slices 0:8 · LEAP RWLS iteration 9/10", fraction=.4)
    clock.now = 620
    widget.report("Slices 8:16 · LEAP RWLS iteration 1/10", fraction=.5)
    assert "about 2 min" in widget.toolTip()
    widget.report("Finalizing reconstructed volume", fraction=.99)
    assert not widget.toolTip()


def test_hover_refreshes_estimate(bar, app):
    widget, clock = bar
    widget.show()
    app.processEvents()
    widget.report("Denoising projection 1/101")
    clock.now = 10
    widget.report("Denoising projection 11/101")
    clock.now = 50
    point = widget.rect().center()
    try:
        app.sendEvent(widget, QtGui.QHelpEvent(
            QtCore.QEvent.ToolTip, point, widget.mapToGlobal(point)
        ))
        assert "about 50 s" in QtWidgets.QToolTip.text()
        assert "Estimated completion" in QtWidgets.QToolTip.text()
    finally:
        QtWidgets.QToolTip.hideText()


def test_bm4d_uses_completed_fraction_instead_of_current_block(bar):
    widget, clock = bar
    widget.report("BM4D preview · block 2 of 10", fraction=.1)
    clock.now = 60
    widget.report("BM4D preview · block 3 of 10", fraction=.2)
    assert "about 8 min" in widget.toolTip()
