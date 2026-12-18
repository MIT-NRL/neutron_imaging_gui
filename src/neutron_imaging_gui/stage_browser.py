"""Browse a committed preparation checkpoint before continuing to the next step.

Projections are read lazily, one plane at a time, from the lossless Zarr stage,
so a 961 × 4472 × 3552 stack is browsed with a single plane in memory. Display
uses the shared compact level/gamma controls and never changes saved arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from qtpy import QtCore, QtWidgets

from .comparison_display import ComparisonDisplay
from .workspace_widgets import ImageCanvas, plot_widget

STAGE_TITLES = {
    "references": "Merged references",
    "references_filtered": "Filtered references",
    "references_aligned": "Aligned references",
    "raw_filtered": "Filtered raw projections",
    "flat_corrected": "Flat/dark-corrected transmission",
    "normalized": "Normalized transmission",
    "filtered": "Outlier-filtered transmission",
    "striped": "Stripe-corrected transmission",
    "preprocessed": "Final prepared transmission",
    "attenuation-prepared": "Prepared attenuation",
}
_DISPLAY_PIXELS = 1536


def stage_title(name):
    return STAGE_TITLES.get(name, "Geometry-specific attenuation" if name.startswith("attenuation-") else name)


def _display_step(shape):
    return max(1, (max(shape) + _DISPLAY_PIXELS - 1) // _DISPLAY_PIXELS)


def open_stage(run_dir, name):
    from neutron_imaging_tools.workflow import StageStore

    return StageStore(Path(run_dir) / "checkpoints").open_stage(name)


class SavedStageBrowser(QtWidgets.QWidget):
    """Slider-driven projection / sinogram viewer for one saved stage."""

    def __init__(self):
        super().__init__()
        self.group = None
        self.stage = None
        self.run_dir = None
        self._angles = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self.title = QtWidgets.QLabel("No saved stage")
        self.title.setProperty("heading", True)
        header.addWidget(self.title, 1)
        self.view = QtWidgets.QComboBox()
        self.view.addItems(["Projection", "Sinogram"])
        self.view.setAccessibleName("Saved stage view")
        self.view.setFixedWidth(110)
        header.addWidget(self.view)
        self.array_choice = QtWidgets.QComboBox()
        self.array_choice.setAccessibleName("Saved reference")
        self.array_choice.setFixedWidth(90)
        header.addWidget(self.array_choice)
        layout.addLayout(header)
        self.display = ComparisonDisplay(editable=True)
        self.display.diff_row.hide()
        layout.addWidget(self.display)
        self.canvas = ImageCanvas("Saved")
        self._spares = (ImageCanvas(), ImageCanvas())  # ComparisonDisplay expects 3.
        for spare in self._spares:
            spare.hide()
        from .analysis_panel import AnalysisPanel
        self.analysis = AnalysisPanel([self.canvas])
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.analysis)
        scrub = QtWidgets.QHBoxLayout()
        scrub.setContentsMargins(0, 0, 0, 0)
        self.index_label = QtWidgets.QLabel("Projection")
        self.index_label.setFixedWidth(70)
        scrub.addWidget(self.index_label)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setAccessibleName("Saved stage index")
        scrub.addWidget(self.slider, 1)
        self.index = QtWidgets.QSpinBox()
        self.index.setFixedWidth(80)
        self.index.setAccessibleName("Saved stage index value")
        scrub.addWidget(self.index)
        self.play = QtWidgets.QToolButton()
        self.play.setText("▶")
        self.play.setCheckable(True)
        self.play.setToolTip("Step through every projection to spot bad frames")
        scrub.addWidget(self.play)
        layout.addLayout(scrub)
        self.trace = plot_widget("Per-projection median", "Projection index", "Median")
        self.trace.setMaximumHeight(120)
        layout.addWidget(self.trace)
        self.info = QtWidgets.QLabel("")
        self.info.setProperty("muted", True)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._advance)
        self.play.toggled.connect(lambda on: self._timer.start() if on else self._timer.stop())
        self.slider.valueChanged.connect(self.index.setValue)
        self.index.valueChanged.connect(self.slider.setValue)
        self.index.valueChanged.connect(self._show)
        self.view.currentIndexChanged.connect(self._mode_changed)
        self.array_choice.currentIndexChanged.connect(self._mode_changed)
        self._marker = None

    def set_stage(self, run_dir, name):
        """Open ``name`` in ``run_dir``; returns False if it is not saved."""
        self.play.setChecked(False)
        try:
            group = open_stage(run_dir, name)
        except (OSError, ValueError, KeyError):
            self.clear()
            return False
        return self.open_group(group, name, run_dir)

    def open_group(self, group, name, run_dir):
        self.play.setChecked(False)
        arrays = [key for key in ("projections", "white", "dark") if key in group]
        if "dark" in arrays and getattr(group, "attrs", {}).get("metadata", {}).get("dark_correction_applied") is False:
            arrays.remove("dark")
        if not arrays:
            self.clear()
            return False
        self.group, self.stage, self.run_dir = group, name, str(run_dir)
        with QtCore.QSignalBlocker(self.array_choice):
            self.array_choice.clear()
            self.array_choice.addItems(arrays)
        self.array_choice.setVisible(len(arrays) > 1)
        stack = "projections" in group
        self.view.setVisible(stack)
        self._angles = np.asarray(group["angles_deg"]) if "angles_deg" in group else None
        self.title.setText(stage_title(name))
        self._trace_medians()
        self._mode_changed()
        return True

    def title_text(self):
        return stage_title(self.stage) if self.stage else ""

    def clear(self):
        self.play.setChecked(False)
        self.group = self.stage = None
        self.analysis.set_pair()
        self.canvas.set_image(None)
        self.trace.clear()
        self.title.setText("No saved stage")
        self.info.setText("")

    def _array(self):
        return self.group[self.array_choice.currentText() or "projections"]

    def _mode_changed(self, *_):
        if self.group is None:
            return
        data = self._array()
        stack = data.ndim == 3
        sinogram = stack and self.view.currentText() == "Sinogram"
        count = (data.shape[1] if sinogram else data.shape[0]) if stack else 1
        self.index_label.setText("Detector row" if sinogram else "Projection")
        for widget in (self.slider, self.index, self.play, self.index_label):
            widget.setVisible(stack)
        self.trace.setVisible(stack and not sinogram)
        with QtCore.QSignalBlocker(self.slider), QtCore.QSignalBlocker(self.index):
            self.slider.setRange(0, max(0, count - 1))
            self.index.setRange(0, max(0, count - 1))
            if sinogram:
                self.index.setValue(count // 2)
                self.slider.setValue(count // 2)
        self._show(self.index.value(), reset=True)

    def _plane(self, value):
        data = self._array()
        if data.ndim == 2:
            step = _display_step(data.shape)
            return np.asarray(data[::step, ::step], np.float32), step
        if self.view.currentText() == "Sinogram":
            step = max(1, (data.shape[2] + _DISPLAY_PIXELS - 1) // _DISPLAY_PIXELS)
            return np.asarray(data[:, value, ::step], np.float32), step
        step = _display_step(data.shape[1:])
        return np.asarray(data[value, ::step, ::step], np.float32), step

    def _show(self, value, reset=False):
        if self.group is None:
            return
        plane, step = self._plane(int(value))
        self.canvas.pixel_stride = (1 if self.view.currentText() == "Sinogram" else step, step)
        self.canvas.view_box.setAspectLocked(self.view.currentText() != "Sinogram")
        first = self.canvas.image is None or reset
        self.display.set_images((self.canvas, *self._spares), plane, plane, None,
                                titles=(self._caption(int(value)), "", ""), comparable=False)
        from .analysis_panel import StagePlane
        sino = self.view.currentText() == "Sinogram"
        source = StagePlane(self._array(), int(value), sino)
        self.analysis.set_pair((source,), stride=self.canvas.pixel_stride,
                               context=self._caption(int(value)), space=f"{self.run_dir}:{self.view.currentText()}")
        if first:
            self.canvas.fit()
        finite = plane[np.isfinite(plane)]
        stats = (f"min {finite.min():.4g} · median {np.median(finite):.4g} · max {finite.max():.4g}"
                 if finite.size else "no finite pixels")
        nonfinite = plane.size - finite.size
        self.info.setText(
            stats + (f" · {nonfinite:,} nonfinite" if nonfinite else "")
            + (f" · display every {step} px" if step > 1 else "")
            + f" · {self.run_dir}"
        )
        if self._marker is not None:
            self._marker.setPos(int(value))

    def _caption(self, value):
        data = self._array()
        if data.ndim == 2:
            return f"{self.array_choice.currentText().title()} reference"
        if self.view.currentText() == "Sinogram":
            offset = self.group.get("row_offset",0) if isinstance(self.group, dict) else 0
            return f"Sinogram · detector row {value+offset} · all {data.shape[0]} projections"
        angle = f" · {self._angles[value]:.3f}°" if self._angles is not None and value < len(self._angles) else ""
        if isinstance(self.group,dict) and "indices" in self.group:
            return f"Loaded projection {self.group['indices'][value]}{angle}"
        return f"Projection {value + 1} of {data.shape[0]}{angle}"

    def _trace_medians(self):
        """Per-projection median of one chunk band, computed off the GUI thread.

        Rows come from the middle checkpoint chunk band, so each projection
        decodes exactly one compressed chunk. A frame far from its neighbours
        (bad exposure, beam dropout, wrong dose) stands out in this trace.
        """
        from concurrent.futures import ThreadPoolExecutor

        self.trace.clear()
        self._marker = None
        if "projections" not in self.group:
            return
        data = self.group["projections"]
        count, height, width = data.shape
        band = data.chunks[1] if hasattr(data, "chunks") else min(64, height)
        start = (height // 2) // band * band
        stop = min(height, start + band)
        step = max(1, width // 512)
        self.trace.setTitle("Per-projection median · computing…")
        group = self.group
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(
            lambda: np.nanmedian(np.asarray(data[:, start:stop:4, ::step]).reshape(count, -1), axis=1)
        )
        pool.shutdown(wait=False)

        def collect():
            if not future.done():
                return
            timer.stop()
            if self.group is not group:
                return
            try:
                medians = future.result()
            except Exception as exc:  # Display aid only.
                self.trace.setTitle(f"Per-projection median unavailable: {exc}")
                return
            self.trace.plot(np.arange(count), medians, pen="#57c9bc", symbol="o", symbolSize=3)
            self._marker = self.trace.addLine(x=self.index.value(), pen="#dddddd")
            center = np.nanmedian(medians)
            spread = np.nanmedian(np.abs(medians - center)) * 1.4826
            odd = np.flatnonzero(np.abs(medians - center) > 6 * spread) if spread > 0 else []
            self.trace.setTitle(
                f"Per-projection median, rows {start}:{stop} · "
                + (f"{len(odd)} unusual frames: " + ", ".join(map(str, odd[:8]))
                   + ("…" if len(odd) > 8 else "") if len(odd) else "no unusual frames")
            )

        timer = QtCore.QTimer(self)
        timer.setInterval(100)
        timer.timeout.connect(collect)
        timer.start()
        self._trace_timer = timer

    def _advance(self):
        if self.index.value() >= self.index.maximum():
            self.play.setChecked(False)
        else:
            self.index.setValue(self.index.value() + 1)
