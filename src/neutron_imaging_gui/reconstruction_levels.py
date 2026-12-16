"""One display mapping for every reconstruction compared in a view."""

from __future__ import annotations

from math import ceil, isfinite, sqrt

import numpy as np
from qtpy import QtCore, QtWidgets

from .comparison_display import DisplaySlider, LevelEditors, increasing_levels


_COLORMAPS = ("gray", "viridis", "magma", "cividis", "coolwarm")
_PERCENTILES = (1.0, 99.0)
_GAMMA_RANGE = (0.1, 5.0)
_LOG_GAMMA = np.log(_GAMMA_RANGE)
_SLIDER_STEPS = 1000


class ReconstructionLevels(QtCore.QObject):
    """Map slices with pooled percentiles or a fixed range in array units."""

    changed = QtCore.Signal()
    settingsChanged = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self._sample = np.empty(0)
        self._raw_limits = None
        self.raw_bounds = (0.0, 1.0)
        self.raw = False
        self.percentiles = _PERCENTILES
        self.colormap = "gray"
        self.gamma = 1.0

    @staticmethod
    def _validated_limits(values):
        try:
            low, high = map(float, values)
        except (TypeError, ValueError, OverflowError):
            return None
        if isfinite(low) and isfinite(high) and low < high:
            return low, high
        return None

    @property
    def limits(self):
        if self.raw and self._raw_limits is not None:
            return self._raw_limits
        if not self._sample.size:
            return 0.0, 1.0
        # Interpolate the sorted sample without sorting again during slider drags.
        positions = np.asarray(self.percentiles) * ((self._sample.size - 1) / 100)
        lower = positions.astype(np.intp)
        upper = np.minimum(lower + 1, self._sample.size - 1)
        values = self._sample[lower].astype(np.float64)
        return increasing_levels(*(values + (self._sample[upper] - values) * (positions - lower)))

    def _extend_raw_bounds(self, limits):
        low, high = self.raw_bounds
        self.raw_bounds = min(low, limits[0]), max(high, limits[1])

    def set_images(self, images):
        """Compute one reference distribution from the currently displayed slices."""
        samples = []
        for image in images:
            if image is not None:
                step = max(1, ceil(sqrt(image.size / 65_536)))
                sample = image[::step, ::step]
                samples.append(sample[np.isfinite(sample)])
        self._sample = np.sort(np.concatenate(samples)) if samples else np.empty(0)
        self.raw_bounds = (increasing_levels(self._sample[0], self._sample[-1])
                           if self._sample.size else (0.0, 1.0))
        self._extend_raw_bounds(self.limits)
        self.changed.emit()

    def _settings_changed(self):
        self.changed.emit()
        self.settingsChanged.emit()

    def set_raw(self, enabled):
        if enabled != self.raw:
            if enabled and self._raw_limits is None:
                self._raw_limits = self.limits
            if enabled:
                self._extend_raw_bounds(self._raw_limits)
            self.raw = enabled
            self._settings_changed()

    def set_limits(self, low, high):
        limits = self._validated_limits((low, high))
        if limits is not None and (not self.raw or limits != self._raw_limits):
            self._raw_limits = limits
            self._extend_raw_bounds(limits)
            self.raw = True
            self._settings_changed()

    def set_percentiles(self, low, high):
        percentiles = self._validated_limits((low, high))
        if percentiles and 0 <= percentiles[0] < percentiles[1] <= 100 and percentiles != self.percentiles:
            self.percentiles = percentiles
            self._settings_changed()

    def set_colormap(self, name):
        if name in _COLORMAPS and name != self.colormap:
            self.colormap = name
            self._settings_changed()

    @staticmethod
    def _validated_gamma(value):
        try:
            gamma = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return gamma if _GAMMA_RANGE[0] <= gamma <= _GAMMA_RANGE[1] else None

    def set_gamma(self, value):
        gamma = self._validated_gamma(value)
        if gamma is not None and gamma != self.gamma:
            self.gamma = gamma
            self._settings_changed()

    def reset(self):
        self.raw = False
        self._raw_limits = None
        self.percentiles = _PERCENTILES
        self.gamma = 1.0
        self._settings_changed()

    def apply(self, canvas):
        canvas.set_display(colormap=self.colormap, gamma=self.gamma, levels=self.limits)

    def snapshot(self):
        return {"limits": self._raw_limits, "raw": self.raw, "percentiles": self.percentiles,
                "colormap": self.colormap, "gamma": self.gamma}

    def restore(self, state):
        state = state if isinstance(state, dict) else {}
        self._raw_limits = self._validated_limits(state.get("limits"))
        # Workspaces before percentile controls stored an absolute range.
        self.raw = self._raw_limits is not None and state.get("raw", True) is True
        percentiles = self._validated_limits(state.get("percentiles"))
        self.percentiles = (percentiles if percentiles and 0 <= percentiles[0] < percentiles[1] <= 100
                            else _PERCENTILES)
        colormap = state.get("colormap")
        self.colormap = colormap if colormap in _COLORMAPS else "gray"
        self.gamma = self._validated_gamma(state.get("gamma")) or 1.0
        self._sample = np.empty(0)
        self.raw_bounds = self.limits
        self.changed.emit()


class ReconstructionLevelControls(QtWidgets.QWidget):
    """The comparison image sliders bound to one shared display state."""

    def __init__(self, display, reset_view, *, editable=False):
        super().__init__()
        self.display = display
        self.toolbar = QtWidgets.QWidget() if editable else None
        layout = QtWidgets.QHBoxLayout(self.toolbar if editable else self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.colormap = QtWidgets.QComboBox()
        self.colormap.addItems(_COLORMAPS)
        self.colormap.setAccessibleName("Reconstruction colormap")
        self.colormap.currentTextChanged.connect(display.set_colormap)
        layout.addWidget(self.colormap)

        self.sliders = {}
        for key, title in (("low", "Lo"), ("high", "Hi"), ("gamma", "γ")):
            slider = DisplaySlider(f"Display {key}", _SLIDER_STEPS, compact=True)
            slider.valueChanged.connect(lambda _value, name=key: self._slider_moved(name))
            self.sliders[key] = slider
            if not editable:
                label = QtWidgets.QLabel(title)
                label.setProperty("muted", True)
                label.setBuddy(slider)
                layout.addWidget(label)
                layout.addWidget(slider, 1)
        self.editors = LevelEditors(self.sliders) if editable else None
        if editable:
            self.editors.edited.connect(self._set_values)
            row = QtWidgets.QHBoxLayout(self)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(self.editors)
        self.raw_toggle = QtWidgets.QCheckBox("Fixed values" if editable else "Raw")
        self.raw_toggle.setToolTip(
            "Use a fixed range in reconstructed intensity units. "
            "Percentile mode uses one range estimated from all displayed slices."
        )
        self.raw_toggle.toggled.connect(display.set_raw)
        layout.addWidget(self.raw_toggle)
        self.reset_button = QtWidgets.QToolButton()
        self.reset_button.setText("Reset")
        self.reset_button.setToolTip("Restore 1–99 percentile levels and gamma 1, then fit the linked view.")
        self.reset_button.clicked.connect(display.reset)
        self.reset_button.clicked.connect(reset_view)
        layout.addWidget(self.reset_button)
        if not editable:
            layout.addStretch()
        display.changed.connect(self._sync)
        self._sync()

    def _set_values(self, low, high, gamma):
        if self.display.raw:
            self.display.set_limits(low, high)
        else:
            self.display.set_percentiles(low, high)
        self.display.set_gamma(gamma)

    def _slider_moved(self, key):
        sliders, display = self.sliders, self.display
        if key == "gamma":
            low, high = _LOG_GAMMA
            display.set_gamma(np.exp(low + (high - low) * sliders[key].value() / _SLIDER_STEPS))
            return
        if self.editors:
            bounds = display.raw_bounds if display.raw else (0, 100)
            if not self.editors.move_limit(key, sliders[key].value() / _SLIDER_STEPS, bounds):
                self._sync()
            return
        low, high = sliders["low"].value(), sliders["high"].value()
        if low >= high:
            low = max(0, high - 1) if key == "low" else min(low, _SLIDER_STEPS - 1)
            high = low + 1
        start, end = display.raw_bounds if display.raw else (0.0, 100.0)
        values = [start + (end - start) * value / _SLIDER_STEPS for value in (low, high)]
        if display.raw:
            display.set_limits(*values)
        else:
            display.set_percentiles(*values)

    def _sync(self):
        display = self.display
        with QtCore.QSignalBlocker(self.colormap), QtCore.QSignalBlocker(self.raw_toggle):
            self.colormap.setCurrentText(display.colormap)
            self.raw_toggle.setChecked(display.raw)
        limits = display.limits
        start, end = display.raw_bounds if display.raw else (0.0, 100.0)
        values = limits if display.raw else display.percentiles
        if self.editors:
            self.editors.sync(display.raw, values, display.gamma)
        for key, label, value, level in zip(("low", "high"), ("Low", "High"), values, limits):
            slider = self.sliders[key]
            fraction = (value - start) / (end - start)
            with QtCore.QSignalBlocker(slider):
                slider.setValue(round(fraction * _SLIDER_STEPS))
            text = f"{value:.5g}" if display.raw else f"{value:.1f} percentile ({level:.5g})"
            slider.show_value(f"{label}: {text}")
        gamma = self.sliders["gamma"]
        minimum, maximum = _LOG_GAMMA
        with QtCore.QSignalBlocker(gamma):
            gamma.setValue(round((np.log(display.gamma) - minimum) / (maximum - minimum) * _SLIDER_STEPS))
        gamma.show_value(f"Gamma: {display.gamma:.2f}")
