"""Display-only intensity controls for side-by-side scientific comparisons."""

from __future__ import annotations

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from .workspace_widgets import COLORS


_OUTLIER_COLORS = [COLORS[name] for name in ("canvas", "amber", "blue", "violet")]
_OUTLIER_LOOKUP = np.array(
    [QtGui.QColor(color).getRgb()[:3] for color in _OUTLIER_COLORS], dtype=np.uint8,
)


def _statistics(array, difference=False):
    # Sample finite pixels across the field. Sample changed pixels separately
    # so sparse replacements survive the percentile calculation.
    samples = []
    minimum, maximum = np.inf, -np.inf
    for rows in np.array_split(array, max(1, (array.size + 131071) // 131072)):
        if not rows.size:
            continue
        valid = rows[np.isfinite(rows)]
        if valid.size:
            minimum = min(minimum, float(valid.min()))
            maximum = max(maximum, float(valid.max()))
        if difference:
            valid = np.abs(valid[valid != 0])
        step = max(1, (array.size + 199999) // 200000)
        if valid.size:
            samples.append(valid[::step])
    values = np.concatenate(samples) if samples else np.empty(0)
    if not np.isfinite(minimum):
        minimum, maximum = 0.0, 1.0
    return minimum, maximum, values


def increasing_levels(low, high):
    if high > low:
        return float(low), float(high)
    pad = max(abs(low) * 0.01, 1e-7)
    return float(low - pad), float(high + pad)


class DisplaySlider(QtWidgets.QSlider):
    """Horizontal slider with its exact value shown as a tooltip."""

    def __init__(self, name, steps, *, compact=False):
        super().__init__(QtCore.Qt.Horizontal)
        self.setRange(0, steps)
        self.setFixedHeight(18)
        self.setMaximumWidth(96)
        self.setMinimumWidth(34 if compact else 96)
        self.setAccessibleName(name)
        self.setPageStep(steps // 20)

    def show_value(self, text):
        self.setToolTip(text)
        if self.isSliderDown():
            QtWidgets.QToolTip.showText(self.mapToGlobal(QtCore.QPoint(0, -28)), text, self)


class LevelEditors(QtWidgets.QWidget):
    """Keep typed limits independent of the resolution of the slider handles."""

    edited = QtCore.Signal(float, float, float)

    def __init__(self, sliders):
        super().__init__()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.fields = {}
        self.labels = {}
        for key, title in (("low", "Min"), ("high", "Max"), ("gamma", "Gamma")):
            if self.fields:
                layout.addSpacing(8)
            caption = QtWidgets.QLabel(title)
            field = QtWidgets.QLineEdit()
            field.setFixedWidth(72)
            field.setAlignment(QtCore.Qt.AlignRight)
            field.setAccessibleName(f"Display {title}")
            field.editingFinished.connect(lambda k=key: self._commit(k))
            caption.setBuddy(field)
            self.fields[key] = field
            self.labels[key] = caption
            slider = sliders[key]
            slider.setMinimumWidth(34)
            slider.setMaximumWidth(16777215)
            layout.addWidget(caption)
            layout.addWidget(slider, 1)
            layout.addWidget(field)

    def sync(self, raw, limits, gamma):
        self.raw = raw
        self.values = dict(low=limits[0], high=limits[1], gamma=gamma)
        for key, value in self.values.items():
            field = self.fields[key]
            if key != "gamma":
                caption = "Min" if key == "low" else "Max"
                self.labels[key].setText(caption if raw else caption + " %")
            field.setToolTip("Gamma from 0.1 to 5" if key == "gamma" else
                             "Fixed image value" if raw else "Percentile from 0 to 100")
            field.setText(f"{value:.8g}")

    def move_limit(self, key, fraction, bounds):
        # Use only the handle being dragged. The other value can be more
        # precise than the slider grid, especially for nearly flat images.
        start, end = bounds
        value = start + fraction * (end - start)
        low = value if key == "low" else self.values["low"]
        high = value if key == "high" else self.values["high"]
        if low >= high:
            return False
        self.edited.emit(low, high, self.values["gamma"])
        return True

    def _commit(self, key):
        field = self.fields[key]
        values = self.values.copy()
        if field.text() == f"{values[key]:.8g}":
            return
        try:
            values[key] = float(field.text())
        except ValueError:
            values[key] = np.nan
        low, high, gamma = values["low"], values["high"], values["gamma"]
        if (np.isfinite(high - low) and low < high and 0.1 <= gamma <= 5
                and (self.raw or 0 <= low < high <= 100)):
            self.edited.emit(low, high, gamma)
        else:
            message = ("Gamma must be between 0.1 and 5." if key == "gamma" else
                       "Minimum must be below maximum." if self.raw else
                       "Use 0–100 with minimum below maximum.")
            if field.isVisible():
                point = field.mapToGlobal(field.rect().bottomLeft())
                QtWidgets.QToolTip.showText(point, message, field)
        field.setText(f"{self.values[key]:.8g}")


class ComparisonDisplay(QtWidgets.QWidget):
    """Compact linked display controls for before/after/difference canvases.

    Image row: colormap · Lo · Hi · γ · Raw · Reset. Lo/Hi are percentiles of
    each image by default, so one setting suits counts and transmission
    alike; **Raw** switches them to intensity units, linked across like-unit
    images. Difference row: diverging colormap · ± span (percentile of the
    absolute changes, or raw with **Raw**) · **Stretch** (asinh contrast for
    sparse changes). Hover or drag a slider to read its exact value. Nothing
    here alters scientific arrays.
    """

    _SLIDER_STEPS = 1000
    _DEFAULT_PERCENTILES = (1.0, 99.0)
    _DEFAULT_SPAN_PERCENTILE = 90.0
    _GAMMA_RANGE = (0.1, 5.0)

    def __init__(self, *, image_controls=True, editable=False):
        super().__init__()
        self.image_controls = image_controls
        self.canvases = ()
        self.ranges = None
        self._samples = []
        self.diff_values = np.empty(0)
        self.diff_full = 1.0
        self.comparable = True
        self.outlier_view = False
        self._outlier_map = None
        self.units = ""
        self.percentiles = list(self._DEFAULT_PERCENTILES)
        self.raw_levels = None
        self.gamma = 1.0
        self.span_percentile = self._DEFAULT_SPAN_PERCENTILE
        self.raw_span = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        def line(title):
            widget = QtWidgets.QWidget()
            box = QtWidgets.QHBoxLayout(widget)
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(4)
            caption = QtWidgets.QLabel(title)
            caption.setFixedWidth(max(62, caption.fontMetrics().horizontalAdvance("Difference") + 4))
            box.addWidget(caption)
            layout.addWidget(widget)
            return widget, box

        def colormap(box, title, maps):
            combo = QtWidgets.QComboBox()
            combo.addItems(maps)
            combo.setAccessibleName(title + " colormap")
            combo.setFixedWidth(104)
            combo.currentIndexChanged.connect(self._apply)
            box.addWidget(combo)
            return combo

        def slider(box, caption, key):
            inline = not editable or key == "span"
            if inline:
                label = QtWidgets.QLabel(caption)
                label.setProperty("muted", True)
                box.addWidget(label)
            control = DisplaySlider(f"Display {key}", self._SLIDER_STEPS)
            control.valueChanged.connect(lambda _v, k=key: self._slider_moved(k))
            if inline:
                box.addWidget(control)
            return control

        image_row, images = line("Images")
        image_row.setVisible(image_controls)
        self.cmap = colormap(images, "Images", ["gray", "viridis", "magma", "cividis"])
        self.sliders = {key: slider(images, caption, key)
                        for key, caption in (("low", "Lo"), ("high", "Hi"), ("gamma", "γ"))}
        self.editors = LevelEditors(self.sliders) if editable else None
        if self.editors:
            self.editors.edited.connect(self._set_values)
            layout.addWidget(self.editors)
        self.raw_toggle = QtWidgets.QCheckBox("Fixed values" if editable else "Raw")
        self.raw_toggle.setToolTip(
            "Slide in image intensity units instead of percentiles. Percentiles adapt to each "
            "image; raw values are linked across like-unit images."
        )
        self.raw_toggle.toggled.connect(self._raw_toggled)
        images.addWidget(self.raw_toggle)
        self.reset_button = QtWidgets.QToolButton()
        self.reset_button.setText("Reset")
        self.reset_button.setToolTip("Restore 1–99 percentile levels, gamma 1, default difference span, and fit view")
        self.reset_button.clicked.connect(self.reset)
        images.addWidget(self.reset_button)
        self.signed_change = QtWidgets.QCheckBox("Signed difference")
        self.signed_change.setToolTip(
            "Show output minus input at sampled pixels. Clear to see all replacements, "
            "including those between sampled pixels."
        )
        self.signed_change.hide()
        self.signed_change.toggled.connect(self._show_difference)
        images.addWidget(self.signed_change)
        images.addStretch()

        self.diff_row, diff = line("Difference")
        self.diff_cmap = colormap(diff, "Difference", ["coolwarm", "seismic", "bwr", "gray"])
        self.sliders["span"] = slider(diff, "±", "span")
        self.stretch = QtWidgets.QCheckBox("Stretch")
        self.stretch.setChecked(True)
        self.stretch.setToolTip(
            "Symmetric asinh contrast: small and sparse changes stay visible next to large ones. "
            "Clear for a linear scale."
        )
        self.stretch.toggled.connect(self._apply)
        diff.addWidget(self.stretch)
        diff.addStretch()
        self.outlier_legend, legend = line("Outliers")

        def swatch(color, name):
            entry = QtWidgets.QLabel(f'<span style="color: {color}">■</span> {name}')
            legend.addWidget(entry)
            return entry

        swatch(_OUTLIER_COLORS[1], "Bright")
        swatch(_OUTLIER_COLORS[2], "Dark")
        self.mixed_outliers = swatch(_OUTLIER_COLORS[3], "Both in block")
        self.mixed_outliers.setToolTip("This display block contains bright and dark replacements.")
        legend.addStretch()
        self.outlier_legend.hide()
        self._sync_sliders()

    # -- slider mapping -----------------------------------------------------------
    def _fraction(self, key):
        return self.sliders[key].value() / self._SLIDER_STEPS

    def _set_fraction(self, key, fraction):
        control = self.sliders[key]
        with QtCore.QSignalBlocker(control):
            control.setValue(int(round(min(1.0, max(0.0, fraction)) * self._SLIDER_STEPS)))

    def _raw_bounds(self):
        if not self.ranges:
            return 0.0, 1.0
        low, high = min(r[1][0] for r in self.ranges), max(r[1][1] for r in self.ranges)
        if self.editors and self.raw_levels and self.raw_toggle.isChecked():
            low, high = min(low, self.raw_levels[0]), max(high, self.raw_levels[1])
        return low, high

    def _gamma_to_fraction(self, gamma):
        low, high = np.log(self._GAMMA_RANGE)
        return float((np.log(gamma) - low) / (high - low))

    def _fraction_to_gamma(self, fraction):
        low, high = np.log(self._GAMMA_RANGE)
        return float(np.exp(low + fraction * (high - low)))

    def _percentile_levels(self, group):
        sample = self._samples[group] if group < len(self._samples) else np.empty(0)
        if not sample.size:
            return self.ranges[group][1] if self.ranges else (0.0, 1.0)
        return increasing_levels(*np.percentile(sample, self.percentiles))

    def _span_limit(self):
        if self.raw_toggle.isChecked() and self.raw_span is not None:
            return self.raw_span
        if not self.diff_values.size:
            return self.diff_full
        return float(np.percentile(self.diff_values, self.span_percentile)) or self.diff_full

    def _sync_sliders(self):
        """Move handles to the current state and refresh their value tooltips."""
        raw = self.raw_toggle.isChecked()
        lo, hi = self._raw_bounds()
        span = (hi - lo) or 1.0
        for index, key in enumerate(("low", "high")):
            if raw and self.raw_levels is not None:
                value = self.raw_levels[index]
                self._set_fraction(key, (value - lo) / span)
                text = f"{value:.5g} {self.units}".strip()
            else:
                self._set_fraction(key, self.percentiles[index] / 100)
                text = f"{self.percentiles[index]:.1f} percentile"
            self.sliders[key].show_value(("Low" if key == "low" else "High") + ": " + text)
        self._set_fraction("gamma", self._gamma_to_fraction(self.gamma))
        self.sliders["gamma"].show_value(f"Gamma: {self.gamma:.2f}")
        if raw and self.raw_span is not None:
            self._set_fraction("span", self.raw_span / (self.diff_full or 1.0))
        else:
            self._set_fraction("span", self.span_percentile / 100)
        self.sliders["span"].show_value(
            f"Difference ± {self._span_limit():.4g} {self.units}".strip()
            + ("" if raw else f" ({self.span_percentile:.1f} percentile of |change|)")
        )

        if self.editors:
            values = self.raw_levels if raw and self.raw_levels else self.percentiles
            self.editors.sync(raw, values, self.gamma)

    def _set_values(self, low, high, gamma):
        if self.raw_toggle.isChecked():
            self.raw_levels = (low, high)
        else:
            self.percentiles = [low, high]
        self.gamma = gamma
        self._sync_sliders()
        self._apply()

    def _slider_moved(self, key):
        raw = self.raw_toggle.isChecked()
        if key == "gamma":
            self.gamma = self._fraction_to_gamma(self._fraction("gamma"))
        elif key == "span":
            fraction = max(1 / self._SLIDER_STEPS, self._fraction("span"))
            if raw:
                self.raw_span = fraction * (self.diff_full or 1.0)
            else:
                self.span_percentile = 100 * fraction
        elif self.editors:
            bounds = self._raw_bounds() if raw else (0, 100)
            if not self.editors.move_limit(key, self._fraction(key), bounds):
                self._sync_sliders()
            return
        else:
            low, high = self.sliders["low"].value(), self.sliders["high"].value()
            if low >= high:  # Keep the handles ordered by pushing the other one.
                if key == "low":
                    low = max(0, high - 1)
                    high = low + 1
                else:
                    high = min(self._SLIDER_STEPS, low + 1)
                    low = high - 1
            fractions = (low / self._SLIDER_STEPS, high / self._SLIDER_STEPS)
            if raw:
                lo, hi = self._raw_bounds()
                self.raw_levels = tuple(lo + f * (hi - lo) for f in fractions)
            else:
                self.percentiles = [100 * f for f in fractions]
        self._sync_sliders()
        self._apply()

    def _raw_toggled(self, checked):
        if checked:
            if self.raw_levels is None:
                self.raw_levels = self._percentile_levels(0)
            if self.raw_span is None:
                self.raw_span = self._span_limit()
        self._sync_sliders()
        self._apply()

    def reset(self):
        """Return to default percentile levels, linear gamma and fitted views."""
        self.percentiles = list(self._DEFAULT_PERCENTILES)
        self.gamma = 1.0
        self.span_percentile = self._DEFAULT_SPAN_PERCENTILE
        self.raw_levels = self.raw_span = None
        for toggle, value in ((self.raw_toggle, False), (self.stretch, True)):
            with QtCore.QSignalBlocker(toggle):
                toggle.setChecked(value)
        for canvas in self.canvases:
            if canvas.image is not None:
                canvas.fit()
        self._sync_sliders()
        self._apply()

    # -- images ---------------------------------------------------------------------
    def set_input(self, canvases, image, title, units):
        """Show one input with the same level and colormap controls as a comparison."""
        self.clear()
        self.canvases = tuple(canvases)
        self.comparable = self.shared_scale = False
        self.units = units
        low, high, sample = _statistics(image)
        robust = np.percentile(sample, [1, 99]) if sample.size else (low, high)
        self.ranges = [(increasing_levels(*robust), increasing_levels(low, high))]
        self._samples = [sample]
        self.canvases[0].set_image(image, title=title, levels=self.ranges[0][0])
        for canvas in self.canvases[1:]:
            canvas.set_image(None)
            canvas.hide()
        self._sync_sliders()
        self._apply()

    def set_images(self, canvases, left, right, diff, *, titles, comparable=True, units="",
                   outlier_map=None, shared_scale=False, outlier_stride=1):
        self.canvases = tuple(canvases)
        self.comparable = comparable
        self.shared_scale = shared_scale
        self.units = units
        self._outlier_map = outlier_map
        self._outlier_stride = outlier_stride
        self._difference_title = titles[2]
        self.signed_change.setVisible(comparable and outlier_map is not None)
        if outlier_map is not None:
            self.mixed_outliers.setVisible(bool(np.any(outlier_map == 3)))
        stats = [_statistics(array) for array in (left, right)]
        groups = [stats, stats] if comparable or shared_scale else [[s] for s in stats]
        self.ranges, self._samples = [], []
        for group in groups:
            low = min(s[0] for s in group)
            high = max(s[1] for s in group)
            sample = np.concatenate([s[2] for s in group])
            robust = np.percentile(sample, [1, 99]) if sample.size else (low, high)
            self.ranges.append((increasing_levels(*robust), increasing_levels(low, high)))
            self._samples.append(sample)
        if self.raw_levels is not None:
            lo, hi = self._raw_bounds()
            # Raw limits outside the new images' range fall back to percentiles.
            if not (lo <= self.raw_levels[0] < self.raw_levels[1] <= hi):
                self.raw_levels = self._percentile_levels(0)
        for i, (canvas, array, title) in enumerate(zip(self.canvases, (left, right), titles)):
            canvas.set_image(array, title=title, levels=self.ranges[i][0])
        self._show_difference(diff=diff)

    def _show_difference(self, *_args, diff=None):
        if _args and self._outlier_map is None:
            return
        self.outlier_view = self._outlier_map is not None and not self.signed_change.isChecked()
        self.outlier_legend.setVisible(self.outlier_view)
        self.diff_values, self.diff_full = np.empty(0), 1.0
        if self.comparable and not self.outlier_view:
            if self._outlier_map is not None:
                left, right, _ = self.canvases
                with np.errstate(invalid="ignore", over="ignore"):
                    diff = np.subtract(right.image, left.image, dtype=np.float64)
            low, high, values = _statistics(diff, difference=True)
            self.diff_values = values
            self.diff_full = max(abs(low), abs(high)) or 1.0
            if self.raw_span is not None and not 0 < self.raw_span <= self.diff_full:
                self.raw_span = self._span_limit()
        delta = self.canvases[2]
        stride = self._outlier_stride
        if self.outlier_view:
            title = (f"Replacement blocks · {stride} × {stride} · click to inspect"
                     if stride > 1 else "Replaced pixels")
            delta.set_image(self._outlier_map, title=title, levels=(0, 3),
                            lookup_table=_OUTLIER_LOOKUP)
        else:
            title = f"{self._difference_title} · sampled" if stride > 1 else self._difference_title
            delta.set_image(diff if self.comparable else None, title=title, levels=(-1, 1))
        delta.setVisible(self.comparable)
        self._sync_sliders()
        self._apply()

    def _apply(self, *_):
        self.diff_row.setVisible(self.comparable and not self.outlier_view)
        if self.ranges is None:
            return
        if self.raw_toggle.isChecked() and self.raw_levels is not None:
            # Raw limits are in one unit; incomparable images keep their own.
            ranges = ([self.raw_levels] * len(self.ranges) if len(self.ranges) == 1 or self.comparable or self.shared_scale
                      else [self.raw_levels, self._percentile_levels(1)])
        else:
            ranges = [self._percentile_levels(i) for i in range(len(self.ranges))]
        if self.image_controls:
            for canvas, limits in zip(self.canvases, ranges):
                canvas.set_display(colormap=self.cmap.currentText(), levels=limits, gamma=self.gamma)
        if (self.comparable and not self.outlier_view and len(self.canvases) > 2
                and self.canvases[2].image is not None):
            limit = self._span_limit()
            self.canvases[2].set_display(colormap=self.diff_cmap.currentText(),
                                         levels=(-limit, limit),
                                         signed_asinh=self.stretch.isChecked())

    def clear(self):
        for canvas in self.canvases:
            canvas.set_image(None)
        self.ranges = None
        self._samples = []
        self.diff_values = np.empty(0)
        self.outlier_view = False
        self._outlier_map = None
        self.signed_change.hide()
        self.outlier_legend.hide()
