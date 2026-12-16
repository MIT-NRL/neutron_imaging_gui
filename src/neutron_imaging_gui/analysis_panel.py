"""Read-only analysis of native planes, independent of correction settings."""
import csv
import threading
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from .image_analysis import exposure_series, region_metrics, roi_profile


class StagePlane:
    """Slice a saved projection or sinogram without decoding the stack."""
    def __init__(self, data, index, sino):
        self.data, self.index, self.sino = data, index, sino
        self.shape = data.shape if data.ndim == 2 else (data.shape[0 if sino else 1],data.shape[2])

    def __getitem__(self, selection):
        y, x = selection
        if self.data.ndim == 2:
            return self.data[y,x]
        if self.sino:
            return self.data[y,self.index,x]
        return self.data[self.index,y,x]


class _Signals(QtCore.QObject):
    ready = QtCore.Signal(int, object)


class _Measurement(QtCore.QRunnable):
    def __init__(self, generation, operation, signals):
        super().__init__()
        self.args = generation, operation, signals

    def run(self):
        generation, operation, signals = self.args
        try:
            result = operation()
        except Exception as exc:
            result = str(exc)
        signals.ready.emit(generation, result)


def measure(pair, regions, axis, statistic, ratios=True):
    rows, traces = [], []
    for label, plane in zip(("Input", "Output"), pair):
        if plane is None:
            continue
        def read(bounds):
            x, y, w, h = bounds
            return np.asarray(plane[y:y+h, x:x+w])
        a, b = map(read, regions)
        metrics = region_metrics(a, b, ratios=ratios)
        rows.append(dict(plane=label, reference_valid=int(np.isfinite(b).sum()), **metrics))
        if axis == "Histogram":
            counts, edges = np.histogram(a[np.isfinite(a)].astype(float, copy=False), bins=64)
            traces.append(((edges[:-1]+edges[1:])/2, counts))
        else:
            values = roi_profile(a, axis, statistic)
            traces.append((regions[0][axis == "Y"]+np.arange(len(values)), values))
    return rows, traces


def exposure_study(files, regions, seconds, cancel, method="mean", params=None, overhead=0, views=1):
    import tifffile
    pairs = []
    for path in files:
        if cancel.is_set():
            return [], []
        image = tifffile.imread(path)
        pairs.append([image[y:y+h, x:x+w].astype(float) for x,y,w,h in regions])
        del image
    rows = exposure_series(pairs, seconds, cancel)
    for row in rows:
        row["method"] = "mean"
    if method != "mean":
        from neutron_imaging_tools.merging import combine_images
        def merge(values, axis):
            if len(values) == 1:
                return values[0]
            return combine_images(np.stack(values), method=method, axis=axis, **(params or {}))
        try:
            comparison = exposure_series(pairs, seconds, cancel, merger=merge)
            for row in comparison:
                row["method"] = method
            rows.extend(comparison)
        except ValueError as exc:
            for row in rows:
                row["fallback"] = str(exc)
    if not rows:
        return [], []
    noise = np.nanmean(np.nanstd([p[0] for p in pairs], axis=0, ddof=1))
    drift = [np.nanmean(p[1]) for p in pairs]
    for row in rows:
        row.update(temporal_sd=noise, reference_range=np.ptp(drift),
                   scan_hours=views*(row["seconds"]+overhead)/3600)
    from .image_analysis import exposure_prediction
    prediction = exposure_prediction([r for r in rows if r["method"]=="mean"],180)
    if prediction:
        for row in rows:
            row.update(model_180s_sd=prediction,model_180s_hours=views*(180+overhead)/3600)
    series = []
    for name in dict.fromkeys(r["method"] for r in rows):
        selected = [r for r in rows if r["method"]==name]
        series.append(([r["seconds"] for r in selected],[r["cnr"] for r in selected]))
    return rows, series


class AnalysisPanel(QtWidgets.QWidget):
    default_open = False
    preference_key = None
    trace_colors = ("#00c9de", "#ffb245")

    def __init__(self, canvases, window=None):
        super().__init__()
        self.window_owner = window
        self.preferences = None
        self.canvases = canvases
        self.signals = _Signals()
        self.signals.ready.connect(self._ready)
        self.generation = 0
        self.cancel = threading.Event()
        self.pair = self.batch = self.files = None
        self.traces = []
        self.rows = []
        self.local = {}
        self._build_controls()
        self.boxes = []
        for canvas in canvases:
            boxes = []
            for i, color in enumerate(("#00c9de", "#ffb245")):
                box = pg.RectROI((0, 0), (1, 1), pen=pg.mkPen(color, width=2))
                box.setZValue(32)
                canvas.view_box.addItem(box, ignoreBounds=True)
                box.sigRegionChangeFinished.connect(lambda *_, b=box, j=i: self.moved(b, j))
                boxes.append(box)
            self.boxes.append(boxes)
        for widget in (self.axis,self.stat):
            widget.currentIndexChanged.connect(self._save_preferences)
        self.toggle.toggled.connect(self._save_preferences)
        self.refresh()

    def _build_controls(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        layout.addLayout(bar)
        self.toggle = QtWidgets.QCheckBox("Analysis")
        self.toggle.toggled.connect(self.refresh)
        bar.addWidget(self.toggle)
        self.controls = QtWidgets.QWidget()
        bar.addWidget(self.controls, 1)
        row = QtWidgets.QHBoxLayout(self.controls)
        row.setContentsMargins(0, 0, 0, 0)
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["X", "Y", "Histogram"])
        self.stat = QtWidgets.QComboBox()
        self.stat.addItems(["mean", "sum"])
        for widget in (self.axis, self.stat):
            row.addWidget(widget)
            widget.currentIndexChanged.connect(self.refresh)
        self.override = QtWidgets.QCheckBox("This group")
        self.override.toggled.connect(self._scope)
        row.addWidget(self.override)
        for text, action in (("Measure all available", self.trend), ("Exposure…", self.exposure),
                             ("Cancel", self.stop), ("Export…", self.export)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(action)
            row.addWidget(button)
            if text.startswith("Measure"):
                self.measure_button = button
            if text.startswith("Exposure"):
                self.exposure_button = button
        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(90)
        self.plot.setMaximumHeight(260)
        self.plot.addLegend()
        layout.addWidget(self.plot, 1)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.note)

    def plot_axis(self):
        return self.axis.currentText()

    def _save_preferences(self, *_):
        if self.preferences is not None:
            self.preferences.update(open=self.toggle.isChecked(), axis=self.axis.currentIndex(),
                                    statistic=self.stat.currentIndex())

    def stop(self):
        self.generation += 1
        self.cancel.set()
        self.cancel = threading.Event()

    def set_pair(self, pair=None, *, stride=(1,1), origin=(0,0), context="", space="detector",
                 batch=None, files=None, group="", binning=(1,1), navigate=None):
        self.stop()
        self.pair, self.stride, self.origin = pair, stride, origin
        self.context, self.group, self.binning = context, group, binning
        self.batch, self.files, self.navigate = batch, files, navigate
        if pair:
            h, w = pair[0].shape
            self.key = str((space,h,w,tuple(origin),tuple(binning)))
            store = self.local if self.window_owner is None else self.window_owner.session["display"]
            spaces = store.setdefault("analysis_preferences", {})
            preferences = spaces.setdefault(self.preference_key or space, {})
            if self.preferences is not preferences:
                self.preferences = preferences
                for widget,key in ((self.axis,"axis"),(self.stat,"statistic")):
                    with QtCore.QSignalBlocker(widget):
                        widget.setCurrentIndex(preferences.get(key,0))
                with QtCore.QSignalBlocker(self.toggle):
                    self.toggle.setChecked(preferences.get("open", self.default_open))
            self.state = store.setdefault("region_analysis_v1", {}).setdefault(self.key, {})
            with QtCore.QSignalBlocker(self.override):
                self.override.setChecked(bool(group and group in self.state.get("groups", {})))
            self._scope()
        else:
            self.refresh()

    def _scope(self, *_):
        if not self.pair:
            return
        h, w = self.pair[0].shape
        default = [[int(w*f), h//3, max(1,w//8), max(1,h//6)] for f in (.25,.62)]
        self.regions = self.state.get("shared", default)
        if self.override.isChecked():
            self.regions = self.state.get("groups", {}).get(self.group, self.regions)
        self.refresh()

    def moved(self, box, i):
        if not self.pair:
            return
        h, w = self.pair[0].shape
        sy, sx = self.stride
        x, y = max(0,min(w-1,round(box.pos().x()*sx))), max(0,min(h-1,round(box.pos().y()*sy)))
        bounds = [x, y, max(1,min(w-x,round(box.size().x()*sx))), max(1,min(h-y,round(box.size().y()*sy)))]
        self.set_region(i, bounds)

    def set_region(self, i, bounds):
        self.regions = list(self.regions)
        self.regions[i] = bounds
        if self.override.isChecked():
            self.state.setdefault("groups", {})[self.group] = self.regions
        else:
            self.state["shared"] = self.regions
            self.state.get("groups", {}).pop(self.group, None)
        if self.window_owner:
            self.window_owner.mark_dirty()
        self.refresh()

    def refresh(self, *_):
        self.stop()
        active = bool(self.pair and self.toggle.isChecked())
        for widget in (self.controls, self.plot, self.note):
            widget.setVisible(active)
        self.toggle.setEnabled(bool(self.pair))
        self.toggle.setToolTip("Drag the cyan signal and amber reference boxes. Measurements use native pixels.")
        for boxes in self.boxes:
            for i, box in enumerate(boxes):
                box.setVisible(active)
                if active:
                    x,y,w,h = self.regions[i]
                    sy,sx = self.stride
                    with QtCore.QSignalBlocker(box):
                        box.setPos((x/sx,y/sy))
                        box.setSize((w/sx,h/sy))
        if not active:
            return
        self.measure_button.setVisible(bool(self.batch))
        self.exposure_button.setVisible(bool(self.files and 2 <= len(self.files) <= 8))
        self.override.setVisible(bool(self.group))
        pair, regions = self.pair, self.regions
        axis, stat = self.plot_axis(), self.stat.currentText()
        ratios = "attenuation" not in self.context.lower()
        self.start(lambda: measure(pair, regions, axis, stat, ratios), axis)

    def start(self, operation, mode):
        self.mode = mode
        self.rows = []
        self.plot.clear()
        self.note.setText("Measuring…")
        QtCore.QThreadPool.globalInstance().start(_Measurement(self.generation, operation, self.signals))

    def trend(self):
        self.stop()
        batch, regions, cancel = self.batch, self.regions, self.cancel
        overrides = self.state.get("groups", {}).copy()
        shared = self.state.get("shared", regions)
        def run():
            rows = []
            for group, plane in batch:
                if cancel.is_set():
                    return [], []
                if plane is None:
                    rows.append(dict(group=group, cnr=None))
                else:
                    bounds = overrides.get(group, shared)
                    result = measure((plane,), bounds, "X", "mean")[0][0]
                    rows.append(dict(group=group, bounds=bounds, **result))
            return rows, [(np.arange(len(rows)), [r["cnr"] for r in rows])]
        self.start(run, "Group")

    def exposure(self):
        seconds, ok = QtWidgets.QInputDialog.getDouble(self, "Exposure study", "Seconds per raw frame", 120, .01, 86400)
        if ok:
            self.stop()
            files, regions, cancel = self.files, self.regions, self.cancel
            oy, ox = self.origin
            bounds = [(x+ox, y+oy,w,h) for x,y,w,h in regions]
            overhead, ok = QtWidgets.QInputDialog.getDouble(self, "Scan duration", "Overhead per view (seconds)",0,0,86400)
            if not ok:
                return
            views, ok = QtWidgets.QInputDialog.getInt(self, "Scan duration", "Number of views", 1,1,1000000)
            if not ok:
                return
            from .radiography_settings import MERGE_METHODS
            pipeline = self.window_owner.session["pipeline"]
            method = MERGE_METHODS.get(pipeline.get("reference_method"), "mean")
            params = pipeline.get("advanced_settings",{}).get("reference_params")
            self.start(lambda: exposure_study(files, bounds, seconds, cancel, method, params, overhead, views), "Seconds")

    def _ready(self, generation, result):
        if generation != self.generation:
            return
        if isinstance(result, str):
            self.note.setText(result)
            return
        self.rows, traces = result
        self._prepare_traces()
        self.traces = []
        self.plot.clear()
        if self.mode in ("X","Y","Histogram"):
            history = self.state.setdefault("measurements",{})
            history[self.context] = dict(regions=self.regions, values=self.rows)
            while len(history)>256:
                del history[next(iter(history))]
        series = self.mode in ("Group", "Seconds")
        self.plot.setLabel("bottom", self.mode)
        self.plot.setLabel("left", "CNR" if series else "Pixels" if self.mode == "Histogram" else self.stat.currentText())
        for i, (x,y) in enumerate(traces):
            if self.mode in ("X", "Y"):
                j = int(self.mode == "X")
                x = self.origin[j]+x*self.binning[j]
            values = np.asarray(y, float)
            self.traces.append((np.asarray(x),values))
            name = "CNR" if series else self.rows[i]["plane"]
            if self.mode == "Seconds":
                name = list(dict.fromkeys(r["method"] for r in self.rows))[i]
            curve = self.plot.plot(np.asarray(x), values, name=name,
                                   symbolBrush=self.trace_colors[i],
                                   pen=None if series else self.trace_colors[i],
                                   symbol="o" if series else None, connect="finite")
            if self.mode == "Group" and self.navigate:
                curve.sigPointsClicked.connect(lambda _, pts, *args: self.navigate(int(pts[0].pos().x())))
        if self.mode == "Seconds" and self.rows:
            model = self.rows[0].get("model_180s_sd")
            text = f" · 180 s modeled SD {model:.3g}" if model else ""
            self.note.setText(f"{len(self.rows)} raw subset measurements · overlapping subsets · no reference correction"
                              +text+" · verify on a real 3-minute exposure")
            return
        if series:
            self.note.setText(f"{len(self.rows)} measurements · missing values are gaps" if self.mode == "Group"
                              else f"{len(self.rows)} overlapping raw means · descriptive spread only · no reference correction")
            return
        self._show_metrics()

    def _prepare_traces(self):
        """Customize measurement labels before plotting or saving."""

    def _show_metrics(self):
        def fmt(v):
            return "—" if v is None else f"{v:.4g}"
        labels = ["Cyan signal · amber reference · — insufficient data or undefined ratio"]
        for row in self.rows:
            labels.append(row["plane"]+"  "+ "  ".join(f"{key} {fmt(row[key])}" for key in
                          ("valid","mean","sd","snr","difference","contrast_pct","cnr")))
        if len(self.rows)==2 and self.rows[0]["difference"] and self.rows[1]["difference"] is not None:
            if "normalize" not in self.context.lower() and "attenuation" not in self.context.lower():
                ratio = abs(self.rows[1]["difference"]/self.rows[0]["difference"])
                labels.append(f"Absolute contrast retained {100*ratio:.2f}%")
        self.note.setText("   |   ".join(labels))

    def export(self, *, feedback=None):
        feedback = self.note if feedback is None else feedback
        if not self.rows:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export analysis", "analysis.csv", "CSV (*.csv);;PNG (*.png)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".png",".csv"):
            feedback.setText("Choose a .csv or .png file.")
            return
        if self.window_owner:
            sources = self.window_owner.session["sources"]
            if any(Path(path).resolve() == Path(p).resolve() for paths in sources.values() for p in paths):
                feedback.setText("Choose a destination separate from the input images.")
                return
        if Path(path).suffix.lower() == ".png":
            if not self.plot.grab().save(path):
                feedback.setText("Could not save the plot.")
                return
            return path
        data = [dict(context=self.context, group_name=self.group, mode=self.mode, origin_yx=self.origin, binning_yx=self.binning,
                     regions_xywh=self.regions, cnr_definition="abs(diff)/sqrt(mean(sample variances))",
                     **row) for row in self.rows]
        if self.mode in ("X","Y","Histogram"):
            statistic = "count" if self.mode == "Histogram" else self.stat.currentText()
            data = [dict(row,axis=self.mode,statistic=statistic,position=x,value=y)
                    for row,(xs,ys) in zip(data,self.traces) for x,y in zip(xs,ys)]
        with open(path, "w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
            writer.writeheader()
            writer.writerows(data)
        return path
