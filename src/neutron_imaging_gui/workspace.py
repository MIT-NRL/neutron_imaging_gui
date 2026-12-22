"""Interactive dark workspace; new scientific operations remain explicit demos."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json
import time
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
import tifffile
from qtpy import QtCore, QtGui, QtWidgets

from . import __version__, package_version, theme
from .stage_progress import StageProgressBar
from .processing import discover_tiffs
from .workspace_model import (
    DENOISE_METHODS, RADIOGRAPHY_STAGES, STRIPE_METHODS, TOMOGRAPHY_STAGES, DemoData, canonical_radiography_stage,
    default_session, load_session, save_session, workspace_file_revision,
)
from .workspace_widgets import (
    COLORS,
    WORKSPACE_STYLE,
    ImageCanvas,
    apply_workspace_palette,
    icon,
    plot_widget,
)
from .workspace_geometry import GeometryPanel, VolumePanel


STAGES = {
    "Radiography": RADIOGRAPHY_STAGES,
    "Tomography": TOMOGRAPHY_STAGES,
}


def stage_tab_title(stage):
    """Display the stage name without changing its saved workspace key."""
    return {"Prepare": "Preprocessing", "Postprocess": "Postprocessing", "Results": "Recon Viewer"}.get(stage, stage)


def label(text, *, muted=False):
    widget = QtWidgets.QLabel(text)
    widget.setWordWrap(True)
    widget.setProperty("muted", muted)
    return widget


def button(text, callback=None, *, primary=False, symbol=None, tip=None):
    widget = QtWidgets.QPushButton(text)
    if tip:
        widget.setToolTip(tip)
    widget.setProperty("primary", primary)
    if symbol:
        widget.setIcon(icon(symbol, COLORS["shell"] if primary else COLORS["text"]))
    if callback:
        widget.clicked.connect(callback)
    return widget


def combo(items, value=None):
    widget = QtWidgets.QComboBox()
    widget.addItems(items)
    if value in items:
        widget.setCurrentText(value)
    widget.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    return widget


def decimal(value, minimum=0, maximum=1e6, *, decimals=2, step=0.1, suffix=""):
    widget = QtWidgets.QDoubleSpinBox()
    widget.setRange(minimum, maximum)
    widget.setDecimals(decimals)
    widget.setSingleStep(step)
    widget.setValue(value)
    widget.setSuffix(suffix)
    return widget


def integer(value, minimum=0, maximum=100000):
    widget = QtWidgets.QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    return widget


def form_group(title):
    group = QtWidgets.QGroupBox(title)
    form = QtWidgets.QFormLayout(group)
    form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
    form.setSpacing(10)
    return group, form


class _LoadSignals(QtCore.QObject):
    loaded = QtCore.Signal(int, str, object, str)


class _LoadImage(QtCore.QRunnable):
    """Decode one bounded detector plane away from the event loop."""

    def __init__(self, token, path):
        super().__init__()
        self.token, self.path = token, path
        self.signals = _LoadSignals()

    def run(self):
        try:
            with tifffile.TiffFile(self.path) as tif:
                page = tif.pages[0]
                if len(page.shape) != 2:
                    raise ValueError("Preview expects a 2D detector plane, not a volume TIFF.")
                if np.prod(page.shape) * np.dtype(page.dtype).itemsize > 512 * 1024**2:
                    raise ValueError("This detector plane exceeds the 512 MiB preview limit.")
                array = page.asarray(out="memmap" if page.is_memmappable else None, maxworkers=1)
            stride = max(1, int(np.ceil(max(array.shape) / 1200)))
            # Detach the bounded preview from the native allocation or file mapping.
            image = np.array(array[::stride, ::stride], dtype=np.float32, copy=True)
            note = f"{array.shape[1]} × {array.shape[0]} · {array.dtype}"
            if stride > 1:
                note += f" · display stride {stride} (coordinates in preview pixels)"
            self.signals.loaded.emit(self.token, self.path, image, note)
        except Exception as exc:
            self.signals.loaded.emit(self.token, self.path, None, str(exc))


class WorkspaceWindow(QtWidgets.QMainWindow):
    """Reviewable GUI shell with real file preview and isolated demo workflows."""

    def __init__(self, initial_sample_paths=(), *, empty=False, session_path=None, parent=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        apply_workspace_palette(QtWidgets.QApplication.instance())
        self.setObjectName("workspaceWindow")
        self.setStyleSheet(WORKSPACE_STYLE)
        self.setWindowTitle("Neutron Imaging — Workspace")
        self.setMinimumSize(1080, 700)
        screen = QtWidgets.QApplication.primaryScreen()
        area = screen.availableGeometry() if screen else QtCore.QRect(0, 0, 1600, 1000)
        self.resize(min(1540, area.width()), min(980, area.height()))
        self.session = default_session()
        if empty or initial_sample_paths:
            self.session["demo"] = False
            self.session["name"] = "Untitled dataset"
            self.session["stages"] = {mode: "Dataset" for mode in STAGES}
        self.demo = DemoData()
        self.session_path = None
        self._saved_workspace_revision = None
        self._recovery_path = None
        profile = theme.profile_directory()
        if profile is None:
            data_home = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.GenericDataLocation)
            profile = Path(data_home) / "Neutron Imaging GUI"
        self._recovery_dir = profile / "workspace-recovery"
        self._workspace_settings = theme.settings()
        self._autosave_error = None
        self.dirty = False
        self._updating = True
        self._closing = False
        self._load_token = 0
        self._preview_task = self._pending_preview = None
        self._load_pool = QtCore.QThreadPool(self)
        self._load_pool.setMaxThreadCount(2)
        self._preview = None
        self._preview_role = "projections"
        self._preview_index = 0
        self._source_note = ""
        self._classic_windows = []
        self._fitted_pages = set()
        self.jobs = []
        self._active_job = None
        self._job_timer = QtCore.QTimer(self)
        self._job_timer.setInterval(250)
        self._job_timer.timeout.connect(self._advance_demo_job)
        self._autosave_timer = QtCore.QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(2000)
        self._autosave_timer.timeout.connect(self._autosave_workspace)
        self._build_ui()
        self._build_menu()
        self._updating = False
        self._restore_layout()
        self._apply_session()
        if initial_sample_paths:
            self.add_source_paths("projections", initial_sample_paths)
        if session_path:
            self.open_session_path(session_path)

    def _build_ui(self):
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QtWidgets.QFrame(objectName="workspaceHeader")
        row = QtWidgets.QHBoxLayout(header)
        row.setContentsMargins(16, 10, 16, 10)
        title = label("Neutron Imaging")
        title.setObjectName("applicationTitle")
        row.addWidget(title)
        row.addSpacing(16)
        row.addWidget(label("Project", muted=True))
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setMaximumWidth(240)
        self.name_edit.setAccessibleName("Project name")
        self.name_edit.textEdited.connect(self._rename_project)
        row.addWidget(self.name_edit)
        row.addStretch()
        self.mode_tabs = QtWidgets.QTabBar()
        for mode in STAGES:
            self.mode_tabs.addTab(icon("image" if mode == "Radiography" else "layers"), mode)
        self.mode_tabs.setExpanding(False)
        self.mode_tabs.currentChanged.connect(self._mode_changed)
        row.addWidget(self.mode_tabs)
        self.data_badge = label("DEMO DATA")
        self.data_badge.setObjectName("demoBadge")
        row.addWidget(self.data_badge)
        layout.addWidget(header)

        self.stage_bar = QtWidgets.QTabBar()
        self.stage_bar.setObjectName("stageBar")
        self.stage_bar.setExpanding(False)
        self.stage_bar.setUsesScrollButtons(True)
        self.stage_bar.currentChanged.connect(self._stage_changed)
        layout.addWidget(self.stage_bar)

        self.vertical_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.main_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.vertical_splitter.addWidget(self.main_splitter)
        layout.addWidget(self.vertical_splitter, 1)
        self._build_project()

        self.center = QtWidgets.QFrame(objectName="panel")
        center_layout = QtWidgets.QVBoxLayout(self.center)
        center_layout.setContentsMargins(12, 10, 12, 10)
        self.page_heading = label("")
        self.page_heading.setObjectName("pageHeading")
        self.page_context = label("", muted=True)
        center_layout.addWidget(self.page_heading)
        center_layout.addWidget(self.page_context)
        self.views = QtWidgets.QStackedWidget()
        # Hidden pages can contain long paths. Never let their size hints
        # steal width from the project and settings columns.
        self.views.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        center_layout.addWidget(self.views, 1)
        self.main_splitter.addWidget(self.center)
        self._build_data_view()
        self._build_image_view()
        self._build_preprocess_view()
        self.geometry_panel = GeometryPanel(self.demo)
        self.geometry_panel.rowsChanged.connect(self._geometry_rows_changed)
        self.views.addWidget(self.geometry_panel)
        self._build_trials_view()
        self.volume_panel = VolumePanel(self.demo)
        self.volume_page = self.volume_panel
        self.views.addWidget(self.volume_panel)

        self.inspector = QtWidgets.QScrollArea()
        self.inspector.setWidgetResizable(True)
        self.inspector.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.inspectors = QtWidgets.QStackedWidget()
        self.inspector.setWidget(self.inspectors)
        # Settings scroll; stage actions stay docked beneath them, always visible.
        self.inspector_column = QtWidgets.QWidget()
        self.inspector_column.setMinimumWidth(240)
        self.inspector_column.setMaximumWidth(420)
        column = QtWidgets.QVBoxLayout(self.inspector_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        column.addWidget(self.inspector, 1)
        self.inspector_dock = QtWidgets.QFrame(objectName="actionDock")
        self.inspector_dock_layout = QtWidgets.QVBoxLayout(self.inspector_dock)
        self.inspector_dock_layout.setContentsMargins(8, 6, 8, 8)
        self.inspector_dock_layout.setSpacing(6)
        self.inspector_dock.hide()
        column.addWidget(self.inspector_dock)
        self.main_splitter.addWidget(self.inspector_column)
        self._build_inspectors()
        self.geometry_panel.comparison_combo.currentIndexChanged.connect(
            lambda index: self.uncorrected_check.setChecked(index == 1)
        )
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([230, 930, 365])
        self._build_jobs()
        self.vertical_splitter.setStretchFactor(0, 1)
        self.vertical_splitter.setStretchFactor(1, 0)
        self.vertical_splitter.setSizes([760, 38])

        self.status = label("Ready")
        self.statusBar().addWidget(self.status, 1)
        self.demo_status = label("Interface preview · simulated processing", muted=True)
        self.statusBar().addPermanentWidget(self.demo_status)

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("File")
        actions = [
            ("New empty workspace", self.new_workspace, "Ctrl+N"),
            ("Open workspace…", self.open_workspace, "Ctrl+O"),
            ("Save workspace", self.save_workspace, "Ctrl+S"),
            ("Save workspace as…", lambda: self.save_workspace(save_as=True), "Ctrl+Shift+S"),
            ("Load demo workspace", self.load_demo, None),
        ]
        for text, callback, shortcut in actions:
            action = file_menu.addAction(text, callback)
            if shortcut:
                action.setShortcut(shortcut)
        self.demo_workspace_action = action
        before_save = file_menu.actions()[2]
        self.recent_workspace_menu = QtWidgets.QMenu("Open Recent", self)
        self.recent_workspace_menu.addAction("No recent workspaces").setEnabled(False)
        file_menu.insertMenu(before_save, self.recent_workspace_menu)
        self.recent_workspace_menu.aboutToShow.connect(self._show_recent_workspaces)
        self.recovery_menu = QtWidgets.QMenu("Recover Autosave", self)
        self.recovery_menu.addAction("No recovery copies").setEnabled(False)
        file_menu.insertMenu(before_save, self.recovery_menu)
        self.recovery_menu.aboutToShow.connect(self._show_recovery_workspaces)
        file_menu.addSeparator()
        file_menu.addAction("Classic processing…", self.open_classic)
        file_menu.addSeparator()
        file_menu.addAction("Close", self.close, QtGui.QKeySequence.Close)
        view = self.menuBar().addMenu("View")
        self.project_action = view.addAction("Project panel")
        self.project_action.setCheckable(True)
        self.project_action.setChecked(True)
        self.project_action.toggled.connect(self.project_panel.setVisible)
        self.inspector_action = view.addAction("Settings panel")
        self.inspector_action.setCheckable(True)
        self.inspector_action.setChecked(True)
        self.inspector_action.toggled.connect(self.inspector_column.setVisible)
        self.jobs_action = view.addAction("Expand jobs / activity")
        self.jobs_action.setCheckable(True)
        self.jobs_action.toggled.connect(self.jobs_toggle.setChecked)
        view.addAction("Reset layout", self.reset_layout)
        view.addAction("Fit all images", self.fit_images, "F")
        view.addSeparator()
        self.downsample_previews = view.addAction("Downsample radiography previews")
        self.downsample_previews.setCheckable(True)
        key = "workspace/downsample_radiography_previews"
        self.downsample_previews.setChecked(self._workspace_settings.value(key, False, type=bool))
        self.downsample_previews.setStatusTip(
            "Limit new Process previews to 1,000 pixels per side. Run Preview step to refresh."
        )
        self.downsample_previews.toggled.connect(lambda enabled: self._workspace_settings.setValue(key, enabled))
        self.downsample_tomography = view.addAction("Downsample tomography previews")
        self.downsample_tomography.setCheckable(True)
        tomo_key = "workspace/downsample_tomography_previews"
        self.downsample_tomography.setChecked(self._workspace_settings.value(tomo_key, False, type=bool))
        self.downsample_tomography.setStatusTip(
            "Limit new projection and reference comparisons to 1,536 pixels per side. Processing is unchanged."
        )
        self.downsample_tomography.toggled.connect(lambda enabled: self._workspace_settings.setValue(tomo_key, enabled))
        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction("About Neutron Imaging", self.show_about)

    def _build_project(self):
        self.project_panel = QtWidgets.QFrame(objectName="panel")
        self.project_panel.setMinimumWidth(170)
        self.project_panel.setMaximumWidth(420)
        layout = QtWidgets.QVBoxLayout(self.project_panel)
        layout.setContentsMargins(10, 10, 10, 10)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label("PROJECT"), 1)
        add = QtWidgets.QToolButton()
        add.setIcon(icon("plus"))
        add.setToolTip("Add projection images")
        add.clicked.connect(lambda: self.choose_files("projections"))
        row.addWidget(add)
        layout.addLayout(row)
        self.project_tree = QtWidgets.QTreeWidget()
        self.project_tree.setHeaderHidden(True)
        self.project_tree.setIndentation(16)
        self.project_tree.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.project_tree.itemClicked.connect(self._project_selected)
        self.project_tree.itemActivated.connect(self._project_selected)
        self.project_tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.project_tree.customContextMenuRequested.connect(self._project_menu)
        layout.addWidget(self.project_tree, 1)
        self.new_variant_button = button("New variant", self.save_variant, symbol="plus")
        layout.addWidget(self.new_variant_button)
        self.source_summary = label("", muted=True)
        layout.addWidget(self.source_summary)
        self.main_splitter.addWidget(self.project_panel)

    def _build_data_view(self):
        self.data_page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.data_page)
        self.source_tabs = QtWidgets.QTabBar()
        for title in ("Projections / samples", "White fields", "Dark fields"):
            self.source_tabs.addTab(title)
        self.source_tabs.currentChanged.connect(self._source_role_changed)
        source_row = QtWidgets.QHBoxLayout()
        source_row.addWidget(self.source_tabs, 1)
        self.tiff_button = button("TIFF tags…", self._inspect_tiff)
        source_row.addWidget(self.tiff_button)
        layout.addLayout(source_row)
        self.file_table = QtWidgets.QTableWidget(0, 3)
        self.file_table.setHorizontalHeaderLabels(["File", "Role", "Location"])
        self.file_table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeToContents
        )
        self.file_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.file_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.file_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.file_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.file_table.currentCellChanged.connect(self._file_selected)
        self.file_table.setMaximumHeight(190)
        layout.addWidget(self.file_table)
        scrub = QtWidgets.QHBoxLayout()
        self.source_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.source_slider.setAccessibleName("Dataset image")
        self.source_slider.setToolTip("Drag to scrub through the selected files or use the arrow keys.")
        self.source_slider.valueChanged.connect(lambda index: self.file_table.setCurrentCell(index, 0))
        self.source_slider.sliderReleased.connect(self._source_scrub_finished)
        self.source_position = QtWidgets.QLabel("0 / 0")
        scrub.addWidget(label("Image"))
        scrub.addWidget(self.source_slider, 1)
        scrub.addWidget(self.source_position)
        layout.addLayout(scrub)
        self.data_canvas = ImageCanvas("Selected detector image")
        layout.addWidget(self.data_canvas, 1)
        self.input_note = label("", muted=True)
        layout.addWidget(self.input_note)
        self.views.addWidget(self.data_page)

    def _build_image_view(self):
        self.image_page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.image_page)
        row = QtWidgets.QHBoxLayout()
        self.product_combo = combo(
            ["Transmission", "Attenuation", "Combined sample", "White field", "Dark field"]
        )
        self.product_combo.currentTextChanged.connect(self.refresh_images)
        row.addWidget(label("Image"))
        row.addWidget(self.product_combo)
        self.compare_check = QtWidgets.QCheckBox("Compare")
        self.compare_check.setChecked(True)
        self.compare_check.toggled.connect(self.refresh_images)
        row.addWidget(self.compare_check)
        self.roi_check = QtWidgets.QCheckBox("ROI")
        self.roi_check.toggled.connect(self._toggle_roi)
        row.addWidget(self.roi_check)
        self.measure_check = QtWidgets.QCheckBox("Measure")
        self.measure_check.toggled.connect(lambda value: self.image_b.set_measure_visible(value))
        row.addWidget(self.measure_check)
        row.addStretch()
        layout.addLayout(row)
        self.image_content_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.image_content_splitter.setObjectName("imageContentSplitter")
        self.image_content_splitter.setHandleWidth(7)
        self.image_canvas_area = QtWidgets.QWidget()
        image_layout = QtWidgets.QVBoxLayout(self.image_canvas_area)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.setSpacing(6)
        self.image_content_splitter.addWidget(self.image_canvas_area)
        self.image_content_splitter.setCollapsible(0, False)
        layout.addWidget(self.image_content_splitter, 1)
        images = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.image_a = ImageCanvas("Combined sample")
        self.image_b = ImageCanvas("Transmission")
        self.image_b.roiChanged.connect(self._roi_changed)
        self.image_b.measurementChanged.connect(self._measurement_changed)
        images.addWidget(self.image_a)
        images.addWidget(self.image_b)
        image_layout.addWidget(images, 1)
        slider_row = QtWidgets.QHBoxLayout()
        self.image_frame_row = slider_row
        slider_row.addWidget(label("Frame"))
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.frame_slider.setRange(0, self.demo.frame_count - 1)
        self.frame_slider.valueChanged.connect(self._frame_changed)
        self.frame_label = label("1 / 180")
        slider_row.addWidget(self.frame_slider, 1)
        slider_row.addWidget(self.frame_label)
        image_layout.addLayout(slider_row)
        charts = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.image_charts = charts
        self.histogram = plot_widget("Histogram", "Value", "Count")
        self.profile = plot_widget("Line / ROI profile", "Detector column", "Transmission")
        charts.addWidget(self.histogram)
        charts.addWidget(self.profile)
        charts.setMinimumHeight(0)
        self.image_content_splitter.addWidget(charts)
        self.image_content_splitter.setCollapsible(1, True)
        self.image_content_splitter.setStretchFactor(0, 1)
        self.image_content_splitter.setStretchFactor(1, 0)
        self.image_content_splitter.setSizes([600, 140])
        self.image_content_splitter.handle(1).setToolTip(
            "Drag to resize histogram / profile; drag to the bottom to collapse them."
        )
        row = QtWidgets.QHBoxLayout()
        self.link_zoom_check = QtWidgets.QCheckBox("Linked zoom")
        self.link_zoom_check.setChecked(True)
        self.link_zoom_check.toggled.connect(self._link_image_views)
        row.addWidget(self.link_zoom_check)
        self.measurement_label = label("Drag the ROI to inspect a profile", muted=True)
        row.addWidget(self.measurement_label, 1)
        row.addWidget(label("Levels and gamma affect display only", muted=True))
        layout.addLayout(row)
        self.views.addWidget(self.image_page)
        self._link_image_views(True)
        self.compare_check.toggled.connect(
            lambda _checked: self._link_image_views(self.link_zoom_check.isChecked())
        )

    def _build_preprocess_view(self):
        self.preprocess_page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.preprocess_page)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label("A"))
        self.variant_a = combo(["Baseline"])
        row.addWidget(self.variant_a, 1)
        row.addWidget(label("B"))
        self.variant_b = combo(["Method preview"])
        row.addWidget(self.variant_b, 1)
        self.preprocess_view = combo(["Sinogram", "Projection", "Difference"])
        row.addWidget(self.preprocess_view)
        layout.addLayout(row)
        views = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.preprocess_a = ImageCanvas("A · Baseline")
        self.preprocess_b = ImageCanvas("B · Method preview")
        views.addWidget(self.preprocess_a)
        views.addWidget(self.preprocess_b)
        self.preprocess_b.view_box.setXLink(self.preprocess_a.view_box)
        self.preprocess_b.view_box.setYLink(self.preprocess_a.view_box)
        layout.addWidget(views, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label("Detector row"))
        self.row_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.row_slider.setRange(0, 95)
        self.row_slider.setValue(48)
        self.row_slider.valueChanged.connect(self.refresh_preprocessing)
        self.row_label = label("48 / 95")
        row.addWidget(self.row_slider, 1)
        row.addWidget(self.row_label)
        layout.addLayout(row)
        charts = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.residual_plot = plot_widget(
            "Detector-column residual (A − B)", "Detector column", "Difference"
        )
        self.compare_profile = plot_widget("Matched line profiles", "Detector column", "Value")
        charts.addWidget(self.residual_plot)
        charts.addWidget(self.compare_profile)
        charts.setMaximumHeight(180)
        charts.setMinimumHeight(120)
        layout.addWidget(charts)
        self.preview_note = label(
            "Illustrative preview only · no selected algorithm is executed", muted=True
        )
        layout.addWidget(self.preview_note)
        for widget in (self.preprocess_view, self.variant_a, self.variant_b):
            widget.currentIndexChanged.connect(self.refresh_preprocessing)
        self.views.addWidget(self.preprocess_page)

    def _build_trials_view(self):
        self.trials_page = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(self.trials_page)
        outer.setContentsMargins(0, 0, 0, 0)
        self.saved_trials_page = QtWidgets.QWidget()
        outer.addWidget(self.saved_trials_page, 1)
        layout = QtWidgets.QVBoxLayout(self.saved_trials_page)
        self.trial_images = []
        row = QtWidgets.QHBoxLayout()
        for name in ("Top", "Middle", "Bottom"):
            canvas = ImageCanvas(name)
            self.trial_images.append(canvas)
            row.addWidget(canvas, 1)
        layout.addLayout(row, 1)
        self.trial_table = QtWidgets.QTableWidget(0, 5)
        self.trial_table.setHorizontalHeaderLabels(
            ["Trial", "Backend / method", "Center (px)", "Roll (°)", "State"]
        )
        self.trial_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.trial_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.trial_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.trial_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.trial_table.currentCellChanged.connect(self._trial_selected)
        self.trial_table.setMaximumHeight(240)
        layout.addWidget(self.trial_table)
        self.trial_note = label(
            "Select a saved demo trial or create one with the controls on the right.", muted=True
        )
        layout.addWidget(self.trial_note)
        self.views.addWidget(self.trials_page)

    def _inspector_page(self, title):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)
        heading = label(title)
        heading.setObjectName("inspectorHeading")
        layout.addWidget(heading)
        self.inspectors.addWidget(page)
        return page, layout

    def _bind(self, widget, section, key):
        def changed(*_args):
            if self._updating:
                return
            if isinstance(widget, QtWidgets.QComboBox):
                value = widget.currentText()
            elif isinstance(widget, QtWidgets.QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QtWidgets.QLineEdit):
                value = widget.text()
            else:
                value = widget.value()
            self.session[section][key] = value
            self.mark_dirty()

        signal = (
            widget.currentTextChanged
            if isinstance(widget, QtWidgets.QComboBox)
            else widget.toggled
            if isinstance(widget, QtWidgets.QCheckBox)
            else widget.textChanged
            if isinstance(widget, QtWidgets.QLineEdit)
            else widget.valueChanged
        )
        signal.connect(changed)
        self._bindings.append((widget, section, key))

    def _build_inspectors(self):
        self._bindings = []
        self.data_inspector, layout = self._inspector_page("Dataset")
        layout.addWidget(
            label(
                "Add TIFF images by role. Imported images are previewed without processing.",
                muted=True,
            )
        )
        for role, title in (
            ("projections", "Projections / samples"),
            ("white", "White fields"),
            ("dark", "Dark fields"),
        ):
            group = QtWidgets.QGroupBox(title)
            box = QtWidgets.QVBoxLayout(group)
            box.addWidget(
                button("Add files…", lambda _=False, r=role: self.choose_files(r), symbol="plus",
                       tip="Select one or more TIFF exposures.")
            )
            box.addWidget(
                button(
                    "Add folder…", lambda _=False, r=role: self.choose_folder(r), symbol="folder",
                    tip="Add TIFFs from a folder to this list."
                )
            )
            clear = button("Clear list", lambda _=False, r=role: self.clear_sources(r))
            clear.setToolTip("Remove this selection without deleting files.")
            box.addWidget(clear)
            layout.addWidget(group)
        layout.addWidget(button("Continue", self.next_stage, primary=True, symbol="play"))
        layout.addStretch()

        self.image_inspector, layout = self._inspector_page("Normalization / display")
        group, form = form_group("White / dark")
        self.reference_combo = combo(["Robust median", "Median", "Mean", "MAD adaptive"])
        self._bind(self.reference_combo, "pipeline", "reference_method")
        form.addRow("Merge method", self.reference_combo)
        self.dose_check = QtWidgets.QCheckBox("Beam-dose normalization")
        self._bind(self.dose_check, "pipeline", "dose")
        form.addRow(self.dose_check)
        form.addRow(button("Edit dose ROI", self._edit_dose_roi, symbol="roi"))
        self.roi_readout = label("No ROI selected", muted=True)
        form.addRow(self.roi_readout)
        layout.addWidget(group)
        group, form = form_group("Display only")
        self.display_group = group
        self.colormap_combo = combo(["gray", "viridis", "cividis", "magma", "coolwarm"])
        self.gamma_spin = decimal(1, 0.1, 5, step=0.05)
        self.low_spin = decimal(0.5, 0, 49, step=0.1, suffix=" %")
        self.high_spin = decimal(99.5, 51, 100, step=0.1, suffix=" %")
        self.pixel_spin = decimal(0.05, 0, 1000, decimals=5, step=0.001, suffix=" mm")
        self.pixel_spin.setMinimum(0.00001)
        self.pixel_spin.setToolTip(
            "Millimeters per displayed preview pixel. Imported images require manual calibration."
        )
        self.pixel_spin.valueChanged.connect(self._calibration_changed)
        for key, title, widget in (
            ("colormap", "Color map", self.colormap_combo),
            ("gamma", "Gamma", self.gamma_spin),
            ("low", "Low percentile", self.low_spin),
            ("high", "High percentile", self.high_spin),
            ("pixel_size_mm", "Pixel size", self.pixel_spin),
        ):
            self._bind(widget, "display", key)
            form.addRow(title, widget)
        self.display_levels_mode = combo(["Auto percentiles", "Manual min/max"])
        self.display_min_spin = decimal(0, -1e12, 1e12 - 0.001, decimals=6, step=0.01)
        self.display_max_spin = decimal(1, -1e12 + 0.001, 1e12, decimals=6, step=0.01)
        for widget in (self.display_min_spin, self.display_max_spin):
            widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            widget.setToolTip("Display limit in array units; saved and exported data are unchanged.")
            widget.valueChanged.connect(self._manual_display_changed)
        self.display_levels_mode.currentIndexChanged.connect(self._manual_display_changed)
        form.addRow("Intensity range", self.display_levels_mode)
        form.addRow("Minimum", self.display_min_spin)
        form.addRow("Maximum", self.display_max_spin)
        self._sync_display_level_controls()
        for widget in (self.gamma_spin, self.low_spin, self.high_spin, self.pixel_spin):
            widget.valueChanged.connect(self._display_changed)
        self.colormap_combo.currentTextChanged.connect(self._display_changed)
        form.addRow(button("Reset display", self.reset_display, tip="Restore the default image display settings."))
        layout.addWidget(group)
        self.image_workflow_note = label(
            "Processing controls are a preview. Real reduction remains in Classic processing.",
            muted=True,
        )
        layout.addWidget(self.image_workflow_note)
        layout.addStretch()
        self.image_save_workspace_button = button("Save workspace", self.save_workspace, symbol="save")
        layout.addWidget(self.image_save_workspace_button)
        self.export_image_button = button("Export displayed array…", self.export_image, primary=True)
        layout.addWidget(self.export_image_button)

        self.preprocess_inspector, layout = self._inspector_page("Preprocessing")
        group, form = form_group("Operations")
        self.outlier_check = QtWidgets.QCheckBox("Gamma / outliers")
        self._bind(self.outlier_check, "pipeline", "outliers")
        form.addRow(self.outlier_check)
        form.addRow(label("White / dark normalization", muted=True))
        group.setToolTip("Workflow settings only; preview uses illustrative demo arrays.")
        layout.addWidget(group)
        group, form = form_group("Ring removal")
        self.ring_combo = combo(STRIPE_METHODS)
        self.strength_spin = decimal(0.08, 0, 1, decimals=3, step=0.01)
        self.multiscale_check = QtWidgets.QCheckBox("Multiscale")
        for key, title, widget in (
            ("ring_method", "Method", self.ring_combo),
            ("strength", "Strength", self.strength_spin),
            ("multiscale", "", self.multiscale_check),
        ):
            self._bind(widget, "pipeline", key)
            form.addRow(title, widget)
        layout.addWidget(group)
        group, form = form_group("Denoising")
        self.denoise_combo = combo(DENOISE_METHODS)
        self._bind(self.denoise_combo, "pipeline", "denoising")
        form.addRow("Method", self.denoise_combo)
        layout.addWidget(group)
        self.preparation_help = label(
            "Demo preview illustrates the comparison workflow; it does not execute these algorithms.",
            muted=True,
        )
        layout.addWidget(self.preparation_help)
        layout.addStretch()
        self.method_preview_button = button(
            "Preview demo method", self.preview_method, primary=True, symbol="play"
        )
        layout.addWidget(self.method_preview_button)
        layout.addWidget(button("Save variant…", self.save_variant, symbol="save"))

        self.geometry_inspector, layout = self._inspector_page("Geometry")
        group, form = form_group("Rotation geometry")
        form.addRow("Beam", combo(["Parallel"]))
        self.estimator_combo = combo(
            [
                "Multi-pair consensus",
                "LEAP conjugate rays",
                "Phase correlation",
                "Vo Fourier consistency",
                "Learned center picker",
            ]
        )
        self._bind(self.estimator_combo, "geometry", "estimator")
        form.addRow("Estimator", self.estimator_combo)
        self.center_spin = decimal(95.5, -100000, 100000, decimals=3, step=0.1, suffix=" px")
        self.center_spin.setToolTip("Column of the rotation axis at the middle detector row. The first pixel center is column zero.")
        self.roll_spin = decimal(0.18, -45, 45, decimals=4, step=0.01, suffix=" °")
        self.roll_spin.setToolTip("Positive apparent roll moves the axis rightward as detector rows increase downward.")
        self._bind(self.center_spin, "geometry", "center")
        self._bind(self.roll_spin, "geometry", "roll")
        form.addRow("Center at mid-row", self.center_spin)
        form.addRow("Apparent detector roll", self.roll_spin)
        self.center_spin.valueChanged.connect(self._geometry_changed)
        self.roll_spin.valueChanged.connect(self._geometry_changed)
        form.addRow(label("In-plane axis correction", muted=True))
        layout.addWidget(group)
        group, form = form_group("Correction")
        self.correction_combo = combo(["Model in LEAP", "Resample projections"])
        self._bind(self.correction_combo, "geometry", "correction")
        self.correction_combo.currentTextChanged.connect(self._geometry_changed)
        form.addRow(self.correction_combo)
        self.uncorrected_check = QtWidgets.QCheckBox("Show uncorrected demo")
        self.uncorrected_check.toggled.connect(self._geometry_changed)
        form.addRow(self.uncorrected_check)
        form.addRow(
            label(
                "Set center and roll before fitting motion. Changing either clears a 3D fit.",
                muted=True,
            )
        )
        layout.addWidget(group)
        layout.addWidget(
            label(
                "Verify top, middle and bottom. Depth selectors are directly above each slice.",
                muted=True,
            )
        )
        self.geometry_state = label("Geometry not adopted", muted=True)
        layout.addWidget(self.geometry_state)
        layout.addStretch()
        self.estimate_button = button("Load demo estimate", self.estimate_demo, symbol="settings")
        self.sweep_button = button("Create demo center sweep", self.center_sweep)
        self.adopt_button = button("Adopt geometry", self.adopt_geometry, primary=True)
        for widget in (self.estimate_button, self.sweep_button, self.adopt_button):
            layout.addWidget(widget)

        self.trials_inspector, layout = self._inspector_page("Reconstruction trials")
        group, form = form_group("Trial settings")
        self.trial_name = QtWidgets.QLineEdit("Geometry comparison")
        self.trial_backend = combo(["LEAP", "TomoCuPy", "TomoPy"])
        self.trial_method = combo(["FBP", "RWLS + TV", "SIRT"])
        self.trial_backend.currentTextChanged.connect(self._trial_methods_changed)
        form.addRow("Name", self.trial_name)
        form.addRow("Backend", self.trial_backend)
        form.addRow("Method", self.trial_method)
        layout.addWidget(group)
        self.trial_help = label(
            "Each trial keeps top, middle and bottom views and its geometry settings. Demo results are illustrative.",
            muted=True,
        )
        layout.addWidget(self.trial_help)
        layout.addStretch()
        self.create_trial_button = button(
            "Create demo trial", self.create_trial, primary=True, symbol="play"
        )
        self.promote_button = button("Use selected trial", self.promote_trial)
        layout.addWidget(self.create_trial_button)
        layout.addWidget(self.promote_button)

        self.run_inspector, layout = self._inspector_page("Run configuration")
        group, form = form_group("Execution target")
        self.execution_form = form
        self.target_combo = combo(["Local", "Cluster"], "Cluster")
        self.profile_combo = combo(["Current allocation", "Custom profile"])
        self.backend_combo = combo(["LEAP", "TomoCuPy"])
        self.method_combo = combo(["FBP", "RWLS", "RWLS + TV", "SIRT", "MLTR", "ASDPOCS"])
        self.backend_combo.currentTextChanged.connect(self._backend_changed)
        for key, title, widget in (
            ("target", "Target", self.target_combo),
            ("profile", "Profile", self.profile_combo),
        ):
            self._bind(widget, "reconstruction", key)
            form.addRow(title, widget)
        layout.addWidget(group)
        group, form = form_group("Reconstruction method")
        self.solver_form = form
        for key, title, widget in (
            ("backend", "Backend", self.backend_combo),
            ("method", "Method", self.method_combo),
        ):
            self._bind(widget, "reconstruction", key)
            form.addRow(title, widget)
        layout.addWidget(group)
        self.run_geometry_label = label("", muted=True)
        layout.addWidget(self.run_geometry_label)
        group, form = form_group("Output volume")
        self.output_volume_form = form
        self.voxel_spin = decimal(0.05, 0.00001, 100, decimals=5, step=0.001, suffix=" mm")
        self._bind(self.voxel_spin, "reconstruction", "voxel_size_mm")
        form.addRow("Voxel size", self.voxel_spin)
        self.volume_dimensions_note = label("Demo volume · 192 × 192 × 96", muted=True)
        form.addRow(self.volume_dimensions_note)
        layout.addWidget(group)
        advanced = QtWidgets.QGroupBox("Advanced resources")
        advanced.setCheckable(True)
        advanced.setChecked(False)
        advanced_layout = QtWidgets.QVBoxLayout(advanced)
        self.resource_panel = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.resource_panel)
        form.setContentsMargins(0, 0, 0, 0)
        self.cpu_spin = integer(10, 1, 1024)
        self.gpu_spin = integer(1, 0, 64)
        self.memory_spin = integer(20, 1, 100000)
        self.walltime_edit = QtWidgets.QLineEdit("05:00:00")
        for key, title, widget in (
            ("cpus", "CPUs", self.cpu_spin),
            ("gpus", "GPUs", self.gpu_spin),
            ("memory_gb", "Memory (GiB)", self.memory_spin),
            ("walltime", "Walltime", self.walltime_edit),
        ):
            self._bind(widget, "reconstruction", key)
            form.addRow(title, widget)
        advanced_layout.addWidget(self.resource_panel)
        self.resource_panel.hide()
        advanced.toggled.connect(self.resource_panel.setVisible)
        layout.addWidget(advanced)
        self.run_help = label(
            "Interface simulation only. No Slurm job or reconstruction will be started.",
            muted=True,
        )
        layout.addWidget(self.run_help)
        layout.addStretch()
        self.simulate_button = button(
            "Simulate reconstruction", self.simulate_reconstruction, primary=True, symbol="play"
        )
        layout.addWidget(self.simulate_button)
        self.save_ui_button = button("Save UI recipe…", self.save_ui_recipe, symbol="save")
        layout.addWidget(self.save_ui_button)

        self.results_inspector, layout = self._inspector_page("Postprocessing and export")
        layout.addWidget(label("Linked orthogonal views", muted=True))
        layout.addWidget(
            label("Click a slice to move the crosshairs. Drag the sliders to browse each axis.")
        )
        layout.addWidget(
            button("Fit volume views", lambda: [c.fit() for c in self.volume_panel.canvases])
        )
        self.results_help = label(
            "Demo volume is generated in memory. Real volume loading and quantitative export will be connected with the backend.",
            muted=True,
        )
        layout.addWidget(self.results_help)
        layout.addStretch()
        self.export_volume_button = button(
            "Export demo axial slice…", self.export_volume_slice, primary=True)
        layout.addWidget(self.export_volume_button)
        self.save_workspace_button = button("Save workspace", self.save_workspace, symbol="save")
        layout.addWidget(self.save_workspace_button)

    def _build_jobs(self):
        self.jobs_panel = QtWidgets.QFrame(objectName="panel")
        layout = QtWidgets.QVBoxLayout(self.jobs_panel)
        layout.setContentsMargins(8, 2, 8, 6)
        self.jobs_toggle = QtWidgets.QToolButton()
        self.jobs_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.jobs_toggle.setCheckable(True)
        self.jobs_toggle.setText("Jobs / Activity · interface demo")
        self.jobs_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.jobs_toggle.toggled.connect(self._jobs_expanded)
        layout.addWidget(self.jobs_toggle)
        self.job_body = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(self.job_body)
        box.setContentsMargins(0, 0, 0, 0)
        self.job_table = QtWidgets.QTableWidget(0, 5)
        self.job_table.setHorizontalHeaderLabels(
            ["Demo job", "Target", "State", "Progress", "Elapsed"]
        )
        self.job_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.job_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.job_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.job_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.job_table.currentCellChanged.connect(self._job_selected)
        box.addWidget(self.job_table)
        row = QtWidgets.QHBoxLayout()
        self.job_detail = label("No jobs · operations on this screen are simulated", muted=True)
        self.job_detail.setWordWrap(False)
        self.job_detail.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.job_detail.setTextFormat(QtCore.Qt.PlainText)
        row.addWidget(self.job_detail, 1)
        self.view_job_log_button = button("View log", self.show_job_log)
        row.addWidget(self.view_job_log_button)
        self.stop_button = button("Stop after block", self.stop_demo_job)
        self.resume_button = button("Resume demo", self.resume_demo_job)
        row.addWidget(self.stop_button)
        row.addWidget(self.resume_button)
        box.addLayout(row)
        self.activity_log = QtWidgets.QPlainTextEdit()
        self.activity_log.setReadOnly(True)
        self.activity_log.setMaximumBlockCount(300)
        self.activity_log.setMaximumHeight(90)
        self.activity_log.setPlaceholderText("Workspace activity")
        box.addWidget(self.activity_log)
        layout.addWidget(self.job_body)
        self.job_body.hide()
        self.vertical_splitter.addWidget(self.jobs_panel)
        self.jobs_panel.setMaximumHeight(38)

    @property
    def mode(self):
        return self.session["mode"]

    @property
    def stage(self):
        return self.session["stages"][self.mode]

    def mark_dirty(self):
        if self._updating:
            return
        self.dirty = True
        self.setWindowTitle(f"Neutron Imaging — {self.session['name']} *")
        if not self.session["demo"] and not self._closing and not self._autosave_timer.isActive():
            self._autosave_timer.start()

    def _rename_project(self, name):
        self.session["name"] = name.strip() or "Untitled dataset"
        self.mark_dirty()

    def _mode_changed(self, index):
        if self._updating or index < 0:
            return
        self.session["mode"] = tuple(STAGES)[index]
        self._fill_stages()
        self.mark_dirty()

    def _fill_stages(self):
        self.stage_bar.blockSignals(True)
        while self.stage_bar.count():
            self.stage_bar.removeTab(0)
        for stage in STAGES[self.mode]:
            self.stage_bar.addTab(stage_tab_title(stage))
        self.stage_bar.setCurrentIndex(STAGES[self.mode].index(self.stage))
        self.stage_bar.blockSignals(False)
        self._show_stage()

    def _stage_changed(self, index):
        if self._updating or index < 0:
            return
        self.session["stages"][self.mode] = STAGES[self.mode][index]
        self._show_stage()
        self.mark_dirty()

    def set_stage(self, stage, mode=None):
        previous = self.mode, self.stage
        if mode and mode != self.mode:
            self.session["mode"] = mode
            self.mode_tabs.blockSignals(True)
            self.mode_tabs.setCurrentIndex(tuple(STAGES).index(mode))
            self.mode_tabs.blockSignals(False)
        if self.mode == "Radiography":
            stage = canonical_radiography_stage(stage)
        if stage not in STAGES[self.mode]:
            return
        self.session["stages"][self.mode] = stage
        self._fill_stages()
        if (self.mode, stage) != previous:
            self.mark_dirty()

    def next_stage(self):
        index = STAGES[self.mode].index(self.stage)
        self.stage_bar.setCurrentIndex(min(index + 1, self.stage_bar.count() - 1))

    def _show_stage(self):
        stage = self.stage
        if stage == "Dataset":
            page, inspector, heading = self.data_page, self.data_inspector, "Dataset and references"
        elif stage in ("Process", "Review"):
            page, inspector, heading = (
                self.image_page,
                self.image_inspector,
                {
                    "Process": "Process radiographs",
                    "Review": "Review and export",
                }[stage],
            )
            if self.session["demo"]:
                self.product_combo.setCurrentText("Transmission")
        elif stage == "Prepare":
            page, inspector, heading = (
                self.preprocess_page,
                self.preprocess_inspector,
                "Tomography preprocessing",
            )
        elif stage == "Geometry":
            page, inspector, heading = (
                self.geometry_panel,
                self.geometry_inspector,
                "Calibrate rotation geometry",
            )
        elif stage == "Trials":
            page, inspector, heading = (
                self.trials_page,
                self.trials_inspector,
                "Compare reconstruction trials",
            )
        else:
            page = self.volume_page
            inspector = self.run_inspector if stage == "Run" else self.results_inspector
            heading = {
                "Run": "Reconstruction workspace",
                "Postprocess": "Reconstruction postprocessing",
                "Results": "Reconstruction viewer",
            }[stage]
        self.views.setCurrentWidget(page)
        self.inspectors.setCurrentWidget(inspector)
        self.page_heading.setText(heading)
        self.page_context.setText(
            "Demo dataset · simulated data and operations"
            if self.session["demo"]
            else "Imported TIFF preview · new processing and reconstruction backends are not connected"
        )
        self.page_context.setVisible(page not in (self.geometry_panel, self.volume_page))
        self.refresh_images()
        self.refresh_preprocessing()
        self._geometry_changed()
        if page not in self._fitted_pages:
            self._fitted_pages.add(page)
            QtCore.QTimer.singleShot(0, self.fit_images)

    def _apply_session(self):
        self._updating = True
        self.name_edit.setText(self.session["name"])
        self.mode_tabs.setCurrentIndex(tuple(STAGES).index(self.mode))
        for widget, section, key in self._bindings:
            value = self.session[section].get(key)
            if isinstance(widget, QtWidgets.QComboBox):
                if value is not None and widget.findText(str(value)) >= 0:
                    widget.setCurrentText(str(value))
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QtWidgets.QLineEdit):
                widget.setText(str(value))
            else:
                widget.setValue(value)
        levels = self.session["display"].get("manual_levels")
        self.display_levels_mode.setCurrentIndex(1 if levels is not None else 0)
        if levels is not None:
            self.display_min_spin.setValue(levels[0])
            self.display_max_spin.setValue(levels[1])
        self._sync_display_level_controls()
        self._updating = False
        is_demo = self.session["demo"]
        self.data_badge.setText("DEMO DATA" if is_demo else "TIFF PREVIEW")
        self.demo_status.setText(
            "Interface preview · simulated processing"
            if is_demo
            else "Preview only · backend integration pending"
        )
        self.geometry_panel.set_available(is_demo)
        self.volume_panel.set_available(is_demo)
        for widget in (
            self.method_preview_button,
            self.estimate_button,
            self.sweep_button,
            self.adopt_button,
            self.create_trial_button,
            self.simulate_button,
            self.new_variant_button,
        ):
            widget.setEnabled(is_demo)
        self.product_combo.setEnabled(is_demo)
        self.compare_check.setEnabled(is_demo)
        self.roi_check.setEnabled(True)
        self.promote_button.setEnabled(is_demo and bool(self.session["trials"]))
        self.frame_slider.setMaximum(
            self.demo.frame_count - 1
            if is_demo
            else max(0, len(self.session["sources"][self._preview_role]) - 1)
        )
        self.frame_slider.setValue(0)
        self._rebuild_tree()
        self._refresh_file_table()
        self._refresh_trials()
        self._fill_stages()
        self._display_changed()
        self.dirty = False
        self.setWindowTitle(f"Neutron Imaging — {self.session['name']}")

    def _rebuild_tree(self):
        self.project_tree.clear()
        root = QtWidgets.QTreeWidgetItem([self.session["name"]])
        root.setIcon(0, icon("folder"))
        self.project_tree.addTopLevelItem(root)
        data = QtWidgets.QTreeWidgetItem(root, ["Dataset"])
        for role, title in (
            ("projections", "Projections" if self.mode == "Tomography" else "Samples"),
            ("white", "White fields"),
            ("dark", "Dark fields"),
        ):
            count = (
                {"projections": 180, "white": 12, "dark": 12}[role]
                if self.session["demo"]
                else len(self.session["sources"][role])
            )
            item = QtWidgets.QTreeWidgetItem(data, [f"{title} · {count}"])
            sources = self.session["sources"][role]
            folders = sorted({str(Path(source).parent) for source in sources})
            location = folders[0] if len(folders) == 1 else f"{len(folders)} source folders" if folders else ""
            item.setToolTip(0, "\n".join(filter(None, (item.text(0), location))))
            item.setIcon(0, icon("image"))
            item.setData(0, QtCore.Qt.UserRole, ("source", role))
        self.source_summary.setToolTip("")
        self.source_summary.setText(
            "Synthetic dataset for interface review"
            if self.session["demo"]
            else "Raw files are read only; workspace saves metadata."
        )
        self._populate_project_items(root)
        self.project_tree.expandAll()
        for box in (self.variant_a, self.variant_b):
            current = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(
                ["Baseline", "Method preview"] + [v["name"] for v in self.session["variants"]]
            )
            box.setCurrentText(current if box.findText(current) >= 0 else "Baseline")
            box.blockSignals(False)
        if self.variant_b.currentText() == "Baseline":
            self.variant_b.setCurrentText("Method preview")

    def _populate_project_items(self, root):
        saved = QtWidgets.QTreeWidgetItem(root, ["Saved stages / variants"])
        if self.session["demo"]:
            for name in ("Transmission", "Stripe corrected", "Attenuation"):
                item = QtWidgets.QTreeWidgetItem(saved, [name])
                item.setIcon(0, icon("check", COLORS["teal"]))
                item.setData(0, QtCore.Qt.UserRole, ("stage", name))
        for i, variant in enumerate(self.session["variants"]):
            item = QtWidgets.QTreeWidgetItem(saved, [variant["name"]])
            item.setIcon(0, icon("layers", COLORS["violet"]))
            item.setData(0, QtCore.Qt.UserRole, ("variant", i))
        self._add_geometry_and_comparison_items(root, "Trials")
        results = QtWidgets.QTreeWidgetItem(root, ["Reconstructions"])
        item = QtWidgets.QTreeWidgetItem(
            results, ["Illustrative volume" if self.session["demo"] else "No volume loaded"]
        )
        item.setData(0, QtCore.Qt.UserRole, ("results", None))

    def _add_geometry_and_comparison_items(self, root, comparison_title):
        geometry = QtWidgets.QTreeWidgetItem(root, ["Geometry"])
        g = self.session["geometry"]
        item = QtWidgets.QTreeWidgetItem(
            geometry, ["Accepted geometry" if g["adopted"] else "Working geometry"]
        )
        item.setIcon(0, icon("check" if g["adopted"] else "settings", COLORS["teal"]))
        item.setData(0, QtCore.Qt.UserRole, ("geometry", None))
        trials = QtWidgets.QTreeWidgetItem(root, [comparison_title])
        for i, trial in enumerate(self.session["trials"]):
            item = QtWidgets.QTreeWidgetItem(trials, [trial["name"]])
            tooltip = [trial["name"]]
            if trial.get("backend") and trial.get("method"):
                tooltip.append(f"{trial['backend']} · {trial['method']}")
            if trial.get("parent"):
                tooltip.append(f"Prepared dataset · {trial['parent']}")
            item.setToolTip(0, "\n".join(tooltip))
            item.setIcon(0, icon("image", COLORS["violet"]))
            item.setData(0, QtCore.Qt.UserRole, ("trial", i))

    def _project_selected(self, item, _column):
        value = item.data(0, QtCore.Qt.UserRole)
        if not value:
            return
        kind, arg = value
        if kind == "source":
            self.source_tabs.setCurrentIndex(("projections", "white", "dark").index(arg))
            self.set_stage("Dataset")
        elif kind in ("stage", "variant"):
            self.set_stage("Prepare", "Tomography")
            if kind == "variant":
                self.variant_b.setCurrentText(self.session["variants"][arg]["name"])
        elif kind == "geometry":
            self.set_stage("Geometry", "Tomography")
        elif kind == "trial":
            self.set_stage("Trials", "Tomography")
            self.trial_table.setCurrentCell(arg, 0)
        elif kind == "results":
            self.set_stage("Results", "Tomography")

    def _project_menu(self, pos):
        item = self.project_tree.itemAt(pos)
        value = item.data(0, QtCore.Qt.UserRole) if item else None
        if not value or value[0] not in ("variant", "trial"):
            return
        menu = QtWidgets.QMenu(self)
        rename = menu.addAction("Rename…")
        remove = menu.addAction("Remove from workspace")
        selected = menu.exec_(self.project_tree.viewport().mapToGlobal(pos))
        key = "variants" if value[0] == "variant" else "trials"
        record = self.session[key][value[1]]
        if selected == rename:
            name, ok = QtWidgets.QInputDialog.getText(self, "Rename", "Name", text=record["name"])
            if ok and name.strip():
                if key == "variants" and (
                    name.strip() in {"Baseline", "Method preview"}
                    or any(
                        other is not record and other["name"] == name.strip()
                        for other in self.session[key]
                    )
                ):
                    QtWidgets.QMessageBox.information(
                        self, "Choose another name", "Variant names must be unique."
                    )
                    return
                name = name.strip()
                number = record.get("variant_number")
                if key == "trials" and type(number) is int:
                    prefix = f"Variant {number:02d} · "
                    detail = name.removeprefix(prefix).strip()
                    if not detail:
                        return
                    name = prefix + detail
                record["name"] = name
            else:
                return
        elif selected == remove:
            del self.session[key][value[1]]
        else:
            return
        self.mark_dirty()
        self._rebuild_tree()
        self._refresh_trials()

    def _source_role_changed(self, index):
        self._preview_role = ("projections", "white", "dark")[max(0, index)]
        self._preview_index = 0
        self._refresh_file_table()

    def _source_preview_controls_slider(self):
        return True

    def _refresh_file_table(self):
        self.file_table.blockSignals(True)
        self.file_table.setRowCount(0)
        role = self._preview_role
        paths = self.session["sources"][role]
        if self.session["demo"]:
            count = 180 if role == "projections" else 12
            for i in range(min(count, 20)):
                row = self.file_table.rowCount()
                self.file_table.insertRow(row)
                for col, value in enumerate(
                    (f"demo_{role}_{i:04d}.tif", role, "Generated in memory")
                ):
                    self.file_table.setItem(row, col, QtWidgets.QTableWidgetItem(value))
            self.input_note.setText(f"Demo: {count} illustrative {role} images · no files required")
        else:
            for path in paths:
                row = self.file_table.rowCount()
                self.file_table.insertRow(row)
                for col, value in enumerate((Path(path).name, role, str(Path(path).parent))):
                    self.file_table.setItem(row, col, QtWidgets.QTableWidgetItem(value))
            self.input_note.setText(f"{len(paths)} {role} images · select a row or drag the slider to preview")
        self.file_table.blockSignals(False)
        count = self.file_table.rowCount()
        with QtCore.QSignalBlocker(self.source_slider):
            self.source_slider.setRange(0, max(0, count - 1))
            self.source_slider.setValue(0)
        self.source_slider.setEnabled(count > 1)
        self.source_position.setText(f"{1 if count else 0} / {count}")
        self.tiff_button.setEnabled(bool(paths) and not self.session["demo"])
        if self._source_preview_controls_slider():
            self.frame_slider.setRange(
                0, (self.demo.frame_count - 1) if self.session["demo"] else max(0, len(paths) - 1)
            )
        if self.file_table.rowCount():
            self.file_table.setCurrentCell(0, 0)
        elif not self.session["demo"]:
            self._load_token += 1
            self._preview = None
            self.data_canvas.set_image(None)
            self.refresh_images()
        if self.session["demo"]:
            self.data_canvas.set_image(self._demo_product(role), reset=True)

    def _inspect_tiff(self):
        from .tiff_dialog import TiffDialog

        paths = self.session["sources"][self._preview_role]
        index = self.file_table.currentRow()
        if self.session["demo"] or not 0 <= index < len(paths):
            return
        target, current = self._tiff_target()
        dialog = TiffDialog(paths, index, target=target, current=current, parent=self)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            self._apply_tiff_selection(dialog.target, dialog.selection)
        dialog.deleteLater()

    def _tiff_target(self):
        return None, None

    def _file_selected(self, row, _column, *_args):
        if row < 0:
            return
        with QtCore.QSignalBlocker(self.source_slider):
            self.source_slider.setValue(row)
        self.source_position.setText(f"{row + 1} / {self.file_table.rowCount()}")
        if self.session["demo"]:
            self.data_canvas.set_image(self._demo_product(self._preview_role, row))
        else:
            paths = self.session["sources"][self._preview_role]
            if row < len(paths):
                self._preview_index = row
                self._load_preview(paths[row])

    def _source_scrub_finished(self):
        if self._preview_task is None and self._source_preview_controls_slider():
            self.refresh_images()

    def _load_preview(self, path):
        self._load_token += 1
        self._pending_preview = (self._load_token, path)
        self.status.setText(f"Loading {Path(path).name}…")
        self._start_pending_preview()

    def _start_pending_preview(self):
        if self._closing or self._preview_task is not None or self._pending_preview is None:
            return
        token, path = self._pending_preview
        self._pending_preview = None
        if token == self._load_token:
            self._preview_task = _LoadImage(token, path)
            self._preview_task.signals.loaded.connect(self._preview_finished)
            self._load_pool.start(self._preview_task)

    def _preview_finished(self, token, path, array, note):
        self._preview_task = None
        # During a drag the next request may already be pending. Show intermediate
        # frames from this list without committing them as the final selection.
        if (not self._closing and token != self._load_token and self.source_slider.isSliderDown()
                and array is not None and path in self.session["sources"][self._preview_role]):
            self.data_canvas.set_image(array, title=Path(path).name)
        self._preview_loaded(token, path, array, note)
        self._start_pending_preview()

    def _preview_loaded(self, token, path, array, note):
        if self._closing or token != self._load_token:
            return
        if array is None:
            self._preview = None
            self.data_canvas.set_image(None, title="Preview unavailable")
            self.refresh_images()
            self.log(f"Cannot preview {Path(path).name}: {note}")
            self.input_note.setText(note)
            return
        self._preview = array
        self._source_note = note
        self.data_canvas.set_image(array, title=Path(path).name)
        self.input_note.setText(note)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(self._preview_index)
        self.frame_slider.blockSignals(False)
        if self.source_slider.isSliderDown():
            self.status.setText(f"Preview · {Path(path).name}")
        else:
            self.refresh_images()
            self.log(f"Preview loaded · {Path(path).name} · {note}")

    def _source_directory(self, role=None):
        directories = self.session.get("source_directories", {})
        paths = self.session["sources"].get(role, [])
        for value in (directories.get(role), directories.get("dataset"),
                      Path(paths[-1]).parent if paths else None, directories.get("last"),
                      self._workspace_settings.value("workspace/import_folder", "", type=str)):
            if value and Path(value).is_dir():
                return Path(value)
        return Path.home()

    def choose_files(self, role):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Add TIFF images", str(self._source_directory(role)), "TIFF images (*.tif *.tiff *.TIF *.TIFF)"
        )
        if paths:
            self.add_source_paths(role, paths)

    def choose_folder(self, role):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Add TIFF folder", str(self._source_directory(role))
        )
        if folder:
            self.add_source_paths(role, [folder])

    def add_source_paths(self, role, paths):
        if role not in self.session["sources"]:
            raise ValueError("Unknown image role")
        self._add_discovered_sources(role, discover_tiffs(paths))

    def _add_discovered_sources(self, role, discovered):
        if not discovered:
            self.log("No TIFF images found in that selection.")
            return
        if self.session["demo"]:
            if not self._confirm_discard():
                return
            name = Path(discovered[0]).parent.name or "Imported dataset"
            self.session = default_session()
            self.session.update(demo=False, name=name)
            self.session["stages"] = {mode: "Dataset" for mode in STAGES}
            self._reset_workspace_file()
            self.jobs.clear()
            self._active_job = None
            self._job_timer.stop()
            self._preview = None
        self.session["sources"][role] = list(
            dict.fromkeys([*self.session["sources"][role], *discovered])
        )
        self._preview_role = role
        self.source_tabs.blockSignals(True)
        self.source_tabs.setCurrentIndex(("projections", "white", "dark").index(role))
        self.source_tabs.blockSignals(False)
        self._apply_session()
        self._refresh_jobs()
        self.set_stage("Dataset")
        self.mark_dirty()
        self.log(f"Added {len(discovered)} {role} TIFF images. Raw files remain unchanged.")

    def clear_sources(self, role):
        if self.session["demo"]:
            self.log("Use File → New empty workspace to replace the demo dataset.")
            return
        self.session["sources"][role] = []
        self._load_token += 1
        self._preview = None
        self._rebuild_tree()
        self._refresh_file_table()
        self.mark_dirty()

    def _demo_product(self, product="Transmission", index=None):
        index = self.frame_slider.value() if index is None else index
        if product in ("white", "White field"):
            yy, xx = np.mgrid[:96, :192]
            return (1 + 0.05 * np.sin(xx / 30) + 0.03 * np.cos(yy / 20)).astype(np.float32)
        if product in ("dark", "Dark field"):
            yy, xx = np.mgrid[:96, :192]
            return (0.01 + 0.002 * np.sin(xx * 0.4) * np.cos(yy * 0.3)).astype(np.float32)
        transmission = self.demo.projection(index, corrected=product != "Combined sample")
        if product == "Attenuation":
            return -np.log(np.maximum(transmission, 1e-6))
        return transmission

    def refresh_images(self, *_args):
        if not hasattr(self, "image_b"):
            return
        is_demo = self.session["demo"]
        if is_demo:
            image = self._demo_product(self.product_combo.currentText())
            self.image_a.set_image(
                self._demo_product("Combined sample"), title="Combined sample · demo"
            )
            self.image_b.set_image(image, title=f"{self.product_combo.currentText()} · demo")
            self.frame_label.setText(f"{self.frame_slider.value() + 1} / {self.demo.frame_count}")
        else:
            image = self._preview
            self.image_b.set_image(image, title="Raw detector image · preview only")
            count = len(self.session["sources"][self._preview_role])
            self.frame_label.setText(f"{self._preview_index + 1 if count else 0} / {count}")
        self.image_a.setVisible(is_demo and self.compare_check.isChecked())
        self._link_image_views(self.link_zoom_check.isChecked())
        self._update_histogram_profile(image)
        self._apply_display_to_canvases()

    def _frame_changed(self, value):
        if self.session["demo"]:
            self.refresh_images()
        else:
            paths = self.session["sources"][self._preview_role]
            if 0 <= value < len(paths):
                self.file_table.setCurrentCell(value, 0)

    def _update_histogram_profile(self, image):
        self.histogram.clear()
        self.profile.clear()
        if image is None:
            return
        values = image[np.isfinite(image)]
        if values.size:
            # A nearly uniform float32 transmission may span only one ULP.
            # Widen the plotted range enough for distinct bin edges without
            # converting the full detector frame to float64.
            low, high = float(values.min()), float(values.max())
            if values.dtype.kind == "f":
                margin = max(abs(low), abs(high), 1.0) * np.finfo(values.dtype).eps * 100
                if high - low < margin:
                    low, high = low - margin, high + margin
            counts, edges = np.histogram(values, bins=100, range=(low, high))
            self.histogram.plot(
                (edges[:-1] + edges[1:]) / 2,
                counts,
                pen=COLORS["muted"],
                fillLevel=0,
                brush=pg.mkBrush(167, 177, 194, 40),
            )
        self.profile.plot(np.nanmean(image, axis=0), pen=pg.mkPen(COLORS["teal"], width=1.5))
        quantity = self.product_combo.currentText() if (
            self.session["demo"] or (self.mode == "Radiography" and getattr(self, "_live_result", None))
        ) else "Detector counts"
        self.profile.setLabel("left", quantity)
        self.histogram.setLabel("bottom", quantity)

    def _link_image_views(self, enabled):
        enabled = enabled and self.compare_check.isChecked() and not self.image_a.isHidden()
        self.image_b.view_box.setXLink(self.image_a.view_box if enabled else None)
        self.image_b.view_box.setYLink(self.image_a.view_box if enabled else None)

    def _toggle_roi(self, enabled):
        self.image_b.set_roi_visible(enabled)

    def _edit_dose_roi(self):
        self.set_stage("Process", "Radiography")
        self.roi_check.setChecked(True)
        if self.session["demo"]:
            self.image_b.roi.setPos((2, 2))
            self.image_b.roi.setSize((8, 16))
        self.log(
            "Place the dose ROI in open beam outside the specimen. ROI is a workspace selection only."
        )

    def _roi_changed(self, bounds):
        self.roi_readout.setText("x=%d, y=%d · %d × %d preview pixels" % tuple(bounds))
        self.session["display"]["roi"] = list(bounds)
        self.mark_dirty()
        self._update_roi_profile(bounds)

    def _update_roi_profile(self, bounds):
        image = self.image_b.image
        if image is None:
            return
        x, y, width, height = (int(v) for v in bounds)
        roi = image[max(0, y) : max(0, y) + height, max(0, x) : max(0, x) + width]
        if roi.size:
            self.profile.clear()
            self.profile.plot(
                np.arange(roi.shape[1]) + max(0, x),
                np.nanmean(roi, axis=0),
                pen=pg.mkPen(COLORS["teal"], width=1.5),
            )
            self.measurement_label.setText(
                f"ROI mean {np.nanmean(roi):.4g} · {roi.shape[1]} × {roi.shape[0]} pixels"
            )

    def _measurement_changed(self, text):
        if not text:
            self.measurement_label.setText("Drag the ROI or enable Measure")
            return
        if self.session["demo"] or self.session["display"].get("calibrated", False):
            points = [
                self.image_b.measure_line.mapToParent(point)
                for _handle, point in self.image_b.measure_line.getLocalHandlePositions()
            ]
            if len(points) == 2:
                length = np.hypot(points[1].x() - points[0].x(), points[1].y() - points[0].y())
                self.measurement_label.setText(
                    f"{text} · {length * self.pixel_spin.value():.3f} mm"
                )
                return
        self.measurement_label.setText(f"{text} · uncalibrated preview")

    def _calibration_changed(self, *_args):
        if self._updating:
            return
        self.session["display"]["calibrated"] = True
        self.mark_dirty()
        if self.measure_check.isChecked():
            self._measurement_changed(self.image_b.measurement_label.text())

    def refresh_preprocessing(self, *_args):
        if not hasattr(self, "preprocess_b"):
            return
        self.row_label.setText(f"{self.row_slider.value()} / 95")
        self.residual_plot.clear()
        self.compare_profile.clear()
        if not self.session["demo"]:
            self.preprocess_a.set_image(None, title="Prepare a dataset to compare transmission")
            self.preprocess_b.set_image(None, title="Select sources under Dataset, then prepare")
            return
        row = self.row_slider.value()
        mode = self.preprocess_view.currentText()
        if mode == "Projection":
            raw = self.demo.projection(self.frame_slider.value(), corrected=False)
            clean = self.demo.projection(self.frame_slider.value(), corrected=True)
        else:
            raw = self.demo.sinogram(row, corrected=False)
            clean = self.demo.sinogram(row, corrected=True)

        def variant(name):
            if name == "Baseline":
                return raw
            strength = self.session["pipeline"]["strength"]
            if name != "Method preview":
                saved = next((v for v in self.session["variants"] if v["name"] == name), None)
                if saved:
                    strength = saved["pipeline"]["strength"]
            # A visual interpolation between synthetic arrays, never a BM3D result.
            amount = min(1.0, max(0.0, strength / 0.12))
            return raw + amount * (clean - raw)

        a, b = variant(self.variant_a.currentText()), variant(self.variant_b.currentText())
        self.preprocess_a.set_image(a, title=f"A · {self.variant_a.currentText()} · demo")
        displayed = a - b if mode == "Difference" else b
        self.preprocess_b.set_image(
            displayed,
            title="A − B · demo"
            if mode == "Difference"
            else f"B · {self.variant_b.currentText()} · demo",
        )
        if mode == "Difference":
            limit = max(float(np.nanmax(np.abs(displayed))), 1e-6)
            self.preprocess_b.set_display(colormap="coolwarm", levels=(-limit, limit))
        else:
            levels = tuple(np.nanpercentile(a, [0.5, 99.5]))
            self.preprocess_a.set_display(levels=levels)
            self.preprocess_b.set_display(levels=levels)
        self.residual_plot.plot(np.nanmean(a - b, axis=0), pen=COLORS["blue"])
        self.compare_profile.plot(np.nanmean(a, axis=0), pen=COLORS["blue"])
        self.compare_profile.plot(np.nanmean(b, axis=0), pen=COLORS["violet"])

    def preview_method(self):
        if not self.session["demo"]:
            return
        self.variant_b.setCurrentText("Method preview")
        self.refresh_preprocessing()
        self.log(
            f"Demo comparison refreshed for {self.ring_combo.currentText()}. No algorithm executed."
        )

    def save_variant(self):
        if not self.session["demo"]:
            self.log("New processing variants will be available after backend integration.")
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Save demo variant",
            "Variant name",
            text=f"{self.ring_combo.currentText()} {len(self.session['variants']) + 1}",
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in {"Baseline", "Method preview"} or any(
            v["name"] == name for v in self.session["variants"]
        ):
            QtWidgets.QMessageBox.information(
                self, "Choose another name", "Variant names must be unique."
            )
            return
        self.session["variants"].append(
            {
                "name": name,
                "demo": True,
                "parent": "Transmission · demo",
                "pipeline": deepcopy(self.session["pipeline"]),
                "created": datetime.now().isoformat(timespec="seconds"),
            }
        )
        self.mark_dirty()
        self._rebuild_tree()
        self.variant_b.setCurrentText(name)
        self.log(f"Saved demo variant settings: {name}. Save workspace to retain them on disk.")

    def _geometry_rows_changed(self, rows):
        if self._updating:
            return
        self.session["geometry"]["rows"] = list(rows)
        self.mark_dirty()

    def _geometry_changed(self, *_args):
        if self._updating or not hasattr(self, "center_spin"):
            return
        geometry = self.session["geometry"]
        if self.session["demo"]:
            self.geometry_panel.update_geometry(
                self.center_spin.value(),
                self.roll_spin.value(),
                rows=geometry["rows"],
                show_uncorrected=self.uncorrected_check.isChecked(),
            )
        adopted = geometry.get("adopted", False)
        adopted_values = geometry.get("adopted_values", {})
        if adopted and (
            adopted_values.get("center") != self.center_spin.value()
            or adopted_values.get("roll") != self.roll_spin.value()
        ):
            geometry["adopted"] = False
            adopted = False
        self.geometry_state.setText(
            "✓ Geometry adopted · demo" if adopted else "Working geometry · not adopted"
        )
        self.run_geometry_label.setText(
            f"{'Adopted' if adopted else 'Working'} geometry · center {self.center_spin.value():.3f} px · roll {self.roll_spin.value():+.4f}°"
        )

    def estimate_demo(self):
        if not self.session["demo"]:
            return
        self.center_spin.setValue(self.demo.center)
        self.roll_spin.setValue(self.demo.roll)
        self.log("Loaded known synthetic geometry. No estimator was run.")

    def adopt_geometry(self):
        if not self.session["demo"]:
            return
        self.session["geometry"]["adopted"] = True
        self.session["geometry"]["adopted_values"] = {
            "center": self.center_spin.value(),
            "roll": self.roll_spin.value(),
        }
        self.mark_dirty()
        self._geometry_changed()
        self._rebuild_tree()
        self.log("Demo geometry adopted. Verify top, middle and bottom before creating trials.")

    def _trial_methods_changed(self, backend):
        methods = {
            "LEAP": ["FBP", "RWLS + TV", "SIRT"],
            "TomoCuPy": ["fourierrec", "lprec", "linerec"],
            "TomoPy": ["gridrec", "fbp", "sirt"],
        }[backend]
        self.trial_method.clear()
        self.trial_method.addItems(methods)

    def create_trial(self, *, center=None, name=None):
        if not self.session["demo"]:
            return
        geometry = deepcopy(self.session["geometry"])
        if center is not None:
            geometry["center"] = center
        self.session["trials"].append(
            {
                "name": name or self.trial_name.text().strip() or "Demo trial",
                "demo": True,
                "backend": self.trial_backend.currentText(),
                "method": self.trial_method.currentText(),
                "geometry": geometry,
                "parent": "Attenuation · demo",
                "promoted": False,
            }
        )
        self._refresh_trials()
        self.trial_table.selectRow(len(self.session["trials"]) - 1)
        self._rebuild_tree()
        self.mark_dirty()
        self.log("Created an illustrative top / middle / bottom trial. No reconstruction executed.")

    def center_sweep(self):
        for delta in (-0.5, 0.0, 0.5):
            value = self.center_spin.value() + delta
            self.create_trial(center=value, name=f"Demo center {value:.2f}")
        self.set_stage("Trials", "Tomography")

    def _refresh_trials(self):
        self.trial_table.blockSignals(True)
        self.trial_table.setRowCount(0)
        for i, trial in enumerate(self.session["trials"]):
            self.trial_table.insertRow(i)
            g = trial["geometry"]
            values = (
                trial["name"],
                f"{trial['backend']} / {trial['method']}",
                f"{g['center']:.2f}",
                f"{g['roll']:.3f}",
                "Selected recipe · demo" if trial.get("promoted") else "Saved · demo",
            )
            for col, value in enumerate(values):
                self.trial_table.setItem(i, col, QtWidgets.QTableWidgetItem(value))
        self.trial_table.blockSignals(False)
        self.promote_button.setEnabled(self.session["demo"] and bool(self.session["trials"]))
        if self.session["trials"]:
            self.trial_table.selectRow(0)
        else:
            for canvas in self.trial_images:
                canvas.set_image(None, title="No saved trial")

    def _trial_selected(self, row, _column, *_args):
        if not self.session["demo"] or not 0 <= row < len(self.session["trials"]):
            return
        trial = self.session["trials"][row]
        g = trial["geometry"]
        arrays = [self.demo.slice(z, center=g["center"], roll=g["roll"]) for z in g["rows"]]
        levels = tuple(np.percentile(np.stack(arrays), [0.5, 99.5]))
        for title, z, image, canvas in zip(
            ("Top", "Middle", "Bottom"), g["rows"], arrays, self.trial_images
        ):
            canvas.set_image(image, title=f"{title} · z {z} · demo", levels=levels)
        self.trial_note.setText(
            f"{trial['name']} · illustrative {trial['backend']} / {trial['method']} · center {g['center']:.2f} px · roll {g['roll']:.3f}°"
        )

    def promote_trial(self):
        row = self.trial_table.currentRow()
        if not self.session["demo"] or not 0 <= row < len(self.session["trials"]):
            return
        trial = self.session["trials"][row]
        if trial["backend"] not in ("LEAP", "TomoCuPy"):
            self.log("The volume preview currently offers LEAP and TomoCuPy configuration only.")
            return
        for other in self.session["trials"]:
            other["promoted"] = False
        trial["promoted"] = True
        self.session["geometry"] = deepcopy(trial["geometry"])
        self.session["geometry"].update(
            adopted=True,
            adopted_values={
                "center": trial["geometry"]["center"],
                "roll": trial["geometry"]["roll"],
            },
        )
        self.session["reconstruction"].update(backend=trial["backend"], method=trial["method"])
        self._apply_session()
        self.mark_dirty()
        self.set_stage("Run", "Tomography")
        self.log("Selected demo trial geometry and method for the run configuration.")

    def _backend_changed(self, backend):
        current = self.method_combo.currentText()
        methods = (
            ["FBP", "RWLS", "RWLS + TV", "SIRT", "MLTR", "ASDPOCS"]
            if backend == "LEAP"
            else ["fourierrec", "lprec", "linerec"]
        )
        self.method_combo.clear()
        self.method_combo.addItems(methods)
        if current in methods:
            self.method_combo.setCurrentText(current)

    def _display_changed(self, *_args):
        if self._updating:
            return
        self._apply_display_to_canvases()

    def _sync_display_level_controls(self):
        manual = self.display_levels_mode.currentIndex() == 1
        for widget in (self.display_min_spin, self.display_max_spin):
            widget.setEnabled(manual)
        for widget in (self.low_spin, self.high_spin):
            widget.setEnabled(not manual)

    def _manual_display_changed(self, *_args):
        if self._updating:
            return
        manual = self.display_levels_mode.currentIndex() == 1
        # Start a manual range at the current displayed range, including negatives.
        if manual and self.session["display"].get("manual_levels") is None:
            levels = self.image_b.image_item.getLevels()
            if levels is not None:
                blockers = [QtCore.QSignalBlocker(w) for w in
                            (self.display_min_spin, self.display_max_spin)]
                self.display_min_spin.setValue(float(levels[0]))
                self.display_max_spin.setValue(float(levels[1]))
                del blockers
        if manual:
            lo, hi = self.display_min_spin.value(), self.display_max_spin.value()
            if lo >= hi:
                if self.sender() is self.display_max_spin:
                    with QtCore.QSignalBlocker(self.display_min_spin):
                        self.display_min_spin.setValue(hi - max(1e-6, abs(hi) * 1e-9))
                else:
                    with QtCore.QSignalBlocker(self.display_max_spin):
                        self.display_max_spin.setValue(lo + max(1e-6, abs(lo) * 1e-9))
            self.session["display"]["manual_levels"] = [
                self.display_min_spin.value(), self.display_max_spin.value()
            ]
        else:
            self.session["display"]["manual_levels"] = None
        self._sync_display_level_controls()
        self._apply_display_to_canvases()
        self.mark_dirty()

    def _apply_display_to_canvases(self):
        if not hasattr(self, "gamma_spin"):
            return
        display = {
            key: self.session["display"][key] for key in ("colormap", "gamma", "low", "high")
        }
        display["levels"] = self.session["display"].get("manual_levels")
        self._apply_image_display(display)
        self.data_canvas.set_display(**display)
        self.geometry_panel.set_display(**display)
        for canvas in self.trial_images:
            canvas.set_display(**display)
        if self.session["demo"] or not getattr(self, "_live_ready", False):
            self.volume_panel.set_display(**display)

    def _apply_image_display(self, display):
        for canvas in (self.image_a, self.image_b):
            canvas.set_display(**display)

    def reset_display(self):
        self.display_levels_mode.setCurrentIndex(0)
        self.gamma_spin.setValue(1.0)
        self.low_spin.setValue(0.5)
        self.high_spin.setValue(99.5)
        self.colormap_combo.setCurrentText("gray")
        self.fit_images()

    def fit_images(self):
        page = self.views.currentWidget()
        for canvas in page.findChildren(ImageCanvas):
            if canvas.isVisibleTo(page):
                canvas.fit()

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self.fit_images)

    def log(self, message):
        self.status.setText(message)
        self.activity_log.appendPlainText(f"{datetime.now():%H:%M:%S}  {message}")

    def _jobs_expanded(self, expanded):
        self.jobs_toggle.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        self.job_body.setVisible(expanded)
        self.jobs_panel.setMinimumHeight(180 if expanded else 38)
        self.jobs_panel.setMaximumHeight(16777215 if expanded else 38)
        if hasattr(self, "jobs_action"):
            self.jobs_action.setChecked(expanded)
        if expanded:
            self.vertical_splitter.setSizes([max(420, self.height() - 350), 230])
        else:
            self.vertical_splitter.setSizes([max(420, self.vertical_splitter.height() - 42), 38])

    def simulate_reconstruction(self):
        if not self.session["demo"]:
            return
        if self._active_job is not None:
            self.log("A demo job is already running. Stop it before starting another.")
            return
        if not self.session["geometry"]["adopted"]:
            self.log("Adopt geometry on the Geometry stage before simulating a volume run.")
            return
        job = {
            "name": f"{self.backend_combo.currentText()} {self.method_combo.currentText()} · demo",
            "target": self.target_combo.currentText(),
            "status": "Running",
            "progress": 0,
            "elapsed": 0.0,
            "started": time.monotonic(),
            "settings": deepcopy(self.session["reconstruction"]),
            "log": ["SIMULATION: no cluster submission, reconstruction, or checkpoint write."],
        }
        self.jobs.append(job)
        self._active_job = len(self.jobs) - 1
        self.jobs_toggle.setChecked(True)
        self._refresh_jobs()
        self.job_table.selectRow(self._active_job)
        self._job_timer.start()
        self.log("Demo job started. No Slurm command was executed.")

    def _advance_demo_job(self):
        if self._active_job is None:
            self._job_timer.stop()
            return
        job = self.jobs[self._active_job]
        job["progress"] = min(64, job["progress"] + 1)
        job["elapsed"] += time.monotonic() - job["started"]
        job["started"] = time.monotonic()
        if job["progress"] == 64:
            job["status"] = "Complete"
            job["log"].append("Demo completed; the viewer displays the original synthetic volume.")
            self._active_job = None
            self._job_timer.stop()
            self.log("Demo job complete. The synthetic volume is available in Recon Viewer.")
        self._refresh_jobs()

    def stop_demo_job(self):
        if self._active_job is None:
            return
        job = self.jobs[self._active_job]
        job["status"] = "Interrupted"
        job["log"].append(f"Demo stopped after block {job['progress']} / 64.")
        self._active_job = None
        self._job_timer.stop()
        self._refresh_jobs()
        self.log("Demo job stopped; its simulated block count is retained for resume.")

    def resume_demo_job(self):
        row = self.job_table.currentRow()
        if (
            not self.session["demo"]
            or self._active_job is not None
            or not 0 <= row < len(self.jobs)
        ):
            return
        job = self.jobs[row]
        if job["status"] != "Interrupted":
            return
        job["status"] = "Running"
        job["started"] = time.monotonic()
        job["log"].append("Demo resumed; settings remain those frozen when it was created.")
        self._active_job = row
        self._job_timer.start()
        self._refresh_jobs()

    def _refresh_jobs(self):
        selected = self.job_table.currentRow()
        self.job_table.blockSignals(True)
        self.job_table.setRowCount(len(self.jobs))
        for i, job in enumerate(self.jobs):
            minutes, seconds = divmod(int(job["elapsed"]), 60)
            elapsed = (f"{minutes // 60}:{minutes % 60:02}:{seconds:02}" if minutes >= 60
                       else f"{minutes:02}:{seconds:02}")
            values = (
                job["name"],
                job["target"],
                job["status"],
                "",
                elapsed,
            )
            for col, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if col == 2:
                    item.setForeground(
                        QtGui.QColor(
                            COLORS["teal"]
                            if job["status"] == "Complete"
                            else COLORS["amber"]
                            if job["status"] == "Interrupted"
                            else COLORS["blue"]
                        )
                    )
                self.job_table.setItem(i, col, item)
            bar = self.job_table.cellWidget(i, 3)
            if bar is None:
                bar = StageProgressBar()
                self.job_table.setCellWidget(i, 3, bar)
            if self.session["demo"]:
                bar.setRange(0, 64)
                bar.setValue(job["progress"])
        self.job_table.blockSignals(False)
        if self.jobs:
            self.job_table.selectRow(max(0, min(selected, len(self.jobs) - 1)))
        self.stop_button.setEnabled(self._active_job is not None)
        self._job_selected(self.job_table.currentRow(), 0)
        self.jobs_toggle.setText(f"Jobs / Activity · {len(self.jobs)} simulated job(s)")

    def _job_selected(self, row, _column, *_args):
        valid = 0 <= row < len(self.jobs)
        self.resume_button.setEnabled(
            valid and self.jobs[row]["status"] == "Interrupted" and self._active_job is None
        )
        if valid:
            job = self.jobs[row]
            self.job_detail.setText(f"SIMULATION · {job['progress']} / 64 blocks · {job['status']}")
        else:
            self.job_detail.setText("No jobs · new operations are interface simulations")

    def show_job_log(self):
        row = self.job_table.currentRow()
        if not 0 <= row < len(self.jobs):
            self.log("Select a demo job to view its log.")
            return
        job = self.jobs[row]
        dialog = QtWidgets.QDialog(self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dialog.setWindowTitle("Demo job log")
        dialog.resize(650, 420)
        layout = QtWidgets.QVBoxLayout(dialog)
        text = QtWidgets.QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText(
            "\n".join(job["log"])
            + "\n\nFrozen UI settings:\n"
            + json.dumps(job["settings"], indent=2)
        )
        layout.addWidget(text)
        layout.addWidget(button("Close", dialog.close))
        dialog.show()

    def _confirm_discard(self):
        if self.dirty and self.session_path is not None:
            self._autosave_workspace()
        if not self.dirty:
            return True
        answer = QtWidgets.QMessageBox.question(
            self,
            "Unsaved workspace",
            "Save changes to this workspace before continuing?",
            QtWidgets.QMessageBox.Save
            | QtWidgets.QMessageBox.Discard
            | QtWidgets.QMessageBox.Cancel,
        )
        if answer == QtWidgets.QMessageBox.Cancel:
            return False
        return self.save_workspace() if answer == QtWidgets.QMessageBox.Save else True

    def new_workspace(self):
        if self._confirm_discard():
            session = default_session()
            session["name"] = "Untitled dataset"
            session["stages"] = {mode: "Dataset" for mode in STAGES}
            self._replace_session(session, demo=False)

    def load_demo(self):
        if self._confirm_discard():
            self._replace_session(default_session(), demo=True)

    def _replace_session(self, session, *, demo):
        self._load_token += 1
        self._job_timer.stop()
        self._active_job = None
        self.jobs.clear()
        self._preview = None
        self._reset_workspace_file()
        self.session = session
        self.session["demo"] = demo
        self._apply_session()
        self._refresh_jobs()

    def _workspace_save_destination(self):
        return self._source_directory("projections") / "workspace.json"

    def save_workspace(self, _checked=False, *, save_as=False):
        path = self.session_path
        if path is None or save_as:
            selected, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Save workspace settings",
                str(self._workspace_save_destination()),
                "Workspace (*.json)",
            )
            if not selected:
                return False
            path = Path(selected)
            if not path.suffix:
                path = path.with_suffix(".json")
                if path.exists():
                    QtWidgets.QMessageBox.warning(self, "Workspace exists", "Select the existing JSON to replace it.")
                    return False
        try:
            self._capture_workspace_state()
            path = path.expanduser().resolve()
            self._prepare_named_save(path)
            save_session(self.session, path)
            self._named_workspace_saved(path)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            QtWidgets.QMessageBox.critical(self, "Workspace could not be saved", str(exc))
            return False
        self.log(f"Workspace settings saved: {self.session_path}")
        return True

    def _prepare_named_save(self, path):
        """Persist scientific products when the project has a permanent location."""

    def _named_workspace_saved(self, path):
        self._saved_workspace_revision = workspace_file_revision(path)
        self.session_path = path
        self._autosave_timer.stop()
        self._autosave_error = None
        self._remove_recovery_copy()
        self._remember_workspace(path)
        self.dirty = False
        self.setWindowTitle(f"Neutron Imaging — {self.session['name']}")

    def _autosave_ready(self):
        return not self._updating and not self._closing and QtWidgets.QApplication.activeModalWidget() is None

    def _autosave_workspace(self):
        if not self.dirty or self.session["demo"] or self._closing:
            return
        if not self._autosave_ready():
            self._autosave_timer.start()
            return
        self._autosave_timer.stop()
        named_error = None
        try:
            self._capture_workspace_state()
            if self.session_path is not None:
                path = self.session_path
                try:
                    self._prepare_named_save(path)
                    save_session(self.session, path, expected_revision=self._saved_workspace_revision)
                    self._named_workspace_saved(path)
                    self.statusBar().showMessage("Workspace autosaved", 2500)
                    return
                except OSError as exc:
                    named_error = exc
            first_recovery = self._recovery_path is None
            if first_recovery:
                self._recovery_dir.mkdir(parents=True, exist_ok=True)
            recovery = self._recovery_path or self._recovery_dir / f"{uuid4().hex}.nig.json"
            save_session(self.session, recovery)
            self._recovery_path = recovery
            if named_error is not None:
                self._report_autosave_problem(f"Workspace autosave saved a recovery copy. {named_error}")
            else:
                self._autosave_error = None
                if first_recovery:
                    self.statusBar().showMessage("Recovery autosave saved", 2500)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            self._report_autosave_problem(f"Workspace autosave could not save. {exc}")

    def _report_autosave_problem(self, message):
        if message != self._autosave_error:
            self._autosave_error = message
            self.log(message)

    def _remove_recovery_copy(self):
        if self._recovery_path is not None:
            try:
                self._recovery_path.unlink(missing_ok=True)
            except OSError as exc:
                self.log(f"Could not remove recovery copy. {exc}")
            self._recovery_path = None

    def _reset_workspace_file(self):
        self._autosave_timer.stop()
        self._remove_recovery_copy()
        self._saved_workspace_revision = None
        self._autosave_error = None
        self.session_path = None

    def _capture_workspace_state(self):
        """Capture any additional state after the destination has been chosen."""

    def _recent_workspaces(self):
        # Other windows may have saved a workspace since this one started.
        self._workspace_settings.sync()
        recent = self._workspace_settings.value("workspace/recent", [], type=list)
        # Older processes can still replace all ten entries with deleted
        # temporary files. Keep the last known named workspaces as fallbacks.
        history = self._workspace_settings.value("workspace/recent_history", [], type=list)
        return list(dict.fromkeys([*recent, *history]))

    def _remember_workspace(self, path):
        value = str(path)
        previous = self._recent_workspaces()
        paths = [value, *(entry for entry in previous if entry != value)]
        # Avoid probing network mounts on every autosave. Only evict
        # unavailable files when we actually need space in the menu.
        if len(paths) > 10:
            available, missing = [], []
            for entry in paths[1:]:
                try:
                    exists = Path(entry).is_file()
                except OSError:
                    exists = False
                (available if exists else missing).append(entry)
            paths = [value, *available, *missing][:10]
        if paths != previous or not self._workspace_settings.contains("workspace/recent_history"):
            self._workspace_settings.setValue("workspace/recent", paths)
            self._workspace_settings.setValue("workspace/recent_history", paths)
            self._workspace_settings.sync()

    def _show_recent_workspaces(self):
        menu = self.recent_workspace_menu
        menu.clear()
        for value in self._recent_workspaces():
            path = Path(value)
            try:
                if path.is_file():
                    self._add_workspace_menu_item(menu, f"{path.name} · {path.parent.name}", path)
                    if len(menu.actions()) == 10:
                        break
            except OSError:
                continue
        if not menu.actions():
            menu.addAction("No recent workspaces").setEnabled(False)

    def _show_recovery_workspaces(self):
        menu = self.recovery_menu
        menu.clear()
        copies = []
        for path in self._recovery_dir.glob("*.nig.json"):
            try:
                copies.append((path.stat().st_mtime, path))
            except OSError:
                continue
        for modified, path in sorted(copies, reverse=True):
            try:
                with path.open(encoding="utf-8") as handle:
                    name = json.load(handle)["name"]
            except (OSError, ValueError, TypeError, KeyError):
                continue
            stamp = datetime.fromtimestamp(modified).strftime("%Y-%m-%d %H:%M")
            action = self._add_workspace_menu_item(menu, f"{name} · {stamp}", path)
            action.setEnabled(path != self._recovery_path)
        if not menu.actions():
            menu.addAction("No recovery copies").setEnabled(False)

    def _add_workspace_menu_item(self, menu, title, path):
        action = menu.addAction(title.replace("&", "&&"))
        action.setStatusTip(str(path))
        action.setToolTip(str(path))
        action.triggered.connect(lambda _checked=False: self.open_session_path(path))
        return action

    def open_workspace(self):
        folder = self.session_path.parent if self.session_path is not None else Path.home()
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open workspace", str(folder), "Workspace (*.nig.json *.json)"
        )
        if path:
            self.open_session_path(path)

    def open_session_path(self, path):
        path = Path(path).expanduser().resolve()
        recovery = path.parent == self._recovery_dir.resolve() and path.name.endswith(".nig.json")
        if recovery and path == self._recovery_path:
            return True
        try:
            revision = workspace_file_revision(path)
            session = load_session(path)
            if not self._confirm_discard():
                return False
            latest = workspace_file_revision(path)
            if latest != revision:
                # Confirming a switch can autosave the workspace being reopened.
                revision = latest
                session = load_session(path)
        except (OSError, ValueError, TypeError) as exc:
            QtWidgets.QMessageBox.critical(self, "Workspace could not be opened", str(exc))
            return False
        cache = session.get("radiography_cache")
        if cache and not Path(cache).is_dir():
            # A workspace and its sibling results directory may have moved together.
            previous = Path(cache)
            nearby = path.parent / previous.parent.name / previous.name
            if previous.parent.name.endswith(".results") and nearby.is_dir():
                session["radiography_cache"] = str(nearby)
        self._replace_session(session, demo=session["demo"])
        if recovery:
            self._recovery_path = path
            self.mark_dirty()
            self._autosave_timer.stop()
            self.log(f"Recovered workspace: {session['name']}. Save workspace to name it.")
        else:
            self.session_path = path
            self._saved_workspace_revision = revision
            self._remember_workspace(path)
            self.log(f"Opened workspace settings: {path}")
        return True

    def save_ui_recipe(self):
        # A workspace recipe is intentionally distinct from the backend recipe schema.
        self.save_workspace(save_as=True)

    def export_image(self):
        canvas = self.data_canvas if self.views.currentWidget() is self.data_page else self.image_b
        if canvas.image is None:
            self.log("Select an image before exporting.")
            return
        self._export_array(
            canvas.image, "demo-image.tif" if self.session["demo"] else "detector-preview.tif"
        )

    def export_volume_slice(self):
        if not self.session["demo"]:
            self.log("Real reconstruction export will be connected with the backend.")
            return
        self._export_array(self.volume_panel.canvases[0].image, "demo-axial.tif")

    def _export_array(self, image, filename):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export array shown in viewer", str(Path.home() / filename), "TIFF (*.tif *.tiff)"
        )
        if not path:
            return
        try:
            from .exporting import protect_input_files

            protect_input_files([path], self.session["sources"].values())
            tifffile.imwrite(
                path,
                np.asarray(image, dtype=np.float32),
                metadata={
                    "workspace_demo": self.session["demo"],
                    "quantity": "illustrative" if self.session["demo"] else "raw_detector_preview",
                    "preview_note": self._source_note,
                    "display_transform_applied": False,
                },
            )
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.log(f"Exported displayed array without gamma / level transforms: {path}")

    def open_classic(self):
        from .main_window import MainWindow

        window = MainWindow(initial_sample_paths=self.session["sources"]["projections"])
        self._classic_windows.append(window)
        window.destroyed.connect(
            lambda: (
                self._classic_windows.remove(window) if window in self._classic_windows else None
            )
        )
        window.show()

    def show_about(self):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("About Neutron Imaging")
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(14)
        heading = QtWidgets.QLabel("Neutron radiography and tomography")
        heading.setProperty("heading", True)
        layout.addWidget(heading)

        versions = QtWidgets.QGridLayout()
        versions.setHorizontalSpacing(22)
        versions.setVerticalSpacing(10)
        for row, (name, current, repository) in enumerate((
            ("Neutron Imaging GUI", __version__, "neutron_imaging_gui"),
            ("Neutron Imaging Tools", package_version("neutron-imaging-tools"), "NeutronImagingTools"),
        )):
            versions.addWidget(QtWidgets.QLabel(name), row, 0)
            number = QtWidgets.QLabel(current)
            number.setTextFormat(QtCore.Qt.PlainText)
            number.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse | QtCore.Qt.TextSelectableByKeyboard)
            versions.addWidget(number, row, 1)
            url = f"https://github.com/MIT-NRL/{repository}"
            link = QtWidgets.QLabel(
                f'<a href="{url}"><span style="color: {COLORS["blue"]}">GitHub</span></a>'
            )
            link.setAccessibleName(f"{name} on GitHub")
            link.setToolTip(url)
            link.setTextInteractionFlags(QtCore.Qt.TextBrowserInteraction)
            link.setOpenExternalLinks(True)
            versions.addWidget(link, row, 2)
        layout.addLayout(versions)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.open()

    def reset_layout(self):
        self.project_action.setChecked(True)
        self.inspector_action.setChecked(True)
        self.main_splitter.setSizes([230, max(500, self.width() - 595), 365])
        self.jobs_toggle.setChecked(False)
        self.fit_images()

    def _restore_layout(self):
        state = self._workspace_settings.value("workspace/main_splitter")
        if isinstance(state, QtCore.QByteArray):
            self.main_splitter.restoreState(state)

    def _stop_background_tasks(self):
        self._job_timer.stop()
        self.volume_panel.set_available(False)

    def _shutdown_pools(self):
        return (self._load_pool, self.volume_panel._slice_pool)

    def closeEvent(self, event):
        if not self._closing:
            if not self._confirm_discard():
                event.ignore()
                return
            # A legacy native job may veto closure; do not leave a hidden process behind.
            for window in list(self._classic_windows):
                if not window.close():
                    event.ignore()
                    return
            self._closing = True
            self._autosave_timer.stop()
            self._remove_recovery_copy()
            self._load_token += 1
            self._stop_background_tasks()
            self._load_pool.clear()
            self._close_retry = QtCore.QTimer(self)
            self._close_retry.setSingleShot(True)
            self._close_retry.timeout.connect(self.close)

        # Keep Qt dispatching worker completions while a read or native call
        # winds down. Keep the window and its stores alive until the last read.
        if any(pool.activeThreadCount() for pool in self._shutdown_pools()):
            event.ignore()
            self.setEnabled(False)
            self.statusBar().showMessage("Closing… Waiting for background work to stop.")
            self._close_retry.start(50)
            return
        self._close_retry.stop()
        self._workspace_settings.setValue("workspace/main_splitter", self.main_splitter.saveState())
        event.accept()
