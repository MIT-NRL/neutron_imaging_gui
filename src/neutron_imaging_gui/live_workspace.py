"""Scientific workspace actions; synthetic demonstrations remain isolated in the base UI."""

# Optional scientific libraries raise backend-specific exceptions at UI boundaries.
# ruff: noqa: BLE001

from __future__ import annotations

import importlib
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from .processing import (RADIOGRAPHY_OUTPUTS, ReductionConfig, discover_tiffs,
                         normalize_radiographs, run_reduction)
from .preparation_runs import preparation_directory
from .reference_weights import estimate_noise_ratio, reference_key
from .radiography_settings import MERGE_METHODS, encode_settings, load_settings
from .cluster_resources import (
    PartitionCombo,
    ClusterResources, ClusterResourceControls, GPUAvailabilityDialog,
    discover_cluster_resources, query_gpu_availability,
)
from .slurm_recovery import attach_check
from .postprocessing_workspace import POSTPROCESSED_VOLUME_TITLE, PostprocessingWorkspace, processing_history
from .reconstruction_jobs import (
    claim_auto_retry, known_attempts, reconstruction_attempts, retry_resources, walltime_seconds,
)
from .reconstruction_plan import (
    GIB, ITERATIVE_SLAB_FACTOR, RAM_FRACTION, deskew_bounds, local_gpu_free_bytes,
    plan_reconstruction, rough_duration,
)
from .reconstruction_comparison import (
    ITERATIONS_TIP, PADDING_TIP, PRECONDITIONERS, PRECONDITIONER_TIP, TV_BETA_TIP, TV_DELTA_TIP, TV_TIP,
    ReconstructionComparison,
)
from .volume_checkpoint import (
    CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX, SAVED_PREFIX, WORKING_PREFIX, delete_volume_checkpoint, is_volume_stage,
)
from .stage_progress import StageProgressBar
from .stage_browser import STAGE_TITLES, stage_title
from .rigid_alignment_dialog import RigidAlignmentDialog, has_pitch, summary as rigid_summary
from .workspace import STAGES, WorkspaceWindow, button, combo, decimal, form_group, integer, label
from .workspace_model import (
    DENOISE_CODES, GPU_BM3D_LABEL, GPU_VO_LABEL, RADIOGRAPHY_PROCESS_STEPS,
    number_reconstruction_variants,
)


_PROGRESS_NOTE = "Overall progress. Iterations refer to the current block."


class _TaskSignals(QtCore.QObject):
    progress = QtCore.Signal(object)
    finished = QtCore.Signal(object, object)


class _Task(QtCore.QRunnable):
    def __init__(self, operation, *, cancellable=True):
        super().__init__()
        self.signals = _TaskSignals()
        self.cancel = threading.Event()
        self.operation = operation
        self.cancellable = cancellable

    def run(self):
        try:
            if self.cancellable and self.cancel.is_set():
                raise RuntimeError("Operation cancelled.")
            result = self.operation(
                lambda *args: self.signals.progress.emit(args),
                self.cancel,
            )
            if self.cancellable and self.cancel.is_set():
                raise RuntimeError("Operation cancelled.")
        except Exception as exc:
            self.signals.finished.emit(None, exc)
        else:
            self.signals.finished.emit(result, None)


class LiveWorkspaceWindow(WorkspaceWindow):
    """Connect explicit real-data actions to bounded workers and durable checkpoints."""

    inventory_changed = QtCore.Signal(object)

    def __init__(self, *args, **kwargs):
        # The base constructor dispatches several overridden refresh methods.
        project_root = os.environ.get("NIG_PROJECT_ROOT")
        export_root = os.environ.get("NIG_VOLUME_EXPORT_ROOT")
        self._project_root = Path(project_root).expanduser().resolve() if project_root else None
        self._volume_export_root = Path(export_root).expanduser().resolve() if export_root else None
        self._live_ready = False
        self._live_task = None
        self._live_done = None
        self._live_on_finished = None
        self._live_result = None
        self._radiography_step_state = None
        self._radiography_step_session = None
        self._radio_selections_restored = False
        self._dataset = None
        self._pending_volume = None
        self._dataset_projection = None
        self._trial_payloads = {}
        self._populating_trials = False
        self._geometry_payload = None
        self._geometry_signature = None
        self._geometry_measurement = None
        self._dose_roi_frame = None
        self._dose_roi_loading = None
        self._dose_roi_active_loading = None
        self._dose_roi_preview = None
        self._dose_roi_recipe = None
        self._dose_roi_count = 0
        self._dose_roi_index = 0
        self._roi_task = None
        self._roi_generation = 0
        self._roi_pending_index = None
        self._placing_dose_roi = False
        self._capabilities = {}
        self._poll_task = None
        # Keep authorization in memory, bound to the actual submission object.
        self._auto_retries = {}
        self._cluster_task = None
        self._cluster_inventory = ClusterResources()
        self._cluster_discovered = False
        self._progress_slices = {}
        self._real_run_dir = None
        super().__init__(*args, **kwargs)
        self._build_live_controls()
        from .prepare_review import PrepareReview
        from .radiography_process import RadiographyProcess
        from .stage_dock import StageDocks
        self.prepare_review = PrepareReview(self)
        self.project_size_check = QtWidgets.QCheckBox("Show checkpoint sizes")
        self.project_size_check.setToolTip("Show measured disk usage for saved checkpoints. Unmeasured sizes are marked as uncompressed.")
        self.project_tree.setColumnCount(2)
        self.project_tree.setHeaderLabels(["Checkpoint", "Size"])
        self.project_tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.project_tree.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self.project_tree.setColumnHidden(1, True)
        self.project_panel.layout().insertWidget(1, self.project_size_check)
        self.project_size_check.toggled.connect(self._show_checkpoint_sizes)
        self.reconstruction_comparison = ReconstructionComparison(self)
        self.radiography_process = RadiographyProcess(self)
        self.image_inspector.layout().insertWidget(3, self.radiography_process.alignment)
        self.radiography_process.alignment.changed.connect(self._radio_output_changed)
        self.views.removeWidget(self.volume_panel)
        self.postprocessing = PostprocessingWorkspace(self, self.volume_panel)
        self.volume_page = self.postprocessing
        self.views.addWidget(self.volume_page)
        self.export_volume_stack_button = self.postprocessing.export_stack
        self.inspector_action.toggled.disconnect(self.inspector_column.setVisible)
        self.inspector_action.toggled.connect(self._sync_postprocessing)
        self.stage_docks = StageDocks(self)
        view_menu = next(
            action.menu()
            for action in self.menuBar().actions()
            if action.text().replace("&", "") == "View"
        )
        file_menu = next(
            action.menu()
            for action in self.menuBar().actions()
            if action.text().replace("&", "") == "File"
        )
        file_menu.insertSeparator(self.demo_workspace_action)
        self.settings_actions = []
        for title, callback, tip in (
            ("Import processing settings…", self.import_processing_settings,
             "Apply settings to the current dataset. Keep its files, calibration and computing resources."),
            ("Export processing settings…", self.export_processing_settings,
             "Save this mode's processing choices as JSON without images, file paths or measured motion."),
        ):
            action = QtGui.QAction(title, self)
            action.setStatusTip(tip)
            action.triggered.connect(callback)
            file_menu.insertAction(self.demo_workspace_action, action)
            self.settings_actions.append(action)
        file_menu.insertSeparator(self.demo_workspace_action)
        self.resource_budget_action = view_menu.addAction(
            "Resource budget…", self.show_resource_budget
        )
        self.run_extent_note = label("", muted=True)
        self.output_volume_form.addRow(self.run_extent_note)
        self._apply_detected_resources()
        self._live_ready = True
        self.volume_panel.viewChanged.connect(self.mark_dirty)
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(4000)
        self._next_attempt_scan = 0
        self._poll_timer.timeout.connect(lambda: self._poll_jobs(manual=False))
        self._poll_timer.start()
        # Read worker progress independently of the slower Slurm status query.
        self._progress_task = None
        self._progress_timer = QtCore.QTimer(self)
        self._progress_timer.setInterval(500)
        self._progress_timer.timeout.connect(self._poll_progress)
        self._progress_timer.start()
        self._load_live_options()
        self.reconstruction_comparison.restore(self.session.get("reconstruction_comparison"))
        self._load_capabilities()
        self.target_combo.currentTextChanged.connect(self._reconstruction_target_changed)
        if not self.session["demo"]:
            self.jobs = deepcopy(self.session.get("execution_jobs", []))
        self._refresh_trials()
        self._apply_live_state()
        self._refresh_jobs()
        # Capability discovery and initial widget population are not user edits.
        self.dirty = False
        self.setWindowTitle(f"Neutron Imaging — {self.session['name']}")
        session = self.session
        if not session["demo"] and any(
            session.get(key) for key in ("run_dir", "radiography_cache", "radiography_replay", "prepare_view", "selected_trial")
        ):
            QtCore.QTimer.singleShot(
                0, lambda: self._restore_workspace_results() if self.session is session else None
            )

    @staticmethod
    def _backend():
        return importlib.import_module("neutron_imaging_gui.live_backend")

    # Factory session values. A session still holding them was never tuned by
    # the operator, so this machine's detected allocation replaces them.
    _FACTORY_RESOURCES = {"cpus": 10, "memory_gb": 20}

    def _detected_resources(self):
        if not hasattr(self, "_resource_detection"):
            try:
                from neutron_imaging_tools.resources import recommended_resources

                self._resource_detection = recommended_resources()
            except Exception:  # Detection is advisory; keep explicit values.
                self._resource_detection = None
        return self._resource_detection

    def _apply_detected_resources(self, *, force=False):
        """Default CPU/memory budgets to physical cores and ~85% of the allocation."""
        detected = self._detected_resources()
        if detected is None or (self.session.get("demo") and not force):
            return False
        current = self.session["reconstruction"]
        if not force and any(current.get(k) != v for k, v in self._FACTORY_RESOURCES.items()):
            return False
        updating, self._updating = self._updating, True
        try:
            self.cpu_spin.setValue(detected["cpus"])
            self.memory_spin.setValue(detected["memory_gb"])
        finally:
            self._updating = updating
        current.update(cpus=detected["cpus"], memory_gb=detected["memory_gb"])
        return True

    def _resource_summary(self):
        detected = self._detected_resources()
        if detected is None:
            return "Resource detection unavailable"
        where = f"Slurm job {detected['slurm_job']}" if detected["slurm_job"] else "this machine"
        return (f"Detected on {where}: {detected['cpus']} cores ({detected['logical_cpus']} logical), "
                f"{detected['allocation_gb']:.0f} GiB allocation, ~{detected['available_gb']:.0f} GiB free · "
                f"budget {self.cpu_spin.value()} CPUs / {self.memory_spin.value()} GiB")

    def _build_live_controls(self):
        self.live_groups = []
        row = self.image_page.layout().itemAt(0).layout()
        from .radiography_viewer import RadiographyViewer

        self.radiography_viewer = RadiographyViewer(self.image_a, self.image_b)
        self.image_page.layout().insertWidget(1, self.radiography_viewer.controls)
        self.radiography_viewer.controls.hide()
        row.addWidget(self.radiography_viewer.controls.toolbar)
        self.radiography_viewer.controls.toolbar.hide()
        from .radiography_review import ReviewTabs
        self.review_tabs = ReviewTabs(self)
        self.review_analysis = self.review_tabs.analysis
        self.image_inspector.layout().insertWidget(1, self.review_tabs)
        self.review_tabs.hide()
        self.measure_check.toggled.connect(self.measurement_label.setVisible)
        self.radiography_viewer.levels.settingsChanged.connect(self._radiography_view_changed)
        self.link_zoom_check.toggled.connect(self._radiography_view_changed)
        self.left_product_combo = combo(["Transmission"])
        self.left_group_combo = combo([])
        self.right_group_combo = combo([])
        # Keep selection within each image, using one row instead of a form box.
        old_image_label = row.takeAt(0).widget()
        old_image_label.hide()
        row.removeWidget(self.product_combo)
        row.insertWidget(1, self.link_zoom_check)
        for side, canvas, group_box, product_box in (
            ("left", self.image_a, self.left_group_combo, self.left_product_combo),
            ("right", self.image_b, self.right_group_combo, self.product_combo),
        ):
            panel = QtWidgets.QWidget()
            toolbar = QtWidgets.QHBoxLayout(panel)
            toolbar.setContentsMargins(0, 0, 0, 0)
            toolbar.setSpacing(4)
            badge = label("A" if side == "left" else "B")
            badge.setToolTip(f"{side.capitalize()} comparison image")
            toolbar.addWidget(badge)
            toolbar.addWidget(group_box, 1)
            toolbar.addWidget(product_box, 1)
            canvas.layout().insertWidget(1, panel)
            setattr(self, f"{side}_selector_panel", panel)
            setattr(self, f"{side}_view_label", badge)
            group_box.setAccessibleName(f"{side.capitalize()} sample group")
            product_box.setAccessibleName(f"{side.capitalize()} image product")
            for box, kind in ((group_box, "sample group"), (product_box, "image product")):
                box.currentTextChanged.connect(
                    lambda text, b=box, s=side, k=kind: b.setToolTip(f"{s.capitalize()} {k}: {text}")
                )
        for box in (self.left_group_combo, self.right_group_combo, self.left_product_combo, self.product_combo):
            box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(5)
            box.setMinimumWidth(0)
        for box in (self.left_product_combo, self.left_group_combo, self.right_group_combo):
            box.currentTextChanged.connect(self.refresh_images)
        for box in (self.left_product_combo, self.left_group_combo, self.right_group_combo,
                    self.product_combo):
            box.currentTextChanged.connect(self._radiography_view_changed)
        self.compare_check.toggled.connect(self._radiography_view_changed)
        self.radio_crop_group, crop_form = form_group("Radiography detector crop")
        self.radio_crop_check = QtWidgets.QCheckBox("Enable crop")
        self.radio_crop_check.setToolTip("Use the same detector rectangle for samples, white and dark fields.")
        self.radio_crop_check.toggled.connect(lambda enabled: self.radiography_process.toggle_crop(enabled))
        crop_form.addRow(self.radio_crop_check)
        self.radio_crop_button = button("Apply rectangle", lambda: self.radiography_process.apply_crop())
        self.radio_crop_reset = button("Full detector", lambda: self.radiography_process.apply_crop(reset=True))
        self.radio_crop_summary = label("Full detector · crop disabled", muted=True)
        crop_form.addRow(label("Drag the rectangle on the full detector, then apply it to all images.", muted=True))
        crop_form.addRow(self.radio_crop_button)
        crop_form.addRow(self.radio_crop_reset)
        crop_form.addRow(self.radio_crop_summary)
        self.image_inspector.layout().insertWidget(1, self.radio_crop_group)
        self.radio_result_note = label("", muted=True)
        self.radio_result_note.hide()
        self.image_inspector.layout().insertWidget(1, self.radio_result_note)
        self.right_group_combo.currentIndexChanged.connect(self._right_group_changed)
        self._radio_display_group = self.colormap_combo.parentWidget()
        display_form = self._radio_display_group.layout()
        calibration_labels = (self.pixel_spin, display_form.labelForField(self.pixel_spin))
        self._radio_legacy_display_controls = tuple(
            display_form.itemAt(index).widget() for index in range(display_form.count())
            if display_form.itemAt(index).widget() not in (*calibration_labels, None)
        )
        self._radio_reference_group = self.reference_combo.parentWidget()
        self.radio_output_combo = combo(RADIOGRAPHY_OUTPUTS)
        self.radio_grouping = combo([])
        self.radio_grouping.addItem("Sample name + UID", "uid")
        self.radio_grouping.addItem("Same name across UIDs", "name")
        self.radio_grouping.addItem("All samples together", "all")
        self.radio_grouping.setAccessibleName("Group sample exposures")
        self.radio_save_checkpoint = QtWidgets.QCheckBox("Also save a separate latest result")
        # Radiography is a quick local reduction: results live in memory by default.
        self.radio_save_checkpoint.setChecked(False)
        self.radio_save_checkpoint.setToolTip(
            "Named projects already save the completed result. Choose this for an additional copy when processing."
        )
        self.radio_group_summary = label("", muted=True)
        form = self._radio_reference_group.layout()
        form.insertRow(0, self.radio_output_combo)
        self.radio_output_combo.setAccessibleName("Radiography output")
        form.insertRow(1, self.radio_grouping)
        form.insertRow(2, self.radio_group_summary)
        self.radio_output_combo.currentIndexChanged.connect(self._radio_output_changed)
        self.radio_grouping.currentIndexChanged.connect(self._radio_output_changed)
        self.radio_save_checkpoint.toggled.connect(self._radio_output_changed)
        self._radio_dose_widgets = [self.dose_check, self.roi_readout]
        self._radio_dose_widgets += [w for w in self._radio_reference_group.findChildren(QtWidgets.QPushButton) if "ROI" in w.text()]
        for widget in self._radio_dose_widgets[2:]:
            widget.setText("Draw open-beam ROI")
        self.radiography_dose_group, dose_form = form_group("Normalization and dose")
        # Preserve the existing ROI action and the signal connections on its controls.
        for widget in (self.radio_output_combo, self.dose_check, *self._radio_dose_widgets[2:], self.roi_readout):
            form.takeRow(widget)
            dose_form.addRow(widget)
        self.radio_channel_button = button("Select power TIFF tag…", self._pick_power_channel)
        dose_form.addRow(self.radio_channel_button)
        self._radio_dose_widgets.append(self.radio_channel_button)
        self.image_inspector.layout().insertWidget(3, self.radiography_dose_group)

        variants_row = self.preprocess_page.layout().itemAt(0).layout()
        self._demo_only_controls = [
            self.new_variant_button,
            self.variant_a,
            self.variant_b,
            variants_row.itemAt(0).widget(),
            variants_row.itemAt(2).widget(),
            *[
                widget
                for widget in self.preprocess_inspector.findChildren(QtWidgets.QPushButton)
                if widget.text() == "Save variant…"
            ],
        ]
        self.refresh_jobs_button = button("Refresh job status", lambda: self._poll_jobs())
        self.job_body.layout().itemAt(1).layout().insertWidget(2, self.refresh_jobs_button)
        self.live_groups.append(self.refresh_jobs_button)
        frame_row = self.image_frame_row
        self.previous_frame_button = button(
            "‹ Previous", lambda: self.frame_slider.setValue(self.frame_slider.value() - 1)
        )
        self.next_frame_button = button(
            "Next ›", lambda: self.frame_slider.setValue(self.frame_slider.value() + 1)
        )
        frame_row.addWidget(self.previous_frame_button)
        frame_row.addWidget(self.next_frame_button)
        group, form = form_group("Loading && projection angles")
        self.scientific_loading_group = group
        self.binning_y = integer(8, 1, 128)
        self.binning_x = integer(8, 1, 128)
        self.projection_stride = integer(1, 1, 10000)
        self.max_projections = integer(0, 0, 10000000)
        self.max_projections.setSpecialValueText("All")
        self.crop_edit = QtWidgets.QLineEdit()
        self.crop_edit.hide()
        self.crop_edit.setPlaceholderText("y0:y1,x0:x1  (blank = full detector)")
        self.angle_source_combo = QtWidgets.QComboBox()
        self.angle_source_combo.addItem("TIFF metadata", "metadata")
        self.angle_source_combo.addItem("Manual range", "manual")
        self.angle_source_combo.addItem("Saved checkpoint angles", "saved")
        self.angle_start = decimal(0, -36000, 36000, decimals=4)
        self.angle_stop = decimal(360, -36000, 36000, decimals=4)
        self.angle_field_combo = QtWidgets.QComboBox()
        self.angle_field_combo.addItems(
            [
                "auto",
                "SampleTheta1_VAL",
                "SampleTheta1_RVAL",
                "SampleTheta2_VAL",
                "SampleTheta2_RVAL",
                "SampleTheta3_VAL",
                "SampleTheta3_RVAL",
                "SampleTheta_VAL",
                "SampleTheta_RVAL",
                "RotationAngle",
            ]
        )
        self.angle_scale_spin = decimal(1, -1e9, 1e9, decimals=8)
        self.angle_offset_spin = decimal(0, -1e9, 1e9, decimals=8)
        self.angle_unwrap_check = QtWidgets.QCheckBox("Unwrap 360° crossings")
        self.angle_unwrap_check.toggled.connect(lambda *_: self.mark_dirty())
        self.inspect_angles_button = button(
            "Inspect projection angles…", self.inspect_projection_angles
        )
        for title, widget in (
            ("Binning Y", self.binning_y),
            ("Binning X", self.binning_x),
            ("Projection stride", self.projection_stride),
            ("Max projections", self.max_projections),
            ("Angle source", self.angle_source_combo),
            ("Metadata angle field", self.angle_field_combo),
            ("Angle scale", self.angle_scale_spin),
            ("Angle offset (°)", self.angle_offset_spin),
            ("", self.angle_unwrap_check),
            ("", self.inspect_angles_button),
            ("Angle start (°)", self.angle_start),
            ("Angle stop, exclusive (°)", self.angle_stop),
        ):
            form.addRow(title, widget)
        self.dataset_folder_button = button("Open TIFF dataset folder…", self.choose_dataset_folder)
        self.data_inspector.layout().insertWidget(1, group)
        self.data_inspector.layout().insertWidget(1, self.dataset_folder_button)
        self.include_subfolders = QtWidgets.QCheckBox("Include subfolders")
        self.include_subfolders.setToolTip("Search nested folders when opening a dataset or adding a folder.")
        self.data_inspector.layout().insertWidget(2, self.include_subfolders)
        self.refresh_directory = button("Refresh directory", self.refresh_dataset_directory)
        self.refresh_directory.setToolTip("Append newly recorded TIFFs. Existing assignments and settings are kept.")
        self.data_inspector.layout().insertWidget(3, self.refresh_directory)
        self.live_groups.extend([group, self.dataset_folder_button, self.include_subfolders])
        group, form = form_group("Reference merging")
        self.prepare_reference_combo = QtWidgets.QComboBox()
        self.prepare_reference_combo.addItems(["MAD adaptive", "MAD average", "Median", "Mean"])
        if self.reference_combo.findText("MAD average") < 0:
            self.reference_combo.addItem("MAD average")
        self.prepare_reference_combo.currentTextChanged.connect(self.reference_combo.setCurrentText)
        self.reference_combo.currentTextChanged.connect(self.prepare_reference_combo.setCurrentText)
        form.addRow("Merge method", self.prepare_reference_combo)
        form.addRow(
            label(
                "Merge white and dark reference frames; projection angles stay separate.",
                muted=True,
            )
        )
        self.reference_merge_group = group
        self.preprocess_inspector.layout().insertWidget(1, group)
        self.live_groups.append(group)
        for stage, title, units in (
            ("raw", "Pre-normalization outliers", "Detector counts · projections, white and dark"),
            ("normalized", "Normalized image outliers", "Normalized transmission"),
        ):
            group, form = form_group(title)
            enabled = QtWidgets.QCheckBox("Enable outlier replacement")
            backend = QtWidgets.QComboBox()
            backend.addItems(["auto", "scipy", "opencv", "tomopy"])
            backend.setToolTip(
                "Auto selects an available implementation. OpenCV supports kernel sizes 3 and 5; explicit backends report errors if unavailable."
            )
            size = integer(5 if stage == "raw" else 3, 3, 99)
            size.setSingleStep(2)
            threshold_kind = QtWidgets.QComboBox()
            threshold_kind.addItems(["Auto", "Manual"])
            dif = decimal(1, 0.0000001, 1e12, decimals=7)
            sigma = decimal(8 if stage == "raw" else 5, 0.000001, 1000000, decimals=6)
            # Large valid threshold ranges should not force a wide inspector.
            for numeric in (dif, sigma):
                numeric.setMinimumWidth(0)
                numeric.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            threshold_mode = QtWidgets.QComboBox()
            threshold_mode.addItems(["shared", "per_image"])
            symmetric = QtWidgets.QCheckBox("Replace bright and dark outliers")
            controls = {
                "backend": backend,
                "size": size,
                "threshold_kind": threshold_kind,
                "dif": dif,
                "threshold": sigma,
                "threshold_mode": threshold_mode,
                "symmetric": symmetric,
            }
            setattr(self, f"{stage}_filter_group", group)
            setattr(self, f"{stage}_filter_check", enabled)
            setattr(self, f"{stage}_filter_controls", controls)
            setattr(self, f"{stage}_filter_labels", {})
            form.addRow(enabled)
            form.addRow(label(units, muted=True))
            for text, widget in (
                ("Backend", backend),
                ("Kernel size", size),
                ("Threshold", threshold_kind),
                ("Manual difference", dif),
                ("Auto sigma", sigma),
                ("Auto threshold scope", threshold_mode),
                ("", symmetric),
            ):
                form.addRow(text, widget)
                getattr(self, f"{stage}_filter_labels")[widget] = form.labelForField(widget)
                signal = (
                    widget.currentTextChanged
                    if isinstance(widget, QtWidgets.QComboBox)
                    else widget.toggled
                    if isinstance(widget, QtWidgets.QCheckBox)
                    else widget.valueChanged
                )
                signal.connect(self._filter_controls_changed)
            enabled.toggled.connect(self._filter_controls_changed)
            self.preprocess_inspector.layout().insertWidget(2 if stage == "raw" else 3, group)
            self.live_groups.append(group)
        group, form = form_group("Radiography denoising")
        self.radiography_denoise_group = group
        self.radiography_denoise_method = QtWidgets.QComboBox()
        for title, key in (("None", "none"), ("BM3D · CPU", "bm3d_cpu"),
                           ("BM3D · GPU", "bm3d_gpu"), ("Non-local means", "nlm"),
                           ("Wavelet", "wavelet"), ("Total variation", "tv"),
                           ("Bilateral", "bilateral")):
            self.radiography_denoise_method.addItem(title, key)
        self.radiography_denoise_sigma_mode = QtWidgets.QComboBox()
        self.radiography_denoise_sigma_mode.addItems(["Auto", "Manual"])
        self.radiography_denoise_sigma = decimal(0.01, 0.00000001, 1e9, decimals=8)
        self.radiography_denoise_strength = decimal(1, 0.0001, 1000, decimals=4)
        self.radiography_denoise_note = label(
            "Applied to transmission before attenuation. BM3D/NLM retain texture; "
            "wavelet removes fine noise; TV favors smooth regions; bilateral preserves edges. "
            "Manual sigma is noise standard deviation in transmission units, without rescaling to 0–1.",
            muted=True,
        )
        for title, widget in (("Method", self.radiography_denoise_method),
                              ("Noise estimate", self.radiography_denoise_sigma_mode),
                              ("Sigma (transmission)", self.radiography_denoise_sigma),
                              ("Strength multiplier", self.radiography_denoise_strength)):
            widget.setMinimumWidth(0)
            widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            form.addRow(title, widget)
            signal = widget.currentIndexChanged if isinstance(widget, QtWidgets.QComboBox) else widget.valueChanged
            signal.connect(self._radiography_denoise_changed)
        form.addRow(self.radiography_denoise_note)
        self.preprocess_inspector.layout().addWidget(group)
        self.live_groups.append(group)
        self._load_radiography_denoise_capabilities()
        self.raw_filter_check.toggled.connect(self.outlier_check.setChecked)
        self.outlier_check.toggled.connect(self.raw_filter_check.setChecked)
        flow = label(
            "Raw outliers → normalization / dose → normalized outliers → rings / denoising",
            muted=True,
        )
        self.processing_flow_note = flow
        self.preprocess_inspector.layout().insertWidget(4, flow)
        self.live_groups.append(flow)
        group, form = form_group("Expert method parameters")
        self.method_parameters = QtWidgets.QPlainTextEdit("{}")
        self.method_parameters.setMaximumHeight(110)
        self.method_parameters.setPlaceholderText('{"ring": {"size": 21}, "denoise_params": {}}')
        form.addRow(self.method_parameters)
        form.addRow(
            label(
                "JSON keyword arguments for the selected scientific methods. Saved in recipes and checkpoints.",
                muted=True,
            )
        )
        self.expert_group = group
        self.expert_toggle = QtWidgets.QCheckBox("Show expert method parameters")
        self.expert_toggle.toggled.connect(
            lambda _checked: self._apply_live_state() if self._live_ready else None
        )
        self.live_groups.append(self.expert_toggle)
        self.preprocess_inspector.layout().insertWidget(5, group)
        self.live_groups.append(group)
        group, form = form_group("Open-beam dose correction")
        self.tomography_dose_check = QtWidgets.QCheckBox("Enable beam-dose normalization")
        self.tomography_dose_check.toggled.connect(self.dose_check.setChecked)
        self.dose_check.toggled.connect(self.tomography_dose_check.setChecked)
        form.addRow(self.tomography_dose_check)
        self.crop_summary = label("Full detector · crop disabled", muted=True)
        self.crop_edit.textChanged.connect(
            lambda text: self.crop_summary.setText(
                f"Native crop Y, X: {text} (exclusive maxima)" if text else "Full detector · crop disabled"
            )
        )
        self.draw_dose_roi_button = button("Set open-beam ROI…", self._edit_dose_roi)
        form.addRow(self.draw_dose_roi_button)
        self.dose_roi_summary = label("No open-beam ROI set", muted=True)
        self.dose_roi_summary.setWordWrap(True)
        form.addRow(self.dose_roi_summary)
        self.power_channel_button = button("Select power TIFF tag…", self._pick_power_channel)
        form.addRow(self.power_channel_button)
        self.power_channel_note = label("", muted=True)
        self.power_channel_note.setTextFormat(QtCore.Qt.PlainText)
        self.power_channel_note.setWordWrap(True)
        form.addRow(self.power_channel_note)
        form.addRow(
            label(
                "Placed on normalized transmission before dose correction. Scrub all "
                "projections to keep it in open beam. Prepared (cropped, binned) pixels.",
                muted=True,
            )
        )
        self.dose_group = group
        from .radiography_process import WhiteAlignmentControls
        self.white_alignment_group = WhiteAlignmentControls(tomography=True)
        self.white_alignment_check = self.white_alignment_group.enabled_check
        alignment_form = self.white_alignment_group.layout()
        self.alignment_projection = integer(0, 0, 999999)
        alignment_form.addRow("Projection index", self.alignment_projection)
        self.white_alignment_result = label("", muted=True)
        self.white_alignment_result.setWordWrap(True)
        alignment_form.addRow(self.white_alignment_result)
        self.live_groups.append(self.white_alignment_group)
        self.white_alignment_group.changed.connect(self._white_alignment_changed)
        self.alignment_projection.valueChanged.connect(self._white_alignment_changed)
        from .detector_crop import DetectorBounds

        self.tomography_crop_group, crop_form = form_group("Detector crop")
        self.crop_frame = integer(0, 0, 999999)
        self.crop_frame.setToolTip("Browse all source projections, ignoring stride and projection limits.")
        self.crop_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.crop_slider.setAccessibleName("Browse native detector projections")
        self.crop_frame.valueChanged.connect(self.crop_slider.setValue)
        self.crop_slider.valueChanged.connect(self.crop_frame.setValue)
        crop_form.addRow("Source projection", self.crop_frame)
        crop_form.addRow(self.crop_slider)
        crop_form.addRow(label(
            "Drag the rectangle or enter native pixel bounds. Start is included, stop is excluded.",
            muted=True,
        ))
        self.crop_bounds = DetectorBounds()
        crop_form.addRow(self.crop_bounds)
        self.apply_tomo_crop = button("Apply crop", lambda: self.prepare_review.apply_crop(), primary=True)
        self.reset_tomo_crop = button("Full detector", lambda: self.prepare_review.reset_crop())
        for control in (self.apply_tomo_crop, self.reset_tomo_crop, self.crop_summary):
            crop_form.addRow(control)
        self.live_groups.append(self.tomography_crop_group)
        self.normalization_note = label("White-field normalization", muted=True)
        self.live_groups.append(self.normalization_note)
        self.legacy_operations_group = self.outlier_check.parentWidget()
        self.preprocess_inspector.layout().insertWidget(2, group)
        self.live_groups.append(group)

        group, form = form_group("Workspace / checkpoints")
        self.tomography_storage = group
        from .processing_resources import ProcessingResources
        self.processing_resources = ProcessingResources(self)
        self.data_inspector.layout().insertWidget(5, self.processing_resources)
        self.output_edit = QtWidgets.QLineEdit(str(self._new_run_directory()))
        form.addRow("Run directory", self.output_edit)
        form.addRow(button("Choose output folder…", self.choose_output_folder,
                           tip="Choose where to save processed data and checkpoints."))
        self.storage_button = button("Estimate checkpoint storage…", self.estimate_checkpoint_storage)
        form.addRow(self.storage_button)
        self.reopen_checkpoints_button = button("Reopen checkpoints…", self.choose_checkpoint)
        form.addRow(self.reopen_checkpoints_button)
        form.addRow(
            label(
                "Preparation writes lossless checkpoints; source TIFFs remain unchanged.",
                muted=True,
            )
        )
        self.data_inspector.layout().insertWidget(6, group)
        self.live_groups.append(group)

        group, form = form_group("Save full scan")
        form.addRow(
            label(
                "Reuse completed steps, process any missing views and save transmission "
                "and attenuation (−log transmission) for Review and Geometry.",
                muted=True,
            )
        )
        self.prepare_target_combo = QtWidgets.QComboBox()
        self.prepare_target_combo.addItems(["Local", "Cluster"])
        form.addRow("Prepare on", self.prepare_target_combo)
        self.processing_resources.target.currentIndexChanged.connect(self.prepare_target_combo.setCurrentIndex)
        self.processing_resources.target.currentIndexChanged.connect(self.processing_resources.update_estimate)
        self.prepare_target_combo.currentIndexChanged.connect(self.processing_resources.target.setCurrentIndex)
        self.prepare_cpu_spin = integer(self.cpu_spin.value(), 1, 1024)
        self.prepare_memory_spin = integer(self.memory_spin.value(), 1, 100000)
        for source, mirror in (
            (self.cpu_spin, self.prepare_cpu_spin),
            (self.memory_spin, self.prepare_memory_spin),
        ):
            source.valueChanged.connect(mirror.setValue)
            mirror.valueChanged.connect(source.setValue)
        form.addRow("CPU budget", self.prepare_cpu_spin)
        form.addRow("Memory budget (GiB)", self.prepare_memory_spin)
        self.prepare_gpu_spin = integer(0, 0, 64)
        form.addRow("Preparation GPUs (optional)", self.prepare_gpu_spin)
        self.prepare_budget_note = label(
            "Local budgets are capped by this process allocation; cluster jobs request these budgets. Reserving GPUs does not accelerate CPU methods.",
            muted=True,
        )
        form.addRow(self.prepare_budget_note)
        self._prepare_resource_form = form
        for control in (self.prepare_cpu_spin, self.prepare_memory_spin, self.prepare_gpu_spin):
            control.valueChanged.connect(self._update_prepare_budget_note)
        self.prepare_target_combo.currentTextChanged.connect(self._update_prepare_budget_note)
        self.prepare_target_combo.currentTextChanged.connect(self._update_ring_capabilities)
        self.ring_combo.currentTextChanged.connect(self._update_prepare_budget_note)
        self.denoise_combo.currentTextChanged.connect(self._update_prepare_budget_note)
        self.prepare_button = button(
            "Normalize && preprocess", self.prepare_real_dataset, primary=True
        )
        self.final_folder_button = button("Choose cache output folder…", self.choose_output_folder)
        self.preprocess_view.addItems(["Attenuation", "Attenuation sinogram"])
        self.preparation_action_group = group
        self.preprocess_inspector.layout().addWidget(group)
        self.live_groups.append(group)

        self.reduce_button = button("Process dataset", self.run_radiography, primary=True)
        self.image_inspector.layout().insertWidget(1, self.reduce_button)
        self.radiography_export_button = button(
            "Export reduction products…", self.export_radiography
        )
        self.review_tabs.add_batch_button(self.radiography_export_button)
        self.reconstruct_rows_button = button(
            "Reconstruct top / middle / bottom",
            self.preview_geometry,
            primary=True,
        )
        self.motion_button = button("Track cylinder…", self._track_motion)
        self.motion_button.setToolTip(
            "Experimental lateral translation only. Requires a rigid cylinder, "
            "visible edges and an ordered scan spanning at least 180°."
        )
        self.rigid_button = button("Fit 3D motion…", self._fit_rigid_motion,
                                   tip="Fit shifts, angle, pitch and roll for any rigid object.")
        self.rigid_note = label("", muted=True)
        self.rigid_note.setWordWrap(True)
        self.rigid_clear = button("Disable rigid alignment", self._clear_rigid_motion)
        self.rigid_export = button("Export TomoCuPy HDF5…", self._export_registered)
        self.geometry_inspector.layout().removeWidget(self.geometry_state)
        self.geometry_inspector.layout().insertWidget(1, self.geometry_state)
        self.geometry_inspector.layout().insertWidget(2, self.rigid_note)
        self.geometry_inspector.layout().insertWidget(3, self.rigid_export)
        self._cylinder_selection = None
        self.running_slices_button = button("View saved slices…", self._show_running_slices)
        self.open_postprocessed_result_button = button("Open postprocessed result", self._open_postprocessed_result)
        self.open_postprocessed_result_button.hide()
        self.checkpoint_info = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.checkpoint_info)
        row.setContentsMargins(0, 0, 0, 0)
        self.checkpoint_count = label("")
        self.checkpoint_path = QtWidgets.QLineEdit()
        self.checkpoint_path.setReadOnly(True)
        self.checkpoint_path.setAccessibleName("Reconstruction checkpoint folder")
        self.checkpoint_path.setToolTip("Copy this folder path to locate the saved Zarr chunks.")
        row.addWidget(self.checkpoint_count)
        row.addWidget(self.checkpoint_path, 1)
        self.job_body.layout().insertWidget(2, self.checkpoint_info)
        self.checkpoint_info.hide()
        self.job_body.layout().itemAt(1).layout().insertWidget(2, self.running_slices_button)
        self.job_body.layout().itemAt(1).layout().insertWidget(2, self.open_postprocessed_result_button)

        group, form = form_group("Scheduler / executable")
        self.scheduler_group = group
        self._advanced_resources = self.resource_panel.parentWidget()
        self._scheduler_budget = QtWidgets.QVBoxLayout()
        self.cluster_resources = ClusterResourceControls(self)
        self.cluster_resources.set_selection(None)
        self.partition_edit = self.cluster_resources.partition.lineEdit()
        self.account_edit = QtWidgets.QLineEdit()
        self.python_edit = QtWidgets.QLineEdit(sys.executable)
        for title, widget in (
            ("Partition", self.cluster_resources.partition),
            ("GPU types", self.cluster_resources.gpu_menu),
            ("Account (optional)", self.account_edit),
            ("Python executable", self.python_edit),
        ):
            form.addRow(title, widget)
        self.email_check, self.email_edit = self._add_email_controls(form)
        self.auto_retry_check = QtWidgets.QCheckBox("Auto-retry new reconstructions twice")
        self.auto_retry_check.setToolTip(
            "While this workspace stays open, retry node failures on other nodes and "
            "double the time limit after a timeout (6 h max on mit_normal_gpu, 48 h on mit_preemptable). "
            "Applies to new submissions and manual resumes. Uncheck to disarm GUI-managed retries."
        )
        self.auto_retry_check.toggled.connect(lambda enabled: None if enabled else self._auto_retries.clear())
        form.addRow(self.auto_retry_check)
        self.background_retry_check = QtWidgets.QCheckBox("Keep retries active after closing (ORCD)")
        self.background_retry_check.setEnabled(False)
        self.background_retry_check.setToolTip(
            "Submit a small mit_normal CPU job after each attempt to check its outcome. "
            "Changing this option affects future submissions only. Cancel the recovery "
            "job shown in Jobs / Activity to disarm it."
        )
        self.auto_retry_check.toggled.connect(self.background_retry_check.setEnabled)
        form.addRow(self.background_retry_check)
        form.insertRow(2, self._scheduler_budget)
        self.cluster_note = label("", muted=True)
        self._availability_task = None
        self.availability_dialog = GPUAvailabilityDialog(self)
        self.availability_dialog.refresh.clicked.connect(self._check_gpu_availability)
        self.gpu_availability = button("GPU availability…", self._check_gpu_availability)
        self.cluster_refresh = button("Refresh partitions and GPUs", self._discover_cluster_resources)
        form.addRow(self.cluster_note)
        form.addRow(self.gpu_availability)
        form.addRow(self.cluster_refresh)
        self.cluster_resources.changed.connect(self._cluster_selection_changed)
        self.prepare_partition = self._partition_selector()
        self.partition_edit.textChanged.connect(self.prepare_partition.setEditText)
        self.prepare_partition.currentTextChanged.connect(self.partition_edit.setText)
        self._prepare_resource_form.addRow("Partition", self.prepare_partition)
        refresh = button("Refresh partitions", self._discover_cluster_resources)
        self._prepare_resource_form.addRow(refresh)
        self.prepare_cluster_controls = [
            self.prepare_partition, self._prepare_resource_form.labelForField(self.prepare_partition), refresh,
        ]
        self.prepare_target_combo.currentTextChanged.connect(self._maybe_discover_cluster)
        for title, source in (
            ("Walltime", self.walltime_edit),
            ("Account (optional)", self.account_edit),
            ("Python executable", self.python_edit),
        ):
            mirror = QtWidgets.QLineEdit(source.text())
            source.textChanged.connect(mirror.setText)
            mirror.textChanged.connect(source.setText)
            self._prepare_resource_form.addRow(title, mirror)
            self.prepare_cluster_controls.extend(
                [mirror, self._prepare_resource_form.labelForField(mirror)]
            )
        self.prepare_email_check, self.prepare_email_edit = self._shared_email_controls(self._prepare_resource_form)
        self.prepare_cluster_controls.extend([self.prepare_email_check, self.prepare_email_edit])

        self._update_prepare_budget_note()
        self.run_inspector.layout().insertWidget(2, group)
        self.live_groups.append(group)
        form = self.output_volume_form
        self.iteration_spin = integer(20, 1, 100000)
        self.chunk_spin = integer(16, 1, 10000000)
        self.padding_spin = integer(4, 0, 10000)
        self.full_height_check = QtWidgets.QCheckBox("Full detector height")
        self.full_height_check.setChecked(True)
        self.z_start_spin = integer(0, 0, 10000000)
        self.z_stop_spin = integer(1, 1, 10000000)
        self.full_height_check.toggled.connect(self._reconstruction_depth_changed)
        self.z_start_spin.valueChanged.connect(self._reconstruction_depth_changed)
        self.z_stop_spin.valueChanged.connect(self._reconstruction_depth_changed)
        form.addRow(self.full_height_check)
        form.addRow("First output z slice", self.z_start_spin)
        form.addRow("Stop z slice (exclusive)", self.z_stop_spin)
        self.recon_output_crop_button = button("Select output crop…", self._edit_reconstruction_crop)
        form.addRow(self.recon_output_crop_button)
        form = self.solver_form
        self.backend_hint = label("Full volumes use LEAP. TomoPy is available for slice tuning. "
                                  "TomoCuPy requires external reconstruction.", muted=True)
        form.addRow(self.backend_hint)
        self.tv_enabled = QtWidgets.QCheckBox("Total variation (TV)")
        self.tv_beta_spin = decimal(100, 0.0000001, 1000000, decimals=7, step=0.001)
        self.tv_delta_spin = decimal(0.01, 0.0000001, 1000, decimals=7, step=0.001)
        self.preconditioner_combo = combo(PRECONDITIONERS)
        for control, tip in (
            (self.iteration_spin, ITERATIONS_TIP), (self.padding_spin, PADDING_TIP),
            (self.preconditioner_combo, PRECONDITIONER_TIP), (self.tv_enabled, TV_TIP),
            (self.tv_beta_spin, TV_BETA_TIP), (self.tv_delta_spin, TV_DELTA_TIP),
        ):
            control.setToolTip(tip)
        self.preconditioner_combo.currentTextChanged.connect(
            lambda value: self._run_preconditioner_changed(value)
        )
        self._bind(self.iteration_spin, "reconstruction", "num_iter")
        form.addRow("Iterations after FBP", self.iteration_spin)
        form.addRow("Preconditioner", self.preconditioner_combo)
        self.reference_weights = QtWidgets.QCheckBox("Use reference noise (experimental)")
        self.reference_weights.setToolTip(
            "Off uses LEAP transmission weights. On estimates a noise ratio from at least "
            "three matching whites and darks each. Assumes averaged references."
        )
        self.reference_weights.clicked.connect(self._choose_reference_weights)
        form.addRow("RWLS weights", self.reference_weights)
        form.addRow(self.tv_enabled)
        form.addRow("TV beta", self.tv_beta_spin)
        form.addRow("TV delta", self.tv_delta_spin)
        group, form = form_group("Chunking and memory")
        self._bind(self.chunk_spin, "reconstruction", "chunk_size")
        self._bind(self.padding_spin, "reconstruction", "pad_each")
        self.chunk_mode_combo = QtWidgets.QComboBox()
        for title, mode in (("Independent", "independent"), ("Grouped", "grouped"), ("Global", "global")):
            self.chunk_mode_combo.addItem(title, mode)
        form.addRow("Iterative solve", self.chunk_mode_combo)
        self.chunk_mode_label = form.labelForField(self.chunk_mode_combo)
        self.chunk_mode_note = label("", muted=True)
        form.addRow(self.chunk_mode_note)
        self.chunk_mode_combo.currentIndexChanged.connect(self._chunk_mode_changed)
        self.chunk_spin.setToolTip("Each completed chunk is saved. Resume repeats only unfinished or invalid chunks.")
        self.chunk_summary = label("")
        form.addRow(self.chunk_summary)
        form.addRow("Slices per chunk", self.chunk_spin)
        self.chunk_size_label = form.labelForField(self.chunk_spin)
        form.addRow("Padding per side", self.padding_spin)
        self.cluster_vram_spin = decimal(0, 0, 1024, decimals=1, suffix=" GiB")
        self.cluster_vram_spin.setSpecialValueText("Auto")
        self.cluster_vram_spin.setToolTip(
            "Auto uses the smallest eligible GPU's estimated capacity. "
            "Enter a per-GPU budget to override it, or set zero to restore Auto."
        )
        form.addRow("VRAM per GPU (GiB)", self.cluster_vram_spin)
        self.cluster_vram_label = form.labelForField(self.cluster_vram_spin)
        self.slab_rate_spin = decimal(0, 0, 86400, decimals=3, suffix=" s")
        self.slab_rate_spin.setSpecialValueText("Auto from tuning")
        self.slab_rate_spin.setToolTip(
            "Overrides the promoted tuning estimate. Divide a representative block's elapsed seconds by its saved slice count, "
            "using this method, geometry, padding and target GPU."
        )
        form.addRow("Seconds per slice (optional)", self.slab_rate_spin)
        self.slab_plan_note = label("", muted=True)
        self.apply_slab_suggestion = button("Use suggested chunk size", self._use_suggested_slab)
        self.use_full_depth = button("Use one chunk", self._use_full_depth,
                                     tip="Set the entire selected depth as one chunk. Check the peak RAM and GPU estimates before running.")
        self.apply_ram_suggestion = button("Use recommended RAM", self._use_recommended_ram)
        self.refresh_gpu_memory = button("Refresh local GPU memory", self._refresh_gpu_memory)
        self.refresh_gpu_memory.setToolTip("Recheck free GPU memory for the block size estimate.")
        form.addRow(self.apply_slab_suggestion)
        form.addRow(self.use_full_depth)
        form.addRow(self.apply_ram_suggestion)
        form.addRow(self.refresh_gpu_memory)
        self._local_vram_bytes = None
        self._local_vram_checked = False
        self._slab_suggestion = None
        self._slab_timing_key = None
        for control in (self.chunk_spin, self.padding_spin, self.memory_spin,
                        self.iteration_spin, self.slab_rate_spin):
            control.valueChanged.connect(self._refresh_slab_plan)
        self.walltime_edit.textChanged.connect(self._refresh_slab_plan)
        self.cluster_vram_spin.valueChanged.connect(self._cluster_vram_changed)
        self._build_run_plan(group)
        self.capability_note = label("Checking installed backends…", muted=True)
        self.solver_form.addRow(self.capability_note)

        self.live_status = label("Select TIFF data to begin", muted=True)
        # File names and iteration notices must never change the window geometry.
        self.live_status.setTextFormat(QtCore.Qt.PlainText)
        self.live_status.setWordWrap(False)
        self.live_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.live_progress = StageProgressBar()
        self.live_progress.setRange(0, 100)
        self.cancel_live_button = button("Cancel operation", self.cancel_live_operation)
        self.cancel_live_button.setEnabled(False)
        # One status line: the window status bar, with progress and cancel beside
        # it. A second row under the stage tabs only repeated the same text.
        self.live_progress.setMaximumWidth(180)
        self.live_progress.setMaximumHeight(18)
        # The base status label still records non-live messages (e.g. demo mode);
        # show it only when there is no live status to display.
        self.status.hide()
        self.status.setVisible(False)
        self.statusBar().removeWidget(self.status)
        self.statusBar().insertPermanentWidget(0, self.live_status, 1)
        self.statusBar().addPermanentWidget(self.live_progress)
        self.statusBar().addPermanentWidget(self.cancel_live_button)
        for control, tip in (
            (self.dataset_folder_button, "Detect sample and reference TIFFs in a folder."),
            (self.radio_crop_button, "Apply one detector crop to samples and references."),
            (self.radio_grouping, "Group repeated exposures by name and scan UID, by name, or all together."),
            (self.radio_output_combo, "Auto uses transmission when white fields are present."),
            (self.compare_check, "Choose two images to compare side by side."),
            (self.link_zoom_check, "Link pan and zoom on matching detector grids."),
            (self.projection_stride, "Use every Nth projection."),
            (self.max_projections, "Limit the number of selected projections."),
            (self.inspect_angles_button, "Check angle coverage and select the rotation field."),
            (self.apply_tomo_crop, "Apply before binning, reference merging and outlier filtering."),
            (self.storage_button, "Estimate disk space for checkpoints and the volume."),
            (self.reopen_checkpoints_button, "Open an existing tomography run directory."),
            (self.draw_dose_roi_button, "Choose an open-beam region on transmission."),
            (self.cluster_refresh, "Refresh Slurm partitions and GPU types."),
            (self.recon_output_crop_button, "Limit the saved volume in X and Y."),
            (self.apply_slab_suggestion, "Set the slice count per reconstruction block."),
            (self.apply_ram_suggestion, "Use the estimated RAM for this reconstruction."),
            (self.running_slices_button, "Inspect slices from completed blocks."),
            (self.cancel_live_button, "Stop the foreground operation at a safe point."),
            (self.live_progress, _PROGRESS_NOTE),
            (self.jobs_toggle, "Show or hide job details and the activity log."),
        ):
            control.setToolTip(tip)
        for control in self._radio_dose_widgets[2:]:
            control.setToolTip("Choose an open-beam region on transmission.")
        self._demo_texts = {
            widget: widget.text()
            for widget in (
                self.method_preview_button,
                self.estimate_button,
                self.create_trial_button,
                self.simulate_button,
                self.uncorrected_check,
                self.jobs_toggle,
                self.stop_button,
                self.resume_button,
            )
        }
        # Keep explicit references. Traversing every nested Qt label can
        # include transient children of the viewer and plot controls.
        notes = {
            self.image_workflow_note: "Process dataset calculates reference, transmission and attenuation products.",
            self.preparation_help: "Prepare dataset runs the selected preprocessing and saves lossless checkpoints.",
            self.run_help: "Run reconstruction explicitly launches the selected local process or Slurm job.",
            self.results_help: "Completed checkpoint volumes are read lazily for orthogonal slice browsing.",
            self.trial_help: "Each trial reconstructs and saves the selected three processed detector rows.",
            self.volume_dimensions_note: "Volume sampling follows the prepared detector dimensions",
        }
        self._live_notes = {widget: (widget.text(), text) for widget, text in notes.items()}
        for widget in (
            self.binning_x,
            self.binning_y,
            self.projection_stride,
            self.max_projections,
            self.angle_start,
            self.angle_stop,
            self.angle_scale_spin,
            self.angle_offset_spin,
            self.tv_beta_spin,
            self.tv_delta_spin,
        ):
            widget.valueChanged.connect(lambda *_: self.mark_dirty())
        for widget in (
            self.crop_edit,
            self.output_edit,
            self.partition_edit,
            self.account_edit,
            self.python_edit,
        ):
            widget.textEdited.connect(lambda *_: self.mark_dirty())
        self.method_parameters.textChanged.connect(self.mark_dirty)
        self.method_parameters.textChanged.connect(
            lambda: self._apply_live_state() if self._live_ready and not self._updating else None
        )
        self.binning_x.valueChanged.connect(self._invalidate_dose_roi)
        self.binning_y.valueChanged.connect(self._invalidate_dose_roi)
        self.crop_edit.textChanged.connect(self._invalidate_dose_roi)
        self.angle_source_combo.currentIndexChanged.connect(lambda *_: self.mark_dirty())
        self.angle_source_combo.currentIndexChanged.connect(
            lambda *_: self._apply_live_state() if self._live_ready and not self._updating else None
        )
        self.angle_field_combo.currentTextChanged.connect(lambda *_: self.mark_dirty())
        for widget in (
            self.gpu_spin,
            self.roll_spin,
            self.binning_x,
            self.binning_y,
            self.projection_stride,
            self.max_projections,
            self.angle_start,
            self.angle_stop,
            self.angle_scale_spin,
            self.angle_offset_spin,
        ):
            widget.valueChanged.connect(
                lambda *_: (
                    self._apply_live_state() if self._live_ready and not self._updating else None
                )
            )
        for widget in (self.angle_unwrap_check, self.tomography_dose_check):
            widget.toggled.connect(
                lambda *_: (
                    self._apply_live_state() if self._live_ready and not self._updating else None
                )
            )
        self.crop_edit.textChanged.connect(
            lambda *_: self._apply_live_state() if self._live_ready and not self._updating else None
        )
        self.angle_field_combo.currentTextChanged.connect(
            lambda *_: self._apply_live_state() if self._live_ready and not self._updating else None
        )
        self.tv_enabled.toggled.connect(lambda *_: self.mark_dirty())
        self.method_combo.currentTextChanged.connect(
            lambda *_: self._apply_live_state() if self._live_ready and not self._updating else None
        )
        self.tv_enabled.toggled.connect(
            lambda *_: self._apply_live_state() if self._live_ready and not self._updating else None
        )
        for box in (
            self.ring_combo,
            self.denoise_combo,
            self.reference_combo,
            self.correction_combo,
        ):
            box.currentTextChanged.connect(
                lambda *_: (
                    self._apply_live_state() if self._live_ready and not self._updating else None
                )
            )

    def _radio_output_changed(self, *_args):
        if self._live_ready and not self._updating:
            pipeline = self.session["pipeline"]
            if self.sender() is self.radio_output_combo:
                self.radiography_process.invalidate("alignment")
            pipeline["radiography_output"] = self.radio_output_combo.currentText()
            pipeline["merge_all_samples"] = self.radio_grouping.currentData() == "all"
            pipeline["combine_matching_scans"] = self.radio_grouping.currentData() == "name"
            pipeline["radiography_alignment"] = self.radiography_process.alignment.settings()
            pipeline["save_reduction_checkpoint"] = self.radio_save_checkpoint.isChecked()
            self.mark_dirty()
            self._apply_live_state()

    def _radio_normalizes(self):
        return normalize_radiographs(self.radio_output_combo.currentText(), self.session["sources"]["white"])

    def _load_radiography_denoise_capabilities(self):
        try:
            from neutron_imaging_tools.denoising import denoising_capabilities
            capabilities = denoising_capabilities()
        except (ImportError, AttributeError) as exc:
            capabilities = {key: {"available": False, "reason": str(exc)}
                            for key in ("bm3d_cpu", "bm3d_gpu", "nlm", "wavelet", "tv", "bilateral")}
        for index in range(1, self.radiography_denoise_method.count()):
            key = self.radiography_denoise_method.itemData(index)
            record = capabilities.get(key, {})
            item = self.radiography_denoise_method.model().item(index)
            item.setEnabled(bool(record.get("available", False)))
            item.setToolTip(record.get("reason") or record.get("dependency_reason") or key)

    def _radiography_denoise_changed(self, *_args):
        manual = self.radiography_denoise_sigma_mode.currentText() == "Manual"
        enabled = self.radiography_denoise_method.currentData() != "none"
        self.radiography_denoise_sigma_mode.setEnabled(enabled)
        self.radiography_denoise_strength.setEnabled(enabled)
        self.radiography_denoise_sigma.setEnabled(manual and enabled)
        if self._updating:
            return
        self.session["pipeline"]["radiography_denoise"] = {
            "method": self.radiography_denoise_method.currentData(),
            "sigma": self.radiography_denoise_sigma.value() if manual else "auto",
            "manual_sigma": self.radiography_denoise_sigma.value(),
            "strength": self.radiography_denoise_strength.value(),
        }
        self.mark_dirty()
        if self._live_ready:
            self._collapse_off_steps()
            if self.mode == "Radiography" and self.stage == "Process":
                self.radiography_process.sync_settings()
                self.radiography_process.settings_changed()

    def _radiography_denoise_settings(self, expert):
        method = self.radiography_denoise_method.currentData()
        item = self.radiography_denoise_method.model().item(self.radiography_denoise_method.currentIndex())
        if method != "none" and not item.isEnabled():
            raise ValueError("Selected radiography denoiser is unavailable: " + item.toolTip())
        if method == "none":
            return method, None
        params = deepcopy(expert.get("denoise_params", {}))
        params.setdefault("sigma", self.radiography_denoise_sigma.value()
                          if self.radiography_denoise_sigma_mode.currentText() == "Manual" else "auto")
        params.setdefault("strength", self.radiography_denoise_strength.value())
        return method, params

    def _white_alignment_changed(self, *_args):
        if self._updating:
            return
        settings = self.white_alignment_group.settings()
        enabled = settings.pop("enabled")
        settings.update(projection_index=self.alignment_projection.value(),
                        shift_mode="affine" if settings["tilt"] else "fourier")
        if settings["method"] == "defect_minimum" and not settings["tilt"]:
            settings.pop("tilt")
        self.session["pipeline"].update(white_alignment_enabled=enabled, white_alignment_text=json.dumps(settings))
        self.mark_dirty()
        if self._live_ready:
            self._apply_live_state()

    def _filter_controls_changed(self, *_args):
        if self._updating:
            return
        for stage in ("raw", "normalized"):
            controls = getattr(self, f"{stage}_filter_controls")
            enabled = getattr(self, f"{stage}_filter_check").isChecked()
            manual = controls["threshold_kind"].currentText() == "Manual"
            for key, widget in controls.items():
                widget.setEnabled(
                    enabled
                    and (
                        manual
                        if key == "dif"
                        else not manual
                        if key in ("threshold", "threshold_mode")
                        else True
                    )
                )
                widget.setVisible(enabled)
                row_label = getattr(self, f"{stage}_filter_labels").get(widget)
                if row_label is not None:
                    row_label.setVisible(enabled)
            config = self.session["pipeline"].setdefault(f"{stage}_filter", {})
            config.update(self._filter_control_settings(stage))
        self.mark_dirty()
        if self._live_ready:
            self._apply_live_state()
            self.radiography_process.settings_changed()

    def _filter_control_settings(self, stage):
        controls = getattr(self, f"{stage}_filter_controls")
        manual = controls["threshold_kind"].currentText() == "Manual"
        return {
            "enabled": getattr(self, f"{stage}_filter_check").isChecked(),
            "backend": controls["backend"].currentText(),
            "size": controls["size"].value(),
            "dif": controls["dif"].value() if manual else "auto",
            "threshold": controls["threshold"].value(),
            "threshold_mode": controls["threshold_mode"].currentText(),
            "symmetric": controls["symmetric"].isChecked(),
        }

    def _load_filter_controls(self):
        previous_updating = self._updating
        self._updating = True
        pipeline = self.session["pipeline"]
        alignment = (self.session.get("scientific_recipe") or {}).get("preparation", {}).get("white_alignment")
        text = pipeline.get("white_alignment_text")
        settings = json.loads(text) if text else alignment or {"method": "grid"}
        settings.setdefault("method", "defect_minimum")
        self.white_alignment_group.restore(dict(settings, enabled=pipeline.get(
            "white_alignment_enabled", alignment is not None)))
        with QtCore.QSignalBlocker(self.alignment_projection):
            self.alignment_projection.setValue(settings.get("projection_index", 0))
        for stage in ("raw", "normalized"):
            config = pipeline.get(f"{stage}_filter", {})
            enabled = (
                bool(pipeline.get("outliers"))
                if stage == "raw"
                else bool(config.get("enabled", False))
            )
            getattr(self, f"{stage}_filter_check").setChecked(enabled)
            controls = getattr(self, f"{stage}_filter_controls")
            controls["backend"].setCurrentText(config.get("backend", "auto"))
            controls["size"].setValue(config.get("size", 5 if stage == "raw" else 3))
            dif = config.get("dif", "auto")
            manual = dif != "auto"
            controls["threshold_kind"].setCurrentText("Manual" if manual else "Auto")
            controls["dif"].setValue(float(dif) if manual else 1)
            controls["threshold"].setValue(config.get("threshold", 8 if stage == "raw" else 5))
            controls["threshold_mode"].setCurrentText(config.get("threshold_mode", "shared"))
            controls["symmetric"].setChecked(bool(config.get("symmetric", True)))
            for key, widget in controls.items():
                widget.setEnabled(
                    enabled
                    and (
                        manual
                        if key == "dif"
                        else not manual
                        if key in ("threshold", "threshold_mode")
                        else True
                    )
                )
                widget.setVisible(enabled)
                row_label = getattr(self, f"{stage}_filter_labels").get(widget)
                if row_label is not None:
                    row_label.setVisible(enabled)
        self._updating = previous_updating

    def _invalidate_dose_roi(self, *_args):
        if self._updating or not self._live_ready:
            return
        self._dose_roi_loading = self._dose_roi_active_loading = None
        self._dose_roi_preview = None
        self._dose_roi_recipe = None
        self._roi_generation += 1
        self._roi_pending_index = None
        if self._dose_roi_frame == "processed":
            self._dose_roi_frame = None
            self.session["display"].pop("roi", None)
            self.roi_readout.setText("Crop or binning changed: draw a new ROI.")

    @staticmethod
    def _roi_loading_signature(loading):
        return {key: deepcopy(loading.get(key)) for key in ("binning", "crop")}

    def _load_sampling_controls(self, options):
        by, bx = options.get("binning", (8, 8))
        self.binning_y.setValue(by)
        self.binning_x.setValue(bx)
        self.projection_stride.setValue(options.get("projection_stride", 1))
        self.max_projections.setValue(options.get("max_projections") or 0)
        crop = options.get("crop")
        self.crop_edit.setText(f"{crop[0]}:{crop[1]},{crop[2]}:{crop[3]}" if crop else "")

    def _load_solver_controls(self, reconstruction):
        self.iteration_spin.setValue(reconstruction.get("num_iter", 20))
        preconditioner = reconstruction.get("preconditioner", "SQS") or "NONE"
        self.preconditioner_combo.setCurrentText(
            "None" if preconditioner == "NONE" else preconditioner
        )
        self.chunk_spin.setValue(reconstruction.get("chunk_size", 16))
        self.chunk_mode_combo.setCurrentIndex(max(0, self.chunk_mode_combo.findData(
            reconstruction.get("chunk_mode", "independent")
        )))
        self.padding_spin.setValue(reconstruction.get("pad_each", 4))
        depth = reconstruction.get("z_range")
        self.full_height_check.setChecked(depth is None)
        self.z_start_spin.setValue(depth[0] if depth else 0)
        self.z_stop_spin.setValue(
            depth[1] if depth else self._dataset.shape[1] if self._dataset is not None else 1
        )
        regularization = reconstruction.get("regularization", {})
        self.tv_enabled.setChecked(
            bool(regularization) or reconstruction.get("method") == "RWLS + TV"
        )
        self.tv_beta_spin.setValue(regularization.get("beta", 100))
        self.tv_delta_spin.setValue(regularization.get("delta", 0.01))

    def _load_live_options(self):
        previous_updating = self._updating
        self._updating = True
        display = self.session["display"]
        self.radiography_viewer.restore(display)
        self.link_zoom_check.setChecked(display.get("radiography_link_zoom", True) is True)
        options = self.session.get("loading_options", {})
        self._load_sampling_controls(options)
        source = options.get("angle_source", "saved" if self.session.get("saved_angles_deg") else "metadata")
        if source == "saved" and not self.session.get("saved_angles_deg"):
            source = "metadata"
        self.angle_source_combo.setCurrentIndex(max(0, self.angle_source_combo.findData(source)))
        angles = options.get("manual_angles", {})
        self.angle_start.setValue(angles.get("start", 0))
        self.angle_stop.setValue(angles.get("stop", 360))
        angle_key = options.get("angle_key", "auto")
        if self.angle_field_combo.findText(angle_key) < 0:
            self.angle_field_combo.addItem(angle_key)
        self.angle_field_combo.setCurrentText(angle_key)
        self.angle_scale_spin.setValue(options.get("angle_scale", 1))
        self.angle_offset_spin.setValue(options.get("angle_offset_deg", 0))
        self.angle_unwrap_check.setChecked(options.get("angle_unwrap", False))
        output = options.get("output_dir") or self.session.get("run_dir") or self.session.get("workspace_dir")
        if output:
            self.output_edit.setText(output)
        self.processing_resources.restore(self.session.get("processing_resources", [0,0,0,0,0,1]))
        self.prepare_target_combo.setCurrentText(self.session.get("prepare_target", "Local"))
        self.prepare_gpu_spin.setValue(self.session.get("prepare_gpus", 0))
        self._update_prepare_budget_note()
        resources = self.session["reconstruction"]
        self.cluster_resources.set_selection(
            resources.get("partition"), resources.get("gpu_types", ())
        )
        self.account_edit.setText(resources.get("account") or "")
        self.python_edit.setText(resources.get("python") or sys.executable)
        roi_state = self.session.get("dose_roi_state", {})
        if roi_state:
            self._dose_roi_frame = roi_state.get("frame")
            self._dose_roi_loading = deepcopy(roi_state.get("loading"))
        trial = self.session.get("trial_settings", {})
        self.trial_backend.setCurrentText(trial.get("backend", self.trial_backend.currentText()))
        self.trial_method.setCurrentText(trial.get("method", self.trial_method.currentText()))
        self._load_radiography_controls()
        reconstruction = self.session["reconstruction"]
        self.cluster_vram_spin.setValue(reconstruction.get("cluster_vram_gib", 0))
        self._load_solver_controls(reconstruction)
        self._updating = previous_updating

    def _load_radiography_controls(self):
        pipeline = self.session["pipeline"]
        self.radio_output_combo.setCurrentText(pipeline.get("radiography_output", RADIOGRAPHY_OUTPUTS[0]))
        grouping = ("all" if pipeline.get("merge_all_samples") else
                    "name" if pipeline.get("combine_matching_scans") else "uid")
        self.radio_grouping.setCurrentIndex(self.radio_grouping.findData(grouping))
        self.radiography_process.alignment.restore(pipeline.get("radiography_alignment", {}))
        self.radio_save_checkpoint.setChecked(pipeline.get("save_reduction_checkpoint", False))
        denoise = pipeline.get("radiography_denoise", {})
        index = self.radiography_denoise_method.findData(denoise.get("method", "none"))
        self.radiography_denoise_method.setCurrentIndex(max(0, index))
        sigma = denoise.get("sigma", "auto")
        self.radiography_denoise_sigma_mode.setCurrentText("Auto" if sigma == "auto" else "Manual")
        self.radiography_denoise_sigma.setValue(denoise.get("manual_sigma", 0.01) if sigma == "auto" else sigma)
        self.radiography_denoise_strength.setValue(denoise.get("strength", 1))
        self._radiography_denoise_changed()
        parameters = self.session["pipeline"].get("advanced_settings", {})
        self.method_parameters.setPlainText(json.dumps(parameters, indent=2))
        self._load_filter_controls()

    def _run_preconditioner_changed(self, value):
        if not self._updating:
            self.session["reconstruction"]["preconditioner"] = value.upper()
            self._refresh_slab_plan()
            self.mark_dirty()

    def _choose_reference_weights(self, enabled):
        settings = self.session["reconstruction"]
        if not enabled:
            settings.pop("rwls_noise_ratio", None)
            settings.pop("rwls_reference_key", None)
            self.mark_dirty()
            return
        self.reference_weights.setChecked(False)
        sources = {k: list(self.session["sources"][k]) for k in ("white", "dark")}
        try:
            loading = self._loading_options()
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return
        key = reference_key(sources, loading)

        def calibrated(ratio):
            if key != reference_key(self.session["sources"], self._loading_options()):
                raise ValueError("Reference selection changed. Recalculate the weights.")
            settings.update(rwls_noise_ratio=ratio, rwls_reference_key=key)
            self.live_status.setText(f"RWLS reference noise ratio {ratio:.5g}")
            self.mark_dirty()

        self._start_operation(
            "Measuring reference noise",
            lambda progress, cancel: estimate_noise_ratio(sources, loading, progress, cancel),
            calibrated,
        )

    def _chunk_mode_changed(self, *_args):
        if self._updating or not self._live_ready:
            return
        mode = self.chunk_mode_combo.currentData()
        options = self.session["reconstruction"]
        if mode == "independent":
            options.pop("chunk_mode", None)
        else:
            options["chunk_mode"] = mode
        self._sync_chunk_controls()
        self._refresh_slab_plan()
        self.mark_dirty()

    def _sync_chunk_controls(self):
        supported = (not self.session["demo"] and self.backend_combo.currentText() == "LEAP"
                     and self.method_combo.currentText().upper() != "FBP")
        options = self.session["reconstruction"]
        mode = options.get("chunk_mode", "independent") if supported else "independent"
        with QtCore.QSignalBlocker(self.chunk_mode_combo):
            self.chunk_mode_combo.setCurrentIndex(max(0, self.chunk_mode_combo.findData(mode)))
        self.chunk_mode_combo.setVisible(supported)
        self.chunk_mode_label.setVisible(supported)
        self.chunk_mode_note.setVisible(supported)
        self.chunk_mode_note.setText({
            "independent": "Lowest RAM. Each padded chunk can leave a seam.",
            "grouped": "Solve four chunks together. Only group ends need padding.",
            "global": "One solve across the selected depth. Highest RAM, no internal joins.",
        }.get(mode, ""))
        shared = mode in {"grouped", "global"}
        self.chunk_size_label.setText("GPU projector batch (slices)" if shared else "Slices per chunk")
        self.chunk_spin.setToolTip(
            "Maximum z slices per GPU projector batch. The shared solve can span many batches."
            if shared else "Each completed chunk is saved. Resume repeats only unfinished or invalid chunks."
        )

    def _reconstruction_depth_changed(self, *_args):
        if self._updating:
            return
        self.session["reconstruction"]["z_range"] = (
            None
            if self.full_height_check.isChecked()
            else [self.z_start_spin.value(), self.z_stop_spin.value()]
        )
        self.mark_dirty()
        if self._live_ready:
            self._apply_live_state()

    def _loading_options(self):
        crop = None
        if self.crop_edit.text().strip():
            try:
                ys, xs = self.crop_edit.text().strip().split(",")
                y0, y1 = (int(value.strip()) for value in ys.split(":"))
                x0, x1 = (int(value.strip()) for value in xs.split(":"))
            except ValueError as exc:
                raise ValueError("Crop must use y0:y1,x0:x1 with integer bounds.") from exc
            if min(y0, x0) < 0 or y1 <= y0 or x1 <= x0:
                raise ValueError(
                    "Crop bounds must be nonnegative and have positive width and height."
                )
            crop = [y0, y1, x0, x1]
        if self.angle_scale_spin.value() == 0:
            raise ValueError("Angle scale must be nonzero.")
        return {
            "angle_key": self.angle_field_combo.currentText(),
            "angle_unwrap": self.angle_unwrap_check.isChecked(),
            "angle_scale": self.angle_scale_spin.value(),
            "angle_offset_deg": self.angle_offset_spin.value(),
            "binning": [self.binning_y.value(), self.binning_x.value()],
            "projection_stride": self.projection_stride.value(),
            "max_projections": self.max_projections.value() or None,
            "crop": crop,
            "angle_source": self.angle_source_combo.currentData(),
            "manual_angles": {
                "start": self.angle_start.value(),
                "stop": self.angle_stop.value(),
                "endpoint": False,
            },
            "output_dir": str(Path(self.output_edit.text()).expanduser().resolve()),
        }

    def _recipe(self, *, preview_section=None, snapshot_only=False):
        options = self._loading_options()
        raw_preview = preview_section in ("merge", "raw", "locator", "white_alignment", "normalization_only")
        if not raw_preview and self.session["pipeline"]["dose"] and (
            self._dose_roi_frame != "processed"
            or self._dose_roi_loading != self._roi_loading_signature(options)
            or not self.session["display"].get("roi")
        ):
            raise ValueError(
                "Use Set open-beam ROI… in the Dose tab to place a ROI for the current crop and binning before preparing with dose normalization."
            )
        session = deepcopy(self.session) if snapshot_only else self.session
        session["loading_options"] = deepcopy(options)
        session["pipeline"]["advanced_settings"] = self._method_settings()
        for stage in ("raw", "normalized"):
            session["pipeline"].setdefault(f"{stage}_filter", {}).update(self._filter_control_settings(stage))
        if self.tv_enabled.isChecked() or session["reconstruction"]["method"] == "RWLS + TV":
            session["reconstruction"].setdefault("regularization", {}).update(
                beta=self.tv_beta_spin.value(), delta=self.tv_delta_spin.value()
            )
        else:
            session["reconstruction"]["regularization"] = {}
        snapshot = session if snapshot_only else deepcopy(session)
        if raw_preview:
            snapshot["pipeline"]["dose"] = False
        if preview_section in ("merge", "raw"):
            snapshot["pipeline"]["white_alignment_enabled"] = False
        recipe = self._backend().make_recipe(snapshot, options)
        recipe.setdefault("execution", {}).update(self._resources())
        return recipe

    def inspect_projection_angles(self):
        try:
            options = self._loading_options()
            session = deepcopy(self.session)
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return

        def inspected(report):
            from .angle_dialog import AngleInspectorDialog

            selected = self.angle_field_combo.currentText()
            for field in report.get("available_fields", []):
                if self.angle_field_combo.findText(field) < 0:
                    self.angle_field_combo.addItem(field)
            self.angle_field_combo.setCurrentText(selected)
            dialog = AngleInspectorDialog(report, parent=self)
            dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            dialog.show()
            self._angle_dialog = dialog
            self.live_status.setText(
                "Projection angles inspected; review coverage and metadata before preparing."
            )

        self._start_operation(
            "Inspecting projection angle metadata…",
            lambda progress, cancel: self._backend().inspect_angles(
                session, options, progress=progress, cancel_event=cancel
            ),
            inspected,
        )

    def _method_settings(self):
        try:
            parameters = json.loads(self.method_parameters.toPlainText() or "{}")
        except ValueError as exc:
            raise ValueError("Expert method parameters must be valid JSON.") from exc
        if not isinstance(parameters, dict) or any(
            not isinstance(value, dict) for value in parameters.values()
        ):
            raise ValueError("Expert method parameters must map section names to JSON objects.")
        parameters.pop("bad_pixels", None)  # Ignore retired settings in old workspaces.
        if set(parameters) - {
            "ring",
            "denoise_params",
            "reference_params",
            "outliers",
            "normalized_outliers",
        }:
            raise ValueError(
                "Expert parameters support ring, denoise_params, reference_params, outliers and normalized_outliers sections."
            )
        return parameters

    def show_resource_budget(self):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Resource budget")
        form = QtWidgets.QFormLayout(dialog)
        controls = []
        for name, title, source in (
            ("budget_cpus", "CPUs", self.cpu_spin),
            ("budget_memory", "Memory (GiB)", self.memory_spin),
            ("budget_gpus", "Reconstruction GPUs", self.gpu_spin),
            ("budget_prepare_gpus", "Preparation GPUs", self.prepare_gpu_spin),
        ):
            control = integer(source.value(), source.minimum(), source.maximum())
            control.setObjectName(name)
            form.addRow(title, control)
            controls.append((source, control))
        try:
            from neutron_imaging_tools.resources import detect_local_limits

            limits = detect_local_limits()
            memory_control = dialog.findChild(QtWidgets.QSpinBox, "budget_memory")
            cap = limits.get("allocation_bytes", limits["memory_gb"] * 1024**3)
            use_allocation = button("Use allocation RAM limit", lambda: memory_control.setValue(
                max(1, (cap + 1024**3 - 1) // 1024**3)))
            form.addRow(use_allocation)
            detected = self._detected_resources()
            if detected is not None:
                cpu_control = dialog.findChild(QtWidgets.QSpinBox, "budget_cpus")

                def use_detected():
                    cpu_control.setValue(detected["cpus"])
                    memory_control.setValue(detected["memory_gb"])

                form.addRow(button(
                    f"Use detected ({detected['cpus']} cores · {detected['memory_gb']} GiB)",
                    use_detected,
                ))
            description = label("", muted=True)

            def update_description(value):
                summary = self._backend().local_memory_summary(value)
                description.setText(
                    f"{summary} {limits['cpus']} local CPUs. Estimates include the GUI and workers. "
                    "Cluster jobs request the chosen stage budget."
                )

            memory_control.valueChanged.connect(update_description)
            update_description(memory_control.value())
        except Exception as exc:
            description = label(f"Local availability could not be detected: {exc}", muted=True)
        description.setWordWrap(True)
        form.addRow(description)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            for source, control in controls:
                source.setValue(control.value())
            self.session["reconstruction"].update(self._resources())
            self.session["prepare_gpus"] = self.prepare_gpu_spin.value()
            self._update_prepare_budget_note()
            self.mark_dirty()

    def _update_prepare_budget_note(self, *_args):
        for control in getattr(self, "prepare_cluster_controls", []):
            control.setVisible(self.prepare_target_combo.currentText() == "Cluster")
        if self._live_ready and not self._updating:
            self.session["prepare_target"] = self.prepare_target_combo.currentText()
            self.session["prepare_gpus"] = self.prepare_gpu_spin.value()
            self.mark_dirty()
        if self.prepare_target_combo.currentText() == "Cluster":
            gpus = self._prepare_gpu_count()
            note = f"Cluster preparation requests the selected CPU and memory budgets and {gpus} GPU(s)."
            if self.ring_combo.currentText() == GPU_VO_LABEL:
                note += " The cluster Python environment needs CuPy. Vo uses one CUDA GPU."
            if self.denoise_combo.currentText() == GPU_BM3D_LABEL:
                note += " GPU BM3D uses one CUDA GPU and requires bm3d-cupy and CuPy on the worker."
            self.prepare_budget_note.setText(note)
            return
        try:
            effective = self._backend().local_resources(
                {
                    "cpus": self.prepare_cpu_spin.value(),
                    "memory_gb": self.prepare_memory_spin.value(),
                    "gpus": self.prepare_gpu_spin.value(),
                }, process_cap=True,
            )
            self.prepare_budget_note.setText(
                f"Local effective budget: {effective['cpus']} CPUs. " + self._backend().local_memory_summary(self.prepare_memory_spin.value())
            )
        except Exception as exc:
            self.prepare_budget_note.setText(str(exc))

    def _prepare_gpu_count(self):
        count = self.prepare_gpu_spin.value()
        if (
            self.prepare_target_combo.currentText() == "Cluster"
            and (self.ring_combo.currentText() == GPU_VO_LABEL
                 or self.denoise_combo.currentText() == GPU_BM3D_LABEL)
        ):
            return max(1, count)
        return count

    @staticmethod
    def _add_email_controls(form):
        check = QtWidgets.QCheckBox("Email notifications")
        address = QtWidgets.QLineEdit(os.environ.get("NIT_SLURM_EMAIL", ""))
        address.setAccessibleName("Slurm notification email address")
        address.setPlaceholderText("name@example.org")
        address.setEnabled(False)
        check.toggled.connect(address.setEnabled)
        tip = ("Email when a cluster job starts, ends or fails. Shared across all stages. "
               "Set NIT_SLURM_EMAIL before launch to prefill the address.")
        check.setToolTip(tip)
        address.setToolTip(tip)
        form.addRow(check, address)
        return check, address

    def _shared_email_controls(self, form):
        check, address = self._add_email_controls(form)
        check.setChecked(self.email_check.isChecked())
        address.setText(self.email_edit.text())
        self.email_check.toggled.connect(check.setChecked)
        check.toggled.connect(self.email_check.setChecked)
        self.email_edit.textChanged.connect(address.setText)
        address.textChanged.connect(self.email_edit.setText)
        return check, address

    def _slurm_email_options(self):
        # Capture the opt-in on the GUI thread. Keep the address out of saved recipes.
        if not self.email_check.isChecked():
            return {}
        from neutron_imaging_tools.execution import validate_slurm_email

        return {"mail_user": validate_slurm_email(self.email_edit.text().strip())}

    def _resources(self):
        return {
            "cpus": self.cpu_spin.value(),
            "gpus": self.gpu_spin.value(),
            "memory_gb": self.memory_spin.value(),
            "walltime": self.walltime_edit.text(),
            "partition": self.partition_edit.text().strip() or None,
            "account": self.account_edit.text().strip() or None,
            "python": self.python_edit.text().strip(),
        }

    def _apply_session(self):
        reconstruction = self.session["reconstruction"]
        if not self.session["demo"] and reconstruction.get("method") == "RWLS + TV":
            reconstruction["method"] = "RWLS"
            reconstruction["regularization"] = (
                reconstruction.get("regularization") or {"beta": 100.0, "delta": 0.01}
            )
        for key, default in (("num_iter", 20), ("chunk_size", 16), ("pad_each", 4)):
            self.session["reconstruction"].setdefault(key, default)
        super()._apply_session()
        if hasattr(self, "_resource_detection") or self._live_ready:
            self._apply_detected_resources()
        if self._live_ready:
            if self._radiography_step_session is not self.session:
                self._radiography_step_session = self.session
                self._radiography_step_state = None
                self.radiography_process.clear_stage_results()
            self._load_filter_controls()
            self._apply_capabilities()
            self._apply_live_state()

    def _build_run_plan(self, chunks):
        """Keep output bounds and checkpoint planning beside the solver controls."""
        self.run_plan = QtWidgets.QScrollArea()
        self.run_plan.setWidgetResizable(True)
        self.run_plan.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget()
        self.run_plan.setWidget(body)
        layout = QtWidgets.QGridLayout(body)
        layout.setContentsMargins(4, 4, 10, 4)
        layout.setSpacing(14)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.run_geometry_label)
        left.addWidget(self.output_volume_form.parentWidget())
        dimensions, form = form_group("Memory estimate and output")
        form.addRow(self.slab_plan_note)
        left.addWidget(dimensions)
        left.addStretch()
        layout.addLayout(left, 0, 0)
        layout.addWidget(chunks, 0, 1, QtCore.Qt.AlignTop)
        self.run_progress_note = label("")
        self.run_progress_note.setTextFormat(QtCore.Qt.PlainText)
        self.run_progress_note.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        layout.addWidget(self.run_progress_note, 1, 0, 1, 2)
        layout.setRowStretch(2, 1)
        self.views.addWidget(self.run_plan)

    def _stage_changed(self, index):
        if (self._live_ready and not self._updating and not self.session["demo"]
                and self.mode == "Tomography" and index == STAGES["Tomography"].index("Trials")):
            self._select_tuning_setup()
        super()._stage_changed(index)

    def _select_tuning_setup(self):
        panel = self.reconstruction_comparison
        panel.tabs.setCurrentWidget(panel.setup)

    def _show_stage(self):
        if self._live_ready and not self._placing_dose_roi:
            self._dose_roi_preview = None
            self._dose_roi_active_loading = None
            self._dose_roi_recipe = None
            self._roi_generation += 1
            self._roi_pending_index = None
        super()._show_stage()
        if self._live_ready and not self.session["demo"]:
            page = self.mode, self.stage
            if page != getattr(self, "_last_inspector_page", None):
                self.inspector.verticalScrollBar().setValue(0)
                self._last_inspector_page = page
            if self.mode == "Tomography":
                trial_index = STAGES["Tomography"].index("Trials")
                self.stage_bar.setTabText(trial_index, "Reconstruction Tuning")
                if self.stage == "Trials":
                    self.page_heading.setText("Reconstruction tuning")
            self._apply_live_state()
            if self.mode == "Radiography" and self.stage == "Process":
                self.radiography_process._schedule()
            if getattr(self, "_tree_mode", None) != self.mode:
                self._rebuild_tree()
            self._refresh_gallery()
            if self.mode == "Tomography" and self.stage == "Run":
                self.views.setCurrentWidget(self.run_plan)
                self.page_heading.setText("Reconstruction plan")
                self._show_job_progress()
            self._maybe_discover_cluster()
        elif self._live_ready:
            self._sync_postprocessing()

    def _apply_live_state(self):
        real = not self.session["demo"]
        if hasattr(self, "dose_roi_summary"):
            roi = self.session["display"].get("roi")
            valid = self._dose_roi_frame == "processed" and roi
            self.dose_roi_summary.setText(
                f"ROI x={roi[0]}, y={roi[1]} · {roi[2]} × {roi[3]} prepared px" if valid
                else "No open-beam ROI set for this crop and binning"
            )
            self.draw_dose_roi_button.setText("Edit open-beam ROI" if valid else "Set open-beam ROI")
        self.white_alignment_result.setText(
            "Preview to check the measured shift and tilt."
            if self.white_alignment_check.isChecked() else "Alignment disabled")
        self.legacy_operations_group.setVisible(not real)
        for widget in self._demo_only_controls:
            widget.setVisible(not real)
        if real:
            # Place the same filter widgets in the active workflow so there is
            # only one source of settings and the displayed order matches execution.
            radiography = self.mode == "Radiography"
            layout = (
                self.image_inspector.layout() if radiography else self.preprocess_inspector.layout()
            )
            self.raw_filter_group.setTitle("Pre-normalization outliers")
            self.raw_filter_group.setToolTip(
                "Filter samples and references separately before normalization."
            )
            self.processing_flow_note.setText(
                "Crop → merge samples / references → filter samples / white / dark → normalization / dose → normalized outliers → denoising → attenuation"
                if radiography
                else "Crop → bin → merge references → filter projections / white / dark → optional white alignment → normalization / dose → normalized outliers → rings / denoising → attenuation"
            )
            ordered = []
            if radiography:
                ordered += [self.radio_result_note, self.radio_crop_group, self.reference_combo.parentWidget(),
                            self.raw_filter_group, self.radiography_dose_group]
            if not radiography:
                ordered += [
                    self.prepare_review.results_group,
                    self.tomography_crop_group,
                    self.reference_merge_group,
                    self.raw_filter_group,
                    self.white_alignment_group,
                    self.normalization_note,
                    self.dose_group,
                ]
            ordered += [self.normalized_filter_group]
            if radiography:
                ordered += [self.radiography_denoise_group, self.radio_save_checkpoint]
            if not radiography:
                ordered += [self.ring_combo.parentWidget(), self.denoise_combo.parentWidget()]
            ordered += [self.processing_flow_note, self.expert_toggle, self.expert_group]
            if not radiography:
                ordered += [self.prepare_review.frames.test_controls, self.prepare_review.stripes.test_controls,
                            self.prepare_review.step_group, self.preparation_action_group]
            # The processing actions live in the stage dock.
            # Remove the whole block before inserting it, so repeated refreshes
            # preserve order and keep crop immediately before dose controls.
            for widget in ordered:
                layout.removeWidget(widget)
            for offset, widget in enumerate(ordered):
                layout.insertWidget(1 + offset, widget)
        self.expert_group.setVisible(real and self.expert_toggle.isChecked())
        if hasattr(self, "run_extent_note"):
            bounds = self.session["reconstruction"].get("z_range")
            self.run_extent_note.setText(
                f"Selected depth: z={bounds[0]}:{bounds[1]} ({bounds[1] - bounds[0]} slices). Stop row is exclusive."
                if real and bounds
                else "Reconstruction depth: full output grid after detector correction"
                if real
                else ""
            )

        busy = self._live_task is not None
        prepared = self._dataset is not None
        preparation_current = prepared and self._preparation_is_current()
        self._sync_reconstruction_comparison(real, preparation_current, busy)
        if real and not preparation_current:
            self.run_geometry_label.setText("Finish preprocessing to confirm geometry.")
            self.reconstruction_comparison.geometry_summary.setText(self.run_geometry_label.text())
        # Keep one set of bound controls for the session, planner and Slurm.
        cluster = real and self.target_combo.currentText() == "Cluster"
        budget = self._scheduler_budget if cluster else self._advanced_resources.layout()
        if budget.indexOf(self.resource_panel) < 0:
            budget.addWidget(self.resource_panel)
            self.resource_panel.setVisible(cluster or self._advanced_resources.isChecked())
        self._advanced_resources.setVisible(not cluster)
        self.profile_combo.setVisible(not real)
        self.execution_form.labelForField(self.profile_combo).setVisible(not real)
        self.backend_hint.setVisible(real)
        self.uncorrected_check.setVisible(not real)
        height = self._run_shape()[1] if prepared else None
        depth = self.session["reconstruction"].get("z_range")
        depth_valid = bool(height) and (depth is None or 0 <= depth[0] < depth[1] <= height)
        self.z_start_spin.setEnabled(not self.full_height_check.isChecked())
        self.z_stop_spin.setEnabled(not self.full_height_check.isChecked())
        if height is not None:
            # Retain an invalid saved interval visibly until the user fixes it.
            self.z_start_spin.setMaximum(max(height - 1, self.z_start_spin.value()))
            self.z_stop_spin.setMaximum(max(height, self.z_stop_spin.value()))
            if self.full_height_check.isChecked():
                self.z_start_spin.blockSignals(True)
                self.z_stop_spin.blockSignals(True)
                self.z_start_spin.setValue(0)
                self.z_stop_spin.setValue(height)
                self.z_start_spin.blockSignals(False)
                self.z_stop_spin.blockSignals(False)
            if not depth_valid:
                self.run_extent_note.setText(
                    f"Selected depth is outside the output grid. Choose 0 ≤ first < stop ≤ {height}."
                    if height else "No valid detector area after deskewing. Revise the geometry or crop."
                )
        self._sync_chunk_controls()
        self._refresh_slab_plan()
        if not self._run_in_progress(self._real_run_dir):
            self.run_progress_note.clear()
        for widget in [
            *self.live_groups,
            self.reduce_button,
            self.radiography_export_button,
            self.reconstruct_rows_button,
            self.capability_note,
            self.live_status,
            self.live_progress,
            self.cancel_live_button,
        ]:
            widget.setVisible(real)
        self.refresh_directory.setVisible(real)
        self.include_subfolders.setEnabled(not busy)
        self.refresh_directory.setEnabled(self._live_task is None and any(self.session["sources"].values()))
        self.expert_group.setVisible(real and self.expert_toggle.isChecked())
        self.radiography_denoise_group.setVisible(real and self.mode == "Radiography")
        self.reference_merge_group.setVisible(real and self.mode == "Tomography")
        self.preparation_action_group.setVisible(real and self.mode == "Tomography")
        self.method_preview_button.setVisible(not real)
        self.scientific_loading_group.setVisible(real and self.mode == "Tomography")
        for action in self.settings_actions:
            action.setEnabled(real and not busy)
        self.processing_resources.setVisible(real and self.mode == "Tomography")
        self.tomography_storage.setVisible(real and self.mode == "Tomography" and not self.processing_resources.ram)
        self.final_folder_button.setEnabled(not busy)
        self.processing_resources.setEnabled(not busy)
        if real and self.mode == "Tomography" and self.stage == "Dataset":
            self.processing_resources.update_estimate()
        self.storage_button.setVisible(real and self.mode == "Tomography")
        self.normalization_note.setVisible(real and self.mode == "Tomography")
        self.dose_group.setVisible(real and self.mode == "Tomography")
        for widget, (demo_note, live_note) in self._live_notes.items():
            widget.setText(live_note if real else demo_note)
        self.rigid_button.setVisible(real)
        self.motion_button.setVisible(real)
        if not real:
            self.rigid_clear.hide()
            self.rigid_export.hide()
            self.rigid_note.hide()
            self.voxel_spin.setEnabled(True)
            self.uncorrected_check.setEnabled(True)
            self.profile_combo.setEnabled(True)
            self.strength_spin.setEnabled(True)
            self.multiscale_check.setEnabled(True)
            for widget, text in self._demo_texts.items():
                widget.setText(text)
            choices = [
                "Transmission",
                "Attenuation",
                "Combined sample",
                "White field",
                "Dark field",
            ]
            if self.product_combo.findText("Combined sample") < 0:
                self.product_combo.blockSignals(True)
                self.product_combo.clear()
                self.product_combo.addItems(choices)
                self.product_combo.blockSignals(False)
            for box in (
                self.backend_combo,
                self.trial_backend,
                self.estimator_combo,
                self.ring_combo,
                self.denoise_combo,
                self.correction_combo,
            ):
                for index in range(box.count()):
                    box.model().item(index).setEnabled(True)
            self._apply_radiography_stage()
            self.prepare_review.sync()
            self._sync_stage_dock(prepared=False, current=False)
            return
        self.data_badge.setText(
            "SCIENTIFIC DATA" if prepared or self._live_result else "RAW TIFF DATA"
        )
        self.demo_status.setText("Read-only sources")
        self.page_context.setText(
            "Inspect each step or run the full recipe from Overview."
            if self.mode == "Radiography" and self.stage == "Process"
            else "Choose an image below. Measure or export in the right column."
            if self._uses_radiography_viewer()
            else "Scientific workspace · operations run only when requested"
        )
        has_samples = bool(self.session["sources"]["projections"])
        has_white = bool(self.session["sources"]["white"])
        has_dark = bool(self.session["sources"]["dark"])
        self.reduce_button.setEnabled(not busy and has_samples and (has_white or not self._radio_normalizes()))
        self.reduce_button.setToolTip("Add a white field for normalized transmission."
                                     if self._radio_normalizes() and not has_white else
                                     "Process every sample group and open Review.")
        self.radiography_export_button.setEnabled(not busy and self._live_result is not None)
        self.normalization_note.setText(
            "Transmission = (projection − dark) / (white − dark)" if has_dark else
            "Preliminary · projection / white without dark correction"
        )
        self.prepare_button.setEnabled(self.mode == "Tomography" and not busy and has_samples and has_white)
        self.prepare_button.setToolTip(
            "Tomography requires projections and white fields. Dark correction is optional."
        )
        self.inspect_angles_button.setEnabled(not busy and has_samples)
        self.storage_button.setEnabled(not busy and has_samples)
        self.angle_source_combo.model().item(self.angle_source_combo.findData("saved")).setEnabled(
            bool(self.session.get("saved_angles_deg"))
        )
        self.angle_source_combo.setEnabled(not busy)
        source = self.angle_source_combo.currentData()
        self.angle_field_combo.setEnabled(not busy and source == "metadata")
        self.angle_start.setEnabled(not busy and source == "manual")
        self.angle_stop.setEnabled(not busy and source == "manual")
        for widget in (self.angle_scale_spin, self.angle_offset_spin, self.angle_unwrap_check):
            widget.setEnabled(not busy)
        if (
            not self.ring_combo.model().item(self.ring_combo.currentIndex()).isEnabled()
            or not self.denoise_combo.model().item(self.denoise_combo.currentIndex()).isEnabled()
        ):
            self.prepare_button.setEnabled(False)
            self.prepare_button.setToolTip(
                "The saved preparation method is unavailable here. Select an available method to create a new variant."
            )
        self.estimate_button.setText("Estimate geometry")
        self.estimate_button.setEnabled(
            preparation_current and not busy and self._selected_backend_available(self.estimator_combo)
        )
        self.adopt_button.setText("Accept geometry")
        self.adopt_button.setEnabled(preparation_current and not busy)
        self.sweep_button.setEnabled(False)
        self.sweep_button.setToolTip("Create individual measured trials with the trial controls.")
        self.new_variant_button.setEnabled(False)
        self.create_trial_button.setText("Reconstruct and save variant")
        self.create_trial_button.setEnabled(
            preparation_current
            and not busy
            and self._selected_backend_available(self.trial_backend)
        )
        self.reconstruct_rows_button.setEnabled(self.create_trial_button.isEnabled())
        fit = self.session["geometry"].get("rigid_alignment")
        self.rigid_button.setEnabled(preparation_current and not busy)
        self.rigid_button.setText("Refine 3D fit…" if fit else "Fit 3D motion…")
        tracked = self.session["geometry"].get("motion_shift_px")
        self.rigid_clear.setText("Disable 3D fit" if fit else "Disable cylinder tracking")
        self.rigid_clear.setVisible(bool(fit or tracked))
        self.rigid_export.setVisible(bool(fit))
        self.rigid_export.setEnabled(preparation_current and not busy and not has_pitch(fit))
        self.rigid_export.setToolTip(
            "Refit without pitch before exporting." if has_pitch(fit) else
            "Write registered transmission, corrected angles and unit flat/zero dark for external reconstruction."
        )
        self.rigid_clear.setEnabled(not busy)
        self.rigid_note.setVisible(bool(fit or tracked))
        if fit:
            self.rigid_note.setText(rigid_summary(fit) + ("\nPitch requires LEAP." if has_pitch(fit) else ""))
        elif tracked:
            self.rigid_note.setText(
                f"Cylinder tracking · X shifts {min(tracked):+.2f} to {max(tracked):+.2f} px\n"
                "Fit 3D motion to refine this track."
            )
        self.motion_button.setEnabled(preparation_current and not busy and not fit)
        self.motion_button.setText("Retrack cylinder…" if tracked else "Track cylinder…")
        self.motion_button.setToolTip(
            "Disable the current 3D fit before tracking a cylinder." if fit else
            "Track horizontal motion using both walls of a cylinder. Requires at least 180°."
        )
        for widget, tip in (
            (self.estimate_button, "Estimate rotation center and detector roll."),
            (self.adopt_button, "Use this geometry for tuning and reconstruction."),
            (self.create_trial_button, "Save a reconstruction trial at the selected depths."),
            (self.reconstruct_rows_button, "Preview the three selected detector rows."),
        ):
            widget.setToolTip(tip if preparation_current else "Finish preprocessing first.")
        active_run = self._run_in_progress(self._real_run_dir)
        self.simulate_button.setText(
            "Reconstruction queued or running" if active_run else
            "Submit cluster reconstruction" if cluster else "Run local reconstruction"
        )
        self.scheduler_group.setVisible(self.target_combo.currentText() == "Cluster")
        self.recon_output_crop_button.setEnabled(prepared and not busy)
        cluster_without_gpu = self.target_combo.currentText() == "Cluster" and self.gpu_spin.value() < 1
        self.simulate_button.setEnabled(
            preparation_current
            and depth_valid
            and not active_run
            and not busy
            and not cluster_without_gpu
            and (self.target_combo.currentText() != "Cluster" or self._cluster_task is None)
            and self._selected_backend_available(self.backend_combo)
        )
        self.simulate_button.setToolTip(
            "Open Jobs / Activity to inspect or cancel this run." if active_run else
            "Request a GPU for cluster reconstruction." if cluster_without_gpu else
            "Finish preprocessing first." if not preparation_current else
            "Submit a Slurm reconstruction job." if self.target_combo.currentText() == "Cluster"
            else "Start a local reconstruction job."
        )
        method = self.method_combo.currentText().upper()
        tv_supported = self.backend_combo.currentText() == "LEAP" and method not in {"FBP", "SIRT"}
        if not tv_supported:
            self.tv_enabled.setChecked(False)
        self.iteration_spin.setEnabled(
            method not in {"FBP", "GRIDREC", "FOURIERREC", "LPREC", "LINEREC"}
        )
        self.tv_enabled.setEnabled(tv_supported)
        self.tv_beta_spin.setEnabled(tv_supported and self.tv_enabled.isChecked())
        self.tv_delta_spin.setEnabled(tv_supported and self.tv_enabled.isChecked())
        self.preconditioner_combo.setEnabled(self.backend_combo.currentText() == "LEAP" and method.startswith("RWLS"))
        rwls = not self.session["demo"] and self.backend_combo.currentText() == "LEAP" and method.startswith("RWLS")
        self.reference_weights.setVisible(rwls)
        self.solver_form.labelForField(self.reference_weights).setVisible(rwls)
        self.reference_weights.setEnabled(not busy)
        self.reference_weights.setChecked("rwls_noise_ratio" in self.session["reconstruction"])
        for field in (self.iteration_spin, self.preconditioner_combo, self.tv_beta_spin, self.tv_delta_spin):
            field.setVisible(field.isEnabled())
            self.solver_form.labelForField(field).setVisible(field.isEnabled())
        self.tv_enabled.setToolTip(TV_TIP if tv_supported else "TV is available with LEAP RWLS, MLTR and ASDPOCS.")
        self.product_combo.setEnabled(self._live_result is not None or prepared)
        self.compare_check.setEnabled(self._live_result is not None or prepared)
        self.cancel_live_button.setEnabled(busy and self._live_task.cancellable)
        self.uncorrected_check.setText("Show uncorrected")
        self.uncorrected_check.setEnabled(False)
        self.uncorrected_check.setToolTip(
            "Actual geometry previews show the requested geometry; use saved trials to compare settings."
        )
        self.profile_combo.setEnabled(False)
        self.profile_combo.setToolTip(
            "Set explicit CPU, GPU, memory, walltime and scheduler resources below."
        )
        self.dose_check.setEnabled(
            not busy
            and (
                self.mode == "Tomography"
                or has_samples and has_white and self._radio_normalizes()
            )
        )
        self.dose_check.setToolTip(
            "Enable dose normalization and use Set open-beam ROI… before preparing."
            if self.mode == "Tomography"
            else "Enable dose normalization, then draw an open-beam ROI outside the specimen before running reduction."
        )
        self.tomography_dose_check.setEnabled(not busy)
        self.tomography_dose_check.setToolTip(
            "Use Set open-beam ROI… to select the correction region before the first preparation."
        )
        self.draw_dose_roi_button.setEnabled(not busy and has_samples)
        self.power_channel_button.setEnabled(not busy and has_samples)
        self._sync_power_channel()
        self.voxel_spin.setEnabled(False)
        self.voxel_spin.setToolTip(
            "Volume sampling follows the loaded detector pitch. Change binning to change sampling."
        )
        if prepared:
            self.voxel_spin.setValue(self._dataset.pixel_size_mm or 0.05)
        self.strength_spin.setEnabled(False)
        self.strength_spin.setToolTip(
            "Use Expert method parameters to set named scientific method arguments."
        )
        self.multiscale_check.setEnabled(False)
        self.multiscale_check.setToolTip("Select BM3D · multiscale as the ring-removal method.")
        self.promote_button.setEnabled(not busy and self._can_use_saved_trial(self.trial_table.currentRow()))
        self.jobs_toggle.setText(f"Jobs / Activity · {len(self.jobs)} job(s)")
        self.job_table.setHorizontalHeaderLabels(["Job", "Target", "State", "Progress", "Elapsed"])
        self.job_table.horizontalHeaderItem(4).setToolTip(
            "Run time for this attempt. Slurm queue time is excluded."
        )
        self.resume_button.setText("Resume selected job")
        self.resume_button.setToolTip("Resume with the original settings. Completed checkpoints are reused. "
                                      "An interrupted chunk starts again. Slurm reconstruction retries "
                                      "exclude failed nodes and double the time limit on timeout "
                                      "(6 h max on mit_normal_gpu, 48 h on mit_preemptable).")
        self.stop_button.setText("Cancel selected job")
        self.refresh_jobs_button.setEnabled(bool(self.jobs or self._real_run_dir) and self._poll_task is None)
        self._job_selected(self.job_table.currentRow(), 0)
        self._update_real_product_choices()
        count = (
            self._dose_roi_count
            if self._dose_roi_recipe is not None
            else len(self._live_result.products)
            if self._live_result is not None and self.mode == "Radiography"
            else self._dataset.shape[0]
            if prepared
            else len(self.session["sources"][self._preview_role])
        )
        self.frame_slider.setMaximum(max(0, count - 1))
        self.previous_frame_button.setEnabled(self.frame_slider.value() > 0)
        self.next_frame_button.setEnabled(self.frame_slider.value() < self.frame_slider.maximum())
        if prepared:
            self._present_geometry()
            if self._dataset.volume is not None:
                self._update_volume_view(self._dataset)

        self._apply_radiography_stage()
        self.prepare_review.sync(preparation_current)
        self._sync_stage_dock(prepared=prepared, current=preparation_current)

    def _comparison_detector_bounds(self):
        if self._dataset is None:
            return None
        height, width = self._dataset.shape[1:]
        if self._deskew_enabled():
            start, stop, _, _ = deskew_bounds(
                (height, width), self.roll_spin.value(), *self._run_detector_pitches()
            )
            return start, stop
        return 0, height

    def _sync_reconstruction_comparison(self, real, current, busy):
        panel = self.reconstruction_comparison
        with QtCore.QSignalBlocker(panel.tabs):
            for page in (panel.setup, panel.gallery, panel.view):
                panel.tabs.setTabVisible(panel.tabs.indexOf(page), real)
            panel.tabs.setTabVisible(panel.tabs.indexOf(self.saved_trials_page), not real)
        panel.tabs.tabBar().setVisible(real)
        comparing = real and panel.tabs.currentWidget() is panel.setup
        for widget in (panel.controls, panel.editors, panel.editor_actions, panel.run_button):
            widget.setVisible(comparing)
        panel.use_row.setVisible(real and not comparing)
        self.trial_backend.parentWidget().setVisible(not real)
        self.trial_help.setVisible(not real)
        self.create_trial_button.setVisible(not real)
        self.promote_button.setVisible(not real)
        self.trial_table.horizontalHeaderItem(0).setText("Variant" if real else "Trial")
        heading = self.trials_inspector.findChild(QtWidgets.QLabel, "inspectorHeading")
        if heading is not None:
            heading.setText("Reconstruction variants" if real else "Reconstruction trials")
        bounds = self._comparison_detector_bounds()
        if bounds:
            panel.set_bounds(*bounds)
        panel.refresh_locator(self._dataset_projection if comparing and self.mode == "Tomography"
                              and self.stage == "Trials" and self._dataset is not None else None)
        panel.gallery.setEnabled(not busy)
        panel.view.setEnabled(not busy)
        item = self._comparison_backend_item(panel.backend.currentText())
        backend_ok = item is not None and item.isEnabled()
        fit = self.session["geometry"].get("rigid_alignment")
        unsupported_pitch = panel.backend.currentText() == "TomoPy" and has_pitch(fit)
        unsupported_roll = (
            not fit and panel.backend.currentText() == "TomoPy"
            and self.correction_combo.currentText() != "Resample projections"
            and abs(self.roll_spin.value()) > 1e-12
        )
        message = (
            "Prepare the current dataset first." if not current
            else (item.toolTip() if item is not None else "Select an available local backend.")
            if not backend_ok
            else "Choose LEAP or refit with pitch disabled for TomoPy." if unsupported_pitch
            else "TomoPy needs Resample projections for nonzero roll." if unsupported_roll
            else "No fully supported slice remains at this roll." if not bounds or bounds[0] >= bounds[1]
            else "Reconstruct all variants on the same detector rows."
        )
        panel.run_button.setEnabled(
            bool(current and backend_ok and not unsupported_roll and not unsupported_pitch and bounds and bounds[0] < bounds[1] and not busy)
        )
        panel.run_button.setToolTip(message)
        panel.controls.setEnabled(not busy)
        panel.editors.setEnabled(not busy)
        panel.editor_actions.setEnabled(not busy)
        self._sync_variant_actions()

    def _reconstruction_target_changed(self, _target):
        self._apply_capabilities()
        self._maybe_discover_cluster()

    def _partition_selector(self):
        selector = PartitionCombo()
        selector.set_inventory(self._cluster_inventory)
        selector.select_partition(self.partition_edit.text())
        self.inventory_changed.connect(selector.set_inventory)
        return selector

    def _maybe_discover_cluster(self):
        if not self._live_ready or self.session["demo"] or self._cluster_discovered:
            return
        if ((self.stage == "Run" and self.target_combo.currentText() == "Cluster")
                or (self.stage == "Prepare" and self.prepare_target_combo.currentText() == "Cluster")):
            self._discover_cluster_resources()

    def _check_gpu_availability(self):
        dialog = self.availability_dialog
        dialog.show()
        dialog.raise_()
        if self._availability_task is not None:
            return
        dialog.refresh.setEnabled(False)
        dialog.status.setText("Checking GPU availability with Slurm…")
        dialog.table.hide()
        self._availability_task = _Task(lambda _p, _c: query_gpu_availability())
        self._availability_task.signals.finished.connect(self._gpu_availability_result)
        self._load_pool.start(self._availability_task)

    @QtCore.Slot(object, object)
    def _gpu_availability_result(self, counts, error):
        self._availability_task = None
        if not self._closing:
            self.availability_dialog.show_counts(counts, error)

    def _discover_cluster_resources(self):
        if self._cluster_task is not None:
            return
        self.cluster_refresh.setEnabled(False)
        self.cluster_note.setText("Reading Slurm partitions and GPUs…")
        self._cluster_task = _Task(lambda _p, _c: discover_cluster_resources())
        self._cluster_task.signals.finished.connect(self._cluster_discovered_result)
        self._load_pool.start(self._cluster_task)
        self._apply_live_state()

    @QtCore.Slot(object, object)
    def _cluster_discovered_result(self, inventory, error):
        self._cluster_task = None
        if self._closing:
            return
        self._cluster_discovered = True
        self._cluster_inventory = inventory if error is None else ClusterResources()
        self.cluster_resources.set_inventory(self._cluster_inventory)
        self.inventory_changed.emit(self._cluster_inventory)
        self.cluster_note.setText(str(error or self._cluster_inventory.error or ""))
        self.cluster_refresh.setEnabled(True)
        self._apply_live_state()

    def _cluster_selection_changed(self):
        if self._live_ready and not self._updating:
            self.session["reconstruction"]["gpu_types"] = list(self.cluster_resources.gpu_types())
            self.mark_dirty()
            self._refresh_slab_plan()

    def _sync_variant_actions(self, *_args):
        if not self._live_ready or not hasattr(self, "reconstruction_comparison"):
            return
        panel = self.reconstruction_comparison
        active = panel.tabs.currentWidget()
        records = {trial.get("id"): trial for trial in self.session["trials"]}
        busy = self._live_task is not None
        for control, identifier, visible in (
            (panel.use_variant, panel.gallery.focused_variant, active is panel.gallery),
            *((control, identifier, active is panel.view)
              for control, identifier in zip(panel.use_buttons, panel.chosen_pair())),
        ):
            trial = records.get(identifier)
            number = trial.get("variant_number") if trial else None
            control.setText(f"Use Variant {number:02d} in Run" if type(number) is int
                            else "Use selected variant in Run")
            usable = trial is not None and trial["backend"] == "LEAP"
            control.setEnabled(usable and not busy)
            control.setToolTip("Apply this variant's settings to the volume reconstruction."
                               if usable else "Choose a saved LEAP variant for Run.")
            control.setVisible(visible)
        candidate = panel.editors.currentWidget()
        measure = active is panel.setup and candidate is not None and candidate._regularized()
        panel.delta_measure.setVisible(measure)
        panel.delta_measure.setEnabled(measure and not busy and bool(self._delta_baselines()))
        identifiers = panel.chosen_pair() if active is panel.view else [panel.gallery.focused_variant]
        details = [self._tuning_variant_details(records[identifier]) for identifier in identifiers
                   if identifier in records]
        panel.variant_details.setVisible(active in (panel.gallery, panel.view) and bool(details))
        panel.variant_details.setText("\n\n".join(details))

    @staticmethod
    def _tuning_variant_details(trial):
        settings = (trial.get("recipe") or {}).get("reconstruction", {})
        tv = settings.get("regularization") or {}
        method = trial["method"]
        lines = [trial["name"], f"{trial['backend']} · {method}"]
        if method.upper() not in {"FBP", "GRIDREC"} and "num_iter" in settings:
            lines.append(f"Iterations {settings['num_iter']}")
        if "pad_each" in settings:
            lines.append(f"Padding {settings['pad_each']} per side")
        if tv or method == "RWLS + TV":
            lines.append(f"TV beta {tv.get('beta', 100):g} · delta {tv.get('delta', 0.01):g}")
        return "\n".join(lines)

    def _comparison_backend_item(self, backend):
        index = self.trial_backend.findText(backend)
        return self.trial_backend.model().item(index) if index >= 0 else None

    def _collapse_off_steps(self):
        """Radiography Process: a step that is off shows only its switch.

        The outlier groups already hide their parameters when unchecked. This
        marks every optional step "· off" and, for denoising, hides its fields
        and notes until a method is chosen. Tomography is not affected.
        """
        radio = (self.mode == "Radiography" and not self.session["demo"]
                 and self.stage == "Process")
        for group, title, on in (
            (self.raw_filter_group, "Pre-normalization outliers", self.raw_filter_check.isChecked()),
            (self.normalized_filter_group, "Normalized image outliers",
             self.normalized_filter_check.isChecked()),
            (self.radiography_denoise_group, "Radiography denoising",
             self.radiography_denoise_method.currentData() != "none"),
        ):
            group.setTitle(f"{title} · off" if radio and not on and group.isEnabled() else title)
        denoise_off = radio and self.radiography_denoise_method.currentData() == "none"
        form = self.radiography_denoise_group.layout()
        method_label = form.labelForField(self.radiography_denoise_method)
        for row in range(form.rowCount()):
            for role in (QtWidgets.QFormLayout.LabelRole, QtWidgets.QFormLayout.FieldRole,
                         QtWidgets.QFormLayout.SpanningRole):
                item = form.itemAt(row, role)
                widget = item.widget() if item is not None else None
                if widget is not None and widget not in (self.radiography_denoise_method, method_label):
                    widget.setVisible(not denoise_off)
        for stage in ("raw", "normalized"):
            # The units note under each switch adds nothing while the step is off.
            group = getattr(self, f"{stage}_filter_group")
            note = group.layout().itemAt(1, QtWidgets.QFormLayout.SpanningRole)
            if note is not None and note.widget() is not None:
                note.widget().setVisible(not radio or getattr(self, f"{stage}_filter_check").isChecked())

    def _sync_power_channel(self):
        channel = self.session["pipeline"].get("dose_channel", "auto")
        name = "Auto · labeled reactor power PVs" if channel == "auto" else channel
        self.power_channel_note.setText(f"Plot · {name}")
        for control in (self.radio_channel_button, self.power_channel_button):
            control.setToolTip(f"Plot · {name}\nThe open-beam ROI determines the correction.")

    def _pick_power_channel(self):
        from .tiff_dialog import TiffDialog

        if self._live_task is not None:
            return
        if self.mode == "Tomography":
            review = self.prepare_review
            editor = review.dose_editor
            index = editor._current["index"] if editor else review.frames.index.value()
            paths = self.session["sources"]["projections"][::self.projection_stride.value()]
            paths = paths[:review.frames.index.maximum() + 1]
        else:
            _, paths = self.radiography_process.selected_files()
            index = 0
        if not paths:
            self.live_status.setText("Select a sample image first.")
            return
        dialog = TiffDialog(paths, min(index, len(paths)-1), target="dose channel",
                            current=self.session["pipeline"].get("dose_channel", "auto"), parent=self)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            self._apply_tiff_selection(dialog.target, dialog.selection)
        dialog.deleteLater()

    def _tiff_target(self):
        if self._live_task is not None:
            return None, None
        if self.mode == "Tomography":
            return "angle", self.angle_field_combo.currentText()
        return "dose channel", self.session["pipeline"].get("dose_channel", "auto")

    def _apply_tiff_selection(self, target, selector):
        if self._live_task is not None:
            return
        if target == "angle":
            self.angle_source_combo.setCurrentIndex(self.angle_source_combo.findData("metadata"))
            if self.angle_field_combo.findText(selector) < 0:
                self.angle_field_combo.addItem(selector)
            self.angle_field_combo.setCurrentText(selector)
        elif target == "dose channel":
            self.session["pipeline"]["dose_channel"] = selector
            self._sync_power_channel()
            if self.mode == "Radiography":
                self.radiography_process.invalidate("dose")
            elif self.stage == "Prepare":
                self.prepare_review.refresh_power(selector)
            self.mark_dirty()
        self.live_status.setText(f"TIFF {target} · {selector}")

    def _sync_mode_chrome(self):
        """Hide tomography/cluster concepts that have no meaning for radiography."""
        radio = self.mode == "Radiography" and not self.session["demo"]
        show_sizes = not radio and not self.session["demo"]
        self.project_size_check.setVisible(show_sizes)
        sizes_visible = show_sizes and self.project_size_check.isChecked()
        self.project_tree.setColumnHidden(1, not sizes_visible)
        self.project_tree.setHeaderHidden(not sizes_visible)
        self.running_slices_button.setVisible(not radio and not self.session["demo"])
        if radio or self.session["demo"]:
            self.checkpoint_info.hide()
            self.open_postprocessed_result_button.hide()
        for widget in (self.job_table, self.view_job_log_button, self.stop_button, self.resume_button,
                       self.refresh_jobs_button, self.reopen_checkpoints_button):
            widget.setVisible(not radio)
        self.job_detail.setVisible(not radio)
        self.jobs_toggle.setText("Activity log" if radio
                                 else f"Jobs / Activity · {len(self.jobs)} job(s)")

    def _sync_stage_dock(self, *, prepared, current):
        self._sync_mode_chrome()
        self._collapse_off_steps()
        self._sync_postprocessing()
        docks = getattr(self, "stage_docks", None)
        if docks is not None:
            docks.sync(real=not self.session["demo"], prepared=prepared, current=current,
                       busy=self._live_task is not None)

    def _sync_postprocessing(self, *_):
        active = self.mode == "Tomography" and self.stage in ("Postprocess", "Results")
        handle = (self._dataset
                  if not self.session["demo"] and getattr(self._dataset, "volume", None) is not None
                  else None)
        self.postprocessing.sync(handle, active=active, busy=self._live_task is not None)

    def _apply_radiography_stage(self):
        radio = self.mode == "Radiography" and not self.session["demo"]
        scientific_view = self._uses_radiography_viewer()
        self.radiography_viewer.controls.setVisible(scientific_view)
        self.radiography_viewer.controls.toolbar.setVisible(scientific_view)
        self._radio_display_group.setTitle("Calibration" if scientific_view else "Display only")
        for control in self._radio_legacy_display_controls:
            control.setVisible(not scientific_view)
        heading = self.image_inspector.findChild(QtWidgets.QLabel, "inspectorHeading")
        if heading is not None:
            heading.setText({"Process": "Processing",
                             "Review": "Image tools"}.get(
                self.stage, "Radiography") if radio else "Normalization / display")
        for widget in (self.left_product_combo, self.left_group_combo, self.left_view_label):
            widget.setVisible(radio and self.compare_check.isChecked())
        self.left_group_combo.setVisible(radio and self.compare_check.isChecked() and self.left_group_combo.count() > 1)
        self.left_selector_panel.setVisible(radio and self.compare_check.isChecked())
        self.right_group_combo.setVisible(radio and self.right_group_combo.count() > 1)
        self.right_view_label.setVisible(radio and self.compare_check.isChecked())
        self.review_tabs.setVisible(scientific_view)
        self.link_zoom_check.setVisible(not radio or self.compare_check.isChecked())
        self._radio_display_group.layout().setVerticalSpacing(0 if scientific_view else 6)
        self.image_charts.setVisible(not radio)
        self.roi_check.setVisible(not radio)
        self.measure_check.setText("Ruler" if radio else "Measure")
        self.measurement_label.setVisible(not radio or self.measure_check.isChecked())
        if scientific_view:
            self.image_b.set_roi_visible(False)
            self.review_tabs.sync()
        saved_crop = getattr(getattr(self._live_result, "config", None), "crop", None)
        pending_crop = self.session["pipeline"].get("radiography_crop")
        crop_changed = self._live_result is not None and tuple(saved_crop or ()) != tuple(pending_crop or ())
        settings_changed = False
        recorded = self.session.get("radiography_result_settings")
        if radio and self._live_result is not None and recorded and self.stage == "Process":
            try:
                settings_changed = recorded != self._radiography_settings_snapshot()
            except ValueError:
                settings_changed = True
        self.radio_result_note.setVisible(radio and (crop_changed or settings_changed))
        if crop_changed:
            self.radio_result_note.setText(
                "Review uses the previous detector crop. "
                "Process dataset applies the new crop to all groups."
            )
        elif settings_changed:
            self.radio_result_note.setText(
                "Review uses the last full reduction. Process dataset applies the new settings."
            )
        for widget in (self.radio_output_combo, self.radio_grouping, self.radio_group_summary,
                       self.radio_save_checkpoint):
            widget.setVisible(radio and self.stage == "Process")
        if not radio:
            self.radiography_dose_group.setVisible(self.session["demo"] and self.mode == "Radiography")
            self.radiography_process.sync_settings()
            self.normalized_filter_group.setEnabled(True)
            self.radio_crop_group.hide()
            self._radio_reference_group.show()
            self.reference_combo.show()
            merge_label = self._radio_reference_group.layout().labelForField(self.reference_combo)
            if merge_label is not None:
                merge_label.show()
            self._radio_display_group.show()
            for widget in self._radio_dose_widgets:
                widget.show()
            return
        normalize = self.stage == "Process"
        if normalize:
            self.views.setCurrentWidget(self.radiography_process.page)
        corrected = self._radio_normalizes()
        self.radiography_denoise_group.setEnabled(corrected)
        self.normalized_filter_group.setEnabled(corrected)
        self.radiography_dose_group.setVisible(normalize)
        self._radio_reference_group.setVisible(normalize)
        self.reference_combo.setVisible(normalize)
        self._radio_reference_group.setTitle("Sample and reference merging")
        merge_label = self._radio_reference_group.layout().labelForField(self.reference_combo)
        if merge_label is not None:
            merge_label.setVisible(normalize)
        for widget in self._radio_dose_widgets:
            widget.setVisible(normalize)
            widget.setEnabled(corrected)
        if not corrected:
            self.processing_flow_note.setText("Detector crop → merge sample exposures → optional raw outlier replacement")
        for widget in (self.raw_filter_group, self.normalized_filter_group,
                       self.radiography_denoise_group, self.processing_flow_note,
                       self.expert_toggle, self.radio_crop_group):
            widget.setVisible(normalize)
        self.expert_group.setVisible(normalize and self.expert_toggle.isChecked())
        self._radio_display_group.setVisible(self.stage == "Review")
        self.image_workflow_note.hide()
        crop = self.session["pipeline"].get("radiography_crop")
        enabled = bool(crop or self.session["display"].get("radiography_crop_editing"))
        ready = self._live_task is None and bool(self.session["sources"]["projections"])
        with QtCore.QSignalBlocker(self.radio_crop_check):
            self.radio_crop_check.setChecked(enabled)
        self.radio_crop_check.setEnabled(ready)
        self.radio_crop_button.setEnabled(ready and enabled)
        self.radio_crop_reset.setEnabled(ready and enabled)
        self.radio_crop_summary.setText(f"Native Y, X: {crop} (exclusive maxima)" if crop else
                                        "Full detector · adjust the rectangle" if enabled else
                                        "Full detector · crop disabled")
        self.radiography_process.sync_settings()

    def _preparation_is_current(self, recipe=None):
        if self._dataset is None:
            return False
        if self._real_run_dir in getattr(self, "_preparation_verification_errors", {}):
            return False
        saved = deepcopy(self._dataset.recipe or self.session.get("scientific_recipe"))
        if saved is None:
            return False
        saved["preparation"].setdefault("white_alignment", None)
        if (
            getattr(self._dataset, "loading_backend", self._backend().TIFF_READER)
            != self._backend().TIFF_READER
        ):
            return False
        if getattr(self._dataset, "legacy_calibration_repair", False):
            return False
        if (
            saved["preparation"]["outliers"]["enabled"]
            and getattr(self._dataset, "raw_filter_scope", self._backend().RAW_FILTER_SCOPE)
            != self._backend().RAW_FILTER_SCOPE
        ):
            return False
        try:
            if recipe is None:
                session = deepcopy(self.session)
                session["pipeline"]["advanced_settings"] = self._method_settings()
                session["reconstruction"]["regularization"] = {}
                session["reconstruction"]["z_range"] = None
                recipe = self._backend().make_recipe(session, self._loading_options())
            settings = self._backend().preparation_settings
            return settings(recipe) == settings(saved)
        except (ValueError, TypeError, KeyError):
            return False

    def _load_capabilities(self):
        try:
            self._capabilities = self._backend().capabilities()
        except Exception as exc:
            self._capabilities = {}
            self.capability_note.setText(f"Backend discovery failed: {exc}")
            return
        self._apply_capabilities()

    def _apply_capabilities(self):
        if self.session["demo"]:
            return
        records = self._capabilities.get("backends", self._capabilities)
        messages = []
        for box in (self.backend_combo, self.trial_backend):
            box.blockSignals(True)
            if box.findText("TomoPy") < 0:
                box.addItem("TomoPy")
            first_available = None
            for index in range(box.count()):
                name = box.itemText(index)
                record = records.get(name.lower(), records.get(name, {}))
                available = (
                    bool(record.get("available", False))
                    if isinstance(record, dict)
                    else bool(record)
                )
                reason = (
                    record.get("error", record.get("reason", "Backend unavailable"))
                    if isinstance(record, dict)
                    else "Backend unavailable"
                )
                if isinstance(record, dict) and (
                    box is self.trial_backend or self.target_combo.currentText() == "Local"
                ):
                    available = available and record.get("local_available", True)
                    if not available and record.get("available"):
                        reason = "Local LEAP requires a visible GPU; cluster submission remains available"
                if box is self.backend_combo and name.lower() != "leap":
                    available = False
                    reason = "Volume execution currently supports LEAP; use this backend for slice trials"
                remote_leap = (box is self.backend_combo and name.lower() == "leap"
                               and self.target_combo.currentText() == "Cluster")
                if remote_leap:
                    available = True
                item = box.model().item(index)
                item.setEnabled(available)
                item.setToolTip("Requires LEAP in the selected cluster Python environment"
                                if remote_leap else "Available" if available else str(reason))
                if available and first_available is None:
                    first_available = name
                # The per-item tooltip explains every disabled choice. Only the
                # currently selected backend needs a line in the panel itself.
                if not available and index == box.currentIndex():
                    role = "Volume" if box is self.backend_combo else "Trial"
                    messages.append(f"{role} backend {name}: {reason}")
            saved_selection = (
                bool(self.session.get("scientific_recipe"))
                if box is self.backend_combo
                else bool(self.session.get("trial_settings"))
            )
            if (
                not self._selected_backend_available(box)
                and first_available
                and not saved_selection
            ):
                box.setCurrentText(first_available)
            box.blockSignals(False)
            if box is self.backend_combo:
                self._backend_changed(box.currentText())
                self.session["reconstruction"]["backend"] = box.currentText()
            else:
                self._trial_methods_changed(box.currentText())
        self.capability_note.setText(
            "\n".join(dict.fromkeys(messages))
            or "Selected backends are available. Disabled choices explain why on hover."
        )
        panel_backend = self.reconstruction_comparison.backend
        for i in range(panel_backend.count()):
            item = self._comparison_backend_item(panel_backend.itemText(i))
            panel_backend.model().item(i).setToolTip(item.toolTip())
        item = self._comparison_backend_item(panel_backend.currentText())
        if not item.isEnabled() and not self.reconstruction_comparison.backend_chosen:
            for i in range(panel_backend.count()):
                if self._comparison_backend_item(panel_backend.itemText(i)).isEnabled():
                    with QtCore.QSignalBlocker(panel_backend):
                        panel_backend.setCurrentIndex(i)
                    self.reconstruction_comparison._backend_changed(panel_backend.currentText(), notify=False)
                    break
        self._update_ring_capabilities()
        geometries = self._capabilities.get("geometry", {})
        geometry_keys = {
            "Multi-pair consensus": "consensus",
            "LEAP conjugate rays": "leap",
            "Phase correlation": "phase",
            "Vo Fourier consistency": "vo",
            "Learned center picker": "learned",
        }
        for index in range(self.estimator_combo.count()):
            key = geometry_keys[self.estimator_combo.itemText(index)]
            available = bool(geometries.get(key, key in {"consensus", "phase"}))
            self.estimator_combo.model().item(index).setEnabled(available)
            self.estimator_combo.model().item(index).setToolTip(
                "Available"
                if available
                else "This estimator is unavailable in the installed scientific backend"
            )
            if key == "leap" and available:
                self.estimator_combo.model().item(index).setToolTip(
                    "Parallel-beam CPU calibration. Compares up to five measured opposing pairs "
                    "and searches apparent roll within ±5°. Inspect pair agreement and edge truncation."
                )
            if key == "learned":
                self.estimator_combo.model().item(index).setToolTip(
                    "Experimental Argonne model. Scores nine CPU FBP slices around the working center. "
                    "Uses the central detector row and retains the working roll."
                    if available else "Optional Argonne model. See docs/research/tested-tomography-methods.md."
                )
        if (not self.session.get("scientific_recipe")
                and not self.estimator_combo.model().item(self.estimator_combo.currentIndex()).isEnabled()):
            self.estimator_combo.setCurrentText("Multi-pair consensus")
        leap = records.get("leap", {})
        leap_available = self.target_combo.currentText() == "Cluster" or bool(leap.get("available", False))
        self.correction_combo.model().item(0).setEnabled(leap_available)
        self.correction_combo.model().item(0).setToolTip(
            "Requires an available LEAP backend"
            if not leap_available
            else "Geometry modeled in LEAP"
        )
        if (
            not self.session.get("scientific_recipe")
            and not leap_available
            and self.correction_combo.currentIndex() == 0
        ):
            self.correction_combo.setCurrentText("Resample projections")
        generic_bm3d = self.denoise_combo.findText("BM3D · generic")
        cpu_bm3d = self.radiography_denoise_method.model().item(
            self.radiography_denoise_method.findData("bm3d_cpu"))
        self.denoise_combo.model().item(generic_bm3d).setEnabled(cpu_bm3d.isEnabled())
        self.denoise_combo.model().item(generic_bm3d).setToolTip(cpu_bm3d.toolTip())

    def local_denoiser_status(self, name):
        if name == GPU_BM3D_LABEL:
            status = self._capabilities.get("denoising_gpu", {})
            return status.get("available", False), (
                status.get("reason") or "Requires bm3d-cupy, CuPy and a visible CUDA GPU"
            )
        item = self.denoise_combo.model().item(self.denoise_combo.findText(name))
        if item is None:
            return False, "Select a projection denoiser"
        return item.isEnabled(), item.toolTip()

    def _update_ring_capabilities(self, *_args):
        if self.session["demo"]:
            return
        from .stripe_preview import METHODS

        advanced = self._capabilities.get("advanced", {})
        cluster = self.prepare_target_combo.currentText() == "Cluster"
        gpu = self.denoise_combo.model().item(self.denoise_combo.findText(GPU_BM3D_LABEL))
        available, reason = self.local_denoiser_status(GPU_BM3D_LABEL)
        gpu.setEnabled(cluster or available)
        gpu.setToolTip("Requires bm3d-cupy and CuPy with CUDA on the cluster worker"
                       if cluster else "Uses one local CUDA GPU" if available else reason)
        for index in range(self.ring_combo.count()):
            label = self.ring_combo.itemText(index)
            method = METHODS[label][0]
            record = advanced.get(
                method,
                {"available": method in {"none", "sorting"}, "error": "Implementation unavailable"},
            )
            item = self.ring_combo.model().item(index)
            remote_gpu = method == "vo_gpu" and cluster
            item.setEnabled(remote_gpu or bool(record.get("available")))
            item.setToolTip(
                "Requires CuPy and CUDA in the cluster job"
                if remote_gpu else str(record.get("error") or "Available")
            )
        if (
            not self.session.get("scientific_recipe")
            and self.ring_combo.currentText() != GPU_VO_LABEL
            and not self._selected_backend_available(self.ring_combo)
        ):
            self.ring_combo.setCurrentText("None")
        self.prepare_review.stripes.set_capabilities({
            "vo_gpu": {"available": False, "error": "A local CUDA GPU and CuPy are required"},
            **advanced,
        })

    @staticmethod
    def _selected_backend_available(box):
        index = box.currentIndex()
        return index >= 0 and box.model().item(index).isEnabled()

    def _methods_for(self, backend):
        records = self._capabilities.get("backends", self._capabilities)
        record = records.get(backend.lower(), records.get(backend, {}))
        if isinstance(record, dict) and record.get("methods"):
            methods = record["methods"]
            return [method for method in methods if method != "RWLS + TV"]
        return {
            "LEAP": ["FBP", "RWLS", "SIRT", "MLTR", "ASDPOCS"],
            "TomoPy": ["gridrec", "fbp", "sirt"],
            "TomoCuPy": ["fourierrec", "lprec", "linerec"],
        }.get(backend, [])

    def _backend_changed(self, backend):
        if not self._live_ready or self.session["demo"]:
            return super()._backend_changed(backend)
        current = (
            self.session["reconstruction"].get("method")
            if self._updating
            else self.method_combo.currentText()
        )
        methods = self._methods_for(backend)
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        self.method_combo.addItems(methods)
        if current in methods:
            self.method_combo.setCurrentText(current)
        self.method_combo.blockSignals(False)
        if not self._updating:
            self.session["reconstruction"]["method"] = self.method_combo.currentText()
        self._apply_live_state()

    def _trial_methods_changed(self, backend):
        if not self._live_ready or self.session["demo"]:
            return super()._trial_methods_changed(backend)
        current = self.trial_method.currentText()
        self.trial_method.clear()
        self.trial_method.addItems(self._methods_for(backend))
        if current in self._methods_for(backend):
            self.trial_method.setCurrentText(current)
        self._apply_live_state()

    def _start_operation(
        self, title, operation, done, *, cancellable=True, show_activity=True, on_finished=None, browsing=False
    ):
        if self._live_task is not None:
            self.log("Wait for the active operation or cancel it before starting another.")
            return False
        self._live_done = done
        self._live_on_finished = on_finished
        self._showing_job = None
        self._live_task = _Task(operation, cancellable=cancellable)
        self._live_task.signals.progress.connect(self._task_progress)
        self._live_task.signals.finished.connect(self._task_finished)
        self.live_status.setText(title)
        self.live_progress.setRange(0, 0)
        self.live_progress.reset()
        self.live_progress.clear_timing(_PROGRESS_NOTE)
        # Keep the operator's drawer and splitter positions throughout the job.
        self.live_progress.setFormat("%p%")
        if show_activity:
            self.log(title)
        self._browsing_stage = browsing
        if browsing:
            self.radiography_process.sync_actions(ready=False, busy=True, real=True)
        else:
            self._apply_live_state()
        self._load_pool.start(self._live_task)
        return True

    @QtCore.Slot(object)
    def _task_progress(self, args):
        if self._closing:
            return
        message = str(args[-1]) if args else "Processing…"
        fraction = None
        if len(args) >= 3 and all(isinstance(x, (int, float)) for x in args[1:3]):
            fraction = args[1] / max(1, args[2])
        elif len(args) == 2 and isinstance(args[0], (int, float)):
            fraction = args[0]
        if fraction is not None:
            self.live_progress.setRange(0, 100)
            # Writes and result handoff can outlast the last counted step.
            value = min(99, max(0, int(fraction * 100)))
            self.live_progress.setValue(max(self.live_progress.value(), value))
        if self._live_task is not None and not self._live_task.cancel.is_set():
            self.live_progress.report(message, fraction=fraction, note=_PROGRESS_NOTE)
        self.live_status.setText(message)

    @QtCore.Slot(object, object)
    def _task_finished(self, result, error):
        if self._closing:
            self._live_task = self._live_done = self._live_on_finished = None
            return
        browsing = getattr(self, "_browsing_stage", False)
        self._browsing_stage = False
        callback = self._live_done
        on_finished = self._live_on_finished
        cancelled = self._live_task is not None and self._live_task.cancel.is_set()
        self._live_task = self._live_done = self._live_on_finished = None
        self.live_progress.setRange(0, 100)
        self.live_progress.reset()
        self.live_progress.clear_timing(_PROGRESS_NOTE)
        if error is not None:
            message = f"{'Cancelled' if cancelled else 'Operation failed'}: {error}"
            if isinstance(error, MemoryError) and not cancelled:
                message += " " + self._backend().local_memory_summary(self.memory_spin.value())
                message += ". See View → Resource budget."
            self.live_status.setText(message)
            if self.mode == "Radiography" and self.stage == "Process":
                self.radiography_process.status.setText(message)
            self.log(message)
        elif callback is not None:
            self.live_progress.setValue(100)
            try:
                callback(result)
                if self._live_task is None and not browsing:
                    super().log(self.live_status.text())  # Record; keep the callback's status.
            except Exception as exc:
                self.live_status.setText(f"Could not display result: {exc}")
                self.log(f"Could not display result: {exc}")
        if browsing and self.mode == "Radiography" and self.stage == "Process":
            if error is not None:
                self.radiography_process._pending_sample = False
                self.radiography_process.status.setText(self.live_status.text())
            self.radiography_process.sync_actions(ready=True, busy=False, real=True)
            return
        self._apply_live_state()
        if on_finished is not None and not cancelled:
            on_finished()
        if self._live_ready and not cancelled and error is None:
            self._refresh_gallery()
            self._show_job_progress()
        self._open_pending_volume()

    def cancel_live_operation(self):
        if self._live_task is not None and self._live_task.cancellable:
            self._live_task.cancel.set()
            self.live_progress.clear_timing(_PROGRESS_NOTE)
            self.live_status.setText("Cancellation requested; finishing the current block…")

    def choose_dataset_folder(self):
        start = self._source_directory(None if self.session.get("source_directories") else "projections")
        if start == Path.home():
            start = Path.home() / "orcd" / "scratch" / self.mode
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Open TIFF dataset folder",
            str(start if start.is_dir() else Path.home()),
        )
        if folder:
            previous = self.session.get("source_directories", {}).get("dataset")
            if previous and Path(folder).resolve() == Path(previous):
                self.refresh_dataset_directory()
            else:
                self.import_dataset_folder(folder)

    def refresh_dataset_directory(self):
        if self._live_task is not None or self.session["demo"]:
            return
        sources = self.session["sources"]
        tomography = self.mode == "Tomography"
        folders = self.session.get("source_directories", {})
        recursive = self.include_subfolders.isChecked()
        roots = {}
        if folders.get("dataset"):
            roots[folders["dataset"]] = set()
        for role, files in sources.items():
            if files and (role in folders or not folders.get("dataset")):
                root = folders.get(role, str(Path(files[-1]).parent))
                roots.setdefault(root, set()).add(role)
        known = {str(Path(path).resolve()) for files in sources.values() for path in files}
        known.update(self.session.get("radiography_exports", []))

        def scan(progress, cancel):
            import tifffile
            from .exporting import EXPORT_SCHEMA

            additions = {role: [] for role in sources}
            for root, roles in sorted(roots.items(), key=lambda item: -len(item[0])):
                if not Path(root).is_dir():
                    raise ValueError(f"Folder unavailable · {root}")
                discovered = self._backend().discover_dataset(root, recursive=recursive, cancel_event=cancel)
                for role, files in discovered["sources"].items():
                    target = (next(iter(roles)) if len(roles) == 1 and "projections" not in roles
                              and root != folders.get("dataset") else role)
                    for path in files:
                        if path in known or cancel.is_set():
                            continue
                        with tifffile.TiffFile(path) as tif:
                            description = tif.pages[0].description or ""
                        if EXPORT_SCHEMA in description or "neutron-imaging-gui/scientific-array" in description:
                            continue
                        known.add(path)
                        additions[target].append(path)
            return additions

        def loaded(additions):
            count = sum(map(len, additions.values()))
            if recursive != bool(folders.get("recursive")):
                self.session.setdefault("source_directories", {})["recursive"] = recursive
                self.mark_dirty()
            if not count:
                self.live_status.setText("No new TIFFs found. Current results retained.")
                return
            if tomography:
                self._clear_real_data(keep_processing_settings=True)
                self.session["geometry"]["adopted"] = False
                self.session["trials"] = []
                self._refresh_trials()
            for role, paths in additions.items():
                sources[role].extend(paths)
            self.session.setdefault("source_directories", {})["recursive"] = recursive
            self._live_result = None
            for key in ("radiography_cache", "radiography_replay", "radiography_result_settings"):
                self.session.pop(key, None)
            self.radiography_process.clear_stage_results()
            self._rebuild_tree()
            self._refresh_file_table()
            self._apply_live_state()
            self.mark_dirty()
            extra = ""
            if tomography and additions["projections"]:
                extra = f" {len(sources['projections'])} projections total. Check angles and the projection limit."
            self.live_status.setText(f"Added {count} TIFFs.{extra} Process again to include the new data.")

        self._start_operation("Checking for new TIFFs…", scan, loaded, show_activity=False)

    def import_dataset_folder(self, folder):
        recursive = self.include_subfolders.isChecked()

        def loaded(discovery):
            if not any(discovery["sources"].values()):
                self.live_status.setText("No TIFF images found in the selected dataset folder.")
                return
            replacing_dataset = self.session["demo"] or any(self.session["sources"].values()) or self.jobs
            if replacing_dataset and not self._confirm_discard():
                self.live_status.setText("Kept the current dataset.")
                return
            self._clear_real_data()
            self._job_timer.stop()
            self._active_job = None
            self.jobs.clear()
            self.session.pop("execution_jobs", None)
            self._reset_workspace_file()
            self.session["demo"] = False
            self.session["name"] = Path(folder).name
            self.session["display"].pop("radiography_crop_draft", None)
            self.session["display"].pop("radiography_crop_editing", None)
            self.session["source_directories"] = {"dataset": str(Path(folder).resolve()), "recursive": recursive}
            self._workspace_settings.setValue("workspace/import_folder", str(Path(folder).resolve()))
            self.session.pop("radiography_exports", None)
            self.session["sources"] = {
                key: list(discovery["sources"].get(key, []))
                for key in ("projections", "white", "dark")
            }
            self.session["pipeline"]["reference_method"] = "MAD adaptive"
            self._reset_sample_grouping()
            self.session["trials"] = []
            self.session["variants"] = []
            self.session["geometry"]["adopted"] = False
            if discovery.get("pixel_size_mm"):
                self.session["display"]["pixel_size_mm"] = discovery["pixel_size_mm"]
            self._apply_session()
            self._apply_capabilities()
            self.set_stage("Dataset")
            self.mark_dirty()
            self.live_status.setText(
                f"Loaded dataset sources · detector {discovery.get('shape', 'unknown')}"
            )

        self._start_operation(
            "Discovering TIFF dataset…",
            lambda _p, cancel: self._backend().discover_dataset(folder, recursive=recursive, cancel_event=cancel),
            loaded, show_activity=False,
        )

    def _reset_sample_grouping(self):
        # A previous dataset's explicit all-in-one override must never silently
        # combine unrelated samples when new TIFFs are added.
        self.session["pipeline"].update(merge_all_samples=False, combine_matching_scans=False)
        with QtCore.QSignalBlocker(self.radio_grouping):
            self.radio_grouping.setCurrentIndex(0)

    def _clear_real_data(self, *, keep_processing_settings=False):
        if self._live_ready:
            self.postprocessing.clear()
            self.volume_panel.set_volume(None)
            self._release_volume()
            self.postprocessing.section = "view"
            self.prepare_review.reset()
            self.reconstruction_comparison.set_result(None, None)
            self.reconstruction_comparison.set_candidates([])
            self.reconstruction_comparison.gallery.restore(None)
            self.reconstruction_comparison.levels.restore(None)
            self.reconstruction_comparison.linked_views.reset()
        self._live_result = self._dataset = self._dataset_projection = None
        self._pending_volume = None
        self.session["geometry"].pop("motion_shift_px", None)
        self.session["geometry"].pop("rigid_alignment", None)
        self._geometry_payload = None
        self._geometry_measurement = None
        self._geometry_signature = None
        self._trial_payloads.clear()
        self._real_run_dir = None
        self.session.pop("run_dir", None)
        self.session.pop("next_reconstruction_variant", None)
        self.session.pop("scientific_recipe", None)
        self.session.pop("saved_angles_deg", None)
        if self._live_ready and self.angle_source_combo.currentData() == "saved":
            with QtCore.QSignalBlocker(self.angle_source_combo):
                self.angle_source_combo.setCurrentIndex(self.angle_source_combo.findData("metadata"))
        self.session.pop("radiography_cache", None)
        self.session.pop("radiography_replay", None)
        self.session.pop("radiography_result_settings", None)
        if not keep_processing_settings:
            self.session["pipeline"].pop("radiography_dose_rois", None)
        self.session.pop("radiography_variants", None)
        self.session["display"].pop("radiography_process_step", None)
        self._radiography_step_state = self._radiography_step_session = None
        if self._live_ready:
            self.radiography_process.clear_stage_results()
        if not keep_processing_settings:
            self.session.pop("dose_roi_state", None)
        self.session.pop("prepare_view", None)
        self.session.pop("geometry_preview", None)
        self.session.pop("selected_trial", None)
        self.session.pop("volume_indices", None)
        self.session.pop("selected_reconstruction_stage", None)
        self.session.pop("postprocessing_section", None)
        self._dose_roi_active_loading = None
        self._dose_roi_preview = None
        self._dose_roi_recipe = None
        self._roi_generation += 1
        self._roi_pending_index = None
        if not keep_processing_settings:
            self._dose_roi_frame = None
            self._dose_roi_loading = None
            self.session["pipeline"]["dose"] = False
            self.session["display"].pop("roi", None)
            if self._live_ready:
                self.dose_check.setChecked(False)
        if self._live_ready:
            for canvas in (self.preprocess_a, self.preprocess_b, *self.trial_images):
                canvas.set_image(None, title="No scientific checkpoint")
            self.residual_plot.clear()
            self.compare_profile.clear()
            self.geometry_panel.set_real_data(None)
            self.volume_panel.set_volume(None)

    def add_source_paths(self, role, paths):
        if self._live_task is not None:
            self.log("Finish or cancel the active operation before changing sources.")
            return
        if role not in self.session["sources"]:
            raise ValueError("Unknown image role")
        paths = tuple(paths)
        recursive = self._live_ready and self.include_subfolders.isChecked()

        def added(found):
            self._add_discovered_sources(role, found)
            if found and not self.session["demo"]:
                first = Path(paths[0]).expanduser().resolve()
                directory = str(first if first.is_dir() else first.parent)
                directories = self.session.setdefault("source_directories", {})
                directories.update({role: directory, "last": directory, "recursive": recursive})
                self._workspace_settings.setValue("workspace/import_folder", directory)

        if self._live_ready and (len(paths) > 32 or any(Path(p).expanduser().is_dir() for p in paths)):
            self._start_operation(
                "Finding TIFF images…",
                lambda _p, cancel: discover_tiffs(paths, recursive=recursive, cancel_event=cancel),
                added, show_activity=False,
            )
            return
        added(discover_tiffs(paths, recursive=recursive))

    def _add_discovered_sources(self, role, paths):
        if not paths:
            self.live_status.setText("No TIFF images found in that selection.")
            return
        if set(paths).issubset(self.session["sources"][role]):
            return
        if self.session["demo"] and not self._confirm_discard():
            return
        # The base implementation asks before discarding a demo; confirmation
        # already happened while the current scientific state was intact.
        self._clear_real_data()
        self.session["trials"] = []
        if self.session["demo"]:
            from .workspace_model import default_session

            self.session = default_session()
            self.session["demo"] = False
            self.session["name"] = Path(paths[0]).parent.name
            self.session["stages"] = {"Radiography": "Dataset", "Tomography": "Dataset"}
            self._reset_workspace_file()
            self.jobs.clear()
            self._job_timer.stop()
            self._preview = None
        if self._live_ready and role == "projections":
            self._reset_sample_grouping()
        super()._add_discovered_sources(role, paths)
        if self._live_ready:
            self._apply_capabilities()
            self._apply_live_state()

    def clear_sources(self, role):
        if self._live_task is not None:
            return
        if self.session["demo"] or not self.session["sources"].get(role):
            return
        self._clear_real_data()
        self.session["trials"] = []
        super().clear_sources(role)
        self._refresh_trials()
        self.refresh_images()
        self.refresh_preprocessing()
        if self._live_ready:
            self._apply_live_state()

    def _new_run_directory(self):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        if self._project_root is not None:
            return self._project_root / f"{stamp}-{uuid.uuid4().hex[:8]}"
        checkout = Path(__file__).resolve().parents[2]
        root = checkout if (checkout / "pyproject.toml").is_file() else Path.cwd()
        return root / "runs" / stamp

    def _project_file_stem(self):
        name = re.sub(r"[^\w.-]+", "-", self.session["name"].lower())[:80]
        return name.strip(".-") or "workspace"

    def _workspace_save_destination(self):
        if self._project_root is None or self.session["demo"]:
            return super()._workspace_save_destination()
        run = Path(self.output_edit.text()).expanduser().resolve()
        project = run.parent.parent if run.parent.name == "variants" else run
        name = self._project_file_stem()
        if project.is_relative_to(self._project_root) and project.is_dir():
            return project / f"{name}.nig.json"
        return self._project_root / f"{name}-{run.name}.nig.json"

    def choose_output_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Checkpoint output directory", self.output_edit.text()
        )
        if folder:
            self.output_edit.setText(folder)
            self.session["workspace_dir"] = folder
            self.mark_dirty()
            self._apply_live_state()

    def choose_checkpoint(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Reopen checkpoint run", self.output_edit.text()
        )
        if folder:
            self.open_checkpoint(folder)

    def estimate_checkpoint_storage(self):
        try:
            recipe = self._recipe()
        except (ValueError, TypeError, KeyError) as exc:
            self.live_status.setText(str(exc))
            return
        saved = self._dataset.recipe if self._dataset is not None else None
        shape = None
        if (saved and saved["loading"] == recipe["loading"]
                and saved["input"]["projection_files"] == recipe["input"]["projection_files"]):
            shape = self._dataset.shape

        def display(report):
            def size(value):
                for unit in ("B", "KiB", "MiB", "GiB"):
                    if value < 1024:
                        return f"{value:.3g} {unit}"
                    value /= 1024
                return f"{value:.3g} TiB"

            n, h, w = report["shape"]
            prepare = sum(report["preparation"].values())
            total = prepare + sum(report["reconstruction"].values())
            lines = [f"{n} projections × {h} rows × {w} columns",
                     f"Preparation alone   {size(prepare)}",
                     f"All listed stages   {size(total)}",
                     f"Free on output filesystem   {size(report['output_free_bytes'])}", ""]
            for stages in (report["preparation"], report["reconstruction"]):
                lines.extend(f"{name}   {size(amount)}" for name, amount in stages.items())
            optional = {
                "Save filtered raw projections": report.get("optional_raw_bytes", 0),
                "Save pre-dose transmission": report.get("optional_flat_bytes", 0),
                "Save stripe correction separately": report.get("optional_striped_bytes", 0),
            }
            lines += [f"{name} adds   {size(amount)}" for name, amount in optional.items() if amount]
            lines.append("")
            for stage, amount in report.get("prepare_stage_ram", {}).items():
                lines.append(f"{stage} · additional working RAM   {size(amount)}")
            if not report.get("prepare_stage_ram"):
                lines.append("Per-stage RAM estimates need the source TIFF dimensions.")
            lines += [f"Attenuation RAM allowance   {size(report['attenuation_ram_bytes'])}",
                      "Prepare checks available memory at each stage. Filter and GPU workspaces depend on method settings."]
            lines += ["", "Uncompressed array sizes for one new branch. Compatible stages are reused. "
                      "Compression, filesystem overhead and quotas affect available space. "
                      "Volume estimates use the square reconstruction grid after any deskew crop. "
                      "Trials and exports take additional space."]
            self.live_status.setText(f"Estimated checkpoint arrays for one branch · {size(total)}")
            QtWidgets.QMessageBox.information(self, "Checkpoint storage estimate", "\n".join(lines))

        self._start_operation(
            "Estimating checkpoint storage…",
            lambda _p, _c: self._backend().checkpoint_storage_estimate(recipe, shape),
            display,
        )

    def _radiography_config(self, *, preview=False, through=None, placing_dose=False):
        """Reduction settings from the controls; shared by Process and ROI placement."""
        roi = self.session["display"].get("roi")
        pipeline = self.session["pipeline"]
        parameters = self._method_settings()
        normalize = self._radio_normalizes()
        included_steps = RADIOGRAPHY_PROCESS_STEPS
        if through is not None:
            included_steps = included_steps[:included_steps.index(through) + 1]
        denoise_method, denoise_params = (self._radiography_denoise_settings(parameters)
                                         if normalize and not preview and "denoise" in included_steps
                                         else ("none", None))
        from neutron_imaging_tools.resources import resolve_local_resources

        effective_resources = resolve_local_resources(self._resources(), process_cap=True)
        dose = normalize and not preview and "dose" in included_steps and self.dose_check.isChecked()
        overrides = pipeline.get("radiography_dose_rois", {})
        if self._dose_roi_frame != "native":
            roi = None
        if placing_dose and not roi:
            dose = False
        if dose and not roi:
            raise ValueError(
                "Set open-beam ROI on the left image in Dose first."
            )
        alignment = self.radiography_process.alignment.settings()
        enabled = alignment.pop("enabled")
        if (not normalize or not enabled or "alignment" not in included_steps
                or (through == "alignment" and not alignment["points_yx"] and alignment.get("method") != "grid")):
            alignment = None
        config = ReductionConfig(
            white_files=tuple(self.session["sources"]["white"]),
            white_alignment=alignment,
            dark_files=tuple(self.session["sources"]["dark"]),
            sample_files=tuple(self.session["sources"]["projections"]),
            normalize=normalize,
            merge_all_samples=self.radio_grouping.currentData() == "all",
            combine_matching_scans=self.radio_grouping.currentData() == "name",
            merge_method=MERGE_METHODS[self.reference_combo.currentText()],
            max_memory_mb=effective_resources["memory_gb"] * 1024,
            process_count=effective_resources["cpus"],
            use_multiprocessing=not preview and through is None and effective_resources["cpus"] > 1,
            gamma_filter=self.outlier_check.isChecked(),
            raw_filter={
                **parameters.get("outliers", {}),
                **pipeline.get("raw_filter", {}),
                **self._filter_control_settings("raw"),
            },
            normalized_filter={
                **parameters.get("normalized_outliers", {}),
                **pipeline.get("normalized_filter", {}),
                **self._filter_control_settings("normalized"),
            } if normalize and not preview and "normalized_filter" in included_steps else None,
            reference_params=deepcopy(parameters.get("reference_params", {})),
            denoise_method=denoise_method,
            denoise_params=denoise_params,
            dose_normalization=dose,
            dose_channel=pipeline.get("dose_channel", "auto"),
            dose_roi=tuple(int(v) for v in roi) if roi and not preview else None,
            dose_rois={name: tuple(bounds) for name, bounds in overrides.items()} if overrides and (dose or through == "dose") else None,
            crop=pipeline.get("radiography_crop"),
        )
        return config, effective_resources

    def _radiography_settings_snapshot(self):
        pipeline = self.session["pipeline"]
        settings = {
            "reference_method": self.reference_combo.currentText(),
            "outliers": self.outlier_check.isChecked(),
            "dose": self.dose_check.isChecked(),
            "radiography_crop": deepcopy(pipeline.get("radiography_crop")),
            "dose_channel": pipeline.get("dose_channel", "auto"),
            "radiography_dose_rois": deepcopy(pipeline.get("radiography_dose_rois", {})),
            "radiography_output": self.radio_output_combo.currentText(),
            "radiography_alignment": self.radiography_process.alignment.settings(),
            "merge_all_samples": self.radio_grouping.currentData() == "all",
            "combine_matching_scans": self.radio_grouping.currentData() == "name",
            "radiography_denoise": deepcopy(pipeline.get("radiography_denoise", {})),
            "advanced_settings": self._method_settings(),
        }
        for step in ("raw", "normalized"):
            key = f"{step}_filter"
            settings[key] = {**pipeline.get(key, {}), **self._filter_control_settings(step)}
        roi = self.session["display"].get("roi") if self._dose_roi_frame == "native" else None
        return {"pipeline": settings, "dose_roi": deepcopy(roi)}

    def _radiography_directory(self):
        if self.session_path:
            return Path(self.session_path).parent
        samples = self.session["sources"]["projections"]
        return Path(samples[0]).parent if samples else Path.home()

    def _radiography_export_directory(self):
        config = getattr(self._live_result, "config", None)
        files = getattr(config, "sample_files", ()) or self.session["sources"]["projections"]
        return Path(files[0]).expanduser().parent if files else self._radiography_directory()

    def _choose_reduction_folder(self, title):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, title, str(self._radiography_directory())
        )
        return Path(folder) / "reductions" if folder else None

    def save_radiography_settings(self):
        if self._live_task is not None:
            return
        try:
            data = encode_settings(self._radiography_settings_snapshot())
            self._save_processing_json(data, self._radiography_directory() / "radiography-settings.json")
        except (ValueError, OSError, TypeError, OverflowError) as exc:
            self.live_status.setText(f"Could not save settings: {exc}")

    def _save_processing_json(self, data, default_path):
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Export {self.mode.lower()} processing settings",
            str(default_path), "JSON (*.json)",
        )
        if not name:
            return
        path = Path(name).expanduser()
        if not path.suffix:
            path = path.with_suffix(".json")
            if path.exists():
                raise ValueError("Select the existing JSON file to confirm replacement.")
        if path.suffix.lower() != ".json":
            raise ValueError("Use a .json filename for processing settings.")
        if self.session_path and path.resolve() == Path(self.session_path).resolve():
            raise ValueError("Choose a different name from the workspace.")
        from .exporting import protect_input_files
        protect_input_files([path], self.session["sources"].values())
        output = QtCore.QSaveFile(str(path))
        if not output.open(QtCore.QIODevice.WriteOnly):
            raise OSError(output.errorString())
        data = data.encode("utf-8")
        if output.write(data) != len(data) or not output.commit():
            raise OSError(output.errorString())
        self.live_status.setText(f"Exported processing settings · {path.name}")

    def load_radiography_settings(self):
        if self._live_task is not None:
            return
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import radiography processing settings", str(self._radiography_directory()), "JSON (*.json)"
        )
        if not name:
            return
        try:
            settings = load_settings(name)
            # Ring removal belongs to tomography and is absent from portable files.
            try:
                current = self._method_settings()
            except ValueError:
                current = self.session["pipeline"].get("advanced_settings", {})
            if "ring" in current:
                settings["pipeline"]["advanced_settings"]["ring"] = current["ring"]
        except (ValueError, OSError, TypeError, OverflowError) as exc:
            self.live_status.setText(f"Could not load settings: {exc}")
            return
        self._radiography_step_state = None
        self.radiography_process.clear_stage_results()
        self._use_radiography_settings({"settings": settings})
        message = f"Loaded {Path(name).name} · Review settings before processing."
        if settings["dose_roi"] or settings["pipeline"]["radiography_crop"]:
            message = f"Loaded {Path(name).name} · Check crop and ROI on this detector."
        self.live_status.setText(message)

    def _stage_cache(self):
        if self._radiography_step_session is self.session and self._radiography_step_state:
            return self._radiography_step_state.copy()
        return {}

    def preview_radiography_step(self, stage, comparison="sample", *, advance=False, input_only=False, browsing=False, continue_after=False):
        from neutron_imaging_tools.resources import resource_context

        from .radiography_stages import process_all_groups, process_radiography_stage

        if self.session["demo"] or self._live_task is not None or self.mode != "Radiography":
            return
        sample, paths = self.radiography_process.selected_files()
        if not paths:
            return
        try:
            config, resources = self._radiography_config(through=stage, placing_dose=stage == "dose" and not advance)
            settings = self._radiography_settings_snapshot()
        except (ValueError, MemoryError, RuntimeError) as exc:
            if browsing:
                self.radiography_process.clear_stage_results()
                self.radiography_process.sync_settings()
            self.radiography_process.status.setText(str(exc))
            self.live_status.setText(str(exc))
            return
        session = self.session
        cache = self._stage_cache()
        downsample = self.downsample_previews.isChecked()
        previous = self.radiography_process.dose.trend
        step = stage.replace("_", " ")
        if browsing and stage == "dose" and previous and not input_only:
            try:
                view = previous.cached_view(config, sample, downsample=downsample)
            except OSError:
                view = None
            if view is not None:
                self.radiography_process.stage_result(sample, stage, comparison, view, settings=settings)
                self.live_status.setText(view.message)
                return

        def run(progress, cancel):
            with resource_context(resources):
                if advance and stage == "dose" and config.dose_roi is not None:
                    from .dose_trend import preview_dose

                    return preview_dose(config, sample, cache, previous, progress, cancel, advance=advance, downsample=downsample)
                if advance:
                    process_all_groups(config, stage, cache, progress, cancel)
                return process_radiography_stage(
                    config, stage, sample=sample, comparison=comparison, cache=cache,
                    progress=None if advance else progress, cancel_event=cancel, input_only=input_only,
                    downsample=downsample,
                ), None

        def show(output):
            result, trend = output
            if self.session is not session or self.radiography_process.selected_files() != (sample, paths):
                return
            self._radiography_step_session = session
            self._radiography_step_state = cache
            if stage == "dose" and advance:
                self.radiography_process.dose.trend = trend
            if advance:
                self.radiography_process.completed_through(stage)
            self.radiography_process.stage_result(
                sample, stage, comparison, replace(result, state=None), settings=settings,
            )
            self.live_status.setText(result.message)

            if continue_after and self.radiography_process.selected_stage() == stage:
                self.radiography_process._continue_settings()
            if advance:
                self.live_status.setText(f"{step.capitalize()} complete for {len(config.sample_groups())} groups. Inspect samples or continue.")

        title = f"Processing {step} for all groups…" if advance else f"Previewing {step} · {sample}…"
        if input_only:
            title = f"Loading {step} input · {sample}…"
        if advance and stage == "dose" and config.dose_roi:
            title = "Checking open-beam transmission across sample groups…"
        self.radiography_process.status.setText(title)
        self._start_operation(title, run, show, show_activity=False, browsing=browsing)

    def use_radiography_step_settings(self, stage, settings):
        """Restore the compared step without replacing choices in other tabs."""
        if self._live_task is not None:
            return
        fields, method = {
            "crop": (("radiography_crop",), None),
            "merge": (("reference_method", "merge_all_samples", "combine_matching_scans"), "reference_params"),
            "raw_filter": (("outliers", "raw_filter"), "outliers"),
            "alignment": (("radiography_alignment",), None),
            "normalize": (("radiography_output",), None),
            "dose": (("dose", "radiography_dose_rois"), None),
            "normalized_filter": (("normalized_filter",), "normalized_outliers"),
            "denoise": (("radiography_denoise",), "denoise_params"),
        }.get(stage, ((), None))
        if not fields:
            return
        try:
            current = self._radiography_settings_snapshot()
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return
        source, target = settings["pipeline"], current["pipeline"]
        target.update({field: deepcopy(source[field]) for field in fields})
        if method is not None:
            expert = target["advanced_settings"]
            selected = source["advanced_settings"]
            if method in selected:
                expert[method] = deepcopy(selected[method])
            else:
                expert.pop(method, None)
        if stage == "dose":
            target["dose_channel"] = source.get("dose_channel", "auto")
            current["dose_roi"] = deepcopy(settings.get("dose_roi"))
        self._use_radiography_settings({"settings": current})
        return True

    def test_radiography_settings(self):
        """Run the same reduction as Process dataset on one complete sample group."""
        if self.session["demo"] or self._live_task is not None:
            return
        sample, paths = self.radiography_process.selected_files()
        if not paths:
            return
        try:
            settings = self._radiography_settings_snapshot()
            config, resources = self._radiography_config()
            config = replace(config, sample_files=paths)
            config.validate()
        except (ValueError, MemoryError, RuntimeError) as exc:
            self.live_status.setText(str(exc))
            return
        variants = self.session.get("radiography_variants", [])
        number = max((entry["number"] for entry in variants), default=0) + 1
        filters = [config.merge_method.replace("_", " ").title(), self.radio_grouping.currentText()]
        if config.gamma_filter:
            filters.append("raw outliers")
        if config.white_alignment:
            filters.append("aligned white")
        if (config.normalized_filter or {}).get("enabled"):
            filters.append("transmission outliers")
        if config.dose_normalization:
            filters.append("dose")
        if config.denoise_method != "none":
            filters.append(config.denoise_method.replace("_", " "))
        record = {"number": number, "sample": sample, "summary": " · ".join(filters),
                  "normalize": config.normalize, "settings": settings}
        keep = self.radio_save_checkpoint.isChecked()

        def run(progress, cancel):
            from neutron_imaging_tools.resources import resource_context

            with resource_context(resources):
                return run_reduction(config, progress=progress, cancel_event=cancel, interactive=True)

        def store(result):
            if not keep and result.replay is not None:
                saved({"replay": result.replay})
                return
            root = self._choose_reduction_folder("Choose a folder for this lossless variant")
            if root is None:
                self.live_status.setText("Variant save cancelled.")
                return
            target = root / "variants" / uuid.uuid4().hex

            def write(_progress, cancel):
                from .processing import save_reduction_checkpoint

                return {"checkpoint": save_reduction_checkpoint(result, target, cancel_event=cancel)}

            self._start_operation(f"Saving variant {number:02d}…", write, saved, show_activity=False)

        def saved(storage):
            record.update(storage)
            self.session.setdefault("radiography_variants", []).append(record)
            self._rebuild_tree()
            self.mark_dirty()
            self.live_status.setText(f"Saved radiography variant {number:02d} · {sample}")

        self._start_operation(f"Running variant {number:02d} · {sample}…", run, store,
                              show_activity=False)

    def compare_radiography_variants(self, focused=None):
        from .radiography_process import RadiographyComparisons

        records = self.session.get("radiography_variants", [])
        if not records or self._live_task is not None:
            return
        dialog = RadiographyComparisons(records, focused=focused, parent=self)
        try:
            if dialog.exec_() == QtWidgets.QDialog.Accepted and dialog.chosen is not None:
                self._use_radiography_settings(dialog.chosen)
        finally:
            dialog.deleteLater()

    def _use_radiography_settings(self, variant):
        settings = variant["settings"]
        self.session["display"].pop("radiography_crop_editing", None)
        self.session["display"].pop("radiography_crop_draft", None)
        self.session["pipeline"].pop("radiography_alignment", None)
        self.session["pipeline"].pop("radiography_dose_rois", None)
        self.session["pipeline"]["dose_channel"] = "auto"
        self.session["pipeline"]["combine_matching_scans"] = False
        self.session["pipeline"].update(deepcopy(settings["pipeline"]))
        roi = settings.get("dose_roi")
        if roi is None:
            self.session["display"].pop("roi", None)
        else:
            self.session["display"]["roi"] = deepcopy(roi)
        self._dose_roi_frame = "native" if roi else None
        self._dose_roi_loading = None
        self.session["dose_roi_state"] = {"frame": self._dose_roi_frame, "loading": None}
        updating, self._updating = self._updating, True
        try:
            self.reference_combo.setCurrentText(settings["pipeline"]["reference_method"])
            self.outlier_check.setChecked(settings["pipeline"]["outliers"])
            self.dose_check.setChecked(settings["pipeline"]["dose"])
            self._load_radiography_controls()
        finally:
            self._updating = updating
        self._dose_roi_preview = None
        self._dose_roi_recipe = None
        self._roi_generation += 1
        self._roi_pending_index = None
        self.roi_readout.setText(f"Open-beam ROI · {', '.join(map(str, roi))}" if roi else "No open-beam ROI selected")
        self.set_stage("Process", "Radiography")
        self._apply_live_state()
        self.refresh_images()
        self.mark_dirty()
        if "number" in variant:
            self.live_status.setText(f"Loaded variant {variant['number']:02d} settings for all groups")
        else:
            self.live_status.setText("Restored previous step settings.")

    def run_radiography(self, *, inspect=False):
        try:
            config, effective_resources = self._radiography_config()
            settings = self._radiography_settings_snapshot()
        except (ValueError, MemoryError, RuntimeError) as exc:
            self.live_status.setText(str(exc))
            return
        try:
            config.validate()
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return
        normalize = config.normalize
        cache_root = None
        if self.radio_save_checkpoint.isChecked():
            cache_root = self._choose_reduction_folder("Choose a folder for the latest radiography result")
            if cache_root is None:
                self.live_status.setText("Processing cancelled. No result folder selected.")
                return
        panel = self.radiography_process
        selected = panel.selected_files()[0]
        stage, role = panel.selected_stage(), panel.comparison()
        stage_cache = self._stage_cache()
        downsample = self.downsample_previews.isChecked()

        def reduce(progress, cancel):
            from .processing import save_latest_reduction

            from neutron_imaging_tools.resources import resource_context

            with resource_context(effective_resources):
                result = run_reduction(config, progress=progress, cancel_event=cancel,
                                       interactive=True, stage_cache=stage_cache)
                preview = None
                if inspect:
                    from .radiography_stages import process_radiography_stage

                    preview = process_radiography_stage(config, stage, sample=selected, comparison=role,
                                                         cache=stage_cache, cancel_event=cancel, downsample=downsample)
                cache = None
                if cache_root is not None:
                    progress(0.99, "Saving radiography result…")
                    cache = save_latest_reduction(result, cache_root, cancel_event=cancel)
            return result, cache, preview

        def reduced(value):
            result, cache, preview = value
            self._radiography_step_session = self.session
            self._radiography_step_state = stage_cache
            self.radiography_process.completed_all()
            self.session["radiography_result_settings"] = settings
            self.session.pop("radiography_replay", None)
            if cache is None and result.replay is not None:
                self.session["radiography_replay"] = result.replay
            if cache is None:
                self.session.pop("radiography_cache", None)
            else:
                self.session["radiography_cache"] = cache
            self.session["radiography_roi"] = None
            first_reduction = self._live_result is None
            self._live_result = result
            # Leave ROI browsing before slider/product signals can request a raw
            # frame. Keep the saved native ROI, but invalidate in-flight reads.
            self._dose_roi_preview = None
            self._dose_roi_recipe = None
            self._dose_roi_active_loading = None
            self._roi_generation += 1
            self._roi_pending_index = None
            if first_reduction and self._dose_roi_frame != "native":
                self.session["display"].pop("roi", None)
                self._dose_roi_frame = None
                self.roi_readout.setText(
                    "Draw an open-beam ROI on the left image in Dose."
                )
            self._update_real_product_choices()
            self.frame_slider.setRange(0, max(0, len(result.products) - 1))
            self.product_combo.setCurrentText("Transmission" if normalize else "Merged counts")
            self.compare_check.setChecked(False)
            if inspect:
                panel.stage_result(selected, stage, role, replace(preview, state=None), settings=settings)
            else:
                self.set_stage("Review", "Radiography")
                self.refresh_images()
                self._restore_roi_rectangle()
            self._rebuild_tree()
            self.mark_dirty()
            self.live_status.setText(
                f"Reduction complete · {len(result.products)} group(s) · "
                + ("normalized with dark correction" if result.dark_correction_applied else
                   "normalized without dark correction" if normalize else "merged detector counts")
                + (" · save workspace to keep results" if cache is None else "")
            )

        self._start_operation(
            "Running radiography reduction…",
            reduce,
            reduced,
            show_activity=False,  # Local and quick; progress shows in the status bar.
        )

    def _update_real_product_choices(self):
        if self.session["demo"]:
            return
        radiography = self._live_result is not None and self.mode == "Radiography"
        choices = (
            ["Transmission", "Attenuation", "Merged counts", "White field"]
            if radiography
            else ["Transmission", "Attenuation"]
            if self._dataset
            else ["Raw detector image"]
        )
        if radiography:
            if self._live_result.white is None:
                choices = ["Merged counts"]
            elif not any(p.attenuation is not None for p in self._live_result.products.values()):
                choices.remove("Attenuation")
        if radiography and any(getattr(p, "denoised_transmission", None) is not None
                               for p in self._live_result.products.values()):
            choices[1:1] = ["Denoised transmission", "Denoising difference"]
        if radiography and self._live_result.dark_correction_applied:
            choices.append("Dark field")
        for box in (self.product_combo, self.left_product_combo):
            key = "left_product" if box is self.left_product_combo else "right_product"
            current = (self.session["display"].get(key, box.currentText())
                       if radiography and not self._radio_selections_restored else box.currentText())
            if radiography and current == "Combined sample":
                current = "Merged counts"
            box.blockSignals(True)
            box.clear()
            box.addItems(choices)
            if current in choices:
                box.setCurrentText(current)
            box.blockSignals(False)
            box.setToolTip(f"{box.accessibleName()}: {box.currentText()}")
        if radiography:
            names = list(self._live_result.products)
            for box in (self.left_group_combo, self.right_group_combo):
                key = "left_group" if box is self.left_group_combo else "right_group"
                current = (self.session["display"].get(key, box.currentText())
                       if radiography and not self._radio_selections_restored else box.currentText())
                box.blockSignals(True)
                box.clear()
                box.addItems(names)
                if current in names:
                    box.setCurrentText(current)
                box.blockSignals(False)
                box.setToolTip(f"{box.accessibleName()}: {box.currentText()}")
            self._radio_selections_restored = True

    def _uses_radiography_viewer(self):
        return (self._live_ready and not self.session["demo"] and self.mode == "Radiography"
                and self.stage == "Review" and self._live_result is not None
                and self._dose_roi_preview is None)

    def _radiography_view_changed(self, *_args):
        if self._uses_radiography_viewer() and not self._updating:
            display = self.session["display"]
            display["radiography_levels"] = self.radiography_viewer.levels.snapshot()
            display["radiography_link_zoom"] = self.link_zoom_check.isChecked()
            self.mark_dirty()

    def _apply_image_display(self, display):
        if self._uses_radiography_viewer():
            self.radiography_viewer.apply_display()
        else:
            super()._apply_image_display(display)

    def _link_image_views(self, enabled):
        if self._uses_radiography_viewer() and self.radiography_viewer.active:
            self.radiography_viewer.set_linked(enabled and self.compare_check.isChecked())
        else:
            super()._link_image_views(enabled)

    def reset_display(self):
        if self._uses_radiography_viewer():
            self.radiography_viewer.levels.reset()
            self.radiography_viewer.levels.set_colormap("gray")
            self.radiography_viewer.fit()
        else:
            super().reset_display()

    def refresh_images(self, *_args):
        scientific_view = self._uses_radiography_viewer()
        if self._live_ready and not scientific_view:
            self.review_analysis.set_pair()
            self.radiography_viewer.deactivate()
        if (
            self._live_ready
            and not self.session["demo"]
            and self._dose_roi_preview is not None
        ):
            self.image_b.set_image(self._dose_roi_preview, title="Raw projection · ROI placement")
            self.image_a.setVisible(False)
            self._link_image_views(self.link_zoom_check.isChecked())
            self.frame_label.setText(
                f"{self._dose_roi_index + 1} / {self._dose_roi_count} · ROI placement"
            )
            self._update_histogram_profile(self._dose_roi_preview)
            self._apply_display_to_canvases()
            return
        if (
            not self._live_ready
            or self.session["demo"]
            or (self._live_result is None and self._dataset is None)
        ):
            return super().refresh_images(*_args)
        kind = self.product_combo.currentText()
        if self._live_result is not None and self.mode == "Radiography":
            products = list(self._live_result.products.values())
            def selected(box, kind):
                position = max(0, box.currentIndex())
                product = products[min(position, len(products) - 1)]
                denoised = getattr(product, "denoised_transmission", None)
                arrays = {
                    "Transmission": product.transmission,
                    "Attenuation": product.attenuation,
                    "Merged counts": product.combined,
                    "White field": self._live_result.white,
                    "Dark field": self._live_result.dark,
                    "Denoised transmission": denoised,
                    "Denoising difference": (denoised - product.transmission
                                             if kind == "Denoising difference" and denoised is not None
                                             else None),
                }
                array = arrays.get(kind)
                return (product.combined if array is None else array), f"{product.name} · {kind}", position
            image, title, index = selected(self.right_group_combo, kind)
            left_kind = self.left_product_combo.currentText()
            if self.compare_check.isChecked():
                before, before_title, _ = selected(self.left_group_combo, left_kind)
            else:
                before, before_title = image, title
            if scientific_view:
                self.radiography_viewer.set_images(
                    (before, before_title, left_kind), (image, title, kind),
                    compare=self.compare_check.isChecked(), linked=self.link_zoom_check.isChecked(),
                )
            else:
                self.image_a.set_image(before, title=before_title)
            if scientific_view:
                if products:
                    crop = getattr(getattr(self._live_result, "config", None), "crop", None)
                    origin = (crop[0],crop[2]) if isinstance(crop,(tuple,list)) else (0,0)
                    batch = [(p.name, selected_image) for p, selected_image in
                             ((p, getattr(p, {"Transmission":"transmission", "Merged counts":"combined",
                                              "Attenuation":"attenuation", "Denoised transmission":"denoised_transmission"}.get(kind, ""), None))
                              for p in products)]
                    compare = self.compare_check.isChecked()
                    self.review_analysis.set_pair((before,image) if compare else (image,), origin=origin,
                        context=f"{before_title} vs {title}" if compare else title, group=products[index].name,
                        batch=batch if any(a is not None for _,a in batch) else None,
                        files=getattr(products[index],"files",None), navigate=self.right_group_combo.setCurrentIndex)
            self.image_a.title_label.setToolTip(before_title)
            count = len(products)
            self._apply_radiography_stage()
            self.session["display"].update(left_product=self.left_product_combo.currentText(),
                right_product=kind, left_group=self.left_group_combo.currentText(),
                right_group=self.right_group_combo.currentText())
        elif self._dataset is not None:
            index = min(self.frame_slider.value(), self._dataset.shape[0] - 1)
            image = self._dataset.projection(index, corrected=True)
            if kind == "Attenuation":
                image = -np.log(np.clip(image, 1e-6, None))
            cleared = getattr(self._dataset, "intermediates_cleared", False)
            self.image_a.set_image(None if cleared else self._dataset.projection(index, corrected=False),
                                   title="Normalized checkpoint cleared" if cleared else "Before preprocessing")
            title = f"{kind} · processed projection {index}"
            count = self._dataset.shape[0]
        else:
            return super().refresh_images(*_args)
        if not scientific_view:
            self.image_b.set_image(image, title=title)
        self.image_b.title_label.setToolTip(title)
        self.image_a.setVisible(self.compare_check.isChecked())
        if not scientific_view:
            self._link_image_views(self.link_zoom_check.isChecked())
        self.frame_label.setText(f"{index + 1} / {count}")
        if not scientific_view:
            self._update_histogram_profile(image)
        if not scientific_view:
            self._apply_display_to_canvases()

    def _right_group_changed(self, index):
        if (index >= 0 and self._live_ready and self.mode == "Radiography"
                and self._live_result is not None and self._dose_roi_recipe is None):
            self.frame_slider.setValue(index)

    def _frame_changed(self, value):
        if self._live_ready and self.mode == "Radiography" and self._live_result is not None and self._dose_roi_recipe is None:
            self.right_group_combo.setCurrentIndex(value)
        if self._live_ready:
            self.previous_frame_button.setEnabled(value > 0)
            self.next_frame_button.setEnabled(value < self.frame_slider.maximum())
        if self._live_ready and self._dose_roi_recipe is not None:
            self._request_roi_preview(value)
            return
        if (
            self._live_ready
            and not self.session["demo"]
            and (self._dataset is not None or self._live_result is not None)
        ):
            self.refresh_images()
        else:
            super()._frame_changed(value)

    def _preview_loaded(self, token, path, array, note):
        if self._source_preview_controls_slider():
            return super()._preview_loaded(token, path, array, note)
        if self._closing or token != self._load_token:
            return
        self._preview = array
        self._source_note = note
        self.data_canvas.set_image(
            array, title=Path(path).name if array is not None else "Preview unavailable"
        )
        self.input_note.setText(note)

    def _source_preview_controls_slider(self):
        return not (
            self._live_ready
            and not self.session["demo"]
            and (
                self._dose_roi_recipe is not None
                or self._dataset is not None
                or self._live_result is not None
            )
        )

    def _restore_roi_rectangle(self):
        roi = self.session["display"].get("roi")
        if not roi or self.image_b.image is None:
            return
        roi = list(roi)
        if self.mode == "Radiography" and self._live_result is not None and self._dose_roi_preview is None:
            crop = getattr(getattr(self._live_result, "config", None), "crop", None)
            if crop:
                x0, y0 = max(roi[0], crop[2]), max(roi[1], crop[0])
                x1, y1 = min(roi[0] + roi[2], crop[3]), min(roi[1] + roi[3], crop[1])
                if x1 <= x0 or y1 <= y0:
                    self.image_b.set_roi_visible(False)
                    return
                roi = [x0 - crop[2], y0 - crop[0], x1 - x0, y1 - y0]
        self._placing_dose_roi = True
        try:
            self.roi_check.setChecked(True)
            self.image_b.set_roi_visible(True)
            self.image_b.roi.blockSignals(True)
            self.image_b.roi.setPos(roi[:2])
            self.image_b.roi.setSize(roi[2:])
        finally:
            self.image_b.roi.blockSignals(False)
            self._placing_dose_roi = False

    def _request_roi_preview(self, index):
        self._roi_pending_index = index
        if self._roi_task is not None or self._dose_roi_recipe is None:
            return
        recipe = deepcopy(self._dose_roi_recipe)
        generation = self._roi_generation
        self._roi_pending_index = None
        self.live_status.setText(
            f"Loading selected projection {index + 1} / {self._dose_roi_count}…"
        )
        self._roi_task = _Task(
            lambda _p, _c: (generation, index, self._backend().preview_for_roi(recipe, index=index))
        )
        self._roi_task.signals.finished.connect(self._roi_preview_finished)
        self._load_pool.start(self._roi_task)

    @QtCore.Slot(object, object)
    def _roi_preview_finished(self, result, error):
        self._roi_task = None
        if self._closing or self._dose_roi_recipe is None:
            return
        if error is not None:
            self.live_status.setText(f"ROI projection unavailable: {error}")
        elif result[0] == self._roi_generation and result[1] == self.frame_slider.value():
            _, index, preview = result
            self._dose_roi_preview = preview["image"]
            self._dose_roi_index = index
            self.refresh_images()
            self.live_status.setText(
                f"ROI projection {index + 1} / {self._dose_roi_count} · {Path(preview['source_file']).name}"
            )
        pending = self._roi_pending_index
        self._roi_pending_index = None
        if pending is not None:
            self._request_roi_preview(pending)

    def _set_detector_crop(self, crop, *, editing=False):
        """Preserve the native footprint of a dose ROI within the retained crop."""
        if self.mode == "Radiography":
            self.session["pipeline"]["radiography_crop"] = list(crop) if crop else None
            self.session["display"]["radiography_crop_editing"] = editing and not crop
            self.live_status.setText("Detector crop updated." if crop else "Using the full detector.")
            self._apply_radiography_stage()
            self.mark_dirty()
            return
        old = deepcopy(self._dose_roi_loading)
        roi = deepcopy(self.session["display"].get("roi"))
        self.crop_edit.setText(f"{crop[0]}:{crop[1]},{crop[2]}:{crop[3]}" if crop else "")
        if old is not None and roi and self.mode == "Tomography":
            by, bx = old["binning"]
            previous = old.get("crop") or (0, 0, 0, 0)
            x, y, width, height = roi
            native = (previous[2] + x * bx, previous[0] + y * by,
                      previous[2] + (x + width) * bx, previous[0] + (y + height) * by)
            retained = crop or (0, native[3], 0, native[2])
            # Only fully retained binned pixels can contribute to dose estimation.
            x0 = int(np.ceil((max(native[0], retained[2]) - retained[2]) / bx))
            y0 = int(np.ceil((max(native[1], retained[0]) - retained[0]) / by))
            x1 = int(np.floor((min(native[2], retained[3]) - retained[2]) / bx))
            y1 = int(np.floor((min(native[3], retained[1]) - retained[0]) / by))
            if x1 > x0 and y1 > y0:
                self.session["display"]["roi"] = [x0, y0, x1 - x0, y1 - y0]
                self._dose_roi_frame = "processed"
                self._dose_roi_loading = self._roi_loading_signature(self._loading_options())
                self.roi_readout.setText("Dose ROI clipped and remapped to retained crop pixels.")
            else:
                self.roi_readout.setText("Crop excludes the dose ROI: draw a new open-beam ROI before preparing.")
        self.mark_dirty()
        self._apply_live_state()

    def _edit_dose_roi(self):
        if not self._live_ready or self.session["demo"]:
            return super()._edit_dose_roi()
        if self.mode == "Tomography":
            self._edit_tomography_dose_roi()
        else:
            self._edit_radiography_dose_roi()

    def _edit_radiography_dose_roi(self):
        panel = self.radiography_process
        if self.stage != "Process":
            self.set_stage("Process", "Radiography")
        panel.view_mode.setCurrentIndex(0)
        panel.open_step("dose")
        if panel.dose.grid is not None:
            panel.dose.start_drawing()
        else:
            panel._preview()

    def _edit_tomography_dose_roi(self):
        if self._live_task is not None:
            return
        review = self.prepare_review
        if self.stage != "Prepare":
            self.set_stage("Prepare", "Tomography")
        self.tomography_dose_check.setChecked(True)
        review.tabs.setCurrentIndex(review.tab_index["dose"])
        review.edit_dose()

    def _roi_changed(self, bounds):
        if self._placing_dose_roi:
            return
        if (self._live_ready and not self.session["demo"] and self.mode == "Radiography"
                and self._live_result is not None and self._dose_roi_preview is None
                and self._dose_roi_frame == "native" and self.session["display"].get("roi")):
            # The Review profile must not overwrite the shared detector ROI.
            self._update_roi_profile(bounds)
            return
        if (
            self._live_ready
            and not self.session["demo"]
            and self.mode == "Tomography"
            and self._dose_roi_active_loading is None
        ):
            return
        if self._live_ready and not self.session["demo"]:
            image = self.image_b.image
            try:
                x, y, width, height = bounds
                valid = (
                    image is not None
                    and all(np.isfinite(v) and float(v).is_integer() for v in bounds)
                    and min(x, y) >= 0
                    and min(width, height) > 0
                    and x + width <= image.shape[1]
                    and y + height <= image.shape[0]
                )
            except (TypeError, ValueError):
                valid = False
            if not valid:
                self._dose_roi_frame = None
                self._dose_roi_loading = None
                self.session["display"].pop("roi", None)
                self.roi_readout.setText(
                    "Draw a nonempty ROI entirely inside the displayed detector image."
                )
                self._apply_live_state()
                return
            bounds = [int(value) for value in bounds]
        local_bounds = bounds
        if (self._live_ready and self.mode == "Radiography" and self._live_result is not None
                and self._dose_roi_preview is None):
            crop = getattr(getattr(self._live_result, "config", None), "crop", None)
            if crop:
                bounds = [bounds[0] + crop[2], bounds[1] + crop[0], bounds[2], bounds[3]]
        super()._roi_changed(local_bounds)
        self.session["display"]["roi"] = list(bounds)
        if self._live_ready and not self.session["demo"]:
            self._dose_roi_frame = (
                "processed"
                if self._dose_roi_active_loading is not None and self.mode == "Tomography"
                else "native"
                if (self._live_result is not None or self._dose_roi_preview is not None) and self.mode == "Radiography"
                else None
            )
            if self._dose_roi_frame == "processed":
                self._dose_roi_loading = deepcopy(self._dose_roi_active_loading)
            if self._dose_roi_frame:
                x, y, width, height = bounds
                self.roi_readout.setText(
                    f"x={x}, y={y} · {width} × {height} {self._dose_roi_frame} pixels"
                )
            self._apply_live_state()

    def _export_review(self, *, figure, batch=False):
        if not self._uses_radiography_viewer():
            return
        from .exporting import build_export_manifest
        from .radiography_analysis import ReviewExport, RadiographyAnalysisSource

        result = self._live_result
        config = result.config
        if config is None or self.image_b.image is None:
            return
        pixel_size = self.pixel_spin.value() if self.session["display"].get("calibrated") else None
        spacing = (pixel_size, pixel_size) if pixel_size else None
        left = self.compare_check.isChecked() and self.review_tabs.pane.currentIndex() == 1
        analysis = self.review_analysis
        roi = tuple(analysis.regions[0]) if analysis.toggle.isChecked() else None
        source = RadiographyAnalysisSource.from_reduction(
            "A" if left else "B",
            (self.left_group_combo if left else self.right_group_combo).currentText(),
            (self.left_product_combo if left else self.product_combo).currentText(),
            (self.image_a if left else self.image_b).image,
            lambda: build_export_manifest(result), crop=config.crop, spacing_mm=spacing,
            initial_roi=roi,
        )
        output = self._radiography_export_directory()
        protected = [root / folder for root in {output, self._radiography_directory()}
                     for folder in ("reductions", "checkpoints")]
        if self._real_run_dir:
            protected.append(Path(self._real_run_dir) / "checkpoints")
        if cache := self.session.get("radiography_cache"):
            protected.append(cache)
        protected.extend(item["checkpoint"] for item in self.session.get("radiography_variants", ())
                         if "checkpoint" in item)
        exporter = ReviewExport(
            source, axis="Y" if analysis.axis.currentIndex() == 1 else "X",
            statistic=analysis.stat.currentText(), output_dir=output, products=result.products,
            figure_settings=self.session["display"].setdefault("radiography_figure", {}),
            source_groups=(
                *self.session["sources"].values(), config.sample_files, config.white_files, config.dark_files,
            ), protected_paths=protected,
            display=self.radiography_viewer.display_for_side(0 if left else 1), parent=self,
        )
        try:
            exporter.figureSaved.connect(self.mark_dirty)
            exporter._export(figure=figure, batch=batch)
            if exporter.status:
                self.review_tabs.status.setText(exporter.status)
        finally:
            exporter.deleteLater()

    def export_radiography(self):
        if self._live_result is None:
            return
        from .export_dialogs import BatchExportDialog
        from .exporting import export_reduction_batch

        result = self._live_result
        dialog = BatchExportDialog(
            initial_directory=self._radiography_export_directory(), parent=self,
            result=result,
        )
        accepted = dialog.exec() == QtWidgets.QDialog.Accepted
        dialog.deleteLater()
        if not accepted:
            return
        options = dialog.options()
        self._start_operation(
            "Exporting reduction products…",
            lambda _p, _c: export_reduction_batch(
                result, options.directory, categories=options.categories,
                use_subfolders=options.use_subfolders, embed_tiff_metadata=options.embed_tiff_metadata,
                companion_json=options.companion_json, overwrite=options.overwrite
            ),
            self._record_tiff_exports,
        )

    def _record_tiff_exports(self, result):
        paths = set(self.session.get("radiography_exports", []))
        paths.update(str(path.resolve()) for path in result["files"])
        self.session["radiography_exports"] = sorted(paths)
        self.live_status.setText(f"Exported {len(result['files'])} scientific TIFF products")
        self.mark_dirty()

    def preparation_action_state(self, recipe=None):
        """Describe the next Prepare action with a lightweight branch lookup."""
        from .preparation_runs import has_saved_preparation

        target = self.prepare_target_combo.currentText()
        label = ("Submit preparation to cluster" if target == "Cluster"
                 else "Prepare all selected projections")
        state = {"state": "ready", "label": label, "enabled": True, "message": "",
                 "run_dir": None, "recipe": None}
        if not all(self.session["sources"][role] for role in ("projections", "white")):
            state.update(state="blocked", enabled=False,
                         message="Add projections and white fields to prepare tomography.")
            return state
        try:
            recipe = self._recipe(snapshot_only=True) if recipe is None else recipe
            run_dir = str(preparation_directory(recipe))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            state.update(state="blocked", enabled=False, message=str(exc))
            return state
        state.update(run_dir=run_dir, recipe=recipe, message=f"Output branch · {run_dir}")
        if has_saved_preparation(run_dir):
            state.update(state="saved", label="Open saved preparation",
                         message=f"Verify and open the completed preparation at {run_dir}.")
            error = getattr(self, "_preparation_verification_errors", {}).get(run_dir)
            if error:
                state.update(label="Recheck saved preparation", message=error)
            if self._real_run_dir == run_dir and self._preparation_is_current(recipe):
                state.update(state="prepared", label="Preparation complete", enabled=False,
                             message=f"The prepared checkpoint is already open at {run_dir}.")
        else:
            job = next((job for job in self.jobs if job.get("stage") == "prepare"
                        and job.get("record", {}).get("run_dir") == run_dir
                        and not self._job_terminal(job.get("status", ""))), None)
            if job:
                state.update(state="queued", enabled=False, label="Preparation queued",
                             message=f"Preparation job {job['record'].get('job_id', '')} is {job['status']}.")
            elif any(not combo.model().item(combo.currentIndex()).isEnabled()
                     for combo in (self.ring_combo, self.denoise_combo)):
                reason = next(
                    combo.model().item(combo.currentIndex()).toolTip()
                    for combo in (self.ring_combo, self.denoise_combo)
                    if not self._selected_backend_available(combo)
                )
                state.update(state="blocked", enabled=False,
                             message=reason or "Select available preprocessing methods before preparing.")
        if self._live_task is not None:
            state["enabled"] = False
        return state

    def prepare_real_dataset(self, *, continue_geometry=False):
        if self._live_task is not None:
            return
        from .preparation_runs import (active_preparation_attempt, has_saved_preparation,
                                       preparation_action_lock, validate_saved_preparation)
        from .preparation_storage import scan_preparation_storage as preparation_storage

        action = self.preparation_action_state()
        mail_options = {}
        try:
            if action["state"] not in ("saved", "prepared"):
                self.processing_resources.validate(production=True)
            if action["state"] == "ready" and self.prepare_target_combo.currentText() == "Cluster":
                mail_options = self._slurm_email_options()
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return
        if not action["enabled"] and action["state"] != "prepared":
            self.live_status.setText(action["message"])
            return
        recipe = deepcopy(action["recipe"])
        loading_options = self._loading_options()
        self.prepare_review.source = self.prepare_review.source_key = None
        target = self.prepare_target_combo.currentText()
        self.session["prepare_target"] = target
        resources = deepcopy(self._resources())
        resources["gpus"] = self._prepare_gpu_count()
        self.session["prepare_gpus"] = self.prepare_gpu_spin.value()
        recipe["execution"].update(resources)
        jobs = deepcopy(self.jobs)
        cache = self.prepare_review.ram_store if self.processing_resources.ram else None

        def launch(progress, cancel):
            from neutron_imaging_tools import execution
            from neutron_imaging_tools.workflow import save_recipe

            run_dir = str(preparation_directory(recipe, reserve=True))
            recipe["output"]["directory"] = run_dir
            with preparation_action_lock(run_dir):
                if has_saved_preparation(run_dir):
                    try:
                        handle = self._backend().open_dataset(run_dir)
                        validate_saved_preparation(handle, recipe, progress=progress, cancel_event=cancel)
                        if not handle.has_stage(self._backend().PREPARED_ATTENUATION):
                            self._backend().complete_prepared_attenuation(
                                recipe, run_dir, progress=progress, cancel_event=cancel
                            )
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        return "invalid", run_dir, (
                            f"Cannot reuse the saved preparation in {run_dir}. "
                            f"Choose a new output folder to prepare again. {exc}"
                        )
                    report = preparation_storage(run_dir, cancel_event=cancel)
                    return "reopened", run_dir, (handle.summary, handle, report)
                active = active_preparation_attempt(run_dir, jobs, self._job_terminal)
                if active is not None:
                    return "queued", run_dir, active
                if target == "Cluster":
                    path = Path(run_dir) / "recipes" / f"prepare-{uuid.uuid4().hex}.json"
                    save_recipe(recipe, path)
                    record = execution.submit_slurm(path, run_dir, resources, until="prepare", **mail_options)
                    return "submitted", run_dir, record
                summary = self._backend().prepare_dataset(
                    recipe, run_dir, progress=progress, cancel_event=cancel,
                    **({"ram_source": cache} if cache is not None else {}),
                )
                handle = self._backend().open_dataset(run_dir)
                report = preparation_storage(run_dir, cancel_event=cancel)
                return "prepared", run_dir, (summary, handle, report)

        def launched(record, *, queued):
            job_id = record.get("job_id")
            if job_id and not any(job.get("record", {}).get("job_id") == job_id for job in self.jobs):
                self.jobs.append(
                    {
                        "name": f"Preparation {len(self.jobs) + 1}",
                        "stage": "prepare",
                        "target": "Cluster",
                        "status": record["status"],
                        "progress": 0,
                        "elapsed": 0,
                        "record": record,
                        "settings": recipe,
                        "started": time.time(),
                        "log": [
                            f"Frozen recipe: {record['recipe_path']}",
                            f"Run directory: {record['run_dir']}",
                        ],
                    }
                )
                self.session["execution_jobs"] = deepcopy(self.jobs)
                self._refresh_jobs()
                self.job_table.selectRow(len(self.jobs) - 1)
                self.mark_dirty()
            self.live_status.setText(
                f"Preparation job {job_id} is already {record['status']}." if queued and job_id
                else "A preparation submission is awaiting its scheduler receipt." if queued
                else f"Cluster preparation {job_id}: {record['status']}"
            )

        def prepared(result):
            outcome, run_dir, value = result
            if not hasattr(self, "_preparation_verification_errors"):
                self._preparation_verification_errors = {}
            if outcome == "invalid":
                self._preparation_verification_errors[run_dir] = value
                self.live_status.setText(value)
                return
            if outcome in ("queued", "submitted"):
                launched(value, queued=outcome == "queued")
                return
            self._preparation_verification_errors.pop(run_dir, None)
            summary, handle, report = value
            self._attach_preparation(recipe, loading_options, run_dir, handle, report)
            self.live_status.setText(
                f"{'Opened saved preparation' if outcome == 'reopened' else 'Preparation complete'}"
                f" · {summary.get('shape', self._dataset.shape)}"
            )
            self.prepare_review.show_images.setChecked(True)
            self.prepare_review.select_result()
            self.set_stage("Geometry" if continue_geometry else "Prepare", "Tomography")
            self.mark_dirty()

        self._start_operation(
            "Opening saved preparation…" if action["state"] in ("saved", "prepared")
            else "Submitting cluster preparation…" if target == "Cluster"
            else "Preparing scientific dataset…",
            launch,
            prepared,
            cancellable=target != "Cluster" or action["state"] in ("saved", "prepared"),
        )

    def _attach_preparation(self, recipe, loading_options, run_dir, handle, report):
        """Open the committed final stage for Geometry without repeating preparation."""
        getattr(self, "_preparation_verification_errors", {}).pop(run_dir, None)
        self.prepare_review.storage_dir, self.prepare_review.storage_report = run_dir, report
        self._dose_roi_preview = None
        self._dose_roi_active_loading = None
        self._dose_roi_recipe = None
        self._roi_generation += 1
        self.session["scientific_recipe"] = deepcopy(recipe)
        if self._real_run_dir != run_dir:
            self.session["geometry"].pop("motion_shift_px", None)
            self.session["geometry"].pop("rigid_alignment", None)
        self._real_run_dir = run_dir
        self.session["run_dir"] = run_dir
        self.output_edit.setText(run_dir)
        self.session["loading_options"] = {**loading_options, "output_dir": run_dir}
        previous_shape = self._dataset.shape if self._dataset is not None else None
        previous_loading = (
            (self._dataset.recipe or {}).get("loading", {}) if self._dataset is not None else {}
        )
        same_frame = self._roi_loading_signature(
            previous_loading
        ) == self._roi_loading_signature(recipe["loading"])
        self._geometry_measurement = None
        self._open_dataset_handle(
            handle, preserve_geometry=previous_shape == handle.shape and same_frame
        )

    def preview_method(self):
        if self.session["demo"]:
            return super().preview_method()
        self.prepare_real_dataset()

    def open_checkpoint(
        self, folder, *, preserve_settings=False, reconstruction_stage=None, on_finished=None
    ):
        preserve_geometry = self.session.get("run_dir") == str(Path(folder).expanduser().resolve())

        selected_stage = reconstruction_stage or (
            self.session.get("selected_reconstruction_stage") if preserve_settings else None
        )
        saved_mode, saved_stage = self.mode, self.stage

        def read(_p, _c):
            handle = self._backend().open_dataset(folder, reconstruction_stage=selected_stage)
            path = Path(folder)
            saved_recipe = (
                json.loads((path / "prepared-recipe.json").read_text())
                if (path / "prepared-recipe.json").exists()
                else None
            )
            measured = (
                json.loads((path / "measured-geometry.json").read_text())
                if (path / "measured-geometry.json").exists()
                else None
            )
            geometry = handle.volume_metadata.get("geometry") if handle.volume is not None else None
            from .preparation_storage import scan_preparation_storage as preparation_storage
            return handle, saved_recipe, measured, geometry, preparation_storage(folder, cancel_event=_c)

        def opened(value):
            handle, saved_recipe, measurement, reconstructed_geometry, report = value
            self.prepare_review.storage_dir = str(Path(folder).expanduser().resolve())
            self.prepare_review.storage_report = report
            if not preserve_settings:
                self._live_result = None
            self._geometry_payload = None
            self._geometry_measurement = None
            self.volume_panel.set_volume(None)
            self.session["demo"] = False
            self._real_run_dir = str(Path(folder).expanduser().resolve())
            self._next_attempt_scan = 0
            self.session["run_dir"] = self._real_run_dir
            if not preserve_settings:
                self.output_edit.setText(self._real_run_dir)
            self.session["selected_reconstruction_stage"] = handle.reconstruction_stage
            if saved_recipe is not None and not preserve_settings:
                self._restore_scientific_recipe(saved_recipe)
            geometry = reconstructed_geometry or measurement or (saved_recipe or {}).get("geometry")
            self._geometry_measurement = measurement
            self._open_dataset_handle(
                handle, geometry=geometry, preserve_geometry=preserve_geometry
            )
            self._apply_live_state()
            if reconstruction_stage and handle.volume is not None:
                self.set_stage("Results", "Tomography")
                derived = reconstruction_stage.startswith((CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX))
                self.postprocessing.open_section("compare" if derived else "view")
                self.live_status.setText(f"Volume ready · {handle.volume.shape} · {folder}")
                self.mark_dirty()
            else:
                if preserve_settings:
                    self.set_stage(saved_stage, saved_mode)
                else:
                    self.set_stage("Geometry", "Tomography")
                self.live_status.setText(f"Reopened checkpoint · {handle.shape}")
            if not preserve_settings:
                self.session.pop("radiography_cache", None)
                self.session.pop("radiography_replay", None)
                self.mark_dirty()

        self._start_operation(
            "Opening checkpoint…", read, opened, show_activity=False, on_finished=on_finished
        )

    def _restore_scientific_recipe(self, recipe):
        """Round-trip the scientific settings, including parameters outside the UI."""
        self.session["scientific_recipe"] = deepcopy(recipe)
        self.session["sources"] = {
            role: list(recipe["input"][key])
            for role, key in (
                ("projections", "projection_files"),
                ("white", "white_files"),
                ("dark", "dark_files"),
            )
        }
        loading = recipe["loading"]
        self.session["loading_options"] = {
            "binning": loading["binning"],
            "projection_stride": loading["stride"],
            "max_projections": loading["max_projections"],
            "crop": loading["crop"],
            "angle_source": "saved" if "angles_deg" in recipe["input"] else "metadata",
            "angle_key": recipe["input"].get("angle_key", "auto"),
            "angle_unwrap": recipe["input"].get("angle_unwrap", False),
            "angle_scale": recipe["input"].get("angle_scale", 1),
            "angle_offset_deg": recipe["input"].get("angle_offset_deg", 0),
        }
        if "angles_deg" in recipe["input"]:
            self.session["saved_angles_deg"] = list(recipe["input"]["angles_deg"])
        else:
            self.session.pop("saved_angles_deg", None)
        self._restore_processing_methods(recipe)
        geometry = recipe["geometry"]
        self.session["display"]["pixel_size_mm"] = geometry["pixel_size_mm"] / loading["binning"][1]
        self.session["display"]["pixel_height_mm"] = (
            geometry.get("pixel_height_mm", geometry["pixel_size_mm"]) / loading["binning"][0]
        )
        if "xy_crop" not in recipe["reconstruction"]:
            self.session["reconstruction"].pop("xy_crop", None)
        self.session["reconstruction"].update(recipe["execution"])
        if recipe["execution"].get("gpu_type"):
            self.session["reconstruction"]["gpu_types"] = [recipe["execution"]["gpu_type"]]
        self.session["name"] = Path(self._real_run_dir or recipe["output"]["directory"]).name
        self._load_live_options()
        self.partition_edit.setText(recipe["execution"].get("partition") or "")
        self.account_edit.setText(recipe["execution"].get("account") or "")
        self.python_edit.setText(recipe["execution"].get("python") or sys.executable)
        self._apply_session()

    def _restore_processing_methods(self, recipe):
        loading = recipe["loading"]
        preparation = recipe["preparation"]
        reference = {
            "mad_adaptive": "MAD adaptive",
            "mad": "MAD average",
            "median": "Median",
            "mean": "Mean",
        }
        ring = {
            "none": "None",
            "vo": "Vo · combined",
            "vo_gpu": GPU_VO_LABEL,
            "sorting": "Sorting",
            "fourier_wavelet": "Fourier-wavelet",
            "bm3d": "BM3D · multiscale"
            if preparation.get("ring", {}).get("multiscale") or preparation.get("ring", {}).get("mode") == "multiscale"
            else "BM3D · streak",
            "fourier_svd": "Fourier-SVD",
        }
        denoise = {code: title for title, code in DENOISE_CODES.items()}
        self.session["pipeline"].update(
            white_alignment_enabled=preparation.get("white_alignment") is not None,
            white_alignment_text=json.dumps(preparation.get("white_alignment") or {
                "method": "grid", "points_yx": [],
                "projection_index": 0, "half": 32, "smooth_sigma": 2.0,
                "subpixel": True, "shift_mode": "fourier"}, indent=2),
            reference_method=reference.get(preparation["reference_method"], "MAD adaptive"),
            outliers=bool(preparation["outliers"]["enabled"]),
            raw_filter=deepcopy(preparation["outliers"]),
            normalized_filter=deepcopy(preparation.get("normalized_outliers", {"enabled": False})),
            dose=preparation.get("dose_roi") is not None,
            ring_method=ring.get(preparation["ring_method"], "None"),
            denoising=denoise.get(preparation["denoise"], "None"),
            advanced_settings={
                "ring": deepcopy(preparation.get("ring", {})),
                "denoise_params": deepcopy(preparation.get("denoise_params", {})),
                "outliers": deepcopy(preparation.get("outliers", {})),
                "normalized_outliers": deepcopy(preparation.get("normalized_outliers", {})),
                "reference_params": deepcopy(preparation.get("reference_params", {})),
            },
        )
        if self.reference_combo.findText("MAD average") < 0:
            self.reference_combo.addItem("MAD average")
        roi = preparation.get("dose_roi")
        if roi:
            y0, y1, x0, x1 = roi
            self.session["display"]["roi"] = [x0, y0, x1 - x0, y1 - y0]
            self._dose_roi_frame = "processed"
            self._dose_roi_loading = self._roi_loading_signature(loading)
        else:
            self.session["display"].pop("roi", None)
            self._dose_roi_frame = None
            self._dose_roi_loading = None
        self._dose_roi_active_loading = None
        self._dose_roi_preview = None
        geometry = recipe["geometry"]
        self.session["geometry"]["correction"] = (
            "Resample projections" if geometry["correction"] == "resample" else "Model in LEAP"
        )
        estimator_labels = {"consensus": "Multi-pair consensus", "phase_correlation": "Phase correlation",
                            "vo": "Vo Fourier consistency", "learned": "Learned center picker",
                            "leap": "LEAP conjugate rays"}
        if geometry.get("estimator") in estimator_labels:
            self.session["geometry"]["estimator"] = estimator_labels[geometry["estimator"]]
        reconstruction = deepcopy(recipe["reconstruction"])
        self.session["reconstruction"].pop("chunk_mode", None)
        self.session["reconstruction"].pop("rwls_noise_ratio", None)
        self.session["reconstruction"].pop("rwls_reference_key", None)
        if "rwls_noise_ratio" in reconstruction:
            reconstruction["rwls_reference_key"] = reference_key(self.session["sources"], loading)
        reconstruction["backend"] = {"leap": "LEAP", "tomopy": "TomoPy", "tomocupy": "TomoCuPy"}[
            reconstruction["backend"].lower()
        ]
        self.session["reconstruction"].update(reconstruction)

    def _open_dataset_handle(self, handle, *, geometry=None, preserve_geometry=False):
        self._dataset = handle
        self._dataset_projection = handle.projection(0)
        count, height, width = handle.shape
        self.row_slider.setRange(0, height - 1)
        self.row_slider.setValue(height // 2)
        self.frame_slider.setRange(0, count - 1)
        if not preserve_geometry:
            self.session["geometry"].pop("motion_shift_px", None)
            self.session["geometry"].pop("rigid_alignment", None)
            if (geometry or {}).get("rigid_alignment"):
                self.session["geometry"]["rigid_alignment"] = deepcopy(geometry["rigid_alignment"])
            if (geometry or {}).get("motion_shift_px"):
                self.session["geometry"]["motion_shift_px"] = geometry["motion_shift_px"]
            self.session["geometry"]["rows"] = [height // 8, height // 2, height * 7 // 8]
            center = (geometry or {}).get(
                "center_col", (geometry or {}).get("center", (width - 1) / 2)
            )
            roll = (geometry or {}).get("roll_deg", (geometry or {}).get("roll", 0))
            self.session["geometry"].pop("adopted_values", None)
            self.session["geometry"].update(
                center=center if center is not None else (width - 1) / 2,
                roll=roll or 0,
                adopted=False,
            )
        rows = self.session["geometry"]["rows"]
        if len(rows) != 3 or any(not 0 <= row < height for row in rows):
            self.session["geometry"]["rows"] = [height // 8, height // 2, height * 7 // 8]
        self.center_spin.setValue(self.session["geometry"]["center"])
        self.roll_spin.setValue(self.session["geometry"]["roll"])
        self._geometry_payload = None
        self._geometry_signature = None
        self._present_geometry()
        self._update_real_product_choices()
        self._apply_capabilities()
        self.refresh_images()
        self.refresh_preprocessing()
        self._update_volume_view(handle)
        self._rebuild_tree()

    def _update_volume_view(self, handle, *, indices=None):
        metadata = handle.volume_metadata
        title = "Cropped reconstruction" if "volume_crop" in metadata else "Reconstruction"
        filtering = metadata.get("volume_postprocessing")
        postprocessed = (handle.reconstruction_stage or "").startswith(WORKING_PREFIX)
        if postprocessed:
            title = POSTPROCESSED_VOLUME_TITLE
        if filtering and filtering.get("method") != "crop":
            from .volume_postprocessing import POSTPROCESS_METHODS

            method = POSTPROCESS_METHODS.get(filtering.get("method"))
            if not postprocessed:
                title = f"Filtered {title.lower()}"
            if method:
                title += f" · {method}"
        self.volume_panel.set_volume(
            handle.volume,
            pixel_size_mm=handle.pixel_size_mm or 0.05,
            pixel_spacing_mm=handle.volume_spacing_mm,
            index_origin=handle.volume_index_origin,
            world_origin_mm=handle.volume_world_origin_mm,
            label=title,
            indices=indices,
        )

    def refresh_preprocessing(self, *_args):
        if not self._live_ready or self.session["demo"] or self._dataset is None:
            return super().refresh_preprocessing(*_args)
        row = min(self.row_slider.value(), self._dataset.shape[1] - 1)
        if self.preprocess_view.currentText() == "Attenuation sinogram":
            self.row_label.setText(f"{row} / {self._dataset.shape[1] - 1}")
            self.residual_plot.clear()
            self.compare_profile.clear()
            self.preprocess_a.set_image(self._dataset.sinogram(row), title="Prepared transmission")
            key = self._backend().PREPARED_ATTENUATION
            if self._dataset.has_stage(key):
                values = self._dataset.stage(key)["projections"][:, row, :]
                self.preprocess_b.set_image(values, title="Attenuation · −log(transmission)")
                self.preview_note.setText(f"Saved attenuation · detector row {row}")
            else:
                self.preprocess_b.set_image(None, title="No saved attenuation in this preparation")
            return
        if self.preprocess_view.currentText() == "Attenuation":
            index = min(self.frame_slider.value(), self._dataset.shape[0] - 1)
            self.preprocess_a.set_image(self._dataset.projection(index), title="Prepared transmission")
            self.residual_plot.clear()
            self.compare_profile.clear()
            if self._dataset.has_stage(self._backend().PREPARED_ATTENUATION):
                values = self._dataset.stage(self._backend().PREPARED_ATTENUATION)["projections"][index]
                self.preprocess_b.set_image(values, title="Attenuation · −log(transmission)")
                self.preview_note.setText(f"Saved attenuation · projection {index + 1} of {self._dataset.shape[0]}")
            else:
                self.preprocess_b.set_image(None, title="No saved attenuation in this preparation")
            return
        if getattr(self._dataset, "intermediates_cleared", False):
            image = (self._dataset.projection(self.frame_slider.value())
                     if self.preprocess_view.currentText() == "Projection" else self._dataset.sinogram(row))
            self.preprocess_a.set_image(None, title="Normalized checkpoint cleared")
            self.preprocess_b.set_image(image, title="Retained prepared transmission")
            self.residual_plot.clear()
            self.compare_profile.clear()
            self.row_label.setText(f"{row} / {self._dataset.shape[1] - 1}")
            self.preview_note.setText("Final preparation retained. Earlier comparisons require source TIFFs.")
            return
        if self.preprocess_view.currentText() == "Projection":
            a = self._dataset.projection(self.frame_slider.value(), corrected=False)
            b = self._dataset.projection(self.frame_slider.value(), corrected=True)
        else:
            a = self._dataset.sinogram(row, corrected=False)
            b = self._dataset.sinogram(row, corrected=True)
        self.preprocess_a.set_image(a, title="Before preprocessing")
        self.preprocess_b.set_image(
            a - b if self.preprocess_view.currentText() == "Difference" else b,
            title="Difference"
            if self.preprocess_view.currentText() == "Difference"
            else "Prepared checkpoint",
        )
        self.row_label.setText(f"{row} / {self._dataset.shape[1] - 1}")
        self.preview_note.setText(f"Actual checkpoint arrays · {self._real_run_dir}")
        self.residual_plot.clear()
        self.compare_profile.clear()
        self.residual_plot.plot(np.nanmean(a - b, axis=0), pen="#57c9bc")
        self.compare_profile.plot(np.nanmean(a, axis=0), pen="#8498b5")
        self.compare_profile.plot(np.nanmean(b, axis=0), pen="#57c9bc")

    def _present_geometry(self):
        if self._dataset is None:
            return
        payload = self._geometry_payload or {}
        self.geometry_panel.set_real_data(
            self._dataset_projection,
            geometry={
                **(self._geometry_measurement or {}),
                "center": self.center_spin.value(),
                "center_col": self.center_spin.value(),
                "roll_deg": self.roll_spin.value(),
                "pixel_width": self._dataset.pixel_size_mm,
                "pixel_height": self._dataset.pixel_height_mm,
                "loading": (self._dataset.recipe or {}).get("loading"),
            },
            slices=payload.get("images"),
            rows=self.session["geometry"]["rows"],
            pixel_size_mm=self._dataset.pixel_size_mm or 0.05,
            pixel_height_mm=self._dataset.pixel_height_mm,
        )

    def _export_registered(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export registered transmission", "registered.h5", "HDF5 (*.h5)"
        )
        if not path:
            return
        try:
            recipe = self._recipe(snapshot_only=True)
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return
        run_dir = self._real_run_dir

        def export(progress, cancel):
            from neutron_imaging_tools.rigid_geometry import export_registered_exchange

            return export_registered_exchange(recipe, run_dir, path, progress, cancel)

        self._start_operation(
            "Exporting registered transmission…", export,
            lambda saved: self.live_status.setText(f"Saved {saved} · apply minus log once in TomoCuPy"),
        )

    def _clear_rigid_motion(self):
        self.session["geometry"].pop("rigid_alignment", None)
        self.session["geometry"].pop("motion_shift_px", None)
        self._motion_changed()
        self.live_status.setText("Motion correction disabled · reconstruct rows to compare")

    def _motion_changed(self):
        self.session["geometry"]["adopted"] = False
        self.session.pop("geometry_preview", None)
        self._geometry_changed()
        self._apply_live_state()
        self._rebuild_tree()
        self.mark_dirty()

    def _fit_rigid_motion(self):
        handle = self._dataset
        if handle is None or self._live_task is not None:
            return
        geometry = self.session["geometry"]
        dialog = RigidAlignmentDialog(self, handle.shape, geometry)
        accepted = dialog.exec() == QtWidgets.QDialog.Accepted
        dialog.deleteLater()
        if not accepted:
            return
        options = dialog.options()
        auto_preview = dialog.preview_after_fit.isChecked()
        center, roll = self.center_spin.value(), self.roll_spin.value()
        initial = None
        if dialog.seed.isChecked():
            if geometry.get("rigid_alignment"):
                initial = geometry["rigid_alignment"]["poses"]
            elif geometry.get("motion_shift_px"):
                initial = np.zeros((handle.shape[0], 5))
                initial[:, 0] = -np.asarray(geometry["motion_shift_px"])
        workers = self.cpu_spin.value()
        memory_gb = self.memory_spin.value()

        def estimate(progress, cancel):
            from neutron_imaging_tools.rigid_alignment import fit_rigid_alignment

            data = handle.stage(self._backend().PREPARED_ATTENUATION)["projections"]
            fit = fit_rigid_alignment(
                data, handle.angles_deg, center, roll_deg=roll, initial=initial,
                aspect=handle.pixel_height_mm / handle.pixel_size_mm, workers=workers,
                progress=progress, cancel_event=cancel, memory_gb=memory_gb, **options,
            )
            fit["source_identity"] = handle.store.manifest("preprocessed")["identity"]
            return fit

        def estimated(fit):
            if (handle is not self._dataset or geometry is not self.session["geometry"]
                    or (center, roll) != (self.center_spin.value(), self.roll_spin.value())):
                self.live_status.setText("Geometry changed during fitting. Run alignment again.")
                return
            geometry.pop("motion_shift_px", None)
            geometry["rigid_alignment"] = fit
            self._motion_changed()
            self.live_status.setText("Rigid alignment active · reconstruct rows to verify before accepting")
            if auto_preview:
                leap = self._comparison_backend_item("LEAP")
                if leap is not None and leap.isEnabled():
                    self._reconstruct_trial(save=False, use_fbp=True)
                else:
                    self.log("Rigid fit retained. Automatic slice preview requires local LEAP and a GPU.")

        self._start_operation("Fitting rigid motion across all views…", estimate, estimated)

    def _track_motion(self):
        from .cylinder_motion import cylinder_shifts

        handle = self._dataset
        if handle is None or self._live_task is not None:
            return

        from .cylinder_motion_dialog import CylinderMotionDialog

        if self.session["geometry"].get("rigid_alignment"):
            return
        if min(handle.shape[1:]) < 9 or handle.shape[2] < 18:
            self.live_status.setText("Cylinder tracking requires at least 9 rows and 18 columns.")
            return
        previous = self._cylinder_selection
        try:
            image = handle.stage(self._backend().PREPARED_ATTENUATION)["projections"][0]
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            self.live_status.setText(str(exc))
            return
        dialog = CylinderMotionDialog(
            self, image, previous[1] if previous and previous[0] == self._real_run_dir else None
        )
        accepted = dialog.exec() == QtWidgets.QDialog.Accepted
        selection = dialog.selection()
        dialog.deleteLater()
        if not accepted or handle is not self._dataset:
            return
        left, stop, *rows = selection
        self._cylinder_selection = self._real_run_dir, selection

        def estimate(progress, cancel):
            data = handle.stage(self._backend().PREPARED_ATTENUATION)["projections"]
            return cylinder_shifts(data, handle.angles_deg, left, stop, rows,
                                   progress, cancel)

        def estimated(result):
            shifts, score = result
            if handle is self._dataset:
                self.session["geometry"]["motion_shift_px"] = shifts.tolist()
                self._motion_changed()
                self.live_status.setText(
                    f"Motion on · {shifts.min():+.2f} to {shifts.max():+.2f} px · "
                    f"minimum correlation {score:.2f} · reconstruct rows to verify"
                )

        self._start_operation("Tracking cylinder edges…", estimate, estimated)

    def _working_axis_signature(self):
        return (self.center_spin.value(), self.roll_spin.value(),
                tuple(self.session["geometry"]["rows"]), self.correction_combo.currentText(),
                self.session["geometry"].get("motion_shift_px"),
                self.session["geometry"].get("rigid_alignment"))

    def _geometry_changed(self, *_args):
        was_accepted = self.session["geometry"].get("adopted")
        super()._geometry_changed(*_args)
        if self._live_ready and not self.session["demo"] and self._dataset is not None:
            fit = self.session["geometry"].get("rigid_alignment")
            if (fit and not self._updating
                    and (abs(fit["center"] - self.center_spin.value()) > .001
                         or abs(fit["roll_deg"] - self.roll_spin.value()) > .0001)):
                self.session["geometry"].pop("rigid_alignment")
                self.session.pop("geometry_preview", None)
                self.live_status.setText("Center or roll changed · rigid alignment disabled. Refit motion.")
                self.rigid_note.hide()
                self.rigid_clear.hide()
                self.rigid_export.hide()
                self.rigid_button.setText("Fit 3D motion…")
                self.motion_button.setEnabled(self._live_task is None and self._preparation_is_current())
            signature = self._working_axis_signature()
            if signature != self._geometry_signature:
                self._geometry_signature = signature
                self._geometry_payload = None
                self._present_geometry()
            geometry = self.session["geometry"]
            accepted = geometry.get("adopted_values", {})
            if accepted.get("correction", self.correction_combo.currentText()) != self.correction_combo.currentText():
                geometry["adopted"] = False
            self._update_geometry_summary()
            if was_accepted and not geometry.get("adopted"):
                self._rebuild_tree()
                if self.live_status.text().startswith("Geometry accepted"):
                    self.live_status.setText("Geometry changed. Verify the preview and accept the new settings.")
            warnings = (self._geometry_measurement or {}).get("warnings", [])
            if warnings:
                self.geometry_state.setText(
                    self.geometry_state.text() + "\n" + "\n".join(str(value) for value in warnings)
                )

    @staticmethod
    def _geometry_values(geometry):
        fit = geometry.get("rigid_alignment")
        if fit:
            motion = "3D rigid fit"
            if fit.get("levels"):
                level = fit["levels"][-1]
                motion += f" · {max(level['grid'])} px · cycle {level['selected']}"
        elif geometry.get("motion_shift_px"):
            motion = "Cylinder tracking"
        else:
            motion = "No motion correction"
        return dict(center=geometry["center"], roll=geometry["roll"],
                    correction=geometry.get("correction", "Model in LEAP"), motion=motion)

    def _update_geometry_summary(self):
        geometry = self.session["geometry"]
        values = self._geometry_values(geometry)
        accepted = geometry.get("adopted_values") or {}
        active = geometry.get("adopted")
        title = "Accepted geometry" if active else "Working geometry"
        def describe(v):
            return (f"Center {v['center']:.3f} px · roll {v['roll']:+.4f}°"
                    + (f"\n{v['correction']} · {v['motion']}" if "motion" in v else ""))
        summary = f"{title}\n{describe(values)}"
        self.run_geometry_label.setText(summary)
        self.reconstruction_comparison.geometry_summary.setText(summary)
        if not active and accepted:
            summary = f"Previously accepted (inactive)\n{describe(accepted)}"
        self.geometry_state.setText(summary)
        dock = self.stage_docks
        if self.mode == "Tomography" and self.stage == "Geometry" and self.adopt_button.isEnabled():
            dock.show_geometry_state()

    def _geometry_rows_changed(self, rows):
        super()._geometry_rows_changed(rows)
        if self._live_ready and not self.session["demo"]:
            self._geometry_payload = None
            self._geometry_changed()
            self._present_geometry()

    def estimate_demo(self):
        if self.session["demo"]:
            return super().estimate_demo()
        if not self._preparation_is_current():
            return
        methods = {
            "Multi-pair consensus": "consensus",
            "LEAP conjugate rays": "leap",
            "Phase correlation": "phase_correlation",
            "Vo Fourier consistency": "vo",
            "Learned center picker": "learned",
        }
        method = methods[self.estimator_combo.currentText()]
        run_dir = self._real_run_dir
        settings = deepcopy(self.session["geometry"])
        resources = deepcopy(self._resources())

        def estimate(progress, cancel):
            from neutron_imaging_tools.resources import resource_context

            effective = self._backend().local_resources(resources, process_cap=True)
            with resource_context(effective):
                return self._backend().estimate_dataset_geometry(
                    run_dir, method, {**settings, "ncore": effective["cpus"], "memory_gb": effective["memory_gb"]},
                    progress=progress, cancel_event=cancel
                )

        def estimated(result):
            self._geometry_measurement = result
            edited = any(
                self.session["geometry"].get(key) != settings.get(key)
                for key in ("center", "roll", "rows")
            )
            if not edited:
                self.center_spin.setValue(result["center"])
                self.roll_spin.setValue(result.get("roll_deg", result.get("roll", 0)))
            self._present_geometry()
            roll_label = "retained roll" if result.get("tilt_estimated") is False else "measured roll"
            self.live_status.setText(
                f"Measured center {result['center']:.3f} px · {roll_label} {result.get('roll_deg', result.get('roll', 0)):+.4f}°"
                + (" · newer manual geometry retained" if edited else "")
            )
            if result.get("warnings"):
                self.live_status.setText(
                    self.live_status.text() + " · " + "; ".join(result["warnings"])
                )
                self.geometry_state.setText(
                    "Measured geometry warnings:\n" + "\n".join(result["warnings"])
                )
            WorkspaceWindow.log(self, str(result))  # Activity log only; keep the readable status.

        self._start_operation(
            "Estimating geometry from processed data…",
            estimate,
            estimated,
        )

    def preview_geometry(self):
        self._reconstruct_trial(save=False)

    def compare_reconstructions(self):
        panel = self.reconstruction_comparison
        if not panel.run_button.isEnabled() or self._live_task is not None:
            return
        from shutil import rmtree

        try:
            recipe = self._recipe(snapshot_only=True)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.live_status.setText(str(exc))
            return
        candidates, rows = panel.request()
        next_draft = candidates[panel.editors.currentIndex()]
        geometry = deepcopy(self.session["geometry"])
        geometry["correction"] = self.correction_combo.currentText()
        reconstruction = {key: value for key, value in recipe["reconstruction"].items()
                          if key not in {"xy_crop", "chunk_mode"}}
        recipes = [{
            **recipe,
            "reconstruction": {
                **reconstruction, **settings, "z_range": None, "chunk_size": len(rows),
            },
        } for settings in candidates]
        for candidate in recipes:
            config = candidate["reconstruction"]
            if not config["method"].upper().startswith("RWLS"):
                config.pop("rwls_noise_ratio", None)
        identifiers = [uuid.uuid4().hex for _ in recipes]
        preview_ids = identifiers[:2]
        pair = preview_ids if len(preview_ids) == 2 else None
        run_dir = self._real_run_dir
        backend = panel.backend.currentText()
        start_number = number_reconstruction_variants(self.session)
        batch_label = f"Variant {start_number:02d}" if pair is None else f"{len(identifiers)} variants"

        def reconstruct(progress, cancel):
            paths = []
            timings = {}
            try:
                previews = []
                for i, (identifier, candidate) in enumerate(zip(identifiers, recipes)):
                    if cancel.is_set():
                        raise InterruptedError("Reconstruction comparison canceled")
                    start = perf_counter()
                    label = f"Variant {start_number + i:02d} ({i + 1}/{len(recipes)})"

                    def report(fraction, message):
                        progress((i + 0.9 * fraction) / len(recipes), f"{label} · {message}")

                    payload = self._backend().reconstruct_preview(
                        run_dir, candidate, rows, progress=report, cancel_event=cancel, contiguous=True
                    )
                    payload["elapsed_seconds"] = perf_counter() - start
                    timings[identifier] = payload["elapsed_seconds"]
                    if previews:
                        self._check_comparison_results((previews[0], payload))
                    progress((i + 0.9) / len(recipes), f"Saving {label.lower()}…")
                    path = self._backend().save_trial(run_dir, identifier, payload, cancel_event=cancel)
                    paths.append(path)
                    payload["checkpoint"] = path
                    if i < 2:
                        previews.append(payload)
                if cancel.is_set():
                    raise InterruptedError("Reconstruction comparison canceled")
                return paths, previews, timings
            except BaseException:
                for path in paths:
                    rmtree(path, ignore_errors=True)
                raise

        def reconstructed(result):
            paths, payloads, timings = result
            self._discard_old_comparison_payloads(preview_ids)
            self._trial_payloads.update(zip(preview_ids, payloads))
            for number, (identifier, candidate, path) in enumerate(zip(identifiers, recipes, paths), start_number):
                settings = candidate["reconstruction"]
                self.session["trials"].append({
                    "id": identifier, "name": f"Variant {number:02d} · {panel.describe(settings)}",
                    "variant_number": number,
                    "elapsed_seconds": timings[identifier], "timed_slices": len(rows),
                    "demo": False, "backend": backend, "method": settings["method"], "geometry": geometry,
                    "parent": run_dir, "recipe": candidate, "checkpoint": path,
                    "comparison_candidate": True, "comparison_pair": pair if identifier in preview_ids else None,
                    "promoted": False,
                })
            panel.start_next_draft(next_draft)
            self._refresh_trials()
            if pair is not None:
                panel.set_result(pair, payloads)
            self._rebuild_tree()
            self.mark_dirty()
            slices = "slice" if len(rows) == 1 else "slices"
            self.live_status.setText(f"Saved {batch_label} · {len(rows)} {slices}")
            self.set_stage("Trials", "Tomography")
            if len(identifiers) != 2:
                panel.gallery.restore({"selected": identifiers[:9], "row": rows[0], "focus": identifiers[0]})
                panel.gallery.set_payloads(dict(zip(preview_ids, payloads)))
                panel.tabs.setCurrentWidget(panel.gallery)
            else:
                panel.tabs.setCurrentWidget(panel.view)

        self._start_operation(f"Reconstructing {batch_label}…", reconstruct, reconstructed,
                              show_activity=False)

    @staticmethod
    def _check_comparison_results(payloads):
        left, right = payloads
        rows = left["rows"]
        if (
            left["backend"] != right["backend"] or left["geometry"] != right["geometry"]
            or rows != right["rows"] or not rows
            or len(left["images"]) != len(rows) or len(right["images"]) != len(rows)
            or any(a.shape != b.shape for a, b in zip(left["images"], right["images"]))
        ):
            raise ValueError("Comparison requires the same geometry, detector rows and image grid")

    def _refresh_gallery(self):
        self._load_gallery_payloads(self.reconstruction_comparison.gallery.missing_payloads())

    def _load_gallery_payloads(self, identifiers):
        panel = self.reconstruction_comparison
        # Restoring the source checkpoint owns the worker before trial reads.
        if self._dataset is None and self.session.get("run_dir"):
            return
        if (self._closing or self._updating or self._live_task is not None or self.session["demo"]
                or self.mode != "Tomography" or self.stage != "Trials"
                or panel.tabs.currentWidget() is not panel.gallery):
            return
        missing = set(panel.gallery.missing_payloads())
        identifiers = [identifier for identifier in identifiers if identifier in missing]
        if not identifiers:
            return
        cached = {identifier: self._trial_payloads[identifier] for identifier in identifiers
                  if identifier in self._trial_payloads}
        if cached:
            panel.gallery.set_payloads(cached)
        paths = {trial["id"]: trial.get("checkpoint") for trial in self.session["trials"]
                 if trial.get("id") in identifiers and trial["id"] not in cached}
        if not paths:
            return

        def read(progress, cancel):
            payloads, errors = {}, []
            for index, (identifier, path) in enumerate(paths.items(), 1):
                if cancel.is_set():
                    return payloads, errors
                progress(index / len(paths), f"Opening saved variant {index}/{len(paths)}…")
                try:
                    payloads[identifier] = self._backend().load_trial(path) if path else None
                except (OSError, KeyError, TypeError, ValueError, MemoryError) as exc:
                    payloads[identifier] = None
                    errors.append(f"Could not open {path}: {exc}")
            return payloads, errors

        def loaded(result):
            payloads, errors = result
            panel.gallery.set_payloads(payloads)
            for error in errors:
                self.log(error)
            self.live_status.setText("Opened saved reconstruction variants" if not errors else errors[-1])

        self._start_operation("Opening saved reconstruction variants…", read, loaded,
                              show_activity=False, cancellable=False)

    def _open_gallery_pair(self, pair):
        gallery = self.reconstruction_comparison.gallery
        self._load_comparison_pair(pair, detector_row=gallery.detector_row, show=True)

    def _load_comparison_pair(self, pair, *, index=0, detector_row=None, show=False, on_finished=None):
        trials = {trial.get("id"): trial for trial in self.session["trials"]}
        if not isinstance(pair, list) or len(pair) != 2 or any(
            not isinstance(identifier, str) or identifier not in trials for identifier in pair
        ) or pair[0] == pair[1]:
            if on_finished is not None:
                on_finished()
            return
        gallery = self.reconstruction_comparison.gallery
        cached = [self._trial_payloads.get(identifier) or gallery.payload(identifier) for identifier in pair]

        def loaded(payloads):
            self._discard_old_comparison_payloads(pair)
            self._trial_payloads.update((identifier, payload) for identifier, payload in zip(pair, payloads)
                                        if payload is not None)
            panel = self.reconstruction_comparison
            reason = self._difference_reason(trials[pair[0]], trials[pair[1]], *payloads)
            panel.set_result(pair, payloads, index, detector_row=detector_row, difference_reason=reason)
            if show:
                panel.tabs.setCurrentWidget(panel.view)
                self.mark_dirty()
            self.live_status.setText("Reopened saved reconstruction comparison")

        if all(payload is not None for payload in cached):
            try:
                loaded(cached)
            except (ValueError, TypeError, KeyError) as exc:
                self.log(f"Could not display saved comparison: {exc}")
            self._apply_live_state()
            if on_finished is not None:
                on_finished()
            return
        def read(_progress, _cancel):
            result = []
            for identifier, payload in zip(pair, cached):
                try:
                    result.append(payload if payload is not None else
                                  self._backend().load_trial(trials[identifier]["checkpoint"]))
                except (OSError, KeyError, TypeError, ValueError, MemoryError):
                    result.append(None)
            return result

        self._start_operation("Opening saved reconstruction pair…", read, loaded,
                              show_activity=False, on_finished=on_finished)

    @staticmethod
    def _difference_reason(left_trial, right_trial, left, right):
        if left is None or right is None:
            return "A saved checkpoint could not be opened."
        if left["backend"] != right["backend"]:
            return "Difference requires compatible intensity units. Check each variant's units."
        if left_trial.get("parent") != right_trial.get("parent") or left["geometry"] != right["geometry"]:
            return "Difference requires a shared prepared dataset and reconstruction geometry."
        shared = set(left["rows"]).intersection(right["rows"])
        if not shared:
            return "Difference requires at least one shared detector row."
        if any(left["images"][left["rows"].index(row)].shape != right["images"][right["rows"].index(row)].shape
               for row in shared):
            return "Difference requires matching reconstruction grids."
        return ""

    def use_comparison_candidate(self, side):
        panel = self.reconstruction_comparison
        if panel.use_buttons[side].isEnabled():
            self.promote_trial(identifier=panel.chosen_pair()[side])

    def use_focused_reconstruction_variant(self):
        panel = self.reconstruction_comparison
        if panel.use_variant.isEnabled():
            self.promote_trial(identifier=panel.gallery.focused_variant)

    def _delta_baselines(self):
        return [trial for trial in self.session["trials"]
                if trial["backend"] == "LEAP" and trial.get("checkpoint")
                and trial["method"] != "RWLS + TV"
                and not (trial.get("recipe") or {}).get("reconstruction", {}).get("regularization")]

    def measure_reconstruction_delta(self):
        from .reconstruction_roi import ReconstructionROIDialog

        baselines = self._delta_baselines()
        panel = self.reconstruction_comparison
        candidate = panel.editors.currentWidget()
        if self._live_task is not None or not baselines or not candidate._regularized():
            return
        names = [trial["name"] for trial in baselines]
        name, accepted = QtWidgets.QInputDialog.getItem(
            self, "Choose baseline reconstruction", "Saved LEAP variant with TV off", names, 0, False
        )
        if not accepted:
            return
        trial = baselines[names.index(name)]

        def measure(payload):
            dialog = ReconstructionROIDialog(payload, parent=self)
            try:
                if dialog.exec_() == QtWidgets.QDialog.Accepted and panel.editors.indexOf(candidate) >= 0:
                    candidate.delta.setValue(dialog.suggested_delta)
                    self.live_status.setText(f"Set TV delta from {trial['name']}")
            finally:
                dialog.deleteLater()

        identifier = trial.get("id")
        payload = self._trial_payloads.get(identifier) or panel.gallery.payload(identifier)
        if payload is not None:
            measure(payload)
        else:
            self._start_operation("Opening TV-off baseline…",
                                  lambda _p, _c: self._backend().load_trial(trial["checkpoint"]),
                                  measure, show_activity=False)

    def _can_use_saved_trial(self, row):
        trials = self.session["trials"]
        if not 0 <= row < len(trials):
            return False
        trial = trials[row]
        return not self._is_comparison_candidate(trial) or trial["backend"] == "LEAP"

    @staticmethod
    def _is_comparison_candidate(trial):
        return bool(trial.get("comparison_candidate") or trial.get("comparison_pair"))

    def _discard_old_comparison_payloads(self, keep):
        for trial in self.session["trials"]:
            if self._is_comparison_candidate(trial) and trial["id"] not in keep:
                self._trial_payloads.pop(trial["id"], None)

    def create_trial(self, *_args, center=None, name=None):
        if self.session["demo"]:
            return super().create_trial(center=center, name=name)
        self._reconstruct_trial(save=True, name=name, center=center)

    def _reconstruct_trial(self, *, save, name=None, center=None, use_fbp=False):
        if self._dataset is None:
            return
        if not self._preparation_is_current():
            self.live_status.setText(
                "Prepare the changed loading / preprocessing settings before reconstructing rows."
            )
            return
        try:
            recipe = self._recipe()
            recipe["reconstruction"].pop("xy_crop", None)
            recipe["reconstruction"].pop("chunk_mode", None)
            recipe["reconstruction"].update(
                backend=self.trial_backend.currentText().lower(),
                method=self.trial_method.currentText(),
            )
            if not save and (use_fbp or has_pitch(recipe["geometry"].get("rigid_alignment"))):
                recipe["reconstruction"].update(backend="leap", method="FBP", regularization={})
            trial_method = self.trial_method.currentText().upper()
            if not recipe["reconstruction"]["method"].upper().startswith("RWLS"):
                recipe["reconstruction"].pop("rwls_noise_ratio", None)
            if self.trial_backend.currentText() != "LEAP" or trial_method in {"FBP", "SIRT"}:
                recipe["reconstruction"]["regularization"] = {}
            if center is not None:
                recipe["geometry"]["center"] = center
        except Exception as exc:
            self.live_status.setText(str(exc))
            return
        rows = list(self.session["geometry"]["rows"])
        if self._deskew_enabled():
            geo = recipe["geometry"]
            y0, y1, _, _ = deskew_bounds(
                self._dataset.shape[1:], geo["roll_deg"], geo["pixel_size_mm"],
                geo.get("pixel_height_mm", geo["pixel_size_mm"]),
            )
            if y1 <= y0 or any(row < y0 or row >= y1 for row in rows):
                self.live_status.setText(
                    f"Choose preview rows from {y0} through {y1 - 1} on the prepared detector."
                    if y1 > y0 else "No detector rows remain after resampling this roll."
                )
                return
        backend_name = self.trial_backend.currentText()
        method_name = self.trial_method.currentText()
        geometry = deepcopy(self.session["geometry"])
        geometry.update(
            center=recipe["geometry"]["center"], roll=recipe["geometry"].get("roll_deg", 0),
            correction=self.correction_combo.currentText(),
        )
        trial_name = name or self.trial_name.text().strip() or "Measured trial"
        identifier = uuid.uuid4().hex
        run_dir = self._real_run_dir
        show_sizes = self.project_size_check.isChecked()
        storage = self.prepare_review.storage_report if self.prepare_review.storage_dir == run_dir else None
        measured_attenuation = {name for name in (storage or {}).get("stages", {}) if name.startswith("attenuation-")}

        def reconstruct(progress, cancel):
            started = perf_counter()
            payload = self._backend().reconstruct_preview(
                run_dir, recipe, rows, progress=progress, cancel_event=cancel
            )
            payload["elapsed_seconds"] = perf_counter() - started
            if save:
                payload["checkpoint"] = self._backend().save_trial(run_dir, identifier, payload)
            report = None
            if show_sizes:
                from .preparation_storage import scan_preparation_storage

                cached = {path.name for path in (Path(run_dir) / "checkpoints").glob("attenuation-*")
                          if path.is_dir()}
                if cached != measured_attenuation:
                    report = scan_preparation_storage(run_dir, cancel_event=cancel)
            return payload, report

        def reconstructed(result):
            payload, report = result
            if report is not None and run_dir == self._real_run_dir:
                self.prepare_review.storage_report = report
                self.prepare_review.storage_dir = run_dir
            signature = (geometry["center"], geometry["roll"], tuple(rows), geometry["correction"],
                         geometry.get("motion_shift_px"), geometry.get("rigid_alignment"))
            current = self._working_axis_signature()
            if signature == current and run_dir == self._real_run_dir:
                self._geometry_signature = signature
                self._geometry_payload = payload
                self._present_geometry()
                self.mark_dirty()
            if save:
                self._trial_payloads[identifier] = payload
                self.session["trials"].append(
                    {
                        "id": identifier,
                        "name": trial_name,
                        "elapsed_seconds": payload["elapsed_seconds"], "timed_slices": len(rows),
                        "demo": False,
                        "backend": backend_name,
                        "method": method_name,
                        "geometry": geometry,
                        "parent": run_dir,
                        "recipe": deepcopy(recipe),
                        "checkpoint": str(payload["checkpoint"]),
                        "promoted": False,
                    }
                )
                self._refresh_trials()
                self._rebuild_tree()
                self.trial_table.selectRow(len(self.session["trials"]) - 1)
                panel = self.reconstruction_comparison
                panel.gallery.select_candidate(identifier)
                panel.tabs.setCurrentWidget(panel.gallery)
                self.set_stage("Trials", "Tomography")
                self.mark_dirty()
            self.live_status.setText(
                f"Reconstructed rows {', '.join(map(str, rows))} · {payload['backend']} {payload['method']}"
            )
            self._rebuild_tree()

        self._start_operation("Reconstructing selected detector rows…", reconstruct, reconstructed)

    def adopt_geometry(self):
        if self.session["demo"]:
            return super().adopt_geometry()
        if not self._preparation_is_current():
            return
        self.session["geometry"].update(
            adopted=True,
            adopted_values=self._geometry_values(self.session["geometry"]),
        )
        self._geometry_changed()
        self._apply_live_state()
        self.mark_dirty()
        self._rebuild_tree()
        self.log("Geometry accepted. Continue to Reconstruction Tuning to test reconstruction settings.")

    def _refresh_trials(self):
        next_number = number_reconstruction_variants(self.session)
        # The base table refresh selects its first row after unblocking signals.
        # Any saved selection is restored after the workspace checkpoint reads.
        previous_populating = self._populating_trials
        self._populating_trials = True
        try:
            super()._refresh_trials()
        finally:
            self._populating_trials = previous_populating
        if self._live_ready and not self.session["demo"]:
            panel = self.reconstruction_comparison
            panel.set_candidates(self.session["trials"])
            panel.number_drafts(next_number)
            if panel.pair and not set(panel.pair) <= {trial.get("id") for trial in self.session["trials"]}:
                panel.set_result(None, None)
            for row, trial in enumerate(self.session["trials"]):
                self.trial_table.setItem(
                    row,
                    4,
                    QtWidgets.QTableWidgetItem(
                        "Selected recipe" if trial.get("promoted") else "Saved checkpoint"
                    ),
                )
            row = self.trial_table.currentRow()
            trial = self.session["trials"][row] if 0 <= row < len(self.session["trials"]) else None
            if trial is not None and trial.get("id") in self._trial_payloads:
                self._trial_selected(row, 0)
            else:
                # Clear the current index as well as the visual selection so
                # clicking row zero emits currentCellChanged on the first click.
                blocked = self.trial_table.blockSignals(True)
                self.trial_table.clearSelection()
                self.trial_table.setCurrentCell(-1, -1)
                self.trial_table.blockSignals(blocked)
                for canvas in self.trial_images:
                    canvas.set_image(None, title="Select a saved variant to load its checkpoint")
                self.trial_note.setText("Select a saved variant to inspect its reconstructed slices.")
            self.promote_button.setEnabled(
                self._live_task is None and self._can_use_saved_trial(self.trial_table.currentRow())
            )

    def _trial_selected(self, row, column, *_args):
        if self._populating_trials and not self.session["demo"]:
            return
        if not self._live_ready or self.session["demo"]:
            if self._live_ready:
                self.reconstruction_comparison.saved_slice.hide()
                for canvas in self.trial_images:
                    canvas.show()
            return super()._trial_selected(row, column, *_args)
        if not 0 <= row < len(self.session["trials"]):
            return
        trial = self.session["trials"][row]
        self.promote_button.setEnabled(self._live_task is None and self._can_use_saved_trial(row))
        panel = self.reconstruction_comparison
        comparison = self._is_comparison_candidate(trial)
        payload = self._trial_payloads.get(trial.get("id"))
        if payload is None:
            panel.saved_slice.hide()
            checkpoint = trial.get("checkpoint")
            if checkpoint and Path(checkpoint).is_dir() and self._dataset is not None:
                identifier = trial.get("id")
                self._start_operation(
                    "Reading saved variant…",
                    lambda _p, _c: self._backend().load_trial(checkpoint),
                    lambda value: self._trial_loaded(identifier, value),
                )
            for canvas in self.trial_images:
                canvas.set_image(None, title="Saved variant on disk")
            self.trial_note.setText(f"Saved variant · {trial.get('checkpoint', '')}")
            return
        if comparison:
            with QtCore.QSignalBlocker(panel.saved_slice):
                panel.saved_slice.setRange(0, len(payload["rows"]) - 1)
            index = panel.saved_slice.value()
            images, rows = payload["images"][index:index + 1], payload["rows"][index:index + 1]
        else:
            images, rows = payload["images"], payload["rows"]
        panel.saved_slice.setVisible(comparison and len(payload["rows"]) > 1)
        for i, canvas in enumerate(self.trial_images):
            canvas.setVisible(i < len(images))
        for canvas, image, z in zip(self.trial_images, images, rows):
            canvas.set_image(image, title=f"Reconstructed row {z}")
        self.trial_note.setText(
            f"{trial['name']} · {trial['backend']} / {trial['method']} · actual reconstruction"
        )

    def _trial_loaded(self, identifier, payload):
        panel = self.reconstruction_comparison
        self._discard_old_comparison_payloads([identifier, *(panel.pair or [])])
        self._trial_payloads[identifier] = payload
        row = self.trial_table.currentRow()
        if (
            0 <= row < len(self.session["trials"])
            and self.session["trials"][row].get("id") == identifier
        ):
            self._trial_selected(row, 0)

    def _restore_trial_selection(self):
        identifier = self.session.get("selected_trial")
        if isinstance(identifier, str):
            panel = self.reconstruction_comparison
            if panel.tabs.currentWidget() is panel.gallery and panel.gallery.focused_variant is None:
                panel.gallery.select_candidate(identifier)
            for row, trial in enumerate(self.session["trials"]):
                if trial.get("id") == identifier:
                    self.trial_table.setCurrentCell(row, 0)
                    self._apply_live_state()
                    break

    def _restore_geometry_preview(self, on_finished):
        preview = self.session.get("geometry_preview")
        if self._dataset is None or not isinstance(preview, dict) or (
            preview.get("run_dir") != self._real_run_dir
            or not isinstance(preview.get("checkpoint"), str)
        ):
            on_finished()
            return
        checkpoint = preview["checkpoint"]
        signature = self._working_axis_signature()

        def restored(payload):
            payload["checkpoint"] = checkpoint
            if signature == self._working_axis_signature():
                self._geometry_signature = signature
                self._geometry_payload = payload
                self._present_geometry()
            for trial in self.session["trials"]:
                if trial.get("checkpoint") == checkpoint:
                    self._trial_payloads[trial["id"]] = payload
            self.live_status.setText("Reopened reconstructed geometry slices")

        self._start_operation(
            "Reading saved geometry slices…",
            lambda _p, _c: self._backend().load_trial(checkpoint),
            restored,
            show_activity=False,
            on_finished=on_finished,
        )

    def promote_trial(self, *, identifier=None):
        if self.session["demo"]:
            return super().promote_trial()
        if self._live_task is not None:
            return
        trials = self.session["trials"]
        if identifier is None:
            row = self.trial_table.currentRow()
            trial = trials[row] if 0 <= row < len(trials) else None
        else:
            trial = next((t for t in trials if t.get("id") == identifier), None)
        if trial is None or (self._is_comparison_candidate(trial) and trial["backend"] != "LEAP"):
            return
        parent = trial.get("parent")
        transfer_settings = identifier is not None or self._is_comparison_candidate(trial)
        run_settings = deepcopy(self.session["reconstruction"]) if transfer_settings else None

        def promote(handle=None):
            if handle is not None:
                recipe_path = Path(parent) / "prepared-recipe.json"
                self._real_run_dir = str(Path(parent).resolve())
                self.session["run_dir"] = self._real_run_dir
                self.output_edit.setText(self._real_run_dir)
                if recipe_path.is_file():
                    self._restore_scientific_recipe(json.loads(recipe_path.read_text()))
                self._geometry_measurement = None
                self._open_dataset_handle(handle)
            for record in self.session["trials"]:
                record["promoted"] = record is trial
            self.session["geometry"] = deepcopy(trial["geometry"])
            self.session["geometry"].update(
                adopted=True,
                adopted_values=self._geometry_values(self.session["geometry"]),
            )
            frozen_reconstruction = (trial.get("recipe") or {}).get("reconstruction", {})
            if transfer_settings:
                self.session["reconstruction"] = run_settings
                frozen_reconstruction = {
                    key: value for key, value in frozen_reconstruction.items()
                    if key in ("num_iter", "pad_each", "preconditioner", "regularization")
                }
            self.session["reconstruction"].update(deepcopy(frozen_reconstruction))
            self.session["reconstruction"].update(backend=trial["backend"], method=trial["method"])
            self._apply_session()
            self._load_live_options()
            payload = (self._trial_payloads.get(trial.get("id"))
                       or self.reconstruction_comparison.gallery.payload(trial.get("id")))
            if payload and payload.get("elapsed_seconds") is not None:
                trial.update(elapsed_seconds=payload["elapsed_seconds"], timed_slices=len(payload["rows"]))
            self._geometry_payload = (
                payload if payload and payload["rows"] == self.session["geometry"]["rows"] else None
            )
            self._geometry_signature = self._working_axis_signature()
            self._present_geometry()
            self.mark_dirty()
            self.set_stage("Run", "Tomography")
            self.live_status.setText(f"Using {trial['name']} in Run")

        if parent and str(Path(parent).resolve()) != self._real_run_dir:
            self._start_operation(
                "Opening trial's prepared parent branch…",
                lambda _p, _c: self._backend().open_dataset(parent),
                promote,
            )
        else:
            promote()

    def export_processing_settings(self):
        if self.mode == "Radiography":
            return self.save_radiography_settings()
        from .tomography_settings import encode_tomography_settings

        try:
            data = encode_tomography_settings(self._recipe(snapshot_only=True))
            self._save_processing_json(data, Path(self.output_edit.text()) / "tomography-settings.json")
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            self.log(f"Could not export tomography settings: {exc}")

    def import_processing_settings(self):
        if self.mode == "Radiography":
            return self.load_radiography_settings()
        from .tomography_settings import load_tomography_settings

        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Import tomography processing settings", self.output_edit.text(), "JSON (*.json)"
        )
        if not name:
            return
        try:
            settings = load_tomography_settings(name)
            self._apply_tomography_settings(settings)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError) as exc:
            self.log(f"Could not import tomography settings: {exc}")
            return
        self.log(f"Imported {Path(name).name} · Check crop, binning, projection limits and dose ROI before processing.")

    def _apply_tomography_settings(self, settings):
        loading = settings["loading"]
        options = self._loading_options()
        options.update(binning=loading["binning"], crop=loading["crop"],
                       projection_stride=loading["stride"], max_projections=loading["max_projections"])
        self.session["loading_options"] = options
        self.prepare_review.reset()
        previous = self._updating
        self._updating = True
        try:
            self._load_sampling_controls(options)
            self._restore_processing_methods(settings)
            self._load_solver_controls(self.session["reconstruction"])
            self.method_parameters.setPlainText(json.dumps(self.session["pipeline"]["advanced_settings"], indent=2))
        finally:
            self._updating = previous
        self._apply_session()
        self.mark_dirty()

    def log(self, message):
        super().log(message)
        # The base status label is hidden; standalone messages (exports, job
        # monitoring, "operation in progress") must still reach live_status.
        status = getattr(self, "live_status", None)
        if status is not None and status.text() != message:
            status.setText(message)

    def save_ui_recipe(self):
        if self.session["demo"]:
            return super().save_ui_recipe()
        self.export_processing_settings()

    def _capture_workspace_state(self):
        if self._live_ready and not self.session["demo"]:
            self.session["loading_options"] = deepcopy(self._loading_options())
            self.session["pipeline"]["advanced_settings"] = self._method_settings()
            for stage in ("raw", "normalized"):
                self.session["pipeline"].setdefault(f"{stage}_filter", {}).update(
                    self._filter_control_settings(stage)
                )
            self.session["execution_jobs"] = deepcopy(self.jobs)
            self.session["prepare_target"] = self.prepare_target_combo.currentText()
            self.session["prepare_gpus"] = self.prepare_gpu_spin.value()
            self.session["reconstruction"].update(self._resources())
            self.session["reconstruction"]["target"] = self.target_combo.currentText()
            if self.backend_combo.currentText() != "LEAP" or self.method_combo.currentText().upper() == "FBP":
                self.session["reconstruction"].pop("chunk_mode", None)
            self.session["reconstruction"]["regularization"] = (
                {"beta": self.tv_beta_spin.value(), "delta": self.tv_delta_spin.value()}
                if self.tv_enabled.isChecked()
                else {}
            )
            self.session["dose_roi_state"] = {
                "frame": self._dose_roi_frame,
                "loading": deepcopy(self._dose_roi_loading),
            }
            self.session["trial_settings"] = {
                "backend": self.trial_backend.currentText(),
                "method": self.trial_method.currentText(),
            }
            self.session["reconstruction_comparison"] = self.reconstruction_comparison.snapshot()
            self.session["prepare_view"] = self.prepare_review.workspace_view()
            if self._dataset is not None and self._dataset.volume is not None:
                self.session["volume_indices"] = list(self.volume_panel.indices)
                self.session["volume_view"] = self.volume_panel.workspace_view()
                self.session["postprocessing_section"] = self.postprocessing.section
            elif self._dataset is not None:
                self.session.pop("volume_indices", None)
                self.session.pop("volume_view", None)
            self.session["display"]["radiography_compare"] = self.compare_check.isChecked()
            row = self.trial_table.currentRow()
            identifier = self.reconstruction_comparison.gallery.focused_variant
            if identifier:
                self.session["selected_trial"] = identifier
            elif 0 <= row < len(self.session["trials"]):
                self.session["selected_trial"] = self.session["trials"][row]["id"]
            else:
                self.session.pop("selected_trial", None)
            self._save_workspace_results()

    def _autosave_ready(self):
        return self._live_ready and self._live_task is None and super()._autosave_ready()

    def _prepare_named_save(self, path):
        cache = self.session.get("radiography_cache")
        if self.session["demo"] or self._live_result is None or (cache and Path(cache).is_dir()):
            return
        from .processing import save_reduction_checkpoint

        root = path.parent / (path.stem + ".results")
        self.session["radiography_cache"] = save_reduction_checkpoint(
            self._live_result, root / uuid.uuid4().hex
        )

    def _save_workspace_results(self):
        payload = self._geometry_payload
        if payload is not None and self._geometry_signature == self._working_axis_signature():
            checkpoint = payload.get("checkpoint")
            if not checkpoint:
                checkpoint = self._backend().save_trial(
                    self._real_run_dir, f"geometry-{uuid.uuid4().hex}", payload
                )
                payload["checkpoint"] = checkpoint
            self.session["geometry_preview"] = {
                "run_dir": self._real_run_dir, "checkpoint": checkpoint,
            }
        elif self._dataset is not None:
            self.session.pop("geometry_preview", None)
        cache = self.session.get("radiography_cache")
        if cache and self._live_result is not None and Path(cache).name == "latest":
            from .processing import save_reduction_checkpoint

            # A later reduction may replace "latest" while an older workspace
            # still points at the result saved here.
            self.session["radiography_cache"] = save_reduction_checkpoint(
                self._live_result, Path(cache).parent / "saved" / uuid.uuid4().hex
            )

    def _run_detector_pitches(self):
        display = self.session["display"]
        native = display["pixel_size_mm"]
        return native * self.binning_x.value(), display.get("pixel_height_mm", native) * self.binning_y.value()

    def _deskew_enabled(self):
        return (self.correction_combo.currentText() == "Resample projections"
                and not self.session["geometry"].get("rigid_alignment"))

    def _run_shape(self):
        n, height, width = self._dataset.shape
        if self._deskew_enabled():
            y0, y1, x0, x1 = deskew_bounds(
                (height, width), self.roll_spin.value(), *self._run_detector_pitches(),
            )
            height, width = y1 - y0, x1 - x0
        return n, height, width

    def _cluster_vram_changed(self, value):
        if self._updating:
            return
        self.session["reconstruction"]["cluster_vram_gib"] = value
        self.mark_dirty()
        self._refresh_slab_plan()

    def _refresh_gpu_memory(self):
        self._local_vram_bytes = local_gpu_free_bytes()
        self._local_vram_checked = True
        self._refresh_slab_plan()

    def _tuning_rate(self):
        if self.session["reconstruction"].get("chunk_mode", "independent") != "independent":
            return None
        trial = next((t for t in self.session["trials"] if t.get("promoted")), None)
        if not trial or trial.get("parent") != self._real_run_dir or trial.get("backend") != "LEAP":
            return None
        settings = (trial.get("recipe") or {}).get("reconstruction", {})
        method = self.method_combo.currentText()
        geometry = trial.get("geometry", {})
        if (trial.get("method") != method or settings.get("pad_each") != self.padding_spin.value()
                or geometry.get("roll") != self.roll_spin.value()
                or geometry.get("correction") != self.correction_combo.currentText()):
            return None
        if method != "FBP" and (
            settings.get("num_iter") != self.iteration_spin.value()
            or bool(settings.get("regularization")) != self.tv_enabled.isChecked()
            or (method.startswith("RWLS") and settings.get("preconditioner") != self.preconditioner_combo.currentText().upper())
        ):
            return None
        elapsed = trial.get("elapsed_seconds") or 0
        count = trial.get("timed_slices") or 0
        if (isinstance(count, int) and count > 0 and isinstance(elapsed, (float, int))
                and elapsed > 0 and math.isfinite(elapsed)):
            return elapsed / count, f"{elapsed:.2f} s for {count} tuning slice{'s' if count != 1 else ''}"
        return None

    def _refresh_slab_plan(self, *_args):
        if not self._live_ready or self._updating or self.stage != "Run" or self.mode != "Tomography":
            return
        self._slab_suggestion = None
        self._ram_suggestion = None
        self.chunk_summary.clear()
        self.apply_slab_suggestion.setText("Use suggested chunk size")
        self.use_full_depth.hide()
        self.use_full_depth.setEnabled(False)
        self.apply_ram_suggestion.setVisible(self.target_combo.currentText() == "Cluster")
        self.apply_slab_suggestion.setEnabled(False)
        self.apply_ram_suggestion.setEnabled(False)
        local = self.target_combo.currentText() == "Local"
        self.refresh_gpu_memory.setVisible(local)
        self.cluster_vram_spin.setVisible(not local)
        self.cluster_vram_label.setVisible(not local)
        if self._dataset is None or self.backend_combo.currentText() != "LEAP":
            self.slab_plan_note.setText("Prepare projections and select LEAP to estimate reconstruction memory.")
            return
        shape = self._run_shape()
        _, height, width = shape
        start, stop = self.session["reconstruction"].get("z_range") or (0, height)
        if not 0 <= start < stop <= height:
            self.slab_plan_note.setText(f"Choose a depth inside the reconstruction grid (0–{height}, exclusive stop).")
            return
        if local and not self._local_vram_checked:
            self._local_vram_bytes = local_gpu_free_bytes()
            self._local_vram_checked = True
        ram_gib = self.memory_spin.value()
        if local:
            try:
                from neutron_imaging_tools.preparation_memory import preparation_available_bytes

                ram_gib = preparation_available_bytes(ram_gib) / GIB
            except (MemoryError, ValueError, RuntimeError) as exc:
                self.slab_plan_note.setText(str(exc))
                return
        gpu = self._local_vram_bytes if local else self.cluster_vram_spin.value() * GIB or None
        models = self.cluster_resources.gpu_types()
        automatic = not local and not gpu
        if automatic:
            try:
                gpu = self._cluster_inventory.planning_vram(
                    self.cluster_resources.partition_name(), models, self.gpu_spin.value()
                )
            except ValueError as exc:
                self.slab_plan_note.setText(str(exc))
                return
        roll = self.roll_spin.value() if self.correction_combo.currentText() != "Resample projections" else 0
        fit = self.session["geometry"].get("rigid_alignment")
        if fit:
            roll = max(abs(pose[3]) for pose in fit["poses"])
        pitch_x, pitch_y = self._run_detector_pitches()
        aspect = pitch_x / pitch_y
        method = self.method_combo.currentText()
        padding = self.padding_spin.value()
        mode = self.session["reconstruction"].get("chunk_mode", "independent") if method.upper() != "FBP" else "independent"
        shared = mode in {"grouped", "global"}
        unit = "solve" if shared else "chunk"
        timing_key = (self._real_run_dir, local, shape, roll, method, self.iteration_spin.value(),
                      self.tv_enabled.isChecked(), padding, self.partition_edit.text(), self.gpu_spin.value(),
                      models if not local else (), mode)
        if self._slab_timing_key != timing_key:
            with QtCore.QSignalBlocker(self.slab_rate_spin):
                self.slab_rate_spin.setValue(0)
            self._slab_timing_key = timing_key
        rate = self.slab_rate_spin.value()
        source = "entered rate"
        if not rate:
            rate, source = self._tuning_rate() or (0, "")
        chunk = self.chunk_spin.value()
        depth = stop - start
        plan = plan_reconstruction(
            shape, depth=depth, slices=chunk, padding=padding, method=method, model_roll=roll,
            pixel_aspect=aspect, ram_bytes=ram_gib * GIB, vram_bytes=gpu,
            seconds_per_slice=self.slab_rate_spin.value(), gpus=self.gpu_spin.value(), chunk_mode=mode,
            regularized=self.tv_enabled.isChecked(),
        )
        self._ram_suggestion = plan.recommended_gib
        self.apply_ram_suggestion.setEnabled(not local and self.memory_spin.value() != self._ram_suggestion
                                            and self._live_task is None)
        crop = self.session["reconstruction"].get("xy_crop") or [0, width, 0, width]
        crop_valid = 0 <= crop[0] < crop[1] <= width and 0 <= crop[2] < crop[3] <= width
        saved_y, saved_x = (crop[1] - crop[0], crop[3] - crop[2]) if crop_valid else (width, width)
        redo = plan.solve_slices
        gpu_budget = f"{gpu/GIB:.1f} GiB {'free locally' if local else 'cluster budget'}" if gpu else "unknown"
        if automatic and gpu:
            gpu_budget = f"{gpu/GIB:.1f} GiB estimated per GPU · smallest eligible model"
        lines = [
            f"Save {depth} × {saved_y} × {saved_x} voxels · {depth * saved_y * saved_x * 4/GIB:.2f} GiB uncompressed",
            f"Recommended RAM · {self._ram_suggestion} GiB including {1 - RAM_FRACTION:.0%} headroom",
            f"Startup allowance {plan.startup_bytes/GIB:.2f} GiB · "
            f"{method} {unit} {plan.slab_bytes/GIB:.2f} GiB"
            + (f" ({ITERATIVE_SLAB_FACTOR}× FBP allowance)" if method.upper() != "FBP" and not shared else "")
            + (f" · extra GPU staging {plan.staging_bytes/GIB:.2f} GiB" if plan.staging_bytes else ""),
            f"Planned host RAM {plan.ram_bytes/GIB:.2f} GiB / {ram_gib:.2f} GiB · "
            f"VRAM {plan.vram_bytes/GIB:.2f} GiB on one GPU / {gpu_budget}",
            f"Resuming repeats up to {redo} unfinished slices"
            + (f" (~{redo * rate:.0f} s at this rate)." if rate else "."),
        ]
        limit = "Available RAM within budget" if local else "Requested RAM"
        self.chunk_summary.setText(
            f"{limit} · {ram_gib:.2f} GiB\n"
            f"GPU memory · {gpu_budget}\n"
            f"{plan.blocks} {unit}{'s' if plan.blocks != 1 else ''} · up to {redo} × {saved_y} × {saved_x} voxels each"
        )
        if shared:
            lines.append(f"Host RAM covers {redo} output slices plus padding. GPU batch target {min(chunk, depth)} slices.")
        if rate:
            estimate = f"Full volume ({height} slices) {rough_duration(height * rate)}"
            if depth != height:
                estimate += f" · selected {depth} slices {rough_duration(depth * rate)}"
            self.chunk_summary.setText(self.chunk_summary.text() + "\n" + estimate)
            walltime = walltime_seconds(self.walltime_edit.text())
            if not local and walltime and depth * rate > walltime:
                if redo * rate >= walltime:
                    advice = "Request more time or select smaller solves." if shared else "Reduce slices per chunk or request more time."
                    lines.insert(0, f"One {unit} may exceed walltime. {advice}")
                else:
                    lines.insert(0, "Estimated runtime exceeds walltime. Allow more time or enable checkpoint retries.")
            lines.append(f"Based on {source}. Hardware, chunk size and I/O can change runtime. Queue time excluded.")
        self._slab_suggestion = n = plan.suggested_slices
        if n:
            tip = (f"Suggested GPU batch · {n} slices" if shared else
                   f"Suggested chunk · {n} slices ({n * saved_y * saved_x * 4 / GIB:.2f} GiB output)")
            if gpu is None:
                tip += " (RAM only; GPU capacity unknown)"
            if plan.suggested_slices == depth and not shared:
                tip += " · entire volume"
            self.chunk_summary.setText(self.chunk_summary.text() + "\n" + tip)
            if gpu is None:
                lines.append("Suggestion based on RAM only. Check GPU capacity before launching.")
            self.apply_slab_suggestion.setEnabled(chunk != plan.suggested_slices and self._live_task is None)
        elif GIB + plan.startup_bytes > RAM_FRACTION * ram_gib * GIB:
            lines.append("Startup exceeds the RAM budget with headroom. Reduce the input size or request more RAM.")
        elif mode == "global":
            lines.append("The full solve lacks planning headroom even with a one-slice GPU batch. "
                         "Reduce selected depth, choose grouped or independent solves, or increase memory.")
        else:
            lines.append("Even one slice lacks planning headroom. Reduce padding or detector size, "
                         "or increase the limiting memory budget.")
        if plan.ram_bytes > ram_gib * GIB or (gpu is not None and plan.vram_bytes > gpu):
            lines.insert(0, f"Warning · This {unit} exceeds the estimated memory budget.")
        elif plan.ram_bytes > RAM_FRACTION * ram_gib * GIB:
            lines.insert(0, "Warning · The requested RAM leaves less than 15% headroom.")
        if not crop_valid:
            lines.append("Choose an output crop inside the current reconstruction grid.")
        self.slab_plan_note.setText("\n\n".join(lines))
        self.use_full_depth.setVisible(not shared and plan.suggested_slices != depth)
        self.use_full_depth.setEnabled(not shared and chunk < depth and self._live_task is None)
        self.apply_slab_suggestion.setText("Use suggested GPU batch" if shared else
                                           "Use one chunk (suggested)" if plan.suggested_slices == depth
                                           else "Use suggested chunk size")

    def _use_full_depth(self):
        if self._dataset is not None:
            start, stop = self.session["reconstruction"].get("z_range") or (0, self._run_shape()[1])
            self.chunk_spin.setValue(stop - start)

    def _use_suggested_slab(self):
        if self._slab_suggestion is not None:
            self.chunk_spin.setValue(self._slab_suggestion)

    def _use_recommended_ram(self):
        if self._ram_suggestion is not None:
            self.memory_spin.setValue(self._ram_suggestion)

    def _edit_reconstruction_crop(self):
        from .reconstruction_run_views import ReconstructionOutputCropDialog

        if self._dataset is None:
            return
        width = self._run_shape()[2]
        if width < 1:
            return
        panel = self.reconstruction_comparison
        identifier = panel.gallery.focused_variant
        selected = self._trial_payloads.get(identifier) or panel.gallery.payload(identifier)
        payloads = (selected, self._geometry_payload, *(panel.payloads or ()))
        preview = next((image for payload in payloads if payload is not None
                        for image in payload.get("images", ())
                        if image.shape == (width, width)), None)
        options = self.session["reconstruction"]
        dialog = ReconstructionOutputCropDialog(width, options.get("xy_crop"), preview, self)
        try:
            if dialog.exec_() == QtWidgets.QDialog.Accepted:
                crop = dialog.crop()
                if crop is None:
                    options.pop("xy_crop", None)
                else:
                    options["xy_crop"] = crop
                self._refresh_slab_plan()
                self.mark_dirty()
        finally:
            dialog.deleteLater()

    def _run_in_progress(self, run_dir):
        return bool(run_dir) and any(
            job.get("record", {}).get("run_dir") == run_dir
            and not self._job_terminal(job["status"]) for job in self.jobs
        )

    def simulate_reconstruction(self):
        if self.session["demo"]:
            return super().simulate_reconstruction()
        if self._run_in_progress(self._real_run_dir):
            self.live_status.setText("This run folder is in use. Open Jobs / Activity for progress.")
            return
        if self._dataset is None:
            return
        try:
            depth = self.session["reconstruction"].get("z_range")
            _, height, width = self._run_shape()
            if height == 0:
                raise ValueError("No valid detector area after deskewing. Revise the geometry or crop.")
            if depth is not None and not 0 <= depth[0] < depth[1] <= height:
                raise ValueError(
                    f"Reconstruction depth must satisfy 0 ≤ first < stop ≤ {height}."
                )
            if not self._preparation_is_current():
                raise ValueError(
                    "Prepare the changed loading / preprocessing settings before reconstruction."
                )
            recipe = self._recipe()
            run_dir = self._real_run_dir
            recipe["output"]["directory"] = str(Path(run_dir).resolve())
            resources = deepcopy(self._resources())
            target = self.target_combo.currentText()
            if target == "Cluster" and resources["gpus"] < 1:
                raise ValueError("Request at least one GPU for a cluster volume reconstruction.")
            crop = recipe["reconstruction"].get("xy_crop")
            if crop and (crop[1] > width or crop[3] > width):
                raise ValueError("Choose an output crop inside the current reconstruction grid.")
            if target == "Cluster":
                mail_options = self._slurm_email_options()
                selected = self.cluster_resources.gpu_types()
                eligible = self._cluster_inventory.eligible_gpu_types(
                    resources["partition"], selected, resources["gpus"]
                )
                if selected and len(eligible) == 1:
                    resources["gpu_type"] = eligible[0]
                else:
                    # An empty list explicitly requests unrestricted GPUs.
                    resources["gpu_types"] = list(eligible) if selected else []
            else:
                resources["python"] = sys.executable
            recipe["execution"].update(resources)
        except Exception as exc:
            self.live_status.setText(str(exc))
            return

        background = self.auto_retry_check.isChecked() and self.background_retry_check.isChecked()

        def launch(progress, _cancel):
            from neutron_imaging_tools import execution
            from neutron_imaging_tools.workflow import save_recipe

            path = Path(run_dir) / "recipes" / f"run-{uuid.uuid4().hex}.json"
            if "gpu_types" in resources:
                progress(0, "Configuring GPU choices with Slurm…")
            save_recipe(recipe, path)
            if target == "Cluster":
                record = execution.submit_slurm(path, run_dir, resources, **mail_options)
                if background:
                    attach_check(record, **mail_options)
                return record
            return execution.launch_local(path, run_dir, resources)

        def launched(record):
            self.jobs.append(
                {
                    "name": f"Reconstruction {len(self.jobs) + 1}",
                    "target": target,
                    "status": record["status"],
                    "progress": 0,
                    "elapsed": 0,
                    "record": record,
                    "settings": recipe,
                    "started": time.time(),
                    "log": [f"Frozen recipe: {record['recipe_path']}", f"Run directory: {run_dir}"],
                }
            )
            self._refresh_jobs()
            if target == "Cluster":
                self._arm_auto_retry(record, mail_options)
            self.job_table.selectRow(len(self.jobs) - 1)
            self.live_status.setText(f"{target} job {record.get('job_id', '')}: {record['status']}")
            self.mark_dirty()

        self._start_operation(
            f"Launching {target.lower()} reconstruction…", launch, launched, cancellable=False
        )

    def _refresh_jobs(self):
        # A project may be reopened hours after the supervisor finished.
        # Prefer the actual timestamps or scheduler duration over time-to-poll.
        for job in self.jobs:
            record = job.get("record", {})
            if record.get("kind") == "slurm":
                # Older projects stored wall time since submission, including
                # queue waits. Only display time reported by Slurm.
                queued = job["status"].upper() in {"SUBMITTED", "PENDING", "HELD"}
                job["elapsed"] = 0 if queued else (record.get("elapsed_seconds") or 0)
            elif record.get("elapsed_seconds") is not None:
                job["elapsed"] = record["elapsed_seconds"]
            elif record.get("started") and record.get("finished"):
                try:
                    start = datetime.fromisoformat(record["started"])
                    stop = datetime.fromisoformat(record["finished"])
                    job["elapsed"] = max(0, (stop - start).total_seconds())
                except (TypeError, ValueError):
                    pass  # Earlier projects may only have the recorded elapsed value.
        super()._refresh_jobs()
        if self._live_ready and not self.session["demo"]:
            self._sync_mode_chrome()
            self._job_selected(self.job_table.currentRow(), 0)
            for row, job in enumerate(self.jobs):
                job_id = job["record"].get("job_id")
                if job_id:
                    self.job_table.item(row, 0).setText(f"{job['name']} · {job_id}")
                self._update_job_bar(row, job)
            self._show_job_progress()

    def _update_job_bar(self, row, job):
        bar = self.job_table.cellWidget(row, 3)
        if bar is None:
            return
        complete = job["status"].lower() in {"completed", "complete"}
        measured = job["record"].get("telemetry")
        known = measured or self._job_terminal(job["status"])
        bar.setRange(0, 100 if known else 0)
        bar.setValue(100 if complete else min(99, job.get("progress", 0)))
        message = measured.get("message", "") if measured else ""
        if self._job_terminal(job["status"]):
            bar.clear_timing(message)
        else:
            bar.report(message, fraction=(measured or {}).get("fraction"), source=id(job), note=message)

    def _show_preview_progress(self, fraction, message):
        # The status bar is shared. Foreground operations and monitored jobs
        # own it while active; the preview panel always shows its block count.
        if self._closing or self._live_task is not None or getattr(self, "_showing_job", None) is not None:
            return
        bar = self.live_progress
        self.live_status.setText(message)
        if fraction is None or fraction == 1:
            bar.setRange(0, 100)
            bar.setFormat("%p%")
            bar.clear_timing(_PROGRESS_NOTE)
            if fraction is None:
                bar.reset()
            else:
                bar.setValue(100)
        elif fraction == 0:
            bar.setRange(0, 0)
            bar.clear_timing("Waiting for the first BM4D block to finish…")
        else:
            bar.setRange(0, 10000)
            bar.setValue(int(10000 * fraction))
            bar.setFormat(f"{bar.value() / 100:.2f}%")
            bar.report(message, fraction=fraction, note="Fraction of BM4D preview blocks completed.")

    def _show_job_progress(self):
        """Keep the running job visible even when the jobs drawer is collapsed."""
        if self.session["demo"]:
            return
        background = self.mode == "Tomography" and any(
            not self._job_terminal(job["status"]) for job in self.jobs
        )
        self.cancel_live_button.setToolTip(
            "This job runs in the background. Open Jobs / Activity, select the job, "
            "then click Cancel selected job."
            if background and not self.cancel_live_button.isEnabled()
            else "Stop the foreground operation at a safe point."
        )
        if self._live_task is not None:
            return
        if self.mode != "Tomography":
            if getattr(self, "_showing_job", None) is not None:
                self._showing_job = None
                self.live_progress.setFormat("%p%")
                self.live_progress.setRange(0, 100)
                self.live_progress.reset()
                self.live_progress.clear_timing(_PROGRESS_NOTE)
                self.live_status.setText("Tomography jobs continue in the background.")
            return
        row = self.job_table.currentRow()
        job = self.jobs[row] if 0 <= row < len(self.jobs) else None
        if job is None or self._job_terminal(job["status"]):
            job = next((j for j in reversed(self.jobs) if not self._job_terminal(j["status"])), None)
        if job is None:
            if getattr(self, "_showing_job", None) is not None:
                previous = self._showing_job
                self._showing_job = None
                self.live_progress.setFormat("%p%")
                self.live_progress.setRange(0, 100)
                self.live_progress.reset()
                self.live_progress.clear_timing(_PROGRESS_NOTE)
                if self._dataset is not None and self._dataset.volume is None:
                    self.volume_panel.empty_label.setText("Run a reconstruction to display its volume.")
                if any(j is previous for j in self.jobs):
                    if previous["status"].lower() in {"completed", "complete"}:
                        self.live_progress.setValue(100)
                    record = previous["record"]
                    message = f"{previous['name']} · {previous['status']}"
                    if previous["status"].lower().startswith("cancel") and previous.get("stage") not in ("prepare", "postprocess"):
                        message += " · " + self._checkpoint_summary(previous)
                        message += "\nJobs / Activity → View saved slices or Resume selected job"
                        if self._dataset is not None and self._dataset.volume is None:
                            self.volume_panel.empty_label.setText(message)
                    if record.get("result_error") or previous["status"].lower() == "failed":
                        message += " · " + (record.get("result_error") or "See Jobs / Activity")
                        if self._dataset is not None and self._dataset.volume is None:
                            self.volume_panel.empty_label.setText(
                                f"{message}\n{record.get('log_path', '')}\n"
                                "Open Jobs / Activity to inspect saved slices or resume a failed job."
                            )
                    self.live_status.setText(message)
            return
        self._showing_job = job
        telemetry = job["record"].get("telemetry")
        self.live_progress.setRange(0, 1000 if telemetry else 0)
        if telemetry:
            value = min(999, int(1000 * telemetry["fraction"]))
            self.live_progress.setValue(value)
            self.live_progress.setFormat(f"{value / 10:.1f}%")
        message = (telemetry or {}).get("message") or job["status"]
        self.live_progress.report(
            message, fraction=(telemetry or {}).get("fraction"), source=id(job), note=_PROGRESS_NOTE
        )
        self.live_status.setText(f"{job['name']} · {message}")
        if (self.stage == "Run" and job.get("stage") not in ("prepare", "postprocess")
                and job["record"].get("run_dir") == self._real_run_dir):
            self.run_progress_note.setText(f"{job['target']} · {message}\n{self._checkpoint_summary(job)}")
        if (self.stage == "Run" and job.get("stage") not in ("prepare", "postprocess")
                and job["record"].get("run_dir") == self._real_run_dir
                and self._dataset is not None and self._dataset.volume is None):
            blocks = (telemetry or {}).get("blocks", ())
            saved = sum(stop - start for _, start, stop in blocks)
            self.volume_panel.empty_label.setText(
                f"{job['name']} · {job['target']} · {job['status']}\n"
                f"{message}\n{saved} slices saved"
            )

    def _poll_progress(self):
        if self._closing or self._progress_task is not None or self.session["demo"]:
            return
        paths = {job["record"]["progress_path"] for job in self.jobs
                 if not self._job_terminal(job["status"]) and job["record"].get("progress_path")}
        if not paths:
            return

        def read(_progress, _cancel):
            return {path: self._read_job_progress({"progress_path": path}) for path in paths}

        self._progress_task = _Task(read)
        self._progress_task.signals.finished.connect(self._progress_finished)
        self._load_pool.start(self._progress_task)

    @QtCore.Slot(object, object)
    def _progress_finished(self, updates, error):
        self._progress_task = None
        if self._closing or error is not None:
            return
        for row, job in enumerate(self.jobs):
            telemetry = updates.get(job["record"].get("progress_path"))
            if not self._job_terminal(job["status"]) and self._accept_progress(job, telemetry):
                self._update_job_bar(row, job)
                if row == self.job_table.currentRow():
                    self._job_selected(row, 0)
                self._show_job_progress()

    def _accept_progress(self, job, telemetry):
        previous = job["record"].get("telemetry")
        if not telemetry or telemetry == previous:
            return False
        if previous and telemetry["fraction"] < previous["fraction"]:
            return False  # A slower scheduler query returned an older snapshot.
        job["record"]["telemetry"] = telemetry
        job["progress"] = min(99, int(100 * telemetry["fraction"]))
        view = self._progress_slices.get(job["record"].get("progress_path"))
        if view is not None and telemetry.get("blocks") != (previous or {}).get("blocks"):
            view.update_blocks(telemetry.get("blocks", ()))
        if (telemetry.get("blocks") and telemetry["blocks"] != (previous or {}).get("blocks")
                and self.mode == "Tomography" and self._dataset is not None
                and job["record"].get("run_dir") == self._real_run_dir):
            self._rebuild_tree()
        return True

    def _populate_project_items(self, root):
        if not self._live_ready or self.session["demo"]:
            return super()._populate_project_items(root)
        self._tree_mode = self.mode
        if self.mode == "Radiography":
            saved = QtWidgets.QTreeWidgetItem(root, ["Processed images"])
            if self._live_result is not None:
                for name, product in self._live_result.products.items():
                    quantity = ("transmission" if product.transmission is not None else "merged counts")
                    item = QtWidgets.QTreeWidgetItem(saved, [f"{name} · {quantity}"])
                    item.setData(0, QtCore.Qt.UserRole, ("radiography_result", name))
                    sources = getattr(product, "files", ())
                    files = "\n".join(Path(path).name for path in sources[:3])
                    more = f"\n{len(sources) - 3} more exposures" if len(sources) > 3 else ""
                    size = sum(array.nbytes for array in (product.combined, product.transmission,
                               product.attenuation, product.denoised_transmission) if array is not None)
                    item.setToolTip(0, f"{name} · {size / GIB:.3g} GiB uncompressed\n{files}{more}")
            variants = self.session.get("radiography_variants", [])
            if variants:
                tests = QtWidgets.QTreeWidgetItem(root, ["Processing variants"])
                for variant in variants:
                    number, sample = variant["number"], variant["sample"]
                    entry = QtWidgets.QTreeWidgetItem(tests, [f"Variant {number:02d} · {sample}"])
                    entry.setData(0, QtCore.Qt.UserRole, ("radiography_variant", number))
                    storage = "Saved checkpoint" if "checkpoint" in variant else "Reprocess from TIFFs"
                    entry.setToolTip(0, f"{variant['summary']} · {storage}")
            return
        saved = QtWidgets.QTreeWidgetItem(root, ["Prepared checkpoints"])
        self._add_geometry_and_comparison_items(root, "Saved variants")
        results = QtWidgets.QTreeWidgetItem(root, ["Reconstructions"])
        if self._dataset is not None:
            self._add_checkpoint_items(saved, self._real_run_dir, self._dataset.store, results)
            self.source_summary.setText(
                f"Prepared {' × '.join(str(v) for v in self._dataset.shape)}"
            )
            self.source_summary.setToolTip(str(self._real_run_dir))
        if not results.childCount():
            empty = QtWidgets.QTreeWidgetItem(results, ["No volume loaded"])
            empty.setData(0, QtCore.Qt.UserRole, ("results", None))
        partial = self.prepare_review.partial_path
        if partial and partial != self._real_run_dir and (Path(partial) / "checkpoints").is_dir():
            from neutron_imaging_tools.workflow import StageStore

            branch = QtWidgets.QTreeWidgetItem(["Preparation in progress"])
            self._add_checkpoint_items(branch, partial, StageStore(Path(partial) / "checkpoints"))
            if branch.childCount():
                saved.addChild(branch)

    def _show_checkpoint_sizes(self, enabled):
        self.project_tree.setColumnHidden(1, not enabled)
        self.project_tree.setHeaderHidden(not enabled)
        if enabled and self._real_run_dir and self._live_task is None:
            self.prepare_review.measure_storage(path=self._real_run_dir)

    def _add_checkpoint_items(self, parent, run_dir, store, results=None):
        names = tuple(STAGE_TITLES)
        records = sorted(store.list_stages(), key=lambda r: names.index(r["name"])
                         if r["name"] in names else len(names))
        parents = {entry["identity"]: entry["name"] for entry in records}
        if results is not None:
            self._add_partial_volumes(results, run_dir, records)
        for record in records:
            name, arrays = record["name"], record["arrays"]
            metadata = record.get("metadata", {})
            method = metadata.get("reconstruction", {}).get("method")
            if results is not None and is_volume_stage(name) and "volume" in arrays:
                filtering = metadata.get("volume_postprocessing", {}).get("method")
                title = (f"{filtering.title()} filtered volume" if filtering else
                         "Filtered volume" if name.startswith(POSTPROCESS_STAGE_PREFIX) else
                         "Cropped volume" if name.startswith(CROP_STAGE_PREFIX) else
                         f"{method} volume" if method else "Volume")
                if name.startswith(WORKING_PREFIX):
                    title = POSTPROCESSED_VOLUME_TITLE
                elif name.startswith(SAVED_PREFIX):
                    title = name.removeprefix(SAVED_PREFIX)
                shape = " × ".join(map(str, arrays["volume"]["shape"]))
                item = QtWidgets.QTreeWidgetItem(results, [f"{title} · {shape}"])
                item.setData(0, QtCore.Qt.UserRole, ("reconstruction_stage", name))
                if name == self._dataset.reconstruction_stage:
                    font = item.font(0)
                    font.setBold(True)
                    item.setFont(0, font)
            elif {"projections", "white", "dark"}.intersection(arrays):
                title = stage_title(name)
                if name.startswith("attenuation-") and name != "attenuation-prepared":
                    title = f"Geometry correction · {name[-8:]}"
                item = QtWidgets.QTreeWidgetItem(parent, [title])
                item.setData(0, QtCore.Qt.UserRole, ("preparation_stage", (run_dir, name)))
            else:
                continue
            parent_stage = parents.get(record.get("parent"))
            size = sum(math.prod(entry["shape"]) * np.dtype(entry["dtype"]).itemsize
                       for entry in arrays.values())
            report = self.prepare_review.storage_report
            measured = (report or {}).get("stages", {}).get(name) if self.prepare_review.storage_dir == run_dir else None
            size_text = (f"{measured / GIB:.3g} GiB on disk" if measured is not None
                         else f"{size / GIB:.3g} GiB uncompressed")
            item.setText(1, self.prepare_review._size(measured) if measured is not None
                         else f"{self.prepare_review._size(size)} raw")
            item.setTextAlignment(1, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            item.setToolTip(1, size_text)
            history = f"Source checkpoint · {stage_title(parent_stage)}\n" if parent_stage else ""
            if name.startswith("attenuation-") and name != "attenuation-prepared":
                geometry = metadata.get("geometry", {})
                if "center" in geometry and "roll_deg" in geometry:
                    history += f"Center {geometry['center']:.2f} px · roll {geometry['roll_deg']:+.3f}°\n"
            if "volume" in arrays and method:
                history = f"Reconstructed with {method}\n" + history
            if "volume" in arrays and (batches := processing_history(metadata)):
                history += "\n".join(batches) + "\n"
            item.setToolTip(0, f"{item.text(0)}\n{size_text}\n{history}{record['path']}")

    def _add_partial_volumes(self, results, run_dir, records):
        # Resume can span multiple attempts. Discover committed slabs on disk
        # even if the worker died before reporting progress or the GUI was closed.
        complete = {r["name"] for r in records if "volume" in r["arrays"]}
        groups = {}
        for record in records:
            name = record["name"]
            key, _, offset = name.removeprefix("chunk-").rpartition("-")
            if not name.startswith("chunk-") or not key or f"reconstruction-{key}" in complete:
                continue
            metadata = record.get("metadata", {})
            start, stop = metadata.get("z_start"), metadata.get("z_stop")
            shape = record["arrays"].get("volume", {}).get("shape", ())
            if (type(start) is not int or type(stop) is not int or not 0 <= start < stop
                    or offset != f"{start:07d}" or len(shape) != 3 or shape[0] != stop - start):
                continue
            groups.setdefault(key, []).append((name, start, stop))
        for key, blocks in sorted(groups.items()):
            blocks.sort(key=lambda block: block[1])
            count = sum(stop - start for _, start, stop in blocks)
            title = f"Partial volume · {count} slices · {key[:8]}"
            item = QtWidgets.QTreeWidgetItem(results, [title])
            item.setData(0, QtCore.Qt.UserRole, ("partial_volume", (run_dir, key, blocks)))
            item.setToolTip(0, f"{title}\nSaved axial slices only · z " + ", ".join(
                f"{start}–{stop - 1}" for _, start, stop in blocks
            ))
            view = self._progress_slices.get((run_dir, key))
            if view is not None:
                view.update_blocks(blocks)

    def _project_menu(self, pos):
        item = self.project_tree.itemAt(pos)
        value = item.data(0, QtCore.Qt.UserRole) if item is not None else None
        if value and value[0] == "preparation_stage":
            run_dir, name = value[1]
            if name.startswith("attenuation-") and name != "attenuation-prepared":
                return self._geometry_cache_menu(pos, run_dir, name)
        if not value or value[0] != "reconstruction_stage" or self._dataset is None:
            return super()._project_menu(pos)
        menu = QtWidgets.QMenu(self)
        delete = menu.addAction("Delete saved volume…")
        delete.setEnabled(self._live_task is None)
        if menu.exec_(self.project_tree.viewport().mapToGlobal(pos)) != delete:
            return
        name = value[1]
        if QtWidgets.QMessageBox.question(
            self, "Delete saved volume", f"Delete {name} from disk?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel,
        ) != QtWidgets.QMessageBox.Yes:
            return
        handle = self._dataset

        def remove(_progress, _cancel):
            delete_volume_checkpoint(handle, name)
            if name == handle.reconstruction_stage:
                return self._backend().open_dataset(handle.run_dir)
            return handle

        def removed(current):
            if current is not handle:
                self._select_volume_checkpoint(current)
            else:
                self.postprocessing.refresh_checkpoints()
            self._rebuild_tree()
            self.live_status.setText(f"Deleted {name}")

        self._start_operation("Deleting saved volume…", remove, removed,
                              cancellable=False, show_activity=False)

    def _geometry_cache_menu(self, pos, run_dir, name):
        from neutron_imaging_tools.workflow import StageStore
        from neutron_imaging_tools.workflow_runner import delete_geometry_attenuation
        from .preparation_storage import scan_preparation_storage

        store = StageStore(Path(run_dir) / "checkpoints")
        try:
            identity = store.manifest(name)["identity"]
        except (OSError, ValueError, KeyError):
            self._rebuild_tree()
            return
        dependent = any(stage["parent"] == identity for stage in store.list_stages())
        busy = self._live_task is not None or self._run_in_progress(run_dir)

        menu = QtWidgets.QMenu(self)
        action = "Delete geometry cache…"
        if dependent:
            action += " (required by saved results)"
        elif busy:
            action += " (run in use)"
        delete = menu.addAction(action)
        delete.setEnabled(not busy and not dependent)
        if menu.exec_(self.project_tree.viewport().mapToGlobal(pos)) != delete or not delete.isEnabled():
            return
        if QtWidgets.QMessageBox.question(
            self, "Delete geometry cache",
            f"Delete {name} from disk?\n\n"
            "The fitted geometry and saved trial slices are retained. "
            "The corrected attenuation can be regenerated when needed.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel,
        ) != QtWidgets.QMessageBox.Yes:
            return

        def remove(_progress, _cancel):
            delete_geometry_attenuation(run_dir, name)
            return scan_preparation_storage(run_dir)

        def removed(report):
            review = self.prepare_review
            if review.project_stage == (run_dir, name) or review.saved_stage == (run_dir, name):
                review.browser.clear()
                review.saved_stage = None
                review.select_result()
            review.storage_report, review.storage_dir = report, run_dir
            self._rebuild_tree()
            self.live_status.setText(f"Deleted geometry cache {name}")

        self._start_operation("Deleting geometry cache…", remove, removed,
                              cancellable=False, show_activity=False)

    def _project_selected(self, item, column):
        value = item.data(0, QtCore.Qt.UserRole)
        if self._live_ready and not self.session["demo"] and value and value[0] == "partial_volume":
            run_dir, key, blocks = value[1]
            self._show_saved_slices(run_dir, (run_dir, key), blocks, f"Partial volume · {key[:8]}")
            return
        if self._live_ready and not self.session["demo"] and value and value[0] == "radiography_variant":
            self.compare_radiography_variants(focused=value[1])
            return
        if self._live_ready and not self.session["demo"] and value and value[0] == "preparation_stage":
            self.prepare_review.open_saved_stage(*value[1])
            return
        if (
            self._live_ready
            and not self.session["demo"]
            and value
            and value[0] == "reconstruction_stage"
            and self._real_run_dir
        ):
            self._open_volume_in_viewer(value[1])
            return
        if (
            self._live_ready
            and not self.session["demo"]
            and value
            and value[0] == "radiography_result"
        ):
            self.set_stage("Review", "Radiography")
            product = self._live_result.products[value[1]]
            self.right_group_combo.setCurrentText(value[1])
            self.product_combo.setCurrentText("Transmission" if product.transmission is not None else
                                              "Merged counts")
            self.refresh_images()
            self.mark_dirty()
            return
        if self._live_ready and not self.session["demo"] and value and value[0] == "trial":
            panel = self.reconstruction_comparison
            trial = self.session["trials"][value[1]]
            self.set_stage("Trials", "Tomography")
            panel.gallery.select_candidate(trial.get("id"))
            panel.tabs.setCurrentWidget(panel.gallery)
            self.mark_dirty()
            return
        super()._project_selected(item, column)

    def _open_volume_in_viewer(self, stage):
        run_dir = self._real_run_dir
        if not run_dir or self._dataset is None:
            return
        if self._live_task is not None:
            self._pending_volume = run_dir, stage, True
            self.live_status.setText("The selected volume will open after the current operation.")
            return
        if self._dataset.reconstruction_stage == stage and not stage.startswith(WORKING_PREFIX):
            self.postprocessing.section = "view"
            self.set_stage("Results", "Tomography")
            return
        self._start_operation(
            "Opening selected reconstructed volume…",
            lambda _p, _c: self._backend().open_dataset(run_dir, reconstruction_stage=stage),
            self._select_volume_checkpoint,
            show_activity=False,
        )

    def _open_postprocessed_result(self):
        row = self.job_table.currentRow()
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        record = job["record"]
        if job.get("stage") != "postprocess" or record.get("run_dir") != self._real_run_dir:
            return
        try:
            receipt = Path(record["recipe_path"]).with_name("result.json")
            stage = json.loads(receipt.read_text(encoding="utf-8"))["reconstruction_stage"]
            if not isinstance(stage, str) or not stage.startswith((CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX)):
                raise ValueError("The job receipt has no postprocessed checkpoint.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.live_status.setText(f"Could not open the postprocessed result. {exc}")
            return
        self._open_volume_in_viewer(stage)

    def _job_selected(self, row, column, *_args):
        if not self._live_ready:
            return super()._job_selected(row, column, *_args)
        if self.session["demo"]:
            self.open_postprocessed_result_button.hide()
            return super()._job_selected(row, column, *_args)
        if 0 <= row < len(self.jobs):
            record = self.jobs[row]["record"]
            resources = record.get("resources", {})
            gpu_type = resources.get("gpu_type")
            if "gpu_types" in resources:
                gpu_type = " or ".join(resources["gpu_types"]) or "Any"
            telemetry = record.get("telemetry", {})
            self.job_detail.setText(
                f"{record.get('kind', '')} · {self.jobs[row]['status']}"
                + (f" · {gpu_type} GPU" if gpu_type else "")
                + (f" · recovery job {record['recovery_job_id']}" if record.get("recovery_job_id") else "")
                + (" · Slurm recovery setup failed, keep GUI open" if record.get("recovery_error") else "")
                + (f" · node {record['node_list']}" if record.get("node_list") else "")
                + (f" · exit {record['exit_code']}" if record.get("exit_code") else "")
                + (f" · replaces {resources['replaces']}" if resources.get("replaces") else "")
                + (f" · {resources['walltime']} limit" if record.get("kind") == "slurm"
                   and resources.get("walltime") else "")
                + (f" · {telemetry['message']}" if telemetry.get("message") else "")
            )
            if (str(record.get("exit_code", "")).split(":")[0] == "139"
                    and self.jobs[row].get("settings", {}).get("reconstruction", {}).get("backend") == "leap"):
                self.job_detail.setText(self.job_detail.text() + " · LEAP segmentation fault. "
                                        "Try a new submission with one GPU and more host RAM.")
            if record.get("result_error"):
                self.job_detail.setText(f"{self.jobs[row]['status']} · {record['result_error']}")
            self.job_detail.setToolTip(record.get("log_path") or record.get("run_dir", ""))
        else:
            self.job_detail.setText("No submitted jobs")
            self.job_detail.setToolTip("")
        selected = self.jobs[row] if 0 <= row < len(self.jobs) else None
        reconstruction = selected and selected.get("stage") not in ("prepare", "postprocess")
        self.running_slices_button.setEnabled(bool(reconstruction and selected["record"].get("progress_path")))
        show_checkpoints = bool(reconstruction and self.mode == "Tomography" and selected["record"].get("run_dir"))
        self.checkpoint_info.setVisible(show_checkpoints)
        if show_checkpoints:
            folder = str(Path(selected["record"]["run_dir"]) / "checkpoints")
            self.checkpoint_path.setText(folder)
            self.checkpoint_path.setCursorPosition(len(folder))
            self.checkpoint_count.setText(self._checkpoint_summary(selected))
        terminal = self._job_terminal(selected["status"]) if selected else False
        result_available = bool(
            selected and terminal and selected.get("stage") == "postprocess" and self.mode == "Tomography"
            and self._dataset is not None and selected["record"].get("run_dir") == self._real_run_dir
            and selected["record"].get("recipe_path")
            and Path(selected["record"]["recipe_path"]).with_name("result.json").is_file()
        )
        self.open_postprocessed_result_button.setVisible(result_available)
        self.open_postprocessed_result_button.setEnabled(result_available and self._live_task is None)
        self.stop_button.setEnabled(
            selected is not None and not terminal and self._live_task is None
        )
        self.resume_button.setEnabled(
            selected is not None
            and terminal
            and not self._run_in_progress(selected["record"].get("run_dir"))
            and selected["status"].lower().split()[0] not in {"complete", "completed"}
            and self._live_task is None
        )
        self.refresh_jobs_button.setEnabled(bool(self.jobs or self._real_run_dir) and self._poll_task is None)
        self._show_job_progress()

    @staticmethod
    def _checkpoint_summary(job):
        blocks = (job["record"].get("telemetry") or {}).get("blocks", [])
        if not blocks:
            return "No saved chunks reported"
        ranges = sorted((start, stop) for _, start, stop in blocks)
        count = sum(stop - start for start, stop in ranges)
        text = f"{len(ranges)} saved chunks · {count} slices"
        if all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])):
            text += f" (z {ranges[0][0]}–{ranges[-1][1] - 1})"
        return text

    @staticmethod
    def _job_terminal(status):
        words = status.lower().split()
        return bool(words) and words[0].rstrip("+") in {
            "completed",
            "complete",
            "failed",
            "cancelled",
            "canceled",
            "timeout",
            "submission_failed",
            "launch_failed",
            "out_of_memory",
            "node_fail",
            "preempted",
            "boot_fail",
        }

    def _poll_jobs(self, *, manual=True):
        if self.session["demo"] or self._poll_task is not None or self._closing:
            return
        if self._retry_interrupted_job():
            return
        run_dir = self._real_run_dir
        scan = bool(run_dir and self._live_task is None
                    and (manual or time.monotonic() >= self._next_attempt_scan))
        if scan:
            self._next_attempt_scan = time.monotonic() + 30
        known = known_attempts(self.jobs) if scan else set()
        # Frozen recipes can contain thousands of TIFF paths. Only copy the
        # attempt details needed for active scheduler queries.
        jobs = [(dict(job["record"]), job.get("stage")) for job in self.jobs
                if not self._job_terminal(job["status"])]
        if not jobs and not scan:
            return

        def poll(_p, _c):
            from neutron_imaging_tools import execution

            found = reconstruction_attempts(run_dir, known) if scan else []
            jobs.extend((job["record"], None) for job in found)
            updates = []
            for record, stage in jobs:
                try:
                    state = (
                        execution.poll_slurm(record["job_id"])
                        if record.get("kind") == "slurm"
                        else execution.poll_local(record["status_path"])
                    )
                    if state.get("status") == "failed" and record.get("log_path"):
                        try:
                            with Path(record["log_path"]).open("rb") as stream:
                                stream.seek(max(0, stream.seek(0, 2) - 4096))
                                tail = stream.read().decode(errors="replace").strip()
                            if tail:
                                state["result_error"] = tail.splitlines()[-1][:500]
                        except OSError:
                            pass
                    telemetry = self._read_job_progress(record)
                    if telemetry is not None:
                        state["telemetry"] = telemetry
                    status = state.get("state", state.get("status", ""))
                    complete = status.lower() in {"complete", "completed"}
                    if stage == "postprocess" and self._job_terminal(status):
                        try:
                            result = Path(record["recipe_path"]).with_name("result.json")
                            receipt = json.loads(result.read_text(encoding="utf-8"))
                            state["reconstruction_stage"] = receipt["reconstruction_stage"]
                            if receipt.get("export_error"):
                                state["result_error"] = f"Volume saved. Export failed. {receipt['export_error']}"
                            if receipt.get("export_path"):
                                state["export_path"] = receipt["export_path"]
                        except (OSError, ValueError, KeyError) as exc:
                            if complete:
                                state["result_error"] = str(exc)
                    elif complete and stage != "prepare":
                        try:
                            state["reconstruction_stage"] = self._backend().completed_volume_stage(
                                record["run_dir"], record["recipe_path"]
                            )
                        except (OSError, ValueError, KeyError) as exc:
                            state["result_error"] = str(exc)
                except Exception as exc:
                    state = {"poll_error": str(exc)}
                updates.append(
                    (
                        record.get("recipe_path"),
                        record.get("run_dir"),
                        record.get("status_path", record.get("job_id")),
                        state,
                    )
                )
            return run_dir, found, updates

        self._poll_task = _Task(poll)
        self._poll_task.signals.finished.connect(self._jobs_polled)
        self._load_pool.start(self._poll_task)

    @QtCore.Slot(object, object)
    def _jobs_polled(self, result, error):
        if error is not None or self._closing:
            self._poll_finished([], error)
            return
        run_dir, found, updates = result
        known = known_attempts(self.jobs)
        added = []
        if found and self._live_task is not None:
            # A submission or resume may be about to register the same attempt.
            self._next_attempt_scan = 0
        elif run_dir == self._real_run_dir and not self.session["demo"]:
            for job in found:
                if job["record"]["status_path"] not in known:
                    self.jobs.append(job)
                    added.append(len(self.jobs) - 1)
        if not updates:
            self._poll_task = None
            return
        self._poll_finished(updates, None)
        if added:
            self._apply_live_state()
            # Prefer the newest active attempt over a cancelled predecessor.
            active = [i for i in added if not self._job_terminal(self.jobs[i]["status"])]
            self.job_table.selectRow((active or added)[-1])

    @QtCore.Slot(object, object)
    def _poll_finished(self, updates, error):
        self._poll_task = None
        if self._closing:
            return
        if error is not None:
            self.log(f"Job monitoring failed: {error}")
            return
        completed_volumes = {}
        prepared_dirs = []
        job_ended = False
        for recipe_path, run_dir, attempt, state in updates:
            job = next(
                (
                    job
                    for job in self.jobs
                    if job.get("record", {}).get("recipe_path") == recipe_path
                    and job.get("record", {}).get("run_dir") == run_dir
                    and job.get("record", {}).get(
                        "status_path", job.get("record", {}).get("job_id")
                    )
                    == attempt
                ),
                None,
            )
            if job is None:
                continue
            if "poll_error" in state:
                self.job_detail.setText(f"Could not refresh job status: {state['poll_error']}")
                continue
            job["status"] = state.get("state", state.get("status", "UNKNOWN"))
            job_ended |= self._job_terminal(job["status"])
            if job["record"].get("kind") != "slurm":
                job["elapsed"] = max(0, time.time() - job.get("started", time.time()))
            self._accept_progress(job, state.pop("telemetry", None))
            job["record"].update(state)
            if job.get("stage") == "postprocess" and self._job_terminal(job["status"]):
                if state.get("reconstruction_stage"):
                    completed_volumes[run_dir] = state["reconstruction_stage"]
                message = state.get("result_error")
                if state.get("export_path"):
                    message = f"Exported postprocessed volume to {state['export_path']}"
                if message:
                    job["log"].append(message)
                    self.log(message)
            elif job["status"].lower() in {"completed", "complete"}:
                if job.get("stage") == "prepare":
                    try:
                        current = self._recipe()
                        settings = self._backend().preparation_settings
                        matches = (settings(current) == settings(job["settings"])
                                   and preparation_directory(current) == Path(run_dir).resolve())
                    except (OSError, ValueError, TypeError, KeyError):
                        matches = False
                    if matches:
                        prepared_dirs.append(run_dir)
                    else:
                        self.log(
                            f"Preparation completed at {run_dir}; reopen its checkpoints to inspect that saved selection."
                        )
                elif state.get("reconstruction_stage"):
                    completed_volumes[run_dir] = state["reconstruction_stage"]
                elif state.get("result_error"):
                    self.log(f"Job completed at {run_dir}. {state['result_error']}")
        self._refresh_jobs()
        if job_ended:
            # A worker can die between committing a slab and publishing progress.
            if self.mode == "Tomography" and self._dataset is not None:
                self._rebuild_tree()
            self._apply_live_state()
        if updates:
            self.session["execution_jobs"] = deepcopy(self.jobs)
            self.mark_dirty()
        if self._real_run_dir in completed_volumes and not (
            self._pending_volume and self._pending_volume[2]
        ):
            self._pending_volume = self._real_run_dir, completed_volumes[self._real_run_dir], False
        if self._live_task is None and prepared_dirs:
            self.open_checkpoint(prepared_dirs[-1], preserve_settings=True)
        else:
            self._open_pending_volume()
        self._retry_interrupted_job()

    def _open_pending_volume(self):
        if self._live_task is not None or self._closing or self._pending_volume is None:
            return
        folder, stage, open_in_viewer = self._pending_volume
        self._pending_volume = None
        if folder == self._real_run_dir and self.mode == "Tomography":
            if open_in_viewer:
                self._open_volume_in_viewer(stage)
            else:
                self.open_checkpoint(folder, preserve_settings=True, reconstruction_stage=stage)

    @staticmethod
    def _read_job_progress(record):
        path = record.get("progress_path")
        if path:
            try:
                telemetry = json.loads(Path(path).read_text(encoding="utf-8"))
                fraction = float(telemetry["fraction"])
                blocks = telemetry.get("blocks", [])
                if not isinstance(telemetry.get("message", ""), str):
                    return None
                if not isinstance(blocks, list) or not all(
                    isinstance(block, list) and len(block) == 3
                    and isinstance(block[0], str) and type(block[1]) is type(block[2]) is int
                    and 0 <= block[1] < block[2] for block in blocks
                ):
                    return None
                if 0 <= fraction <= 1:
                    telemetry["fraction"] = fraction
                    return telemetry
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return None

    def _show_running_slices(self):
        row = self.job_table.currentRow()
        if not 0 <= row < len(self.jobs):
            return
        record = self.jobs[row]["record"]
        key = record.get("progress_path")
        if not key:
            return
        telemetry = self._read_job_progress(record) or record.get("telemetry", {})
        self._show_saved_slices(record["run_dir"], key, telemetry.get("blocks", ()))

    def _show_saved_slices(self, run_dir, key, blocks, title=None):
        from .reconstruction_run_views import RunningSlicesDialog

        view = self._progress_slices.get(key)
        if view is None:
            view = RunningSlicesDialog(run_dir, self)
            if title:
                view.setWindowTitle(title)
            view.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            view.destroyed.connect(lambda: self._progress_slices.pop(key, None))
            self._progress_slices[key] = view
        view.update_blocks(blocks)
        view.show()
        view.raise_()

    def resume_demo_job(self):
        if self.session["demo"]:
            return super().resume_demo_job()
        row = self.job_table.currentRow()
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        if not self._job_terminal(job["status"]) or job["status"].lower().split()[0] in {
            "complete",
            "completed",
        }:
            return
        self._resume_job(job)

    def _arm_auto_retry(self, record, mail_options, remaining=2):
        if record.get("recovery_job_id"):
            return
        if (remaining and self.auto_retry_check.isChecked() and record.get("kind") == "slurm"
                and record.get("until") == "reconstruct" and record.get("status_path")):
            self._auto_retries[id(record)] = (record, remaining, mail_options)

    def _retry_interrupted_job(self):
        if self._live_task is not None or self._closing or self.session["demo"]:
            return False
        for job in self.jobs:
            record = job["record"]
            if id(record) not in self._auto_retries or not self._job_terminal(job["status"]):
                continue
            _, remaining, mail_options = self._auto_retries.pop(id(record))
            reason = job["status"].upper().split()[0].rstrip("+")
            if reason not in {"NODE_FAIL", "TIMEOUT"} or self._run_in_progress(record["run_dir"]):
                continue
            if reason == "NODE_FAIL" and not record.get("node_list"):
                self.log("Auto-retry skipped because Slurm did not report the failed node.")
                continue
            self._resume_job(job, remaining=remaining, saved_mail=mail_options)
            return True
        return False

    def _resume_job(self, job, *, remaining=None, saved_mail=None):
        automatic = remaining is not None
        background = not automatic and self.auto_retry_check.isChecked() and self.background_retry_check.isChecked()
        record = deepcopy(job["record"])
        resources = deepcopy(record.get("resources", job.get("settings", {}).get("execution", {})))

        try:
            mail_options = {}
            if record.get("kind") == "slurm":
                if automatic:
                    mail_options = saved_mail
                else:
                    mail_options = self._slurm_email_options()
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return

        def resume(_p, _c):
            from neutron_imaging_tools import execution

            launch = (
                execution.submit_slurm if record.get("kind") == "slurm" else execution.launch_local
            )
            kwargs = {"resume": True, **mail_options}
            until = record.get("until") or ("prepare" if job.get("stage") == "prepare" else None)
            if until is not None:
                kwargs["until"] = until
            options = resources
            if record.get("kind") == "slurm" and until != "prepare":
                if job["status"].upper().startswith("NODE_FAIL") and not record.get("node_list"):
                    # Older projects may predate storage of the accounting NodeList.
                    current = execution.poll_slurm(record["job_id"])
                    if not current.get("node_list") or not current["state"].startswith("NODE_FAIL"):
                        raise ValueError("Cannot confirm the failed node. Check Slurm before submitting again.")
                    record["node_list"] = current["node_list"]
                options = retry_resources(record, job["status"], resources)
            if until == "postprocess":
                from .postprocessing_jobs import submit_plan

                plan = json.loads(Path(record["recipe_path"]).read_text(encoding="utf-8"))
                return submit_plan(record["run_dir"], plan, options, **mail_options)
            if automatic:
                claim_auto_retry(record)
            attempt = launch(record["recipe_path"], record["run_dir"], options, **kwargs)
            if background and record.get("kind") == "slurm" and until != "prepare":
                attach_check(attempt, **mail_options)
            return attempt

        def resumed(attempt):
            self._auto_retries.pop(id(job["record"]), None)
            self._arm_auto_retry(attempt, mail_options, remaining - 1 if automatic else 2)
            job.setdefault("previous_attempts", []).append(record)
            job.update(
                record=attempt, status=attempt["status"], started=time.time(), elapsed=0, progress=0
            )
            job.setdefault("log", []).append(f"Resumed frozen recipe: {attempt['recipe_path']}")
            self.session["execution_jobs"] = deepcopy(self.jobs)
            self._refresh_jobs()
            self.mark_dirty()
            stage = (
                "preparation"
                if record.get("until") == "prepare" or job.get("stage") == "prepare"
                else "postprocessing" if job.get("stage") == "postprocess" else "reconstruction"
            )
            self.live_status.setText(
                f"Resumed {stage} using its original recipe and reusable checkpoints"
            )

        self._start_operation(
            f"Auto-retrying job {record['job_id']} after {job['status']}…"
            if automatic else "Resuming saved job from checkpoints…",
            resume, resumed, cancellable=False
        )

    def stop_demo_job(self):
        if self.session["demo"]:
            return super().stop_demo_job()
        row = self.job_table.currentRow()
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        if self._job_terminal(job["status"]):
            return
        record = deepcopy(job["record"])

        self._auto_retries.pop(id(job["record"]), None)

        def stop(_p, _c):
            from neutron_imaging_tools import execution

            if record.get("kind") == "slurm":
                return execution.cancel_slurm(record["job_id"])
            if hasattr(execution, "cancel_local"):
                state = execution.cancel_local(record["status_path"])
                # A chunk may have finished since the last progress poll.
                telemetry = self._read_job_progress(record)
                if telemetry:
                    state["telemetry"] = telemetry
                return state
            raise RuntimeError(
                "This backend does not provide local cancellation; inspect the job log for its process ID."
            )

        def stopped(state):
            self._accept_progress(job, state.pop("telemetry", None))
            job["record"].update(state)
            job["status"] = state.get("state", state.get("status", "cancel_requested"))
            self.session["execution_jobs"] = deepcopy(self.jobs)
            self._refresh_jobs()
            self.mark_dirty()
            self._poll_jobs()

        self._start_operation("Requesting job cancellation…", stop, stopped, cancellable=False)

    def show_job_log(self):
        if self.session["demo"]:
            return super().show_job_log()
        row = self.job_table.currentRow()
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        record = job["record"]
        text = "\n".join(job["log"])
        paths = [Path(record["log_path"])] if record.get("log_path") else []
        if record.get("kind") == "slurm":
            paths = [Path(record["run_dir"]) / f"slurm-{record['job_id']}.{ext}"
                     for ext in ("out", "err")]
        for path in paths:
            text += f"\n\n{path}\n"
            try:
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 128 * 1024))
                    text += stream.read().decode("utf-8", errors="replace")
            except OSError as exc:
                text += str(exc)
        dialog = QtWidgets.QDialog(self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dialog.setWindowTitle("Scientific job log")
        dialog.resize(800, 500)
        layout = QtWidgets.QVBoxLayout(dialog)
        view = QtWidgets.QPlainTextEdit(text)
        view.setReadOnly(True)
        layout.addWidget(view)
        layout.addWidget(button("Close", dialog.close))
        dialog.show()

    def _select_volume_checkpoint(self, handle, *, indices=None, section="view"):
        if handle is not self._dataset:
            self.volume_panel.set_volume(None)
            self._release_volume()
        self._dataset = handle
        self.session["selected_reconstruction_stage"] = handle.reconstruction_stage
        self._update_volume_view(handle, indices=indices)
        self.postprocessing.section = section
        self.set_stage(self.postprocessing.stage_for(section), "Tomography")
        self._rebuild_tree()
        self.mark_dirty()
        self.live_status.setText(f"Opened volume checkpoint · {handle.reconstruction_stage}")

    def _run_postprocessing(self, source, steps, target, resources, *, step=None, export=None):
        from .postprocessing_jobs import run_plan, submit_plan

        run_dir = str(source.run_dir)
        if source is not self._dataset or self._live_task is not None or self._run_in_progress(run_dir):
            return
        try:
            mail = self._slurm_email_options() if target == "Cluster" else {}
        except ValueError as exc:
            self.live_status.setText(str(exc))
            return
        from .working_volume import current_identity

        stage = source.reconstruction_stage
        plan = {"source_stage": stage, "steps": deepcopy(steps), "source_identity": source.volume_identity}
        if target == "Cluster":
            if export is not None:
                plan["export"] = {
                    "destination": str(export.destination.expanduser().resolve()),
                    "format_name": export.format_name,
                    "compression": export.compression,
                }
            for key in ("filter", "rings"):
                if key in plan["steps"]:
                    settings = plan["steps"][key]
                    settings["memory_gb"] = resources["memory_gb"]
                    if settings["method"] == "bm4d":
                        settings["cpus"] = resources["cpus"]
        indices = (self.postprocessing._panels["crop"].viewer.native_indices()
                   if "crop" in steps else self.volume_panel.native_indices())

        if step in ("filter", "rings"):
            indices = (self.postprocessing._panels[step].slice_index, *indices[1:])

        def launch(progress, cancel):
            plan["working_identity"] = current_identity(source)
            if source.store.manifest(stage)["identity"] != plan["source_identity"]:
                raise ValueError("The selected volume has changed. Reopen it before processing.")
            if target == "Cluster":
                return submit_plan(run_dir, plan, resources, **mail)
            from neutron_imaging_tools.resources import resource_context

            with resource_context(self._backend().local_resources(resources)):
                name = run_plan(run_dir, plan, progress, cancel)
            return self._backend().open_dataset(run_dir, reconstruction_stage=name)

        def finished(result):
            if target == "Cluster":
                log = [f"Frozen plan: {result['recipe_path']}", f"Run directory: {run_dir}"]
                if "export" in plan:
                    log.append(f"Export when complete: {plan['export']['destination']}")
                self.jobs.append(dict(
                    name="Postprocessing", stage="postprocess", target=target, status=result["status"],
                    progress=0, elapsed=0, started=time.time(), settings=plan, record=result,
                    log=log,
                ))
                self.session["execution_jobs"] = deepcopy(self.jobs)
                self._refresh_jobs()
                self.job_table.selectRow(len(self.jobs) - 1)
                self.live_status.setText(f"Submitted postprocessing job {result['job_id']}")
                self.mark_dirty()
                return
            positions = indices
            if "crop" in steps:
                positions = [
                    i - lo if lo <= i < hi else (hi - lo) // 2
                    for i, (lo, hi) in zip(indices, steps["crop"])
                ]
            section = {"crop": "filter", "filter": "rings"}.get(step, "compare")
            self._select_volume_checkpoint(result, indices=positions, section=section)
            self.live_status.setText("Postprocessed volume updated · " + " × ".join(map(str, result.volume.shape)) + " voxels")

        self._start_operation(
            "Submitting postprocessing…" if target == "Cluster" else "Postprocessing volume…",
            launch, finished, cancellable=target == "Local", show_activity=target == "Cluster",
        )

    def _process_volume_step(self, panel, step):
        if panel.handle is not self._dataset or not panel.save_button.isEnabled():
            return
        value = panel.bounds() if step == "crop" else panel.settings()
        self._run_postprocessing(panel.handle, {step: value}, "Local", self._resources(), step=step)

    def export_volume_slice(self):
        if self._live_task is not None:
            return
        if self.session["demo"]:
            image = self.volume_panel.native_axial_slice()
            if image is not None:
                self._export_axial_image(image, "demo-axial", None, self.volume_panel.native_indices()[0])
            return
        handle = self._dataset
        if handle is None or handle.volume is None:
            return
        z = self.volume_panel.native_indices()[0]
        name = "reconstruction-crop-axial" if "volume_crop" in handle.volume_metadata else "reconstruction-axial"

        def export(image):
            if self._dataset is not handle:
                self.live_status.setText("The selected volume changed. Export the slice again.")
                return
            self._export_axial_image(image, name, handle, z)

        image = self.volume_panel.native_axial_slice(load=False)
        if image is not None:
            export(image)
        else:
            self._start_operation(
                "Reading axial slice for export…",
                lambda _progress, _cancel: np.asarray(handle.volume[z, :, :]),
                export, show_activity=False,
            )

    def _export_axial_image(self, image, name, handle, z):
        import tifffile

        from .export_dialogs import CurrentImageExportDialog
        from .exporting import crop_image, protect_input_files, write_json
        from .image_analysis import image_extent
        from .volume_export import protect_volume_export, volume_world_origin

        if handle is None:
            spacing = (self.demo.pixel_size_mm,) * 3
            origin = (0.0, 0.0, 0.0)
            units = "Intensity"
        else:
            spacing = handle.volume_spacing_mm
            origin = volume_world_origin(handle)
            units = {"inverse_mm": "Attenuation (mm⁻¹)", "inverse_pixel": "Attenuation (pixel⁻¹)"}.get(
                handle.volume_metadata.get("units"), "Intensity",
            )
        dz, dy, dx = spacing
        height, width = image.shape
        levels = self.volume_panel.levels
        dialog = CurrentImageExportDialog(
            image=image, image_name=name, initial_directory=self.output_edit.text(),
            colormap=levels.colormap, viewer_levels=levels.limits, gamma=levels.gamma,
            image_extent=image_extent((0, 0, width, height), (origin[2], origin[1]), (dx, dy)),
            coordinate_labels=("X (mm)", "Y (mm)"), intensity_label=units,
            companion_json=False, parent=self,
        )
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            dialog.deleteLater()
            return
        options = dialog.options()
        path = options.path
        sidecar = path.with_suffix(".json")
        targets = (path, sidecar) if options.companion_json else (path,)
        try:
            protect_input_files(targets, self.session["sources"].values())
            if handle is not None:
                for target in targets:
                    protect_volume_export(target, handle)
            exported = crop_image(image, options.crop_bounds)
            x, y = (options.crop_bounds or (0, 0))[:2]
            position_mm = origin[0] + z * dz
            metadata = {
                "schema": "neutron-imaging-gui/scientific-array-v1",
                "workspace_demo": handle is None,
                "quantity": "illustrative" if handle is None else "reconstructed_attenuation",
                "shape": list(exported.shape),
                "slice_axis": "z",
                "slice_index": z,
                "slice_position_mm": position_mm,
                "slice_origin_mm": [position_mm, origin[1] + y * dy, origin[2] + x * dx],
                "voxel_spacing_mm": list(spacing),
                "crop_bounds": options.crop_bounds,
            }
            if handle is not None:
                metadata.update(
                    run_dir=str(handle.run_dir), checkpoint_stage=handle.reconstruction_stage,
                    reconstruction_metadata=deepcopy(handle.volume_metadata),
                    slice_acquisition_index=z + handle.volume_index_origin[0],
                )
            if options.format == "tiff":
                path.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(
                    path, exported, metadata=metadata if options.embed_tiff_metadata else None,
                    photometric="minisblack", resolution=(10 / dx, 10 / dy), resolutionunit="CENTIMETER",
                )
            else:
                dialog.write_figure(path)
            if options.companion_json:
                write_json(sidecar, metadata)
        except Exception as exc:
            self.live_status.setText(f"Export failed: {exc}")
        else:
            self.log(f"Exported axial slice: {path}")
        finally:
            dialog.deleteLater()

    def _choose_volume_export(self, handle, *, output_layout=None):
        from .volume_export_dialog import VolumeExportDialog

        destination = Path(self.output_edit.text()) / "reconstructed-volume.ome.tif"
        suffix = "-postprocessed-volume.ome.tif" if output_layout is not None else "-volume.ome.tif"
        if self._volume_export_root is not None:
            destination = self._volume_export_root / f"{self._project_file_stem()}{suffix}"
        elif output_layout is not None:
            destination = destination.with_name("postprocessed-volume.ome.tif")
        dialog = VolumeExportDialog(
            handle, index=self.volume_panel.native_indices()[0], destination=destination,
            output_layout=output_layout, parent=self,
        )
        try:
            if dialog.exec_() == QtWidgets.QDialog.Accepted:
                return dialog.options()
        finally:
            dialog.deleteLater()

    def export_volume_stack(self):
        from .exporting import protect_input_files
        from .volume_export import save_volume_export

        handle = self._dataset
        if handle is None or handle.volume is None or self._live_task is not None:
            return
        export = self._choose_volume_export(handle)
        if export is None:
            return
        destination = export.destination
        source_groups = [tuple(paths) for paths in self.session["sources"].values()]

        def export_stack(progress, cancel):
            protect_input_files((destination,), source_groups)
            return save_volume_export(
                handle, destination, format_name=export.format_name, compression=export.compression,
                progress=progress, cancel_event=cancel,
            )

        self._start_operation(
            "Exporting reconstructed volume…", export_stack,
            lambda path: self.live_status.setText(f"Exported reconstructed volume to {path}"),
            show_activity=False,
        )

    def _export_array(self, image, filename):
        if self.session["demo"] or (self._live_result is None and self._dataset is None):
            return super()._export_array(image, filename)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export scientific array",
            str((self._radiography_export_directory() if self.mode == "Radiography" else Path(self.output_edit.text())) / filename),
            "TIFF (*.tif *.tiff)",
        )
        if not path:
            return
        from .exporting import build_export_manifest, image_export_metadata, protect_input_files, write_tiff

        try:
            protect_input_files([path], self.session["sources"].values())
        except (ValueError, OSError) as exc:
            self.live_status.setText(f"Export failed: {exc}")
            return

        if (
            self._live_result is not None
            and self.mode == "Radiography"
            and self.views.currentWidget() is not self.data_page
        ):
            products = list(self._live_result.products.values())
            product = products[min(max(0, self.right_group_combo.currentIndex()), len(products) - 1)]
            kind = {
                "Transmission": "transmission",
                "Denoised transmission": "denoised_transmission",
                "Denoising difference": "denoising_difference",
                "Attenuation": "attenuation",
                "Merged counts": "combined",
                "White field": "white",
                "Dark field": "dark",
            }[self.product_combo.currentText()]
            name = f"reference_{kind}" if kind in {"white", "dark"} else f"{product.name}_{kind}"
            metadata = image_export_metadata(build_export_manifest(self._live_result), name, image)
        else:
            metadata = {
                "schema": "neutron-imaging-gui/scientific-array-v1",
                "workspace_demo": False,
                "quantity": "reconstructed_attenuation"
                if filename.startswith("reconstruction")
                else "raw_detector_preview"
                if self.views.currentWidget() is self.data_page
                else self.product_combo.currentText().lower(),
                "run_dir": self._real_run_dir,
                "shape": list(image.shape),
                "projection_index": self.frame_slider.value(),
                "scientific_recipe": self.session.get("scientific_recipe"),
            }
        try:
            write_tiff(path, image, metadata=metadata)
        except Exception as exc:
            self.live_status.setText(f"Export failed: {exc}")
        else:
            self.log(f"Exported scientific array: {path}")

    def open_session_path(self, path):
        if self._live_task is not None:
            self.log(
                "Finish or cancel the active scientific operation before opening another workspace."
            )
            return False
        return super().open_session_path(path)

    def _restore_radiography_cache(self, *, on_finished=None):
        from .processing import load_reduction_checkpoint, replay_reduction

        cache = self.session.get("radiography_cache")
        replay = self.session.get("radiography_replay")
        memory_mb = self.memory_spin.value() * 1024

        def read(progress, cancel):
            if cache:
                if not Path(cache).is_dir():
                    raise ValueError(f"Missing result folder · {cache}. Restore it alongside the project or process again.")
                return load_reduction_checkpoint(cache)
            return replay_reduction(replay, memory_mb=memory_mb, progress=progress, cancel_event=cancel)

        def restored(result):
            roi = deepcopy(self.session["display"].get("roi"))
            self._live_result = result
            with QtCore.QSignalBlocker(self.compare_check):
                self.compare_check.setChecked(self.session["display"].get("radiography_compare") is True)
            if "radiography_crop" not in self.session["pipeline"]:
                self.session["pipeline"]["radiography_crop"] = deepcopy(getattr(result.config, "crop", None))
            if "radiography_denoise" not in self.session["pipeline"] and result.config is not None:
                params = deepcopy(getattr(result.config, "denoise_params", None) or {})
                self.session["pipeline"]["radiography_denoise"] = {
                    "method": getattr(result.config, "denoise_method", "none"),
                    "sigma": params.get("sigma", "auto"),
                    "strength": params.get("strength", 1),
                }
                self.session["pipeline"].setdefault("advanced_settings", {})["denoise_params"] = params
                self._load_live_options()
            self._update_real_product_choices()
            if self.mode == "Radiography":
                self.frame_slider.setMaximum(max(0, len(result.products) - 1))
            self._placing_dose_roi = True
            try:
                self.refresh_images()
            finally:
                self._placing_dose_roi = False
            if roi:
                self.session["display"]["roi"] = roi
                self._restore_roi_rectangle()
            self._rebuild_tree()
            self.live_status.setText(f"Reopened reduction · {len(result.products)} group(s)")

        self._start_operation(
            "Opening saved radiography reduction…" if cache else "Reprocessing saved radiography inputs…",
            read,
            restored,
            on_finished=on_finished,
        )

    def _restore_workspace_results(self):
        def restore_views():
            self.prepare_review.restore_workspace_view(self.session.get("prepare_view"))
            if self._dataset is not None and self._dataset.volume is not None:
                self.volume_panel.restore_workspace_view(self.session.get("volume_view"))
            self._rebuild_tree()
            indices = self.session.get("volume_indices")
            if (
                self._dataset is not None and self._dataset.volume is not None
                and isinstance(indices, list) and len(indices) == 3
                and all(type(value) is int for value in indices)
            ):
                self.volume_panel.set_indices(*indices)
            self.postprocessing.open_section(self.session.get("postprocessing_section"), restore=True)
            comparison = self.session.get("reconstruction_comparison")
            if isinstance(comparison, dict):
                index = comparison.get("slice", 0)
                self._load_comparison_pair(
                    comparison.get("pair"), index=index if type(index) is int else 0,
                    on_finished=self._restore_trial_selection,
                )
            else:
                self._restore_trial_selection()

        def restore_geometry():
            self._restore_geometry_preview(restore_views)

        def restore_radiography():
            if self.session.get("radiography_cache") or self.session.get("radiography_replay"):
                self._restore_radiography_cache(on_finished=restore_geometry)
            else:
                restore_geometry()

        checkpoint = self.session.get("run_dir")
        if checkpoint:
            self.open_checkpoint(checkpoint, preserve_settings=True, on_finished=restore_radiography)
        else:
            restore_radiography()

    def _replace_session(self, session, *, demo):
        self._radio_selections_restored = False
        if self._live_task is not None:
            self.log(
                "Finish or cancel the active scientific operation before replacing the workspace."
            )
            return
        self._clear_real_data()
        number_reconstruction_variants(session)
        super()._replace_session(session, demo=demo)
        if self._live_ready:
            self._auto_retries.clear()
            self.jobs = deepcopy(session.get("execution_jobs", [])) if not demo else []
            if self._project_root is not None and not demo:
                self.output_edit.setText(str(self._new_run_directory()))
            self._load_live_options()
            self.include_subfolders.setChecked(bool(session.get("source_directories", {}).get("recursive")))
            previous_updating = self._updating
            self._updating = True
            try:
                self.reconstruction_comparison.restore(session.get("reconstruction_comparison"))
            finally:
                self._updating = previous_updating
            self._apply_capabilities()
            self._refresh_jobs()
            if not demo:
                self._restore_workspace_results()

    def closeEvent(self, event):
        super().closeEvent(event)
        if event.isAccepted():
            self.postprocessing.clear()
            # Native preview pairs can keep source TIFFs mapped on Windows.
            self.radiography_process.clear_stage_results()
            self._radiography_step_state = None
            self.volume_panel.set_volume(None)
            self._release_volume()
            self._dataset = None

    def _release_volume(self):
        store = getattr(getattr(self._dataset, "volume", None), "store", None)
        if store is not None:
            self.volume_panel._slice_pool.waitForDone()
            # Windows locks an archive until the reader releases the handle.
            store.close()

    def _shutdown_pools(self):
        return (*super()._shutdown_pools(), *self.postprocessing.shutdown_pools())

    def _stop_background_tasks(self):
        super()._stop_background_tasks()
        self.postprocessing.stop()
        if self._live_task is not None:
            self._live_task.cancel.set()
        if self._poll_task is not None:
            self._poll_task.cancel.set()
        if self._roi_task is not None:
            self._roi_task.cancel.set()
        if self._live_ready:
            self._poll_timer.stop()
            self._progress_timer.stop()


__all__ = ["LiveWorkspaceWindow"]
