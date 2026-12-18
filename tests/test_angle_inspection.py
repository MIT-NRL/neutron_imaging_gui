"""Acquisition angle inspection is independent of preparation and reconstruction."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qtpy import QtWidgets

from neutron_imaging_gui.angle_dialog import AngleInspectorDialog
from neutron_imaging_gui.live_backend import inspect_angles, make_recipe, preview_for_roi
from neutron_imaging_gui.workspace_model import default_session


class AngleInspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Qt supports one QApplication lifetime per process; keep it alive
        # across this and subsequent viewer/workflow test classes.
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.session = default_session()
        self.session["demo"] = False
        self.session["pipeline"]["dose"] = True  # Inspection must not require an ROI.
        files = []
        for i in range(5):
            path = Path(self.directory.name) / f"projection_{i:03d}.tif"
            description = f"SampleTheta1_VAL:{i * 30}; SampleTheta1_RVAL:{i * 30 + 0.2}; SampleTheta2_VAL:{7}; SampleTheta2_RVAL:{i * 15 + 0.5}"
            tifffile.imwrite(path, np.full((6, 8), i, np.float32), description=description)
            files.append(str(path))
        self.session["sources"]["projections"] = files
        self.options = {
            "binning": [1, 1],
            "projection_stride": 2,
            "max_projections": 3,
            "angle_source": "metadata",
        }

    def tearDown(self):
        self.directory.cleanup()

    def test_both_motor_stages_and_readbacks_are_visible_and_selectable(self):
        self.options.update(angle_key="SampleTheta2_RVAL", angle_scale=-2.0, angle_offset_deg=10.0)
        result = inspect_angles(self.session, self.options)
        self.assertEqual(result["indices"], [0, 2, 4])
        self.assertEqual(result["angles_deg"], [9.0, -51.0, -111.0])
        self.assertEqual(result["selected_field"], "SampleTheta2_RVAL")
        self.assertEqual(
            set(result["available_fields"]),
            {"SampleTheta1_VAL", "SampleTheta1_RVAL", "SampleTheta2_VAL", "SampleTheta2_RVAL"},
        )
        self.assertEqual(result["rows"][1]["angle_fields"]["SampleTheta1_RVAL"], 60.2)
        self.assertTrue(result["summary"]["monotonic"])
        self.assertFalse((Path(self.directory.name) / "checkpoints").exists())

    def test_custom_numeric_angle(self):
        for i, path in enumerate(self.session["sources"]["projections"]):
            tifffile.imwrite(
                path, np.zeros((6, 8), np.uint16),
                extratags=[(65080, "d", 1, i * 0.75, False)],
            )
        result = inspect_angles(self.session, dict(self.options, angle_key="TIFF[65080] 65080"))
        self.assertEqual(result["angles_deg"], [0, 1.5, 3])

    def test_stage_three_private_tiff_tags(self):
        for i, path in enumerate(self.session["sources"]["projections"]):
            tifffile.imwrite(
                path, np.zeros((6, 8), np.uint16),
                extratags=[
                    (65054, "s", 0, "SampleTheta1_VAL:0.002500", False),
                    (65064, "s", 0, f"SampleTheta3_VAL:{i}", False),
                    (65065, "s", 0, f"SampleTheta3_RVAL:{i + 0.01}", False),
                ],
            )
        for field, expected in [
            ("SampleTheta3_VAL", [0, 2, 4]),
            ("SampleTheta3_RVAL", [0.01, 2.01, 4.01]),
        ]:
            result = inspect_angles(self.session, dict(self.options, angle_key=field))
            self.assertEqual(result["angles_deg"], expected)

    def test_constant_wrong_motor_warns_without_hiding_values(self):
        self.options["angle_key"] = "SampleTheta2_VAL"
        result = inspect_angles(self.session, self.options)
        self.assertEqual(result["angles_deg"], [7.0, 7.0, 7.0])
        self.assertEqual(result["summary"]["duplicate_count"], 2)
        self.assertTrue(any("constant" in warning for warning in result["warnings"]))

    def test_missing_field_is_visible_without_automatic_fallback(self):
        self.options["angle_key"] = "RotationAngle"
        result = inspect_angles(self.session, self.options)
        self.assertEqual(result["angles_deg"], [None, None, None])
        self.assertEqual(result["summary"]["missing_count"], 3)
        self.assertTrue(any("missing" in warning for warning in result["warnings"]))

    def test_manual_values_use_original_acquisition_before_stride_and_adjustment(self):
        self.options.update(
            angle_source="manual",
            manual_angles={"start": 350.0, "stop": 400.0, "endpoint": False},
            angle_scale=-1.0,
            angle_offset_deg=5.0,
        )
        result = inspect_angles(self.session, self.options)
        self.assertEqual(result["angles_deg"], [-345.0, -365.0, -385.0])
        self.assertEqual(result["selected_field"], "Explicit angles")

    def test_roi_browsing_indexes_the_selected_acquisition(self):
        self.session["pipeline"]["dose"] = False
        self.session["pipeline"]["ring_method"] = "None"
        recipe = make_recipe(self.session, self.options)
        first = preview_for_roi(recipe, 0)
        last = preview_for_roi(recipe, 2)
        self.assertEqual(first["count"], 3)
        self.assertEqual(last["acquisition_index"], 4)
        np.testing.assert_array_equal(first["image"], np.zeros((6, 8), np.float32))
        np.testing.assert_array_equal(last["image"], np.full((6, 8), 4.0, np.float32))
        with self.assertRaises(ValueError):
            preview_for_roi(recipe, 3)

    def test_dialog_keeps_missing_angles_and_raw_field_columns(self):
        app = self.app
        self.options["angle_key"] = "RotationAngle"
        report = inspect_angles(self.session, self.options)
        dialog = AngleInspectorDialog(report)
        self.assertEqual(dialog.table.rowCount(), 3)
        self.assertEqual(dialog.table.columnCount(), 7)
        self.assertEqual(dialog.table.item(0, 2).text(), "—")
        self.assertIn("missing", dialog.warning_label.text())
        dialog.close()
        dialog.deleteLater()
        app.processEvents()
