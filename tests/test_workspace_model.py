"""Checks for illustrative image contracts and workspace metadata persistence."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from neutron_imaging_gui.workspace_model import (
    DemoData,
    default_session,
    load_session,
    save_session,
)


class DemoDataTests(unittest.TestCase):
    def test_deterministic_cached_volume_and_height_variation(self):
        demo = DemoData()
        self.assertIsNone(demo._volume)
        volume = demo.volume
        self.assertIs(volume, demo.volume)
        self.assertEqual(volume.shape, (96, 192, 192))
        self.assertEqual(volume.dtype, np.float32)
        np.testing.assert_array_equal(volume, DemoData().volume)
        self.assertFalse(np.array_equal(volume[0], volume[48]))
        self.assertFalse(np.array_equal(volume[48], volume[95]))

    def test_image_shapes_artifacts_and_geometry(self):
        demo = DemoData()
        for image, shape in (
            (demo.projection(), (96, 192)),
            (demo.sinogram(), (180, 192)),
            (demo.slice(48), (192, 192)),
        ):
            self.assertEqual(image.shape, shape)
            self.assertEqual(image.dtype, np.float32)
            self.assertTrue(np.isfinite(image).all())
        self.assertFalse(np.array_equal(demo.projection(), demo.projection(corrected=False)))
        self.assertFalse(np.array_equal(demo.slice(48), demo.slice(48, center=100)))
        self.assertFalse(np.array_equal(demo.slice(10), demo.slice(10, roll=5)))
        np.testing.assert_allclose(demo.slice(48), demo.volume[48], atol=1e-7)
        with self.assertRaises(ValueError):
            demo.slice(-1)


class WorkspaceSessionTests(unittest.TestCase):
    def test_old_processing_stages_migrate_without_changing_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            for stage in ("References", "Normalize", "Export"):
                destination = "Review" if stage == "Export" else "Process"
                session = default_session()
                session["mode"] = "Radiography"
                session["stages"]["Radiography"] = stage
                session["pipeline"]["dose"] = True
                session["display"]["show_plots"] = False
                path.write_text(json.dumps(session))
                restored = load_session(path)
                self.assertEqual(restored["stages"]["Radiography"], destination)
                expected = copy.deepcopy(session)
                expected["stages"]["Radiography"] = destination
                self.assertEqual(restored, expected)
                save_session(session, path)
                self.assertEqual(load_session(path), expected)
                self.assertEqual(session["stages"]["Radiography"], stage)

    def test_optional_manual_display_range_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workspace.json"
            for levels in (None, [-0.2, 1.5]):
                session = default_session()
                session["display"]["manual_levels"] = levels
                save_session(session, path)
                self.assertEqual(load_session(path), session)
            for levels in ([1, 1], [2, 1], [True, 2], [0, float("inf")], [1], "0,1"):
                session["display"]["manual_levels"] = levels
                with self.subTest(levels=levels), self.assertRaises(ValueError):
                    save_session(session, path)

    def test_optional_radiography_crop_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workspace.json"
            for crop in (None, [0, 10, 20, 40]):
                session = default_session()
                session["pipeline"]["radiography_crop"] = crop
                save_session(session, path)
                self.assertEqual(load_session(path), session)
            for crop in ([0, 0, 2, 3], [0, 5, 5, 2], [-1, 5, 0, 3], [True, 4, 0, 2], [0, 5, 0, 2.5]):
                session["pipeline"]["radiography_crop"] = crop
                with self.subTest(crop=crop), self.assertRaises(ValueError):
                    save_session(session, path)

    def test_roundtrip_extra_metadata_and_independent_defaults(self):
        session = default_session()
        session["selection"] = {"trial": 2}
        session["sources"]["projections"] = ["/some/file.tif"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workspace.json"
            self.assertEqual(save_session(session, path), path)
            self.assertEqual(load_session(path), session)
            self.assertEqual(list(Path(directory).iterdir()), [path])
        self.assertEqual(default_session()["sources"]["projections"], [])

    def test_reject_invalid_schema_and_malformed_values(self):
        mutations = [("schema", "wrong"), ("display", {"gamma": float("nan")})]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for key, value in mutations:
                session = default_session()
                session[key] = value
                path.write_text(json.dumps(session))
                with self.assertRaises(ValueError):
                    load_session(path)
            for group, field, value in [
                ("display", "low", 101),
                ("reconstruction", "cpus", True),
                ("geometry", "rows", [-1]),
                ("pipeline", "strength", float("inf")),
            ]:
                session = default_session()
                session[group][field] = value
                with self.assertRaises(ValueError):
                    save_session(session, path)
            session = default_session()
            session["raw_data"] = np.zeros((2, 2))
            with self.assertRaises(ValueError):
                save_session(session, path)

    @staticmethod
    def _populated_session():
        session = default_session()
        session["display"]["roi"] = [3, 4, 30, 25]
        session["geometry"]["adopted_values"] = {"center": 95.5, "roll": 0.18}
        session["variants"] = [
            {
                "name": "Ring comparison",
                "demo": True,
                "parent": "Transmission · demo",
                "pipeline": copy.deepcopy(session["pipeline"]),
                "created": "2026-11-11T12:00:00",
            }
        ]
        session["trials"] = [
            {
                "name": "Geometry comparison",
                "demo": True,
                "backend": "LEAP",
                "method": "FBP",
                "geometry": copy.deepcopy(session["geometry"]),
                "parent": "Attenuation · demo",
                "promoted": False,
            }
        ]
        return session

    def test_root_shaped_variants_and_trials_roundtrip(self):
        session = self._populated_session()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workspace.json"
            save_session(session, path)
            self.assertEqual(load_session(path), session)
            session["demo"] = False
            session["geometry"]["rows"] = [10, 480, 850]
            save_session(session, path)
            self.assertEqual(load_session(path), session)

    def test_nested_invalid_fields_have_explicit_errors(self):
        invalid = [
            (("stages", "Tomography"), "Invalid", "stages.Tomography"),
            (("geometry", "rows"), [10, 48], "geometry.rows"),
            (("geometry", "rows"), [10, 48, 96], "geometry.rows"),
            (("geometry", "adopted_values", "roll"), "bad", "adopted_values.roll"),
            (("variants", 0), {}, "variants[0]"),
            (("variants", 0, "name"), "Baseline", "variants[0].name"),
            (("variants", 0, "demo"), False, "variants[0].demo"),
            (("variants", 0, "parent"), None, "variants[0].parent"),
            (("variants", 0, "pipeline", "strength"), 1.1, "pipeline.strength"),
            (("variants", 0, "pipeline", "ring_method"), "invalid", "pipeline.ring_method"),
            (("trials", 0), 1, "trials[0]"),
            (("trials", 0, "geometry", "rows"), [0, 1, 100], "geometry.rows"),
            (("trials", 0, "geometry", "center"), float("nan"), "geometry.center"),
            (("trials", 0, "promoted"), "yes", "promoted"),
            (("trials", 0, "demo"), False, "demo"),
            (("trials", 0, "backend"), "Unknown", "backend"),
            (("trials", 0, "method"), "lprec", "method"),
            (("reconstruction", "method"), "fourierrec", "reconstruction.method"),
            (("reconstruction", "cpus"), 1025, "reconstruction.cpus"),
            (("reconstruction", "memory_gb"), 2.5, "reconstruction.memory_gb"),
            (("display", "gamma"), 5.1, "display.gamma"),
            (("display", "low"), 50, "display.low"),
            (("display", "roi"), [1, 2, -1, 20], "display.roi"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.json"
            for keys, value, error in invalid:
                with self.subTest(field=keys):
                    session = self._populated_session()
                    container = session
                    for key in keys[:-1]:
                        container = container[key]
                    container[keys[-1]] = value
                    path.write_text(json.dumps(session))
                    with self.assertRaises(ValueError) as caught:
                        load_session(path)
                    self.assertIn(error, str(caught.exception))
            session = self._populated_session()
            session["variants"].append(copy.deepcopy(session["variants"][0]))
            with self.assertRaisesRegex(ValueError, "unique"):
                save_session(session, path)


if __name__ == "__main__":
    unittest.main()
