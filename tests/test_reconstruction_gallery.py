import os
import unittest

import numpy as np
from qtpy import QtCore, QtWidgets

from neutron_imaging_gui.reconstruction_gallery import ReconstructionGallery
from neutron_imaging_gui.reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def candidate(identifier, parent="/run"):
    return {"id": identifier, "name": identifier.upper(), "backend": "LEAP", "parent": parent}


def payload(rows, values):
    return {
        "backend": "leap",
        "geometry": {"center": 1.5},
        "rows": rows,
        "images": [np.full((4, 4), value, np.float32) for value in values],
    }


class ReconstructionGalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.gallery = ReconstructionGallery()
        self.addCleanup(self.gallery.deleteLater)

    def test_three_checked_variants_use_one_detector_row_and_shared_levels(self):
        gallery = self.gallery
        requests = []
        gallery.payloadsRequested.connect(requests.append)
        gallery.set_candidates([candidate(name) for name in ("a", "b", "c")])
        for name in ("b", "a", "c"):
            gallery.select_candidate(name)
        self.app.processEvents()
        self.assertEqual(requests, [["b", "a", "c"]])
        gallery.set_payloads({
            "a": payload([10, 11], [1, 2]),
            "b": payload([10, 11], [3, 4]),
            "c": payload([11], [5]),
        })
        self.assertEqual(gallery.detector_row, 10)
        self.assertIsNone(gallery.canvases["c"].image)
        self.assertFalse(gallery.level_controls.raw_toggle.isChecked())
        self.assertEqual(gallery.display.limits, (1.0, 3.0))
        gallery.row_slider.setValue(1)
        self.assertEqual(gallery.detector_row, 11)
        self.assertEqual(list(gallery.canvases), ["b", "a", "c"])
        for key, value in (("a", 2), ("b", 4), ("c", 5)):
            canvas = gallery.canvases[key]
            np.testing.assert_array_equal(canvas.image, np.full((4, 4), value))
            self.assertEqual(tuple(canvas.image_item.getLevels()), (2.0, 5.0))
        gallery.level_controls.raw_toggle.click()
        gallery.row_slider.setValue(0)
        self.assertEqual(gallery.display.limits, (2.0, 5.0))
        gallery.level_controls.reset_button.click()
        self.assertFalse(gallery.level_controls.raw_toggle.isChecked())
        self.assertEqual(gallery.display.limits, (1.0, 3.0))
        gallery.row_slider.setValue(1)
        self.assertFalse(gallery.compare_button.isEnabled())

        gallery.variants.item(2).setCheckState(QtCore.Qt.Unchecked)
        comparisons = []
        gallery.comparisonRequested.connect(comparisons.append)
        gallery.compare_button.click()
        self.assertEqual(comparisons, [["b", "a"]])
        self.assertEqual(gallery.snapshot(), {"selected": ["b", "a"], "row": 11, "focus": "c"})
        gallery.variants.item(0).setCheckState(QtCore.Qt.Unchecked)
        gallery.select_candidate("c")
        gallery.set_payload("c", payload([11], [5]))
        gallery.compare_button.click()
        self.assertEqual(comparisons[-1], ["b", "c"])

    def test_restore_requests_saved_ids_and_passes_pair_to_viewer(self):
        gallery = self.gallery
        requests = []
        gallery.payloadsRequested.connect(requests.append)
        gallery.restore({"selected": ["b", "missing", "a"], "row": 20, "focus": "a"})
        gallery.set_candidates([candidate("a"), candidate("b", "/different-run")])
        self.app.processEvents()
        self.assertEqual(requests, [["b", "a"]])
        gallery.set_payloads({"a": payload([10, 20], [1, 2]), "b": payload([10, 20], [5, 6])})
        self.assertEqual(gallery.detector_row, 20)
        self.assertEqual(gallery.focused_variant, "a")
        comparisons = []
        gallery.comparisonRequested.connect(comparisons.append)
        gallery.compare_button.click()
        self.assertEqual(comparisons, [["b", "a"]])

    def test_gallery_reflows_and_limits_checked_variants(self):
        gallery = self.gallery
        identifiers = [str(index) for index in range(10)]
        gallery.set_candidates([candidate(identifier) for identifier in identifiers])
        visited = []
        gallery.focusChanged.connect(visited.append)
        for index, identifier in enumerate(identifiers):
            gallery.select_candidate(identifier)
            size = min(index + 1, 9)
            columns = min(2, size) if size <= 4 else 3
            self.assertEqual(len(gallery.canvases), size)
            for position, checked in enumerate(identifiers[:size]):
                item = gallery.tiles.indexOf(gallery.canvases[checked])
                self.assertEqual(gallery.tiles.getItemPosition(item)[:2], divmod(position, columns))
        self.assertEqual(gallery.variants.item(9).checkState(), QtCore.Qt.Unchecked)
        gallery.select_candidate("1")
        self.assertEqual(gallery.focused_variant, "1")
        self.assertEqual(visited[-1], "1")

    def test_fixed_display_is_shared_and_preserved_in_state(self):
        gallery = self.gallery
        controls = ReconstructionLevelControls(gallery.display, lambda: None)
        self.addCleanup(controls.deleteLater)
        controls.colormap.setCurrentText("magma")
        self.assertEqual(gallery.level_controls.colormap.currentText(), "magma")
        controls.sliders["gamma"].setValue(700)
        self.assertEqual(gallery.level_controls.sliders["gamma"].value(), 700)
        gallery.set_candidates([candidate("a"), candidate("b")])
        for identifier in ("a", "b"):
            gallery.select_candidate(identifier)
        gallery.set_payload("a", payload([3], [10]))
        gallery.set_payload("b", payload([3], [4]))
        controls.sliders["low"].setValue(250)
        self.assertEqual(gallery.display.percentiles, (25.0, 99.0))
        self.assertEqual(gallery.level_controls.sliders["low"].value(), 250)
        controls.raw_toggle.click()
        controls.sliders["low"].setValue(250)
        controls.sliders["high"].setValue(750)
        self.assertEqual(gallery.display.limits, (5.5, 8.5))
        self.assertTrue(gallery.level_controls.raw_toggle.isChecked())
        gallery.set_payload("b", payload([3], [50]))
        for canvas in gallery.canvases.values():
            self.assertEqual(tuple(canvas.image_item.getLevels()), (5.5, 8.5))
            self.assertEqual(canvas._gamma, gallery.display.gamma)
        np.testing.assert_array_equal(gallery.canvases["a"].image_item.lut,
                                      gallery.canvases["b"].image_item.lut)
        saved = ReconstructionLevels()
        saved.restore(gallery.display.snapshot())
        self.assertEqual(saved.snapshot(), gallery.display.snapshot())
        saved.restore({"limits": [-2, 7], "colormap": "magma"})
        self.assertTrue(saved.raw)
        self.assertEqual(saved.limits, (-2.0, 7.0))
        self.assertEqual(saved.gamma, 1.0)
        controls.reset_button.click()
        self.assertEqual(gallery.display.percentiles, (1.0, 99.0))
        self.assertEqual(gallery.display.gamma, 1.0)

    def test_pan_zoom_and_fit_share_image_bounds_after_grid_and_row_changes(self):
        gallery = self.gallery
        gallery.resize(960, 650)
        gallery.show()
        gallery.set_candidates([candidate(name) for name in ("a", "b", "c")])
        for name in ("a", "b"):
            gallery.select_candidate(name)
        gallery.set_payloads({name: payload([10, 11], [1, 2]) for name in ("a", "b")})
        self.app.processEvents()
        second = gallery.canvases["b"]
        zoom = QtCore.QRectF(.5, 1, 2, 2.5)
        second.view_box.setRange(zoom, padding=0)
        self.assertEqual(gallery.canvases["a"].view_box.targetRect(), zoom)
        gallery.select_candidate("c")
        gallery.set_payload("c", payload([11], [3]))
        gallery.set_detector_row(11)
        self.app.processEvents()
        for canvas in gallery.canvases.values():
            self.assertEqual(canvas.view_box.targetRect(), zoom)
        second.fit_button.click()
        full = second.view_box.targetRect()
        self.assertGreater(full.width(), zoom.width())
        for canvas in gallery.canvases.values():
            self.assertEqual(canvas.view_box.targetRect(), full)
