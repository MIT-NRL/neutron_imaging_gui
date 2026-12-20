"""Slurm inventory and the partition/GPU selector do not submit jobs."""

import os
import subprocess
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtWidgets

from neutron_imaging_gui.cluster_resources import (
    ClusterResourceControls,
    ClusterResources,
    discover_cluster_resources,
    parse_sinfo_output,
)


INVENTORY = """\
normal*|(null)
gpu,preempt|gpu:l40s:4(S:0-1),mps:100
gpu|gpu:h200:8(IDX:0,1,2,3,4,5,6,7)
gpu|gpu:l40s:8
other|gpu:rtx_pro_6000:2
ignored
"""


class ClusterInventoryTests(unittest.TestCase):
    def test_collections_and_counts_follow_partitions(self):
        inventory = parse_sinfo_output(INVENTORY)
        self.assertEqual(inventory.partitions, ("gpu", "normal", "other", "preempt"))
        self.assertEqual(inventory.default_partition, "normal")
        self.assertEqual(inventory.gpu_counts(None), {})
        self.assertEqual(inventory.gpu_counts("gpu"), {"l40s": 8, "h200": 8})
        self.assertEqual(inventory.gpu_types("preempt"), ("l40s",))
        self.assertEqual(inventory.gpu_types("other"), ("rtx_pro_6000",))

    def test_allowed_types_require_enough_gpus_on_one_node(self):
        inventory = parse_sinfo_output(INVENTORY)
        self.assertEqual(inventory.eligible_gpu_types("gpu", [], 1), ("h200", "l40s"))
        self.assertEqual(inventory.eligible_gpu_types("gpu", ["h200"], 0), ())
        self.assertEqual(inventory.eligible_gpu_types("gpu", ["h200"], 2), ("h200",))
        inventory = parse_sinfo_output(INVENTORY + "gpu|gpu:b200:4,gpu:h200:4\n")
        self.assertEqual(inventory.eligible_gpu_types("gpu", ["b200", "h200"], 5), ("h200",))
        self.assertEqual(inventory.eligible_gpu_types("gpu", [], 5), ("h200", "l40s"))
        with self.assertRaisesRegex(ValueError, "No node"):
            inventory.eligible_gpu_types("gpu", ["h200"], 9)
        with self.assertRaisesRegex(ValueError, "missing"):
            inventory.eligible_gpu_types("preempt", ["h200"], 1)

    def test_planner_uses_smallest_eligible_device_without_pooling(self):
        inventory = parse_sinfo_output(
            "gpu|gpu:l40s:4\ngpu|gpu:h200:8\nother|gpu:mystery:2\n"
            "other|gpu:h100:4\nshared|gpu:3g.135gb:8"
        )
        self.assertEqual(inventory.planning_vram("gpu", [], 2), 48_000_000_000)
        self.assertEqual(inventory.planning_vram("gpu", ["l40s", "h200"], 5), 141_000_000_000)
        self.assertEqual(inventory.planning_vram("gpu", ["h200"], 2), 141_000_000_000)
        self.assertEqual(inventory.planning_vram("shared", [], 1), 135_000_000_000)
        self.assertEqual(inventory.planning_vram("custom", ["b300"], 1), 270_000_000_000)
        self.assertIsNone(inventory.planning_vram("other", [], 1))
        self.assertIsNone(inventory.planning_vram("gpu", [], 0))
        self.assertIsNone(ClusterResources().planning_vram(None, [], 1))

    def test_unavailable_scheduler_allows_manual_partition_and_typed_request(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("sinfo", 0.2)):
            with patch("neutron_imaging_gui.cluster_resources.subprocess.run", side_effect=error):
                inventory = discover_cluster_resources(timeout=0.2)
            self.assertTrue(inventory.error)
            self.assertEqual(inventory.partitions, ())
            self.assertEqual(inventory.eligible_gpu_types("custom", ["a100", "h200"], 1), ("a100", "h200"))

    def test_discovery_uses_read_only_sinfo_with_timeout(self):
        result = subprocess.CompletedProcess([], 0, stdout=INVENTORY)
        with patch("neutron_imaging_gui.cluster_resources.subprocess.run", return_value=result) as run:
            self.assertEqual(discover_cluster_resources(timeout=2).gpu_types("gpu"), ("h200", "l40s"))
        run.assert_called_once_with(
            ["sinfo", "-N", "-h", "-o", "%P|%G"],
            check=True, capture_output=True, text=True, timeout=2,
        )


class ClusterResourceControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_checkboxes_allow_multiple_or_any(self):
        controls = ClusterResourceControls()
        changes = []
        controls.changed.connect(lambda: changes.append(controls.gpu_types()))
        controls.set_selection("gpu")
        controls.set_inventory(parse_sinfo_output(INVENTORY))
        self.assertEqual([controls.partition.itemText(i) for i in range(controls.partition.count())],
                         ["gpu", "normal", "other", "preempt"])
        self.assertTrue(controls._any.isChecked())
        controls._checks["h200"].click()
        controls._checks["l40s"].click()
        self.assertFalse(controls._any.isChecked())
        self.assertEqual(controls.gpu_menu.text(), "2 GPU types")
        controls._any.click()
        self.assertEqual(changes, [("h200",), ("h200", "l40s"), ()])
        self.assertEqual(controls.gpu_menu.text(), "Any GPU type")
        self.assertFalse(controls._checks["h200"].isChecked())
        self.assertFalse(controls._checks["l40s"].isChecked())

    def test_inventory_refresh_preserves_manual_and_unlisted_saved_selection(self):
        controls = ClusterResourceControls()
        controls.set_selection("custom", ["a100"])
        controls.set_inventory(ClusterResources(error="Controller unavailable."))
        self.assertEqual(controls.partition_name(), "custom")
        self.assertEqual(controls.gpu_types(), ("a100",))
        self.assertIn("Controller unavailable", controls.partition.toolTip())
        controls.set_inventory(parse_sinfo_output(INVENTORY))
        controls.partition.setEditText("gpu")
        self.assertEqual(controls.partition_name(), "gpu")
        self.assertEqual(controls.gpu_types(), ("a100",))
        self.assertIn("not listed", controls._checks["a100"].text())
        self.assertFalse(controls._checks["h200"].isChecked())


class GPUAvailabilityTests(unittest.TestCase):
    def test_free_counts_are_per_model_partition_and_node(self):
        from neutron_imaging_gui.cluster_resources import parse_gpu_availability, GPUCount

        counts = parse_gpu_availability("""
            normal* | n1 | gpu:l40s:4(S:0-1) | gpu:l40s:2(IDX:0,3) | mixed
            normal  | n1 | gpu:l40s:4(S:0-1) | gpu:l40s:2(IDX:0,3) | mixed
            preempt | n1 | gpu:l40s:4(S:0-1) | gpu:l40s:2(IDX:0,3) | mixed
            normal  | n2 | gpu:l40s:4 | gpu:l40s:0(IDX:N/A) | idle
            normal  | n3 | gpu:l40s:4 | gpu:l40s:0 | drained
            normal  | n4 | gpu:h200:8 | gpu:h200:0 | mixed-
            normal  | n5 | gpu:h200:8 | gpu:h200:0 | reserved
            normal  | n6 | gpu:h200:8 | gpu:h200:0 | idle*
            preempt | n7 | gpu:b300:4(S:0),gpu:3g.135gb:8(S:1) | gpu:b300:2(IDX:1,3),gpu:3g.135gb:6(IDX:4-8,11) | mixed
            normal  | n8 | gpu:h100:4 | (null) | mixed
            normal  | n9 | (null) | (null) | idle
        """)
        self.assertEqual(counts, {
            ("normal", "l40s"): GPUCount(12, 6, 4),
            ("preempt", "l40s"): GPUCount(4, 2, 2),
            ("normal", "h200"): GPUCount(24, 0, 0),
            ("normal", "h100"): GPUCount(4, None, None),
            ("preempt", "b300"): GPUCount(4, 2, 2),
            ("preempt", "3g.135gb"): GPUCount(8, 2, 2),
        })

    def test_availability_uses_one_read_only_query_and_reports_timeouts(self):
        from neutron_imaging_gui.cluster_resources import query_gpu_availability

        with patch("neutron_imaging_gui.cluster_resources.subprocess.run",
                   side_effect=subprocess.TimeoutExpired("sinfo", 1)) as run:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                query_gpu_availability(timeout=1)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][0], "sinfo")
            self.assertIn("GresUsed", run.call_args.args[0][-1])
