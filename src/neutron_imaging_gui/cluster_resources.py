"""Slurm partition discovery and cluster resource selectors for the workspace."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

from qtpy import QtCore, QtWidgets

_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_GPU_GRES = re.compile(r"(?:^|,)\s*gpu(?::([A-Za-z0-9_.-]+))?:(\d+)(?=$|[,(\s])")


@dataclass(frozen=True)
class _Node:
    partition: str
    gpus: tuple[tuple[str | None, int], ...]


@dataclass(frozen=True)
class ClusterResources:
    """Configured resources, independent of current node load or job limits."""

    nodes: tuple[_Node, ...] = ()
    default_partition: str | None = None
    error: str | None = None

    @property
    def partitions(self):
        return tuple(sorted({node.partition for node in self.nodes}, key=str.casefold))

    def _nodes_for(self, partition):
        partition = partition or self.default_partition
        return [node for node in self.nodes if node.partition == partition]

    def gpu_counts(self, partition):
        """Maximum GPUs of each advertised type configured on a single node."""
        counts = {}
        for node in self._nodes_for(partition):
            for name, count in node.gpus:
                if name is not None:
                    counts[name] = max(counts.get(name, 0), count)
        return counts

    def gpu_types(self, partition):
        return tuple(sorted(self.gpu_counts(partition), key=str.casefold))

    def eligible_gpu_types(self, partition, selected_types, count):
        """Return allowed types that can provide the full GPU count on one node."""
        requested = set(selected_types)
        if count <= 0:
            return ()
        if any(not isinstance(name, str) or not _NAME.fullmatch(name) for name in requested):
            raise ValueError("Invalid Slurm GPU type.")
        if not self._nodes_for(partition):
            return tuple(sorted(requested, key=str.casefold))
        counts = self.gpu_counts(partition)
        if missing := requested - counts.keys():
            raise ValueError(f"GPU types missing from this partition: {', '.join(sorted(missing))}.")
        candidates = requested or counts.keys()
        eligible = tuple(sorted((name for name in candidates if counts[name] >= count), key=str.casefold))
        if candidates and not eligible:
            raise ValueError(f"No node in this partition lists {count} GPUs of an allowed type.")
        return eligible


def parse_sinfo_output(output):
    """Parse the pipe-delimited node and partition listing from ``sinfo``."""
    nodes = []
    default_partition = None
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) != 2:
            continue
        partitions, gres = fields
        counts = {}
        for name, quantity in _GPU_GRES.findall(gres):
            if (count := int(quantity)) > 0:
                counts[name or None] = counts.get(name or None, 0) + count
        for value in partitions.split(","):
            value = value.strip()
            name = value.removesuffix("*")
            if not _NAME.fullmatch(name):
                continue
            if value.endswith("*"):
                default_partition = name
            nodes.append(_Node(name, tuple(counts.items())))
    error = None if nodes else "No partitions reported."
    return ClusterResources(tuple(nodes), default_partition, error)


def discover_cluster_resources(*, timeout=6):
    """Read Slurm inventory. Call from a worker or deferred resource probe."""
    try:
        result = subprocess.run(
            ["sinfo", "-N", "-h", "-o", "%P|%G"],
            check=True, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ClusterResources(error="Slurm resource discovery timed out.")
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()
        return ClusterResources(error=detail or "Slurm resource discovery failed.")
    except FileNotFoundError:
        return ClusterResources(error="Slurm resource discovery requires sinfo.")
    except OSError as exc:
        return ClusterResources(error=f"Slurm resource discovery failed: {exc}")
    return parse_sinfo_output(result.stdout)


class ClusterResourceControls(QtCore.QObject):
    """Editable partition and persistent multi-select GPU controls for a form."""

    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._inventory = ClusterResources()
        self._selected = set()
        self.partition = QtWidgets.QComboBox(parent)
        self.partition.setEditable(True)
        self.partition.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.partition.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.partition.setAccessibleName("Slurm partition")
        self.gpu_menu = QtWidgets.QToolButton(parent)
        self.gpu_menu.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.gpu_menu.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.gpu_menu.setAccessibleName("Allowed GPU types")
        self._menu = QtWidgets.QMenu(self.gpu_menu)
        self.gpu_menu.setMenu(self._menu)
        self.partition.currentTextChanged.connect(self._partition_changed)
        self._rebuild_menu()

    def partition_name(self):
        return self.partition.currentText().strip() or None

    def gpu_types(self):
        return tuple(sorted(self._selected, key=str.casefold))

    def set_inventory(self, inventory):
        partition = self.partition_name()
        self._inventory = inventory
        with QtCore.QSignalBlocker(self.partition):
            self.partition.clear()
            self.partition.addItems(inventory.partitions)
            self._set_partition(partition)
        note = "Select or enter a Slurm partition. Leave blank for the scheduler default."
        if inventory.error:
            note += f" {inventory.error}"
        self.partition.setToolTip(note)
        self._rebuild_menu()

    def set_selection(self, partition, gpu_types=()):
        self._selected = set(gpu_types)
        with QtCore.QSignalBlocker(self.partition):
            self._set_partition(partition)
        self._rebuild_menu()

    def _set_partition(self, partition):
        name = partition or ""
        self.partition.setCurrentIndex(self.partition.findText(name))
        self.partition.setEditText(name)

    def _partition_changed(self, _):
        self._rebuild_menu()
        self.changed.emit()

    def _check_box(self, text, key, checked, tip=""):
        action = QtWidgets.QWidgetAction(self._menu)
        check = QtWidgets.QCheckBox(text, self._menu)
        check.setChecked(checked)
        check.setToolTip(tip)
        action.setDefaultWidget(check)
        self._menu.addAction(action)
        check.toggled.connect(lambda enabled: self._toggle(key, enabled))
        return check

    def _rebuild_menu(self):
        self._menu.clear()
        self._any = self._check_box("Any GPU type", None, not self._selected)
        counts = self._inventory.gpu_counts(self.partition_name())
        self._checks = {}
        for name in sorted(counts.keys() | self._selected, key=str.casefold):
            title = name if name in counts else f"{name} (not listed)"
            tip = f"Up to {counts[name]} configured per node" if name in counts else "Saved type."
            self._checks[name] = self._check_box(title, name, name in self._selected, tip)
        if not counts:
            unavailable = self._menu.addAction("No GPU types listed for this partition")
            unavailable.setEnabled(False)
        self._describe_selection()

    def _toggle(self, key, enabled):
        previous = self._selected.copy()
        if key is None and enabled:
            self._selected.clear()
            for control in self._checks.values():
                with QtCore.QSignalBlocker(control):
                    control.setChecked(False)
        elif key is not None:
            if enabled:
                self._selected.add(key)
            else:
                self._selected.discard(key)
        with QtCore.QSignalBlocker(self._any):
            self._any.setChecked(not self._selected)
        self._describe_selection()
        if self._selected != previous:
            self.changed.emit()

    def _describe_selection(self):
        selected = self.gpu_types()
        if len(selected) > 1:
            text = f"{len(selected)} GPU types"
        else:
            text = selected[0] if selected else "Any GPU type"
        self.gpu_menu.setText(text)
        note = f"Allowed GPU types: {', '.join(selected)}." if selected else "Allow any listed GPU type."
        self.gpu_menu.setToolTip(note + " When several qualify, compare estimated Slurm start times.")
