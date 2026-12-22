"""Slurm partition discovery and cluster resource selectors for the workspace."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

from qtpy import QtCore, QtWidgets

_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_GPU_GRES = re.compile(r"(?:^|,)\s*gpu(?::([A-Za-z0-9_.-]+))?:(\d+)(?=$|[,(\s])")


# Slurm GRES names do not usually include memory. Use nominal decimal GB
# converted to bytes, taking the smaller variant for ambiguous model names.
# https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components
_GPU_GB = {
    "l4": 24, "l40s": 48, "a100": 40, "h100": 80, "h200": 141,
    "b200": 180, "b300": 270, "rtx_pro_6000": 96,
}


def gpu_memory_bytes(model):
    """Nominal capacity for known models or explicit sizes such as 3g.135gb."""
    model = model.lower()
    size = re.search(r"(?:^|[._-])([1-9][0-9]{0,3})gb$", model)
    gb = int(size[1]) if size else _GPU_GB.get(model)
    return gb * 10**9 if gb else None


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

    def planning_vram(self, partition, selected_types, count):
        """Budget one device, even if the job requests several GPUs."""
        models = self.eligible_gpu_types(partition, selected_types, count)
        sizes = [gpu_memory_bytes(model) for model in models]
        return min(sizes) if sizes and all(sizes) else None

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


class PartitionCombo(QtWidgets.QComboBox):
    """Keep typed partitions and the blank scheduler default across refreshes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.setAccessibleName("Slurm partition")

    def set_inventory(self, inventory):
        partition = self.currentText()
        with QtCore.QSignalBlocker(self), QtCore.QSignalBlocker(self.lineEdit()):
            self.clear()
            self.addItems(inventory.partitions)
            self.select_partition(partition)
        note = "Select or enter a Slurm partition. Leave blank for the scheduler default."
        if inventory.error:
            note += f" {inventory.error}"
        self.setToolTip(note)

    def select_partition(self, partition):
        name = partition or ""
        self.setCurrentIndex(self.findText(name))
        self.setEditText(name)


class ClusterResourceControls(QtCore.QObject):
    """Editable partition and persistent multi-select GPU controls for a form."""

    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._inventory = ClusterResources()
        self._selected = set()
        self.partition = PartitionCombo(parent)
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
        self._inventory = inventory
        self.partition.set_inventory(inventory)
        self._rebuild_menu()

    def set_selection(self, partition, gpu_types=()):
        self._selected = set(gpu_types)
        with QtCore.QSignalBlocker(self.partition):
            self.partition.select_partition(partition)
        self._rebuild_menu()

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
            capacity = gpu_memory_bytes(name)
            if capacity:
                title += f" · {capacity / 10**9:g} GB"
                tip += ". Estimated memory per GPU."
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
        self.gpu_menu.setToolTip(note + " Keep all eligible models available while the job waits in Slurm.")


@dataclass(frozen=True)
class GPUCount:
    total: int
    free: int | None
    max_on_node: int | None


def _gpu_counts(field):
    counts = {}
    for name, quantity in _GPU_GRES.findall(field):
        counts[name] = counts.get(name, 0) + int(quantity)
    return counts


def parse_gpu_availability(output):
    """Count unallocated devices on unflagged idle/mixed nodes per partition."""
    counts = {}
    seen = set()
    for line in output.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) != 5:
            continue
        partitions, node, configured, allocated, state = fields
        devices = _gpu_counts(configured)
        used = _gpu_counts(allocated)
        for partition in partitions.split(","):
            partition = partition.strip().removesuffix("*")
            if not partition or not node or (partition, node) in seen:
                continue
            seen.add((partition, node))
            for model, total in devices.items():
                if not total:
                    continue
                # Never infer free devices from an absent or ambiguous usage count.
                taken = used.get(model)
                if taken is None and len(devices) == 1:
                    taken = used.get("")
                key = partition, model or "Untyped"
                previous = counts.get(key, GPUCount(0, 0, 0))
                if state.lower() not in {"idle", "mixed"}:
                    taken = total
                if previous.free is None or taken is None or taken > total:
                    counts[key] = GPUCount(previous.total + total, None, None)
                else:
                    free = total - taken
                    counts[key] = GPUCount(previous.total + total, previous.free + free,
                                           max(previous.max_on_node, free))
    return counts


def query_gpu_availability(timeout=8):
    """Read a single scheduler snapshot without changing the submission options."""
    try:
        result = subprocess.run(
            ["sinfo", "-N", "-h", "-O",
             "PartitionName:64|,NodeList:64|,Gres:256|,GresUsed:256|,StateLong:64"],
            check=True, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Slurm GPU availability query timed out.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError((exc.stderr or "").strip() or "Slurm GPU query failed.") from exc
    except FileNotFoundError as exc:
        raise RuntimeError("GPU availability requires Slurm sinfo.") from exc
    return parse_gpu_availability(result.stdout)


class GPUAvailabilityDialog(QtWidgets.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("GPU availability")
        layout = QtWidgets.QVBoxLayout(self)
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QtWidgets.QTableWidget()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(145)
        layout.addWidget(self.table)
        note = QtWidgets.QLabel(
            "Free counts include only unallocated GPUs on unflagged idle or mixed nodes. "
            "Partitions can share nodes. CPU, RAM and queue limits may still delay a job. "
            "Hover over a count to see the most free on one node."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(self.close)
        self.refresh = buttons.addButton("Refresh", QtWidgets.QDialogButtonBox.ActionRole)
        layout.addWidget(buttons)
        self.resize(640, 520)

    def show_counts(self, counts, error):
        self.refresh.setEnabled(True)
        self.table.clear()
        self.table.setVisible(bool(counts))
        if not counts:
            self.status.setText(str(error or "Slurm reported no GPU nodes."))
            return
        stamp = QtCore.QDateTime.currentDateTime().toString("hh:mm:ss t")
        self.status.setText(f"Free / total GPUs by partition · {stamp}")
        partitions = sorted({partition for partition, _ in counts})
        models = sorted({model for _, model in counts}, key=str.casefold)
        self.table.setColumnCount(len(partitions) + 1)
        self.table.setHorizontalHeaderLabels(["GPU type", *partitions])
        self.table.setRowCount(len(models))
        for row, model in enumerate(models):
            title = f"{model} (MIG)" if re.fullmatch(r"\d+g\.\d+gb", model) else model
            self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(title))
            for col, partition in enumerate(partitions, 1):
                count = counts.get((partition, model))
                item = QtWidgets.QTableWidgetItem("—")
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                if count is not None:
                    free = "?" if count.free is None else str(count.free)
                    item.setText(f"{free} / {count.total}")
                    item.setToolTip("Slurm did not report usage for every node."
                                    if count.free is None else
                                    f"Most free on one node: {count.max_on_node}")
                    if count.free:
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                self.table.setItem(row, col, item)
