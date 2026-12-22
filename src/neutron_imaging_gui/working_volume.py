"""Publish a single, replaceable working archive alongside immutable reconstructions."""

from copy import copy, deepcopy
import hashlib
import os
from tempfile import TemporaryDirectory

from neutron_imaging_tools.workflow import StageStore, volume_read_array
from neutron_imaging_tools.workflow_runner import _cancel, _run_lock

from .volume_checkpoint import SAVED_PREFIX, WORKING_PREFIX
from .volume_postprocessing import save_volume_steps


def workflow(handle):
    if handle.reconstruction_stage.startswith((WORKING_PREFIX, SAVED_PREFIX)):
        return handle.volume_metadata["volume_workflow"]
    return {"source_stage": handle.reconstruction_stage, "history": []}


def working_name(source):
    return WORKING_PREFIX + hashlib.sha256(source.encode()).hexdigest()[:16]


def current_identity(handle):
    name = working_name(workflow(handle)["source_stage"])
    if handle.store.stage_path(name).exists():
        return handle.store.manifest(name)["identity"]
    return None


def replay_groups(history, cpus, memory_gb):
    """Restore the numerical settings but use today's resource limits."""
    groups = []
    for entry in history:
        steps = deepcopy(entry["steps"])
        for key in ("filter", "rings"):
            if key in steps:
                steps[key].update(cpus=cpus, memory_gb=memory_gb)
        if "bm4d" in entry:
            steps["filter"]["replay_core"] = entry["bm4d"]["core_zyx"]
        groups.append(steps)
    return groups


def save_as(handle, title):
    """Pin the current ZIP inode. Future replacements leave this version intact."""
    title = title.strip()
    if not title or len(title) > 80 or not all(c.isalnum() or c in " _-" for c in title):
        raise ValueError("Use 1–80 letters, numbers, spaces, underscores or hyphens.")
    name = SAVED_PREFIX + title
    store = handle.store
    with _run_lock(handle.run_dir):
        stage = handle.reconstruction_stage
        if not stage.startswith(WORKING_PREFIX) or store.manifest(stage)["identity"] != handle.volume_identity:
            raise ValueError("Reopen the current postprocessed volume before saving a copy.")
        if store.stage_path(name).exists():
            raise ValueError("A volume with this name already exists.")
        if store.archive_path(stage).is_symlink():
            raise ValueError("Cannot save a linked working archive.")
        os.link(store.archive_path(stage), store.archive_path(name))
    return name


class _Output:
    """The archive parent is always the retained input, never the previous working file."""

    def __init__(self, store, source, parent, history):
        self.store = store
        self.source = source
        self.parent = parent
        self.history = history

    def prepare(self, metadata, steps):
        if set(steps) == {"crop"}:
            operation = {"version": 1, "method": "crop", "parameters": {}}
        else:
            operation = metadata["volume_postprocessing"]
        operation["source_stage"] = self.source
        metadata["volume_postprocessing"] = operation
        entry = {"steps": steps}
        if "bm4d" in operation:
            entry["bm4d"] = operation["bm4d"]
        self.history.append(entry)
        metadata["volume_workflow"] = {"source_stage": self.source, "history": self.history}
        if "crop" in steps:
            metadata["volume_crop"]["source_stage"] = self.source
            # Store a cumulative box relative to the retained input. Each individual
            # box in history is relative to the input of its own operation.
            box = None
            for item in self.history:
                bounds = item["steps"].get("crop")
                if bounds:
                    box = bounds if box is None else [
                        [start + lo, start + hi] for (start, _), (lo, hi) in zip(box, bounds)
                    ]
            metadata["volume_crop"]["bounds"] = box
        return self.store, f"step-{len(self.history)}", self.parent


def _render(handle, groups, output, progress, cancel_event):
    """Replay only the required prefix, releasing each temporary input after use."""
    current = copy(handle)
    previous = None
    try:
        for index, steps in enumerate(groups):
            _cancel(cancel_event)

            def report(fraction, message):
                progress((index + fraction) / len(groups), message)

            name = save_volume_steps(current, steps, progress=report, cancel_event=cancel_event, output=output)
            if previous:
                current.volume.store.close()
                output.store.archive_path(previous).unlink()
                previous = None
            if index + 1 == len(groups):
                return name
            group = output.store.open_stage(name, parent=output.parent)
            current.volume = volume_read_array(group["volume"])
            previous = name
            current.volume_metadata = dict(group.attrs["metadata"])
            current.volume_index_origin = tuple(current.volume_metadata["index_origin"])
            current.volume_world_origin_mm = current.volume_metadata.get("world_origin_mm")
    finally:
        if previous:
            current.volume.store.close()


def process_working(handle, groups, progress, cancel_event, *, expected):
    """The caller holds the run lock. Cancellation is honored up to publication."""
    store = handle.store
    plan = workflow(handle)
    source = plan["source_stage"]
    parent = store.manifest(source)["identity"]
    name = working_name(source)
    target = store.archive_path(name)
    if target.is_symlink() or store.directory_path(name).exists():
        raise ValueError("The postprocessed volume path is occupied by another file or directory.")
    if handle.reconstruction_stage.startswith(WORKING_PREFIX) and handle.volume_identity != expected:
        raise ValueError("The selected postprocessed volume is outdated. Reopen it before processing.")
    if current_identity(handle) != expected:
        raise ValueError("The postprocessed volume changed. Reopen it before processing.")
    if expected is not None:
        existing = store.manifest(name)
        if (existing["parent"] != parent or
                existing["metadata"].get("volume_workflow", {}).get("source_stage") != source):
            raise ValueError("This archive is not the postprocessed volume for the selected reconstruction.")
        if any(record["parent"] == expected for record in store.list_stages()):
            raise ValueError("Another saved volume depends on this working archive.")
    with TemporaryDirectory(dir=store.root, prefix=".postprocess-") as directory:
        output = _Output(StageStore(directory), source, parent, deepcopy(plan["history"]))
        result = _render(handle, groups, output, progress, cancel_event)
        # StageWriter hashes data read back from the archive before finalizing.
        # Check the closed archive and its parent before the atomic rename.
        output.store.open_stage(result, parent=parent).store.close()
        _cancel(cancel_event)
        os.replace(output.store.archive_path(result), target)
    return name
