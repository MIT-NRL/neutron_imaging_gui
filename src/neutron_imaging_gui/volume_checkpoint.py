"""Lossless box crops of committed reconstruction volumes."""

import hashlib
from numbers import Integral
from shutil import rmtree

import numpy as np

from neutron_imaging_tools.workflow import canonical_json, volume_checkpoint_spec, volume_read_array
from neutron_imaging_tools.workflow_runner import _cancel, _run_lock


CROP_STAGE_PREFIX = "volume-crop-"
POSTPROCESS_STAGE_PREFIX = "volume-postprocessed-"
WORKING_PREFIX = POSTPROCESS_STAGE_PREFIX + "working-"
SAVED_PREFIX = POSTPROCESS_STAGE_PREFIX + "saved-"


def is_volume_stage(name):
    return name.startswith(("reconstruction-", CROP_STAGE_PREFIX, POSTPROCESS_STAGE_PREFIX))


def delete_volume_checkpoint(handle, name):
    """Delete one committed result, protecting volumes needed by derivatives."""
    if not is_volume_stage(name):
        raise ValueError("Choose a saved volume checkpoint.")
    with _run_lock(handle.run_dir):
        path = handle.store.stage_path(name)
        parked = handle.store.root / f".deleting-{name}"
        if handle.store.root.is_symlink() or path.is_symlink() or parked.is_symlink():
            raise ValueError("Choose a volume stored directly in this checkpoint directory.")
        target = handle.store.manifest(name)
        if "volume" not in target["arrays"]:
            raise ValueError("Choose a saved volume checkpoint.")
        if path.is_dir():
            expected = set(target["arrays"]) | {"complete.json", "zarr.json"}
            if any(entry.name not in expected or entry.is_symlink() for entry in path.iterdir()):
                raise ValueError("This checkpoint directory contains unrelated files or links.")
        elif handle.store.directory_path(name).exists():
            raise ValueError("This checkpoint still has a directory copy from migration.")
        dependents = [entry["name"] for entry in handle.store.list_stages()
                      if entry.get("parent") == target["identity"]]
        if dependents:
            raise ValueError("Remove dependent volume checkpoints first.")
        if parked.exists():
            raise ValueError("A previous deletion is still present in this checkpoint directory.")
        if path.is_file() and handle.reconstruction_stage == name:
            # Windows cannot rename a ZIP while the active reader owns it.
            handle.volume.store.close()
        path.rename(parked)
        if parked.is_dir():
            rmtree(parked)
        else:
            parked.unlink()


def crop_bounds(bounds, shape):
    """Validate three half-open pairs in the source volume's Z,Y,X coordinates."""
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 3 or len(shape) != 3:
        raise ValueError("A volume crop needs a start and stop for Z, Y and X.")
    result = []
    for axis, pair, length in zip("ZYX", bounds, shape):
        if (
            not isinstance(pair, (list, tuple)) or len(pair) != 2
            or any(not isinstance(value, Integral) or isinstance(value, bool) for value in pair)
            or not 0 <= pair[0] < pair[1] <= length
        ):
            raise ValueError(f"Crop {axis} bounds must be integers with 0 ≤ start < stop ≤ {length}.")
        result.append([int(pair[0]), int(pair[1])])
    return result


def crop_metadata(handle, bounds):
    """Preserve the native coordinate grid for both cropped and filtered outputs."""
    source_stage = handle.reconstruction_stage
    spacing = handle.volume_spacing_mm
    index_origin = handle.volume_index_origin
    world_origin = handle.volume_world_origin_mm
    if world_origin is None:
        world_origin = [index * pitch for index, pitch in zip(index_origin, spacing)]
    starts = [start for start, _ in bounds]
    return {
        **handle.volume_metadata,
        "volume_crop": {"source_stage": source_stage, "bounds": bounds},
        "voxel_spacing_mm": list(spacing),
        "index_origin": [index + start for index, start in zip(index_origin, starts)],
        "world_origin_mm": [
            position + start * pitch for position, start, pitch in zip(world_origin, starts, spacing)
        ],
    }


def save_volume_crop(handle, bounds, *, progress=None, cancel_event=None, output=None):
    """Write a cropped volume from the selected reconstruction in bounded shards."""
    if handle.volume is None:
        raise ValueError("Open a reconstructed volume before cropping.")
    source_stage = handle.reconstruction_stage
    store = handle.store
    with _run_lock(handle.run_dir):
        _cancel(cancel_event)
        volume = handle.volume if output else volume_read_array(store.open_stage(source_stage)["volume"])
        bounds = crop_bounds(bounds, volume.shape)
        shape = tuple(stop - start for start, stop in bounds)
        if shape == volume.shape:
            raise ValueError("Choose a box smaller than the source volume.")
        metadata = crop_metadata(handle, bounds)
        if output:
            store, name, source_stage = output.prepare(metadata, {"crop": bounds})
        else:
            manifest = store.manifest(source_stage)
            identity = canonical_json({"source": manifest["identity"], "bounds": bounds})
            name = CROP_STAGE_PREFIX + hashlib.sha256(identity.encode()).hexdigest()[:16]
            if store.stage_path(name).exists():
                store.open_stage(name, expected_metadata=metadata, parent=source_stage, verify_data=True)
                if progress is not None:
                    progress(1, "Reopened saved volume crop")
                return name

        nz, ny, nx = shape
        spec = volume_checkpoint_spec(shape, volume.dtype)
        depth, rows, columns = spec["shards"] or spec["chunks"]
        writer = store.create_stage(
            name, {"volume": spec},
            metadata, parent=source_stage, cancel_event=cancel_event, archive=True,
        )
        (z0, _), (y0, _), (x0, _) = bounds
        try:
            for z in range(0, nz, depth):
                end_z = min(nz, z + depth)
                for y in range(0, ny, rows):
                    end_y = min(ny, y + rows)
                    for x in range(0, nx, columns):
                        _cancel(cancel_event)
                        end_x = min(nx, x + columns)
                        block = np.asarray(volume[z0 + z:z0 + end_z, y0 + y:y0 + end_y, x0 + x:x0 + end_x])
                        writer.write_block("volume", (slice(z, end_z), slice(y, end_y), slice(x, end_x)), block)
                if progress is not None:
                    progress(0.95 * end_z / nz, f"Saving cropped slices {end_z}/{nz}")
            if progress is not None:
                progress(0.97, "Verifying cropped volume checkpoint…")
            writer.finalize()
        except BaseException:
            writer.abort()
            raise
    return name
