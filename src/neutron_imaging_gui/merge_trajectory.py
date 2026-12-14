"""Read the same prepared detector pixel from each exposure in a merge."""

from concurrent.futures import CancelledError
from operator import index
from pathlib import Path

import numpy as np


def merge_trajectory(files, merged, *, pixel_yx=None, read_frame, cancel_event=None, progress=None):
    """Compare raw binned counts against their reference or repeat merge.

    ``read_frame(path, row)`` supplies one prepared detector row and may serve
    that row from an existing frame cache. A missing source exposure leaves a
    gap without preventing inspection of an offline merged checkpoint.
    """
    merged = np.asarray(merged)
    if merged.ndim != 2 or min(merged.shape) < 1:
        raise ValueError("A nonempty 2D merged detector field is required.")
    height, width = merged.shape
    try:
        row, column = (height // 2, width // 2) if pixel_yx is None else map(index, pixel_yx)
    except (TypeError, ValueError) as exc:
        raise ValueError("Choose one prepared detector pixel as integer row and column.") from exc
    if not 0 <= row < height or not 0 <= column < width:
        raise ValueError("The selected pixel falls outside the prepared detector.")

    paths = [Path(path) for path in files]
    counts = []
    missing_count = 0
    nonfinite_count = 0
    for frame, path in enumerate(paths, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Merge trajectory canceled.")
        try:
            samples = np.asarray(read_frame(path, row))
        except FileNotFoundError:
            missing_count += 1
            counts.append(None)
        else:
            if samples.shape != (width,):
                raise ValueError(f"Prepared row from {path.name} has a different detector width.")
            value = float(samples[column])
            valid = np.isfinite(value)
            nonfinite_count += int(not valid)
            counts.append(value if valid else None)
        if progress is not None:
            progress(frame / len(paths), f"Reading merge exposure {frame} of {len(paths)}")

    merged_count = float(merged[row, column])
    return {
        "frame_index": list(range(1, len(paths) + 1)),
        "counts": counts,
        "merged_count": merged_count if np.isfinite(merged_count) else None,
        "pixel_yx": [row, column],
        "files": [str(path) for path in paths],
        "available": any(value is not None for value in counts),
        "missing_count": missing_count,
        "nonfinite_count": nonfinite_count,
    }
