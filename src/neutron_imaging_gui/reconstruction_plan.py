"""Memory and checkpoint sizing for NIT's float32 parallel-beam LEAP runner."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


GIB = 1024**3


def rough_duration(seconds):
    """Display a scaled timing without implying second-level precision on long runs."""
    if seconds < 60:
        return f"~{max(1, round(seconds))} s"
    if seconds < 3600:
        return f"~{seconds / 60:.0f} min"
    return f"~{seconds / 3600:.1f} h"


@lru_cache(maxsize=64)
def deskew_bounds(shape_yx, roll_deg, pixel_width, pixel_height):
    """NIT's largest centered-row valid rectangle for a finite detector plane.

    A deskew maps a rectangle to a parallelogram. Its four extreme points
    determine whether every retained pixel has valid interpolation support.
    Checking the two end rows of each centered interval avoids allocating or
    rotating a detector-sized image when updating a geometry control.
    """
    height, width = shape_yx
    if abs(roll_deg) <= 1e-12:
        return 0, height, 0, width
    radians = np.deg2rad(roll_deg)
    c, s = np.cos(radians), np.sin(radians)
    matrix = np.array([[c, -s * pixel_width / pixel_height], [s * pixel_height / pixel_width, c]])
    midpoint = (np.asarray(shape_yx, dtype=float) - 1) / 2
    offset = midpoint - matrix @ midpoint
    top = np.arange((height + 1) // 2)
    bottom = height - 1 - top
    low = np.zeros(top.size)
    high = np.full(top.size, width - 1, dtype=float)
    for (yr, xc), shift, extent in zip(matrix, offset, shape_yx):
        ends = np.stack((yr * top + shift, yr * bottom + shift))
        if xc == 0:
            high[(ends.min(axis=0) < 0) | (ends.max(axis=0) > extent - 1)] = -1
            continue
        a, b = -ends / xc, (extent - 1 - ends) / xc
        low = np.maximum(low, np.minimum(a, b).max(axis=0))
        high = np.minimum(high, np.maximum(a, b).min(axis=0))
    left, right = np.ceil(low).astype(int), np.floor(high).astype(int) + 1
    areas = (bottom - top + 1) * np.maximum(0, right - left)
    best = int(np.argmax(areas))
    if not areas[best]:
        return 0, 0, 0, 0
    return int(top[best]), int(bottom[best] + 1), int(left[best]), int(right[best])


def local_gpu_free_bytes():
    """Free bytes on CUDA device zero of the process-visible allocation."""
    try:
        from numba import cuda

        # The context obeys CUDA_VISIBLE_DEVICES, including UUID and MIG syntax.
        # Query only the first device: volume planning never pools memory from GPUs.
        with cuda.gpus[0]:
            free, _ = cuda.current_context().get_memory_info()
        return int(free) if np.isfinite(free) and free > 0 else None
    except Exception:
        # Numba, its driver, or a local GPU may be absent on a submission host.
        return None


@dataclass(frozen=True)
class SlabPlan:
    ram_bytes: int
    vram_bytes: int
    detector_rows: int
    blocks: int
    suggested_slices: int | None


def plan_reconstruction(shape, *, depth, slices, padding, method, model_roll, pixel_aspect,
                        ram_bytes, vram_bytes=None, seconds_per_slice=0.0):
    """Estimate peak process/device working sets and a restartable core slab.

    shape includes the detector crop, binning and any valid-support deskew crop.
    pixel_aspect is loaded column pitch divided by row pitch. The estimated
    detector support includes padding and modeled roll. The NIT host guard uses
    the row support LEAP returns for each exact slab before allocating it.
    """
    angles, height, width = shape
    if not (0 < depth <= height and min(angles, width, slices) > 0 and padding >= 0):
        raise ValueError("Choose a positive block size and a valid reconstruction depth.")
    sine = abs(math.sin(math.radians(model_roll)))
    # Allow the projected square's diagonal, finite interpolation footprint,
    # and LEAP's rounding of the detector-row range at each slab boundary.
    extra_rows = math.ceil(math.sqrt(2) * width * pixel_aspect * sine) + 6
    iterative = method.upper() != "FBP"

    def memory(core):
        padded = min(height, min(core, depth) + 2 * padding)
        rows = min(height, padded + extra_rows)
        volume = 4 * padded * width**2
        projections = 4 * angles * rows * width
        # Host NumPy arrays include the persisted result, filter copies, cropped
        # projections and solver temporaries. The worker may revisit attenuation.
        host = GIB + max((6 if iterative else 3) * volume + (4 if iterative else 3) * projections,
                         12 * height * width * 4)
        # Device working-set allowances cover projector/filter/FFT workspace.
        # Non-FBP methods also iterate gradient and regularization buffers.
        device = GIB // 2 + (6 if iterative else 2) * volume + (4 if iterative else 3) * projections
        return host, device, rows

    # Keep practical blocks large enough to amortize halo and checkpoint I/O.
    # For long jobs cap the lost work at one 32-slice block (or a measured minute).
    limit = min(depth, 32, max(8, math.ceil(depth / 4)))
    if seconds_per_slice > 0:
        limit = min(limit, max(1, math.floor(60 / seconds_per_slice)))
    # With a known GPU budget FBP can amortize I/O over a larger slab.
    if not iterative and vram_bytes is not None and not seconds_per_slice:
        limit = depth
    suggestion = None
    for core in range(limit, 0, -1):
        host, device, _ = memory(core)
        if host <= 0.85 * ram_bytes and (vram_bytes is None or device <= 0.85 * vram_bytes):
            suggestion = core
            break
    host, device, rows = memory(slices)
    return SlabPlan(host, device, rows, math.ceil(depth / slices), suggestion)
