"""CPU BM4D on bounded 3D regions of a reconstructed volume."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
import subprocess
import sys
from pathlib import Path
from contextlib import suppress
from struct import Struct
from threading import Lock

import numpy as np

# The Z core spans whole checkpoint chunks. Multiples of the native three-voxel
# reference stride keep neighboring blocks on the same sampling grid.
CORE = (24, 48, 48)
LARGE_CORE = (24, 96, 96)
_HEADER = Struct("=3Id")
HALO = 12
MIN_AXIS = 5  # Wiener patch width for the standard volumetric profile


def validate_shape(shape):
    if len(shape) != 3 or min(shape) < MIN_AXIS:
        raise ValueError("BM4D needs a 3D volume with at least 5 voxels along Z, Y and X.")


def parameters(values):
    if set(values) - {"sigma", "strength"}:
        raise ValueError("BM4D supports noise sigma and strength.")
    sigma = values.get("sigma")
    strength = values.get("strength", 1.0)
    for value in (strength,) if sigma is None else (sigma, strength):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError("BM4D strength and manual sigma must be positive finite numbers.")
    return {"sigma": sigma, "strength": strength}


def _estimate_sigma(data):
    # Orthonormal 3D Haar high-pass coefficients have the same variance as
    # independent Gaussian noise. Estimate their scale robustly against edges.
    detail = data
    for axis in range(3):
        pairs = detail.swapaxes(0, axis)
        detail = (pairs[1::2] - pairs[:-1:2]).swapaxes(0, axis)
    return float(np.median(np.abs(detail)) / (np.sqrt(8) * 0.67448975))


def _capacity(shape, core, available):
    # Includes the interpreter, patch collections, transforms and transfers.
    voxels = np.prod([max(16, min(n, width + 2 * HALO)) for n, width in zip(shape, core)])
    per_worker = 192 * 1024**2 + int(voxels) * 2048
    rows, cols = [(n + width - 1) // width for n, width in zip(shape[1:], core[1:])]
    return min(rows * cols, available // per_worker)


class Workers:
    """One job owns a bounded set of isolated processes across all Z slabs."""

    def __init__(self, settings, shape, dtype, *, preview=False):
        from neutron_imaging_tools.resources import detect_local_limits
        from neutron_imaging_tools.preparation_memory import preparation_available_bytes

        limits = detect_local_limits()
        cpus = max(1, min(limits["cpus"], int(settings.get("cpus", 8))))
        available = limits["memory_bytes"]
        if "memory_gb" in settings:
            available = min(available, preparation_available_bytes(settings["memory_gb"]))
        plane = int(np.prod(shape[1:])) * np.dtype(dtype).itemsize
        # Reserve output and space for subsequent per-plane processing.
        available -= (2 if preview else min(shape[0], CORE[0]) + 8) * plane
        # Rebuild an earlier result on the same sampling grid even if budgets changed.
        replay_core = settings.get("replay_core")
        self.core = CORE if replay_core is None else tuple(replay_core)
        if self.core not in (CORE, LARGE_CORE):
            raise ValueError("Unsupported saved BM4D block dimensions.")
        count = min(cpus, _capacity(shape, self.core, available))
        if count < 1:
            raise MemoryError("BM4D working buffers exceed the remaining memory budget. Reduce the crop or increase RAM.")
        # Prefer wider blocks when the job has a RAM budget and enough parallel
        # work remains. Keep the original grid for unbudgeted callers.
        if replay_core is None and "memory_gb" in settings and max(shape[1:]) > CORE[1]:
            large = min(cpus, _capacity(shape, LARGE_CORE, available))
            if large * 2 >= count:
                self.core, count = LARGE_CORE, large
        # Use spare threads when only a few tiles fit (e.g. a quick preview).
        self.slots = [_Worker(min(8, cpus // count)) for _ in range(count)]

    def __enter__(self):
        self.executor = ThreadPoolExecutor(max_workers=len(self.slots))
        return self

    def __exit__(self, exc_type, *_):
        # Kill first to unblock both pipe reads and writes before joining.
        if exc_type is not None:
            for slot in self.slots:
                slot.abort()
        self.executor.shutdown(wait=True, cancel_futures=True)
        for slot in self.slots:
            slot.close()


class _Worker:
    def __init__(self, threads):
        self.threads = threads
        self.process = None
        self.lock = Lock()
        self.stopped = False

    def abort(self):
        with self.lock:
            self.stopped = True
            if self.process is not None:
                self.process.kill()

    def close(self):
        if self.process is not None:
            with suppress(BrokenPipeError), self.process:
                self.process.stdin.close()

    def run(self, data, sigma):
        from neutron_imaging_tools.resources import resource_environment

        with self.lock:
            if self.stopped:
                raise RuntimeError("BM4D worker stopped.")
            if self.process is None:
                self.process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), str(self.threads)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    env={**os.environ, **resource_environment({"cpus": 1})},
                )
        p = self.process
        try:
            p.stdin.write(_HEADER.pack(*data.shape, sigma))
            p.stdin.write(memoryview(data).cast("B"))
            p.stdin.flush()
            output = p.stdout.read(data.nbytes)
        except OSError as exc:
            raise RuntimeError("BM4D worker failed during transfer.") from exc
        if len(output) != data.nbytes:
            raise RuntimeError("BM4D worker exited before returning the full block.")
        return np.frombuffer(output, dtype=np.float32).reshape(data.shape)


def _native(data, sigma, worker, cancel_event):
    from neutron_imaging_tools.workflow_runner import _cancel

    _cancel(cancel_event)
    return worker.run(data, sigma)


def filter_region(data, params, worker, cancel_event):
    validate_shape(data.shape)
    if not np.isfinite(data).all():
        raise ValueError("BM4D needs finite voxel values. Exclude invalid regions with Crop.")
    low = float(data.min())
    span = float(data.max()) - low
    if span == 0:
        return data.copy()
    # Match the package's normalized intensity convention without clipping
    # negative attenuation or changing the reconstructed units.
    normalized = (data.astype(np.float64) - low) / span
    sigma = params["sigma"]
    sigma = _estimate_sigma(normalized) if sigma is None else sigma / span
    sigma *= params["strength"]
    if sigma == 0:
        return data.copy()
    if not np.isfinite(sigma):
        raise ValueError("BM4D noise sigma is out of range for this volume.")
    # Small dimensions need additional context for the native search window.
    pad = [(0, max(0, 16 - n)) for n in data.shape]
    block = np.ascontiguousarray(np.pad(normalized, pad, mode="reflect"), dtype=np.float32)
    result = _native(block, sigma, worker, cancel_event)
    result = result[tuple(slice(n) for n in data.shape)]
    restored = (result.astype(np.float64) * span + low).astype(data.dtype)
    if not np.isfinite(restored).all():
        raise RuntimeError("BM4D returned invalid voxels. Check the noise sigma.")
    return restored


def preview_bounds(shape, cropped):
    bounds = [(0, shape[0])]
    for n in shape[1:]:
        first = max(0, (n - 96) // 2) if cropped else 0
        bounds.append((first, min(n, first + 96) if cropped else n))
    return bounds


def preview(volume, index, params, settings, dtype, cancel_event, progress=None):
    validate_shape(volume.shape)
    bounds = preview_bounds(volume.shape, settings.get("center_preview", False))
    depth = min(index, HALO) + 1 + min(volume.shape[0] - index - 1, HALO)
    shape = (depth, *(hi - lo for lo, hi in bounds[1:]))
    with Workers(settings, shape, dtype, preview=True) as workers:
        before = np.empty(shape[1:], dtype=dtype)
        result = filter_slab(volume, bounds, index, index + 1, dtype, params,
                             progress, cancel_event, workers=workers, preview_source=before)
    return before, result[0], 1


def _tiles(bounds, start, stop, core):
    _, height, width = (hi - lo for lo, hi in bounds)
    for y in range(0, height, core[1]):
        for x in range(0, width, core[2]):
            end = (stop, min(y + core[1], height), min(x + core[2], width))
            reads, keep = [], []
            for a, b, (lo, hi) in zip((start, y, x), end, bounds):
                first = max(a - HALO, 0)
                reads.append(slice(lo + first, min(lo + b + HALO, hi)))
                keep.append(slice(a - first, b - first))
            yield tuple(reads), tuple(keep), (slice(y, end[1]), slice(x, end[2]))


def filter_slab(volume, bounds, start, stop, dtype, params, progress, cancel_event,
                *, workers, preview_source=None):
    """Keep reads and writes serial, with at most one pending block per process."""
    from neutron_imaging_tools.workflow_runner import _cancel

    depth, height, width = (hi - lo for lo, hi in bounds)
    output = np.empty((stop - start, height, width), dtype=dtype)
    core = workers.core
    total = ((height + core[1] - 1) // core[1]) * ((width + core[2] - 1) // core[2])
    tiles = _tiles(bounds, start, stop, core)
    free = workers.slots.copy()
    pending = {}
    completed = 0
    while completed < total:
        _cancel(cancel_event)
        if progress:
            fraction = completed / total
            label = f"block {completed + 1} of {total}"
            if preview_source is not None:
                progress(fraction, f"BM4D preview · {label}")
            else:
                progress(0.96 * (start + (stop - start) * fraction) / depth,
                         f"BM4D · Z {start + 1}–{stop} of {depth} · {label}")
        while free and completed + len(pending) < total:
            _cancel(cancel_event)
            reads, keep, target = next(tiles)
            data = np.asarray(volume[reads], dtype=dtype)
            if preview_source is not None:
                preview_source[target] = data[keep][0]
            slot = free.pop()
            future = workers.executor.submit(filter_region, data, params, slot, cancel_event)
            pending[future] = slot, keep, target
        done = set()
        while not done:
            _cancel(cancel_event)
            done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
        _cancel(cancel_event)
        for future in done:
            slot, keep, target = pending.pop(future)
            output[(slice(None), *target)] = future.result()[keep]
            free.append(slot)
            completed += 1
    if progress and preview_source is not None:
        progress(1.0, f"BM4D preview · block {total} of {total} complete")
    return output


if __name__ == "__main__":
    if sys.platform != "win32":
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # Keep native diagnostics off the binary reply pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        import bm4d

        while header := sys.stdin.buffer.read(_HEADER.size):
            z, y, x, sigma = _HEADER.unpack(header)
            image = np.frombuffer(sys.stdin.buffer.read(z * y * x * 4), dtype=np.float32).reshape(z, y, x)
            profile = bm4d.BM4DProfile()
            profile.num_threads = int(sys.argv[1])
            denoised = bm4d.bm4d(image, sigma, profile=profile)
            reply.write(np.asarray(denoised, dtype=np.float32).tobytes())
            reply.flush()
            del image, denoised
