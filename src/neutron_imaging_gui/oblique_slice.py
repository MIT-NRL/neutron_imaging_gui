"""Physical-space oblique sections from NumPy or a lazy Z,Y,X volume."""

from concurrent.futures import CancelledError
from dataclasses import dataclass
from itertools import product
from math import ceil, cos, prod, radians, sin, sqrt

import numpy as np
from scipy.ndimage import map_coordinates


_MAX_DECODE_BYTES = 64 * 1024**2
_MAX_PLANE_PIXELS = 16 * 1024**2
_TILE_PIXELS = 128


@dataclass(frozen=True)
class ObliquePlane:
    """Plane coordinates in mm with U, V zero at the selected voxel center."""

    pivot_zyx: tuple
    angles_xy: tuple
    shape: tuple
    spacing_uv: tuple
    origin_uv: tuple
    direction_u_zyx: tuple
    direction_v_zyx: tuple


def oblique_plane(shape, spacing_zyx, pivot_zyx, angles_xy):
    """Define a section by applying right-handed X, then Y, rotations to XY."""
    pitch, yaw = map(radians, angles_xy)
    cx, sx, cy, sy = cos(pitch), sin(pitch), cos(yaw), sin(yaw)
    u = (-sy, 0.0, cy)
    v = (cy * sx, cx, sy * sx)
    directions = np.asarray((u, v))
    spacing = np.asarray(spacing_zyx)
    pivot = np.asarray(pivot_zyx)
    lower = -pivot * spacing
    upper = (np.asarray(shape) - 1 - pivot) * spacing
    uv_bounds = _section_bounds(lower, upper, directions)
    # Recover the native pixel pitches at the cardinal orientations and vary
    # smoothly with direction for anisotropic voxels.
    uv_pitch = 1.0 / np.linalg.norm(directions / spacing, axis=1)
    nominal = uv_bounds / uv_pitch
    width, height = np.ceil(nominal[1]) - np.floor(nominal[0]) + 1
    step = max(1, ceil(sqrt(width * height / _MAX_PLANE_PIXELS)),
               ceil(max(width, height) / _MAX_PLANE_PIXELS))
    while True:
        start = np.floor(nominal[0] / step + 1e-8).astype(int)
        stop = np.ceil(nominal[1] / step - 1e-8).astype(int)
        size = stop - start + 1
        if prod(size) <= _MAX_PLANE_PIXELS:
            break
        step += 1
    uv_pitch *= step
    return ObliquePlane(
        tuple(pivot_zyx), tuple(angles_xy), tuple(map(int, size[::-1])),
        tuple(uv_pitch), tuple(start * uv_pitch), u, v,
    )


def _section_bounds(lower, upper, directions):
    """Project the voxel-center box intersection with the section onto U and V."""
    corners = np.array(list(product(*zip(lower, upper))))
    normal = np.cross(*directions)
    distances = corners @ normal
    tolerance = 1e-10 * max(1, np.max(np.abs(corners)))
    points = list(corners[np.abs(distances) <= tolerance])
    for first, da in enumerate(distances):
        for bit in (1, 2, 4):
            if first & bit:
                continue
            second = first | bit
            db = distances[second]
            if da * db < 0:
                t = da / (da - db)
                points.append(corners[first] + t * (corners[second] - corners[first]))
    # The pivot is a voxel center and always belongs to the intersection.
    points.append(np.zeros(3))
    coordinates = np.asarray(points) @ directions.T
    return np.vstack((coordinates.min(axis=0), coordinates.max(axis=0)))


def read_oblique_slice(volume, spacing_zyx, plane, *, cancel=None):
    """Trilinearly sample a physical plane in bounded source blocks."""
    if cancel is not None and cancel.is_set():
        raise CancelledError
    if plane.angles_xy == (0, 0) and plane.shape == tuple(volume.shape[1:]):
        return np.asarray(volume[plane.pivot_zyx[0], :, :])

    dtype = np.dtype(volume.dtype)
    result = np.full(plane.shape, np.nan, dtype=np.result_type(dtype, np.float32))
    du, dv = plane.spacing_uv
    u0, v0 = plane.origin_uv
    spacing = np.asarray(spacing_zyx)
    pivot = np.asarray(plane.pivot_zyx)[:, None, None]
    direction_u = (np.asarray(plane.direction_u_zyx) / spacing)[:, None, None]
    direction_v = (np.asarray(plane.direction_v_zyx) / spacing)[:, None, None]
    limits = np.asarray(volume.shape) - 1
    chunks = getattr(volume, "chunks", None)
    chunks = np.asarray(chunks if chunks is not None else (1, 1, 1))

    def read_tile(top, bottom, left, right):
        if cancel is not None and cancel.is_set():
            raise CancelledError
        u = u0 + du * np.arange(left, right)
        v = v0 + dv * np.arange(top, bottom)
        indices = pivot + direction_u * u[None, None, :] + direction_v * v[None, :, None]
        valid = np.all(
            (indices >= -1e-8) & (indices <= limits[:, None, None] + 1e-8), axis=0,
        )
        if not np.any(valid):
            return
        positions = np.clip(indices[:, valid], 0, limits[:, None])
        start = np.floor(positions.min(axis=1)).astype(int)
        stop = np.ceil(positions.max(axis=1)).astype(int) + 1
        decoded_shape = np.minimum(
            limits + 1, ((stop - 1) // chunks - start // chunks + 1) * chunks,
        )
        if prod(decoded_shape) * dtype.itemsize > _MAX_DECODE_BYTES:
            if right - left > bottom - top:
                middle = (left + right) // 2
                read_tile(top, bottom, left, middle)
                read_tile(top, bottom, middle, right)
            elif bottom - top > 1:
                middle = (top + bottom) // 2
                read_tile(top, middle, left, right)
                read_tile(middle, bottom, left, right)
            else:
                raise ValueError("The source chunks exceed the oblique read budget for one sample.")
            return
        block = np.asarray(volume[tuple(slice(lo, hi) for lo, hi in zip(start, stop))])
        result[top:bottom, left:right][valid] = map_coordinates(
            block, positions - start[:, None], output=result.dtype, order=1,
            mode="nearest", prefilter=False,
        )

    ny, nx = plane.shape
    for y in range(0, ny, _TILE_PIXELS):
        for x in range(0, nx, _TILE_PIXELS):
            read_tile(y, min(y + _TILE_PIXELS, ny), x, min(x + _TILE_PIXELS, nx))
    return result
