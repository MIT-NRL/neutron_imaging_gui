"""Fit one relative detector-noise coefficient from the selected raw frames."""

import hashlib
import json

import numpy as np


def reference_key(sources, loading):
    selection = [sources["white"], sources["dark"], loading.get("crop"), loading["binning"]]
    return hashlib.sha256(json.dumps(selection, default=str).encode()).hexdigest()


def _sample(path, loading):
    import tifffile

    try:
        frame = tifffile.memmap(path, mode="r")
    except ValueError:
        frame = tifffile.imread(path)
    if frame.ndim != 2:
        raise ValueError("Reference weighting requires individual 2D TIFFs.")
    y, stop_y, x, stop_x = loading.get("crop") or (0, frame.shape[0], 0, frame.shape[1])
    by, bx = loading["binning"]
    if stop_y > frame.shape[0] or stop_x > frame.shape[1]:
        raise ValueError("The detector crop exceeds the reference frame.")
    # Uniform sample of aligned bin averages. Limit both memory and sparse I/O.
    ny, nx = (stop_y - y) // by, (stop_x - x) // bx
    rows = y + by * np.arange(0, ny, max(1, (ny + 127) // 128))
    cols = x + bx * np.arange(0, nx, max(1, (nx + 127) // 128))
    if not len(rows) or not len(cols):
        raise ValueError("The detector crop contains no complete bins.")
    values = np.zeros((len(rows), len(cols)), dtype=float)
    for dy in range(by):
        for dx in range(bx):
            values += frame[np.ix_(rows + dy, cols + dx)]
    values /= by * bx
    if np.issubdtype(frame.dtype, np.integer):
        values[values >= np.iinfo(frame.dtype).max] = np.nan
    return values, frame.shape


def estimate_noise_ratio(sources, loading, progress, cancel):
    white, dark = sources["white"], sources["dark"]
    if min(len(set(white)), len(set(dark))) < 3:
        raise ValueError("Select at least three white and three dark frames.")
    samples = []
    shape = None
    paths = list(white) + list(dark)
    for i, path in enumerate(paths):
        if cancel.is_set():
            raise InterruptedError("Calibration canceled")
        values, current = _sample(path, loading)
        if shape is not None and shape != current:
            raise ValueError("White and dark frames must have the same shape.")
        shape = current
        samples.append(values.ravel())
        progress((i + 1) / len(paths), "Estimating RWLS reference noise")
    darks = np.stack(samples[len(white) :])
    net = np.stack(samples[: len(white)]) - darks.mean(axis=0)
    flux = net.mean(axis=0)
    good = np.isfinite(flux) & (flux > 0)
    if good.sum() < 16:
        raise ValueError("Not enough illuminated, unsaturated reference pixels.")
    lo, hi = np.quantile(flux[good], (0.01, 0.99))
    good &= (flux >= lo) & (flux <= hi)
    flux = flux[good]
    net = net[:, good]
    scale = np.median(net / flux, axis=1)
    if not np.all(scale > 0):
        raise ValueError("Check white-field exposure and dark offsets.")
    white_var = (net / scale[:, None]).var(axis=0, ddof=1)
    dark_var = darks[:, good].var(axis=0, ddof=1)

    def trimmed(values):
        low, high = np.quantile(values, (0.005, 0.995))
        return values[(values >= low) & (values <= high)].mean()

    shot = trimmed((white_var - dark_var) / flux) * np.median(flux)
    if not np.isfinite(shot) or shot <= 0:
        raise ValueError("Cannot separate shot and dark noise. Use LEAP default weights.")
    return float(trimmed(dark_var) / shot)
