"""Shared quantitative profiles and styled figures for scientific images."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ProfileFigureData:
    coordinates: np.ndarray
    values: np.ndarray
    axis: str
    statistic: str
    roi_extent: tuple[float, float, float, float] | None = None
    coordinate_units: str = "mm"


def mark_replacements(output, stride, start, before, after, valid):
    """Accumulate bright/dark replacement flags without losing sparse pixels to decimation."""
    flags = np.zeros(before.shape, np.uint8)
    flags[valid & (after < before)] = 1
    flags[valid & (after > before)] = 2
    changed = np.count_nonzero(flags)
    if stride > 1:
        columns = np.arange(0, before.shape[1], stride)
        rows = np.r_[0, np.arange(stride - start % stride, len(flags), stride)]
        flags = np.bitwise_or.reduceat(flags, columns, axis=1)
        flags = np.bitwise_or.reduceat(flags, rows, axis=0)
    first = start // stride
    output[first:first + len(flags)] |= flags
    return changed


def roi_profile(image, axis, statistic="mean"):
    """Reduce the ROI perpendicular to the chosen axis, ignoring invalid pixels."""
    across = 0 if axis == "X" else 1
    finite = np.isfinite(image)
    count = np.count_nonzero(finite, axis=across)
    total = np.sum(image, axis=across, dtype=np.float64, where=finite)
    profile = np.full(total.shape, np.nan)
    if statistic == "sum":
        np.copyto(profile, total, where=count > 0)
    else:
        np.divide(total, count, out=profile, where=count > 0)
    return profile


def image_extent(roi, origin_mm, spacing_mm):
    """Return left, right, bottom and top image edges from pixel-center coordinates."""
    x, y, width, height = roi
    x0, y0 = origin_mm
    dx, dy = spacing_mm
    return (x0 + (x - 0.5) * dx, x0 + (x + width - 0.5) * dx,
            y0 + (y + height - 0.5) * dy, y0 + (y - 0.5) * dy)


def write_profile_csv(path, coordinates, indices, profile, *, axis, units, statistic, counts,
                      provenance=None, coordinate_units="mm", index_label="acquisition_index"):
    """Export one measured profile value, its position, and source per row."""
    provenance = provenance or {}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("axis", index_label, f"position_{coordinate_units}", "value",
                         "units", "statistic", "finite_pixels", *provenance))
        for coordinate, index, value, count in zip(coordinates, indices, profile, counts, strict=True):
            writer.writerow((axis, index, coordinate, value, units, statistic, count, *provenance.values()))


def write_profile_figure(path, image, extent, coordinates, profile, *, title, units, axis,
                         cmap, levels, gamma, roi_extent=None, statistic="mean", coordinate_units="mm",
                         coordinate_labels=None):
    """Save a physical-coordinate image and ROI profile through Matplotlib."""
    from .exporting import write_styled_figure

    write_styled_figure(
        path, image, figure_size=(7.5, 7.0), dpi=200, title=title, cmap=cmap,
        levels=levels, gamma=gamma, extent=extent, colorbar_label=units,
        coordinate_labels=coordinate_labels or (f"X ({coordinate_units})", f"Y ({coordinate_units})"),
        profile=ProfileFigureData(coordinates, profile, axis, statistic, roi_extent, coordinate_units),
    )


def region_metrics(signal, reference=None, *, ratios=True):
    """Sample variance, finite pixels only. None denotes an undefined measurement."""
    def stats(a):
        values = np.asarray(a, float)
        values = values[np.isfinite(values)]
        return (int(values.size), float(values.mean()) if values.size else None,
                float(values.std(ddof=1)) if values.size > 1 else None)
    n, mean, sd = stats(signal)
    out = dict(valid=n, mean=mean, sd=sd, snr=None, relative_noise_pct=None,
               difference=None, contrast_pct=None, cnr=None)
    if ratios and sd and mean is not None and abs(mean) > 1e-10:
        out.update(snr=mean/sd, relative_noise_pct=100*sd/abs(mean))
    if reference is not None:
        count, base, noise = stats(reference)
        out["reference_mean"] = base
        if count and n:
            diff = out["difference"] = mean-base
            if ratios and abs(base) > 1e-10:
                out["contrast_pct"] = 100*diff/base
            if sd is not None and noise is not None:
                pooled = np.hypot(sd, noise)/np.sqrt(2.)
                if pooled:
                    out["cnr"] = abs(diff)/pooled
    return out


def exposure_series(pairs, seconds, cancel, merger=np.mean):
    """Overlapping subsets describe repeatability, not independent observations."""
    from itertools import combinations
    if not 2 <= len(pairs) <= 8 or seconds <= 0:
        raise ValueError("Choose 2–8 repeat frames and a positive exposure time.")
    results = []
    for n in range(1, len(pairs)+1):
        for subset in combinations(range(len(pairs)), n):
            if cancel.is_set():
                return []
            a, b = (merger([pairs[i][j] for i in subset], axis=0) for j in range(2))
            results.append(dict(seconds=n*seconds, frames=" ".join(str(i+1) for i in subset),
                                **region_metrics(a, b)))
    return results


class PixelBlocks:
    """Read a single overview cell from the two exact planes used by the filter."""
    def __init__(self, pair, stride, origin=(0, 0), binning=(1, 1)):
        self.pair, self.stride, self.origin, self.binning = pair, stride, origin, binning

    def inspect(self, x, y):
        s = self.stride
        ys, xs = y*s, x*s
        a, b = (im[ys:ys+s, xs:xs+s] for im in self.pair)
        oy, ox = self.origin
        by, bx = self.binning
        y0, x0 = oy+ys*by, ox+xs*bx
        lines = []
        for i, j in np.argwhere(np.isfinite(a) & np.isfinite(b) & (a != b)):
            p, q = float(a[i, j]), float(b[i, j])
            lines.append(f"x {x0+j*bx} y {y0+i*by}    {p:.10g} → {q:.10g}    Δ {q-p:+.10g}")
        summary = (f"x {x0}–{x0+bx*a.shape[1]-1}  y {y0}–{y0+by*a.shape[0]-1} · "
                   f"{len(lines)} changed")
        if lines:
            summary += " · " + ("both" if any("Δ +" in v for v in lines) and any("Δ -" in v for v in lines)
                                else "increased" if "Δ +" in lines[0] else "decreased")
        return summary, lines


def exposure_prediction(rows, seconds):
    """Nonnegative fit of spatial variance to a/t + b. No reconstruction inference."""
    from scipy.optimize import nnls
    points = [(r["seconds"],r["sd"]) for r in rows if r.get("sd") is not None]
    times = sorted({t for t,_ in points})
    if len(times) < 2 or seconds <= 0:
        return None
    variance = [np.mean([s*s for t,s in points if t==time]) for time in times]
    a,b = nnls(np.column_stack((1/np.asarray(times),np.ones(len(times)))),variance)[0]
    return float(np.sqrt(a/seconds+b))
