"""Estimate transmission-dependent RWLS weights from repeated reference TIFFs.

Run in tomopy: python docs/validation/reference_noise.py --root I:/Data/MITR/2026
Reads source files only. Estimates are for block averages before outlier removal.
"""

import argparse
from pathlib import Path

import numpy as np
import tifffile


def read_sample(path, binning, step):
    image = tifffile.memmap(path, mode="r")
    rows = np.arange(0, image.shape[0] - binning + 1, step)
    cols = np.arange(0, image.shape[1] - binning + 1, step)
    values = np.zeros((len(rows), len(cols)), dtype=np.float64)
    for row_offset in range(binning):
        for col_offset in range(binning):
            values += image[np.ix_(rows + row_offset, cols + col_offset)]
    return values / binning**2


def read_stack(files, binning, step):
    with tifffile.TiffFile(files[0]) as tiff:
        tags = tiff.pages[0].tags
        print(files[0].name, len(files), [tags[k].value for k in (65025, 65027, 65028, 65030)])
    return np.stack([read_sample(path, binning, step) for path in files])


def quantiles(values):
    return np.quantile(values, (0.01, 0.1, 0.5, 0.9, 0.99))


def trimmed_mean(values):
    lo, hi = np.quantile(values, (0.005, 0.995))
    return np.mean(values[(values >= lo) & (values <= hi)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("I:/Data/MITR/2026"))
    parser.add_argument("--binning", type=int, default=3)
    parser.add_argument("--step", type=int, default=24)
    args = parser.parse_args()
    if args.binning < 1 or args.step < args.binning:
        parser.error("require step >= binning >= 1")

    top = args.root / "TomoTop"
    middle = args.root / "MiddleTomo"
    dark = read_stack(sorted(middle.glob("DarkField_c5dfe8b7_*.tif")), args.binning, args.step)
    flat = read_stack(sorted(top.glob("WhiteField_c66fdcc1_*.tif")), args.binning, args.step)
    early = read_stack(sorted(top.glob("WhiteField_642188f7_*.tif")), args.binning, args.step)

    dark_mean = dark.mean(axis=0)
    dark_var = dark.var(axis=0, ddof=1)
    net = flat - dark_mean
    flux = net.mean(axis=0)
    good = (flux > 0) & (flat.max(axis=0) < 65535)
    lo, hi = np.quantile(flux[good], (0.01, 0.99))
    good &= (flux >= lo) & (flux <= hi)
    print("sample shape", flux.shape, "valid", good.sum(), "of", good.size)
    print("dark mean quantiles", quantiles(dark_mean[good]))
    print("dark variance quantiles", quantiles(dark_var[good]))
    print("net flat quantiles", quantiles(flux[good]))
    print("dark frame offsets", np.median((dark - dark_mean)[:, good], axis=1))

    # Remove frame-wide multiplicative changes when estimating detector noise.
    # Keep the uncorrected variance and frame scales to reveal acquisition drift.
    scale = np.median(net[:, good] / flux[good], axis=1)
    corrected = net / scale[:, None, None]
    flat_var = corrected.var(axis=0, ddof=1)
    print("flat frame scales", scale)
    print("flat variance (raw) quantiles", quantiles(flat.var(axis=0, ddof=1)[good]))
    print("flat variance (scale corrected) quantiles", quantiles(flat_var[good]))
    early_net = early - dark_mean
    early_scale = np.median(early_net[:, good] / flux[good], axis=1)
    print("early flat scales relative to late", early_scale)
    early_variance = (early_net[0] / early_scale[0] - early_net[1] / early_scale[1]) ** 2 / 2
    print("early pair variance (trimmed mean)", trimmed_mean(early_variance[good]))

    print("flux deciles: mean flux, dark variance, flat variance, effective gain")
    edges = np.quantile(flux[good], np.linspace(0, 1, 11))
    for start, end in zip(edges[:-1], edges[1:]):
        members = good & (flux >= start) & (flux <= end)
        f = np.mean(flux[members])
        vd = trimmed_mean(dark_var[members])
        vf = trimmed_mean(flat_var[members])
        print(f"  {f:.4g} {vd:.4g} {vf:.4g} {(vf-vd)/f:.4g}")

    # Scalar approximation at the median flat intensity. The gain ratio uses
    # the average of the scale-corrected temporal variance excess per pixel.
    f = np.median(flux[good])
    vd = trimmed_mean(dark_var[good])
    gain = trimmed_mean(((flat_var - dark_var) / np.maximum(flux, 1))[good])
    signal_var = gain * f
    if signal_var <= 0:
        raise ValueError("No positive variance excess in flats")
    a = vd / signal_var
    c = (1 + a) / len(flat)
    d = a / len(dark)
    print(f"median F={f:.6g}, D variance={vd:.6g}, effective gain={gain:.6g}")
    print(f"relative weights at T=1: a={a:.6g}, c={c:.6g}, d={d:.6g}")
    for transmission in (0.01, 0.03, 0.1, 0.3, 0.5, 1.0):
        t = transmission
        w = t*t*(1+a+c) / (t+a+c*t*t+d*(1-t)**2)
        print(f"T={t:.2f}, RWLS w={w:.6g}, Poisson w={t:.2f}")

    for folder, pattern in ((top, "Chamber_top_tomo_*.tif"), (middle, "Chamber_middle_tomo_*.tif")):
        files = sorted(folder.glob(pattern))
        selected = [files[i] for i in (0, len(files)//2, len(files)-1)]
        views = read_stack(selected, args.binning, args.step)
        print(folder.name, "projection count", len(files))
        print("raw transmission quantiles", [quantiles(((view-dark_mean)/np.maximum(flux, 1))[good]) for view in views])


if __name__ == "__main__":
    main()
