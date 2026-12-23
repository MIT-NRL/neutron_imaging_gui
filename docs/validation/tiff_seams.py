"""Check a stripped grayscale ZYX TIFF for excess jumps at periodic joins.

Read only one central strip per page and retain only consecutive differences.
The first page must be the first slice of a chunk.
"""

import argparse
import json

import numpy as np
import tifffile


def changes(path):
    previous = None
    with tifffile.TiffFile(path) as tif:
        fh = tif.filehandle
        for page in tif.pages:
            if page.is_tiled or len(page.shape) != 2:
                raise ValueError("Expected stripped grayscale pages")
            index = (page.imagelength // 2) // page.rowsperstrip
            fh.seek(page.dataoffsets[index])
            raw = fh.read(page.databytecounts[index])
            strip = page.decode(raw, index)[0].astype(np.float32, copy=False)
            if previous is not None:
                yield np.abs(strip - previous).mean()
            previous = strip


def summarize(deltas, core, shift):
    indices = np.arange(core, len(deltas) + 1, core) - 1 + shift
    indices = indices[(indices >= 6) & (indices + 6 < len(deltas))]
    neighbors = deltas[indices[:, None] + np.r_[-6:0, 1:7]]
    baseline = np.median(neighbors, axis=1)
    valid = (baseline > 0) & np.isfinite(baseline) & np.isfinite(deltas[indices])
    ratios = deltas[indices[valid]] / baseline[valid]
    if not ratios.size:
        raise ValueError("No measurable boundaries")
    return {
        "shift": shift,
        "count": len(ratios),
        "median_ratio": float(np.median(ratios)),
        "above_1.2": int((ratios > 1.2).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume")
    parser.add_argument("--core", type=int, default=32)
    args = parser.parse_args()
    if args.core < 14:
        parser.error("Use core >= 14 to separate neighboring joins from the baseline.")
    deltas = np.fromiter(changes(args.volume), dtype=float)
    for shift in (0, -(args.core // 4), args.core // 4, args.core // 2):
        print(json.dumps(summarize(deltas, args.core, shift)))
