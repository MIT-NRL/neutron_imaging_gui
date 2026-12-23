"""Sensitivity of an unregistered chamber strip to fitted versus LEAP RWLS weights."""

import argparse
import contextlib
import io
import threading
from pathlib import Path

import numpy as np
import tifffile
from neutron_imaging_tools.reconstruction import (
    apply_leap_center_and_tilt,
    create_leap_model,
    reconstruct_leap_chunk,
)

from neutron_imaging_gui.reference_weights import estimate_noise_ratio


def compare(root):
    top = root / "TomoTop"
    sources = {
        "white": sorted(top.glob("WhiteField_c66fdcc1_*.tif")),
        "dark": sorted((root / "MiddleTomo").glob("DarkField_c5dfe8b7_*.tif")),
    }
    loading = {"binning": [8, 8], "crop": [2268, 2332, 96, 4416]}
    ratio = estimate_noise_ratio(sources, loading, lambda *_: None, threading.Event())

    def strip(path):
        image = tifffile.memmap(path, mode="r")
        return image[2268:2332, 96:4416].reshape(8, 8, 540, 8).mean((1, 3))

    white, dark = (np.mean([strip(p) for p in sources[k]], axis=0) for k in ("white", "dark"))
    paths = sorted(top.glob("Chamber_top_tomo_*.tif"))[::4]
    angles = []
    for path in paths:
        with tifffile.TiffFile(path) as tif:
            angles.append(float(tif.pages[0].tags[65064].value.split(":")[-1]))
    transmission = (np.stack([strip(p) for p in paths]) - dark) / (white - dark)
    data = np.ascontiguousarray(-np.log(np.maximum(transmission, 1e-6)), dtype="f")
    pitch = 8 * 0.0196775
    model = create_leap_model(data, angles, pixel_width=pitch, pixel_height=pitch)
    apply_leap_center_and_tilt(model)

    def solve(noise):
        with contextlib.redirect_stdout(io.StringIO()):
            return reconstruct_leap_chunk(
                model,
                data.copy(),
                slice_start=0,
                chunk_size=8,
                pad_each=0,
                projector_batch=4,
                iterative_method="RWLS",
                num_iter=40,
                preconditioner="SQS",
                rwls_noise=noise,
            ).recon_core

    baseline = solve(None)
    weighted = solve((ratio, len(sources["white"]), len(sources["dark"])))
    assert np.isfinite(weighted).all() and np.any(weighted != baseline)
    print(
        "ratio",
        ratio,
        "views",
        len(paths),
        "relative RMS change (%)",
        100 * np.sqrt(np.mean((weighted - baseline) ** 2) / np.mean(baseline**2)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)
