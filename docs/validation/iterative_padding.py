"""Compare LEAP slab padding on a read-only, rigid-aligned attenuation checkpoint.

Example from the GUI checkout (use the frozen recipe from a reconstruction job):
python docs/validation/iterative_padding.py RUN_DIR RECIPE --row 1152 --count 32 \
    --bin 8 --padding 4 8 16 32 --iterations 40

The final padding value is the comparison reference. Binning is additional
isotropic averaging of attenuation for a sensitivity check, not a new recipe.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import zarr

from neutron_imaging_tools.reconstruction import (
    apply_leap_center_and_tilt,
    create_leap_model,
    reconstruct_leap_chunk,
)
from neutron_imaging_tools.workflow_runner import _attenuation_name, _filters


def sample(recipe, args):
    path = args.run_dir / "checkpoints" / _attenuation_name(recipe) / "projections"
    data = zarr.open_array(str(path), mode="r")
    geo = recipe["geometry"]
    fit = geo["rigid_alignment"]
    b = args.bin
    if geo["roll_deg"] or geo["pixel_height_mm"] != geo["pixel_size_mm"]:
        raise ValueError("This comparison expects registered projections with square pixels and zero model roll.")
    angles = np.asarray(fit["angles_deg"])[::args.stride]
    poses = np.asarray(fit["poses"])[::args.stride]
    width = data.shape[2] // b
    left = (data.shape[2] - b * width) // 2
    # Include detector support beyond the widest requested reconstruction slab.
    extra = int(np.ceil(np.sqrt(2) * width / 2 * np.sin(np.deg2rad(abs(poses[:, 3]).max())))) + 8
    half = (args.count + 1) // 2 + max(args.padding) + extra
    start, stop = args.row - half * b, args.row + half * b
    if start < 0 or stop > data.shape[1]:
        raise ValueError("Move the test row farther from the detector edge.")
    projections = np.empty((len(angles), 2 * half, width), np.float32)
    for i in range(0, len(angles), 16):
        block = data[i * args.stride:(i + 16) * args.stride:args.stride,
                     start:stop, left:left + width * b]
        projections[i:i + len(block)] = block.reshape(-1, 2 * half, b, width, b).mean((2, 4))
    pitch = geo["pixel_size_mm"] * b
    model = create_leap_model(projections, angles, pixel_height=pitch, pixel_width=pitch,
                              center_col=(geo["center"] - left + 0.5) / b - 0.5)
    apply_leap_center_and_tilt(model)
    model._rigid_poses = poses
    return model, projections


def compare(recipe, args):
    model, data = sample(recipe, args)
    settings = recipe["reconstruction"]
    method = args.method or settings["method"].upper().split(" +")[0]
    iterations = args.iterations or settings["num_iter"]
    print(f"{method} × {iterations}, projections {data.shape}, {args.count} returned slices", flush=True)
    ref = None
    for pad in sorted(set(args.padding), reverse=True):
        result = reconstruct_leap_chunk(
            model, data, slice_start=data.shape[1] // 2 - args.count // 2,
            chunk_size=args.count, pad_each=pad, iterative_method=method,
            num_iter=iterations, preconditioner=settings.get("preconditioner", "SQS"),
            filters=_filters(recipe),
        )
        if result.row_range[0] <= 0 or result.row_range[1] >= data.shape[1] - 1:
            raise ValueError("Sample window does not cover detector support.")
        if ref is None:
            ref = result.recon_core.copy()
        norms = []
        for image, reference in zip(result.recon_core, ref, strict=True):
            power = np.sum(reference ** 2, dtype=np.float64)
            if not power or not np.isfinite(image).all():
                raise ValueError("Empty reference or non-finite reconstruction.")
            norms.append(100 * np.sqrt(np.sum((image - reference) ** 2, dtype=np.float64) / power))
        print(json.dumps(dict(padding=pad, reference=max(args.padding),
                              relative_rms_percent=norms)), flush=True)
        del result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--row", required=True, type=int, help="Central prepared detector row")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--bin", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--padding", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--method", choices=("RWLS", "SIRT", "MLTR", "ASDPOCS"))
    parser.add_argument("--iterations", type=int)
    options = parser.parse_args()
    if min(options.bin, options.stride, options.count) < 1 or min(options.padding) < 0:
        parser.error("Use positive binning, stride and slice count, and nonnegative padding.")
    compare(json.loads(options.recipe.read_text()), options)
