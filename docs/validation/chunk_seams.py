"""Measure excess axial jumps on a phantom or a read-only rigid-aligned sample.

For a checkpoint, use the geometry from the frozen recipe. Specify the solver
and iteration count separately. All slice counts except --row are after binning.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from neutron_imaging_tools.reconstruction import (
    apply_leap_center_and_tilt,
    create_leap_model,
    reconstruct_leap_chunk,
)
from neutron_imaging_tools.workflow_runner import _filters


def phantom(roll, depth):
    angles = np.arange(90, dtype=np.float32) * 4
    data = np.empty((90, depth, 128), np.float32)
    model = create_leap_model(data, angles, pixel_height=0.1, pixel_width=0.1)
    apply_leap_center_and_tilt(model, tilt_degrees=roll or None)
    z, y, x = (
        np.indices(data.shape[1:] + (128,))
        - np.array([(depth - 1) / 2, 63.5, 63.5])[:, None, None, None]
    )
    obj = 0.035 * (x * x + y * y < (43 + 0.18 * z) ** 2)
    obj += 0.065 * ((x - 17) ** 2 + (y + 11) ** 2 < (14 + 0.25 * z) ** 2)
    obj[(x + 18) ** 2 + (y - 8) ** 2 < 100] = 0
    if model.project(data, obj.astype(np.float32)) is False:
        raise RuntimeError("LEAP projection failed")
    data += np.random.default_rng(42).normal(0, 0.005, data.shape)
    return model, data


def norm(array, axis=None):
    return np.sqrt(np.sum(array**2, axis=axis, dtype=np.float64))


def measure(reference, joined):
    error = joined - reference
    mid = len(reference) // 2
    radius = min(mid // 2, 8)
    scale = norm(reference[mid - 1 : mid + 1]) / np.sqrt(2)
    if not scale:
        raise ValueError("Empty reference at seam")
    jumps = norm(np.diff(error, axis=0), axis=(1, 2)) * 100 / scale
    return {
        "join": float(jumps[mid - 1]),
        "peak": float(jumps[mid - radius : mid + radius - 1].max()),
        "rms": float(100 * norm(error) / norm(reference)),
    }


def compare(model, data, name, iterations, pads, core=16):
    method = name.split("+")[0]
    tv = {"beta": 100, "delta": 0.01} if "+" in name else {}
    filters = _filters({"reconstruction": {"regularization": tv, "method": method}})

    def solve(start, count, pad):
        with contextlib.redirect_stdout(io.StringIO()):
            result = reconstruct_leap_chunk(
                model,
                data.copy(),
                slice_start=start,
                chunk_size=count,
                pad_each=pad,
                iterative_method=method,
                num_iter=iterations if method != "FBP" else 0,
                filters=filters,
                preconditioner="SQS",
            )
        if not np.isfinite(result.recon).all():
            raise ValueError("Nonfinite reconstruction")
        return result

    mid = data.shape[1] // 2
    ref = solve(0, data.shape[1], 0).recon_core[mid - core : mid + core].copy()
    for pad in pads:
        left, right = (solve(z, core, pad) for z in (mid - core, mid))
        joined = np.concatenate([left.recon_core, right.recon_core])
        row = {"method": name, "pad": pad, "hard": measure(ref, joined)}
        # Use half the halo for a crossfade. Discard the outer half.
        h = min(core // 2, pad // 2)
        if h:
            w = ((np.arange(2 * h) + 0.5) / (2 * h)).astype(np.float32)[:, None, None]
            a, b = mid - left.expanded_start, mid - right.expanded_start
            joined[core - h : core + h] = (1 - w) * left.recon[a - h : a + h] + w * right.recon[
                b - h : b + h
            ]
            row["blend"] = measure(ref, joined)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roll", type=float, default=0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["FBP", "SIRT", "RWLS", "RWLS+TV", "MLTR", "MLTR+TV", "ASDPOCS+TV"],
    )
    parser.add_argument("--pads", nargs="+", type=int, default=[0, 2, 4, 8, 16])
    parser.add_argument("--depth", type=int, default=64)
    parser.add_argument("--core", type=int, default=16)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--row", type=int)
    parser.add_argument("--bin", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if min(args.bin, args.stride, args.iterations) < 1 or args.core < 2 or min(args.pads) < 0:
        parser.error("Use positive bin, stride and iterations, core >= 2 and nonnegative pads.")
    if args.run_dir or args.recipe or args.row is not None:
        if not (args.run_dir and args.recipe and args.row is not None) or args.roll:
            parser.error("Supply --run-dir, --recipe and --row together without --roll.")
        from iterative_padding import sample

        args.count = 2 * args.core
        args.padding = args.pads
        model, data = sample(json.loads(args.recipe.read_text()), args)
    else:
        if args.depth < 2 * args.core or args.depth % 2:
            parser.error("Use an even depth covering both cores.")
        model, data = phantom(args.roll, args.depth)
    for name in args.methods:
        for row in compare(model, data, name, args.iterations, args.pads, args.core):
            print(
                json.dumps(
                    dict(
                        shape=data.shape,
                        core=args.core,
                        roll=args.roll,
                        iterations=args.iterations,
                        **row,
                    )
                ),
                flush=True,
            )
