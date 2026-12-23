"""Compare RWLS decompositions on a read-only rigid-aligned checkpoint."""

import argparse
import contextlib
import io
import json
from pathlib import Path
from time import perf_counter

import leapctype
import numpy as np
from chunk_seams import measure
from iterative_padding import sample
from neutron_imaging_tools.reconstruction import reconstruct_leap_chunk


def split_projectors(full, core, crop=None):
    """Keep one optimizer. Explicitly sum partial ray integrals before weighting."""
    model = full.model
    parts = []
    for start in range(0, model.get_numZ(), core):
        size = min(core, model.get_numZ() - start)
        if crop is None:
            part = leapctype.tomographicModels()
            part.copy_parameters(model)
            part.set_numZ(size)
            part.set_offsetZ(part.get_offsetZ() + model.z_samples()[start] - part.get_z0())
            rows = slice(None)
        else:
            block = crop(full.slice_start + start, size)
            first, last = block.row_range
            origin, end = full.row_range
            if first < origin or last > end:
                raise ValueError("Projection support exceeds parent detector rows")
            rows = slice(first - origin, last - origin + 1)
            part = block.model
        parts.append((part, slice(start, start + size), rows))

    def project(g, f):
        g.fill(0)
        for part, region, rows in parts:
            tmp = np.empty(g[:, rows].shape, np.float32)
            g[:, rows] += part.project(tmp, f[region])
        return g

    def backproject(g, f):
        for part, region, rows in parts:
            part.backproject(np.ascontiguousarray(g[:, rows]), f[region])
        return f

    model.project = project
    model.backproject = backproject


def benchmark(args):
    core = args.core
    args.count = 4 * core
    args.padding = [0]
    model, data = sample(json.loads(args.recipe.read_text()), args)
    mid = data.shape[1] // 2
    start = mid - 2 * core
    region = slice(core, 3 * core)

    def slab(z, size, pad=0):
        return reconstruct_leap_chunk(model, data, slice_start=z, chunk_size=size, pad_each=pad)

    def projections(s):
        return np.ascontiguousarray(data[:, s.row_range[0] : s.row_range[1] + 1])

    def solve(m, g, f, steps, weights=None):
        with contextlib.redirect_stdout(io.StringIO()):
            out = m.RWLS(g, f, steps, W=weights, preconditioner="SQS")
        if out is None or not np.isfinite(out).all():
            raise ValueError("RWLS failed")
        return out

    def global_solve(mode="reference"):
        full = slab(start, 4 * core)
        if mode in ("split", "cropped"):
            split_projectors(full, core, slab if mode == "cropped" else None)
        elif mode == "cap" and not full.model.set_maxSlicesForChunking(core):
            raise RuntimeError("LEAP rejected the projector chunk limit")
        return solve(full.model, projections(full), full.recon, 40)

    def chunks(pad, correct=False, exchange=False, refresh=False):
        blocks = [slab(z, core, pad) for z in range(start, start + 4 * core, core)]
        if correct:
            # Compute a single projection of the full nonnegative FBP estimate.
            full = slab(0, len(data[0]))
            estimate = full.recon.clip(min=0)
        inputs = []
        for s in blocks:
            g = projections(s)
            weights = None
            if correct:
                weights = g.copy()
                s.model.BlurFilter2D(weights, 3.0)
                s.model.expNeg(weights)
            inputs.append((g, weights))
        joined = None
        passes = 2 if refresh else 8 if exchange else 1
        for step in range(passes):
            if correct and (step == 0 or refresh):
                if joined is not None:
                    estimate[start : start + len(joined)] = joined
                projected = full.model.project(np.empty_like(data), estimate)
                targets = []
                for s, (g, weights) in zip(blocks, inputs, strict=True):
                    rows = slice(s.row_range[0], s.row_range[1] + 1)
                    local = estimate[s.expanded_start : s.expanded_end + 1]
                    inside = s.model.project(np.empty_like(g), local)
                    targets.append((g - (projected[:, rows] - inside), weights))
            elif not correct:
                targets = inputs
            for s, (g, weights) in zip(blocks, targets, strict=True):
                if joined is not None:
                    # Synchronous replacement from previous neighboring cores.
                    a = s.slice_start - start
                    if a:
                        s.recon[:pad] = joined[a - pad : a]
                    if a + core < 4 * core:
                        s.recon[-pad:] = joined[a + core : a + core + pad]
                solve(s.model, g, s.recon, 40 // passes, weights)
            joined = np.concatenate([s.recon_core for s in blocks])
        return joined

    slab(mid, core)
    t = perf_counter()
    ref = global_solve()[region].copy()
    print(
        json.dumps({"mode": "reference", "seconds": perf_counter() - t, "shape": data.shape}),
        flush=True,
    )
    for mode in args.modes:
        t = perf_counter()
        if mode in ("split", "cropped", "cap"):
            out = global_solve(mode)
        else:
            pad = {"wide": core, "half": core // 2, "half_correct": core // 2}.get(mode, args.pad)
            out = chunks(
                pad,
                mode in ("correct", "both", "half_correct", "refresh"),
                mode in ("exchange", "both"),
                mode == "refresh",
            )
        print(
            json.dumps({"mode": mode, "seconds": perf_counter() - t, **measure(ref, out[region])}),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--row", type=int, default=1152)
    parser.add_argument("--bin", type=int, default=8)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--core", type=int, default=4)
    parser.add_argument("--pad", type=int, default=1)
    modes = [
        "plain",
        "correct",
        "exchange",
        "both",
        "wide",
        "split",
        "half",
        "half_correct",
        "refresh",
        "cropped",
        "cap",
    ]
    parser.add_argument("--modes", nargs="+", choices=modes, default=modes)
    args = parser.parse_args()
    if not 0 < args.pad <= args.core or args.core < 2 or min(args.bin, args.stride) < 1:
        parser.error("Require positive bin and stride, core >= 2, and 0 < pad <= core")
    benchmark(args)
