"""Measure parallel-beam screw scans and LEAP's native cone-beam helical FBP.

Run with the tomography environment on a CUDA GPU:
    python docs/validation/screw_scan_phantom.py runs/screw-parallel
    python docs/validation/screw_scan_phantom.py runs/screw-cone --geometry cone
"""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from leapctype import tomographicModels

ROWS, COLS = 48, 96
PIXEL = 0.20
HEIGHT = ROWS * PIXEL
OBJECT_HEIGHT = 48.0
SOD, SDD = 60.0, 80.0
PHASE_OFFSET = (np.sqrt(5.0) - 1.0) / 2.0
MU_BULK = 0.035
# Each entry contains the center, three semiaxes in mm and additive attenuation.
ELLIPSOIDS = (
    ((0, 0, 0), (7.5, 6.8, 24.0), MU_BULK),
    ((2.9, -1.2, 1.0), (1.4, 1.1, 18.5), 0.024),
    ((-2.8, 1.5, -4.0), (1.4, 2.0, 13.0), -0.023),
    ((0.8, 2.8, 10.2), (2.8, 1.6, 1.0), 0.032),
    ((-1.6, -2.9, -10.6), (2.3, 1.2, 0.7), 0.037),
    ((1.2, 0.6, 20.9), (1.75, 1.0, 1.3), 0.033),
    ((-1.3, -0.7, -21.2), (1.4, 1.35, 1.1), 0.027),
    ((-0.6, 0.2, 22.85), (3.9, 3.3, 1.0), 0.035),
    ((0.5, -0.25, -22.8), (3.7, 3.45, 1.1), 0.031),
    ((-3.0, 0.0, 0.1), (1.0, 0.50, 0.37), 0.039),
    ((-3.0, 0.0, 1.5), (1.0, 0.50, 0.37), 0.039),
)


def centered(count):
    return (np.arange(count) - (count - 1) / 2) * PIXEL


def trajectory(pitch, views, overrun):
    """Use a constant noncommensurate angular increment and axial speed."""
    actual_rate = views + PHASE_OFFSET
    travel = OBJECT_HEIGHT + 2 * overrun * HEIGHT
    steps = int(np.ceil(travel / (pitch * HEIGHT) * actual_rate))
    angles = 11 + np.arange(steps + 1) * 360 / actual_rate
    z = (np.arange(steps + 1) - steps / 2) * pitch * HEIGHT / actual_rate
    assert len(np.unique(np.round(angles % 360, 7))) == len(angles)
    return angles, z


def ray_integrals(origin, direction):
    """Integrate through analytic ellipsoids using the ray's closest approach."""
    lengths = np.sqrt(sum(component**2 for component in direction))
    attenuation = np.zeros(np.broadcast_shapes(*(np.shape(q) for q in (*origin, *direction))))
    for center, radii, mu in ELLIPSOIDS:
        p = [(coord - offset) / radius for coord, offset, radius in zip(origin, center, radii)]
        d = [coord / radius for coord, radius in zip(direction, radii)]
        a = sum(component**2 for component in d)
        t = -sum(pi * di for pi, di in zip(p, d)) / a
        residual = 1 - sum((pi + t * di) ** 2 for pi, di in zip(p, d))
        attenuation += 2 * mu * lengths * np.sqrt(np.maximum(0, residual) / a)
    return attenuation


def projections(angles, heights, geometry="parallel", rows=ROWS):
    """Generate detector-center ray integrals independently of LEAP."""
    u = centered(COLS)[None, :]
    v = centered(rows)[:, None]
    data = np.empty((len(angles), rows, COLS), np.float32)
    for i, (theta, z) in enumerate(zip(np.deg2rad(angles), heights)):
        c, s = np.cos(theta), np.sin(theta)
        if geometry == "parallel":
            origin = (u * c, u * s, z + v)
            direction = (-s, c, 0.0)
        else:
            origin = (SOD * s, -SOD * c, z)
            direction = (-SOD * s + u * c, SOD * c + u * s, v)
        data[i] = ray_integrals(origin, direction)
    return data


def reference(z):
    """Average attenuation over 4 × 4 × 4 subvoxels."""
    x = centered(COLS)[None, None, :]
    y = centered(COLS)[None, :, None]
    z = z[:, None, None]
    truth = np.zeros((len(z), COLS, COLS), np.float32)
    offsets = (np.arange(4) - 1.5) * PIXEL / 4
    for (cx, cy, cz), (rx, ry, rz), mu in ELLIPSOIDS:
        for dx in offsets:
            x_term = ((x + dx - cx) / rx) ** 2
            for dy in offsets:
                xy_term = x_term + ((y + dy - cy) / ry) ** 2
                for dz in offsets:
                    truth += (mu / 64) * (xy_term + ((z + dz - cz) / rz) ** 2 <= 1)
    return truth


def fbp(leap, data, output):
    result = leap.FBP(data, output)
    if result is None or not np.isfinite(output).all():
        raise RuntimeError("LEAP FBP failed")


def reconstruct_parallel(leap, data, angles, heights, z):
    """For each z select a half turn and interpolate detector rows at that height."""
    step_deg = np.median(np.diff(angles))
    count = int(np.ceil(180 / step_deg))
    half_span = (ROWS - 1) * PIXEL / 2
    output = np.full((len(z), COLS, COLS), np.nan, np.float32)
    available_deg = np.zeros(len(z))
    for i, height in enumerate(z):
        first = np.searchsorted(heights, height - half_span)
        stop = np.searchsorted(heights, height + half_span, side="right")
        if stop - first < 2:
            continue
        available_deg[i] = angles[stop - 1] - angles[first]
        if available_deg[i] < 180.0:
            continue
        ideal_start = np.searchsorted(heights, height) - count // 2
        start = np.clip(ideal_start, first, stop - count)
        views = np.arange(start, start + count)
        row = (height - heights[views]) / PIXEL + (ROWS - 1) / 2
        low = np.clip(np.floor(row).astype(int), 0, ROWS - 2)
        w = (row - low)[:, None]
        sino = ((1 - w) * data[views, low] + w * data[views, low + 1]).astype(np.float32)
        phis = (angles[views] - 360 * np.floor(angles[start] / 360)).astype(np.float32)
        if not leap.set_parallelbeam(count, 1, COLS, PIXEL, PIXEL, 0.0, (COLS - 1) / 2, phis):
            raise RuntimeError("Invalid parallel-beam geometry")
        if not leap.set_volume(COLS, COLS, 1, PIXEL, PIXEL):
            raise RuntimeError("Invalid parallel-beam volume")
        output[i].fill(0)
        fbp(leap, sino[:, None, :], output[i:i + 1])
    return output, available_deg


def reconstruct_cone(leap, data, angles, heights, pitch, z):
    angles = angles.astype(np.float32)
    detector_pixel = PIXEL * SDD / SOD
    if not leap.set_conebeam(
        len(angles), ROWS, COLS, detector_pixel, detector_pixel,
        (ROWS - 1) / 2, (COLS - 1) / 2, angles, SOD, SDD,
    ):
        raise RuntimeError("Invalid cone-beam geometry")
    if not leap.set_normalizedHelicalPitch(pitch):
        raise RuntimeError("LEAP rejected the helical pitch")
    modeled = np.deg2rad(angles.astype(np.float64) - 90) * leap.get_helicalPitch()
    modeled += leap.get_z_source_offset()
    np.testing.assert_allclose(modeled, heights, atol=2e-5, rtol=0)
    if not leap.set_volume(COLS, COLS, len(z), PIXEL, PIXEL, offsetZ=float(z.mean())):
        raise RuntimeError("Invalid cone-beam volume")
    np.testing.assert_allclose(leap.z_samples(), z, atol=2e-5, rtol=0)
    output = leap.allocateVolume()
    fbp(leap, data, output)
    return output


def poisson_attenuation(data, counts, seed=20261120):
    rng = np.random.default_rng(seed)
    detected = rng.poisson(counts * np.exp(-data))
    return (-np.log(np.maximum(1, detected) / counts)).astype(np.float32)


def metrics(image, truth, z):
    good = np.isfinite(image).all(axis=(1, 2))
    slice_rmse = np.full(len(z), np.nan)
    slice_rmse[good] = np.sqrt(np.mean((image[good] - truth[good]) ** 2, axis=(1, 2)))
    bulk = np.isclose(truth, MU_BULK, atol=1e-6) & good[:, None, None]
    interior = np.abs(z) <= OBJECT_HEIGHT / 2 - HEIGHT / 2
    end = ~interior

    def rmse(selection):
        return float(np.sqrt(np.mean(slice_rmse[selection & good] ** 2))) if np.any(selection & good) else None

    return {
        "reconstructed_slices": int(good.sum()),
        "total_slices": len(z),
        "rmse_mm_inverse": rmse(np.ones(len(z), dtype=bool)),
        "interior_rmse_mm_inverse": rmse(interior),
        "end_rmse_mm_inverse": rmse(end),
        "worst_slice_rmse_mm_inverse": float(np.max(slice_rmse[good])) if good.any() else None,
        "bulk_median_mm_inverse": float(np.median(image[bulk])) if bulk.any() else None,
    }, slice_rmse


def figure(output, geometry, z, truth, images, errors, coverage):
    shown = list(images)
    fig, axes = plt.subplots(3, len(shown) + 1, figsize=(2.45 * (len(shown) + 1), 7.8),
                             layout="constrained", height_ratios=(3, 3, 1.6))
    gray = plt.get_cmap("gray").copy()
    gray.set_bad("#c87142")
    signed = plt.get_cmap("RdBu_r").copy()
    signed.set_bad("#c87142")
    extent = [-COLS * PIXEL / 2, COLS * PIXEL / 2, -OBJECT_HEIGHT / 2, OBJECT_HEIGHT / 2]
    section = COLS // 2
    for column, name in enumerate(["Analytic truth", *shown]):
        image = truth if column == 0 else images[name]
        im = axes[0, column].imshow(image[:, section], origin="lower", extent=extent,
                                    cmap=gray, vmin=0, vmax=0.067)
        resid = axes[1, column].imshow((image - truth)[:, section], origin="lower",
                                      extent=extent, cmap=signed, vmin=-0.012, vmax=0.012)
        axes[0, column].set_title(name, fontsize=10)
        axes[1, column].set_xlabel("x (mm)")
        for axis in axes[:2, column]:
            axis.set_xticks([-5, 0, 5])
            if column:
                axis.set_yticklabels([])
    axes[0, 0].set_ylabel("Height z (mm)")
    axes[1, 0].set_ylabel("Height z (mm)")
    for axis in axes[2]:
        axis.remove()
    graph = fig.add_subplot(axes[2, 0].get_gridspec()[2, :])
    for name, error in errors.items():
        graph.plot(z, 1000 * error, label=name.replace("\n", " "), lw=1.2)
    graph.set(xlabel="Height z (mm)", ylabel="Slice RMSE (10⁻³ mm⁻¹)", xlim=(-24, 24))
    graph.legend(loc="upper center", fontsize=8, ncols=3)
    if geometry == "parallel":
        graph.fill_between(z, 0, 1, where=coverage < 180, transform=graph.get_xaxis_transform(),
                           color="#c87142", alpha=0.2)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.78, label="Attenuation (mm⁻¹)")
    fig.colorbar(resid, ax=axes[1].tolist(), shrink=0.78, label="Error (mm⁻¹)")
    title = "Native cone-beam helical FBP" if geometry == "cone" else "Parallel-beam screw scan with LEAP FBP"
    fig.suptitle(title, fontsize=14)
    fig.savefig(output / f"screw-scan-{geometry}.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--geometry", choices=("parallel", "cone"), default="parallel")
    args = parser.parse_args()
    leap = tomographicModels()
    if leap.number_of_gpus() < 1 or not leap.set_GPU(0):
        raise RuntimeError("This run requires a CUDA GPU visible to LEAP")
    if args.geometry == "parallel":
        cases = [
            ("Fixed height\nreference", 0.0, 240, 0.0, None),
            ("Pitch 0.50", 0.50, 240, 0.5, None),
            ("Pitch 1.00", 1.00, 240, 0.5, None),
            ("Pitch 1.50", 1.50, 240, 0.5, None),
            ("Pitch 1.85", 1.85, 240, 0.5, None),
            ("Pitch 2.10", 2.10, 240, 0.5, None),
            ("Pitch 1.50\nno overrun", 1.50, 240, 0.0, None),
            ("Pitch 1.00\n120 views/turn", 1.00, 120, 0.5, None),
            ("Pitch 1.00\n180 views/turn", 1.00, 180, 0.5, None),
            ("Pitch 1.00\n360 views/turn", 1.00, 360, 0.5, None),
            ("Pitch 1.00\n20,000 counts", 1.00, 240, 0.5, 20000),
            ("Pitch 1.00\n2,000 counts", 1.00, 240, 0.5, 2000),
        ]
        panels = (0, 2, 4, 6, 7, 11)
    else:
        cases = [
            ("Pitch 0.50", 0.50, 240, 0.5, None),
            ("Pitch 0.75", 0.75, 240, 0.5, None),
            ("Pitch 1.00", 1.00, 240, 0.5, None),
            ("Pitch 1.25", 1.25, 240, 0.5, None),
            ("Pitch 1.50", 1.50, 240, 0.5, None),
            ("Pitch 1.85", 1.85, 240, 0.5, None),
            ("Pitch 2.10", 2.10, 240, 0.5, None),
            ("Pitch 0.75\nno overrun", 0.75, 240, 0.0, None),
            ("Pitch 1.50\nno overrun", 1.50, 240, 0.0, None),
            ("Pitch 0.75\n120 views/turn", 0.75, 120, 0.5, None),
            ("Pitch 0.75\n360 views/turn", 0.75, 360, 0.5, None),
        ]
        panels = (0, 2, 4, 5, 6, 8)
    args.output.mkdir(parents=True, exist_ok=False)
    z = centered(round(OBJECT_HEIGHT / PIXEL))
    truth = reference(z)
    summary = {
        "geometry": args.geometry,
        "leap": version("leapct"),
        "python": platform.python_version(),
        "device": "CUDA",
        "horizontal_samples": COLS,
        "detector_rows": ROWS,
        "object_plane_pixel_mm": PIXEL,
        "object_plane_detector_height_mm": HEIGHT,
        "object_height_mm": OBJECT_HEIGHT,
        "cone_source_object_mm": SOD if args.geometry == "cone" else None,
        "cone_source_detector_mm": SDD if args.geometry == "cone" else None,
        "cases": {},
    }
    images, errors, profiles = {}, {}, {"z_mm": z}
    saved_data = None
    for index, (name, pitch, views, overrun, counts) in enumerate(cases):
        started = perf_counter()
        coverage = None
        if pitch == 0:
            angles = 11 + np.arange(views // 2) * 360 / views
            heights = np.zeros(len(angles))
            data = projections(angles, heights, rows=len(z))
            if not leap.set_parallelbeam(
                len(angles), len(z), COLS, PIXEL, PIXEL,
                (len(z) - 1) / 2, (COLS - 1) / 2, angles.astype(np.float32),
            ):
                raise RuntimeError("Invalid fixed-height reference geometry")
            if not leap.set_volume(COLS, COLS, len(z), PIXEL, PIXEL):
                raise RuntimeError("Invalid fixed-height reference volume")
            image = leap.allocateVolume()
            fbp(leap, data, image)
        else:
            angles, heights = trajectory(pitch, views, overrun)
            if counts is not None:
                if saved_data is None:
                    raise RuntimeError("Run the matching noiseless scan first")
                data = poisson_attenuation(saved_data, counts)
            else:
                data = projections(angles, heights, args.geometry)
                if args.geometry == "parallel" and pitch == 1 and views == 240:
                    saved_data = data
            if args.geometry == "parallel":
                image, coverage = reconstruct_parallel(leap, data, angles, heights, z)
            else:
                image = reconstruct_cone(leap, data, angles, heights, pitch, z)
        measured, slice_rmse = metrics(image, truth, z)
        result = {
            "pitch": pitch,
            "advance_mm_per_turn": pitch * HEIGHT,
            "views_per_turn": views + PHASE_OFFSET if pitch else None,
            "turns": float((angles[-1] - angles[0]) / 360) if pitch else 0.5,
            "frames": len(angles),
            "overrun_mm_each_end": float(heights[-1] - OBJECT_HEIGHT / 2) if pitch else None,
            "open_beam_counts": counts,
            "usable_parallel_angle_range_deg": [float(coverage.min()), float(coverage.max())]
            if coverage is not None else None,
            **measured,
            "elapsed_seconds": perf_counter() - started,
        }
        key = name.replace("\n", " ")
        summary["cases"][key] = result
        profiles[f"{key} RMSE"] = slice_rmse
        if coverage is not None:
            profiles[f"{key} coverage degrees"] = coverage
        if index in panels:
            images[name], errors[name] = image, slice_rmse
        if args.geometry == "parallel" and name == "Pitch 1.50\nno overrun":
            end_coverage = coverage
        print(key, json.dumps(result), flush=True)
        (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(args.output / "axial-profiles.npz", **profiles)
    figure(args.output, args.geometry, z, truth, images, errors,
           end_coverage if args.geometry == "parallel" else None)


if __name__ == "__main__":
    main()
