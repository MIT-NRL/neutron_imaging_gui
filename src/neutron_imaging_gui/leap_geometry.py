"""Parallel-beam calibration using LEAP's CPU conjugate-ray metrics."""

from concurrent.futures import CancelledError

import numpy as np
from scipy.optimize import minimize_scalar

from neutron_imaging_tools.reconstruction import create_leap_model


def estimate(handle, angles, pairs, tolerance, settings, progress, cancel):
    height, width = handle.shape[1:]
    if min(height, width) < 8:
        raise ValueError("LEAP calibration requires at least eight detector rows and columns.")
    px = handle.pixel_size_mm
    py = handle.summary.get("pixel_height_mm", px)
    midx, midy = (width - 1) / 2, (height - 1) / 2
    hint = settings.get("center")
    hint = midx if hint is None else float(hint)
    if not np.isfinite(hint) or not 0 <= hint <= width - 1:
        raise ValueError("Set a working center within the prepared detector.")
    bounds = [max(0, int(np.ceil(hint - width / 4))), min(width - 1, int(np.floor(hint + width / 4)))]
    data = np.empty((2, height, width), np.float32)
    model = None
    accepted, rejected = [], []
    midrows = sorted({int(np.floor(midy)), int(np.ceil(midy))})
    warnings = []
    edge_signal = []
    limit = 5.
    # Bound the displacement of either conjugate image for every searched
    # roll. This keeps exactly the same, fully supported pixels in each cost.
    sine, delta_cos = np.sin(np.deg2rad(limit)), 1 - np.cos(np.deg2rad(limit))
    my = int(np.ceil(midy * delta_cos + midx * sine * px / py))
    mx = int(np.ceil(midx * delta_cos + midy * sine * py / px))

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise CancelledError("LEAP geometry estimation canceled")

    for position, (first, second, error) in enumerate(pairs):
        check_cancel()
        for k, index in enumerate((first, second)):
            data[k] = handle.projection(index)
        if not np.isfinite(data).all() or data.min() <= 0:
            raise ValueError("LEAP calibration requires positive, finite transmission; inspect the prepared projections.")
        edge_signal.append(float(np.median(np.abs(data[:, :, [0, -1]] - 1))))
        np.log(data, out=data)
        data *= -1
        phis = np.array([0, (angles[second] - angles[first]) % 360], dtype=np.float32)
        if model is None:
            model = create_leap_model(data, phis, pixel_width=px, pixel_height=py)
        else:
            model.set_angles(phis)
        if any(np.ptp(data[k, row]) < 1e-6 for row in midrows for k in (0, 1)):
            rejected.append([first, second, "Flat central detector profile"])
            continue
        row_centers = []
        for row in midrows:
            model.find_centerCol(data, row, searchBounds=bounds)
            measured = float(model.get_centerCol())
            # LEAP 1.26 treats zero center-search cost as missing. A perfectly
            # matched integral center can therefore return its adjacent column.
            # Verify the complete overlapping profile before restoring it.
            for col in range(max(bounds[0], round(measured) - 1), min(bounds[1], round(measured) + 1) + 1):
                overlap = slice(max(0, 2 * col - width + 1), min(width, 2 * col + 1))
                first_line = data[0, row, overlap]
                if first_line.size >= 8 and np.ptp(first_line) > 1e-6 and np.allclose(
                    first_line, data[1, row, overlap][::-1], rtol=1e-6, atol=1e-7
                ):
                    measured = float(col)
                    break
            row_centers.append(measured)
        center = float(np.mean(row_centers))
        if not bounds[0] < center < bounds[1]:
            rejected.append([first, second, "Center at search boundary"])
            continue
        shift = 2 * (center - midx)
        x0 = mx + int(np.ceil(max(0., -shift)))
        x1 = width - mx - int(np.ceil(max(0., shift)))
        if x1 - x0 < 6 or height - 2 * my < 4:
            rejected.append([first, second, "Insufficient common support across the roll search"])
            continue
        support = np.s_[my : height - my, x0:x1]

        def cost(roll):
            check_cancel()
            difference = model.conjugate_difference(data, alpha=float(roll), centerCol=center)
            view = difference[support]
            return float(np.mean(np.square(view), dtype=np.float64))

        grid = np.linspace(-limit, limit, 11)
        values = np.array([cost(roll) for roll in grid])
        best = int(np.argmin(values))
        if best in (0, len(grid) - 1) or np.ptp(values) <= 1e-15 or not np.isfinite(values).all():
            rejected.append([first, second, "Unresolved minimum inside the ±5° roll search"])
            continue
        fitted = minimize_scalar(cost, bounds=(grid[best - 1], grid[best + 1]), method="bounded",
                                 options={"xatol": .005})
        if fitted.success:
            accepted.append({"indices": [first, second], "opposition_error_deg": error,
                             "center": center, "roll_deg": float(fitted.x), "mean_square": float(fitted.fun)})
        if progress:
            progress((position + 1) / len(pairs), f"LEAP conjugate pair {position + 1} of {len(pairs)}")
    if not accepted:
        reasons = ", ".join(sorted({item[2] for item in rejected}))
        raise ValueError(f"No informative LEAP opposing pair. {reasons}. Check the working center and detector crop.")
    centers = [item["center"] for item in accepted]
    rolls = [item["roll_deg"] for item in accepted]
    if max(edge_signal) > .02:
        warnings.append("Possible object truncation or background mismatch at detector edges.")
    if np.ptp(centers) > 1 or np.ptp(rolls) > .5:
        warnings.append("Opposing pairs disagree by over 1 px in center or 0.5° in roll.")
    if rejected:
        warnings.append(f"{len(rejected)} of {len(pairs)} pairs rejected.")
    center, roll = float(np.median(centers)), float(np.median(rolls))
    return {"center": center, "center_col": center, "roll_deg": roll, "reference_row": midy,
            "rows": [midy] * len(centers), "centers": centers, "tilt_estimated": True,
            "source_shape": list(handle.shape), "estimator": "leap", "pixel_width": px, "pixel_height": py,
            "pair_tolerance_deg": tolerance, "pair_projection_indices": [list(pair[:2]) for pair in pairs],
            "selected_projection_indices": sorted({i for a, b, _ in pairs for i in (a, b)}),
            "pair_measurements": accepted, "rejected_measurements": rejected, "warnings": warnings,
            "coordinate_convention": "zero-based pixel centers",
            "roll_convention": "positive axis slope: rightward with increasing detector row"}
