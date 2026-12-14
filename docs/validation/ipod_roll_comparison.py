"""Compare historical and validated rolls on an existing binned iPod attenuation stage."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from neutron_imaging_tools.reconstruction import create_leap_model, reconstruct_leap_chunk
from neutron_imaging_tools.workflow import StageStore
from neutron_imaging_tools.workflow_runner import _leap_setup


class TrialGroup(dict):
    """Supply the production model builder with an in-memory geometry override."""


def compare(run, stage, output):
    group = StageStore(run / "checkpoints").open_stage(stage, verify_data=True)
    data = np.ascontiguousarray(group["projections"][:])
    angles = group["angles_deg"][:]
    metadata = group.attrs["metadata"]
    geometry = metadata["effective_geometry"]
    if geometry["correction"] != "model" or data.shape != (96, 284, 284):
        raise ValueError("Use the 16×16, 96-view iPod modeled-roll stage from the audit.")
    rows = [50, 142, 235]
    rolls = [-4.9, 0.0, 0.3994]
    images = []
    inputs = TrialGroup(projections=data, angles_deg=angles)
    for roll in rolls:
        geometry_for_run = {**geometry, "roll_deg": roll}
        inputs.attrs = {"metadata": {**metadata, "effective_geometry": geometry_for_run}}
        model, _ = _leap_setup({}, run, inputs)
        images.append([reconstruct_leap_chunk(model, data, slice_start=z, chunk_size=1,
                       pad_each=4).recon_core[0].copy() for z in rows])
    assert np.isfinite(images).all()
    lo, hi = np.percentile(images, [2, 99.5])
    fig, axes = plt.subplots(3, 3, figsize=(9, 8.6), layout="constrained")
    for i, roll in enumerate(rolls):
        for j, row in enumerate(rows):
            ax = axes[i, j]
            img = ax.imshow(images[i][j], cmap="gray", vmin=lo, vmax=hi, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"Prepared row {row}")
            if j == 0:
                ax.set_ylabel(f"Roll {roll:+.4g}°")
    fig.colorbar(img, ax=axes, shrink=0.70, label="Attenuation (mm⁻¹)")
    fig.suptitle(f"iPod roll comparison • 16×16 binning • fixed center {geometry['center']:.3f} px")
    fig.savefig(output, dpi=150)
    plt.close(fig)

    # Score the same native conjugate differences with and without one missing
    # detector sample. Only a local copy is altered for this sensitivity check.
    model = create_leap_model(data, angles, pixel_width=geometry["pixel_size_mm"],
                              pixel_height=geometry["pixel_height_mm"], center_col=geometry["center"])
    # Supply the whole scan so LEAP uses its normal conjugate-view interpolation.
    trial_angles = np.linspace(-4.9, 4.9, 99)
    for case in ("finite", "one missing detector pixel"):
        if case.startswith("one"):
            data[:, 80, 80] = np.nan
        full, finite_only = [], []
        for roll in trial_angles:
            difference = model.conjugate_difference(data, alpha=float(roll), centerCol=geometry["center"])
            interior = difference[24:-24, 24:-24]
            full.append(np.mean(interior**2))
            finite_only.append(np.nanmean(interior**2))
        print(case, "finite trial scores", np.isfinite(full).sum(), "of", len(full),
              "finite-pixel best roll", trial_angles[np.argmin(finite_only)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("stage")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.run, args.stage, args.output)
