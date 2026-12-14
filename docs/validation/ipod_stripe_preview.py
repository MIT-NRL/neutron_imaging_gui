"""Generate a read-only iPod stripe comparison from the binned audit checkpoint."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from neutron_imaging_tools.workflow import load_recipe

from neutron_imaging_gui.live_backend import open_dataset
from neutron_imaging_gui.stripe_preview import compare_stripes


def compare(run, recipe_path, destination):
    recipe = load_recipe(recipe_path)
    dataset = open_dataset(run)
    normalized = dataset.stage("normalized")["projections"]
    candidates = (
        ("Vo · combined", {"la_size": 21, "sm_size": 7}),
        ("BM3D · streak", {"sigma_random": 0.08}),
    )
    rows_read = []

    def read_rows(start, stop):
        rows_read.append((start, stop))
        return normalized[:, start:stop, :]

    comparisons = [
        compare_stripes(
            {
                "shape": dataset.shape,
                "row": 50,
                "reconstruct": True,
                "baseline": ("None", {}),
                "candidate": candidate,
                "memory_bytes": 2 * 1024**3,
            },
            read_rows,
            reconstruction_recipe=recipe,
            angles_deg=dataset.angles_deg,
        )
        for candidate in candidates
    ]
    baseline = comparisons[0]["baseline"]
    np.testing.assert_array_equal(baseline["slice"], comparisons[1]["baseline"]["slice"])
    results = [baseline, *(comparison["candidate"] for comparison in comparisons)]
    labels = ("Unfiltered", "Vo combined · windows 21/7", "BM3D streak · sigma 0.08")
    fig, layout = plt.subplots(
        4, 3, figsize=(11, 11), layout="constrained", gridspec_kw={"height_ratios": [1, 2, 2, 0.55]}
    )
    for key, axes, units in (
        ("sinogram", layout[0], "Transmission"),
        ("slice", layout[1], "Attenuation (mm⁻¹)"),
    ):
        low, high = np.percentile(baseline[key], (1, 99))
        for column, (ax, result, label) in enumerate(zip(axes, results, labels)):
            image = ax.imshow(
                result[key],
                cmap="gray",
                vmin=low,
                vmax=high,
                aspect="auto" if key == "sinogram" else "equal",
            )
            if key == "sinogram":
                ax.set_title(label)
            if column == 0:
                ax.set_ylabel("All 96 angles" if key == "sinogram" else "FBP slice")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(image, ax=axes, label=units, shrink=0.7)
    residuals = [result["slice"] - baseline["slice"] for result in results]
    bound = max(np.percentile(np.abs(residuals[1:]), 98), 1e-6)
    for column, (ax, residual) in enumerate(zip(layout[2], residuals)):
        image = ax.imshow(residual, cmap="RdBu_r", vmin=-bound, vmax=bound)
        if column == 0:
            ax.set_ylabel("Slice minus unfiltered")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=layout[2], label="Attenuation change (mm⁻¹)", shrink=0.7)
    for column, (ax, result) in enumerate(zip(layout[3], results)):
        metrics = result["metrics"]
        ax.plot(metrics["column_residual"], color="#316587", lw=0.6)
        ax.set_ylim(-0.04, 0.04)
        ax.set_xlabel("Prepared detector column")
        ax.set_title(f"Column residual RMS {metrics['stripe_indicator']:.4g}", fontsize=9)
        if column == 0:
            ax.set_ylabel("Transmission")
    fig.suptitle(
        "Binned iPod stripe preview • prepared row 50 · fixed center and modeled roll", fontsize=13
    )
    fig.savefig(destination, dpi=135)
    report = {
        label: {key: value for key, value in result["metrics"].items() if key != "column_residual"}
        for label, result in zip(labels, results)
    }
    print(json.dumps({"rows_read": rows_read, "metrics": report}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen_recipe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.run, args.frozen_recipe, args.output)
