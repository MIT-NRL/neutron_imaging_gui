"""Run the GUI preparation backend on TIFFs with known transmission and exposure drift."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from neutron_imaging_tools.workflow import StageStore, default_recipe
from neutron_imaging_tools.workflow_runner import attenuation_stage

from neutron_imaging_gui.live_backend import prepare_dataset


def make_inputs(root):
    inputs = root / "inputs"
    inputs.mkdir()
    rng = np.random.default_rng(47)
    row, col = np.indices((80, 128))
    dark = 60 + 0.1 * col
    beam = 3200 + 6 * row + 450 * np.cos(col / 28)
    recipe = default_recipe()
    for role, image in (("white", beam + dark), ("dark", dark)):
        paths = []
        for index, offset in enumerate((-2, 0, 2)):
            path = inputs / f"{role}-{index}.tif"
            tifffile.imwrite(path, np.float32(image + offset))
            paths.append(str(path))
        recipe["input"][role + "_files"] = paths
    truths, raw_paths = [], []
    angles = np.arange(18) * 20.0
    for index, theta in enumerate(np.deg2rad(angles)):
        center = 67 + 7 * np.cos(theta)
        radius = 32 + 0.07 * row
        thickness = np.sqrt(np.maximum(0, radius**2 - (col - center) ** 2))
        inclusion = ((col - center - 5 * np.sin(theta)) / 8) ** 2 + ((row - 42) / 16) ** 2
        truth = np.exp(-0.016 * thickness - 0.12 * (inclusion < 1))
        dose = 1 + 0.18 * np.cos(theta)
        raw = rng.poisson(dose * beam * truth).astype(float) + dark
        raw[18, 43] += 6000
        raw[36, 85] += 6000
        path = inputs / f"projection-{index:03d}.tif"
        tifffile.imwrite(path, np.float32(raw))
        truths.append(truth)
        raw_paths.append(str(path))
    recipe["input"].update(projection_files=raw_paths, angles_deg=angles.tolist())
    recipe["preparation"].update(reference_method="mean", ring_method="none")
    recipe["geometry"]["center"] = 63.5
    recipe["execution"].update(cpus=2, memory_gb=3)
    return recipe, np.array(truths)


def benchmark(root):
    recipe, truth = make_inputs(root)
    image = truth[0]
    cases = [
        ("Flat / dark", False, False, "none"),
        ("Count filter", True, False, "none"),
        ("Dose ROI", True, True, "none"),
        ("Bilateral", True, True, "bilateral"),
        ("Non-local means", True, True, "nlm"),
    ]
    fig, axes = plt.subplots(2, len(cases) + 1, figsize=(15, 5.2), layout="constrained")
    axes[0, 0].imshow(image, vmin=0.45, vmax=1.2, cmap="gray")
    axes[0, 0].set_title("Ideal transmission")
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.02, 0.55, "First view at +18% dose\n\nRMSE below uses all\n18 views.", va="center"
    )
    results = {}
    for column, (label, filter_counts, dose, denoiser) in enumerate(cases, 1):
        run = deepcopy(recipe)
        options = run["preparation"]
        options["outliers"].update(enabled=filter_counts, dif=1000, size=3, backend="scipy")
        options.update(dose_roi=[4, 76, 1, 12] if dose else None, denoise=denoiser)
        directory = root / ("case-" + str(column))
        prepare_dataset(run, directory)
        processed = StageStore(directory / "checkpoints").open_stage(
            "preprocessed", verify_data=True
        )
        output = processed["projections"][:]
        residual = output - truth
        actual_log = attenuation_stage(run, directory)["projections"][:]
        np.testing.assert_allclose(actual_log, -np.log(output), atol=1e-6)
        results[label] = {
            "rmse_transmission": float(np.sqrt(np.mean(residual**2))),
            "mean_open_beam_first_view": float(np.mean(output[0, 4:76, 1:12])),
        }
        gray = axes[0, column].imshow(output[0], cmap="gray", vmin=0.45, vmax=1.2)
        axes[0, column].set_title(label)
        error = axes[1, column].imshow(residual[0], cmap="RdBu_r", vmin=-0.2, vmax=0.2)
        axes[1, column].set_xlabel(f"RMSE {results[label]['rmse_transmission']:.4f}")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(gray, ax=axes[0, :], label="Transmission", shrink=0.78)
    fig.colorbar(error, ax=axes[1, :], label="Output − truth", shrink=0.78)
    fig.suptitle(
        "TIFF calibration, open-beam dose correction and projection denoising", fontsize=15
    )
    fig.savefig(root / "preparation-phantom.png", dpi=145)
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for TIFFs, checkpoints and figure")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    benchmark(output)
