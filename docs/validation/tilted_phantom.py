"""Evaluate the production reconstruction paths against analytic parallel-beam TIFFs.

Usage from the checkout: PYTHONPATH=src python docs/validation/tilted_phantom.py OUTPUT
The output directory must be new. Install the normal GPU and plotting dependencies.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from neutron_imaging_tools.workflow import default_recipe

from neutron_imaging_gui.live_backend import prepare_dataset, reconstruct_preview

N, H, W = 180, 96, 192
PX, PY = 0.10, 0.12
CENTER, ROLL = 99.25, 4.0
ROW = 76


def radii(z):
    return 52 + 0.10 * z, 13 + 0.045 * z


def material(z):
    return 0.035, 0.018 + 0.003 * np.sin(z / 9)


def reference(shape, z):
    y, x = np.indices(shape, dtype=float) - (np.array(shape)[:, None, None] - 1) / 2
    r1, r2 = radii(z)
    a, b = material(z)
    return a * (x * x + y * y <= r1 * r1) + b * ((x - 19) ** 2 + (y + 12) ** 2 <= r2 * r2)


def write_data(output):
    tiffs = output / "inputs"
    tiffs.mkdir()
    v, u = np.indices((H, W), dtype=float)
    a = np.deg2rad(ROLL)
    # Rotate detector coordinates into horizontal distance from the rotation
    # axis and height along that axis. Distances account for unequal pitches.
    x = np.cos(a) * (u - CENTER) - np.sin(a) * (v - (H - 1) / 2) * PY / PX
    z = np.cos(a) * (v - (H - 1) / 2) + np.sin(a) * (u - CENTER) * PX / PY
    r1, r2 = radii(z)
    mu1, mu2 = material(z)
    recipe = default_recipe()
    paths = []
    for i, phi in enumerate(np.deg2rad(np.arange(N) * 360 / N)):
        dx = x - 19 * np.cos(phi) + 12 * np.sin(phi)
        attenuation = (
            2
            * PX
            * (
                mu1 * np.sqrt(np.maximum(0, r1 * r1 - x * x))
                + mu2 * np.sqrt(np.maximum(0, r2 * r2 - dx * dx))
            )
        )
        path = tiffs / f"view_{i:04}.tif"
        tifffile.imwrite(
            path,
            (125 + 24000 * np.exp(-attenuation)).astype("float32"),
            description=f"RotationAngle: {i * 360 / N}",
        )
        paths.append(str(path))
    for name, value in (("white", 24125), ("dark", 125)):
        tifffile.imwrite(tiffs / f"{name}.tif", np.full((H, W), value, np.float32))
    recipe["input"].update(
        projection_files=paths,
        white_files=[str(tiffs / "white.tif")],
        dark_files=[str(tiffs / "dark.tif")],
    )
    recipe["preparation"]["reference_method"] = "mean"
    recipe["execution"].update(cpus=4, memory_gb=6, gpus=1)
    recipe["geometry"].update(center=CENTER, roll_deg=ROLL, pixel_size_mm=PX, pixel_height_mm=PY)
    recipe["output"]["directory"] = str(output)
    prepare_dataset(recipe, output)
    return recipe


def compare(output, recipe):
    imgs, truth, results = {}, {}, {}
    cases = [
        ("Center at midpoint", (W - 1) / 2, 0.0, "model", "FBP"),
        ("Center only", CENTER, 0.0, "model", "FBP"),
        ("Model roll", CENTER, ROLL, "model", "FBP"),
        ("Resample roll", CENTER, ROLL, "resample", "FBP"),
    ]
    cases += [
        (method, CENTER, ROLL, "model", method)
        for method in ["RWLS", "RWLS + TV", "SIRT", "MLTR", "ASDPOCS"]
    ]
    for label, c, r, correction, method in cases:
        run = deepcopy(recipe)
        run["geometry"].update(center=c, roll_deg=r, correction=correction)
        run["reconstruction"].update(method=method, num_iter=3, pad_each=4)
        if method == "RWLS + TV":
            run["reconstruction"]["regularization"] = {"beta": 0.01, "delta": 0.01}
        result = reconstruct_preview(output, run, [ROW])
        img = np.asarray(result["images"][0])
        assert np.isfinite(img).all()
        expected = reference(img.shape, ROW - (H - 1) / 2)
        # Fixed central 128 x 128 field for comparisons across deskewed FOVs.
        offset = (np.array(img.shape) - 128) // 2
        cut = tuple(slice(v, v + 128) for v in offset)
        imgs[label], truth[label] = img[cut], expected[cut]
        d = imgs[label] - truth[label]
        results[label] = {
            "rmse_mm_inverse": float(np.sqrt((d * d).mean())),
            "bulk_median_mm_inverse": float(np.median(imgs[label][truth[label] == 0.035])),
            "output_shape": list(img.shape),
            "mean_abs_error_mm_inverse": float(np.abs(d).mean()),
        }
        print(label, results[label], flush=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(output / "slices.npz", **imgs)
    for methods, name in (
        ([c[0] for c in cases[:4]], "tilt-correction"),
        (["Model roll"] + [c[0] for c in cases[4:]], "leap-methods"),
    ):
        n = len(methods)
        fig, axes = plt.subplots(2, n + 1, figsize=(2.45 * (n + 1), 5), layout="constrained")
        axes[0, 0].imshow(truth[methods[0]], vmin=0, vmax=0.058, cmap="gray", origin="lower")
        axes[0, 0].set_title("Analytic truth")
        axes[1, 0].axis("off")
        axes[1, 0].text(
            0.02,
            0.52,
            "Residual = image − truth\n\nRMSE uses the shared\n128 × 128 field.",
            transform=axes[1, 0].transAxes,
            va="center",
            fontsize=10,
        )
        for col, key in enumerate(methods, 1):
            im = axes[0, col].imshow(imgs[key], vmin=0, vmax=0.058, cmap="gray", origin="lower")
            axes[0, col].set_title("FBP" if key == "Model roll" and name == "leap-methods" else key)
            err = axes[1, col].imshow(
                imgs[key] - truth[key], vmin=-0.012, vmax=0.012, cmap="RdBu_r", origin="lower"
            )
            axes[1, col].set_xlabel(f"RMSE {results[key]['rmse_mm_inverse']:.4f}")
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(im, ax=axes[0, :], label="Attenuation (mm⁻¹)", shrink=0.78)
        fig.colorbar(err, ax=axes[1, :], label="Residual (mm⁻¹)", shrink=0.78)
        fig.suptitle(
            (
                "Detector roll correction"
                if name == "tilt-correction"
                else "LEAP reconstructions with modeled roll"
            )
            + "   |   4° phantom, row 76",
            fontsize=15,
        )
        fig.savefig(output / (name + ".png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    dst = parser.parse_args().output.expanduser().resolve()
    dst.mkdir(parents=True)
    compare(dst, write_data(dst))
