"""Regenerate the signed-center sweeps and stripe phantom figures and measurements."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from neutron_imaging_tools.advanced import preprocess_projections
from scipy.ndimage import shift
from skimage.data import shepp_logan_phantom
from skimage.draw import disk
from skimage.transform import iradon, radon, resize

from neutron_imaging_gui.learned_center import estimate

outdir = Path(__file__).resolve().parents[1] / "figures"


def rms(d):
    return float(np.sqrt(np.mean(np.square(d, dtype=np.float64))))


def stripe_phantom():
    p = resize(shepp_logan_phantom(), (192, 192), anti_aliasing=True)
    theta = np.arange(180)
    s = radon(p, theta, circle=True).T
    clean = np.exp(-s / 75).astype(np.float32)
    bad = clean.copy()
    bad[:, 58] *= 0.89
    bad[:, 72:75] *= 1.05
    bad[25:139, 136] *= 0.90
    mask = np.hypot(*np.ogrid[-96:96, -96:96]) < 80
    good = np.ones_like(bad, dtype=bool)
    good[:, 58] = False
    good[:, 72:75] = False
    good[25:139, 136] = False
    return clean, bad, theta, mask, good


def rings():
    clean, bad, theta, mask, good = stripe_phantom()

    def recon(t):
        return iradon(-np.log(t).T, theta, circle=True)

    rc = recon(clean)
    cases = [
        ("Uncorrected", "none", {}),
        ("Vo combined", "vo", {"ncore": 1}),
        ("Vo tuned¹", "vo", {"ncore": 1, "la_size": 21, "sm_size": 7}),
        ("Sorting", "sorting", {}),
        ("Fourier-wavelet", "fourier_wavelet", {}),
        ("BM3D streak", "bm3d", {"mode": "streak", "sigma_random": 0.08, "multiscale": False}),
        ("BM3D multiscale", "bm3d", {"mode": "streak", "sigma_random": 0.08, "multiscale": True}),
        ("Fourier-SVD", "fourier_svd", {}),
    ]
    metrics = []
    samples = []
    for label, method, args in cases:
        a, _ = preprocess_projections(bad[:, None, :], {"ring_method": method, "ring_params": args})
        a = a[:, 0, :]
        rec = recon(a)
        metrics.append(
            {
                "name": label,
                "method": method,
                "params": args,
                "sinogram_rmse": rms(a - clean),
                "fbp_rmse": rms((rec - rc)[mask]),
                "unaffected_rmse": rms((clean - a)[good]),
                "affected_rmse": rms((clean - a)[~good]),
            }
        )
        samples.append((a, rec))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11, 7.5), layout="constrained")
    g = fig.add_gridspec(2, 4, height_ratios=[1, 1.32])

    def show(ax, img, title, kwargs):
        ax.imshow(img, **kwargs)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()

    for i, (img, title, kwargs) in enumerate(
        [
            (clean, "Known clean transmission", {"cmap": "gray", "vmin": 0.52, "vmax": 1}),
            (bad, "With injected gain stripes", {"cmap": "gray", "vmin": 0.52, "vmax": 1}),
            (
                samples[0][1] - rc,
                "Uncorrected FBP error",
                {"cmap": "RdBu_r", "vmin": -0.002, "vmax": 0.002},
            ),
            (
                samples[3][1] - rc,
                "FBP error after sorting",
                {"cmap": "RdBu_r", "vmin": -0.002, "vmax": 0.002},
            ),
        ]
    ):
        show(fig.add_subplot(g[0, i]), img, title, kwargs)
    for ax, key, title, scale in [
        (fig.add_subplot(g[1, :2]), "sinogram_rmse", "Transmission RMSE", 1000),
        (fig.add_subplot(g[1, 2:]), "fbp_rmse", "Reconstruction RMSE inside disk", 1000),
    ]:
        names = [d["name"] for d in metrics]
        vals = [d[key] * scale for d in metrics]
        y = np.arange(len(vals))
        ax.barh(
            y,
            vals,
            color=[
                "#adb5bd",
                "#b6673c",
                "#b6673c",
                "#167168",
                "#3a668c",
                "#3a668c",
                "#3a668c",
                "#65727d",
            ],
        )
        ax.axvline(vals[0], color="#555", ls="--", lw=1)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("RMSE × 1,000  (lower is better)")
        ax.set_xlim(0, max(vals) * 1.2)
        ax.grid(axis="x", alpha=0.18)
        for yi, v in zip(y, vals):
            ax.text(v + max(vals) * 0.013, yi, f"{v:.2f}", va="center", fontsize=8)
    fig.suptitle("Stripes on a known phantom • 180 views, 192 detector columns", fontsize=15)
    fig.savefig(outdir / "rings-phantom.png", dpi=165)
    plt.close(fig)
    (outdir / "rings-phantom.json").write_text(json.dumps(metrics, indent=2) + "\n")


def ring_chains():
    clean, striped, theta, mask, _ = stripe_phantom()
    reference = iradon(-np.log(clean).T, theta, circle=True)
    y, x = np.ogrid[-96:96, -96:96]
    radii = np.hypot(y, x)[mask].astype(int)
    counts = np.bincount(radii)
    methods = {
        "Vo 21/7": ("vo", {"ncore": 1, "la_size": 21, "sm_size": 7}),
        "Vo 61/21": ("vo", {"ncore": 1, "la_size": 61, "sm_size": 21}),
        "Streak": ("bm3d", {"mode": "streak", "multiscale": False, "sigma_random": 0.08}),
        "Multiscale": ("bm3d", {"mode": "streak", "multiscale": True, "sigma_random": 0.08}),
    }
    cases = [(), *((name,) for name in methods)]
    for vo in ("Vo 21/7", "Vo 61/21"):
        for bm in ("Streak", "Multiscale"):
            cases.extend([(vo, bm), (bm, vo)])
    noisy = np.random.default_rng(47).poisson(4000 * striped).astype(np.float32) / 4000
    metrics = {}
    plotted = [(), ("Vo 21/7",), ("Streak",), ("Vo 21/7", "Streak"),
               ("Multiscale",), ("Multiscale", "Vo 21/7")]
    fig, axes = plt.subplots(3, len(plotted), figsize=(15, 7.5), layout="constrained")
    for row, (label, input_array) in enumerate((
        ("Clean", clean), ("Stripes", striped), ("Stripes + shot noise", noisy)
    )):
        outputs = {(): input_array}
        metrics[label] = {}
        for chain in cases:
            name = " → ".join(chain) or "Uncorrected"
            if chain:
                method, params = methods[chain[-1]]
                a, _ = preprocess_projections(outputs[chain[:-1]][:, None, :],
                                              {"ring_method": method, "ring_params": params})
                outputs[chain] = a[:, 0, :]
            residual = iradon(-np.log(outputs[chain]).T, theta, circle=True) - reference
            # Azimuthal averaging isolates radially coherent reconstruction changes.
            profile = np.bincount(radii, weights=residual[mask]) / counts
            metrics[label][name] = {"fbp_rmse": rms(residual[mask]), "radial_profile_rms": rms(profile)}
            if chain in plotted:
                col = plotted.index(chain)
                ax = axes[row, col]
                im = ax.imshow(residual, cmap="RdBu_r", vmin=-0.002, vmax=0.002)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(name)
                if col == 0:
                    ax.set_ylabel(label)
                ax.set_xlabel(f"RMSE × 1000: {1000 * metrics[label][name]['fbp_rmse']:.2f}")
    fig.colorbar(im, ax=axes, label="Reconstruction minus clean FBP", shrink=0.7)
    fig.savefig(outdir / "vo-bm3d-chains.png", dpi=150)
    plt.close(fig)
    (outdir / "vo-bm3d-chains.json").write_text(json.dumps(metrics, indent=2) + "\n")


def learned():
    n = 544
    theta = np.arange(180, dtype=float)
    shapes = []
    p = resize(shepp_logan_phantom(), (n, n), anti_aliasing=True)
    rng = np.random.default_rng(40)
    for i in range(700):
        y, x = rng.normal(272, 110, 2)
        if (y - 272) ** 2 + (x - 272) ** 2 < 200**2:
            rr, cc = disk((y, x), rng.uniform(1.3, 7), shape=p.shape)
            p[rr, cc] += rng.uniform(-0.08, 0.2)
    shapes.append(("Textured ellipses", p, 3.0))
    p = np.zeros((n, n))
    for y, x, r, v in [
        (245, 272, 144, 0.25),
        (222, 237, 48, -0.17),
        (272, 317, 33, 0.30),
        (320, 260, 18, -0.2),
        (312, 210, 15, 0.24),
    ]:
        rr, cc = disk((y, x), r, shape=p.shape)
        p[rr, cc] += v
    shapes.append(("Perforated disk", p, -2.5))
    p = np.zeros((n, n))
    rr, cc = disk((265, 272), 112, shape=p.shape)
    p[rr, cc] = 0.08
    rr, cc = disk((265, 272), 70, shape=p.shape)
    p[rr, cc] = 0.0799
    shapes.append(("Low-texture disk", p, 1.5))
    fig, axes = plt.subplots(
        2, 3, figsize=(10.6, 5.7), gridspec_kw={"height_ratios": [1, 1.1]}, layout="constrained"
    )
    records = []
    for j, (name, p, delta) in enumerate(shapes):
        truth = n // 2 + delta
        s = shift(
            radon(p, theta, circle=True).T.astype(np.float32), (0, delta), order=1, mode="constant"
        )
        transmission = np.exp(-s / 160).astype(np.float32)
        handle = SimpleNamespace(
            shape=(len(theta), 3, n),
            angles_deg=theta,
            sinogram=lambda row, projection_slice, data=transmission: data[projection_slice],
        )
        result = estimate(handle, {"center": n // 2, "roll": 0.0, "ncore": 2, "memory_gb": 8})
        result.update(phantom=name, truth=truth, error=result["center"] - truth)
        records.append(result)
        print(name, truth, result["center"], result["candidate_scores"], flush=True)
        ax = axes[0, j]
        ax.imshow(p, cmap="gray")
        ax.axis("off")
        ax.set_title(name)
        ax = axes[1, j]
        ax.plot(
            result["candidate_centers"],
            result["candidate_scores"],
            "o-",
            color="#167168",
            ms=4,
            label="Model score",
        )
        ax.axvline(truth, color="#9a4b2f", lw=1.5, ls="--", label="True center")
        ax.set_ylim(-0.04, 1.04)
        ax.set_xlabel("Candidate center (prepared px)")
        ax.set_title(f"Picked {result['center']:g} px  ·  truth {truth:g} px", fontsize=10)
        if j == 0:
            ax.set_ylabel("Model score")
            ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Learned center sweep • same starting point for three synthetic objects", fontsize=14
    )
    fig.savefig(outdir / "learned-center-sweeps.png", dpi=165)
    plt.close(fig)
    (outdir / "learned-center-sweeps.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("rings", "ring-chains", "learned"))
    args = parser.parse_args()
    outdir.mkdir(exist_ok=True)
    if args.experiment == "rings":
        rings()
    elif args.experiment == "ring-chains":
        ring_chains()
    else:
        learned()
