"""Bounded center sweep and isolated CPU inference with the Argonne tomo-center model."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MODEL_NAME = "datav2_518_full_finetune_v2.pt"
MODEL_SHA256 = "0cb37f85a3921fdfeb329463702dbb2e09e0612d423e548f137902bea1c06163"


def model_directory():
    default = Path.home() / ".local" / "share" / "neutron-imaging-gui" / "tomo-center"
    return Path(os.environ.get("NIG_TOMO_CENTER_DIR", default)).expanduser()


def available():
    directory = model_directory()
    return (
        (directory / MODEL_NAME).is_file()
        and importlib.util.find_spec("torch") is not None
        and all(
            (directory / "python" / name / "__init__.py").is_file()
            or importlib.util.find_spec(name) is not None
            for name in ("tomo_center", "einops")
        )
    )


def half_turn_indices(angles):
    """Select evenly spaced projections over one half turn in acquisition order."""
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim != 1 or angles.size < 3 or not np.isfinite(angles).all():
        raise ValueError("The learned center sweep requires measured angles from a half-turn scan.")
    delta = np.diff(angles)
    step = np.median(delta)
    if step == 0 or not np.allclose(delta, step, rtol=0.05, atol=0.01):
        raise ValueError("The learned center sweep requires approximately uniform angular spacing.")
    distance = (angles - angles[0]) * np.sign(step)
    if distance[-1] + 1.1 * abs(step) < 180:
        raise ValueError("The learned center sweep needs approximately 180° of coverage.")
    half = np.flatnonzero(distance < 180 - abs(step) * 0.1)
    if len(half) < 3:
        raise ValueError("The learned center sweep needs at least three distinct half-turn views.")
    return half[:: max(1, int(np.ceil(len(half) / 360)))]


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError("Learned center estimation canceled")


def _infer(images, centers, window, threads, cancel):
    directory = model_directory()
    weights = directory / MODEL_NAME
    if not available():
        raise ValueError("Install the Argonne tomo-center model and optional inference packages.")
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            _check_cancel(cancel)
            digest.update(chunk)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError(
            "The learned center checkpoint differs from the tested Argonne v2 weights."
        )
    with tempfile.TemporaryDirectory(prefix="nig-center-") as temporary:
        root = Path(temporary)
        np.save(root / "images.npy", images)
        (root / "request.json").write_text(json.dumps({"centers": centers, "window": window}))
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES="",
            TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
            OPENBLAS_NUM_THREADS=str(threads),
            OMP_NUM_THREADS=str(threads),
            MKL_NUM_THREADS=str(threads),
        )
        package_path = str(directory / "python")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (package_path, env.get("PYTHONPATH"))))
        with (root / "worker.log").open("w+") as log:
            worker = subprocess.Popen(
                [sys.executable, __file__, str(root), str(weights)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                while worker.poll() is None:
                    _check_cancel(cancel)
                    try:
                        worker.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
            if worker.returncode:
                log.seek(0)
                raise RuntimeError(f"Tomo-center inference failed: {log.read()[-1800:]}")
        return json.loads((root / "result.json").read_text())


def estimate(handle, settings, progress=None, cancel=None):
    from neutron_imaging_tools.preparation_memory import GIB, preparation_available_bytes

    budget_gb = settings.get("memory_gb", 3)
    if budget_gb < 3:
        raise ValueError("Allow at least 3 GiB of local memory for learned center inference.")
    # The worker loads about 1 GiB of weights and a separate model, plus
    # PyTorch and inference buffers. The parent holds the candidate slices.
    available = preparation_available_bytes(budget_gb)
    if available < 2.5 * GIB:
        raise MemoryError(
            "Learned center inference needs about 2.5 GiB of additional RAM with "
            f"{available / GIB:.2f} GiB available. Allocate more local RAM."
        )

    from scipy.ndimage import shift
    from skimage.transform import iradon

    angle_count, height, width = handle.shape
    indices = half_turn_indices(handle.angles_deg)
    angles = np.asarray(handle.angles_deg)[indices]
    mid = (height - 1) / 2
    rows = sorted({int(np.floor(mid)), int(np.ceil(mid))})
    factor = int(np.ceil(width / 1024))
    size = width // factor
    window = min(518, 14 * ((size - 1) // 14))
    if window < 14:
        raise ValueError("Learned center inference needs at least 15 prepared detector columns.")
    sino = np.zeros((size, len(indices)), dtype=np.float32)
    # Read only the selected angles from the prepared store. Bound each input
    # block as well as the binned sinogram on very wide detectors.
    stride = int(indices[1] - indices[0])
    block_angles = max(1, (32 << 20) // (width * np.dtype(np.float32).itemsize))
    for row in rows:
        for first in range(0, len(indices), block_angles):
            _check_cancel(cancel)
            block = indices[first : first + block_angles]
            views = slice(int(block[0]), int(block[-1]) + 1, stride)
            transmission = handle.sinogram(row, projection_slice=views)[:, : size * factor]
            averaged = transmission.reshape(len(block), size, factor).mean(axis=-1)
            if not np.isfinite(averaged).all() or np.any(averaged <= 0):
                raise ValueError(
                    "Learned center FBP needs finite, positive transmission on the central row."
                )
            sino[:, first : first + len(block)] -= np.log(averaged).T / len(rows)
    hint = float(settings["center"])
    centers = [hint + factor * k for k in range(-4, 5) if 0 <= hint + factor * k <= width - 1]
    if len(centers) < 3:
        raise ValueError("Place the working center inside the detector before the learned sweep.")
    images = np.empty((len(centers), size, size), dtype=np.float32)
    for index, center in enumerate(centers):
        _check_cancel(cancel)
        if progress:
            progress(0.65 * index / len(centers), f"FBP candidate {center:g} px")
        binned_center = (center - (factor - 1) / 2) / factor
        centered = shift(sino, (size // 2 - binned_center, 0), order=1, mode="constant")
        images[index] = iradon(centered, theta=angles, output_size=size, circle=True)
    if np.ptp(images) <= 1e-7:
        raise ValueError("The candidate slices contain too little contrast for a learned score.")
    if progress:
        progress(0.7, "Scoring candidate reconstructions with Argonne tomo-center on CPU")
    inference = _infer(images, centers, window, max(1, int(settings.get("ncore", 1))), cancel)
    scores = np.asarray(inference["scores"], dtype=np.float64)
    if scores.shape != (len(centers),) or not np.isfinite(scores).all() or np.ptp(scores) < 1e-6:
        raise ValueError("Tomo-center could not distinguish the candidate centers.")
    winner = int(np.argmax(scores))
    warnings = ["Center-only estimate from central-row FBP. Working detector roll is retained."]
    if winner in (0, len(centers) - 1):
        warnings.append("Peak at sweep boundary. Recenter the sweep and repeat before adoption.")
    if len(indices) < 64:
        warnings.append("Sparse half-turn. Inspect reconstructed slice quality before adoption.")
    return {
        "method": "learned",
        "center": centers[winner],
        "center_col": centers[winner],
        "reference_row": mid,
        "roll_deg": settings.get("roll", 0.0),
        "tilt_estimated": False,
        "source_shape": [angle_count, height, width],
        "sinogram_rows": rows,
        "selected_projection_indices": indices.tolist(),
        "candidate_centers": centers,
        "candidate_scores": scores.tolist(),
        "model_sha256": MODEL_SHA256,
        "detector_bin": factor,
        "window_size": window,
        "num_windows": 3,
        "seed": 10,
        "package_versions": inference["versions"],
        "warnings": warnings,
    }


def _worker(root, weights):
    from importlib.metadata import version

    from tomo_center.ai.inference import inference_pipeline

    request = json.loads((root / "request.json").read_text())
    args = SimpleNamespace(
        infer_use_8bits=False,
        infer_downsample_factor=[1],
        infer_num_windows=[3],
        infer_window_size=[request["window"]],
        infer_seed_number=10,
        infer_model_path=str(weights),
        infer_save_intermediate_data=False,
    )
    result = inference_pipeline(
        args, np.load(root / "images.npy", mmap_mode="r"), request["centers"], str(root)
    )
    payload = {
        "scores": np.asarray(result["scores"]).tolist(),
        "versions": {n: version(n) for n in ("tomo-center", "torch", "einops", "numpy")},
    }
    (root / "result.json").write_text(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), Path(sys.argv[2]))
