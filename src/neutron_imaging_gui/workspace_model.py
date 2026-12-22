"""Illustrative demo images and JSON workspace metadata, not scientific checkpoints.

No reconstruction or cluster work is performed here. Demo geometry and artifacts
are deliberately synthetic and are intended only to make the interface explorable.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

TOMOGRAPHY_STAGES = ("Dataset", "Prepare", "Geometry", "Trials", "Run", "Postprocess", "Results")
SESSION_SCHEMA = "neutron-imaging-gui/workspace-session-v1"
GPU_VO_LABEL = "Vo · combined (GPU)"
STRIPE_METHODS = (
    "None",
    "Vo · combined",
    GPU_VO_LABEL,
    "Sorting",
    "Fourier-wavelet",
    "BM3D · streak",
    "BM3D · multiscale",
    "Fourier-SVD",
)
GPU_BM3D_LABEL = "BM3D · GPU"
DENOISE_CODES = {
    "None": "none", "Bilateral": "bilateral", "Non-local means": "nlm",
    "BM3D · generic": "bm3d_cpu", GPU_BM3D_LABEL: "bm3d_gpu", "Median": "median",
}
DENOISE_METHODS = tuple(DENOISE_CODES)


def number_reconstruction_variants(session):
    """Assign stable numbers to legacy saved variants and return the next number."""
    trials = session["trials"]
    if session["demo"]:
        return 1
    saved_next = session.get("next_reconstruction_variant", 1)
    next_number = saved_next if type(saved_next) is int and saved_next > 0 else 1
    assigned = [trial.get("variant_number") for trial in trials]
    next_number = max(next_number, 1 + max((n for n in assigned if type(n) is int), default=0))
    numbers = set()
    for trial in trials:
        number = trial.get("variant_number")
        if type(number) is int and number > 0 and number not in numbers:
            numbers.add(number)
            continue
        detail = re.sub(r"^(?:[AB]|Variant \d+) · ", "", trial["name"])
        trial["variant_number"] = next_number
        trial["name"] = f"Variant {next_number:02d} · {detail}"
        numbers.add(next_number)
        next_number += 1
    if trials:
        session["next_reconstruction_variant"] = next_number
    return next_number


class DemoData:
    """Deterministic, lazy synthetic porous cylinder for GUI previews only."""

    frame_count = 180
    pixel_size_mm = 0.05
    center = 95.5
    roll = 0.18

    def __init__(self) -> None:
        self._volume: np.ndarray | None = None
        self._projections: dict[tuple[int, bool], np.ndarray] = {}
        self._sinograms: dict[tuple[int, bool], np.ndarray] = {}

    @property
    def volume(self) -> np.ndarray:
        """Cached float32 attenuation phantom, ordered (z, y, x)."""
        if self._volume is None:
            rng = np.random.default_rng(1947)
            y, x = np.mgrid[:192, :192].astype(np.float32)
            x -= self.center
            y -= self.center
            pores = rng.uniform([-59, -59, 0, 3], [59, 59, 95, 13], (48, 4))
            volume = np.empty((96, 192, 192), dtype=np.float32)
            for z in range(96):
                radius = 76 + 3 * np.sin(z / 19)
                radial = np.hypot(x - 2 * np.sin(z / 22), y)
                plane = (0.62 + 0.07 * np.sin(x / 13 + z / 18) + 0.035 * np.cos(y / 9 - z / 15)) * (
                    radial < radius
                )
                for px, py, pz, size in pores:
                    # Elongated voids vary in diameter and visibility with height.
                    distance = (
                        (x - px - 2 * np.sin(z / 20)) ** 2 + (y - py) ** 2 + ((z - pz) * 0.45) ** 2
                    )
                    plane *= np.where(distance < size**2, 0.09, 1.0)
                volume[z] = plane
            self._volume = volume
        return self._volume

    @staticmethod
    def _index(value: int, size: int) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("Image index must be an integer")
        if not 0 <= value < size:
            raise ValueError(f"Image index must be between 0 and {size - 1}")
        return int(value)

    def _ray_image(self, plane: np.ndarray, angle: float) -> np.ndarray:
        y, x = np.mgrid[:192, :192]
        dx, dy = x - self.center, y - self.center
        xx = np.rint(dx * np.cos(angle) - dy * np.sin(angle) + self.center).astype(int)
        yy = np.rint(dx * np.sin(angle) + dy * np.cos(angle) + self.center).astype(int)
        valid = (xx >= 0) & (xx < 192) & (yy >= 0) & (yy < 192)
        sampled = plane[..., np.clip(yy, 0, 191), np.clip(xx, 0, 191)] * valid
        return sampled.sum(axis=-2) / 110.0

    @staticmethod
    def _uncorrected(image: np.ndarray) -> np.ndarray:
        x = np.arange(image.shape[-1], dtype=np.float32)
        gain = 0.93 + 0.055 * np.sin(x / 38)
        gain[[35, 78, 130, 151]] *= 0.91
        return np.asarray(image * gain + 0.025, dtype=np.float32)

    def projection(self, index: int = 0, corrected: bool = True) -> np.ndarray:
        """Illustrative transmission projection with shape (96, 192)."""
        index = self._index(index, self.frame_count)
        key = (index, bool(corrected))
        if key not in self._projections:
            rays = self._ray_image(self.volume, index * np.pi / self.frame_count)
            image = np.asarray(np.exp(-rays), dtype=np.float32)
            self._projections[key] = image if corrected else self._uncorrected(image)
        return self._projections[key]

    def sinogram(self, row: int = 48, corrected: bool = True) -> np.ndarray:
        """Illustrative transmission sinogram with shape (180, 192)."""
        row = self._index(row, 96)
        key = (row, bool(corrected))
        if key not in self._sinograms:
            image = np.stack(
                [
                    np.exp(-self._ray_image(self.volume[row], i * np.pi / self.frame_count))
                    for i in range(self.frame_count)
                ]
            ).astype(np.float32)
            self._sinograms[key] = image if corrected else self._uncorrected(image)
        return self._sinograms[key]

    def slice(
        self, z: int, center: float | None = None, roll: float | None = None, corrected: bool = True
    ) -> np.ndarray:
        """Illustrative slice; geometry errors produce height-dependent ghosting."""
        z = self._index(z, 96)
        center = self.center if center is None else float(center)
        roll = self.roll if roll is None else float(roll)
        if not math.isfinite(center) or not math.isfinite(roll):
            raise ValueError("Geometry values must be finite")
        error = center - self.center + (z - 47.5) * np.tan(np.deg2rad(roll - self.roll))
        plane = self.volume[z]
        x = np.arange(192)
        shifted = np.stack([np.interp(x - error, x, line, left=0, right=0) for line in plane])
        ghost = np.stack([np.interp(x + error, x, line, left=0, right=0) for line in plane])
        image = 0.72 * shifted + 0.28 * ghost
        if not corrected:
            y, x_grid = np.mgrid[:192, :192]
            image += 0.035 * np.sin(np.hypot(x_grid - self.center, y - self.center) * 1.5)
        return image.astype(np.float32)


RADIOGRAPHY_STAGES = ("Dataset", "Process", "Review")
RADIOGRAPHY_PROCESS_STEPS = (
    "crop", "merge", "raw_filter", "alignment", "normalize", "dose", "normalized_filter",
    "denoise", "attenuation", "summary",
)


def canonical_radiography_stage(stage):
    """Map the former separate setup stages to the single processing step."""
    if stage == "Export":
        return "Review"
    return "Process" if stage in ("References", "Normalize") else stage


def default_session() -> dict[str, Any]:
    """Return fresh JSON metadata; image arrays are never part of a session."""
    return {
        "schema": SESSION_SCHEMA,
        "name": "Porous ceramic",
        "demo": True,
        "sources": {"projections": [], "white": [], "dark": []},
        "mode": "Tomography",
        "stages": {"Radiography": "Review", "Tomography": "Geometry"},
        "geometry": {"center": 95.5, "roll": 0.18, "adopted": False, "rows": [10, 48, 85]},
        "pipeline": {
            "reference_method": "MAD adaptive",
            "outliers": True,
            "dose": False,
            "ring_method": "None",
            "strength": 0.08,
            "multiscale": True,
            "denoising": "None",
        },
        "reconstruction": {
            "backend": "LEAP",
            "method": "RWLS + TV",
            "target": "Local",
            "profile": "Current allocation",
            "cpus": 10,
            "gpus": 1,
            "memory_gb": 20,
            "walltime": "05:00:00",
            "voxel_size_mm": 0.05,
        },
        "display": {
            "colormap": "gray",
            "gamma": 1.0,
            "low": 0.5,
            "high": 99.5,
            "pixel_size_mm": 0.05,
        },
        "variants": [],
        "trials": [],
    }


def _validate_session(session: Any) -> dict[str, Any]:
    if not isinstance(session, dict) or session.get("schema") != SESSION_SCHEMA:
        raise ValueError(f"Expected session schema {SESSION_SCHEMA!r}")
    if isinstance(session.get("stages"), dict):
        session = {**session, "stages": {**session["stages"], "Radiography":
            canonical_radiography_stage(session["stages"].get("Radiography"))}}
    defaults = default_session()

    def check(value: Any, template: Any, label: str) -> None:
        if isinstance(template, dict):
            if not isinstance(value, dict):
                raise ValueError(f"{label} must be an object")
            for key, example in template.items():
                if key not in value:
                    raise ValueError(f"Missing session field {label}.{key}")
                check(value[key], example, f"{label}.{key}")
        elif isinstance(template, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{label} must be boolean")
        elif isinstance(template, (float, int)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{label} must be numeric")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{label} must be finite")
        elif not isinstance(value, type(template)):
            raise ValueError(f"{label} must be {type(template).__name__}")

    def bounded(value: Any, lower: float, upper: float, label: str) -> None:
        check(value, 0.0, label)
        if not lower <= value <= upper:
            raise ValueError(f"{label} must be between {lower} and {upper}")

    def choice(value: Any, options: tuple | list, label: str) -> None:
        if value not in options:
            raise ValueError(f"{label} must be one of {', '.join(options)}")

    def geometry(value: Any, label: str, demo: bool) -> None:
        check(value, defaults["geometry"], label)
        bounded(value["center"], -100000, 100000, f"{label}.center")
        bounded(value["roll"], -45, 45, f"{label}.roll")
        if "rigid_alignment" in value:
            try:
                from neutron_imaging_tools.rigid_geometry import validate_alignment
            except ImportError as exc:
                raise ValueError("Update NeutronImagingTools to open rigid-alignment workspaces.") from exc
            validate_alignment(value["rigid_alignment"])
            if "motion_shift_px" in value:
                raise ValueError("Select one motion correction per geometry.")
        rows = value["rows"]
        if len(rows) != 3:
            raise ValueError(f"{label}.rows must contain exactly three row indices")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in rows):
            raise ValueError(f"{label}.rows must contain nonnegative integers")
        if demo and any(v > 95 for v in rows):
            raise ValueError(f"{label}.rows must be between 0 and 95 for demo data")
        if "adopted_values" in value:
            adopted = value["adopted_values"]
            check(adopted, {"center": 0.0, "roll": 0.0}, f"{label}.adopted_values")
            bounded(adopted["center"], -100000, 100000, f"{label}.adopted_values.center")
            bounded(adopted["roll"], -45, 45, f"{label}.adopted_values.roll")

    def pipeline(value: Any, label: str) -> None:
        check(value, defaults["pipeline"], label)
        enums = {
            "reference_method": ("Robust median", "Median", "Mean", "MAD adaptive", "MAD average"),
            "ring_method": STRIPE_METHODS,
            "denoising": DENOISE_METHODS,
        }
        for key, options in enums.items():
            choice(value[key], options, f"{label}.{key}")
        bounded(value["strength"], 0, 1, f"{label}.strength")
        if "radiography_output" in value:
            from .processing import RADIOGRAPHY_OUTPUTS

            choice(value["radiography_output"], RADIOGRAPHY_OUTPUTS, f"{label}.radiography_output")
        for key in ("merge_all_samples", "combine_matching_scans", "save_reduction_checkpoint"):
            if key in value:
                check(value[key], False, f"{label}.{key}")
        if "dose_channel" in value:
            from .radiography_settings import validate_dose_channel
            validate_dose_channel(value["dose_channel"])
        if "radiography_dose_rois" in value:
            from .radiography_settings import validate_dose_overrides
            validate_dose_overrides(value["radiography_dose_rois"])
        if "radiography_alignment" in value:
            from .radiography_settings import validate_alignment_controls
            validate_alignment_controls(value["radiography_alignment"], draft=True)
        crop = value.get("radiography_crop")
        if crop is not None and (
            not isinstance(crop, list) or len(crop) != 4
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in crop)
            or crop[0] >= crop[1] or crop[2] >= crop[3]
        ):
            raise ValueError(f"{label}.radiography_crop must be null or integer [y0,y1,x0,x1] with increasing bounds")

    check(session, defaults, "session")
    for role, paths in session["sources"].items():
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise ValueError(f"sources.{role} must be a list of file paths")
    stages = {
        "Radiography": RADIOGRAPHY_STAGES,
        "Tomography": TOMOGRAPHY_STAGES,
    }
    choice(session["mode"], tuple(stages), "mode")
    for mode, options in stages.items():
        choice(session["stages"][mode], options, f"stages.{mode}")
    geometry(session["geometry"], "geometry", session["demo"])
    pipeline(session["pipeline"], "pipeline")
    if "radiography_process_section" in session:
        section = session["radiography_process_section"]
        if type(section) is not int or not 0 <= section < 6:
            raise ValueError("radiography_process_section must select a processing section")
        if "radiography_process_step" not in session["display"]:
            old_sections = ("crop", "crop", "raw_filter", "normalize", "normalized_filter", "summary")
            session = {**session, "display": {**session["display"],
                       "radiography_process_step": old_sections[section]}}
    if "radiography_process_step" in session["display"]:
        choice(session["display"]["radiography_process_step"], RADIOGRAPHY_PROCESS_STEPS,
               "display.radiography_process_step")
    def check_replay(record):
        check(record, {"config": {"sample_files": [], "white_files": [], "dark_files": []},
                       "sources": {"identity": "", "files": []}}, "radiography replay")

    if "radiography_replay" in session:
        check_replay(session["radiography_replay"])
    if "radiography_variants" in session:
        variants = session["radiography_variants"]
        check(variants, [], "radiography_variants")
        numbers = set()
        for variant in variants:
            label = "radiography variant"
            check(variant, {"number": 0, "sample": "", "summary": "",
                            "normalize": False, "settings": {"pipeline": {}}}, label)
            if "replay" in variant:
                check_replay(variant["replay"])
            else:
                check(variant, {"checkpoint": ""}, label)
            number = variant["number"]
            if type(number) is not int or number < 1 or number in numbers:
                raise ValueError("Radiography variants need unique positive numbers.")
            numbers.add(number)
            settings = variant["settings"]
            check(settings["pipeline"], {"reference_method": "", "outliers": False, "dose": False}, label)
            pipeline({**defaults["pipeline"], **settings["pipeline"]}, label)
            roi = settings.get("dose_roi")
            if roi is not None and (not isinstance(roi, list) or len(roi) != 4
                                    or any(type(value) is not int for value in roi)
                                    or min(roi[2:]) <= 0):
                raise ValueError("Radiography variant dose ROI must have positive width and height.")
    limits = {
        ("display", "gamma"): (0.1, 5),
        ("display", "low"): (0, 49),
        ("display", "high"): (51, 100),
        ("display", "pixel_size_mm"): (0, 1000),
        ("reconstruction", "voxel_size_mm"): (0.00001, 100),
        ("reconstruction", "cpus"): (1, 1024),
        ("reconstruction", "gpus"): (0, 64),
        ("reconstruction", "memory_gb"): (1, 100000),
    }
    for (group, key), (lower, upper) in limits.items():
        bounded(session[group][key], lower, upper, f"{group}.{key}")
    if session["display"]["pixel_size_mm"] <= 0:
        raise ValueError("display.pixel_size_mm must be positive")
    for key in ("cpus", "gpus", "memory_gb"):
        if not isinstance(session["reconstruction"][key], int):
            raise ValueError(f"reconstruction.{key} must be an integer")
    methods = {
        "LEAP": ("FBP", "RWLS", "RWLS + TV", "SIRT", "MLTR", "ASDPOCS"),
        "TomoCuPy": ("fourierrec", "lprec", "linerec"),
        "TomoPy": ("gridrec", "fbp", "sirt"),
    }
    reconstruction = session["reconstruction"]
    if "cluster_vram_gib" in reconstruction:
        bounded(reconstruction["cluster_vram_gib"], 0, 1024, "reconstruction.cluster_vram_gib")
    choice(reconstruction["backend"], tuple(methods), "reconstruction.backend")
    choice(reconstruction["method"], methods[reconstruction["backend"]], "reconstruction.method")
    choice(reconstruction["target"], ("Local", "Cluster"), "reconstruction.target")
    choice(
        reconstruction["profile"],
        ("Current allocation", "Custom profile"),
        "reconstruction.profile",
    )
    choice(
        session["display"]["colormap"],
        ("gray", "viridis", "cividis", "magma", "coolwarm"),
        "display.colormap",
    )
    # Optional for compatibility with workspaces saved before manual display ranges.
    levels = session["display"].get("manual_levels")
    if "show_plots" in session["display"] and not isinstance(session["display"]["show_plots"], bool):
        raise ValueError("display.show_plots must be boolean")
    if levels is not None and (
        not isinstance(levels, list)
        or len(levels) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v)
               for v in levels)
        or levels[0] >= levels[1]
    ):
        raise ValueError("display.manual_levels must be null or [minimum, maximum] with minimum < maximum")
    if "roi" in session["display"]:
        roi = session["display"]["roi"]
        if (
            not isinstance(roi, list)
            or len(roi) != 4
            or any(isinstance(v, bool) or not isinstance(v, int) for v in roi)
            or roi[2] <= 0
            or roi[3] <= 0
        ):
            raise ValueError("display.roi must be [x, y, positive width, positive height] integers")
    if not re.fullmatch(r"\d{1,6}:[0-5]\d:[0-5]\d", reconstruction["walltime"]):
        raise ValueError("reconstruction.walltime must use hours:minutes:seconds")
    if reconstruction["walltime"].replace(":", "").strip("0") == "":
        raise ValueError("reconstruction.walltime must be positive")
    names = {"Baseline", "Method preview"}
    for index, variant in enumerate(session["variants"]):
        label = f"variants[{index}]"
        check(
            variant,
            {"name": "", "demo": True, "parent": "", "pipeline": defaults["pipeline"]},
            label,
        )
        if not variant["name"].strip() or variant["name"] in names:
            raise ValueError(f"{label}.name must be nonempty, unique, and not reserved")
        names.add(variant["name"])
        if session["demo"] and not variant["demo"]:
            raise ValueError(f"{label}.demo must match session")
        pipeline(variant["pipeline"], f"{label}.pipeline")
        if "created" in variant:
            check(variant["created"], "", f"{label}.created")
    trial_methods = {
        "LEAP": methods["LEAP"],
        "TomoCuPy": methods["TomoCuPy"],
        "TomoPy": ("gridrec", "fbp", "sirt"),
    }
    for index, trial in enumerate(session["trials"]):
        label = f"trials[{index}]"
        check(
            trial,
            {
                "name": "",
                "demo": True,
                "backend": "",
                "method": "",
                "geometry": defaults["geometry"],
                "parent": "",
                "promoted": False,
            },
            label,
        )
        if not trial["name"].strip():
            raise ValueError(f"{label}.name must be nonempty")
        if session["demo"] and not trial["demo"]:
            raise ValueError(f"{label}.demo must match session")
        if not trial["demo"] and not isinstance(trial.get("checkpoint"), str):
            raise ValueError(f"{label}.checkpoint must reference a saved real trial")
        choice(trial["backend"], tuple(trial_methods), f"{label}.backend")
        choice(trial["method"], trial_methods[trial["backend"]], f"{label}.method")
        geometry(trial["geometry"], f"{label}.geometry", trial["demo"])
    try:
        # Checks extra GUI fields too, rejecting arrays, NaN, and non-JSON objects.
        encoded = json.dumps(session, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("Session must contain finite JSON metadata only") from exc
    return json.loads(encoded)


class WorkspaceChangedOnDisk(OSError):
    """A named workspace changed while this window had it open."""


_UNCONDITIONAL_SAVE = object()


def workspace_file_revision(path: Path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size


def save_session(session: dict[str, Any], path: str | Path, *, expected_revision=_UNCONDITIONAL_SAVE) -> Path:
    """Atomically save validated workspace metadata, never raw image data."""
    validated = _validate_session(session)
    path = Path(path).expanduser()
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(validated, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if expected_revision is not _UNCONDITIONAL_SAVE and workspace_file_revision(path) != expected_revision:
            raise WorkspaceChangedOnDisk("The workspace file changed on disk.")
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return path


def load_session(path: str | Path) -> dict[str, Any]:
    """Load and validate workspace metadata; no files or jobs are executed."""
    try:
        with Path(path).expanduser().open(encoding="utf-8") as handle:
            session = json.load(handle)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("Invalid workspace session JSON") from exc
    return _validate_session(session)
