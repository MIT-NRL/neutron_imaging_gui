"""Bounded, read-only preview inputs for the tomography Prepare workspace."""

from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import copy
from pathlib import Path

import numpy as np
from .image_analysis import mark_replacements
from neutron_imaging_tools.advanced import preprocess_projections
from neutron_imaging_tools.filtering import _resolve_backend, estimate_outlier_threshold
from neutron_imaging_tools.normalization import NORMALIZATION_POLICY, normalize
from neutron_imaging_tools.preparation_memory import (
    REFERENCE_ROWS,
    preparation_working_bytes,
    preparation_available_bytes,
)
from neutron_imaging_tools.resources import detect_local_limits
from neutron_imaging_tools.workflow import (
    StageStore,
    load_recipe,
    outlier_options,
    preparation_settings,
    validate_recipe,
)
from neutron_imaging_tools.workflow_runner import (
    ATTENUATION_FLOOR,
    register_white,
    _angles,
    _calibrate_filter,
    _cancel,
    _dose_correct,
    _emit,
    _filter_frame,
    _fingerprints,
    _geometry,
    _merged_reference_tiles,
    _normalized_frame,
    _ordered_parallel,
    _read,
    _selected,
    tiff_metadata,
)

_GIB = 1024**3
_MIB = 1024**2
_REFERENCE_OPTIONS = {"reference_method", "reference_params"}
_FILTERED_REFERENCE_OPTIONS = _REFERENCE_OPTIONS | {"outliers"}
_ALIGNED_REFERENCE_OPTIONS = _FILTERED_REFERENCE_OPTIONS | {"white_alignment"}
_RAW_FILTER_OPTIONS = {"outliers"}
_FLAT_CORRECTION_OPTIONS = _ALIGNED_REFERENCE_OPTIONS
_NORMALIZATION_OPTIONS = _FLAT_CORRECTION_OPTIONS | {"dose_roi"}
_STRIPE_INPUT_OPTIONS = _NORMALIZATION_OPTIONS | {"normalized_outliers"}
_STRIPED_OPTIONS = _STRIPE_INPUT_OPTIONS | {"ring_method", "ring"}


class _FieldComparison:
    """Accumulate whole-detector statistics and retain bounded display arrays."""

    def __init__(self, shape, comparable=True, *, map_outliers=False, downsample=True):
        h, w = self.shape = shape
        self.stride = max(1, (max(h, w) + 1535) // 1536) if downsample else 1
        stride = self.stride
        display_shape = ((h + stride - 1) // stride, (w + stride - 1) // stride)
        self.before = np.empty(display_shape, np.float32)
        self.after = np.empty_like(self.before)
        self.comparable = comparable
        self.samples = self.changed = 0
        self.native_pair = None
        self.sum = self.square_sum = 0.0
        self.outlier_map = np.zeros(display_shape, np.uint8) if map_outliers else None
        self.unchanged_abs_max = 0.0

    def add(self, start, before, after):
        if self.stride > 1 and self.native_pair is None:
            if len(before) == self.shape[0]:
                self.native_pair = before, after
            else:
                from tempfile import TemporaryFile
                def plane():
                    with TemporaryFile() as stream:
                        return np.memmap(stream, mode="w+", dtype=np.float32, shape=self.shape)
                self.native_pair = plane(), plane()
                self._copy_tiles = True
        if getattr(self, "_copy_tiles", False):
            for target, data in zip(self.native_pair, (before, after)):
                target[start:start+len(data)] = data
        stride = self.stride
        selected = (-start) % stride
        target = (start + selected) // stride
        before_display = before[selected::stride, ::stride]
        end = target + len(before_display)
        self.before[target:end] = before_display
        self.after[target:end] = after[selected::stride, ::stride]
        if self.comparable:
            valid = np.isfinite(before) & np.isfinite(after)
            if self.outlier_map is not None:
                mark_replacements(self.outlier_map, stride, start, before, after, valid)
            delta = np.subtract(after[valid], before[valid], dtype=np.float64)
            self.samples += delta.size
            self.changed += np.count_nonzero(delta)
            self.sum += float(delta.sum())
            self.square_sum += float(np.square(delta, out=delta).sum())

    def result(self, before_label, after_label, metrics=None, trace=None, note=None):
        stats = {}
        if self.comparable:
            fraction = self.changed / self.samples if self.samples else 0.0
            stats = {"Changed pixels": int(self.changed),
                     "Changed fraction": f"{100 * fraction:.4f} %"}
        if self.samples:
            stats.update({"RMS change": float(np.sqrt(self.square_sum / self.samples)),
                          "Mean change": self.sum / self.samples})
        stats.update(metrics or {})
        h, w = self.shape
        result = {
            "native_pair": self.native_pair or (self.before, self.after),
            "before": self.before, "after": self.after, "before_label": before_label,
            "after_label": after_label, "metrics": stats, "comparable": self.comparable,
            "display_stride": (self.stride, self.stride), "frame_shape": self.shape,
            "display_extent": (0, 0, w, h),
            "changed_pixels": int(self.changed), "valid_pixels": int(self.samples),
        }
        if self.outlier_map is not None:
            result["outlier_map"] = self.outlier_map
        if trace is not None:
            result["trace"] = trace
        if self.stride > 1:
            display_note = (f"Whole detector · display samples every {self.stride} prepared pixels "
                            "along each axis. Metrics use every prepared detector pixel.")
            note = " ".join(filter(None, (note, display_note)))
        if note:
            result["note"] = note
        return result


def _image_comparison(before, after, labels, *, comparable=True, metrics=None, trace=None, note=None,
                      map_outliers=False, downsample=True):
    comparison = _FieldComparison(before.shape, comparable=comparable, map_outliers=map_outliers, downsample=downsample)
    comparison.native_pair = (before, after)
    for start in range(0, before.shape[0], 128):
        stop = start + 128
        comparison.add(start, before[start:stop], after[start:stop])
    return comparison.result(*labels, metrics=metrics, trace=trace, note=note)


def _normalization_metrics(info):
    return {label: info[key] for label, key in
            (("Invalid flat-dark pixels", "invalid_reference_pixels"),
             ("Locally repaired samples", "repaired_nonfinite_pixels"))
            if key in info}


class PreparePreviewInputs:
    """One recipe snapshot and its reusable in-memory calibration and preview arrays."""

    def __init__(self, recipe, run_dir=None, progress=None, cancel_event=None, *, process_cap=False,
                 ram_checkpoint=None, downsample=True):
        self.downsample = downsample
        _cancel(cancel_event)
        self.recipe = validate_recipe(recipe)
        self.prep = self.recipe["preparation"]
        self.files, self._angle_indices = _selected(self.recipe)
        self._angles_deg = self._angle_source = None
        self._selected_angles = {}
        self.refs = {role: self.recipe["input"][role + "_files"] for role in ("white", "dark")}
        self.binning = tuple(self.recipe["loading"]["binning"])
        self.memory_gb = self.recipe["execution"]["memory_gb"]
        self.process_cap = process_cap
        self.trial_headroom = None
        self.ncore = self.recipe["execution"]["cpus"]
        self.run_dir = Path(run_dir).resolve() if run_dir else None
        self._arrays = OrderedDict()
        # Up to two native iPod reference fields fit at a 1 GiB preview cap.
        self._cache_limit = min(128 * _MIB, int(self.memory_gb * _GIB // 8))
        self._calibrations = {}
        self._doses = np.full(len(self.files), np.nan)
        self._store = None
        self._checkpoint_recipe = None
        self._checkpoint_groups = {}
        self.reference_shift = None
        self.registration = {}
        self._open_checkpoints(ram_checkpoint)
        self._fingerprint = self._source_stats()
        saved = self._checkpoint("normalized", _NORMALIZATION_OPTIONS)
        if saved is None:
            saved = self._flat_checkpoint()
        if saved is None:
            saved = self._checkpoint("raw_filtered", _RAW_FILTER_OPTIONS)
        if saved is None:
            native_shape = tiff_metadata(self.files[0])["shape"]
            self.crop, self.frame_shape = _geometry(self.recipe, native_shape)
        else:
            metadata = saved.attrs["metadata"]
            native_shape = metadata.get("source_shape")
            self.crop = tuple(metadata["crop"])
            self.frame_shape = saved["projections"].shape[1:]
            if "angles_deg" in saved:
                self._angles_deg = np.asarray(saved["angles_deg"])
                self._angle_source = metadata.get("angle_source", "Prepared checkpoint")
        self.native_shape = tuple(native_shape or [self.crop[1], self.crop[3]])
        self.shape = (len(self.files), *self.frame_shape)
        roi = self.prep["dose_roi"]
        if roi:
            y0, y1, x0, x1 = roi
            h, w = self.frame_shape
            if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
                raise ValueError("Draw an open-beam ROI inside the prepared detector.")
        _cancel(cancel_event)

    @property
    def angles_deg(self):
        return self._acquisition_angles()

    @property
    def angle_source(self):
        self._acquisition_angles()
        return self._angle_source

    def _acquisition_angles(self, cancel_event=None):
        if self._angles_deg is None:
            self._angles_deg, self._angle_source = _angles(
                self.recipe, self.files, self._angle_indices, cancel_event=cancel_event,
            )
        return self._angles_deg

    def projection_angle(self, index):
        """Read one selected TIFF angle, unless unwrapping requires the sequence."""
        self._index(index)
        settings = self.recipe["input"]
        if (self._angles_deg is not None or settings.get("angles_deg") is not None
                or settings.get("angle_unwrap", False)):
            return self.angles_deg[index]
        if index not in self._selected_angles:
            path = self.files[index]
            metadata = tiff_metadata(path, angle_key=settings.get("angle_key", "auto"))
            if "angle_deg" not in metadata:
                raise ValueError(f"No recognized angle metadata in {path}; supply explicit angles_deg")
            value = metadata["angle_deg"] * settings.get("angle_scale", 1.0) + settings.get("angle_offset_deg", 0.0)
            if not np.isfinite(value):
                raise ValueError("Transformed projection angle must be finite")
            self._selected_angles[index] = value
        return self._selected_angles[index]

    def _preview_available_bytes(self, limits=None):
        if self.process_cap:
            remaining = preparation_available_bytes(self.memory_gb)
            return remaining if self.trial_headroom is None else min(remaining, self.trial_headroom)
        if limits is None:
            limits = detect_local_limits()
        return max(0, min(int(self.memory_gb * _GIB), limits["memory_bytes"]))

    def _denoise_options(self):
        from neutron_imaging_tools import preparation_memory

        available = self._preview_available_bytes()
        if not available:
            raise MemoryError("Application memory budget exhausted before projection denoising.")
        options = {"memory_budget_mb": available / _MIB}
        if self.process_cap and hasattr(preparation_memory, "application_headroom"):
            options["planned_headroom"] = True
        return options

    def _require_preview_memory(self, required, title, available=None):
        if available is None:
            available = self._preview_available_bytes()
        if required > available:
            raise MemoryError(
                f"{title} needs about {required / _MIB:.0f} MiB of additional memory. "
                f"The current budget and allocation allow {available / _MIB:.0f} MiB. "
                "Free memory or raise the local preview budget if your allocation permits it."
            )

    def with_methods(self, recipe):
        """Reuse inputs when only ring or projection-denoising settings change."""
        candidate = validate_recipe(recipe)
        old = preparation_settings(self.recipe)
        new = preparation_settings(candidate)
        if (old["input"] != new["input"] or old["loading"] != new["loading"]
                or candidate["execution"] != self.recipe["execution"]
                or any(old["preparation"][key] != new["preparation"][key]
                       for key in _STRIPE_INPUT_OPTIONS)
                or self._source_stats() != self._fingerprint):
            raise ValueError("Preview inputs changed. Reopen the preview source.")
        result = copy(self)
        result.recipe = candidate
        result.prep = candidate["preparation"]
        result._active_settings = new["preparation"]
        result._arrays = self._arrays.copy()
        return result

    def _source_stats(self):
        """Stat identities in the ``{path, size, mtime_ns}`` form stages record.

        NIT's ``_fingerprints`` returns stat tuples for change detection; stage
        ``sources`` hold dicts. Comparing in the recorded form lets previews
        reuse saved references and projections instead of recomputing them.
        """
        stats = []
        for path in self.files + self.refs["white"] + self.refs["dark"]:
            try:
                resolved, _dev, _ino, size, mtime_ns, _ctime = _fingerprints([path])[0]
            except FileNotFoundError:
                stats.append(None)
            else:
                stats.append({"path": str(resolved), "size": size, "mtime_ns": mtime_ns})
        return stats

    def _open_checkpoints(self, ram_checkpoint):
        if ram_checkpoint is not None:
            store, recipe = ram_checkpoint
        elif self.run_dir is not None:
            recipe_path = self.run_dir / "prepared-recipe.json"
            if not recipe_path.is_file():
                recipe_path = self.run_dir / "preparation-request.json"
                if not recipe_path.is_file():
                    return
            recipe = load_recipe(recipe_path)
            store = StageStore(self.run_dir / "checkpoints")
        else:
            return
        saved = preparation_settings(recipe)
        current = preparation_settings(self.recipe)
        if any(saved[k] != current[k] for k in ("input", "loading")):
            return
        self._checkpoint_recipe = saved["preparation"]
        self._active_settings = current["preparation"]
        self._store = store

    def _checkpoint(self, name, keys):
        saved = self._checkpoint_recipe
        if saved is None or any(saved.get(k) != self._active_settings.get(k) for k in keys):
            return None
        # A retained final stage can have manifest-only ancestors.
        if not self._store.stage_path(name).is_dir():
            return None
        if name in self._checkpoint_groups:
            return self._checkpoint_groups[name]
        group = self._store.open_stage(name)
        metadata = group.attrs.get("metadata", {})
        if name == "raw_filtered":
            if (metadata.get("domain") != "raw_counts"
                    or metadata.get("outliers") != outlier_options(self.prep["outliers"])
                    or metadata.get("binning") != list(self.binning)
                    or metadata.get("reader") != self.recipe["loading"]["reader"]):
                return None
            crop, shape = _geometry(self.recipe, metadata["source_shape"])
            if metadata.get("crop") != list(crop) or group["projections"].shape != (len(self.files), *shape):
                return None
        # For checkpoint reuse verify the committed source stat identities. Stale
        # TIFFs stream through the current recipe instead of mixing acquisitions.
        source_meta = metadata.get("sources")
        if source_meta is None:
            parent = {
                "references_filtered": ("references", _REFERENCE_OPTIONS),
                "references_aligned": (
                    "references_filtered" if outlier_options(self.prep["outliers"])["enabled"]
                    else "references", _FILTERED_REFERENCE_OPTIONS,
                ),
                "filtered": ("normalized", _NORMALIZATION_OPTIONS),
                "striped": (
                    "filtered" if outlier_options(self.prep["normalized_outliers"])["enabled"]
                    else "normalized", _STRIPE_INPUT_OPTIONS,
                ),
                "preprocessed": (
                    "filtered" if outlier_options(self.prep["normalized_outliers"])["enabled"]
                    else "normalized", _STRIPE_INPUT_OPTIONS,
                ),
            }.get(name)
            if parent is not None and self._checkpoint(*parent) is None:
                return None
            if name == "references_aligned":
                sources = metadata.get("projection_sources", [])
                originals = self._fingerprint[:len(self.files)]
                if len(sources) != len(originals) or any(
                    expected is not None and {key: actual.get(key) for key in expected} != expected
                    for actual, expected in zip(sources, originals)
                ):
                    return None
        else:
            expected = self._fingerprint
            if name == "references":
                expected = expected[len(self.files):]
            elif name == "raw_filtered":
                expected = expected[:len(self.files)]
            if len(source_meta) != len(expected) or any(
                source is not None and {key: a.get(key) for key in source} != source
                for a, source in zip(source_meta, expected)
            ):
                return None
        self._checkpoint_groups[name] = group
        return group

    def _array(self, key, generate):
        if key in self._arrays:
            self._arrays.move_to_end(key)
            return self._arrays[key]
        value = generate()
        if value.nbytes <= self._cache_limit:
            while self._arrays and sum(x.nbytes for x in self._arrays.values()) + value.nbytes > self._cache_limit:
                self._arrays.popitem(last=False)
            self._arrays[key] = value
        return value

    def _flat_checkpoint(self):
        stage = self._checkpoint("flat_corrected", _FLAT_CORRECTION_OPTIONS)
        if stage is None and (self._checkpoint_recipe or {}).get("dose_roi") is None:
            stage = self._checkpoint("normalized", _FLAT_CORRECTION_OPTIONS)
        return stage

    def _raw(self, index, cancel):
        _cancel(cancel)

        def read():
            frame = _read(self.files[index], self.crop, self.binning, ncore=self.ncore)
            # A native float32 TIFF may still be mapped read-only. Avoid holding
            # the source file open for the lifetime of a cached Qt preview.
            return frame if frame.flags.writeable else frame.copy()

        # Threshold sampling can touch several full frames. Keep large raw
        # samples transient so that reference calibration survives navigation.
        if int(np.prod(self.frame_shape)) * 4 > self._cache_limit // 4:
            return read()
        return self._array(("raw", index), read)

    def step_input(self, section, index, role, row, progress, cancel, *, ram=None):
        """Read the upstream image only. Never launch a full scan to populate Before."""
        self._index(index)
        _cancel(cancel)
        label = f"Projection {index}"
        note = ""
        if ram is not None:
            indices, stack = ram["indices"], ram["projections"]
            if role == "sinogram" and len(indices) == len(self.files):
                roi = self.prep["dose_roi"] if section == "dose" else None
                selected = row if row >= 0 else (
                    (roi[0] + roi[1] - 1) // 2 if roi else self.frame_shape[0] // 2
                )
                offset = selected - ram["row_offset"]
                if 0 <= offset < stack.shape[1]:
                    return stack[:, offset, :], f"Detector row {selected} · RAM", True, ""
            if role == "projection" and index in indices and stack.shape[1:] == self.frame_shape:
                return stack[list(indices).index(index)], f"{label} · RAM", False, ""
        if section == "merge":
            image = self._first_reference(role)
            label = f"First {role} exposure"
        elif section == "raw":
            if role in self.refs:
                image = self._reference(role, progress, cancel)
                label = f"Merged {role}"
            else:
                image = self._raw(index, cancel)
        elif section == "normalization":
            if role == "white_alignment":
                image = self._filtered_reference("white", progress, cancel)[0]
                label = "Filtered white"
            else:
                image = self._filtered_projection(index, progress, cancel)[0]
        elif section in ("dose", "stripe"):
            dose = section == "dose"
            roi = self.prep["dose_roi"]
            if row < 0:
                row = (roi[0] + roi[1] - 1) // 2 if roi else self.frame_shape[0] // 2
            cache_row = False
            if dose:
                saved = self._flat_checkpoint()
            elif outlier_options(self.prep["normalized_outliers"])["enabled"]:
                saved = self._checkpoint("filtered", _STRIPE_INPUT_OPTIONS)
                cache_row = True
            else:
                saved = self._checkpoint("normalized", _NORMALIZATION_OPTIONS)
                # A flat-only fallback is for display, not the A/B row cache.
                cache_row = saved is not None
                if saved is None and roi is None:
                    saved = self._flat_checkpoint()
            if role == "sinogram" and saved is not None:
                if not 0 <= row < self.frame_shape[0]:
                    raise ValueError("Choose a row inside the prepared detector.")
                self._require_preview_memory(len(self.files) * self.frame_shape[1] * 4 + 32 * _MIB,
                                             "Input sinogram")
                if cache_row:
                    image = self._array(
                        ("sinogram", row, row + 1),
                        lambda: np.asarray(saved["projections"][:, row:row + 1, :], np.float32),
                    )[:, 0]
                else:
                    image = np.asarray(saved["projections"][:, row, :], np.float32)
                return image, f"Detector row {row}", True, note
            if role == "sinogram":
                note = "Showing one projection. Preview reads the selected row across all angles."
            if dose:
                image = self._preview_normalized_frame(index, progress, cancel, apply_dose=False)[1]
            else:
                image = self._normalized_preview_input(index, progress, cancel)
                options = outlier_options(self.prep["normalized_outliers"])
                if options["enabled"]:
                    image = self._filter_transmission_input(image, options, index, progress, cancel)
        elif section == "normalized_outliers":
            image = self._normalized_preview_input(index, progress, cancel)
        elif section == "denoise":
            image, note = self._before_denoising(index, progress, cancel)
        elif section == "attenuation":
            image, note = self._attenuation_input(index, progress, cancel)
            label = f"Transmission · projection {index}"
        else:
            raise ValueError(f"Unknown preparation step {section}")
        return image, label, False, note or ""

    def locator_projection(self, index=0, cancel_event=None):
        """One prepared view for choosing detector rows: the latest saved stage if any."""
        self._index(index)
        for name, keys in (("filtered", _STRIPE_INPUT_OPTIONS), ("normalized", _NORMALIZATION_OPTIONS)):
            stage = self._checkpoint(name, keys)
            if stage is not None:
                _cancel(cancel_event)
                return np.asarray(stage["projections"][index], np.float32)
        if not Path(self.files[index]).is_file():
            normalized = self._checkpoint("normalized", _NORMALIZATION_OPTIONS)
            if normalized is not None:
                return self._normalized(index, None, cancel_event)
            saved = self._flat_checkpoint()
            if saved is None:
                saved = self._checkpoint("raw_filtered", _RAW_FILTER_OPTIONS)
            if saved is not None:
                _cancel(cancel_event)
                return np.asarray(saved["projections"][index], np.float32)
        return self._raw(index, cancel_event)

    def _index(self, index):
        if not 0 <= index < len(self.files):
            raise IndexError("Choose a projection in the selected acquisition range.")

    def _first_reference(self, role):
        paths = self.refs.get(role)
        if not paths:
            raise ValueError(f"Select {role} TIFF files before previewing the merge.")
        return _read(paths[0], self.crop, self.binning, ncore=self.ncore)

    def _reference(self, role, progress, cancel):
        if not self.refs[role]:
            raise ValueError(f"Select {role} TIFF files before previewing calibration.")
        group = self._checkpoint("references", _REFERENCE_OPTIONS)
        if group is not None:
            return self._array(("reference", role), lambda: np.asarray(group[role], np.float32))

        def load():
            plane = np.empty(self.frame_shape, np.float32)
            options = self.prep["reference_params"]
            worker_bytes = preparation_working_bytes(
                "references", self.frame_shape, source_shape=self.native_shape,
                reference_count=len(self.refs[role]),
                reference_halo=max(options.get("local_window", 5) // 2,
                                   options.get("edge_guard_size", 11) // 2 + 1),
            )
            limits = detect_local_limits()
            headroom = self._preview_available_bytes(limits) * 3 // 4
            tiles = (self.frame_shape[0] + REFERENCE_ROWS - 1) // REFERENCE_ROWS
            workers = max(1, min(self.ncore, limits["cpus"], headroom // worker_bytes, tiles))
            _emit(progress, 0, f"Merging {role} reference fields · {workers} workers")
            for start, stop, data in _merged_reference_tiles(
                self.refs[role], self.crop, self.binning, self.frame_shape,
                self.prep["reference_method"], options, cancel, workers=workers,
            ):
                plane[start:stop] = data
            return plane

        return self._array(("reference", role), load)

    def reference_trajectory(self, role, pixel_yx=None, progress=None, cancel_event=None,
                             *, merged=None):
        """Read a detector pixel across its contributing raw reference frames."""
        from .merge_trajectory import merge_trajectory

        if role not in self.refs:
            raise ValueError("Choose the merged white or dark reference.")
        if merged is None:
            self._raw_preview_tiles(outlier_options(self.prep["outliers"]), len(self.refs[role]))
            merged = self._reference(role, progress, cancel_event)
        return merge_trajectory(
            self.refs[role], merged, pixel_yx=pixel_yx, cancel_event=cancel_event,
            progress=progress,
            read_frame=lambda path, row: _read(path, self.crop, self.binning, (row, row + 1),
                                               ncore=self.ncore)[0],
        )

    def _filtered(self, frame, key, index, getter, count, progress, cancel):
        options = outlier_options(self.prep[key])
        if not options["enabled"]:
            return frame, {}
        if (key, index) not in self._calibrations:
            _emit(progress, 0, "Calibrating the shared outlier threshold")
            threshold, _ = _calibrate_filter(getter, count, self.frame_shape, options, cancel)
            self._calibrations[key, index] = threshold
        threshold = self._calibrations[key, index]
        return _filter_frame(frame, options, threshold, self.ncore)

    def _filtered_projection(self, index, progress, cancel):
        _cancel(cancel)
        saved = self._checkpoint("raw_filtered", _RAW_FILTER_OPTIONS)
        if saved is not None:
            return np.asarray(saved["projections"][index], np.float32), {}
        frame = self._raw(index, cancel)
        options = outlier_options(self.prep["outliers"])
        if not options["enabled"]:
            return frame, {}
        threshold = self._raw_preview_threshold(
            options, "projection", index, lambda i: frame if i == index else self._raw(i, cancel),
            progress, cancel,
        )
        return _filter_frame(frame, options, threshold, self.ncore)

    def _filtered_reference(self, role, progress, cancel):
        if role == "dark" and not self.refs["dark"]:
            return np.zeros(self.frame_shape, np.float32), {}
        frame = self._reference(role, progress, cancel)
        filtered, info = self._filtered(
            frame, "outliers", role, lambda _i: frame, 1, progress, cancel,
        )
        if filtered is not frame:
            filtered[~np.isfinite(frame)] = np.nan
        return filtered, info

    def _normalization_references(self, progress, cancel, *, windowed=False):
        if self.prep["white_alignment"] is not None:
            name, keys = "references_aligned", _ALIGNED_REFERENCE_OPTIONS
        elif outlier_options(self.prep["outliers"])["enabled"]:
            name, keys = "references_filtered", _FILTERED_REFERENCE_OPTIONS
        else:
            name, keys = "references", _REFERENCE_OPTIONS
        group = self._checkpoint(name, keys)
        if group is not None:
            if name == "references_aligned":
                diagnostics = group.attrs["metadata"].get("white_alignment_result", {})
                self.reference_shift = diagnostics.get("dy_dx_loaded")
                self.registration = diagnostics
            if windowed:
                return group["white"], group["dark"]
            return tuple(self._array(("normalization reference", role),
                         lambda role=role: np.asarray(group[role], np.float32))
                         for role in ("white", "dark"))

        def dark():
            return self._filtered_reference("dark", progress, cancel)[0]

        def white():
            filtered, _ = self._filtered_reference("white", progress, cancel)
            alignment = self.prep["white_alignment"]
            if alignment is None:
                return filtered
            _emit(progress, 0, "Estimating white-field alignment")
            index = alignment["projection_index"]
            self._index(index)
            points = np.asarray(alignment["points_yx"], dtype=float).reshape(-1, 2) / np.asarray(self.binning)
            if np.any(points >= self.frame_shape):
                raise ValueError("White-alignment coordinates must lie inside the loaded detector.")
            half = [max(1, int(np.ceil(alignment["half"] / b))) for b in self.binning]
            sigma = [alignment["smooth_sigma"] / b for b in self.binning]
            raw, _ = self._filtered_projection(index, progress, cancel)
            aligned, delta, self.registration = register_white(
                raw, filtered, alignment, points, half, sigma, self.binning,
            )
            self.reference_shift = tuple(float(v) for v in delta)
            return aligned

        white = self._array(("normalization reference", "white"), white)
        dark = self._array(("normalization reference", "dark"), dark)
        return white, dark

    def alignment_view(self, index, preview, progress, cancel):
        """Display the registration pair and compare transmission with one fixed dark."""
        self._index(index)
        self._require_preview_memory(int(np.prod(self.frame_shape)) * 48 + 96 * _MIB,
                                     "White-field alignment")
        white = self._filtered_reference("white", progress, cancel)[0]
        sample = self._filtered_projection(index, progress, cancel)[0]
        if not preview:
            return (white, sample), {}
        aligned, dark = self._normalization_references(progress, cancel)
        before = _normalized_frame(sample, white, dark, None)[0]
        after = _normalized_frame(sample, aligned, dark, None)[0]
        return (white, sample, before, after), self.alignment_result()

    def alignment_result(self):
        dy, dx = self.reference_shift
        by, bx = self.binning
        return dict(self.registration, dy_dx_loaded=[dy, dx], dy_dx_native=[dy * by, dx * bx],
                    projection_index=self.prep["white_alignment"]["projection_index"])

    def _normalize_fresh(self, index, progress, cancel, references=None):
        white, dark = references or self._normalization_references(progress, cancel)
        raw, _ = self._filtered_projection(index, progress, cancel)
        output, info = _normalized_frame(raw, white, dark, self.prep["dose_roi"])
        if "dose_roi_median" in info:
            self._doses[index] = info["dose_roi_median"]
        return output

    def _normalized(self, index, progress, cancel, references=None):
        _cancel(cancel)
        cached = self._checkpoint("normalized", _NORMALIZATION_OPTIONS)
        return self._array(("normalized", index), lambda: (
            np.asarray(cached["projections"][index], np.float32)
            if cached is not None else self._normalize_fresh(index, progress, cancel, references)
        ))

    def sinogram_rows(self, start, stop, progress=None, cancel_event=None):
        """Read exact pre-stripe transmission for selected rows across every view."""
        if not 0 <= start < stop <= self.shape[1]:
            raise ValueError("Choose rows inside the prepared detector.")
        _cancel(cancel_event)
        filtered = outlier_options(self.prep["normalized_outliers"])["enabled"]
        stage = (self._checkpoint("filtered", _STRIPE_INPUT_OPTIONS) if filtered else
                 self._checkpoint("normalized", _NORMALIZATION_OPTIONS))
        row_bytes = len(self.files) * (stop - start) * self.shape[2] * 4 * 4
        frame_bytes = (0 if stage is not None else
                       int(np.prod(self.native_shape)) * 8 + int(np.prod(self.frame_shape)) * 4 * 4)
        self._require_preview_memory(frame_bytes + row_bytes + 64 * _MIB, "Single-sinogram preview")

        def load():
            if stage is not None:
                _emit(progress, 0.25, "Reading selected detector rows from the checkpoint")
                return np.asarray(stage["projections"][:, start:stop, :], np.float32)
            if not filtered:
                data = self._transmission_views(
                    range(len(self.files)), progress, cancel_event, rows=(start, stop),
                )
                if self.prep["dose_roi"] is not None:
                    data /= self._doses[:, None, None].astype(np.float32)
                return data
            options = outlier_options(self.prep["normalized_outliers"])
            threshold = options["dif"]
            if threshold == "auto" and options["threshold_mode"] == "shared":
                key = ("normalized_outliers", "projection")
                if key not in self._calibrations:
                    self._calibrations[key] = _calibrate_filter(
                        lambda i: self._normalized_preview_input(i, progress, cancel_event),
                        len(self.files), self.frame_shape, options, cancel_event,
                    )[0]
                threshold = self._calibrations[key]
            try:
                return self._transmission_views(
                    range(len(self.files)), progress, cancel_event, rows=(start, stop),
                    normalized_filter=(options, threshold),
                )
            except MemoryError:
                if threshold != "auto":
                    raise
                # Per-view calibration needs the full detector. Under tight
                # RAM, build one transmission frame in tiles before filtering.
                return self._filtered_rows_one_view_at_a_time(start, stop, options, progress, cancel_event)

        result = self._array(("sinogram", start, stop), load)
        _cancel(cancel_event)
        if self._source_stats() != self._fingerprint:
            raise RuntimeError("Input TIFFs changed while reading the preview. Refresh the source and try again.")
        return result

    def _filtered_rows_one_view_at_a_time(self, start, stop, options, progress, cancel):
        data = np.empty((len(self.files), stop - start, self.frame_shape[1]), np.float32)
        normalized = self._checkpoint("normalized", _NORMALIZATION_OPTIONS)
        refs = None if normalized is not None else self._normalization_references(progress, cancel)
        for index in range(len(self.files)):
            _cancel(cancel)
            before = (
                np.asarray(normalized["projections"][index], np.float32) if normalized is not None
                else self._preview_normalized_frame(index, progress, cancel, references=refs)[1]
            )
            for low, high, tile, keep, _ in self._preview_outlier_tiles(
                before, options, index, progress, cancel, row_range=(start, stop),
            ):
                data[index, low - start:high - start] = tile[keep]
            _emit(progress, (index + 1) / len(self.files),
                  f"Preparing selected detector rows from view {index + 1}/{len(self.files)}")
        return data

    def _raw_preview_tiles(self, options, reference_count):
        """Choose filter tile sizes for a whole-detector preview."""
        h, w = self.frame_shape
        # TomoPy can apply sequential bright/dark passes. Each diagnostic
        # comparison tests the filter twice, so reserve four filter radii.
        halo = 4 * (options["size"] // 2) if options["enabled"] else 0
        decode_bytes = int(np.prod(self.native_shape)) * 8
        plane_bytes = h * w * 4
        # Keep one unfiltered frame for threshold sampling plus the bounded
        # median-residual workspace or reference merge tiles during calibration.
        merge = self.prep["reference_params"]
        reference_halo = max(merge.get("local_window", 5) // 2,
                            merge.get("edge_guard_size", 11) // 2 + 1)
        reference_rows = min(h, 32 + 2 * reference_halo)
        merge_bytes = reference_count * reference_rows * w * 4 * 6
        if (reference_count > 1 and self.prep["reference_method"] == "mad_adaptive"
                and merge.get("noise_factor") is None):
            stride = merge.get("noise_sample_stride", 8)
            # The shared adaptive merge keeps a Python list of finite sampled
            # ratios until it can estimate their global median.
            merge_bytes += ((h + stride - 1) // stride) * ((w + stride - 1) // stride) * 48
        calibration_bytes = max(48 * _MIB, merge_bytes)
        # Existing arrays, including the GUI's current images, are already
        # charged against live cgroup headroom. Allow the cache to grow to
        # its cap during sampling and reserve one editable frame plus its
        # mask (a float plane for the worst-case temporary representation).
        cache_growth = max(0, self._cache_limit - sum(a.nbytes for a in self._arrays.values()))
        fixed = decode_bytes + 2 * plane_bytes + calibration_bytes + cache_growth
        # Allows two filter passes, double-precision residuals and temporary
        # images, then Qt handoff and conversion of the fixed-level display.
        bytes_per_row = w * 4 * 24
        available = self._preview_available_bytes()
        allocator_margin = max(32 * _MIB, available // 10)
        working = available - allocator_margin - fixed
        max_rows = min(h, 512, working // bytes_per_row - 2 * halo)
        if max_rows < min(h, 16):
            minimum = fixed + (min(h, 16) + 2 * halo) * bytes_per_row + allocator_margin
            raise MemoryError(
                f"Raw outlier preview needs at least {minimum / _MIB:.0f} MiB of additional "
                f"working memory. The current budget and allocation allow {available / _MIB:.0f} MiB. "
                "Free memory, raise the local preview budget if the allocation allows it, "
                "or select a smaller detector crop."
            )
        return max_rows, halo

    def _raw_preview_threshold(self, options, role, index, get_frame, progress, cancel):
        if options["dif"] != "auto":
            return options["dif"]
        if options["threshold_mode"] == "per_image":
            key = ("raw per-image preview", role, index if role == "projection" else 0)
            if key not in self._calibrations:
                _emit(progress, 0, "Measuring the frame-wide outlier threshold")
                self._calibrations[key] = estimate_outlier_threshold(
                    get_frame(index), size=options["size"], sigma_multiplier=options["threshold"],
                    calibration_frames=1,
                )
            return self._calibrations[key]
        key = ("outliers", role)
        if key not in self._calibrations:
            if role == "projection":
                stage = self._checkpoint("raw_filtered", _RAW_FILTER_OPTIONS)
                if stage is None:
                    stage = self._checkpoint("flat_corrected", _RAW_FILTER_OPTIONS)
                if stage is None:
                    stage = self._checkpoint("normalized", _RAW_FILTER_OPTIONS)
                saved = stage.attrs["metadata"].get("filter_calibration") if stage is not None else None
                if saved is None:
                    alignment = self._checkpoint("references_aligned", _ALIGNED_REFERENCE_OPTIONS)
                    if alignment is not None:
                        saved = (alignment.attrs["metadata"].get("white_alignment_result", {})
                                 .get("raw_filter_calibration"))
            else:
                stage = self._checkpoint("references_filtered", _FILTERED_REFERENCE_OPTIONS)
                calibrations = stage.attrs["metadata"].get("filter_calibration", {}) if stage is not None else {}
                saved = calibrations.get(role) if isinstance(calibrations, dict) else None
            if isinstance(saved, dict) and isinstance(saved.get("dif"), (int, float)):
                self._calibrations[key] = float(saved["dif"])
                return self._calibrations[key]
            _emit(progress, 0, "Measuring the acquisition-wide outlier threshold")
            count = len(self.files) if role == "projection" else 1
            self._calibrations[key] = _calibrate_filter(
                get_frame, count, self.frame_shape, options, cancel,
            )[0]
        return self._calibrations[key]

    def _pair(self, *args, **kwargs):
        return _image_comparison(*args, downsample=self.downsample, **kwargs)

    def _raw_comparison(self, index, role, progress, cancel):
        options = outlier_options(self.prep["outliers"])
        rows, halo = self._raw_preview_tiles(options, len(self.refs.get(role, ())))
        if role == "projection":
            def frame(i):
                return self._raw(i, cancel)

            original = frame(index)

            def read(lo, hi):
                return original[lo:hi]

            labels = "Raw projection", "Filtered projection"
        else:
            reference = self._reference(role, progress, cancel)

            def frame(_i):
                return reference

            def read(lo, hi):
                return reference[lo:hi]

            labels = f"Merged {role}", f"Filtered {role}"

        comparison = _FieldComparison(self.frame_shape, map_outliers=True, downsample=self.downsample)
        threshold = (self._raw_preview_threshold(options, role, index, frame, progress, cancel)
                     if options["enabled"] else None)
        bright = dark = remaining_count = restored = 0
        fill_value = None
        height = self.frame_shape[0]
        for start in range(0, height, rows):
            _cancel(cancel)
            stop = min(start + rows, height)
            lo, hi = max(0, start - halo), min(height, stop + halo)
            selection = slice(start - lo, stop - lo)
            before = read(lo, hi)
            after = before
            if threshold is not None:
                prepared = before
                missing = ~np.isfinite(before)
                if missing.any():
                    if fill_value is None:
                        full = frame(index)
                        sample = full[::max(1, height // 256), ::8]
                        finite = sample[np.isfinite(sample)]
                        fill_value = float(np.median(finite)) if finite.size else 0.
                        del full, sample, finite
                    prepared = np.where(missing, np.float32(fill_value), before)
                after, _ = _filter_frame(prepared, options, threshold, self.ncore)
                if role != "projection":
                    after[missing] = np.nan
                remaining, _ = _filter_frame(after, options, threshold, self.ncore)
                left, right = before[selection], after[selection]
                finite = np.isfinite(left) & np.isfinite(right)
                bright += np.count_nonzero(finite & (left > right))
                dark += np.count_nonzero(finite & (left < right))
                more = remaining[selection]
                remaining_count += np.count_nonzero(np.isfinite(more) & np.isfinite(right) & (more != right))
                restored += np.count_nonzero(np.isfinite(right) & ~np.isfinite(left))
            comparison.add(start, before[selection], after[selection])
            _emit(progress, stop / height, "Evaluating the whole detector")
        metrics = {"Filter enabled": options["enabled"]}
        if threshold is not None:
            metrics.update({"Threshold": threshold, "Bright samples replaced": int(bright),
                            "Dark samples replaced": int(dark),
                            "Remaining candidates at the same threshold": int(remaining_count)})
            if restored:
                metrics["Nonfinite raw samples restored"] = int(restored)
        return comparison.result(*labels, metrics=metrics)

    def _merge_comparison(self, role, pixel_yx, progress, cancel):
        first = self._first_reference(role)
        merged = self._reference(role, progress, cancel)
        result = self._pair(first, merged, (f"First {role} exposure", f"Merged {role}"),
                                   metrics={"Exposures": len(self.refs[role]),
                                            "Method": self.prep["reference_method"]})
        result["merge_trace"] = self.reference_trajectory(role, pixel_yx, progress, cancel, merged=merged)
        return result

    def _saved_doses(self):
        stage = self._checkpoint("normalized", _NORMALIZATION_OPTIONS)
        if stage is not None:
            diagnostics = stage.attrs["metadata"].get("normalization_diagnostics", [])
            if len(diagnostics) == len(self.files):
                for i, info in enumerate(diagnostics):
                    if "dose_roi_median" in info:
                        self._doses[i] = info["dose_roi_median"]
        return stage

    @staticmethod
    def _dose_median(beam):
        h, w = beam.shape
        return _dose_correct(beam, {}, (0, h, 0, w))[1]["dose_roi_median"]

    def _raw_transmission_windows(self, index, windows, reference_windows, counts, options, backend,
                          threshold, ncore, cancel):
        """Read exact pre-dose transmission in small detector windows."""
        h, w = self.frame_shape
        radius = NORMALIZATION_POLICY["repair_size"] // 2
        halo = options["size"] // 2 if backend else 0
        originals = None
        filtered = None
        if backend and (backend == "tomopy" or threshold == "auto"):
            originals = _read(self.files[index], self.crop, self.binning, ncore=ncore)
            if backend == "tomopy":
                filtered = _filter_frame(originals, options, threshold, ncore)[0]
            else:
                threshold = estimate_outlier_threshold(
                    originals, size=options["size"], sigma_multiplier=options["threshold"],
                    calibration_frames=1,
                )
        for y0, y1, x0, x1 in windows:
            _cancel(cancel)
            low, high, left, right, white, dark = reference_windows[y0, y1, x0, x1]
            if counts is not None:
                raw = np.asarray(counts[index, low:high, left:right], np.float32)
            elif filtered is not None:
                raw = filtered[low:high, left:right]
            else:
                first, last = max(0, low - halo), min(h, high + halo)
                xfirst, xlast = max(0, left - halo), min(w, right + halo)
                raw = (originals[first:last, xfirst:xlast] if originals is not None else
                       _read(self.files[index], self.crop, self.binning, (first, last),
                             col_slice=(xfirst, xlast), ncore=ncore))
                if backend:
                    if not np.isfinite(raw).all():
                        # Production fills nonfinite counts using a global frame
                        # sample before applying the median filter.
                        from neutron_imaging_tools.filtering import _finite_working_frame

                        if originals is None:
                            originals = _read(self.files[index], self.crop, self.binning, ncore=ncore)
                        originals, _ = _finite_working_frame(originals)
                        raw = originals[first:last, xfirst:xlast]
                    raw = _filter_frame(raw, options, threshold, ncore)[0]
                    raw = raw[low - first:high - first, left - xfirst:right - xfirst]
            tile = normalize(raw, white, dark)
            values = tile[y0 - low:y1 - low, x0 - left:x1 - left].copy()
            # Match production repair for the requested pixels, with original
            # neighbors on both axes and clipped physical detector boundaries.
            for row, col in np.argwhere(~np.isfinite(values)):
                _cancel(cancel)
                y, x = y0 - low + row, x0 - left + col
                area = tile[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
                finite = area[np.isfinite(area)]
                if not finite.size:
                    raise ValueError(
                        f"Nonfinite transmission in view {index + 1}, detector pixel "
                        f"({row + y0}, {col + x0}) has no finite support."
                    )
                values[row, col] = np.median(finite)
            yield values

    def _transmission_views(self, indices, progress, cancel, *, rows=None, normalized_filter=None):
        """Read detector windows and optionally apply dose and transmission filtering."""
        _cancel(cancel)
        h, w = self.frame_shape
        roi = tuple(self.prep["dose_roi"]) if self.prep["dose_roi"] is not None else None
        normalized = self._saved_doses() if normalized_filter is not None else None
        flat = normalized if normalized is not None else self._flat_checkpoint()
        raw = self._checkpoint("raw_filtered", _RAW_FILTER_OPTIONS) if flat is None else None
        flat_array = flat["projections"] if flat is not None else None
        counts = raw["projections"] if raw is not None else None
        options = outlier_options(self.prep["outliers"])
        live_raw = flat is None and counts is None
        backend = (_resolve_backend(options["backend"], options["size"])
                   if live_raw and options["enabled"] else None)
        threshold = options["dif"]
        if backend and threshold == "auto" and options["threshold_mode"] == "shared":
            self._require_preview_memory(int(np.prod(self.native_shape)) * 8 +
                                         int(np.prod(self.frame_shape)) * 4 + 48 * _MIB,
                                         "Transmission threshold calibration")
            threshold = self._raw_preview_threshold(
                options, "projection", 0, lambda i: self._raw(i, cancel), progress, cancel,
            )
        row_window = (*rows, 0, w) if rows is not None else None
        if normalized_filter is not None:
            filter_options, filter_threshold = normalized_filter
            # TomoPy-style bright and dark passes each consume a filter radius.
            margin = 2 * (filter_options["size"] // 2)
            filter_start, filter_stop = max(0, rows[0] - margin), min(h, rows[1] + margin)
            row_window = (0, h, 0, w) if filter_threshold == "auto" else (filter_start, filter_stop, 0, w)
            keep = slice(rows[0] - filter_start, rows[1] - filter_start)
        if normalized is not None:
            roi = None
        windows = [window for window in (roi, row_window) if window is not None]
        reference_windows = {}
        radius = NORMALIZATION_POLICY["repair_size"] // 2
        if flat is None:
            white, dark = self._normalization_references(progress, cancel, windowed=True)
            for window in windows:
                y0, y1, x0, x1 = window
                low, high = max(0, y0 - radius), min(h, y1 + radius)
                left, right = max(0, x0 - radius), min(w, x1 + radius)
                reference_windows[window] = (
                    low, high, left, right,
                    white[low:high, left:right], dark[low:high, left:right],
                )
        limits = detect_local_limits()
        available = self._preview_available_bytes(limits)
        halo = radius + (options["size"] // 2 if backend else 0)
        window_pixels = sum((y1 - y0 + 2 * halo) * (x1 - x0 + 2 * halo)
                            for y0, y1, x0, x1 in windows)
        # A compressed TIFF may still decode its native image. A raw filter
        # may need full counts for calibration, backend support or NaN filling.
        worker_bytes = 4 * _MIB + 64 * window_pixels
        if live_raw:
            worker_bytes += int(np.prod(self.native_shape)) * 8
        if backend:
            worker_bytes += int(np.prod(self.frame_shape)) * (32 if backend == "tomopy" else 12)
        if normalized_filter is not None:
            worker_bytes += (filter_stop - filter_start) * w * 48
            if filter_threshold == "auto":
                worker_bytes += 48 * _MIB
        row_count = rows[1] - rows[0] if rows is not None else 0
        output_bytes = len(self.files) * row_count * w * 4 * 3
        reserve = max(32 * _MIB, available // 10) + output_bytes
        max_workers = (available - reserve) // worker_bytes
        self._require_preview_memory(reserve + worker_bytes, "Transmission preview", available)
        workers = min(len(indices), self.ncore, limits.get("cpus", self.ncore), max_workers)
        ncore = min(self.ncore, limits.get("cpus", self.ncore)) if workers == 1 else 1
        before = np.empty((len(self.files), row_count, w), np.float32) if rows is not None else None
        _emit(progress, 0, f"Reading transmission windows · {workers} workers")

        def evaluate(index):
            _cancel(cancel)
            need_dose = roi is not None and not np.isfinite(self._doses[index])
            windows = []
            if need_dose:
                windows.append(roi)
            if row_window is not None:
                windows.append(row_window)
            if flat_array is not None:
                values = (np.asarray(flat_array[index, a:b, c:d], np.float32)
                          for a, b, c, d in windows)
            else:
                values = self._raw_transmission_windows(index, windows, reference_windows, counts, options,
                                                backend, threshold, ncore, cancel)
            dose = self._dose_median(next(values)) if need_dose else self._doses[index]
            data = next(values) if rows is not None else None
            if normalized_filter is not None:
                if roi is not None:
                    data = data / np.float32(dose)
                dif = filter_threshold
                if dif == "auto":
                    dif = estimate_outlier_threshold(
                        data, size=filter_options["size"], sigma_multiplier=filter_options["threshold"],
                        calibration_frames=1,
                    )
                    data = data[filter_start:filter_stop]
                data = _filter_frame(data, filter_options, dif, ncore)[0][keep].copy()
            _cancel(cancel)
            return index, dose, data

        def collect(result, completed):
            index, dose, data = result
            self._doses[index] = dose
            if before is not None:
                before[index] = data
            _emit(progress, completed / len(indices), f"Read transmission support for {completed}/{len(indices)} views")

        if workers <= 1:
            for completed, index in enumerate(indices, 1):
                collect(evaluate(index), completed)
            return before
        # Keep only one outstanding view per worker. Cancellation never queues
        # the remainder of a large acquisition, and workers share references.
        remaining = iter(indices)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(evaluate, next(remaining)) for _ in range(workers)}
            completed = 0
            while pending:
                _cancel(cancel)
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    _cancel(cancel)
                    completed += 1
                    collect(future.result(), completed)
                    _cancel(cancel)
                    index = next(remaining, None)
                    if index is not None:
                        pending.add(pool.submit(evaluate, index))
        return before

    def _dose_trace(self, progress, cancel):
        angles = self._acquisition_angles(cancel)
        self._saved_doses()
        pending = np.flatnonzero(~np.isfinite(self._doses))
        if pending.size:
            self._transmission_views(pending, progress, cancel)
        return {"angles_deg": angles, "roi_median": self._doses.copy(),
                "dose_multiplier": 1.0 / self._doses}

    def dose_sinogram(self, row, progress=None, cancel_event=None):
        """Compare one detector row across selected views before and after dose correction."""
        if not 0 <= row < self.frame_shape[0]:
            raise ValueError("Choose a row inside the prepared detector.")
        if self.prep["dose_roi"] is None:
            raise ValueError("Draw an open-beam ROI before previewing dose correction.")
        _cancel(cancel_event)
        angles = self._acquisition_angles(cancel_event)
        stage = self._saved_doses()
        flat = self._flat_checkpoint()
        note = None
        if stage is not None and np.isfinite(self._doses).all():
            required = len(self.files) * self.frame_shape[1] * 4 * 3 + 32 * _MIB
            self._require_preview_memory(required, "Dose sinogram")
            _emit(progress, 0, "Reading the selected sinogram from saved normalization")
            after = np.asarray(stage["projections"][:, row, :], np.float32)
            if flat is None:
                before = after * self._doses[:, None].astype(np.float32)
                note = "The pre-dose sinogram was reconstructed from the saved float32 transmission and dose medians."
            else:
                before = np.asarray(flat["projections"][:, row, :], np.float32)
        else:
            before = self._transmission_views(range(len(self.files)), progress, cancel_event, rows=(row, row + 1))[:, 0, :]
            after = before / self._doses[:, None].astype(np.float32)
        _cancel(cancel_event)
        if self._source_stats() != self._fingerprint:
            raise RuntimeError("Input TIFFs changed while reading the preview. Refresh the source and try again.")
        x0, x1 = self.prep["dose_roi"][2:]
        row_before = np.empty(len(self.files), np.float32)
        row_after = np.empty_like(row_before)
        for index in range(len(self.files)):
            _cancel(cancel_event)
            if not np.isfinite(after[index]).all():
                raise ValueError(f"Nonfinite normalized sinogram in view {index + 1}")
            row_before[index] = np.median(before[index, x0:x1])
            row_after[index] = np.median(after[index, x0:x1])
        trace = {
            "projection_index": np.arange(len(self.files)), "angles_deg": angles,
            "roi_median": self._doses.copy(), "dose_multiplier": 1.0 / self._doses,
            "row_before_median": row_before, "row_after_median": row_after, "full_acquisition": True,
        }
        metrics = {}
        for phase, medians in (("before", row_before), ("after", row_after)):
            average = np.mean(medians, dtype=np.float64)
            if average > 0:
                metrics[f"Row CV {phase} dose (%)"] = 100 * np.std(medians, dtype=np.float64) / average
        height, width = before.shape
        comparison = {
            "before": before, "after": after, "metrics": metrics, "trace": trace,
            "before_label": "Before open-beam dose correction",
            "after_label": "After open-beam dose correction",
            "display_stride": (1, 1), "frame_shape": before.shape, "comparable": True,
            "display_extent": (0, 0, width, height), "detector_row": row, "angles_deg": angles,
        }
        if note:
            comparison["note"] = note
        _emit(progress, 1.0, "Dose sinogram ready")
        return comparison

    def _preview_normalized_frame(self, index, progress, cancel, *, return_counts=False,
                                  references=None, apply_dose=True):
        """Normalize one complete view in tiles using native calibration support."""
        h, w = self.frame_shape
        options = outlier_options(self.prep["outliers"])
        source_bytes = int(np.prod(self.native_shape)) * 8
        self._require_preview_memory(source_bytes + h * w * 4 * 6 + 84 * _MIB,
                                     "Single-view normalization")
        flat = self._flat_checkpoint()
        if flat is not None:
            before = self._filtered_projection(index, progress, cancel)[0] if return_counts else None
            output = np.asarray(flat["projections"][index], np.float32)
            diagnostics = flat.attrs["metadata"].get("normalization_diagnostics", [])
            info = dict(diagnostics[index]) if len(diagnostics) == len(self.files) else {}
            if apply_dose:
                output, info = _dose_correct(output, info, self.prep["dose_roi"])
            if "dose_roi_median" in info:
                self._doses[index] = info["dose_roi_median"]
            return before, output, info
        if references is None:
            references = self._normalization_references(progress, cancel)
        white, dark = references
        before = np.empty(self.frame_shape, np.float32) if return_counts else None
        output = np.empty(self.frame_shape, np.float32)
        saved = self._checkpoint("raw_filtered", _RAW_FILTER_OPTIONS)
        threshold = (self._raw_preview_threshold(options, "projection", index,
                                                lambda i: self._raw(i, cancel), progress, cancel)
                     if options["enabled"] and saved is None else None)
        raw_halo = 2 * (options["size"] // 2) if threshold is not None else 0
        radius = NORMALIZATION_POLICY["repair_size"] // 2
        fill_value = None
        invalid_total = repaired_total = 0
        original = (np.asarray(saved["projections"][index], np.float32)
                    if saved is not None else self._raw(index, cancel))
        for start in range(0, h, 128):
            _cancel(cancel)
            stop = min(start + 128, h)
            low, high = max(0, start - radius), min(h, stop + radius)
            first, last = max(0, low - raw_halo), min(h, high + raw_halo)
            raw = original[first:last]
            if threshold is not None:
                if not np.isfinite(raw).all():
                    if fill_value is None:
                        sample = original[::max(1, h // 256), ::8]
                        finite = sample[np.isfinite(sample)]
                        fill_value = float(np.median(finite)) if finite.size else 0.
                        del sample, finite
                    raw = np.where(np.isfinite(raw), raw, np.float32(fill_value))
                raw, _ = _filter_frame(raw, options, threshold, self.ncore)
            selected = slice(start - low, stop - low)
            counts = raw[low - first:high - first]
            tile = normalize(counts, white[low:high], dark[low:high])
            if before is not None:
                before[start:stop] = counts[selected]
            roi = output[start:stop]
            roi[...] = tile[selected]
            denominator = white[start:stop] - dark[start:stop]
            invalid_total += np.count_nonzero(~np.isfinite(denominator) | (denominator <= 0))
            # Read original neighbor support. Writing repaired pixels only to
            # the output preserves the same local repair as the production path.
            missing = np.argwhere(~np.isfinite(tile[selected]))
            repaired_total += len(missing)
            for row, col in missing:
                y = start - low + row
                area = tile[max(0, y - radius):y + radius + 1,
                            max(0, col - radius):col + radius + 1]
                finite = area[np.isfinite(area)]
                if not finite.size:
                    raise ValueError(f"Nonfinite transmission at detector pixel ({start + row}, {col}) has no finite support.")
                roi[row, col] = np.median(finite)
        info = {"invalid_reference_pixels": int(invalid_total),
                "repaired_nonfinite_pixels": int(repaired_total)}
        if apply_dose:
            output, info = _dose_correct(output, info, self.prep["dose_roi"])
        if "dose_roi_median" in info:
            self._doses[index] = info["dose_roi_median"]
        return before, output, info

    def _saved_flat_comparison(self, index, progress, cancel):
        flat = self._flat_checkpoint()
        raw = self._checkpoint("raw_filtered", _RAW_FILTER_OPTIONS)
        if flat is None or raw is None:
            return None
        h, w = self.frame_shape
        rows = min(h, 128)
        display_step = max(1, (max(h, w) + 1535) // 1536) if self.downsample else 1
        display_bytes = ((h + display_step - 1) // display_step *
                         ((w + display_step - 1) // display_step) * 8)
        self._require_preview_memory(display_bytes + rows * w * 16 + 32 * _MIB,
                                     "Single-view normalization")
        comparison = _FieldComparison(self.frame_shape, comparable=False, downsample=self.downsample)
        counts, transmission = raw["projections"], flat["projections"]
        for start in range(0, h, rows):
            _cancel(cancel)
            stop = min(start + rows, h)
            comparison.add(start, counts[index, start:stop, :], transmission[index, start:stop, :])
            _emit(progress, stop / h, "Reading saved normalization")
        diagnostics = flat.attrs["metadata"].get("normalization_diagnostics", [])
        info = diagnostics[index] if len(diagnostics) == len(self.files) else {}
        return comparison.result("Projection counts", "Normalized transmission",
                                 metrics=_normalization_metrics(info))

    def _normalization_comparison(self, index, progress, cancel, *, dose, full_dose_trace):
        if dose is None:
            saved = self._saved_flat_comparison(index, progress, cancel)
            if saved is not None:
                return saved
        before, uncorrected, info = self._preview_normalized_frame(
            index, progress, cancel, return_counts=dose is None, apply_dose=False,
        )
        if dose is None:
            return self._pair(
                before, uncorrected, ("Projection counts", "Normalized transmission"),
                comparable=False, metrics=_normalization_metrics(info),
            )
        after, info = _dose_correct(uncorrected.copy(), info, dose)
        self._doses[index] = info["dose_roi_median"]
        if full_dose_trace:
            trace = self._dose_trace(progress, cancel)
            trace.update(projection_index=np.arange(len(self.files)), full_acquisition=True)
        else:
            trace = {"projection_index": [index], "angles_deg": [self.projection_angle(index)],
                     "roi_median": [info["dose_roi_median"]],
                     "dose_multiplier": [info["dose_multiplier"]], "full_acquisition": False}
        metrics = _normalization_metrics(info)
        metrics.update({"Open-beam median before dose": info["dose_roi_median"],
                        "Dose multiplier": info["dose_multiplier"]})
        return self._pair(
            uncorrected, after, ("Normalized transmission", "After open-beam dose correction"),
            metrics=metrics, trace=trace,
        )

    def pre_dose_projection(self, index, progress=None, cancel_event=None):
        """Normalized, pre-dose transmission for one view, for open-beam ROI placement.

        Reuses a saved flat-corrected (or undosed normalized) checkpoint when
        present; otherwise normalizes the view in memory with the current
        reference and raw-filter settings. Never applies dose correction.
        """
        self._index(index)
        _, transmission, _ = self._preview_normalized_frame(
            index, progress, cancel_event, apply_dose=False,
        )
        return {
            "image": transmission,
            "index": int(index),
            "count": len(self.files),
            "angle_deg": float(self.projection_angle(index)),
            "source_file": self.files[index],
            "domain": "transmission",
            "saved": self._flat_checkpoint() is not None,
        }

    def _normalized_preview_input(self, index, progress, cancel):
        saved = self._checkpoint("normalized", _NORMALIZATION_OPTIONS)
        if saved is not None:
            return np.asarray(saved["projections"][index], np.float32)
        return self._preview_normalized_frame(index, progress, cancel)[1]

    def _preview_outlier_tiles(self, before, options, index, progress, cancel, *, row_range=None):
        h, w = self.frame_shape
        if not options["enabled"]:
            return
        threshold = options["dif"]
        if threshold == "auto":
            if options["threshold_mode"] == "shared":
                key = ("normalized_outliers", "projection")
                if key not in self._calibrations:
                    self._calibrations[key] = _calibrate_filter(
                        lambda i: before if i == index else self._normalized_preview_input(i, progress, cancel),
                        len(self.files), self.frame_shape, options, cancel,
                    )[0]
                threshold = self._calibrations[key]
            else:
                threshold = estimate_outlier_threshold(
                    before, size=options["size"], sigma_multiplier=options["threshold"], calibration_frames=1,
                )
        halo = 4 * (options["size"] // 2)
        first, last = (0, h) if row_range is None else row_range
        tile_bytes = w * min(h, min(128, last - first) + 2 * halo) * 96
        available = self._preview_available_bytes()
        reserve = max(32 * _MIB, available // 10)
        self._require_preview_memory(reserve + tile_bytes, "Transmission outlier preview", available)
        bands = range(first, last, 128)
        workers = min(self.ncore, len(bands), (available - reserve) // tile_bytes)

        def filter_band(start):
            _cancel(cancel)
            stop = min(start + 128, last)
            low, high = max(0, start - halo), min(h, stop + halo)
            filtered, _ = _filter_frame(
                before[low:high], options, threshold, self.ncore if workers == 1 else 1,
            )
            return start, stop, filtered, slice(start - low, stop - low), threshold

        yield from _ordered_parallel(filter_band, bands, workers, cancel)

    def _attenuation_input(self, index, progress, cancel):
        prepared = self._checkpoint("preprocessed", _STRIPED_OPTIONS | {"denoise", "denoise_params"})
        if prepared is not None:
            return np.asarray(prepared["projections"][index], np.float32), "Saved prepared transmission"
        if self.prep["ring_method"] != "none" and self._checkpoint("striped", _STRIPED_OPTIONS) is None:
            raise ValueError("Process Stripes first to include stripe correction in attenuation.")
        image, _ = self._before_denoising(index, progress, cancel)
        return self._denoise_frame(image, self.prep["denoise"], self.prep["denoise_params"], progress, cancel)

    def _before_denoising(self, index, progress, cancel):
        if self.prep["ring_method"] != "none":
            stage = self._checkpoint("striped", _STRIPED_OPTIONS)
            if stage is None and (self._checkpoint_recipe or {}).get("denoise") == "none":
                stage = self._checkpoint("preprocessed", _STRIPED_OPTIONS)
            if stage is not None:
                return (np.asarray(stage["projections"][index], np.float32),
                        "Denoising input includes the saved stripe correction.")
            note = ("Denoising tested in isolation on the selected projection before stripe correction. "
                    "Prepare through stripe removal to preview both together.")
        else:
            note = None

        options = outlier_options(self.prep["normalized_outliers"])
        if options["enabled"]:
            stage = self._checkpoint("filtered", _STRIPE_INPUT_OPTIONS)
            if stage is not None:
                return np.asarray(stage["projections"][index], np.float32), note
        before = self._normalized_preview_input(index, progress, cancel)
        if not options["enabled"]:
            return before, note
        return self._filter_transmission_input(before, options, index, progress, cancel), note

    def _filter_transmission_input(self, before, options, index, progress, cancel):
        after = np.empty_like(before)
        for start, stop, tile, selected, _ in self._preview_outlier_tiles(before, options, index, progress, cancel):
            after[start:stop] = tile[selected]
        return after

    def _bm3d_preview(self, before, params, progress, cancel):
        from neutron_imaging_tools.denoising import denoise_image

        _emit(progress, 0, f"Denoising the selected projection · {self.ncore} Rayon threads")
        try:
            return denoise_image(before, "bm3d_cpu", params, cancel_event=cancel,
                                 **self._denoise_options()), None
        except MemoryError:
            # Keep the same transmission-space noise calibration and evaluate
            # every pixel in overlapping native-width areas.
            from skimage.restoration import estimate_sigma

            settings = dict(params)
            if settings.get("sigma") is None or settings.get("sigma") == "auto":
                stride = max(1, (max(before.shape) + 511) // 512)
                settings["sigma"] = float(estimate_sigma(before[::stride, ::stride],
                                                          channel_axis=None, average_sigmas=True))
            halo = settings.get("patch_size", 8) + settings.get("search_window", 24)
            h = before.shape[0]
            self._require_preview_memory(before.nbytes + 32 * _MIB, "BM3D preview output")
            after = np.empty_like(before)
            rows = min(256, h)
            start = 0
            while start < h:
                _cancel(cancel)
                stop = min(h, start + rows)
                low, high = max(0, start - halo), min(h, stop + halo)
                try:
                    denoised = denoise_image(before[low:high], "bm3d_cpu", settings,
                                             cancel_event=cancel, **self._denoise_options())
                except MemoryError:
                    if rows <= 32:
                        raise
                    rows = max(32, rows // 2)
                    continue
                after[start:stop] = denoised[start - low:stop - low]
                start = stop
                _emit(progress, stop / h, f"Denoising the whole detector · {self.ncore} Rayon threads")
            return after, ("BM3D uses overlapping native-width tiles at this memory budget. "
                           "The full-frame run can differ near tile boundaries.")

    def _denoise_frame(self, before, method, params, progress, cancel):
        if method == "none":
            return before, None
        if method == "bm3d_cpu":
            return self._bm3d_preview(before, params, progress, cancel)
        if method == "bm3d_gpu":
            from neutron_imaging_tools.denoising import denoise_image

            _emit(progress, 0, "Denoising the selected projection · 1 CUDA GPU")
            return denoise_image(before, method, params, cancel_event=cancel,
                                 **self._denoise_options()), None
        self._require_preview_memory(before.nbytes * 6 + 48 * _MIB, "Projection denoising")
        values, _ = preprocess_projections(before[None], {
            "denoise": method, "denoise_params": params,
            "denoise_memory_budget_mb": self._preview_available_bytes() / _MIB,
        }, cancel_event=cancel)
        return values[0], None

    def compare_denoisers(self, index, candidates, progress=None, cancel_event=None):
        """Evaluate A and B sequentially on the same full detector projection."""
        self._index(index)
        cancel = cancel_event
        before, input_note = self._before_denoising(
            index, lambda fraction, message: _emit(progress, .4 * fraction, message), cancel,
        )
        results = []
        for i, (method, params) in enumerate(candidates):
            _cancel(cancel)

            def report(fraction, message):
                _emit(progress, .4 + .3 * (i + fraction), f"{'AB'[i]} · {message}")

            after, note = self._denoise_frame(before, method, params, report, cancel)
            result = self._pair(
                before, after, ("Input transmission", method),
                metrics={"Nonpositive transmission samples": int(np.count_nonzero(after <= 0))},
                note=note,
            )
            result.update(origin=(self.crop[0], self.crop[2]), binning=self.binning)
            results.append(result)
            del after
        _cancel(cancel)
        if self._source_stats() != self._fingerprint:
            raise RuntimeError("Input TIFFs changed while reading the preview. Refresh the source and try again.")
        _emit(progress, 1, "Denoising comparison ready")
        return results, input_note

    def compare(self, section, index=0, role="projection", progress=None, cancel_event=None,
                row=None, pixel_yx=None, full_dose_trace=False):
        """Preview the whole 2-D detector field of one selected exposure."""
        self._index(index)
        cancel = cancel_event
        _cancel(cancel)
        if section == "merge":
            result = self._merge_comparison(role, pixel_yx, progress, cancel)
        elif section == "raw" and (role == "projection" or role in self.refs):
            result = self._raw_comparison(index, role, progress, cancel)
        elif section == "white_alignment" or (section == "raw" and role == "white_alignment"):
            h, w = self.frame_shape
            self._require_preview_memory(h * w * 4 * 11 + 96 * _MIB, "White alignment")
            before = self._filtered_reference("white", progress, cancel)[0]
            after, _ = self._normalization_references(progress, cancel)
            metrics = {"White alignment enabled": self.prep["white_alignment"] is not None}
            if self.reference_shift is not None:
                metrics.update(zip(("Row shift (prepared px)", "Column shift (prepared px)"), self.reference_shift))
            result = self._pair(before, after, ("Filtered white", "Aligned white"), metrics=metrics)
        elif section in {"normalization", "normalization_only"}:
            dose = self.prep["dose_roi"] if section == "normalization" else None
            result = self._normalization_comparison(
                index, progress, cancel, dose=dose, full_dose_trace=full_dose_trace,
            )
        elif section == "normalized_outliers":
            before = self._normalized_preview_input(index, progress, cancel)
            options = outlier_options(self.prep["normalized_outliers"])
            labels = "Normalized transmission", "After transmission outlier filter"
            if options["enabled"]:
                comparison = _FieldComparison(before.shape, map_outliers=True, downsample=self.downsample)
                bright = dark = remaining = 0
                for start, stop, tile, selected, threshold in self._preview_outlier_tiles(
                    before, options, index, progress, cancel,
                ):
                    target, filtered = before[start:stop], tile[selected]
                    repeat, _ = _filter_frame(tile, options, threshold, self.ncore)
                    bright += np.count_nonzero(target > filtered)
                    dark += np.count_nonzero(target < filtered)
                    remaining += np.count_nonzero(repeat[selected] != filtered)
                    comparison.add(start, target, filtered)
                result = comparison.result(*labels, metrics={
                    "Threshold": threshold, "Bright samples replaced": int(bright),
                    "Dark samples replaced": int(dark),
                    "Remaining candidates at the same threshold": int(remaining),
                })
            else:
                result = self._pair(
                    before, before, labels, metrics={"Filter enabled": False}, map_outliers=True,
                )
        elif section == "attenuation":
            before, note = self._attenuation_input(index, progress, cancel)
            after = -np.log(np.maximum(before, ATTENUATION_FLOOR))
            result = self._pair(
                before, after, ("Prepared transmission", "Attenuation · −log(T)"),
                comparable=False, note=note,
                metrics={"Transmission floor": ATTENUATION_FLOOR,
                         "Pixels below floor": int(np.count_nonzero(before < ATTENUATION_FLOOR))},
            )
        elif section == "denoise":
            before, note = self._before_denoising(index, progress, cancel)
            method = self.prep["denoise"]
            params = self.prep["denoise_params"]
            after, detail = self._denoise_frame(before, method, params, progress, cancel)
            note = " ".join(filter(None, (note, detail)))
            result = self._pair(
                before, after, ("Before projection denoising", "Denoised transmission"),
                metrics={"Nonpositive transmission samples": int(np.count_nonzero(after <= 0))},
                note=note,
            )
        else:
            raise ValueError(f"Unknown preparation preview section or image role: {section}, {role}")
        _cancel(cancel)
        if self._source_stats() != self._fingerprint:
            raise RuntimeError("Input TIFFs changed while reading the preview. Refresh the source and try again.")
        result.update(origin=(self.crop[0], self.crop[2]), binning=self.binning)
        _emit(progress, 1.0, "Preview comparison ready")
        return result
