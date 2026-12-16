# Unifying radiography and tomography processing

**Created** 16 December 2026 · **Updated** 16 December 2026

Design proposal · Companion [shared analysis plan](shared-image-analysis.md)

## Objective

Keep the radiography workflow familiar from Dataset through Review. Apply the same controls, measurement tools and step behavior to tomography preparation while preserving angle order, geometry, sinograms, reconstruction and cluster execution. A local test should produce a portable processing recipe without requiring a full preparation cache.

## First screen in Tomography Dataset

Place **Processing resources** above Continue, alongside the existing storage estimate.

| Control | Proposed behavior |
| --- | --- |
| Working storage | **RAM** for small tests or **Disk cache** for resumable preparation. Keep Disk cache as the initial default and for existing projects. |
| Target | Local or Cluster. Storage and target are independent. |
| Compute | CPU, GPU when supported, or Auto. Show actual backend, dependencies and available device memory. |
| Scope | Selected projection, representative angles, detector rows, or full scan. Show exactly which indices, angles, crop and binning are included. |
| Limits | Host RAM, CPU workers, GPU memory allowance and cache location when applicable. |
| Estimate | Peak working RAM, estimated temporary and retained disk usage, free space, and whether restart is available. Recompute after changes. |

Example path for the operator

1. Select local CPU, RAM and representative angles. Test crop, reference correction, dose ROIs and denoising. Use a narrow detector-row range across **all** angles for stripe checks.
2. Save the recipe with ROI definitions, calibration, grouping, operator order and algorithm parameters. Keep test scope separate from production scope.
3. Open on the cluster, map source paths, verify source identities and angle ordering, then choose Disk cache and available compute. Show a summary of changed paths, backend and scope. Require an explicit choice of full scan before submitting a subset recipe for production.
4. Validate a small matching subset before the full run. Compare numerical outputs and ROI statistics. Submit through the existing cluster controls. Resume verified checkpoints after interruptions.

## Common workflow contract

- Enter a tab to load its input. Reuse valid upstream data. If prerequisites are missing, explain the work required before a large computation. Never launch a cluster job on tab entry.
- **Preview step** evaluates one group, projection or valid row subset. **Process all** applies the step to the selected scope and stays on the tab. Display the scope and progress. Offer **Continue** after success or **Skip** for disabled operations. Keep Process all and Continue on one row.
- Share the slider, Previous/Next buttons, linked image axes, input/output comparison, analysis panel and stale-result feedback. Preserve zoom on compatible grids. ROI edits update measurements only. Dose correction runs on explicit action.
- Returning to a completed step displays its stored output. Parameter changes invalidate dependent stages. Display-only edits never invalidate processing. Canceling a run leaves the last complete result accessible.

## What to share and what to preserve

| Capability | Shared behavior | Mode-specific behavior |
| --- | --- | --- |
| Dataset and crop | TIFF discovery, refresh, native rectangle, orientation and coordinate mapping | Radiography groups by sample. Tomography preserves angle indices, projection selection and binning. |
| Merge and references | Repeat statistics, white/dark handling, raw outlier settings | Only merge tomography exposures explicitly identified as repeats at one angle. Never average distinct angles. |
| Alignment and normalization | Common controls, diagnostics and verified equivalent mathematical kernels | Retain per-group versus projection or reference alignment semantics. Compare existing implementations before consolidating. |
| Dose | Shared ROI editor, preview, trend and optional recorded power | Preserve current estimators, coordinate conventions and correction order. Identify the estimator in the recipe. |
| Transmission filtering and denoising | Controls, before/after comparison, metrics and parameter validation | Respect methods requiring angular neighborhoods, detector rows or GPU batches. |
| Stripe correction | Analysis display and residual inspection | Tomography only. A single projection cannot validate a sinogram operation. |
| Attenuation and review | Units, clipping diagnostics, export styling and saved analysis | Preserve the existing point of log conversion. Avoid applying it twice. Tomography continues to geometry, trials, reconstruction and volume review. |

A common tab does not require a separate full data copy. Today tomography combines some operations at checkpoint boundaries, including raw filtering during normalization. Keep those boundaries until equivalent intermediate reads and end-to-end comparisons are tested.

## Storage and execution design

**RAM.** Keep references, working blocks and requested results within a preflight budget. Include decoder buffers, scratch arrays, concurrent workers, GPU transfers and display caches. Release unneeded intermediates. Mark evicted steps for explicit recomputation. No hidden persistent preparation checkpoints. If an operation requires more memory than available, offer a smaller scope, fewer workers or Disk cache before starting. Saving a recipe does not save RAM-only arrays. Offer explicit promotion of completed results to a persistent checkpoint.

**Disk cache.** Reuse the existing sharded Zarr preparation and restart infrastructure. Chunk for the operation being performed. Write incomplete results separately and publish only after validation. Reuse a stage only when source identities, angle order, scope, geometry, calibration, upstream parameters and algorithm versions match. Keep preview subsets separate from full runs. Show checkpoint sizes, dependencies, retention and safe cleanup choices.

**Radiography.** Preserve its current one-group-at-a-time processing, temporary mapped planes, bounded previews and lossless named-project checkpoints. Avoid forcing a persistent tomography-style checkpoint for every radiography stage.

**Cluster and GPU.** Keep execution settings outside scientific settings. Some methods may require durable storage or a specific device. Disable unsupported combinations with a reason. Validate scheduler resources, environment, shared paths and write access on the target. Do not silently change algorithms or rely on a local RAM object being available to a remote job.

## Implementation sequence

1. **Freeze current behavior.** Capture representative inputs and expected arrays for both modes. Document operation order and which stage pairs are scientifically equivalent. Include dark-free data, shifted references, repeated angles and invalid pixels.
2. **Share the interface.** Extract navigation and comparison controls from `radiography_process.py` and `stage_dock.py`. Connect `prepare_review.py` and `prepare_stage_actions.py` through a stage descriptor covering inputs, preview scope, availability, execution and completion. Keep current engines working.
3. **Add a storage interface.** Define read region, write block, complete, invalidate and release operations. Wrap `preparation_storage.py`, `preparation_runs.py` and the neutron-imaging-tools backend first. Add a bounded RAM implementation for projection-local stages. Audit reconstruction consumers that currently require a run directory before enabling RAM beyond preparation.
4. **Integrate shared analysis.** Supply projection, sinogram and volume readers to the [analysis panel](shared-image-analysis.md). Reuse existing project and export metadata. Pilot the common controls on Normalize and Dose before migrating other tabs.
5. **Enable portable local trials.** Add resource selection, estimates, scope validation, recipe transfer and cluster preflight. Support all-angle row tests before full GPU processing. Preserve existing checkpoint-only paths until their RAM equivalents pass.
6. **Roll out incrementally.** Test local RAM against local disk, then compare supported GPU and cluster backends. Record tolerances by algorithm, runtime, peak RAM and disk usage. Keep current saved projects and checkpoint formats readable.

## Cross-mode display audit

**16 December 2026 · Required before migrating the outlier viewers.** Follow the [reproduction and acceptance tests](shared-image-analysis.md#outlier-replacement-display-audit) for both raw and normalized replacement. Radiography and tomography sample one intensity per preview block while flagging replacements anywhere in it. Give the common viewer a native tile reader for both RAM and disk storage. Verify equal coordinates, before/after values, signed changes and block counts across both storage modes. For row or sinogram views, identify projection angle and detector row explicitly. Mark block-only previews clearly if the backend cannot supply native values.

## Release criteria

- Same selected data, algorithm and parameters produce matching arrays within documented tolerances. Separate physical differences from display sampling.
- Processing one preview never launches the entire scan. Distinct projection angles remain distinct and ordered. A subset cannot be reopened as a complete production stage.
- A RAM run stays within the selected budget and writes no durable preparation data without consent. A disk run survives cancellation and resumes from the last verified stage.
- Reloading a project shows available, missing, stale and RAM-only stages honestly. Exported recipes reproduce the selected scientific settings after directory remapping.
- Existing radiography workflows, saved tomography runs and cluster submissions remain functional. Validate a representative local-to-cluster transfer before making the shared UI the default.
