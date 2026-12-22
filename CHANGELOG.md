# Changelog

Notable user-facing changes are recorded here. This project is still evolving,
so early releases summarize major capabilities rather than every interface
adjustment.

## 0.5.0 · 22 December 2026

- Run crop, denoise and ring removal as a local or Slurm batch. Keep a
  postprocessed volume per source and preserve named versions with Save as.
  Add optional volumetric BM4D denoising.
- Open completed postprocessing results from Jobs / Activity and review
  recorded settings in the viewer's History tab.
- Export TIFF, OME-TIFF or HDF5 after a Slurm postprocessing job completes.
  Configure local project and volume export folders per environment.
- Inspect checkpoint sizes, clear preparation caches and recover interrupted
  Slurm reconstructions. Show completed slabs while a job runs and exclude
  queue time from elapsed runtime.
- Require Neutron Imaging Tools 0.2.10 or later for checkpoint retention and
  Slurm recovery.

## 0.4.2 · 18 December 2026

- Review prepared projections and sinograms and open completed local volumes.
- Fit rigid motion in Geometry, inspect per-view poses and optionally constrain
  horizontal displacement using a tracked cylindrical wall.
- Export registered transmission for external TomoCuPy reconstruction when
  pitch is disabled. Requires Neutron Imaging Tools 0.2.9 or later.

## 0.4.0 · 16 December 2026

- Match detector texture at chosen spots or across a grid, inspect matches, and optionally correct in-plane rotation before radiography normalization.
- Inspect full-resolution changes behind outlier maps, compare regions and profiles across processing and review, and explore repeated exposures.
- Try bounded tomography subsets in RAM and transfer recipes with ordered TIFF checksums. Disk cache remains the production default.
- Reprocess completed radiography steps or discard edits before continuing.

See [processing trials and measurements](docs/processing-trials.md).

- Run radiography for all groups at once or advance one step at a time.
  Revisit intermediate results in the same session.
- Crop, inspect white-field alignment and draw shared or per-group dose
  regions in the main window. Browse groups with the sample slider.
- Merge large mappable TIFFs in row blocks and use temporary disk storage
  for intermediate results. Keep native resolution for analysis and export.
- Choose any processed group, merged counts or reference in Analyze and export.

## 0.3.0 - 2026-12-15

- Review all radiography steps in Overview, reuse portable JSON settings,
  preview individual steps and run the dataset in memory.
- Group sample exposures by name and scan UID, combine matching names across
  scans when requested, and choose whether to search subfolders.
- Align merged white fields to individual samples using detector defects.
  Record the measured shifts in normalization diagnostics.
- Stream mean merges and reuse TIFF headers. Reopen small reductions by
  verifying and reprocessing the original TIFFs.
- Keep processing controls stable during submissions and report iterative
  LEAP progress. Respect local and Slurm resource limits.

- Add persistent Light, Dark, and System appearance modes under **View → Theme**.
- Apply theme colors to the Qt interface and all image, histogram, profile, and
  tomography plot axes, including live mode switching.

## 0.2.0 - 2026-08-12

- Add the staged radiography reduction workflow with reference merging, filtering,
  dose normalization, transmission, and attenuation processing.
- Add queued multiprocessing with configurable core usage and detailed progress.
- Add interactive image levels, gamma and color maps, measurement/profile tools,
  crop-aware single and batch exports, and processing metadata.
- Add the tomography preparation workspace, reconstruction trials, LEAP/TomoPy
  backend detection, and portable JSON recipes for cluster workflows.
- Add the `neutron-imaging-gui` command, automatic package version reporting, and
  Conda packaging for the `seanfayfar` channel.
