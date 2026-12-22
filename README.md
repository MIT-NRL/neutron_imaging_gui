# Neutron Imaging GUI

A Qt application for neutron radiography and tomography. The new default is a
fully dark, resizable workspace with a project browser, contextual settings,
image comparisons, geometry trials, orthogonal volume views, and a jobs drawer.
The geometry view shows **top, middle, and bottom slices together**, with editable
depths and linked display levels/zoom.

For a source install, clone [NeutronImagingTools](https://github.com/MIT-NRL/NeutronImagingTools)
alongside this repository. Use the matching backend checkout for the workflow
and progress APIs. In an environment with Qt already installed, omit the
`desktop` extra.

```bash
python -m pip install -e '../NeutronImagingTools[workflow]' -e '.[desktop]'
```

Run it from this checkout:

```bash
python run_gui.py
```

In the current cluster environment, Qt and the existing imaging dependencies are
available in the `tomopy` environment:

```bash
conda run --no-capture-output -n tomopy python run_gui.py
```

Set `NIG_PROJECT_ROOT` and `NIG_VOLUME_EXPORT_ROOT` in the launch environment
to choose where new projects and volume exports default. Conda environment
variables can hold these paths for a single environment.

The workspace starts empty and runs processing when requested. Radiography
can merge and filter sample TIFFs alone, normalize with white fields, or apply
both white and dark corrections. **Merged counts only** skips normalization even
when references are loaded. Saving a named workspace also keeps a lossless
checkpoint of completed radiography results. Keep the sibling `.results`
directory with the project so Review can reopen without processing.
MAD adaptive is the default merge. Tomography requires white fields and uses
projection / white for preliminary scans without darks. Add dark fields and
prepare again for dark correction. The Image slider under the Dataset file
list scrubs through each group in both modes. Tomography supports lossless Zarr v3 stages, advanced preprocessing, measured center/roll,
actual top/middle/bottom reconstruction trials, and LEAP volume jobs locally or
through Slurm. Prepare includes reference merge choices and independent outlier
filters on raw projections plus merged white/dark references, and normalized transmission. Raw filtering defaults to the NIT kernel 5/auto sigma 8; normalized filtering
retains kernel 3/auto sigma 5. Saved explicit settings are preserved. An open-beam dose ROI can
be selected before the first preparation. `--demo` opens the synthetic design
demonstration.

Dataset **Continue** opens **Preprocessing → Overview**. Use **Export settings…**
on the first scan and **Import settings…** on the second. Check the crop,
binning, stride, projection limit and dose ROI. **Process all steps** runs
the enabled steps locally through attenuation. To run one Slurm job, select
**Cluster** under **Prepare on**, review the CPU and memory budgets and
choose **Submit all steps to cluster**. Check the cache folder before starting.
A completed branch can be reopened from Overview.

For step-by-step processing, choose **Start at Crop** or **Open** next to
any step. **Process step** runs through that step for the selected data.
Use **Continue** or **Skip** to advance. **Attenuation** previews transmission
alongside −log(T). If stripe removal is enabled, process **Stripes** before
previewing attenuation. Inspect the prepared scan in **Review**, then choose
**Continue to Geometry**.

**Run** opens completed volumes in **Recon Viewer**. Choose **X/Y/Z slices**,
**Compare**, **Analyze**, or **Export** without running any additional processing.

For optional processing, open **Postprocessing → Overview** and select Crop,
Denoise, and Ring Removal as needed.
Use **Open** to adjust a step and **Add to plan** to return. Choose **Local**
and **Process all steps**, or **Cluster** and **Submit all steps to cluster**.
Crop limits all later processing to the selected box. The batch saves one final
volume and keeps the original reconstruction. **Reprocess** restores the plan.

For individual steps, **Process all** runs on the entire selected volume.
Crop opens Denoise with the cropped volume. Denoise opens Ring Removal
with the filtered volume. **Skip** advances without changing the data.
Each successful operation replaces the **Postprocessed volume** for that reconstruction.
The original stays available. Use **Save as…** to preserve a named version
before trying another operation. In **Overview**, choose an operation in
**Processing history** and select **Reprocess** to rebuild its input and edit
its settings. In **Recon Viewer → History**, review the saved steps and settings.

[Selected-row iPod comparison](docs/research/ipod-stripe-preview.md)
Choose **Local / Cluster** in **Preprocessing**, and use **View → Resource budget…** for shared
CPU/memory/GPU settings. Previews use this CPU budget for independent views
and detector rows. The [local memory budget](docs/real-workflows.md#local-memory-planning)
covers the GUI, cached images and workers together. It defaults to 85% of
the detected allocation rounded down to whole GiB.
In **Preprocessing → Stripes**, choose **Vo · combined (GPU)** for CUDA ring removal.
A local preview or run needs CuPy and a visible NVIDIA GPU. A **Cluster**
preparation with this method requests at least one GPU and uses CuPy from
the configured cluster Python environment. See the [iPod timings and output
comparison](docs/stripe-removal-options.md#november-30-ipod-validation).

See the [real workflow guide](docs/real-workflows.md) and
[layout guide](docs/gui-preview.md). The [processing procedure](docs/processing-procedure.md)
explains stage order; [stripe-removal options](docs/stripe-removal-options.md)
compares the available methods.
The [workflow audit](docs/workflow-audit.md) records verification and open decisions. The [operator walkthrough](docs/gui-operator-walkthrough.md) tracks reproducible GUI issues from a tiny TIFF dataset.
The [illustrated tomography validation](docs/tomography-validation.md) compares
known phantom geometry, tilt correction, reconstruction methods and binned iPod
results, and records GPU memory planning, real Slurm submission and restart checks.
Native iPod preparation passed its former calibration failure after replacing
only nonfinite transmission from finite local neighbors.
See the workflow guide for scope and reproducibility.

Radiography **Process → Radiography denoising** offers generic CPU/GPU BM3D,
non-local means, BayesShrink wavelets, total variation and bilateral filtering.
The original transmission is preserved, with denoised and signed difference
views/exports; attenuation uses the denoised result when enabled. Dose correction
can be enabled before the first reduction. Draw its ROI on pre-dose transmission
and check the open beam across sample groups. Raw outlier defaults are a 5 px
kernel and 8σ threshold. Transmission defaults are 3 px and 5σ.
See [radiography denoising](docs/radiography-denoising.md).

Radiography uses **Dataset → Process → Review**. In Dataset, choose
whether to include subfolders. In **Process → Overview**, check the sample groups,
load or save processing settings, or choose **Process dataset** to run all groups
with temporary disk storage. By default, repeated exposures share a sample name and scan UID.
**Same name across UIDs** combines scans of the same sample.
Choose **Configure all steps** to set up the full recipe, or **Step by step**
to test the selected group with **Preview step**. By default, previews retain
every pixel. Hover over a replacement to read its original and corrected values.
For lighter previews, enable **View → Downsample radiography previews** and run
**Preview step** again. This saved preference limits new previews to 1,000 pixels
per side. Click a marked block to see all its replacements. Processing and Review
retain full resolution. **Process step** stays on the
current tab for inspection. Choose **Continue** or skip a disabled step.
Return to earlier tabs to inspect each result. Crop directly on the detector image.
Optional **Align** uses shared detector defects to shift the merged white field
for each sample before normalization. In **Dose**, draw an open-beam ROI on
the pre-dose image and scrub through the groups. Use **This group only** to
adjust its position for individual samples.
**Save variant…** runs all steps on one group. **Compare variants…** shows the
signed difference when the sample exposures and detector grids match.
In Review, each image has its own sample and product selector
and comparable images share the percentile or raw intensity controls.
In the right column, **Measure** shows a horizontal profile, vertical profile
or histogram of the cyan region and compares its values with the amber reference.
**Export** uses the same image and regions for figures (PNG, PDF, SVG), scientific
TIFFs and profile CSVs. It also offers batch output and measurement CSV or PNG.
See [radiography workflow](docs/radiography-workflow.md).
All 45 uploaded iPod radiography TIFFs passed cropped native-resolution reduction,
dose correction, TV denoising and a lossless checkpoint round trip in 72 seconds;
the open-beam ROI median transmission was 1.00023. This is an execution check,
not a recommended crop or optimal denoising setting for future datasets.
Local run data defaults to `runs/`; both `runs/` and optional generated
`artifacts/` are ignored by Git and are not needed to use this checkout.
In **Tomography → Dataset**, use **Estimate checkpoint storage…** to see the sizes
of projection stages, restart slabs, and the assembled volume before running.
Returning to earlier preparation settings reuses their run directory.
To reuse settings on another scan or computer, choose **File → Export processing
settings…**. In the same mode on the destination, load your dataset and choose
**File → Import processing settings…**. The JSON contains no images or source
paths. [See what transfers](docs/processing-trials.md#moving-processing-settings-between-computers).

Use **File → Open workspace** or `--project workspace.json` to restore your
workflow and its saved results. The workspace file points to checkpoints on disk,
including saved Prepare stages, geometry previews, trials and reconstructed
volumes. With **Also save a separate latest result** enabled, saving the
workspace preserves that reduction under `reductions/saved/`, so a later
reduction can update the latest cache while earlier workspaces retain their
results. Keep the referenced run folders available when reopening.
Geometry optionally offers a [tested learned center picker](docs/research/tested-tomography-methods.md).
TomoCuPy volume execution still needs an adapter.

In **Geometry → Fit 3D motion**, optionally reconstruct the three selected
rows with local LEAP FBP after fitting. **Accept geometry** records the center,
roll, correction mode and motion selection. Changes to these settings leave
the previous selection inactive. **Continue · Reconstruction Tuning** opens
**Setup** with the detector rows and geometry beside the variant settings.
Tuning and Run use the displayed working values even before acceptance.

In **Tomography → Run**, choose **Local** or **Cluster**. The cluster form
lists Slurm partitions and allowed GPU types. On ORCD, select multiple models to
keep matching nodes eligible while the job waits, or choose **Any GPU type**
for an unrestricted GPU request. The GUI submits one held job, configures
and verifies its GPU request, then releases it. A single model uses a
typed request directly. It estimates peak RAM from the
prepared dimensions, padded slab size, and reconstruction method. Use
**Select output crop…** to set the saved XY bounds and the depth controls to set Z.
New workspaces default to **Local**. For **Cluster**, ensure the compute node
can read the TIFFs, Python environment and recipe, and write to the run folder.
For cluster submissions, check **Email notifications** and enter one address
to receive Slurm messages when the job starts, ends or fails. Preprocessing
and Run share this setting, including when resuming a job. To prefill the
address locally, set `NIT_SLURM_EMAIL` before starting the GUI. Notifications
start unchecked. The address appears in the submitted job script only when
enabled and is excluded from workspace settings and processing recipes.

Select **Auto-retry new reconstructions twice** before submitting or manually
resuming a cluster reconstruction. By default the workspace must stay open.
Unchecking the option disarms GUI-managed retries. Opening a saved project or
discovering an existing job never enables automatic submissions for that job.
After a Slurm `NODE_FAIL`, the GUI excludes the reported node. After a
`TIMEOUT`, it doubles the time request, up to 6 hours on `mit_normal_gpu`
and 48 hours on `mit_preemptable`.
Both automatic retries and **Resume selected job** reuse the frozen recipe
and completed checkpoints. The interrupted chunk starts again. Cancellations,
out-of-memory errors and application crashes need manual review. For a
different GPU count or RAM request, submit again from Run with the new budget.

For unattended ORCD runs, also check **Keep retries active after closing (ORCD)**.
Slurm schedules a short CPU job on `mit_normal` after each eligible attempt.
The check needs the GUI checkout and Python environment on the shared filesystem.
It skips a superseded submission. The checkbox only affects future submissions.
To disarm an existing check, cancel its recovery job ID from **Jobs / Activity**
using `scancel <id>`. Check the attempt folder for `recovery-*.log` and reopen
the run folder to discover replacement jobs.

The status bar tracks the selected active job without opening the Jobs drawer.
The percentage estimates overall work across stages and slices. LEAP reports
the current iteration within each slab. The GUI reads progress twice a second,
so short iterations can pass between updates. Open **Jobs / Activity** to
inspect saved slices as slabs finish. **Chunking and memory** shows available
RAM within the local budget or requested cluster RAM, GPU memory when known,
and a suggested chunk size. **Use one chunk** selects the whole depth. Check
the peak estimates before launching.

**Use recommended RAM** reserves 15% of host memory as headroom. The LEAP
planner budgets three copies each of the padded float32 volume and the
detector rows needed for FBP. Iterative methods use a conservative 5×
multiplier on this chunk allowance. This is an empirical planning rule,
not a documented LEAP requirement. The installed LEAP 1.26 RWLS solver
with SQS keeps six volume arrays plus projection and temporary buffers.
See [LEAP FBP](https://leapct.readthedocs.io/en/latest/fbp.html) and
[iterative methods](https://leapct.readthedocs.io/en/latest/iterative_reconstruction.html).

Two large ORCD runs approached 32 GiB during initialization. The planner
uses that as a startup allowance, scaled down to at most four full input
stacks for smaller scans, with a minimum of twelve detector images. It uses
the larger of startup and FBP, then adds the extra iterative buffers, 1 GiB
of process overhead and one volume/projection buffer pair per additional
GPU. These allowances are estimates. GPU memory is budgeted per device.
Requested iterations affect runtime but do not multiply the buffer count.

Tuning scales elapsed time per sampled slice to the full detector height.
Promote a matching LEAP trial to see the full and selected depth estimates in
**Chunking and memory**. A measured seconds-per-slice entry overrides this rate.
Small samples include setup and padding overhead. Chunk size, GPU and storage
can change runtime. The estimate excludes queue time.

Open **Reconstructions → Partial volume** in the project tree to browse saved
axial slices, including after reopening the run. The tooltip lists saved ranges.
Gaps are marked unavailable. Once the final volume is committed it replaces
the partial entry.

After cancellation, select the attempt in **Jobs / Activity**. Its completed
chunks are listed by slice range and stored under the displayed
`checkpoints/chunk-<id>-<first slice>` directories. Choose **View saved slices**
to inspect them. **Resume selected job** uses the original settings and
reuses valid completed chunks. The interrupted chunk restarts.
Each completed reconstruction and its postprocessed volume use one file apiece, a
`.zarr.zip` with independently readable compressed chunks. Preparation caches
and resumable reconstruction slabs use sharded Zarr directories. Workspaces
can open saved volumes in either format.

In **Recon Viewer → X/Y/Z slices**, the axial, coronal, and sagittal views share percentile or raw
display levels, gamma, and colormap. The axial slider moves Z, the coronal slider
moves Y, and the sagittal slider moves X. Hover over a slider to highlight its
crosshair lines in the other views. The lines follow the drag, and releasing the
slider loads the slice in the background. **Drag crosshairs** also lets you move
the lines directly. **Tilt about X** resamples the views when the volume fits the
interactive read budget.

**Postprocessing → Denoise** offers Gaussian, median, CPU BM3D, total
variation and optional **BM4D · CPU · 3D volume**. BM3D uses the ORNL 2D
filter independently on each axial slice. BM4D filters overlapping 3D
regions of reconstructed data. For non-commercial use, install the
[BM4D package](https://pypi.org/project/bm4d/) with
`python -m pip install -e '.[volume-denoise]'` in the processing environment.
See [BM4D settings and preview limits](docs/real-workflows.md#volumetric-bm4d).

**Ring Removal** corrects radial rings in the reconstructed slices.
**Preview** shows the source, filtered slice, and signed difference with
linked zoom. **Process all** updates the **Postprocessed volume** under **Reconstructions**
and opens **Recon Viewer → Compare**, which aligns overlapping axial slices
of the postprocessed volume and the original.
In **Analyze**, choose **Axial (Z)**, **Coronal (Y)**, **Sagittal (X)**, or
**Oblique** to select the analysis plane. Use **Use viewer crosshair** to start
from the point marked in the volume viewer. Oblique X and Y tilt controls rotate
the section through the selected pivot in physical space. Draw an ROI to
measure a profile, export the section or ROI, or compute a Z projection from an
axial ROI.

The shared radiography and tomography figure export dialog previews the output
and shows the estimated size and file count. It supports PNG, PDF, and SVG
figures with colormap, intensity range, colorbar, axis labels, ticks, and DPI
controls. **Export → Export volume** opens a preview and format dialog for
a single OME-TIFF, plain multi-page TIFF, or HDF5 file. All volume
formats carry voxel sizes and reconstruction provenance. OME-TIFF embeds
standard X, Y, and Z physical pixel sizes, and HDF5 stores the chunked
`/volume` dataset with spacing attributes. Lossless compression options
depend on the selected format. Install the `volume-export` extra for HDF5
and TIFF LZW support when `h5py` and `imagecodecs` are absent.

For Dragonfly's native Image Loader, choose TIFF with no compression or LZW.
Confirm the three voxel sizes in Image Settings using the micrometer values
shown in the volume export dialog. The Dragonfly Bio-Formats add-on reads OME physical
sizes, and generic HDF5 requires a compatible importer.
[Dragonfly formats](https://www.theobjects.com/dragonfly/dfhelp/2024-1/Content/Key%20Features/Supported%20File%20Formats.htm)
· [Bio-Formats add-on](https://imagefly.app/dragonfly-prototype-apps/bioformatsloader-plugin/en/)

The existing processing interface remains available through **File → Classic
processing**, or `python run_gui.py --classic`. That workflow supports:

- selecting white-field, dark-field, and sample TIFF images;
- grouping repeated sample exposures by filename;
- optionally combining repeat scans of the same sample across Bluesky UID suffixes;
- robust merging through `NeutronImagingTools`;
- optional gamma filtering;
- optional open-beam ROI dose correction;
- white/dark transmission normalization and attenuation conversion; and
- previewing and exporting processed images.

Selecting a file automatically previews it. The viewer includes previous/next
navigation, percentile sliders for robust auto-levels, manual minimum/maximum
sliders, display gamma, selectable color maps, reset controls, and an always-visible
compact histogram with level markers. Display gamma and color mapping affect only
the viewer, not the processed arrays or exported TIFF values. Dose normalization
can use one shared open-beam ROI or remember a separate draggable ROI for every
sample group. Basic analysis overlays include an editable distance-measurement
line, physical pixel-size calibration from a known length, and a rectangular ROI
for live vertical-to-X or horizontal-to-Y mean/sum profiles.

The View menu provides persistent Light, Dark, and System themes. System mode
detects the desktop preference when the application starts, while explicit theme
changes update the Qt interface and image-analysis plots immediately.

Current images can be exported as cropped or full-resolution float TIFFs,
image-only PNGs, or Matplotlib-styled PNG figures with an optional colorbar.
Batch export can organize background references, combined samples, transmission,
and attenuation into separate folders. TIFF ImageDescription/Software tags and an
optional `metadata.json` record source files and TIFF tags, known exposure times,
processing settings and elapsed time, crop details, and GUI/NIT dependency versions.

The application keeps reduction jobs in a bounded FIFO queue so Qt remains
responsive. Within the active job, an optional process pool prepares independent
white-field, dark-field, and sample groups concurrently. The top-bar core setting
defaults to four processes; native worker threads are limited to avoid CPU
oversubscription. The progress bar and lower processing log track individual file
loads as well as each merge, gamma-filter, transmission, and attenuation stage.

## Classic tomography processing

The top-level **Tomography** tab provides a separate preparation and
reconstruction-testing workflow. It accepts either a dataset directory with
projection/reference patterns or explicit TIFF lists, inspects angle metadata,
and supports a manual angle-range fallback. Crop and dose ROIs are stored in
native detector pixels even when the interactive previews are binned.

Tomography preparation follows the NIT sequence: reference merging, adaptive
outlier filtering, optional white-field alignment, white/dark normalization,
optional beam-dose normalization, stripe removal, and attenuation conversion.
The preview selector retains reference, projection, and sinogram checkpoints.

When LEAP is available, the workspace can estimate center/tilt, compare tilt
correction, test FBP or iterative reconstruction methods, and run a guarded,
restartable chunked volume reconstruction. Without LEAP, TomoPy
gridrec/FBP/SIRT trials remain available for screening and are explicitly
labeled as non-equivalent to the LEAP cluster result.

Tomography recipes use the versioned
`neutron-imaging-gui/tomography-recipe-v1` JSON schema. They preserve local and
cluster path mappings, source summaries, loading/preparation settings, native
ROIs and crops, geometry, the promoted reconstruction trial, and full-volume
chunk/export parameters. Importing a recipe restores controls but never loads
data or starts processing automatically.

## Research and development

The [tomography research notes](docs/research/README.md) compare reconstruction
backends, preprocessing and ring-removal methods, tilt/rotation-center algorithms,
and an evaluation plan for reconstruction quality. The real workflow guide records
what is implemented and tested today. The [workflow audit](docs/workflow-audit.md)
records verified cases, correctness fixes, and remaining limits.
They distinguish upstream capabilities from features implemented in this GUI.

The [dark workspace design candidates](docs/design/2026-11-11-dark-workspace/README.md)
show proposed radiography, preprocessing, geometry/trials, and reconstruction/jobs
layouts for review before GUI implementation.

## Development launch

From this checkout, using the beamline environment:

```bash
conda run -n bluesky-server python run_gui.py
```

Or install it in editable mode and use the console command:

```bash
python -m pip install -e '../NeutronImagingTools[workflow]' -e .
neutron-imaging-gui
```

## Conda package

The repository includes a `noarch: python` recipe in `conda.recipe`. The GUI
requires `neutron-imaging-tools >=0.2.8`. Build the matching backend recipe
first if this version is unavailable in your channels and include the local
build channel with `-c local`.

Build the GUI without automatically uploading:

```bash
conda build conda.recipe \
  --no-anaconda-upload \
  --override-channels \
  -c seanfayfar \
  -c conda-forge
```

The build ends by printing the `.conda` artifact path. Test that artifact in a
clean environment before upload:

```bash
conda create -n neutron-imaging-gui-test \
  --override-channels \
  -c local \
  -c seanfayfar \
  -c conda-forge \
  neutron-imaging-gui

conda run -n neutron-imaging-gui-test neutron-imaging-gui --help
```

Authenticate specifically with Anaconda.org and upload the artifact only after
the clean-environment test succeeds:

```bash
anaconda login --at anaconda.org
anaconda upload --at anaconda.org /path/to/neutron-imaging-gui-*.conda
```

After upload, users can install the GUI and its NIT dependency with:

```bash
conda create -n neutron-imaging-gui \
  --override-channels \
  -c seanfayfar \
  -c conda-forge \
  neutron-imaging-gui
```

TomoPy and LEAP are optional reconstruction backends and are intentionally not
installed by the base GUI package. Install TomoPy separately for CPU tomography
trials; install LEAP in a suitable GPU environment for LEAP reconstruction.
For the CUDA 12 stripe backend, install the GUI with `pip install -e '.[stripe-gpu]'`
using an updated NeutronImagingTools checkout or release with the same extra.

## Filename grouping

Sample files ending in an underscore and an integer are treated as repeated
exposures. For example, `sample_ab12cd34_0000.tif` and
`sample_ab12cd34_0001.tif` become one result named `sample_ab12cd34`. Files
without an integer suffix form their own result.

See [detector crop controls](docs/detector-crop.md) for image-based tomography cropping and dose ROI coordinates.

See [white-field alignment](docs/white-field-alignment.md) for optional scintillator defect alignment during tomography preparation.
