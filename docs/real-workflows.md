# Real data workflows

Implemented 2026-11-11 in the GUI and NeutronImagingTools checkouts.
The approved dark workspace is the default. `--demo` explicitly opens the
synthetic interface demonstration; `--classic` preserves the earlier interface.

## Launch and first run

```bash
conda run --no-capture-output -n tomopy python run_gui.py
```

Use a local desktop or a cluster allocation with a working Qt display. Under **Dataset**, **Open TIFF dataset folder**
classifies WhiteField/DarkField TIFFs and naturally sorts projection files. Inspect the file roles
before processing; classification is a convenience, not a detector-independent
acquisition parser.

**Add folder…** inside a sample, white, or dark tab appends TIFFs from that
folder to the selected role. Use it when references have ordinary filenames or
when adding another folder to an existing selection.

Use **Include subfolders** to control the search depth. **Refresh directory** adds newly found files while keeping existing selections and processing settings. Review the updated angles before processing.

Drag the **Image** slider below the file list to review rotation, or focus it
and use the arrow keys to step one frame at a time. Zoom is preserved for
images of the same dimensions. Select a sample, projection, white field or
dark field and click **TIFF tags…**.
Search by number, label or value. Previous and Next keep the filter as you
browse the current file list. The viewer reads the first TIFF page and skips
individual tag payloads over 1 MiB. Select a numeric field to assign it.
The saved selection matches both the TIFF ID and field name. Use the corresponding reset button to restore automatic detection.

Both Dose panels offer **Select power TIFF tag…**. Choose a numeric field and click **Plot selected tag**, or use **Reset to auto** to restore detection. This selection only affects the trend plot.

- **Tomography** lets you assign the angle and dose plot channel independently.
  Verify angles in **Inspect projection angles…**. **Use as dose channel**
  replaces the automatic power traces with the selected numeric field.
  **Reset dose channel** restores labeled reactor power readings.
- **Radiography** shows the selected channel on the right axis after you
  set an open-beam ROI and process the Dose step for all sample groups.
  Each point averages the available readings in that group. Missing groups
  have gaps. Automatic detection looks for labeled reactor power channels.
  Dose normalization still uses the ROI median. The channel is included
  in saved radiography settings.

For large detectors, start with **8 × 8 binning**, projection stride, and/or a
native-pixel crop `y0:y1,x0:x1`. Max projections zero means all selected projections.
Changing binning changes the coordinate system: geometry centers and preview rows
refer to the loaded, cropped, binned detector. A bin is an arithmetic mean, and
partial trailing bins are dropped. Physical pitch is adjusted for binning. The shared NIT TIFF reader crops native
pixels before accelerated binning and casts the result to float32, preserving
fractional means without first copying the full detector into float32.

**Radiography.** Select the sample TIFFs, then use **Process → Process dataset**.
Auto produces merged detector counts with samples alone. Adding white fields
enables `sample / white` transmission. Adding darks as well enables
`(sample − dark) / (white − dark)`. Choose **Merged counts only** to use raw
outlier filtering and skip reference processing. The group count shows how many
sample images the reduction will produce. [Radiography workflow](radiography-workflow.md)

**Tomography** requires projections and white fields. Without dark fields,
preliminary transmission is projection / white. The reference checkpoint
uses a zero offset and records that dark correction was skipped. Add dark
fields and prepare again for (projection − dark) / (white − dark).
In Dataset, review
**Loading & projection angles**, then use **Continue** to navigate to Prepare.
In Prepare, use the tabs to test settings. Open **Summary** to prepare all selected projections locally or submit them to the cluster.
This runs normalization and preprocessing together. In Dataset, use **Inspect projection angles…**
to review the angle-versus-frame plot, step sizes, and raw rotation metadata.
Select `SampleTheta1_VAL`, `SampleTheta2_VAL`, or `SampleTheta3_VAL` for the
setpoint, or the matching `RVAL` for the readback. `auto` preserves the original
stage-1 preference. Missing fields never silently fall back after an explicit
selection. The **Angle source** selector can use TIFF metadata, a manual range,
or the explicit list stored in a reopened checkpoint. Switching to TIFF metadata
preserves the saved list for comparison. Scale, offset and unwrap apply to the
selected source. A negative scale reverses direction. A manual range excludes
the stop angle, and stride selects from the original acquisition sequence.
Check missing/constant values, duplicates, order and coverage
before preparing. No angle range is guessed from filenames.

## Preparation, geometry, and trials

Prepare includes reference merging (**MAD adaptive**, **MAD average**, **Median**,
or **Mean**) for white and dark frames; projection angles are never merged.
Preparation follows crop/bin → merge references → matched NIT outlier filtering
on projections and merged white/dark → normalization → optional dose correction
→ normalized filtering → stripe removal in transmission → denoising → minus-log
→ reconstruction. Projection angles remain separate. Independent outlier groups
operate in detector counts before normalization and transmission units afterward. Each stage has its own enable switch,
backend, median kernel size, automatic or manual difference threshold, auto sigma,
shared or per-image automatic threshold, and bright-only or symmetric replacement.
The raw switch is synchronized with **Gamma / outliers** in the existing controls.
Automatic thresholds use each stage's units; manual raw thresholds are detector
counts, while manual normalized thresholds are transmission differences. **Auto**
chooses an available implementation; an explicitly selected unavailable backend
reports an error. OpenCV supports kernel sizes 3 and 5.

Preprocessing saves one attenuation stack on the prepared detector grid. Geometry
trials and reconstruction reuse it when the center or modeled roll changes.
With **Resample projections**, a nonzero roll changes the detector grid.
That path interpolates transmission before applying minus-log and caches the
deskewed attenuation for those settings. Older prepared runs build the native
attenuation checkpoint on the first use that needs it.
Progress distinguishes opening a saved attenuation checkpoint from converting
projections or preparing deskewed attenuation.

Invalid or nonpositive white-minus-dark values produce NaN transmission. Shared
NIT processing normalization repairs only nonfinite values using original finite
neighbors in a 5×5 spatial window, before dose/stripe processing. Finite values
remain unchanged. Unsupported missing neighborhoods stop processing. The policy,
counts and coordinates are retained with the normalized checkpoint. This is
separate from the optional normalized outlier filter; historical checkpoints
retain their original provenance.

### Review preprocessing settings on a sample

**Tomography → Preprocessing → Overview** lists the steps in order. Choose
methods, enable corrections or open an individual step for detailed settings.
To transfer settings between scans, use **Export settings…** on the first
scan and **Import settings…** on the second. Check the detector crop and
projection count. For native resolution set both bin sizes to 1. To include
every projection set stride to 1 and limit to All. Changing binning or crop
requires a new ROI if dose correction is enabled.

**Process all steps** runs preparation locally through attenuation. For one
Slurm job, set **Prepare on** to **Cluster** and select a shared disk cache.
Select a partition or type its name. Leave it blank for the scheduler default.
Review walltime, CPUs, GPUs and memory before choosing **Submit all
steps to cluster**. The job stops before geometry and reconstruction.
Completed steps can be reused. Track the submission in **Jobs / Activity**.

The RAM estimate uses the detector size, selected projections, enabled methods
and requested CPUs. It shows a single-worker estimate and a suggested budget
for parallel work. The suggestion allows 1 GiB for the process and leaves
25% of the rest free. **Use … GiB** copies that value to the shared memory
budget. These estimates cover host RAM for a disk-backed run. GPU memory,
checkpoint storage, and extra memory for RAM-mode intermediates are separate.
Actual usage varies. Lower budgets can reduce parallelism.

**Start at Crop** starts the guided workflow. **Skip** moves past a disabled
step. Reference merging and normalization remain required. **Process step**
also runs missing earlier steps using the current settings.

**RAM** loses unfinished results when you close the GUI. **Disk cache**
retains completed steps across restarts. The GUI verifies the original TIFFs
and checks the processing settings before reusing a checkpoint. Changing a
step invalidates its result and the steps that depend on it.

Each active step opens with its input in **Before**. The projection index
follows the last projection you inspected. Dose opens on a single projection. Choose **Sinogram · all projections** for an across-angle comparison. Stripes shows a detector
row across the scan when the upstream stack is available. Otherwise it
shows one projection until you request the sinogram.

**Preview** tests the selected image or row in memory. **Process step** saves
the step for the selected dataset and becomes **Reprocess**. **Continue**
opens the following tab. Use **Browse saved** to inspect checkpoints.
For a RAM subset, **Process scope** keeps only the trial in memory.
With **Full scan**, save the preparation from **Overview** or **Attenuation**
before closing the workspace. The cluster needs access to the same run
directory and sources.

| Tab | Preview | Process step |
| --- | --- | --- |
| Merge | Compare the first white or dark exposure with the merged field. Click a pixel or enter x and y to inspect every exposure and the merged value. | Merge reference exposures separately, keeping projection angles distinct. |
| Raw outliers | Compare a projection or merged reference before and after filtering. | Filter the references. With **Cache filtered projections for Normalize** cleared in Dataset, disk mode defers projection filtering to Normalize. |
| Align (optional) | Pick a projection and preview the white field registration. Use the automatic grid or mark matching features. Compare transmission before and after alignment. The right-hand results panel shows X and Y shifts, tilt and match counts. It also shows original detector shifts when binning changes the values. Use equal x and y binning to fit tilt. | Save the aligned white field for the whole scan. Skipping Align uses the unshifted field. |
| Normalize | Inspect one whole projection in detector counts beside its flat/dark-corrected transmission. You can do this before choosing a dose ROI. | When dose is enabled, save transmission before dose as `flat_corrected`. With dose off, this step saves the standard `normalized` checkpoint. |
| Dose | Draw the open-beam ROI on the pre-dose image. Scrub with the slider or click a plot to check that the sample stays outside the rectangle. The right-hand plots show measurements for viewed projections and recorded reactor power for the selected files. Missing power readings leave gaps. Apply the ROI to preview the correction. **Measure dose for every projection** checks the full scan while keeping the selected view and ROI visible. The optional sinogram shows the same selected row and all angles before and after applying dose. Choose a row using the slider or enter its index. **ROI center** selects the middle row of the rectangle. The plots show row consistency and the multiplier measured from the entire ROI for each projection. Select **Single projection** for a quick single-view check. | Read saved transmission, divide each projection by its open-beam median and save corrected transmission and dose diagnostics. Changing only the ROI allows reuse of pre-dose transmission and reference checkpoints. A check leaves its results in memory. |
| Transmission outliers | Compare transmission before and after filtering. The replacement map also appears in Raw outliers and shows bright outliers in amber, dark outliers in blue and blocks containing both in violet. The check counts remaining candidates at the same threshold. | Save filtered transmission for all projections when enabled. |
| Stripes | Slide, type or click to select a prepared detector row. Check two candidates on one sinogram covering all selected angles and detector columns. Compare the signed difference and column residuals. Use **Use A settings** or **Use B settings** to adopt the tested method. | Run the applied method on all detector rows. Saving this intermediate allows the denoise check to use corrected projections. |
| Denoise | Test A and B on the same whole projection with independent median, bilateral, non-local means or CPU/GPU BM3D settings. Switch among A vs B, Input vs A and Input vs B. Use either candidate in the recipe. The readout identifies whether the input includes saved stripe correction. | Save final transmission and attenuation. |
| Summary | Review the applied settings, selected views, crop, binning and destination. | Finish or open the prepared run. Inspect the projections and sinograms, review checkpoint storage or continue to geometry. |

The image and difference colormaps and scales can be changed after a comparison. The image pair shares levels when both panels use the same units. The default signed difference centers zero and applies an asinh stretch at the 90th percentile of **nonzero** absolute changes. Use **Full range** for the extremes or **Manual ±** to hold a common physical limit across tests. The color mapping leaves the reported intensities and metrics unchanged.

Checks evaluate the full prepared detector for projection methods. Large images use a sampled display across the whole field, and the readout gives the sampling stride. The metrics still cover every prepared pixel. The reference trajectory uses the exact selected detector pixel. [iPod reference comparison](research/ipod-prepare-raw.png)

On the native iPod crop (4,472 detector rows × 3,552 columns), a 1 GiB check displayed 1,491 × 1,184 samples covering the whole field. The raw outlier check counted 36,570 changed pixels and 54 remaining candidates, with 302 MiB peak process RSS. A selected-view dose check peaked at 591 MiB. Its first run took about 48 seconds with uncached white and dark merges. **Process step** on Merge saves those merges for subsequent checks. Timing depends on storage and reference settings.

On the binned iPod, the Dose tab displayed prepared row 75 across 96 selected projections and all 284 detector columns in about 1.1 seconds from saved pre-dose data. The illustrative ROI covers x=4–15 and y=4–15 in prepared detector pixels. The row plot samples the ROI's columns at row 75, outside the calibration rectangle. For this example its across-angle coefficient of variation rose from 9.58% to 18.17% after correction. An operator can use this independent row to decide whether the chosen reference patch tracks the background. [iPod dose sinogram](research/ipod-dose-sinogram.png)

A separate **Process all** test started from native iPod TIFFs with three 4,472 × 3,552 views at 1 × 1 binning, 15 white and 15 dark exposures, size-5 raw outlier filtering, and dose correction. With two CPUs and a 1 GiB process cap, preparation and full checkpoint verification peaked at **722.3 MiB RSS**. Publishing the final stage took 120 seconds including cold reference merging. All three corrected ROI medians were 1.0. With subsequent filters disabled, the normalized and final projection arrays had identical SHA-256 hashes. This run tested native detector dimensions and the complete stage sequence with three views.

**Parallelism.** The GUI runs scientific work off the event loop. When an all-angle dose check needs new measurements it dispatches independent views to a bounded thread pool sized by CPU and available RAM, using one inner reader/filter core per worker. A six-view iPod comparison took 1.405 s with one worker, 0.473 s with six workers, and 0.097 s from a matching pre-dose checkpoint. Arrays and medians agreed bit for bit across the three runs. Full preparation streams the projection stack into compressed checkpoints. TIFF/Numba and filter backends use their own CPU workers where applicable.

**TomoPy comparison.** Using TomoPy 1.15.3 on preloaded float32 transmission, one 4,472 × 3,552 projection took 42.85 ms with `normalize_roi` versus 15.04 ms with the current validated median correction. A 16-view stack at 1,491 × 1,184 took 69.74 ms and 22.84 ms respectively, using one core and medians of five runs. TomoPy uses the arithmetic mean of the ROI. A bright ROI row yielded a corrected median of 0.97034 in that test, compared with 1.0 using the current median. These timings exclude TIFF I/O, reference work and rendering.

Stripe candidates always use all selected angles and the full detector width. **Also reconstruct FBP slice**
compares the same slice and geometry with a local LEAP GPU. Before a matching detector grid has been
prepared, the slice comparison uses the nominal detector midpoint and zero roll. With a matching grid it
uses the working center and roll. A nonzero roll with resampling currently supports the sinogram comparison.
The column residual is a stripe indicator. Specimen detail also contributes, so inspect the signed difference
and the slice before adopting a method. [Binned iPod comparison and figure](research/ipod-stripe-preview.md)

Generic BM3D denoises individual projections. BM3D streak and multiscale operate
across angles in a detector-row sinogram. A recipe can apply stripe removal first
and projection denoising second. **BM3D · generic** uses BM3DORNL on CPU.
**BM3D · GPU** requires bm3d-cupy and a compatible CuPy installation. Local previews
need a visible CUDA device. Selecting the GPU denoiser with **Summary → Cluster**
requests at least one GPU for full preparation.
**Save recipe JSON…** exports the applied settings and the current acquisition, geometry and execution options.
The expert JSON editor supports additional arguments in `reference_params`, `outliers`,
`normalized_outliers`, `ring` and `denoise_params`.

Checks can reuse matching checkpoints or read the selected TIFFs. They keep their results in memory. Processing a stage writes lossless Zarr arrays. Saving a separate striped checkpoint uses space for one additional transmission stack. On **Summary**, hover over the measured sizes for the breakdown by stage. **Continue to geometry** keeps all
checkpoints. **Clear intermediate caches…** reports estimated disk space recovery across the scan's preparation
variants, counting shared files once. After confirmation it verifies completed final transmissions and
removes intermediate preparation arrays from matching variants. Recipes, lineage for completed
preparations, final arrays, reconstruction stages and trials are retained. Earlier settings can be tested
again from the source TIFFs. [Example Summary tab](research/ipod-prepare-summary.png) In a disposable copy of the binned iPod run, allocated
storage fell from 120.59 MiB to 93.16 MiB; the checked projection and reconstructed slice were bit-identical.

For tomography, enable **Beam-dose normalization**, then use **Draw open-beam
ROI** before the first preparation. The viewer loads one raw projection using the
selected crop and binning, or reuses a prepared projection with matching detector
coordinates. Move or resize the rectangle into open beam outside the specimen;
the initial rectangle alone does not select a valid correction region. Preparing
with dose enabled requires that explicit selection. Changing crop or binning
requires drawing a new ROI. Use **Previous**, **Next**, or the frame slider while
the rectangle remains fixed to check the selected projection sequence. Changing
stride or projection limit uses the new selected sequence. A checkpoint restores
its saved ROI and matching coordinates. Radiography also supports drawing a
native-coordinate open-beam ROI on the raw frames before reduction.

Multi-pair consensus estimates center versus detector height from conjugate views,
fits a robust line, and displays measured points. Phase correlation and Vo center
estimation are alternatives. Vo needs an appropriate uniformly sampled 180°
angular interval and does not estimate roll. The fit is a small in-plane roll
initializer; truncation, sample motion, strong height variation, and out-of-plane
tilt can invalidate it. Inspect agreement and the three real reconstructions.
The LEAP conjugate-ray option estimates center and physical roll from opposing
views. The optional learned picker scores reconstructions around the working
center and retains the working roll. [Measured accuracy and GUI readouts](geometry-validation.md)
and [learned picker examples](research/tested-tomography-methods.md).

**Reconstruct top / middle / bottom** computes actual slices with the chosen
geometry. Manual geometry or row changes invalidate the cached previews.
**Recon Compare** uses a shared backend, prepared run and geometry. Select the
first detector row and one to sixteen consecutive slices. Set **Candidate A**
and **Candidate B**, then select **Compare A and B**. A LEAP comparison can
start with FBP in A and FBP refined by RWLS + TV in B. Each candidate controls
its iterations, block padding and supported regularization settings. The
images share a display scale and zoom, and the difference is signed B − A.
Scrub the saved slab to compare the same row in all three panels.

Completed candidates retain their settings and slices under **Saved trials**.
Save the workspace to reopen the comparison and its selected slice. **Use A in
Run** and **Use B in Run** apply a LEAP candidate's geometry and reconstruction
parameters to volume reconstruction. The Run block size and volume depth stay
under Run controls. TomoPy supports CPU slice comparisons.

LEAP can represent detector roll in its modular geometry without resampling the
transmission arrays. The alternative **Resample projections** deskews once and
crops to fully supported interpolation data; transformed center/crop offsets are
saved. It never applies the roll again in the reconstruction model. Top/bottom
rows outside the cropped support must be moved inward. Positive roll means the
axis moves right as detector row increases. An independent LEAP forward-projection
check recovered a +3° model roll at +2.988°.

New datasets start with stripe removal **None**. Review transmission sinograms
and explicitly enable a method when needed; saved explicit selections are retained.

## Resources, jobs, and restart

Use **View → Resource budget…** in any mode to choose CPUs, memory and GPUs.
Preprocessing has **Local / Cluster** targets and shares its CPU/memory budget with Run. The local readout distinguishes the hard allocation limit, estimated available memory, and the requested cap. **Use allocation RAM limit** in the resource dialog sets the cap to the detected allocation. It also changes the shared budget used for a future cluster request. Available memory can change between checks.

The local cgroup estimate includes clean, evictable pages on both the active and inactive file lists. Shared memory and dirty/writeback pages receive no reclaim credit. On the 20 GiB test allocation, treating recently used clean TIFF pages as unavailable previously produced an effective budget of only 1 GiB. The corrected snapshot showed about 12.9 GiB available. Processing plans the arrays for each active stage and compares them with current headroom. The storage estimate lists optional raw-count, pre-dose and stripe checkpoints individually.

Saved arrays use chunked, lossless Zstandard-compressed Zarr. Chunking and row-wise reads bound working memory. Disk compression reduces stored bytes, while the active numerical kernel still needs enough RAM or GPU memory for its working set. Local step processing verifies source file identities on reuse, which can require a read-through of the TIFFs even when calibrated projections are reused.

Local work caps CPUs by the selected budget and available affinity, Slurm and
cgroup limits; numerical thread pools and Linux thread affinity follow that cap.
Working-memory preflight and bounded tiles control planned allocations. This is
not a hard per-process OS RAM limit or a GPU VRAM cap. Classic TIFF loading also
uses the shared reader, with one Numba core per file and bounded file workers.

Preparation has an independent optional GPU request, defaulting to zero. Set
**Preparation GPUs** in Preprocessing or the resource-budget dialog when needed;
reconstruction has its own GPU count. **Vo · combined (GPU)** uses one CUDA GPU
and requests at least one for cluster preparation. Use **Summary → Cluster**
when CUDA is available in the cluster job. Local stripe previews and step
processing use the GPU visible to the GUI process.
Cluster preprocessing submits the chosen CPU, memory and GPU request with a frozen recipe, stage
completion tracking and resume. Requested job CPUs and memory are retained even
when the parent GUI allocation is smaller; generated scripts cap job thread pools.
An explicit submission queues real work. Scheduler script tests alone do not.


**Run** supports a local detached process for testing or actual Slurm submission.
Choose partition/account, Python executable, CPUs, GPUs, memory, and walltime.
The default resources match the current allocation: 10 CPUs, one GPU, 20 GB,
05:00:00, `mit_normal_gpu`. Submission uses `sbatch --parsable`; queue/accounting
monitoring uses `squeue`/`sacct`, and cancellation uses `scancel`.
The Run panel can select the full reconstructed height or a restricted start/stop
range (stop exclusive). This updates `reconstruction.z_range`; full height saves
`null`. The saved iPod smoke workspace restricts depth to eight slices, so select
full height before requesting the complete volume.
The compute node must see the source files, output directory, checkout/install,
and selected Python environment at the saved paths. No remote upload or path
translation is performed.

Each launch freezes a separate recipe in its attempt directory before queuing.
When the GUI starts a new preparation, it saves a small
`preparation-request.json` in the run directory. After interruption, submit from **Summary** with the same inputs and settings to reuse completed checkpoints. Changed inputs or preprocessing settings select a directory under
`variants/`. Restoring the original settings selects the original run.
Choosing another output directory starts a separate run tree.
Changing controls does not modify an already submitted request. Local output and
exit status persist after the GUI closes. Reconstruction uses bounded z slabs and
lossless per-slab checkpoints, so completed slabs can be reused after interruption.
An interrupted uncommitted slab is recomputed. Canceling a job never modifies raw
TIFFs or completed stages. Explicit **Submit**/local launch controls perform real
work; merely opening a project or recipe does not submit anything.

LEAP currently runs complete volumes and iterative methods. TomoPy provides real
CPU slice trials. **TomoCuPy volume execution remains disabled** pending a tested
adapter; it is not silently substituted for another backend. The optional [learned center picker](research/tested-tomography-methods.md) scores a local sweep and retains the working roll. Out-of-plane tilt, full cluster profile/path synchronization and validation across detector types remain future work.
Volume voxel sampling follows the loaded detector pitch in this implementation.

### Reconstructed-volume postprocessing

Completed reconstructions open directly in **Tomography → Recon Viewer**.
Use **Postprocessing** only when you want to process a volume. Choose
**Skip to Recon Viewer** in Overview to inspect the current input unchanged.

In **Overview**, check the steps to run together. **Open** enables a step and
opens its settings. Use **Add to plan** to return without saving a volume.
Individual previews use the selected input. The batch reads the selected box
first, then runs Denoise and Ring Removal in order if checked. The ring center
in the editor uses the input coordinates. Overview shows its position within
the crop. Leave enough space around the center for ring correction.

The batch writes one final postprocessed volume. The size estimate is for the selected
output before compression. No intermediate crops or filtered stacks are saved.
A batch appears as one entry in the processing history.

- For **Local**, review the CPU and memory budget under **Resources…** and
  choose **Process all steps**. The final checkpoint opens in **Compare**.
- For **Cluster**, select or type a CPU partition and set CPUs, memory,
  account, walltime and Python executable. **Refresh partitions** queries Slurm.
  **Email notifications** shares its address and on/off setting with preprocessing
  and reconstruction. Choose **Submit all steps to cluster**. The compute node
  needs access to the run directory, both packages and their dependencies.
  The job requests no GPUs. If Slurm rejects the submission, the attempt
  folder contains the error and requested resources in `submission-error.json`.
  Enable **Export volume when complete** to choose a format, compression and
  destination in the volume export dialog before submitting. A queued export
  requires a new filename. If export fails, the processed checkpoint stays
  available through **Jobs / Activity → Open postprocessed result**.
  Track, cancel, or resume the job under
  **Jobs / Activity**. The submitted plan keeps the selected input checkpoint
  and settings even if you edit the controls while it waits. A queued job stops
  if its input or the postprocessed result changes before it starts.

The individual tabs also work independently. Like Preprocessing, the right
column keeps **Preview**, **Process all**, and **Skip** below the settings,
with **Resources…** underneath.

- **Crop** links a Z/Y/X box across the orthogonal views. Start is included
  and stop is excluded. **Preview** centers all three views on the box.
  **Process all** writes the entire box and opens **Denoise** on the cropped
  volume. Spacing stays unchanged and the origin shifts to the first included voxel.
- **Denoise** offers Gaussian, median, CPU BM3D, total variation and optional BM4D.
  BM3D works independently on each axial slice. For BM3D
  and total variation, use the per-slice noise estimate or enter a manual
  value in reconstruction units. **Ring Removal** estimates a radial
  correction around the rotation center. Preview the source, result, and
  signed difference on an axial slice. **Process all** applies the current
  filter to the entire volume. Denoise opens **Ring Removal** with the
  filtered result. Ring Removal opens **Recon Viewer → Compare**.
  **Skip** advances without changing the volume. To repeat an operation or
  change the order, open its tab and process the current postprocessed volume.

#### Postprocessed volume and history

Each original reconstruction has one persistent **Postprocessed volume** under
**Reconstructions**. Processing from the original starts a fresh history
in the same working slot. Processing from a named version continues that
version's history in the working slot. The original, named versions and
previously saved standalone checkpoints are preserved.

- **Save as…** preserves the current working result under a name you choose.
  The named version shares the archive until the postprocessed volume changes.
  Use this before starting another branch or reprocessing a step you may
  want to keep. A workspace points to the selected volume, so a workspace
  saved with the postprocessed volume selected follows its latest version.
- **Recon Viewer → History** shows the applied operations and settings.
  To edit an earlier operation, select it under **Overview → Processing history**
  and choose **Reprocess**. The first operation reopens
  the original. For a later operation the GUI rebuilds the preceding steps
  into the postprocessed volume, then restores the selected settings for editing.
  Later operations do not automatically rerun. Rebuilding BM4D can take time.
- The previous postprocessed archive remains available until its replacement has
  been written and verified. Allow temporary disk space for both during a
  step. Rebuilding several earlier steps can require two temporary volumes
  alongside the current postprocessed archive. Failure or cancellation before
  replacement leaves the previous result available.

#### Volumetric BM4D

Choose **Postprocessing → Denoise → BM4D · CPU · 3D volume** for reconstructed
volumes only. Install the optional `volume-denoise` extra in the GUI and
worker environments. The [BM4D package](https://pypi.org/project/bm4d/) is
for non-commercial use only. BM4D needs finite voxel values and at least
five voxels on each axis after cropping.

- **Preview** shows the selected axial slice at native resolution. Check
  **Quick preview · center 96 × 96** to tune settings on the center of a
  large slice. Both modes use up to 12 neighboring slices on each side.
  Uncheck Quick preview and preview again to analyze or export a full slice.
  **Process all** always uses the full selected volume, even after a quick
  preview. Use **Cancel preview** to stop the workers.
- The sidebar reports block progress. When the bottom progress bar is free,
  it shows activity until the first block finishes, then the percentage of
  completed blocks. Hover for a time estimate after several blocks finish.
- **Estimate per 3D block** estimates Gaussian noise from the median absolute
  3D Haar detail coefficient. Alternatively enter a positive noise standard
  deviation in reconstruction units. Strength multiplies the estimated or
  manual sigma. Start at 1.0 and inspect the signed difference for lost detail.
- **Process all** and Overview batches process 24 slices at a time. BM4D
  chooses 48 × 48 or 96 × 96 cores based on available RAM, CPU limits and
  the number of blocks. Each core uses up to 12 extra voxels on each face
  for context. Only the core is written. Checkpoint metadata records the
  chosen dimensions. Different block sizes can produce slightly different
  results. The history records the block size for reprocessing.
  Small dimensions are reflect-padded to 16 for the native filter. Local
  noise estimates and block edges can differ from the preview and from
  filtering the whole volume in one call. BM4D uses voxel coordinates without
  resampling anisotropic spacing. Crop first to reduce CPU time.
- The batch can apply ring correction after BM4D while saving a single
  checkpoint. Independent CPU workers process blocks in parallel and stay
  open across batches of slices within a job. Workers share the CPU budget.
  The memory check estimates native usage, which may vary with the input.

### Recon Viewer

- **X/Y/Z slices** shows linked axial, sagittal, and coronal slices. **Tilt about X**
  resamples the display within its read budget. Processing and export use the
  saved voxel grid.
- **Compare** defaults to the retained input of a postprocessed volume. Choose
  another checkpoint from the same run to compare its overlapping slices on a
  common physical grid. The views share intensity levels and zoom.
  **Reprocess** opens the last step's original input with its saved settings,
  even if you changed the comparison reference. Use **Save as…** before
  reprocessing to keep the current result.
  **Continue** opens the next tool with the saved result.
- **Analyze** computes axial ROI profiles and mean or sum projections across
  a selected Z range. **Export** writes the native axial TIFF or a volume
  TIFF stack. The analysis tab also exports profiles and figures.

The project tree lists the source, working result and named versions. A saved workspace
reopens the selected volume, its viewer settings, and the active tab.

## Checkpoint storage

**Reconstruction memory and restart planning.** With a prepared dataset open,
go to **Tomography → Run → Reconstruction parameters**. The panel shows the
selected output depth and grid, estimated peak worker RAM, working VRAM per
GPU, checkpoint count and core slices to repeat if a worker stops mid-block.
**Use suggested block size** copies the suggested count into the reconstruction
recipe. You can still enter a different number of slices and see its estimate.
Changing the block size or padding creates a different reconstruction identity.
Resume an interrupted job using its frozen recipe to reuse its finished slabs.

For **Local**, RAM is capped by the current allocation and VRAM uses a snapshot
of free memory on CUDA device 0 in the visible allocation. **Refresh local GPU
memory** updates that snapshot. For **Cluster**, RAM uses the Slurm request.
Enter the free GiB expected *per target GPU* if known. With an unknown cluster
GPU, the panel shows required VRAM and bases the suggestion on RAM. The
planning value does not select a GPU model in Slurm. Concurrent GPU workloads,
driver versions and reconstruction methods can change the actual peaks.

The host model includes NIT's six-volume/four-projection-buffer preflight and
a 1 GiB worker allowance. Modeled detector roll can require extra detector
rows for every projection. Deskewed data uses its cropped support. VRAM uses
two volume and three projection buffers for FBP, or six and four for iterative
work, plus a 0.5 GiB device allowance. These are working-set estimates for
the float32 LEAP adapter. Suggestions leave 15% memory headroom, aim for
four or more checkpoints on longer scans, and limit a block to 32 core slices.
For slow iterative jobs, enter **Measured seconds per slice** from a comparable
block (elapsed time including I/O divided by saved core slices). The suggestion
then also targets at most one minute of repeated work, down to a single slice.
Padding is recomputed at each boundary, so very short blocks can reduce throughput.

In **Tomography → Dataset → Workspace / checkpoints**, choose **Estimate checkpoint
storage…** before preparing. The estimate uses the selected projection count,
crop, binning, enabled filters and reconstruction depth. It shows the uncompressed
arrays for one branch and the free space reported by the output filesystem.
Compression, allocation overhead and user quotas affect what fits.
The same report gives the preparation and attenuation RAM preflight estimates
separately from disk storage. The preparation figure requires the native TIFF
dimensions; filtering libraries may allocate additional temporary workspace.

Preparation retains normalized transmission, preprocessed transmission, and
native attenuation even with ring removal and denoising disabled. Filtering
normalized projections adds another stack. Resampling a nonzero roll adds a
deskewed attenuation stack for those geometry settings.
New attenuation checkpoints, assembled volumes, crops, and filtered volumes
store multiple independently readable Zarr chunks per file. This keeps detector
row reads and slice browsing available while reducing file-count usage. New
transmission checkpoints also use flat chunk filenames to avoid per-angle and
per-row directories. Reopened checkpoints use their stored layout.
LEAP saves each completed slab as a restart checkpoint and retains those slabs
after assembling the final volume. A small slab can put all of its compressed
Zarr tiles into one shard file. Larger slabs use multiple shards, each capped
at 16 MiB before compression. The assembled volume uses smaller, one-slice-deep
shards for browsing. Sharding reduces the number of files while keeping the
same reconstructed voxels and lossless compression. A shorter Z range reduces
both saved outputs. Changing the slab size changes working memory and restart
granularity.

**After successful preparation**, the storage page can clear intermediate arrays for this branch.
The retained final transmission supports geometry, trials, reconstruction, and resumption with the
same preparation settings, including when the original TIFFs are offline. Changing upstream
processing after clearing requires those TIFFs. Resume slabs and completed volumes remain on disk.
[Sample comparisons and cleanup controls](#review-prepare-settings-on-a-sample)

## Files and reproducibility

Workspace JSON stores GUI state and links; scientific recipes use
`neutron-imaging-tools/workflow-v1`. They are separate from the array checkpoints.
Local runs default to the repository's `runs/` directory. Both `runs/` and
optional generated `artifacts/` are ignored by Git; neither directory is required
in a fresh checkout. A run directory contains:

- `prepared-recipe.json`, `dataset.json`: prepared selection and loaded dimensions.
- `retained-preparation.json` records prior stage identities when final-only storage is selected.
- `checkpoints/references`, `normalized`, `preprocessed`, `attenuation-prepared`: immutable reusable stages.
- `checkpoints/references_filtered`: matched filtered white/dark references when raw filtering is enabled.
  Its parent is `references`; `normalized` then uses `references_filtered` as parent.
- Hashed `attenuation-*`, `chunk-*`, `reconstruction-*`: deskewed or legacy attenuation and reconstruction branches.
- `trials/`: saved real slice comparisons.
- `requests/`: executed recipes and Python/package/source-code provenance.
- `attempts/`: frozen local/Slurm launch requests, scripts, logs, and status records.

Zarr **v3**, Zstandard compression, and CRC32C protect computed array bytes without
quantization. SHA-256 identities cover arrays, parent stage, source contents, and
settings; stage metadata carries named dimensions suitable for xarray. Temporary
incomplete directories have no completion marker and cannot be opened as valid
checkpoints. Resuming checks completed payloads and hashes raw inputs, so startup
can take time for large acquisitions. Raw SHA-256 reads are streamed.
The reader marker `nit_tiff_fast_v1` versions loading provenance so old loading
checkpoints are not silently reused. Old preparations that filtered projections only must run full preparation again from **Summary**
in a new preparation branch to use matched reference filtering.
Changing preparation settings branches to another run directory; geometry and
reconstruction variants reuse prepared data with distinct identities. Do not edit
completed checkpoint stores by hand. The exporter remains available for TIFF
products; NumPy is useful for small standalone arrays, and xarray supplies labels
rather than replacing the on-disk storage format.

The engine deliberately uses a versioned JSON request, inspired by
[ORNL iMars3D's JSON workflow design](https://imars3d.readthedocs.io/en/latest/developer/highlevel_design.html).
[TomoCuPy's current source](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/config.py)
uses Python `configparser` sectioned settings, not a native JSON workflow manifest.
Legacy GUI recipes can be migrated explicitly through `workflow.migrate_recipe`;
ambiguous file patterns and angle choices still require review before execution.

## Validation on this server

The real-data smoke run is at
`runs/real-ipod-smoke` (generated arrays are ignored by Git). It uses all
15 white and 15 dark frames, MAD adaptive reference merging, 60 sample projections
selected at stride 16, 16 × 16 binning, sorting stripe removal, and LEAP FBP.
The loaded stack is **60 × 284 × 284**. Real previews at rows **35, 142, 248**
contain different reconstructed structure. A volume over rows **138:146** was
reconstructed in two slabs and reopened with verified payload checksums.
This is a functional smoke test with deliberately sparse angles and midpoint
center, not a calibrated production reconstruction or image-quality benchmark.

The full NIT suite passed **231 tests**, with **one skipped and three subtests**.
The full GUI suite passed **154 tests and 52 subtests**. Both packages built as wheels.
Real local prepare-only resume completed at two CPUs/two GiB. Slurm accepted
`sbatch --test-only` preparation scripts with zero and one GPU; no job was queued.

The raw pre-normalization filter now uses NIT's native defaults: kernel **5**,
automatic difference threshold and auto sigma **8**. The normalized filter keeps
kernel **3**, auto sigma **5**. Saved explicit settings are retained, so an older
workspace must select **Kernel 5** and **Auto sigma 8** to try the new raw defaults.
A 3 × 3-binned iPod reference probe found no invalid white-minus-dark pixels with
these settings, without interpolation. White's automatic difference threshold was
1632.53 counts (1.647% changed), dark's 531.78 (1.813% changed). The full six-projection preparation using all
15 white and 15 dark frames
completed and reopened at `runs/ipod-3x3-matched-filter-defaults`. The original
merged references had five invalid pixels; matched filtering reduced this to zero.
No `detector_mask` was created and no interpolation was applied. The GUI reopened
this run with preparation current and the former repair control absent. These
results do not establish a universal image-quality optimum. An earlier
kernel-3/sigma-5 check introduced two weak-beam-edge invalid pixels.

A cached six-projection iPod profile (all 15 white and 15 dark fields, 3 × 3
binning, matched raw filtering, no stripes or denoising) fell from **41.27 s to
25.75 s** after shared-reader and checkpoint-write changes. References, filtered
references, normalized/preprocessed projections and angles were bitwise identical.
Peak RSS was about 418 MiB. Both profiled runs requested ten CPUs, with outer
numerical thread pools set to two; the profile preceded the resource-budget
decorator. This is a small cached-data comparison, not a full-acquisition timing.
Generated profiles and checkpoints are ignored under `artifacts/loading-benchmark/`.

The raw scratch datasets were read only. No Slurm job was submitted during that
prior validation; script construction, submission handling, monitoring, cancellation,
immutable request capture, and local supervisor exit states have automated tests.

The subsequent [illustrated GPU validation](tomography-validation.md) includes
a completed Slurm phantom job, a local iPod volume, warm slab timings and a
bitwise comparison after restarting an interrupted reconstruction.

The [workflow audit](workflow-audit.md) records the verified paths, scientific
corrections, scheduler preflight, and remaining limits. Double-click an image or
figure to view all; this leaves quantitative values and ROI coordinates unchanged.

## Local memory planning

**View → Resource budget** sets the total application allowance. New local
workspaces use 85% of the detected allocation rounded down to whole GiB
(13 GiB on a 16 GiB machine). Existing workspace choices are preserved.
With a 13 GiB budget and 5 GiB in use, up to 8 GiB remains for new work.

The estimate includes the main process's resident memory and private pages
of accessible workers. Shared pages, mapped data and short-lived allocations
make the estimate approximate. The planner also checks anticipated buffers
and concurrency before processing. Memory use can change between checks.

Local planning leaves the smaller of 1 GiB and 10% of physical RAM for the
system even if the requested budget is higher. System availability normally
informs a warning. When it drops below that reserve, new work is limited to
half the available memory. Slurm and cgroup headroom remain binding. GPU
memory is checked separately. These checks do not enforce an OS-level limit.
