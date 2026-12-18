# Radiography and tomography workflow audit

## December 18, 2026 update

- At 1366 × 800 on Windows, several tomography tab names were truncated.
  Matching radiography's spacing and shorter labels made all eleven visible.
  Narrower layouts use scrolling. Optional steps stay accessible when off.
- The central dose editor now leaves confirmation and cancellation in the
  right column. Review shows the destination and a single primary action.
  The label identifies when the action saves data, following
  [Microsoft's guidance on wizard commit buttons](https://learn.microsoft.com/en-us/windows/win32/uxguide/win-wizards).
- Checked native cropping, outlier comparisons, dose selection, RAM and disk
  preparation, the Geometry handoff and reconstructed-slice previews using
  offscreen Qt and synthetic data. Attenuation compares two different
  quantities, so it omits the subtraction panel.

## December 14, 2026 follow-up

- Checked the Qt workspace offscreen on Linux. The 1366 × 768 reconstruction
  test used a long output path. Window size and both splitter positions stayed
  fixed from submission through reopening. The collapsed Jobs drawer remained
  closed. The status line showed the current slab and LEAP iteration.
- Reconstructed 90 synthetic 24 × 128 projections with 40 RWLS iterations per
  slab on an NVIDIA L40S. Reopened the 24 × 128 × 128 volume and inspected all
  three planes. Separate four-iteration GPU checks reported each step for
  RWLS, SIRT, MLTR and ASDPOCS. Iteration notices mark the start of a step.
- Slurm accepted a generated GPU script with `sbatch --test-only`. Automated
  tests cover submission, polling, cancellation and resume. This check did
  not queue a new job.
- Installed the GUI and backend wheels in a temporary directory. At 1280 × 720,
  with Slurm and CUDA hidden, all stage pages opened and Local was selected.
  A small counts-only reduction from compressed TIFFs reproduced the same
  pixels after JSON serialization and reprocessing. Native Windows and macOS
  were outside this Linux allocation.
- [Radiography reopening](radiography-workflow.md#reopening-results) explains
  the automatic reprocessing limits and when to save lossless checkpoints.

## December 2, 2026 workspace audit

| Request | Current workflow |
| --- | --- |
| Radiography processing order and setting comparisons | **Process** organizes crop and merge, raw outliers, normalization and dose, and transmission filters. Tests run the same reduction on one complete sample group. Numbered tests reopen from the project tree, share display levels in comparisons, and can supply settings for the full reduction. |
| Radiography viewer and export parity | **Review** and **Export** use the shared percentile/raw controls, gamma, colormap, reset, and linked zoom. **Analyze and export…** measures an X or Y ROI profile and exports Matplotlib PNG/PDF/SVG, full or cropped TIFF, and profile CSV. Batch scientific export retains its own product and metadata choices. |
| Workspace persistence | Named workspaces autosave, unnamed workspaces have recovery copies, and File offers recent workspaces. Saved radiography reductions and tomography checkpoints reopen with their processing and viewer state. |
| Inspection and project tree | Outlier comparisons distinguish bright and dark replacements by color. The project tree opens checkpoints and tuning variants from their entries. Volume tooltips identify the immediate source and storage, and deleting a saved volume requires confirmation and protects dependent checkpoints. |
| Tomography preparation and tuning | Prepare commits attenuation before geometry when the prepared projections are usable directly. Geometry-specific resampling has its own cached attenuation. **Recon Tuning** tests numbered variants on selected rows with padding, shared grid display controls and pairwise differences. TV is an option for supported iterative methods. |
| TV delta and padding | The delta tool measures the median and robust spread within each material ROI on each selected slice. The suggested starting delta is the median between-material contrast across slices divided by 20. The tuning preview marks padded rows and can compare alternative padding on the same selected slices. |
| Tomography submission and crop | Run estimates host RAM from the padded slab and selected method. A saved output crop applies to slabs and the final volume. Local reconstruction and Slurm jobs expose solver progress and committed slices. Multi-type Slurm selection chooses one type using test-only start estimates. |
| Volume postprocessing and export | **Results → Test volume filters…** compares the source, Gaussian/median or radial ring correction, and their difference. A saved filter creates a source-linked derived volume. **Analyze and export…** measures axial ROIs and Z projections. The selected checkpoint can also export as a multi-page TIFF stack. |
| Linked results views | Results can move the other views by dragging crosshairs. Display-only X-axis tilt is enabled within the interactive read budget. Steady adjustments took about 157 ms on an 89 × 384 × 384 compressed test volume. |

The iPod workspace `ipod-processing.nig.json` references a completed
reconstruction, prepared attenuation and 30 numbered tuning variants. The
postprocessing feature is available on the reconstructed volume. Filter
verification used temporary fixtures.

CUDA Vo and BM3D have separate timing evidence. The matched iPod BM3D
comparison measured warm CPU runs faster than the tested L40S configuration
at 512², 1024² and 2048². The native full-radiography GPU run verified execution.
[Vo timing](stripe-removal-options.md#november-30-ipod-validation) ·
[BM3D timing](radiography-denoising.md)

## November 30, 2026 parallelism audit

| Stage | Execution |
| --- | --- |
| TIFF identity and checkpoint verification | Ordered hash reads protect provenance and can take time on network storage. |
| Reference merge, raw outliers, normalization and dose, transmission outliers | Reference merge distributes independent detector tiles. Projection processing uses bounded workers across files or checkpoint frames. Threshold calibration and white alignment run before those workers. |
| CPU Vo stripe removal | Each worker gets independent detector rows and calls TomoPy's row kernel. Previously, each row entered TomoPy's public shared-memory dispatcher, which starts a manager and shares mutable module state, even when the inner setting is `ncore=1`. |
| CUDA Vo stripe removal | One CUDA device processes VRAM-bounded batches of rows from the same transmission checkpoint. |
| Projection denoising and attenuation | Independent projection workers cover median, bilateral and non-local means denoising even when stripe removal runs in the same preparation. Attenuation and optional roll resampling use bounded frame workers. CPU BM3D controls its own workspace and threads. |
| Reconstruction | TomoPy trials batch requested slices within the CPU and RAM budget. Gridrec starts with a zero-filled output so unwritten border pixels have deterministic values. LEAP uses its native backend and processes bounded reconstruction chunks. |
| Radiography | Spawned processes load, merge and filter independent exposure groups. Once references are available, bounded threads normalize, filter and finish independent samples. CPU BM3D and CUDA BM3D finish one sample at a time using their native backend. The execution manifest records both worker counts. |

The CPU allocation now applies to the workflow independently of Numba's
fixed thread-pool ceiling. Individual binning calls honor that ceiling.
CPU and GPU Vo filtering are timed in the [iPod comparison](stripe-removal-options.md#november-30-ipod-validation).

Slurm job `31104708` processed 49 original iPod TIFF projections and their
white and dark fields with a 32 × 512 native detector crop. It ran raw and
normalized outlier filtering, Vo, median denoising and attenuation. The
four-CPU run reported four workers for normalization, transmission filtering,
stripe removal, denoising and attenuation. Its prepared transmission and
attenuation were bit-identical to the one-CPU run. The L40S run produced finite,
verified checkpoints through attenuation using CUDA Vo and four CPU workers
for the surrounding projection stages.

### Preview and full reduction

| Operation | Worker behavior |
| --- | --- |
| TIFF browsing and single-view radiography dose preview | One background job prepares the selected image or sample group. The preview merges references once and reuses them while browsing. Spatial filters can use the selected CPU budget within a frame. |
| Tomography reference preview | Independent detector bands use the available CPU and memory budget after the shared reference calibration. |
| Tomography dose trace and uncached stripe input | View workers use the selected CPU budget as far as the number of views and available RAM allow. Views can apply normalized-transmission outlier filtering concurrently after any shared calibration. A matching checkpoint provides a direct row read. Per-view thresholds require the whole transmission frame and can use tiled processing one view at a time under tight RAM. |
| Stripe and denoising comparisons | A one-row stripe comparison can run two independent CPU methods concurrently. The optional FBP preview distributes its padded rows across CPU workers before calling LEAP for the slice. A denoising check processes one projection through its chosen backend. |
| Full tomography | Preparation workers distribute independent reference tiles, raw filtering, normalization and dose, transmission filtering, CPU stripe rows, denoising and attenuation. LEAP reconstructs bounded volume slabs through its native backend. |

A one-thread TIFF/binning worker now uses a Numba kernel outside the parallel
scheduler. This lets independent views overlap even with Numba's `workqueue`
backend. The TomoPy-compatible outlier filter also avoids changing NumExpr's
process-wide thread count. It preserves the bright pass followed by the
optional dark pass.

A separate iPod run used nine original projections and a 160 × 512 native
crop binned 2 × 2. It exercised TomoPy-style raw outlier filtering, dose
correction, median denoising and attenuation with Numba's `workqueue` backend.
The uncached preview used four view workers and matched eight selected rows
of the normalized checkpoint exactly. Full runs with one and four workers
produced bit-identical attenuation. With shared-threshold transmission outlier
filtering enabled, the four-worker preview also matched all eight rows of the
committed filtered checkpoint exactly.

### Stripe and BM3D worker persistence

The stripe planner now budgets the input block and each row worker together.
It balances subdivisions within each checkpoint chunk so a small remainder
does not unnecessarily reduce worker count. Under the previous planner,
worker scratch could leave room for a single row even when several workers
and their input rows would fit together.

BM3DORNL uses a process-wide Rayon pool. A one-CPU preview could initialize
that pool before a later job requested more CPUs. Previews and full jobs now
start a native worker for their current budget and reuse it across BM3D frames
and stripe rows. The progress feed distinguishes worker activity from the
checkpoint verification pass.

A one-CPU iPod denoising preview followed by a four-CPU full preparation
processed nine original views with a 540 × 256 crop. CPU Vo used four workers
in all three row blocks. The denoising worker retained four Rayon threads
through all nine projections, and the saved checkpoint verified successfully.

## November 20, 2026 follow-up

The [illustrated GPU tomography audit](tomography-validation.md) covers signed
geometry, learned center and stripe comparisons, local and Slurm reconstruction,
and recovery from an interrupted slab on the November 20 allocation.

The combined offscreen GUI and stripe regression suite passed 226 tests and
65 subtests in the local `tomopy` environment with `NUMBA_NUM_THREADS=2`.
Five additional engine tests exercised cancellation, changed inputs, and
checkpoint reuse. Slurm submission and LEAP slab interruption used test
doubles in this follow-up. The real-data checks below used the acquired iPod
TIFFs and an existing preparation checkpoint.

An earlier offscreen test run crashed in native garbage collection.
After the classic tomography test used its normal main-window owner and drained
Qt's deferred deletions, its six GUI tests also passed five consecutive times
in one process. The crash trace did not identify the object involved.

| Workflow | Result |
| --- | --- |
| Merge and filter without references | Auto produces detector counts when samples alone are selected. **Merged counts only** also works with references loaded. The review, checkpoint, and export paths expose the products that were computed. |
| Repeat exposures with unrelated filenames | The optional **All samples together** setting produces one sample group. Filename-based grouping remains the default. |
| Local review with optional export | Results stay in memory by default. A saved project restores the inputs and settings. Select **Keep latest result on disk for reopening** to save the latest result per output folder. |
| Normalization without darks | A 96 × 128 native crop from three iPod radiographs and two white fields matched an independent NumPy calculation of the sample mean divided by the white mean. In a separate counts-only run, the merged array matched the raw sample mean and survived TIFF export exactly. |
| Add a folder to an existing project | **Add folder…** appends to the active source role. **Open TIFF dataset folder…** discovers a whole dataset. An empty discovery preserves the existing selection. |
| Reprocess and resume tomography | Returning from preparation A to B and back to A reuses A's directory. New GUI runs reserve their preparation settings before a worker starts, so an interrupted first attempt can be resumed or branched. Interrupted-stage and completed-slab reuse were exercised with small fixtures and a simulated reconstruction backend. |
| Reopen acquired tomography data | The existing six-projection iPod preparation reopened at 1,517 × 1,517 loaded pixels. The central row of the first projection exactly matched the first row of the corresponding sinogram. |
| Geometry, angles, and classic reconstruction | Editing preparation settings invalidates dependent geometry actions. Saved projects can switch between saved angles, a manual range, and TIFF metadata. Classic volume jobs now apply single-axis X or Y crops consistently with the planned output dimensions. |
| Estimate scratch space | **Estimate checkpoint storage…** lists uncompressed bytes by stage. For the six-projection example, preparation accounts for 147,282,592 bytes (140.5 MiB) before compression. Filters, reconstruction depth and the number of retained branches affect the total. |
| Protect local work | A canceled window close keeps the worker and job monitor running. Single-image and batch exports reject input TIFF paths, including aliases. Local in-process processing respects the initialized Numba thread ceiling. |

**Checkpoint retention update.** Each branch initially retains normalized and preprocessed arrays.
The Prepare storage page measures the space used and can keep final transmission while clearing
earlier preparation arrays. Reconstruction slab retention and cross-branch sharing remain separate
decisions. [Checkpoint storage](real-workflows.md#checkpoint-storage)

## November 11, 2026 audit

This covers the default scientific workspace, its NIT
execution engine, and the retained classic interface. The tests use both working
source trees, not an older installed GUI wheel. Generated data lives in ignored
`runs/`; optional captures live in ignored `artifacts/`. Neither is required by a
fresh checkout.

## Processing order and control ownership

The two outlier switches refer to different numerical domains and each executes
at most once. Both call `neutron_imaging_tools.filtering.remove_outliers`; Auto
chooses its available implementation. The legacy duplicate “Gamma / outliers”
control is hidden in the scientific Prepare panel.

Tomography:

```text
Crop/bin white/dark exposures → reference merge ────────────────┐
                                                              ↓
Crop/bin projections → matched NIT filtering of projections AND merged white/dark
    → white/dark normalization → optional open-beam dose correction
    → optional transmission outliers → sinogram stripe removal in transmission
    → projection denoising → minus-log → geometry-aware reconstruction
    → compressed volume / export
```

Projection angles remain separate. Reference merging defaults to MAD adaptive;
mean, median and MAD are alternatives. Raw outlier thresholds are in loaded
count units; normalized thresholds are transmission differences. Automatic
shared thresholds are calibrated once from distributed acquisition samples for
each independent domain. Explicit per-image calibration is an alternative.

Nonpositive or nonfinite white-minus-dark support stops preparation for inspection.
The temporary bounded calibration-pixel interpolation helper and GUI control were
removed; current processing creates no repair mask. Old checkpoints retain their
original read-only provenance.

Raw pre-normalization filtering now uses the native NIT defaults: kernel 5,
automatic difference threshold, sigma 8. Normalized filtering remains kernel 3,
sigma 5. Old saved explicit parameters are retained; select **Kernel 5** and
**Auto sigma 8** in an older workspace to try the current raw defaults.

A 3×3-binned iPod reference probe at kernel 5/sigma 8 found zero invalid
white-minus-dark pixels without interpolation. White's threshold was 1632.53 counts
with 1.647% changed; dark's was 531.78 with 1.813% changed. The full
six-projection run, using all 15 white and 15 dark frames, completed and
reopened at `runs/ipod-3x3-matched-filter-defaults`: five invalid pixels in the
original merged references became zero in the filtered references. No
`detector_mask` was created and no interpolation was applied. The GUI reopened
the run with preparation current and the repair control absent. This is
dataset-specific evidence, not a universal quality optimum. The earlier
kernel-3/sigma-5 check introduced two weak-beam-edge invalid pixels.

Radiography:

```text
Repeated sample / white / dark exposures → merge → matched raw-count outliers
    → sample/white (without dark) or (sample-dark)/(white-dark)
    → optional dose correction → optional transmission outliers
    → attenuation and quantitative export
```

In radiography, scientific raw-count filtering operates on each merged sample,
white and dark image, using each role's intensity scale. The old boolean-only
classic/notebook gamma path retains its
merge-then-filter behavior for compatibility. The scientific controls select the
explicit raw/normalized paths. Filtering never secretly adds a second gamma
operation.

## Verified workflow matrix

| Workflow | Verification and behavior |
| --- | --- |
| Start empty; add files/folders by role; remove sources | Actual TIFF discovery, natural ordering, duplicate additions, source invalidation and canceled dialog paths tested. |
| Switch Radiography/Tomography; open demo/clear it | Mode-specific controls, data/view isolation and saved-mode restoration tested. Demo access stays in File; Dataset contains no demo button. |
| Dataset Continue/layout | No expanding spacer before Continue. Unused space follows the controls. |
| One or many whites/darks/repeated radiographs | Actual tiny TIFFs through serial and process paths, including one-row/one-column images. |
| Preliminary radiography without dark fields | Uses sample/white, exports omit synthetic dark products and record the actual formula. |
| Invalid pixels and integer detector arithmetic | Unsigned subtraction converts before subtracting; invalid references remain invalid; finite ROI statistics use paired support. Robust MAD merging cannot spread a missing exposure through neighboring variance weights. |
| Radiography outlier/merge options | Configurable NIT raw/normalized filters and merge parameters reach the processor; numerical effects and process/serial parity tested. |
| Radiography dose correction | Dimensionally consistent normalization; native-coordinate ROI validation, first reduction/ROI/rerun path and cache restoration tested. |
| Radiography save/reopen | Optional lossless Zarr checkpoint with configuration and frozen provenance. The latest result can be reopened or exported after the raw TIFFs move. |
| Radiography batch/single-image export | Numerical TIFF values, crop validation, Unicode metadata, complete source lists, filename collisions and acquisition-overwrite protection tested. |
| TIFF angle inspection | Both stages' VAL/RVAL fields, selected values, step plot, all raw field columns, missing/constant/duplicate/jump warnings. JSON and multiple TIFF description tags tested. |
| Metadata/manual angles and corrections | Explicit field selection has no silent fallback; original-versus-selected angle arrays, stride/limit, scale, offset, reversal and explicit 360° unwrap tested. |
| Tomography crop/bin/stride/limit | Crop uses original detector pixels; arithmetic binning drops incomplete trailing bins; physical detector pitch follows binning. These loading controls do not silently apply to native radiography reduction. |
| Tomography reference merge | MAD adaptive default; custom parameters, global noise calibration, row halos and sampled-grid alignment compared with whole-image merging. |
| Raw-only / normalized-only / both / no outliers | Actual injected raw and division-induced spikes, independent thresholds/backends and optional lossless filtered checkpoint verified. |
| Dose before first tomography preparation | Bounded raw preview uses selected crop/bin frame. The user must explicitly move/resize an open-beam ROI. |
| Browse while drawing ROI | Previous/Next and frame selection use the selected acquisition; ROI stays fixed; rapid scrubbing coalesces reads and rejects stale callbacks. |
| ROI invalidation | Crop/bin/source changes, invalid/outside rectangles, restored checkpoints and scientific-versus-preview coordinate frames tested. |
| Ring removal and denoising | Actual installed TomoPy/Algotom/BM3DORNL implementations exercised; NIT sorting and quantitative denoising tests preserve intensity scale. Missing explicit backends fail clearly. |
| Center/roll estimation | Known odd/even-width, shifted-center, roll, anisotropic-pitch and corrupted-band phantoms. Real measured points are distinct from a manual model axis. |
| Model versus resampled detector roll | Affine/vector detector origins tested; invalid resampling support is cropped, geometry transformed once, roll is not applied twice. |
| Actual three-height trials | Real backend slices, changed-geometry invalidation, frozen async requests, lossless saved trials and branch-aware promotion tested. |
| LEAP reconstruction methods | Bounded GPU phantom exercised FBP, RWLS, RWLS+TV, SIRT, MLTR and ASDPOCS. |
| TomoPy CPU trials | Actual CPU reconstructions tested; rolled inputs require explicit resampling. No implicit backend substitution. |
| Full height / selected depth / blocks | Editable full-height/depth range, exclusive stop, padded slab extraction and retained physical coordinates tested. |
| Restart/cancel/corrupt checkpoint | Completed stages/slabs reused; incomplete data is not published. Full source/payload identities, changed settings, corruption, concurrent run writers and cancellation boundaries tested. |
| Local execution | Actual detached tiny processes, persisted exit state, immediate/late cancellation, frozen recipes and resume lifecycle tested. |
| Slurm execution | Script quoting, validation, immutable queue requests, submit/poll/accounting/cancel states tested with mocked scheduler responses. Live scheduler preflight is recorded separately below. |
| Results and older reconstruction selection | Named completed result loads its own pixels, geometry, pitch, origin and export provenance; no substitution of the latest volume. |
| Quantitative volume browsing | Lazy orthogonal planes, anisotropic aspect/position labels, crop/depth origins and same-source view preservation tested. |
| Double-click view all | Actual Qt events on workspace images/plots and Matplotlib preview; classic image, histogram, profile and tomography plots use the same behavior. ROI/value data remain unchanged. |
| Workspace save/reopen with unfinished settings | Draft settings and cached scientific results remain distinct; opening a cache does not overwrite saved controls or launch jobs. |

## Scientific and lifecycle fixes found during this audit

- Corrected NIT radiography dose-normalization units and unsigned dark subtraction.
- Stopped nonfinite MAD inputs from contaminating neighboring temporal weights.
- Fixed singleton TIFF shape handling and grayscale stacks mistaken for RGB.
- Connected displayed radiography filter/merge parameters to actual processing.
- Preserved working controls when reopening a completed checkpoint and prevented
  late workers from painting results under a different geometry or source.
- Fixed trial promotion across preparation branches and added actual job resume.
- Bound result selection/export to the completed result rather than the current
  working settings; preserved physical pitch, depth and world origins.
- Corrected detector-roll origin transformations and preserved requested LEAP
  slabs when detector cropping modifies native LEAP volume parameters.
- Removed misleading enabled demo-only actions and duplicate outlier controls.
- Added source/payload integrity checks and same-run writer locking. Older
  unverifiable notebook NPY preprocessing caches are rebuilt under schema 2;
  saved workspace/recipe files remain readable.
- Added angle-field selection/inspection and fixed the ROI frame that previously
  stayed on the first image despite background preview messages.

## Loading, preparation and resource changes

Dataset **Loading & projection angles** contains loading choices; Continue only
navigates. **Normalize & preprocess** appears below the Prepare parameters.
New datasets default to stripe removal None, requiring explicit selection after
review. NIT raw filter defaults remain kernel 5 / auto sigma 8.

Both production and classic loading use NIT’s shared native-dtype TIFF reader
and accelerated binning, casting to float32 after averaging. Loading provenance
includes `nit_tiff_fast_v1` to prevent silent reuse of older loading checkpoints.
Classic file workers are bounded and use one Numba core per file.

View → Resource budget… is available in all modes. Prepare Local/Cluster and Run
share CPU/memory choices. Local caps combine selected CPUs with affinity, Slurm
and cgroup limits; native pools and Linux thread affinity receive the cap.
Memory preflight and bounded tiles guide allocations; they are not a hard OS RAM
limit or GPU VRAM cap. Slurm Prepare supports optional GPUs (zero by default),
freezes requests and records stage
completion/resume. Requested job resources are not clipped to the parent GUI
allocation; script environment caps apply in the job. An explicit submission
queues real work; the historical test-only evidence below does not.

## Validation evidence

A cached six-projection, 3 × 3-binned iPod profile with all 30 reference frames,
matched raw filtering and no stripe/denoise processing improved from 41.27 s to
25.75 s. All references, filtered references, normalized/preprocessed projections
and angles were bitwise identical (maximum difference 0); peak RSS was 418 MiB.
Both runs requested ten CPUs with outer numerical pools set to two, before the
resource-budget decorator was integrated. The no-stripe checkpoint tail fell
from about 12.2 s to 2.3 s. Ignored artifacts are under
`artifacts/loading-benchmark/`; this is not a full-acquisition performance claim.


The full tools suite passed **231 tests**, with **one skipped and three subtests**.
The full GUI suite passed **154 tests and 52 subtests**. Both wheels built.
Real local prepare-only resume completed at two CPUs/two GiB. Slurm accepted
test-only preparation scripts requesting zero and one GPU; these did not queue jobs.
Scientific tests use small arrays with
known numerical expectations and cover identity, persisted state and Qt behavior.

Matched reference filtering writes `references_filtered` with parent `references`;
`normalized` uses that filtered parent when enabled. This changes scientific
identity: old projections-only preparations require **Normalize & preprocess** in a new
branch. Existing completed checkpoints remain historical results, not corrected
outputs.

Bounded native GPU testing used a 72-angle, 9 × 40 × 40 phantom with anisotropic
0.08/0.1 mm pitches at 0° and 3° roll. Every enabled LEAP method produced finite
results. Native parallel versus equivalent modular-slab FBP differed by about
1.08% in the measured test; modular rolled full-volume versus slabs differed by
about 0.0475%. Cropped interpolation support can affect results, so chunk/padding
settings are part of scientific identity. These checks do not establish that
iterative methods or preprocessing settings are optimal for a particular sample.

Experimental smoke checks use sparse/binned iPod data. The original 60 × 284 × 284
preparation and eight-slice volume can reopen; a separate six-projection test
exercised both filter domains and dose correction. Raw scratch TIFFs were read
only. Sparse sampling is suitable for functional validation, not final quality
assessment. The final X11 smoke test in the restarted allocation reopened the
original saved iPod project through File/Open, inspected both rotation-stage
fields, browsed prepared frames and a newly selected raw subset while preserving
the ROI, and exercised double-click fit without modifying data. Both wheel builds
completed and their Python modules/assets were compared against the source trees.

Slurm accepted the generated script in a real `sbatch --test-only` preflight on
this server. The response checks scheduler/resource acceptance; it does not execute
the reconstruction or queue a job. Local job lifecycle and Slurm state handling
also have independent regression coverage.

## Deliberate limits

- TomoCuPy execution and out-of-plane pitch remain open. LEAP handles parallel-beam
  volume reconstruction and TomoPy provides CPU slice trials. The November 20
  GPU audit added an optional [trained center picker](research/tested-tomography-methods.md).
- Projection-angle repeats must currently be precombined explicitly; GUI merge
  controls combine references, not multiple projections at the same angle.
  Nonmonotonic acquisitions require explicit ordering/preprocessing. The engine
  rejects these cases instead of assigning artificial manual angles.
- Classic notebook tomography loading retains an in-memory stack; use the default
  streaming workspace for large acquisitions. Radiography has allocation-aware
  memory preflight and caps parallel workers or rejects oversized batches before
  decoding. Its estimates account for retained outputs and reclaimable file cache.
- The scientific radiography UI exposes one global open-beam ROI. It must remain
  outside every selected sample; core/classic APIs also support per-group ROIs.
- Cross-branch named A/B preprocessing comparisons are not presented as working
  selectors: actual before/after views and immutable preparation branches remain
  available. Save a reconstruction trial for a named three-height comparison.
- Opening tomography data is lazy and validates metadata/lineage. Complete array
  checksums are verified when resuming/inspecting a workflow; this can take time.
  A canceled integrity check may finish hashing its current array first.
- Physical geometry, exposure correctness and sample-specific image quality still
  need experimental calibration and review. A successful test does not prove an
  ROI is free of specimen in every projection.
- A live Slurm submission/cancel/resume on each cluster/account remains an
  environment integration check. No new scheduler job was queued for this audit.
