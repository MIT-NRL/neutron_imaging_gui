# Tomography validation on the MIT GPU cluster

On November 20, 2026, the Qt workspace reconstructed a binned neutron scan locally and an analytic phantom through Slurm. On the signed calibration phantoms, consensus and phase correlation recovered the center within 0.001 prepared pixels and the roll within 0.002°. On a separate 4° phantom, supplying the correct center and modeling detector roll reduced image RMSE by 65% relative to supplying the center alone.

## What does preparation do to known transmission?

An 18-view TIFF phantom combined a nonuniform white field, additive dark counts, ±18% exposure drift, Poisson shot noise and two hot pixels. We ran the preparation backend five times and compared the checkpointed transmission with the ideal image over all views. The figure shows the first view, acquired at +18% dose. Each denoising branch starts from the same filtered, dose-corrected transmission.

![Noisy TIFF preparation compared with ideal transmission after normalization, hot-pixel filtering, open-beam dose correction and two denoisers](figures/preparation-phantom.png)

| Preparation | Transmission RMSE | Mean first-view open beam |
| --- | ---: | ---: |
| Mean white/dark references and flat-field normalization | 0.11004 | 1.18089 |
| Matched count filter before normalization | 0.10672 | 1.18089 |
| Count filter plus open-beam dose ROI | 0.01570 | 0.99977 |
| Dose-corrected plus bilateral denoising | 0.01179 | 0.99944 |
| Dose-corrected plus non-local means | 0.00419 | 0.99953 |

The ROI should see open beam throughout the scan. Shot noise remained after dose correction, and both denoisers reduced it on this smooth object. All five persisted attenuation arrays agreed with the independent negative logarithm of transmission to within 10⁻⁶. Additional engine regressions compared adaptive reference merging against whole-image merging, tested independent raw and normalized impulse filters, and recovered a known white-field offset of +4 rows and −6 columns within 0.25 native pixels with cropping and binning. [Preparation figure generator](validation/preparation_phantom.py) · [White-field alignment](white-field-alignment.md)

## Does the axis shown in the GUI agree with the data?

The detector overlay, editable center, native-pixel readout and submitted recipe now share a pixel-center convention. Center is the zero-based detector column at the middle prepared row. Positive roll moves the axis to larger columns as row number increases. Different row and column pitches affect the angle displayed on screen. The signed test cropped and binned independently along each axis, so it would expose errors hidden by square pixels.

![Estimated axes overlaid on known signed detector rolls, with center residuals at different rows](figures/geometry-signed-roll.png)

On an analytic axis at prepared column 66.550, consensus measured 66.549 with −2.9981° roll on the −3° case. Single-pair phase correlation measured 66.551 with +2.9981° roll on the +3° case. Resampling and measuring the projections again left less than 0.0001° of apparent roll. Vo measured 66.750 px on a separate half-turn scan. Vo estimates the center only, and the GUI explicitly identifies the retained working roll. The geometry guide also gives the center conversion measured for each TomoPy CPU trial kernel on odd and even detector widths. [Geometry calibration and conventions](geometry-validation.md)

The LEAP conjugate-ray picker ran on the same positive and negative roll phantoms. The measured centers were 66.553 px and the signed rolls were +3.0021° and −3.0021°. It measures up to five opposing pairs one at a time, estimates the central column and minimizes the conjugate-projection difference over an overlapping detector region. Stored diagnostics expose pair-to-pair disagreement and exclusion reasons. [LEAP geometry calibration](https://leapct.readthedocs.io/en/stable/ctgeometries.html)

## Does tilt correction improve a reconstruction?

A second phantom has a known attenuating body, an eccentric inclusion and a radius that changes with height. Its TIFFs contain analytical ray integrals with a 4° detector roll, center 99.25 px and detector pitches of 0.10 × 0.12 mm. The generator is independent of the LEAP projector. The first row shows the same off-center slice at a common attenuation scale. The second row subtracts the analytic object and exposes doubled edges.

![Analytic reference, uncorrected geometry, center only, modeled roll and resampled roll, with signed errors](figures/tilt-correction.png)

| Geometry used for FBP | RMSE over the common 128 × 128 field (mm⁻¹) | Reconstructed bulk median (mm⁻¹) |
| --- | ---: | ---: |
| Detector midpoint, zero roll | 0.009313 | 0.03487 |
| Correct center, zero roll | 0.005869 | 0.03491 |
| Correct center, roll modeled in LEAP | 0.002030 | 0.03486 |
| Correct center, projections deskewed before reconstruction | 0.002266 | 0.03495 |

The true bulk attenuation was 0.03500 mm⁻¹. Its median looks plausible even with incorrect geometry. The residual images show why measurements at the outside edges and away from the middle detector row matter. Modeling retained the 192-pixel slice width. Deskewing retained 184 pixels of valid width after interpolation and cropping. [Phantom and figure generator](validation/tilted_phantom.py)

## Which reconstruction methods ran?

All six LEAP choices produced finite reconstructions of the same tilted phantom. Iterative methods started from FBP and took three iterations, with TV parameters β = 0.01 and δ = 0.01 for RWLS + TV. Shared-field RMSE in mm⁻¹ was 0.002030 for FBP, 0.001946 for RWLS, 0.001947 for RWLS + TV, 0.002015 for SIRT, 0.002012 for MLTR and 0.002015 for ASDPOCS. These comparisons check dispatch, units, placement and numerical output at the selected settings. Optimal iteration counts and regularization depend on the data.

![Six LEAP methods beside ground truth with fixed attenuation and signed residual scales](figures/leap-methods.png)

## How do ring removal and learned center finding compare?

On a separate 192-column phantom with continuous and intermittent injected stripes, sorting reduced reconstructed RMSE from 0.000725 to 0.000415. Fourier-wavelet reached 0.000431 and BM3D streak reached 0.000466. Default combined Vo altered healthy columns and increased error to 0.002240. Fourier-SVD left this input unchanged. A narrower Vo window helped on this detector. New preparations continue to start with stripe correction off.

![Injected sinogram defects and residual reconstructions for the available stripe removal algorithms](figures/rings-phantom.png)

The optional Argonne DINOv2 center picker scored candidate reconstructions on CPU. Starting from the same hint, its absolute errors were 0.0, 5.5 and 0.5 pixels on the three objects below. The largest error occurred at an interior score peak. Use the score curve and an independent geometric estimate when reviewing a pick. Jobs carry the selected numeric center, so a reconstruction worker can replay the geometry without loading the model. The methods guide records exact installed releases, model checksum, settings, raw scores and reproduction commands. [Tested methods and upstream releases](research/tested-tomography-methods.md)

![Model scores for the nine candidate centers on each of three objects, with known truth and selected center](figures/learned-center-sweeps.png)

## What happened on the acquired iPod scan?

The local test used 96 views taken every tenth projection from the original acquisition, all 15 white and 15 dark frames, and 16 × 16 detector binning over the full detector area. The prepared stack was 96 × 284 × 284 with 0.31484 mm pixels. Preparation used MAD adaptive reference merging, matched raw filtering before white/dark normalization, and no stripe removal. Preparation took about 20 s on this allocation. The same workspace sent the adopted center of 143.48 px and roll of +0.3994° to local LEAP FBP. The detached job completed 24 slices.

| Estimate at row 141.5 | Prepared center (px) | In-plane roll |
| --- | ---: | ---: |
| Multiple opposing pairs | 143.480 | +0.3994° |
| One opposing pair | 143.527 | +0.4618° |
| LEAP conjugate rays | 143.362 | +0.4905° |
| Vo, 48 views covering a half turn | 143.750 | +0.3994° retained |
| Learned picker, nine candidates around consensus | 145.480 | +0.3994° retained |

The consensus, single-pair and Vo centers span 0.270 px. The learned picker selected a center 2.00 px above consensus with a weak score peak. The projection diagnostics flagged possible truncation or background mismatch. The figure compares rows 50, 142 and 235 using identical display levels and shows signed changes from the detector-midpoint reconstruction. The acquired scan has no independently measured axis. Agreement between methods and changes to edge sharpness provide cross-checks, while the dense analytic phantoms above provide accuracy measurements.

![Binned iPod slices at three detector heights using midpoint and adopted geometry, with signed differences](figures/ipod-geometry-comparison.png)

The actual Geometry screen below shows the consensus measurement after reopening the saved iPod project and reconstructing its three default preview rows. The chart plots the measured center against detector row and marks excluded points. The header shows both prepared and native detector coordinates. The inspector and the adopted recipe read 143.480 px and +0.3994°.

![Live Qt geometry screen on the iPod scan with fitted observations, prepared and native readouts, and three reconstructed axial slices](figures/ipod-geometry-gui.png)

## Can I submit and resume the volume?

| Actual Qt Run target | Request and result |
| --- | --- |
| Local | Started a detached LEAP job on the interactive NVIDIA L40S allocation (10 CPUs, 20 GiB RAM). Reopened the saved project and verified the completed 24 × 284 × 284 iPod volume. |
| Cluster | Submitted phantom job 29789499 to the GPU partition with 4 CPUs, 6 GiB and one GPU. Slurm accounted it as COMPLETED, exit 0:0, elapsed 18 s. Reopening the project selected the submitted 24 × 256 × 256 volume even after a different recipe completed in the same directory. |
| Interrupted and resumed | Stopped the phantom FBP worker after the first eight-slice checkpoint. The first checkpoint kept its original completion timestamp after resuming. The assembled 24 slices were bit-for-bit identical to the independent Slurm result. |

The straight phantom also checked absolute calibration through TIFF preparation and full-volume assembly. Normalization matched direct white/dark arithmetic. The bulk median was 0.034966 mm⁻¹ against 0.035000 mm⁻¹ truth, 24-slice RMSE was 0.001216 mm⁻¹, and the inclusion appeared at its specified offsets of +26 and +16 pixels. The Run panel now permits submission from a host without a local LEAP installation, requires a GPU for a queued LEAP reconstruction, and checks Slurm accounting when a completed job leaves the live queue. Submission assumes a cluster Python environment with LEAP and shared access to the frozen recipe and run directory. [Local and cluster workflow](real-workflows.md)

Changing block size changes the computational neighborhood. On the 4° phantom, we reconstructed the same 24 slices using either one block or three eight-slice blocks with four slices of padding. The RMSE between those volumes was 0.00000586 mm⁻¹ for FBP and 0.00006325 mm⁻¹ for three-iteration RWLS. The largest voxel differences were 0.000168 and 0.000502 mm⁻¹, respectively. Keep the original block size and padding to resume the same numerical recipe.

## Which iterative solve should I use?

In **Run → Chunking and memory**, choose a strategy for LEAP RWLS, SIRT,
MLTR or ASDPOCS. FBP keeps the existing independent path.

| Iterative solve | Optimization and restart unit | Tradeoff |
|---|---|---|
| Independent (default) | One padded chunk | Frequent checkpoints. Neighboring chunks may disagree. |
| Grouped | Up to four batches with padding at the group ends | Fewer joins. An interruption repeats the unfinished group. |
| Global | The entire selected z range with available padding at its ends | No internal joins. All optimizer arrays must fit in host RAM. |

Grouped and Global pass the batch size to LEAP's native GPU projector
chunking API. Each solve initializes FBP once and keeps a single optimizer
across projector jobs. LEAP schedules the GPU work. Small datasets may fit
in a single job. Reducing the Global batch size does not shrink its host
volume. Selecting a shorter z range does. A transverse output crop only
reduces storage. Resume requires the same recipe. Update NeutronImagingTools
on the execution host before sending new modes to a cluster.

RWLS defaults to LEAP's smoothed transmission weights. To try the experimental
reference model, select at least three matching white frames and three darks
before preparing the dataset. Enable **Use reference noise** in Run. The GUI
samples the selected raw frames with the current crop and binning and saves the
noise ratio in the recipe. Recalculate after changing references or sampling.
The approximation assumes averaging and one noise ratio across the detector.
The portable processing preset omits this dataset-specific calibration.
See [reference measurements](validation/reference-noise.md) and the
[solver comparison](validation/rwls-boundaries.md).

## How large should each checkpoint be?

In **Run**, choose the target and set its host memory budget. For a remote GPU, enter usable VRAM per GPU. Local planning can query the visible CUDA device. The panel estimates the host and device working sets for the selected method, detector shape, roll, padding and reconstruction depth. **Use suggested block size** copies the proposed core-slice count into the submitted recipe. With unknown remote VRAM, the suggestion is limited by host RAM alone.

The planner leaves 15% headroom and includes fixed runtime allowances. For independent and grouped iterative solves it normally suggests up to 32 output slices per checkpoint. Enter measured seconds per core slice to target roughly one minute of recomputation per interrupted block. Global always uses one checkpoint. Large shared solves retain the small-slab allowance for the first 32 slices and scale additional storage with the solver's working arrays. Memory values are estimates and available device memory can change between planning and launch. Checkpoint *disk* usage is estimated separately in **Dataset → Estimate checkpoint storage**.

For the binned 24-slice iPod FBP job, the estimate was **1.04 GiB host / 0.52 GiB device**, with eight core slices suggested. As a planning-only comparison, feeding the planner all 961 views at the native 4,552 × 4,552 detector size, 20 GiB RAM, 44 GiB usable VRAM, +0.3994° roll and four padding slices gave **15 core slices**. At that size it estimated 16.48 GiB host RAM and 7.67 GiB VRAM for FBP, or 15.98 GiB VRAM for RWLS. The full native scan was not reconstructed in this audit.

![Measured LEAP FBP and three-iteration RWLS slab times and throughput](figures/gpu-slab-timing.png)

| Core slices per block | FBP time (s) | RWLS, three iterations (s) |
| ---: | ---: | ---: |
| 4 | 0.090 | 0.162 |
| 8 | 0.085 | 0.177 |
| 16 | 0.085 | 0.228 |
| 32 | 0.092 | 0.321 |

Measurements used a 180 × 64 × 256 input on one L40S with four padding slices per side. Times are warm medians of three runs and include checkpoint *reads* and the LEAP kernel. Startup and output writes add to wall time. From four to 32 slices, more work fit into each launch. At 32 slices, throughput reached about 347 slices/s for FBP and 100 slices/s for RWLS. Sampled process RSS across the tests was 767–902 MiB. Device-wide usage samples were 455–473 MiB at approximately 40 ms intervals and may miss short-lived allocations. An unbinned detector, a larger roll or an expensive iterative solve warrants timing a representative block before setting a restart budget. [Individual timings, memory samples and detector-row ranges](figures/gpu-slab-timing.json)

## Environment and scope

The tests used the local GUI and NeutronImagingTools checkouts in the cluster's `tomopy` environment. Both checkouts contain changes used in these results. The optional learned picker and its verified 1.05 GB checkpoint were installed separately for this account. Supported volume geometry here is parallel beam with in-plane detector roll. Out-of-plane tilt and TomoCuPy volume execution remain open. [Exact upstream releases and predictor setup](research/tested-tomography-methods.md)

The integrated GUI and stripe suite passed 243 tests and 87 subtests. The engine suite passed 271 tests and three subtests in the regular environment, with one optional OpenCV comparison skipped. With the headless OpenCV wheel available from a temporary directory, all 272 engine tests and three subtests passed. The detached local job, real Slurm job and GPU interruption experiment were separate from those automated suites.
