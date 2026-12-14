# Rotation center and detector roll

The Geometry panel reports the rotation center in zero-based **prepared detector columns**, evaluated halfway between the first and last prepared rows. Column zero is the center of the first pixel. Positive apparent roll means the axis moves toward larger columns as the row index increases. For physical roll `r`, the change in columns per row is `tan(r) × row pitch / column pitch`. Enter pitches in mm and the angle in degrees. This measurement describes in-plane roll. Out-of-plane axis inclination requires a separate calibration.

### Calibration with a known axis

An independent analytic acquisition projected three asymmetric Gaussian cylinders onto a 260-column × 164-row detector. Transmission was converted into 16-bit counts with white 30000 and dark 23. Raw TIFFs went through preparation, checkpoint reopening in Qt, geometry estimation, adoption and reconstruction recipe generation. Cropping native rows 14–157 and columns 9–254, then binning 3 rows × 2 columns, produced 48 rows × 123 columns. The prepared pitches were 0.24 mm per row and 0.16 mm per column. The true native axis at row 85.5 was column 142.600, giving prepared column 66.550 at row 23.5.

| Method | Input | True apparent roll | Qt prepared center (px) | Qt native column (px) | Qt roll |
|---|---|---:|---:|---:|---:|
| Multi-pair consensus | 36 views over 360°, 12 angle pairs | −3.000° | 66.549 | 142.598 | −2.9981° |
| Phase correlation | 36 views over 360°, one angle pair | +3.000° | 66.551 | 142.602 | +2.9981° |
| LEAP conjugate rays | 36 views over 360°, 5 angle pairs | −3.000° | 66.553 | 142.606 | −3.0021° |
| LEAP conjugate rays | 36 views over 360°, 5 angle pairs | +3.000° | 66.553 | 142.606 | +3.0021° |
| Vo Fourier consistency | 120 views over 180° | +3.000° | 66.750 | 143.000 | −0.7300° retained from manual input |

![Known and measured signed rotation axes. The first panel shows the negative-roll detector image. Both fitted axes overlap their analytic truths. The right panel shows signed center error at each sampled detector height.](figures/geometry-signed-roll.png)

For both signed cases, fitting the projections again after resampling measured residual roll below 0.0001° and center 63.540 px in the cropped output. The geometric transform predicted 63.541 and 63.543 px respectively. The Qt Run summary and frozen recipe used the values displayed by the working controls. The preparation image, fitted axis and reconstructed volume crosshairs use physical aspect ratios and pass through pixel centers.

Use consensus when the acquisition includes opposing views. Its plotted observations and accepted counts help expose inconsistent pairs. Phase correlation can use a single pair. Vo measures only the center from a central attenuation sinogram and preserves the working roll. It assumes approximately uniform half-turn coverage. Its coarse search is centered on the working hint, bounded by a quarter of the detector width and capped at 50 px on either side. This avoided a spurious center of 10.5 px in the small-detector test. A minimum on or beyond a search edge prompts the operator to adjust the hint. Cylinders with clean transmission exercise geometry conventions and interpolation. Experimental truncation, noise and angle errors can produce larger errors.

### Experimental cross-check

The **LEAP conjugate rays** selector uses the installed LEAP CPU library on parallel-beam projections. Up to five opposing pairs are selected across the scan within the smaller of 1° or approximately half the measured angular spacing, with a 0.05° tolerance floor. Each pair is loaded in turn. Positive finite transmissions are converted to attenuation. LEAP's `find_centerCol` measures the central row or both rows bordering the midpoint. LEAP's `conjugate_difference` then measures the residual across a fixed overlap region as physical roll varies within ±5°. The median of accepted pairs supplies the working center and roll. `measured-geometry.json` records the individual centers, rolls, angle errors and rejections. **Model in LEAP** applies the working geometry during reconstruction. [LEAP geometry calibration documentation](https://leapct.readthedocs.io/en/stable/ctgeometries.html)

The bounded search avoids an out-of-range cost-array index in LEAP 1.26's `estimateTilt` routine. In the native center search, perfect integral-column agreement can also produce a neighboring center because zero cost is treated as missing. The adapter checks complete overlapping central profiles at neighboring integer columns and restores a perfect match. A regression covers a true centered axis at integral column 61. [LEAP 1.26 calibration source](https://github.com/LLNL/LEAP/blob/v1.26/src/find_center_cpu.cpp)

The 96-angle iPod scan had a 284 × 284 prepared detector. At row 141.5 consensus gave center 143.480 px and roll +0.3994°. Single-pair phase correlation gave 143.527 px and +0.4618°. LEAP gave 143.362 px and +0.4905°. Its five pairs ranged from 143.128 to 143.534 px and from +0.4868° to +0.5369°, each 0.1873° from exact opposition. Both LEAP and phase reported possible edge truncation or background mismatch. Vo selected the first 48 angles and returned 143.750 px, retaining the consensus roll. The four center estimates span 0.388 px. This measures agreement on the iPod, which has no independently measured rotation axis.

### The August 2026 native iPod reconstruction

Job 19930938 ran August 9–10 with 961 views on a 4,472-row × 3,552-column detector crop. The job log records center 1800.905518 px, roll **−4.900000°**, and completion of 111/111 FBP/RWLS chunks, including 53 skipped during resume. The August 6 separately prepared 2×2 volume (job 19792339) recorded **+0.498187°**. The later November GUI job used **+0.3994°**. The original August 1×1 TIFF stack and attenuation cache were absent from their logged scratch paths at the time of this investigation.

The August 11 full-stack comparison repeated LEAP's historical estimator on the saved 1×1 attenuation using both parallel rays and the legacy cone distances (4,394 / 4,434 mm). Both models returned **−4.9°**. The fitted centers differed by only 0.073 native px. A separate row-band fit measured **+0.3907°** on the 1×1 input. The table gives the saved mean squared difference between opposing projections on finite interior pixels. Lower values correspond to closer alignment.

| Model | Historical −4.9° | Zero roll | Row-band +0.3907° |
| --- | ---: | ---: | ---: |
| Parallel | 0.50941 | 0.05678 | 0.02166 |
| Legacy cone | 0.51344 | 0.05834 | 0.02411 |

The native estimator's trial range extends from −4.9° to +4.9°. The August reconstruction script accepted its lower endpoint and applied it directly. Its stderr records invalid divisions during normalization and stripe correction. A later test on the native cache describes retained NaNs. LEAP's scalar error accumulator squares the residual for every in-bounds sample. Missing values can invalidate entire trial scores and leave the search at its initial index. The original array and internal scores are unavailable, so the precise trigger cannot be attributed conclusively. [LEAP 1.26 tilt search and cost](https://github.com/LLNL/LEAP/blob/v1.26/src/find_center_cpu.cpp#L154-L246)

For an independent sensitivity check, we evaluated all 99 angles on the finite 16×16 binned iPod data using LEAP's conjugate differences. Masking one interior detector pixel through the views made every ordinary interior mean-square score nonfinite. Restricting the calculation to finite pixels recovered the same +0.5° grid minimum seen before masking. This controlled check tests the missing-data mechanism on the binned scan. It does not identify the missing samples in the historical run.

![Same three binned iPod rows reconstructed with the historical negative roll, zero roll, and the adopted positive roll](figures/ipod-historical-roll.png)

The figure holds the center, input data, FBP settings, and display levels fixed. With −4.9°, the casing develops displaced and doubled edges away from mid-height. Across half the original detector height, the difference between the historical and row-band slopes amounts to about 207 native pixels. These are diagnostic reconstructions from the November binned checkpoint. [Comparison script](validation/ipod_roll_comparison.py)

The original records are `~/Python/logs/tomo_ipod_2GPUs_19930938.{out,err}` and `~/orcd/scratch/Reconstructions/iPod/TiltTest_1x1/native_leap_fullstack_1x1_and_2x2_20260811T122520Z/iPod_native_leap_conjugate_results.json`.

### TomoPy preview accuracy

Independent analytic projections around column 50.3 px provided two reconstruction inputs, angles 0–179° and 180–359°. Each half-turn images the same object. The table reports the norm of the difference divided by the norm of the first image, over the central image after excluding 20 boundary pixels per side. Native ray-driven FBP and SIRT use a center parameter displaced by half a pixel from the prepared pixel-center coordinate. Gridrec takes the prepared coordinate directly. Both the workspace and standalone slice trial perform the conversion.

| TomoPy kernel | Detector width (px) | Disagreement at input 50.3 | Disagreement at input 50.8 | Applied parameter |
|---|---:|---:|---:|---:|
| Gridrec | 95 | 0.066% | 62.10% | 50.3 |
| Gridrec | 96 | 0.066% | 62.14% | 50.3 |
| FBP | 95 | 9.87% | 2.65% | 50.8 |
| FBP | 96 | 9.98% | 2.42% | 50.8 |
| SIRT, 15 iterations | 95 | 32.92% | 6.58% | 50.8 |
| SIRT, 15 iterations | 96 | 33.40% | 6.14% | 50.8 |

Run the calibration regressions with `python -m pytest tests/test_geometry_calibration.py tests/test_workspace_geometry.py` in the scientific environment. The tests generate independent analytic projections for both roll signs and both detector-width parities, exercise the installed TomoPy kernels and check the image coordinates used by Qt.
