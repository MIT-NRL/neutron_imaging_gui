# LEAP screw scan validation with a tall phantom

LEAP 1.26 reconstructed a 48 mm phantom through a 9.6 mm detector height on an NVIDIA L40S. For a parallel-beam neutron scan, start with **one usable detector height of travel per turn**, enough angular samples for the object diameter, and **half a detector height of extra travel at each end**. In this simulation, about 240 views per turn gave good results at 0.20 mm sampling across a 15 mm object. The same benchmark exercised LEAP’s native helical cone-beam FBP in a separate finite-source geometry.

## Simulation

The phantom has an elliptical body, asymmetrical inclusions, two thin central features, and wide, high-contrast features near the ends. The detector has 48 rows and 96 columns at 0.20 mm effective sampling at the rotation axis. The reconstruction grid is 240 × 96 × 96 at 0.20 mm isotropic spacing. The script integrates rays through the analytic ellipsoids independently of the LEAP projector and compares against ground truth averaged over 4 × 4 × 4 positions per voxel.

The angle advances by 360° divided by the nominal views per turn plus 0.61803399. The stage advances by a constant amount per frame. The start angle is 11° and no acquired angle repeats modulo 360° in any moving scan. Depending on pitch, angular travel is 2.86 to 12.00 turns. Pitch is axial travel per turn divided by the effective detector height at the rotation axis. Most scans extend approximately 4.8 mm past each end of the phantom. The default comparison uses noiseless attenuation. Two parallel-beam runs apply Poisson noise to transmitted counts before the logarithm.

## Parallel beam

Each frame supplies a row at the requested object height according to its recorded axial position. Linear interpolation between the two adjacent detector rows gives the projection for that height. The reconstruction selects roughly one complete half-turn of interpolated rows and feeds those sinograms to LEAP’s standard parallel-beam FBP. It checks that each slice has at least 180° of available measured angles before selecting the window.

![Parallel screw scan and fixed-height reconstructions with signed residuals and slice RMSE. Orange marks slices with insufficient angular coverage.](../figures/screw-scan-parallel.png)

| Pitch | Turns | Frames | Slices reconstructed | Volume RMSE (10⁻³ mm⁻¹) |
| ---: | ---: | ---: | ---: | ---: |
| Fixed-height reference | 0.50 | 120 | 240 / 240 | 0.868 |
| 0.50 | 12.00 | 2,889 | 240 / 240 | 0.863 |
| 1.00 | 6.00 | 1,445 | 240 / 240 | 0.849 |
| 1.50 | 4.00 | 964 | 240 / 240 | 0.840 |
| 1.85 | 3.25 | 782 | 240 / 240 | 0.837 |
| 2.10 | 2.86 | 689 | 0 / 240 | — |
| 1.50, no planned overrun | 3.34 | 804 | 214 / 240 | 0.849 |

The fixed-height reference uses an ideal detector that spans the whole phantom. Its 120 views provide a half-turn with exact slice heights. The pitch comparison uses approximately 240.62 views per turn. RMSE is measured across the full transverse image on all reconstructed slices. The no-overrun case omits about 2.6 mm of output at each end, so its RMSE covers a smaller volume.

At pitch 1.85, the narrowest measured angular window was 188.5°, leaving about 8.5° above the coverage requirement. Pitch 2.10 exposed each slice over at most 167.6°. For the simulated parallel beam, the interior angular window is approximately 360° × usable row-center span ÷ travel per turn. The row-center span is 9.4 mm on this 48-row detector, so the geometric half-turn ceiling is about 1.96 detector heights per turn before discretization or any margin for detector crop, stage error, or unusable rows.

At pitch 1.00, approximately 120, 180, 240, and 360 views per turn yielded RMSEs of **0.979, 0.868, 0.849, and 0.843** × 10⁻³ mm⁻¹. Increasing the view count from 240 to 360 gained little for this phantom. At 240 views per turn, Poisson noise raised RMSE to **1.618** × 10⁻³ mm⁻¹ at 20,000 effective open-beam counts per pixel per frame and **4.435** × 10⁻³ mm⁻¹ at 2,000. These counts describe the simulated Poisson signal. Camera ADU require detector-specific calibration.

## Cone beam

The modeled point source is 60 mm from the rotation axis and 80 mm from the detector. Detector pixels are 0.2667 mm, equivalent to 0.20 mm at the axis. LEAP takes unwrapped angular positions and a constant pitch through `set_conebeam` and `set_normalizedHelicalPitch`. The script verifies the model’s axial source positions against the simulated trajectory before calling native helical FBP on CUDA. LEAP’s pitch normalization uses the detector height projected to the rotation axis. [LEAP geometries](https://leapct.readthedocs.io/en/latest/ctgeometries.html) · [LEAP helical demo](https://github.com/LLNL/LEAP/blob/v1.26/demo_leapctype/d03_helical.py)

![Native LEAP cone-beam helical reconstructions with signed residuals. Pitch 2.10 produces broad artifacts. Pitch 1.50 without overrun increases end errors.](../figures/screw-scan-cone.png)

| Pitch | Frames | Volume RMSE (10⁻³ mm⁻¹) | End RMSE (10⁻³ mm⁻¹) |
| ---: | ---: | ---: | ---: |
| 0.50 | 2,889 | 0.813 | 0.742 |
| 0.75 | 1,926 | 0.855 | 0.902 |
| 1.00 | 1,445 | 0.896 | 1.039 |
| 1.25 | 1,156 | 0.902 | 1.053 |
| 1.50 | 964 | 0.912 | 1.083 |
| 1.85 | 782 | 0.971 | 1.196 |
| 2.10 | 689 | 2.546 | 2.210 |
| 0.75, no planned overrun | 1,606 | 0.878 | 1.007 |
| 1.50, no planned overrun | 804 | 1.527 | 2.947 |

All native cone-beam cases returned 240 finite slices. The end metric uses the outermost 4.8 mm on each side. At pitch 2.10, broad artifacts appeared throughout the volume and the bulk attenuation median fell from about 0.0350 to 0.0332 mm⁻¹. At pitch 1.50, omitting planned overrun increased end RMSE by 2.7×. At pitch 0.75 and with overrun, about 120, 240, and 360 views per turn gave volume RMSEs of 0.906, 0.855, and 0.854 × 10⁻³ mm⁻¹.

## First scanner trial

- **Parallel beam.** Start at pitch 1.0 with half a usable detector height of overrun at each end. Test 1.5 on a short repeat if acquisition time matters. At the simulated scale, those pitches advance 9.6 or 14.4 mm per turn, respectively. At 240.62 views per turn, they advance about 0.040 or 0.060 mm per frame.
- **Point-source cone beam.** Start at pitch 0.75–1.0 with the same overrun measured at the object plane. Pitch 0.50 improved recovery near the ends at roughly twice the frames of pitch 1.00 in this geometry.
- **Angular sampling.** For parallel beam with an object diameter of D and target pixel sampling Δx, a starting estimate is πD / Δx views per 360° if each slice uses one half-turn. That works out to about 236 views per turn here. The instrument’s effective resolution, object diameter, count budget and exposure blur should set the acquisition rate at full resolution. [NIST discussion of angular sampling](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=903365)
- **Frame metadata.** Record the paired encoder angle and height at exposure midpoint for each frame, with an unwrapped angle and a calibrated height sign and zero. With continuous motion, check that both the axial displacement during exposure and the tangential displacement at the specimen edge fit the resolution budget. At the phantom’s 7.5 mm edge radius, continuous full-duty capture at 240.62 views per turn would sweep about 0.20 mm tangentially during a frame. The benchmark uses instantaneous exposures.

The current GUI uses parallel-beam geometry. A screw-scan reconstruction would pass calibrated per-frame heights and angles from preparation to reconstruction, resample at each output height, and report angular coverage before running FBP. The simulated projections assume known detector alignment and center, exact motion and a single detector field of view across the object width. Instrument validation needs measured beam geometry, exposure timing, and a scan of a calibration object with recognizable features at both ends.

## Reproduction

Run from the repository root with Python 3.13, LEAP 1.26, NumPy, Matplotlib and a CUDA device. Each output directory must be new. The script writes metrics, per-slice error and coverage profiles, and the figure for each geometry. [Benchmark script](../validation/screw_scan_phantom.py) · [Measured results](../validation/screw-scan-results.json)

```bash
conda run --no-capture-output -n tomopy python docs/validation/screw_scan_phantom.py runs/screw-parallel
conda run --no-capture-output -n tomopy python docs/validation/screw_scan_phantom.py runs/screw-cone --geometry cone
```
