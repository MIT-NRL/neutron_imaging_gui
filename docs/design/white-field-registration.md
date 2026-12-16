# White-field registration and detector tilt

**Created** 16 December 2026 · Companion to [processing](shared-processing.md) and [analysis](shared-image-analysis.md)

## Operator workflow

1. Select isolated detector blemishes visible through open beam or thin sample material. Click the unshifted white field. Store native detector coordinates and convert to cropped pixels only for processing.
2. On Preview step, match each white patch independently in the selected merged sample within the search radius. Show the measured matches on the sample, distinguish weak matches and report displacement and fit quality. Preserve the original picks for editing. Compare uncorrected and corrected transmission before running all groups.
3. Keep translation as default. Offer an optional rigid fit for two or more separated matches. Report rotation about the detector center and the center shift. This estimates in-plane roll only. Three or more widely spaced points help reveal inconsistent matches. Reject degenerate fits and avoid silent fallback.
4. Apply the transform once to the merged white before normalization. Leave dark and sample untouched. Save method, picks and fitted diagnostics with the run. Keep existing minimum-based recipes readable.

## Methods and validation

Compare smoothed minima with local normalized cross-correlation of background-subtracted texture. The latter reduces sensitivity to intensity changes and nearby sample shadows. Check an automatic grid of patches with consensus filtering as a click-free alternative. Avoid trusting whole-frame correlation when sample edges dominate. Check matching on held-out spots and inspect residuals in uniform transmission regions.

Use ChamberRadiographs (24 white, 24 dark, 15 groups of five exposures). Retain separate groups even for duplicate angles. Test known translations and rotations, partial crops, subpixel shifts, ambiguous or obscured patches, preview versus final processing and saved settings. Measure registration independently of any change in exposure or denoising. Keep raw TIFFs read-only.

## ChamberRadiographs results · 16 December 2026

I averaged each of the 15 groups separately and used a common mean of the 24 whites. A 7 × 7 grid with ±32 px search, σ = 2 px and subpixel refinement gave a mean clockwise roll of −0.0175° in image coordinates. For each group I compared the transforms to a second set of local matches centered at y and x = 800, 1400, 2000, 2600, 3200 and 3800. The second fit excluded inconsistent or weak points. Mean group RMS displacement on those matches fell from 0.595 to 0.383 px, improving in all 15 groups. The metric measures internal consistency. No independent detector position measurement was available.

I also ran the GUI processing engine on the middle 0° group with mean merging and raw filtering off. Grid matching returned ΔY −21.121 px and ΔX −3.356 px with roll −0.0181°. Four manually specified texture patches at Y,X (800,800), (1400,3200), (3200,2600) and (3200,800) returned −21.024 px, −3.340 px and −0.0185°. Both aligned transmission previews matched the corresponding final results at every sampled pixel.

For the exposure pilot I used two 60 × 200 rectangles starting at X,Y (3450,1750) and (3210,1750) in the same five raw frames. Across all 31 nonempty subsets, average CNR for mean merging increased from 1.41 at one frame to 2.40 at five, compared with 2.47 for five-frame adaptive MAD. The analysis treats 120 seconds per frame as an input assumption. These are spatial measurements on raw crops. Reference noise, crop boundary effects, detector drift and reconstruction quality need separate evaluation before using the model to set acquisition time.
