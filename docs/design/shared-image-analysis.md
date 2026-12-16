# Shared image analysis during processing and review

**Created** 16 December 2026 · **Updated** 16 December 2026

Design proposal · Companion [processing and storage plan](shared-processing.md)

## Operator workflow

Use one collapsible **Analysis** panel below the images in Radiography Process and Review, then reuse it in Tomography Preprocessing and Results. Keep the processing controls on the right. A draggable horizontal divider gives space back to the images. Remember panel height, selected plot and open state per workspace. Do no background analysis while collapsed unless a requested measurement is running.

```text
             Input image          Output image         Difference if available
────────────────────────────── drag to resize ─────────────────────────────────
▾ Analysis    [Profiles] [Quality] [Artifacts] [Exposure]       [Export…]
 ROI list and colors      │ Input ───  Output ┄┄┄      Sample 3 of 15
 + Draw   Rename   Delete │
 Signal     [Wall      ▾] │                 Plot
 Reference  [Interior  ▾] │
 X / Y      Mean / Sum    │             Position (mm)
 [Measure all available]  │ Input       Output       Change      Valid pixels
```

1. Draw on either image. Mirror the rectangle on compatible views. Default to an X profile averaged across the selected rows. Toggle Y, integrated sum, mean or histogram. Show counts or physical units and native detector coordinates.
2. Update the selected measurement on drag release. During dragging, optionally show a clearly labeled display-resolution estimate. Use the full-resolution numerical region for reported values. Show **Run Preview step** when the output does not exist. Never run the processing stage from a measurement edit.
3. **Preview step** supplies the selected pair. **Process all** stays on the current tab. If analysis is open, collect the requested scalar measurements as each group finishes. **Measure all available** reads existing arrays only. Mark unavailable groups as gaps. Clicking a plot point moves the existing slider.
4. In Review, select any saved plane, compare groups or review recorded processing history. Review uses the same controls. Keep existing data and figure exports accessible. A new ROI can measure a saved final image immediately. Rebuilding a missing intermediate requires an explicit processing action.

## Measurement definitions

| View | Calculation and interpretation |
| --- | --- |
| Profiles | Reduce finite pixels perpendicular to X or Y. Report valid count per bin. A bin with no valid data is missing, including for sums. |
| Spatial SNR | Mean divided by sample standard deviation in a uniform region. Also report relative noise as 100 × SD / absolute mean. Texture, gradients and edges contribute. Do not default to a whole-image estimate. |
| Internal contrast | Select feature F and reference R within the sample. Show signed difference and 100 × (mean F − mean R) / mean R. Label the reference explicitly. |
| CNR | Absolute difference of means divided by sqrt((variance F + variance R) / 2). Use matched units. State this convention in exports. |
| Denoising | Compare SD, SNR, CNR and absolute contrast retention across the same two regions. Pair with a line profile through an edge and the signed residual to expose lost structure. Higher SNR alone cannot establish improvement. |
| Attenuation | Prefer mean, SD, difference and CNR. Suppress ratio metrics near zero, including open-beam attenuation. |

Show missing values with a reason for insufficient valid samples, invalid denominators, saturation or unsupported coordinates. Do not treat a constant region as infinite quality. Keep counts, transmission and attenuation on separate scales. Show absolute change for signed or near-zero baselines.

## Stage defaults and artifacts

There is no dedicated universal Artifacts panel today. Reuse the existing outlier maps, alignment comparisons and tomography stripe tools. The repository's ignored `artifacts/` folder is for generated files, not project data or plans.

| Stage | Initial plot | Optional artifact diagnostic |
| --- | --- | --- |
| Crop / Merge | First exposure vs merged counts, per-exposure ROI means | Invalid or saturated fraction when detector limits are known, unstable pixels |
| Raw and normalized outliers | Before and after profiles | Replacement count, fraction and existing replacement map |
| Align / Normalize | Reference and sample profiles, transmission uniformity | Shift versus group or angle, alignment residuals, invalid reference pixels |
| Dose | Existing transmission and optional reactor power trend | Flag abrupt scale changes. Reuse the chart without adding a duplicate. |
| Stripes (tomography) | Sinogram profiles before and after | Detector-column residuals across angles. Inspect reconstructed rings separately. |
| Denoise / attenuation | CNR and edge profiles | Signed residual, contrast loss, clipped transmission |
| Review / Results | Product selector and stage history | Compare flagged samples or slices and jump to the matching view |

Diagnostics are read-only. No automatic filtering, rejection or threshold-based acquisition decisions. Start with numeric evidence and overlays, then introduce configurable warnings after validation.

## Outlier replacement display audit

**16 December 2026 · Reproduced with synthetic arrays on commit `6176f95`.** Investigate before building further pixel-level analysis. The reported symptom is a blue or orange marker whose before and after hover values appear identical, even when zoomed in.

### Confirmed display mismatch

- Radiography uses `radiography_stages._preview` to retain one pixel per display cell. For a 4552-pixel-wide detector the stride is 5. The comparison shows the upper-left pixel of each 5 × 5 block.
- In contrast, `image_analysis.mark_replacements` combines changes from every finite pixel in that block. Orange means at least one value decreased, blue means at least one increased, and violet means both occurred. The map contains category codes, not intensities.
- `workspace_widgets.ImageCanvas` reads the displayed array at the cursor and formats values to five significant digits. Zooming into a decimated array cannot recover missing pixels. Rounding can also conceal small changes at native resolution.
- `prepare_preview_inputs.py` uses the same sampling and flag aggregation in tomography. Verify both interfaces before sharing a readout.

### Reproduction and evidence

Start with a 10 × 4552 float32 image of 100. Set two outliers in the before array, then supply a known corrected array of 100. Call the actual preview and replacement-map helpers. Coordinates below are zero-based (x, y).

| Native pixel | Native before → after | Preview cell | Map | Displayed before → after |
| --- | --- | --- | --- | --- |
| (3, 2) | 900 → 100 | (0, 0) | Orange | 100 → 100 |
| (7, 3) | 5 → 100 | (1, 0) | Blue | 100 → 100 |

The map counted two changes correctly. Both intensity samples came from unchanged neighbors. This isolates a display ambiguity. It does not verify the filter on the reported acquisition.

### Proposed correction and acceptance tests

1. Label the overview as a block map whenever stride exceeds one. Hover should show native block bounds, changed count and direction. Do not imply that the sampled corner was replaced.
2. On click or deep zoom, fetch the matching native input and output tile from the same sample, step and recipe. Synchronize the three panes. Show native x, y, before, after and signed change with sufficient precision. If multiple pixels changed, let the operator inspect each. If native data is unavailable, say so explicitly.
3. Test raw and normalized outlier stages with the real filter enabled and disabled. Cover stride 1 and 5, both signs in one block, partial edge blocks, row-chunk boundaries, crop offsets, binning, NaNs and changes smaller than the current readout precision.
4. For each selected pixel compare the readout against the actual native arrays and verify the mask direction, linked cursor position and replacement total. Repeat on a real radiograph and tomography projection. Confirm zooming and panning never rerun the filter or load a whole stack.

## Data and implementation

- Extract the profile and ROI controls from `radiography_analysis.py` into a reusable Qt panel. Keep numerical routines in `image_analysis.py`. Use `ImageCanvas` and `ComparisonDisplay` for overlays and linked axes. Start with named rectangles. Allow shared regions and per-group overrides, plus a one-time copy of the Dose ROI. Never bind analysis edits to correction settings.
- Give the panel an image provider with source identity, step, input/output, quantity, group/angle, native origin, binning, spacing, shape and an ROI reader. Convert display coordinates once. Flag partial overlap and incompatible grids. Never silently reuse a detector ROI on a sinogram or reconstructed slice. Preserve separate coordinate spaces for each.
- Run large measurements in cancellable workers with generation IDs. Discard obsolete responses. Retain scalar tables and selected profiles, not extra image stacks. Key results by source, recipe through the step, geometry, ROI revision and metric definition. Changing a region invalidates its measurements only.
- Save versioned ROI definitions, panel preferences and compact measurements with the project. Export CSV with units, bounds, group, stage, valid count, recipe and metric definition. Reuse styled figure preferences for plots. Old projects start with no analysis regions.

## Later milestone for tomography exposure planning

Expose **Exposure** from Merge and Review when repeated source frames exist. Keep this calculation opt-in. For five 120-second exposures at a fixed angle, evaluate all 31 nonempty subsets at 2, 4, 6, 8 and 10 minutes. Process one group at a time with fixed reference and correction choices. Compare ordinary averaging against the selected merge method where supported. Record any fallback for small subsets. Keep pre-denoising results primary.

Plot measured within-sample CNR and noise against exposure, with the spread among overlapping subsets labeled as descriptive. Estimate temporal variation from corresponding pixels across aligned repeats. Report beam drift separately. A shared white field can hide reference noise in temporal estimates. Distinguish single exposures from summed integration time. Label three minutes as a model estimate and recommend checking a real three-minute exposure at a representative high-attenuation angle. Compare projected scan durations including overhead. Validate with a small reconstruction before extrapolating to reconstructed quality.

## Delivery and acceptance

1. **Profiles first.** Wire Merge, Denoise and Review. Verify native sums and means against direct array slices after cropping and display downsampling. Moving an ROI must trigger zero processing jobs.
2. **Quality and history.** Add paired metrics, batch trends, persistence and export. Test known contrast, NaNs, constant regions, sample overrides, canceled jobs and reopened projects.
3. **Diagnostics and tomography.** Connect existing artifact maps and row/angle providers. Verify that switching views preserves valid ROIs and never silently transfers incompatible ones.
4. **Exposure study.** Test synthetic independent noise and a fixed noise floor. Pilot on ChamberRadiographs with matched feature and reference ROIs. Report assumptions alongside every prediction.
