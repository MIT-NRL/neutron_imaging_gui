# Processing trials and image measurements

## Radiography

Run **Process all** to inspect the result on the same tab. The action then reads **Reprocess**. After editing that step, **Continue** offers to reprocess first, restore the last processed settings for that step or cancel. Changes upstream invalidate later steps. See [white-field registration](white-field-alignment.md).

Open **Analysis** below the images. Move or resize the cyan signal and amber reference boxes. Measurements run on release and never apply corrections. Select X, Y, sum, mean or histogram. Detector profile positions refer to the original detector when crop and binning metadata are available. Saved-stage sinograms and volume views use separate grids. **This group** overrides the shared rectangles. The workspace retains rectangle definitions and the latest compact quality measurements. CSV exports record region bounds, coordinate origin, binning and measurement context. PNG exports the current chart.

**Measure all available** reads compatible cached outputs or review products. Missing planes yield gaps. Select a trend point to browse the corresponding group. **Exposure** on Merge or Review uses 2–8 raw repeats. It compares subset averages with the selected merge on the ROI when supported. The variance model fits a nonnegative noise term proportional to inverse duration plus a constant floor. The 180 s prediction is a model estimate. Scan duration includes the entered overhead per view. Verify actual exposure durations and a representative high-attenuation view before interpreting predictions.

Replacement maps aggregate changes over each display block. Hover for block extent and count, then click to inspect each changed pixel and signed difference. Binned tomography values are prepared intensities located at the first detector pixel of their bin.

## Tomography

In Dataset, choose **Processing resources**. Disk cache retains the existing resumable workflow. Choose local RAM for temporary trials. Select a projection in the comparison controls, five evenly spaced loaded views, a half-open range of prepared detector rows across all angles, or the full loaded scan. Loading stride and limits still apply. Run **Process scope** on a preprocessing tab. Browse the latest RAM result with the projection or sinogram slider. Subsequent trials can recompute prerequisites. RAM results do not reopen as checkpoints. Select Disk cache and Full scan for production or cluster submission. GPU execution requires a supported GPU method and device. The compute selector checks compatibility with the chosen algorithms.

Use **File → Export portable trial** for a JSON recipe with ordered SHA-256 source fingerprints, analysis regions and trial scope. Import it on the target and select the new common source root. Verification reads all TIFFs. The imported trial starts locally in RAM and uses the target machine's execution settings. Inspect paths, loading stride, limits, angles, compute settings and writable output before submitting through the existing cluster controls. The scientific recipe export remains available independently.
