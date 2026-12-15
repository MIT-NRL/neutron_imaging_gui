# Radiography workflow

1. **Dataset.** Add one or more sample exposures. Add white fields to produce
   normalized transmission. Dark fields are optional.
   **Include subfolders** applies to opening a dataset and adding a folder.
   Leave it off to skip nested scans and previously exported images.
2. **Process.** Start in **Overview**. Check the exposure and group counts.
   **Load settings…** and **Save settings…** transfer the processing recipe and
   dose ROI as JSON. Sources, output locations and machine limits stay local.
   Loading a file leaves existing results unchanged until **Process dataset**
   runs the recipe for every sample group and opens Review.

   **Merge** defaults to **Sample name + UID**. For example,
   `iPod_imaging_85mm_3f245f6a_0001.tif` belongs to sample `iPod_imaging_85mm`,
   scan `3f245f6a`. The trailing number is the exposure index. A simple name
   such as `part_0001.tif` groups with `part_0002.tif`.
   **Same name across UIDs** combines multiple scans of each sample.
   **All samples together** combines every sample file. Only use it for a
   single fixed sample. Adding sample files restores the default grouping.

   **Normalize** defaults to **Auto (use selected white fields)**. With no
   whites, processing returns merged counts. With whites it computes sample /
   white, or (sample − dark) / (white − dark) when dark fields are present.
   Choose **Merged counts only** to skip references or **Normalized transmission**
   to require white fields.

   Open a step and select a group. **Preview step** runs through that step and
   compares the input and output. Crop, Merge and Raw outliers can also preview
   white or dark fields. Preview again after changing a setting to compare
   outputs. Differences require matching detector grids and upstream inputs.
   **Use previous settings** restores that step. On **Dose**, use **Set open-beam
   ROI…** to place the rectangle on pre-dose transmission across sample groups.

   **Align** optionally shifts the merged white field for each sample group.
   Choose **Preview step** and find a dark detector defect visible in both the
   white field and the sample. Click it on the left white field. Select more
   shared defects if available. Set the search half-width to include the same
   defect in both images while excluding other dark features. Preview again to
   check the measured Y and X shift, aligned white and signed difference.
   Spot coordinates use the original detector grid. Recheck them after changing
   the crop or loading a recipe. The measured shifts are recorded per group in
   the normalization diagnostics. The exported merged white stays unshifted.

   In Overview, **Save variant…** runs all steps for one group. **Compare
   variants…** displays two results at the same scale. Use either variant's
   settings to repeat the reduction. Processing needs no output folder by
   default. Choose a folder when exporting, keeping a lossless checkpoint
   or saving a variant too large for automatic replay.
3. **Review.** Inspect the results with colormap, gamma, and min/max sliders.
   The display starts at the 1st and 99th percentiles. Choose **Raw** to use
   fixed limits in array units or **Reset** to restore the display. Compatible
   products share the same intensity scale. Display controls affect appearance.
   Comparison is off after a new reduction completes.
   Enable it to choose a sample group and product independently on each side.
   Each image has a compact selector row; the sample selector appears when more
   than one group is available. Full names are available on hover. Use
   original/denoised transmission and their difference to check smoothing.
   Drag the horizontal divider above the histogram/profile to resize that area
   or collapse it to the bottom. **Plots** hides or restores the area, retaining
   its last open height within the session. Plot visibility is saved in the
   workspace. The charts start open in a new workspace.
   Double-click an image to fit the complete image in its canvas.
4. **Export.** **Analyze and export…** is available in Review and Export.
   Choose the viewed image and drag an ROI to plot mean or summed X/Y profiles.
   Export styled PNG, PDF, or SVG figures, full-image or ROI TIFF, or profile
   CSV with coordinates. **Export all products…** opens a dialog to select scientific
   products and metadata. **Export displayed image…** writes the array selected
   on the right. Both use scientific values before display contrast and gamma.
   Save the workspace to keep settings and its checkpoint reference for later review.

The processing order is crop every role → merge → matched raw outlier filtering
→ optional white-field alignment → normalization with optional dose scaling → optional normalized outlier
filtering → optional transmission denoising → attenuation. A crop change marks
the current result as requiring a new reduction; it does not change an already
calculated result or its coordinate system.

Mean merging streams one exposure at a time. Median and MAD use a temporary
stack per active worker. Only merged images and requested products remain in RAM.
The processor checks the expected working size using TIFF headers before it
decodes pixels. Use a detector crop or process independent groups separately
if the estimate exceeds the workspace memory budget. Splitting a single group
into batches changes the inputs to its median or MAD estimator.

Beam-dose normalization matches the dark-subtracted sample ROI statistic to the
white reference. See [processing procedure](processing-procedure.md) for the
equations and the distinction between the radiography and tomography estimators.
Use an ROI outside the specimen and within the retained detector area.

Older workspaces saved on References or Normalize open on Process with their
processing settings preserved.

## Reopening results

By default the workspace records a recipe and source identities for reductions
using at most 128 exposures, including any references used. The TIFFs together
must fit within 64 MiB on disk and within 64 MiB as full float32 frames before
cropping. Reopening verifies file metadata and SHA-256 hashes, then reruns the
saved settings in a background worker. Small numbered variants use the same
policy when opened for comparison. If an input changes, review the files and
process again. Keep the original paths available.

Larger numbered variants use lossless checkpoints. Larger full reductions stay
in memory by default. Reopen the settings and choose **Process dataset** to
repeat them. To preserve exact pixels for any input size, enable **Keep latest
result on disk for reopening** before processing and save the workspace.
