# Radiography workflow

1. **Dataset.** Add one or more sample exposures. Add white fields to produce
   normalized transmission. Dark fields are optional.
2. **Process.** In **Normalize**, **Auto (use selected white fields)**
   produces merged detector counts when only samples are selected. With white
   fields it produces transmission using sample / white, or
   (sample − dark) / (white − dark) if dark fields are present.
   Select **Merged counts only** to skip reference processing even when
   references are loaded. Select **Normalized transmission** to require whites.
   By default, a final numeric suffix such as `part_0001.tif` groups repeat
   exposures. Check the displayed number of groups. Select **Merge all selected
   sample exposures together** to combine differently named files from one
   fixed sample into a single image. Keep different positions or times separate.
   Open the tab for the step you want to tune. Choose a sample group and run
   **Test step** to see its input and output. Crop, Merge, and Raw outliers can
   also show the white or dark reference. Change a setting and test again to
   compare the previous and current outputs. A signed difference requires
   matching detector grids and upstream inputs. **Use previous settings**
   restores the settings for that step. **Process step** applies the current
   settings to the selected sample group. Later steps can reuse compatible
   results in memory. On **Dose**, use **Set open-beam ROI…** to place the
   rectangle on pre-dose transmission and inspect it across sample groups.
   On **Summary**, **Test current settings** runs the complete reduction on
   one sample group and saves a numbered variant. **Compare saved variants…** can
   inspect any two tests at the same display range, with a signed difference
   for matching sample exposures, crop, and product. **Use left settings** or
   **Use right settings** restores the selected processing settings. Tests are
   visible under **Processing variants** in the project tree and reopen with
   the workspace. Choose **Process dataset** to apply the current settings to
   all sample groups and open Review. Full reductions stay in memory by default.
   **Keep latest result on disk for reopening** writes a lossless result, and
   saving the workspace pins a copy that later runs can reopen.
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
→ normalization with optional dose scaling → optional normalized outlier
filtering → optional transmission denoising → attenuation. A crop change marks
the current result as requiring a new reduction; it does not change an already
calculated result or its coordinate system.

Local reduction keeps each repeat stack and its merged products in memory.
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
