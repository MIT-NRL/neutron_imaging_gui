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

   Choose a processing mode in the selector under the tabs.

   - **Configure all steps** lets you visit the tabs, set the recipe and return
     to Overview. **Process dataset** runs the full recipe for all groups.
     Crop loads the detector automatically. Use **Preview step** when you need
     an image to choose other settings, such as an alignment spot.
   - **Step by step** opens a preview for the selected group whenever you
     enter a tab or switch groups. Choose **Start at Crop** to begin.
     **Process and continue** applies the current step and its prerequisites
     to all groups. The last operation uses **Process and review**.

   Return to Process after either workflow and choose a tab and group to
   inspect the input and output. Matching results are reused during the session.
   Changing an upstream setting or source file causes dependent steps to be
   recalculated when requested. **Previous and current output** compares two
   previews of the selected step. **Use previous settings** restores that step.

   **Crop** displays the full detector and the retained area side by side.
   Drag the rectangle or enter native pixel bounds. End coordinates are
   excluded. Use **Apply rectangle** to refresh the preview or **Full detector**
   to reset it. Continuing from Crop also applies the rectangle. Crop, Merge
   and Raw outliers can preview white and dark fields as well as samples.

   **Align** shows the unshifted white field and selected sample above the
   default and corrected transmissions. Click a shared dark defect on the
   white field. The corrected transmission updates automatically on the same
   scale as the default. Set the search half-width to include the same defect
   in both images while excluding nearby features. The detector coordinates
   are shared across groups. The shift is measured independently per sample
   and recorded in the normalization diagnostics. Recheck the selected spots
   after changing the crop. The exported white field stays unshifted.

   **Dose** opens pre-dose transmission in the main window. Drag a rectangle
   on the left in an open-beam area. Moving or resizing it updates the
   correction. **Draw open-beam ROI** starts a new rectangle. Scrub the group
   slider to check for specimen edges. The preview median and 5th to 95th
   percentile range describe the displayed pixels. The scale below the images
   uses native detector data. The corrected image appears on the right.

   Editing the rectangle recalculates the trend for all groups in slider
   order. The plot shows median transmission in each full-resolution ROI
   before and after dose correction. Click a group on the plot to inspect
   it. Drag the divider to resize the plot. The median can differ slightly
   from the dose scale, which uses separate sample and reference statistics.

   Select recorded reactor power channels such as **ReactorPower** or
   **ReactorPowerThm** to overlay them on the right axis. Each point averages
   the available sample TIFF readings in that group. Missing groups leave
   gaps. Values retain their recorded units where supplied.

   The first rectangle is shared. To handle a group with a different background,
   select **This group only** and move its rectangle. Uncheck it to revert that
   group or choose **Use shared ROI for all** to remove all overrides. Settings
   files preserve overrides by sample group name. Verify them after regrouping.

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
   The image menu lists the displayed panes first, followed by the remaining
   groups and products. **Merged counts** includes any enabled raw filtering
   and precedes normalization. Drag an ROI to plot mean or summed X/Y profiles.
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

The GUI works through one sample group at a time. Mean merging streams
exposures. Large directly mappable monochrome TIFFs use row blocks for
median and MAD, preserving native resolution and global adaptive noise
calibration. Smaller or compressed inputs can require a stack for one group.
The memory check reads TIFF headers before decoding. Session results use
temporary files, so allow space for processed planes. Each 4552 × 4552
float32 plane uses about 79 MiB. Closing the session releases temporary data.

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

Larger numbered variants use lossless checkpoints. Larger full reductions use temporary
session storage by default. Reopen the settings and choose **Process dataset** to
repeat them. To preserve exact pixels for any input size, enable **Keep latest
result on disk for reopening** before processing and save the workspace.
