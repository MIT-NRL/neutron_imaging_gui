# Radiography workflow

1. **Dataset.** Add one or more sample exposures. Add white fields to produce
   normalized transmission. Dark fields are optional.
   **Include subfolders** applies to opening a dataset and adding a folder.
   Leave it off to skip nested scans and previously exported images.
   **Refresh directory** scans the imported folders for additional TIFFs.
   Existing file assignments and settings are kept. New files invalidate
   the completed result, so process again before Review. If no files were
   added, the current result stays available. Folder pickers remember the
   last import location for this project.
2. **Process.** Start in **Overview**. Check the exposure and group counts.
   **Import settings…** and **Export settings…** transfer the processing recipe and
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
   - **Step by step** opens the selected input on each tab. **Preview step**
     tests the current group or reference. **Process all** runs through this
     step for all groups and stays on the tab. Inspect results with Previous,
     Next or the slider. Choose **Continue** when ready. Disabled steps offer
     **Skip**. After the last step, Continue opens Review.

   Crop and the left side of Merge show the first exposure. Downstream
   inputs use merged data. Process previews retain every pixel by default.
   Hover over a replaced pixel for the original value, corrected value and change.
   For faster display, enable **View → Downsample radiography previews** and
   run **Preview step** again. The GUI remembers this preference. New previews
   sample up to 1,000 pixels per side. A sampled image can miss isolated
   outliers, so click a marked block to inspect all replacements within it.
   Review, exports and processing retain full resolution.

   Return to Process after either workflow and choose a tab and group to
   inspect the input and output. Matching results are reused during the session.
   Changing an upstream setting or source file causes dependent steps to be
   recalculated when requested. **Previous and current output** compares two
   previews of the selected step. **Use previous settings** restores that step.

   **Crop** is optional and starts off. Leave **Enable crop** unchecked to
   use the full detector for all samples and references. Check it to see
   the full detector and retained area side by side. Unchecking it keeps
   the rectangle in the workspace so you can switch back.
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
   on the left in an open-beam area. Moving or resizing it updates the readout
   without running correction. Choose **Preview step** to test one group. **Draw open-beam ROI** starts a new rectangle. Scrub the group
   slider to check for specimen edges. The preview median and 5th to 95th
   percentile range describe the displayed pixels. The scale below the images
   uses native detector data. The corrected image appears on the right.

   **Process all** calculates the trend for all groups in slider order. The plot shows median transmission in each full-resolution ROI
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
3. **Review.** Use the colormap and intensity controls above the image.
   In both Process and Review, drag the sliders or type a value beside
   **Min**, **Max** or **Gamma** and press Enter. The initial range is the
   1st to 99th percentile. Turn on **Fixed values** to enter image values
   directly, including negative limits. Gamma accepts 0.1 to 5. **Reset**
   restores percentile limits and gamma 1 and fits the view. Compatible
   products share the same intensity scale. Display controls affect appearance.
   Comparison is off after a new reduction completes.
   Enable it to choose a sample group and product independently on each side.
   Each image has a compact selector row; the sample selector appears when more
   than one group is available. Full names are available on hover. Use
   original/denoised transmission and their difference to check smoothing.
   Double-click an image to fit it. **Ruler** adds a ruler.

   In the right column, **Measure** shows one plot at a time. Drag or resize
   the cyan signal and amber reference boxes on either image. **Full image**
   expands the signal to the entire detector area retained after cropping.
   Select a horizontal or vertical profile to average or sum pixels, or select
   a histogram for the distribution of signal values. Detector coordinates
   include the crop offset. **Sample-specific boxes** keeps separate regions for
   the selected sample. Turn off **Measure regions** to hide both boxes.

   The table compares the signal and reference means using finite pixels.
   Contrast is the mean difference divided by the reference mean, in percent.
   Contrast / noise divides the absolute difference by the root mean square
   of the two sample standard deviations. A dash marks an undefined result.
   Plot contrast / noise across samples and select a point to see that sample.

   In the same column, **Export** starts in the folder of the first sample TIFF
   used in the reduction, even if the workspace is saved elsewhere.

   - In Compare mode, choose the left or right image. The current cyan box
     defines the profile ROI. With regions off the profile spans the full
     image. **Image area** selects the full
     image, just that ROI, or a custom crop. The separate outline and profile
     option adds the measurement to a figure. **Save TIFF or profile CSV…**
     preserves numeric image data or writes the profile with coordinates.
   - Choose **Save styled figure…** or **Save figures for all samples…** for PNG,
     PDF or SVG. A batch uses the selected product, color map, intensity
     limits and image area for every available sample. The default title
     follows each sample. A custom title repeats across the batch. Each
     profile comes from that sample's own pixels. Successful figure exports
     carry their style forward. Save the workspace to keep it between sessions.
   - **Export processed TIFFs…** selects scientific products and metadata.
     **Create neutron_imaging_export folder** is off by default. Product
     subfolders are independent and on by default. Clear both to save directly
     in the chosen directory. All TIFFs preserve the values before display
     contrast and gamma.
   - **Save measurements or plot…** saves the active measurement as a CSV
     or its graph as a PNG. In Compare mode this includes both profile traces.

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

**Save workspace** writes a JSON project, for example `experiment.json`.
Existing `.nig.json` projects also open. The first named save or autosave
after a full reduction writes a lossless checkpoint in `experiment.results/`.
Keep that folder with the project when moving it. Further saves reuse the
checkpoint until you process another result. Checkpoints can use substantial
disk space. The optional **Also save a separate latest result** setting
stores an extra copy under the selected reductions folder. Named projects
using that option reference an immutable copy in `reductions/saved/`.

Review reopens completed checkpoints without repeating the
reduction. Editing steps, incomplete workflows and refreshing directories
still need the original TIFFs. Temporary previews stay in the running
session. Older projects with a recipe alone may verify and reprocess small
inputs or require **Process dataset**. Save the project again after processing
to retain a checkpoint. Numbered variants keep their own replay or checkpoint.
