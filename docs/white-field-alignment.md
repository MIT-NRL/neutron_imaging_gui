# White-field / scintillator alignment

In the tomography Prepare controls, enable **Align white field using detector defect spots**. Edit the JSON settings before preparing. The default seed is the AlCr detector defect at `[3341, 3535]`; choose a seed appropriate to your acquisition.

`points_yx` is a list of approximate defect locations `[Y, X]`, in **cropped, unbinned detector pixels**. These are seed locations, not shifts. Subtract the native crop origin from original detector coordinates. Update seeds whenever changing crop. Binning scales the seeds and search windows automatically.

`projection_index` selects a projection in the loaded (stride/limit applied) stack. `half` is the native search half-width, `smooth_sigma` controls smoothing, `subpixel` enables refined minimum positions, and `shift_mode` selects the shift implementation (`fourier` by default). Keep `method` as `defect_minimum`.

Preparation measures the white-field displacement against the selected projection after reference merging and optional raw filtering. It shifts only the white field before normalization and dose correction. The measured displacement appears in the alignment panel after preparation and is saved with checkpoint metadata. Changing alignment settings requires preparation again. Disabling the checkbox restores unaligned normalization. Settings survive saved sessions and scientific recipes.

## Radiography · Process → Align

With normalization available, select **Match local texture**, click one or more blemishes in the upper left white field and select **Preview step**. To skip picking, choose **Automatic grid** and enable **Align for each sample group**. A grid uses 49 patches and ignores stored picks. Clicking the white returns to local matching. **Darkest minimum** keeps the older estimator available.

The upper right shows measured sample locations. Green circles enter the fit and red circles are excluded. Hover to inspect the match and residual. Compare the two transmissions below. For a spot obscured by the specimen, remove the pick or choose a clearer feature. Increase search half-width if the displacement exceeds the window.

**Correct in-plane tilt** fits a rigid transformation without scale or shear. Use at least two widely spaced features, preferably three or more, or the grid. Positive rotation is clockwise with Y increasing down. The reported shift is measured at the image center. Rigid correction uses one cubic interpolation with replicated edges. Translation alone retains the Fourier shift. Inspect the outer rim because neither method recovers missing detector coverage. Saved diagnostics include the transform, cropped match coordinates, use flags and residuals.

See the [ChamberRadiographs validation](design/white-field-registration.md). The new controls apply to radiography. The tomography backend retains its projection-based alignment recipe.
