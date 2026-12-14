# White-field / scintillator alignment

In the tomography Prepare controls, enable **Align white field using detector defect spots**. Edit the JSON settings before preparing. The default seed is the AlCr detector defect at `[3341, 3535]`; choose a seed appropriate to your acquisition.

`points_yx` is a list of approximate defect locations `[Y, X]`, in **cropped, unbinned detector pixels**. These are seed locations, not shifts. Subtract the native crop origin from original detector coordinates. Update seeds whenever changing crop. Binning scales the seeds and search windows automatically.

`projection_index` selects a projection in the loaded (stride/limit applied) stack. `half` is the native search half-width, `smooth_sigma` controls smoothing, `subpixel` enables refined minimum positions, and `shift_mode` selects the shift implementation (`fourier` by default). Keep `method` as `defect_minimum`.

Preparation measures the white-field displacement against the selected projection after reference merging and optional raw filtering. It shifts only the white field before normalization and dose correction. The measured displacement appears in the alignment panel after preparation and is saved with checkpoint metadata. Changing alignment settings requires preparation again. Disabling the checkbox restores unaligned normalization. Settings survive saved sessions and scientific recipes.
