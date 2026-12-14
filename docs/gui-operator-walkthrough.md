# GUI operator walkthrough

November 20, 2026. A lower-cost audit agent walked the default Qt workspace with disposable TIFFs. The scan had 12 unsigned 16-bit projections, each 16 × 24 pixels, with angle tags from 0° to 165° in 15° steps. One projection contained a bright outlier. The white field was 100 counts and the dark field was 5 counts. This fixture exercises navigation, state, file output and units. Scientific accuracy on larger phantoms and acquired data is covered by the [tomography validation](tomography-validation.md).

## Findings and missing pieces

| Status | How to reproduce | Operator impact and current behavior |
| --- | --- | --- |
| **Fixed and retested** | In Prepare → Dose, open **Draw open-beam ROI**, draw a rectangle, then check a projection or select another tab. | Previously the editor replaced the entire Prepare page and hid the tabs. It opens inside the Dose tab with the preparation tabs visible. Drawing an 8 × 8 ROI at x=2, y=2, switching to Stripes and returning preserved the rectangle. Checking from the editor returns to the selected dose comparison. |
| **Fixed and retested** | Enable dose correction and check a selected projection. | The previous check read the ROI across every selected view to draw the trajectory. The Dose tab defaults to one sinogram across all selected projections. **Single projection** checks one view, and **Measure dose for every projection** adds the full trajectory to that view. A cold check can still require reference merges and automatic filter calibration. |
| **Open · hidden-tab navigation** | Select an optional tab whose method is off, then enable **Optional steps → Hide skipped tabs**. | The active tab disappears and selection moves to Summary. Clearing **Hide skipped tabs** restores the tabs but leaves Summary selected. The menu in the right inspector stays open for multiple selections. References, Normalize and Summary remain available. |
| **Open · trial compatibility feedback** | Set a nonzero modeled roll, choose a TomoPy trial and start it. | The trial action accepts the click before explaining that this backend needs **Resample projections**. Showing the compatibility message beside the backend choice would let the operator correct the configuration before launch. A zero-roll gridrec trial completed and saved three slices. |
| **Coverage boundary · volume execution** | After a successful CPU trial, open Run and switch between Local and Cluster. | Full volume execution in this workspace requires LEAP. With local LEAP unavailable, the CPU trial still worked, but the local volume action was unavailable. Cluster exposed Python, partition and resource fields with one GPU requested. There was no visible way to inspect the generated job script from that form before submission. |
| **Fixed · References memory estimate** | Inspect the durable References action on a large native detector with a small RAM budget. | The prior shared memory guard could reject a merge that fit in tiles. Preparation now checks the working buffers of each stage before allocating them. The tiny fixture completed. The native iPod memory measurements in the [workflow guide](real-workflows.md) are for a sample check. |

## Paths exercised

| Workflow | Outcome |
| --- | --- |
| Radiography Dataset, Process and Review | Assigned sample, white and dark roles. Merged and filtered in detector counts with normalization off. Normalization succeeded both with the dark field and after removing it. |
| Radiography Export | Exported a displayed array to TIFF. Batch export wrote white, dark, combined, transmission and attenuation TIFFs plus metadata JSON. |
| Tomography Dataset and Prepare | Checked one projection, processed through normalization and found its completed checkpoint. Local Prepare produced a 12 × 16 × 24 dataset. The stripe slider covered detector rows 0–15. |
| Prepare comparisons and resume | Additional GUI and backend integration tests checked all Prepare tabs, A/B stripe adoption, signed differences and dose plots. A local processing action stopped after its requested checkpoint. Final preparation reused saved stages and reproduced the single-pass result. |
| Geometry and Trials | Edited the center and detector roll. A TomoPy gridrec trial reconstructed and saved top, middle and bottom slices. The phantom validation separately tests numerical recovery of center and roll. |
| Run and Results | Opened both pages, inspected local availability and cluster settings. No scheduler job was submitted or full volume produced during this walkthrough. |
| Project reopening | Saved the workspace JSON, reopened it and confirmed the prepared dataset shape. |
| Classic GUI | Opened the classic window and inspected its Radiography and Tomography entry points and five tomography pages. The end-to-end walkthrough used the default workspace. |

## Preparation checkpoint handoffs

An independent integration test used six real 8 × 12 TIFF projections with a detector stripe and a bright raw-count outlier. A second TIFF fixture contained a shifted detector blemish to check the aligned white-field handoff.

| Processing step | Input and output verified |
| --- | --- |
| References and raw outliers | The white and dark merges retained their roles. Matched raw filtering wrote corrected detector counts to `raw_filtered` when explicitly requested. White alignment consumed those counts and the filtered references, shifted the white field, and carried the dark field through unchanged. |
| Normalize and Dose | Flat correction consumed saved raw counts and reference fields to write `flat_corrected`, the transmission before dose correction. Changing only the dose ROI reused `flat_corrected` in the new recipe branch. The new `normalized` checkpoint divided each projection by the median transmission inside the new ROI. |
| Transmission outliers, stripes, and denoise | The saved transmission-outlier output was the parent of the stripe output. The final stage read the saved stripe result and ran only the requested denoiser. Staged and fused preparation produced identical final transmission arrays in this fixture. |
| Cluster and reopen | A Slurm dry run generated a script pointing to an immutable recipe snapshot. Running the script’s worker arguments locally reused the staged checkpoints and produced a dataset that reopened, including after intermediate cleanup. No Slurm job was submitted. |

Durable resume verifies the source files by SHA-256 and verifies checkpoint arrays before reusing them. The staged handoff test blocked original-TIFF pixel decoding and repeated numerical processing after the corresponding checkpoints committed. The TIFF byte scan remains part of source verification and can take time on a large acquisition.

The application ran offscreen using the cluster's tomopy environment. Tests used temporary directories. Disk-only Zarr tests used a short polling interval for the Python event loop because the sandbox restricts socket notifications. Across 280 GUI-project and stripe tests, 275 passed. Five TomoPy tests failed during multiprocessing-manager socket creation with a sandbox permission error.
