# General processing procedure

Use the same detector grid and preprocessing settings for sample/projection,
white-field, and dark-field data. Let $S$, $W$, and $D$ denote the
processed sample, white, and dark images. Optional stages can be disabled.

In the GUI, review **Loading & projection angles** under Dataset, use **Continue**
to reach Prepare, then press **Normalize & preprocess** below the parameters.
Choose **Local / Cluster** and set CPUs/memory and optional preparation GPUs there or through
**View → Resource budget…**. Continue only changes screens. New datasets start
with stripe removal **None**; enable it after inspecting the data.

Before binning, select **Detector crop…** beside the dose ROI controls in
Tomography Prepare or Radiography Process. Enable cropping, position the four boundary lines with the
sliders, and scrub every source projection to confirm that the specimen stays
inside. Coordinates are native detector pixels with exclusive upper bounds.
Choose the dose ROI next, outside the specimen and inside the retained crop.
Changing the crop clips/remaps an existing dose ROI; a fully excluded ROI must
be redrawn. See [detector crop](detector-crop.md).

## Preprocessing: radiography and tomography

1. **Crop all image roles** to the same retained detector area. Tomography then
   **bins every role** with the same binning factors; radiography retains native
   pixel resolution. Express filter windows, detector coordinates, and beam ROI
   coordinates consistently on the processing grid.
2. **Merge repeated exposures** with the adaptive MAD method. Its robust center
   and spread are $m=\operatorname{median}(I_i)$ and
   $\mathrm{MAD}=\operatorname{median}|I_i-m|$; adaptive rejection protects
   edges while excluding anomalous repeats. Merge projections only within the
   same CT angle; never average different angles together.
3. **Remove gamma events/outliers** using NIT `remove_outliers` on sample images
   or projections and on the merged white and dark references. Use the same
   selected window and threshold multiplier for every role. Automatic noise
   thresholds are estimated from each role's own data, so equal settings need
   not produce equal absolute thresholds.
   For scintillator movement, optionally **align the merged, filtered white** to
   a filtered projection using detector-defect seed points before normalization.
   Seeds use native, post-crop `[y,x]` coordinates; binning scales them once.
   Shift white only and retain dark on its detector grid, matching the AlCr
   script. Record the estimated displacement and settings in a separate aligned
   reference checkpoint. See [white-field alignment](white-field-alignment.md).
4. **Normalize to transmission**:

   $$
   T=\frac{S-D}{W-D}.
   $$

   Radiography can omit dark correction when no dark reference is supplied,
   giving $T=S/W$. Check $W-D$ only after binning, merging, and matched outlier filtering
   of all three roles. Nonfinite or nonpositive denominators produce **NaN**,
   rather than stopping the scan or producing large values from a denominator
   floor. Before dose/stripe processing, replace only nonfinite transmission
   pixels with the median of original finite neighbors in the same projection
   (5×5 window, clipped at detector edges). All finite transmission values stay
   unchanged. Unsupported missing neighborhoods still stop processing. Record
   the cleanup policy, replacement counts and per-frame coordinates in provenance.
   This required finite-value cleanup is separate from optional outlier filtering.
5. **Optionally correct beam dose** using an unobstructed beam ROI:

   For tomography, the factor is the median transmission within the ROI:

   $$
   b_j=\operatorname{median}_{(x,y)\in\mathrm{ROI}}T_j(x,y),
   \qquad T_j\leftarrow T_j/b_j.
   $$

   Select an ROI free of the specimen throughout the scan and require a finite,
   positive dose factor.

   Radiography uses the ratio of dark-subtracted ROI count statistics instead:

   $$c=\frac{\operatorname{median}_{R}(S-D)}{\operatorname{median}_{R}(W-D)},
   \qquad T=\frac{S-D}{c(W-D)}.$$

   Both statistics use the same valid pixels (finite sample and positive finite
   white-minus-dark). Mean can be selected through the reduction configuration;
   the GUI defaults to median. This matches the ROI count statistic to the white
   reference. Open-beam transmission should be near one; the median of a ratio
   need not equal the ratio of medians when illumination varies spatially.
   No pixels are forced to one. Radiography ROIs are stored in native detector
   coordinates and clipped to the selected crop; a completely excluded ROI fails
   validation before image loading. The actual retained ROI and pixel counts
   are saved with normalization diagnostics. With no dark fields, use $D=0$.
6. **Optionally filter normalized images** on the transmission grid. Inspect
   residuals and fine features when choosing the strength.

   Radiography can then **optionally denoise transmission before attenuation**.
   Merge stationary repeats first; keep spatial denoising of white/dark references
   off by default. CPU/GPU generic BM3D, non-local means, wavelet, total variation
   and bilateral methods are available under **Radiography → Process**.
   The original transmission and denoised result are both retained; attenuation
   uses the denoised result when enabled. BM3D stack batching is not joint
   multi-exposure denoising. See [radiography denoising](radiography-denoising.md).

Radiography can save original/denoised transmission and attenuation. The following
stages apply to CT.

## Tomography

7. **Remove sinogram stripes/rings in transmission**, before minus-log conversion
   and before detector-geometry resampling. For each detector row, a sinogram
   arranges the transmission values by projection angle and detector column.
   Tune stripe removal on representative rows before applying it to the stack.
   The established baseline is TomoPy `remove_all_stripe` (GUI **Vo · combined**),
   which combines several Vo methods. See [stripe-removal options](stripe-removal-options.md)
   for exposed alternatives and GPU candidates requiring adapters.
8. **Optionally denoise individual projections**, still in transmission.
9. **Apply geometry and convert to attenuation line integrals** for reconstruction:

   $$
   p=-\ln\!\left(\max(T,10^{-6})\right),
   \qquad p\approx\int\mu\,\mathrm{d}\ell.
   $$

   Apply detector roll correction once: either represent it in the LEAP geometry
   model or resample projections for a backend that needs corrected images.
   Do not combine both corrections. Retain the geometry, center, pixel size,
   angles, and clipping/invalid-value information with the result. Transmission
   above one is permitted and yields negative line integrals.
10. **Reconstruct** with the selected geometry and algorithm, then inspect slices
    for residual rings, edge preservation, and geometry errors.

Save reusable intermediate stages as losslessly compressed Zarr checkpoints with
settings and input provenance. A checkpoint should identify whether its values
are detector counts, transmission, or attenuation so restarting cannot normalize,
correct roll, or take the logarithm twice.

## Notebook basis for the ordering

The historical iPod, Shell, Motor, and UMass notebooks filter merged references
and projections before normalization using two sequential TomoPy calls:
`remove_outlier(image, dif=-1, size=7, axis=0)`, then
`-remove_outlier(-image, dif=-1, size=7, axis=0)`. This applies symmetric
bright/dark filtering to every role. With a negative difference threshold this
is broad, median-like filtering. The current selective NIT filter uses a positive
or automatically estimated threshold and is intentionally not numerically
equivalent; the notebook's negative threshold is not the current default.

The local notebooks below confirm the baseline **normalize → beam ROI correction
→ stripe removal → minus-log** order. Cell indices are zero-based JSON indices,
including Markdown cells; these links assume the user's `Python` directory stays
beside `GitHub`.

| Notebook | Normalization | Beam ROI | Transmission stripes | Minus-log |
| --- | --- | --- | --- | --- |
| iPod tomography | 32 | 41 | 48 | 54 |
| Shell tomography | 31 | 41 | 48 | 54 |
| Motor tomography | 30 | 39 | 46 | 53 |
| Tuning template | 19 | 22 | 26 | 26, after stripe removal |

UMassLowell tomography uses the
same initial order in cells 40, 49, 60, and 66, but also experiments with a second
stripe pass after minus-log in cell 72. These notebooks support transmission-domain
stripe removal as the established baseline; they do not contain a controlled
comparison proving that it gives the best quality for every dataset or method.
