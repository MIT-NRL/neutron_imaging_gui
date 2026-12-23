# Comparing boundary treatments for rigid-aligned RWLS

Run [rwls_boundaries.py](rwls_boundaries.py) in the tomopy environment against a
read-only attenuation checkpoint and its frozen recipe. The tests below use the
same local chamber attempt described in [the padding study](chunk-seams.md).
The canceled attempt has similar settings to the exported TIFF. Its exact
relationship to the TIFF is unknown.

## Test design

Four consecutive blocks each cover the thickness of 32 native slices. The reference
is one 40-iteration LEAP RWLS solve over all four blocks, using FBP initialization,
SQS, nonnegativity, and no TV. All methods use the same subsampled views and
rigid poses within each comparison. The error measures compare the central two
blocks with the same region in the reference to reduce effects from the outer
sample boundaries. The reference is a numerical control, not ground truth.

- **Join** measures the RMS change in reconstruction error across the middle
  boundary, divided by the reference RMS signal on those two slices.
- **RMS** measures relative RMS error over both central blocks.
- **Seconds** includes FBP and all four blocks, excluding sample loading and an
  FBP warmup. These are single timings on an RTX 3080. The script keeps small
  samples in RAM and does no checkpoint writes or disk streaming.
- All reported padding thicknesses are per side in native slice equivalents.
  The reduced detector widths and view counts preclude absolute predictions
  of native resolution errors or runtime. The reference span differs from
  the earlier two-block padding study.

## Methods

**Independent** uses the production geometry and FBP initializer, then calls
LEAP RWLS separately on each padded block. **FBP correction** projects the
nonnegative FBP of the larger sample once. For each block, subtract its own
FBP projection from that total to estimate the external contribution. Subtract
the external contribution from the measurements while keeping the original
LEAP weights computed from blurred attenuation.

**Exchange** runs eight groups of five iterations. Between groups, copy the
previous neighboring cores into the padding. Each new RWLS call rescales the
initial estimate and restarts conjugate gradients. This tests a practical
restart scheme, not a solver preserving conjugate state. **Both** combines
this exchange with fixed FBP correction. **Refresh** instead uses two runs of
20 iterations, exchanging and updating the exterior estimate once.

**Split** keeps the optimizer, weights, SQS preconditioner, nonnegative update
and step lengths global to the sample. It splits the volume into four disjoint
parts, sums their forward projections before computing the residual, then
backprojects the shared residual to each part. **Cropped** also restricts
each part to its supporting detector rows using the backend geometry.
**Cap** asks LEAP to limit internal GPU jobs with set_maxSlicesForChunking.
The cap alone does not demonstrate that LEAP actually split a small job.
The explicit split forces the decomposition regardless of GPU capacity.

## Reproduction commands

Replace RUN and RECIPE with the variant run directory and frozen attempt recipe.
The script accepts post-binning core and pad counts.

```text
python docs/validation/rwls_boundaries.py RUN RECIPE --row 1152 --bin 4 --stride 16 --core 8 --pad 2 --modes plain correct exchange both wide split half half_correct
python docs/validation/rwls_boundaries.py RUN RECIPE --row 1152 --bin 8 --stride 8 --core 4 --pad 1 --modes plain correct exchange both wide split
python docs/validation/rwls_boundaries.py RUN RECIPE --row 1408 --bin 8 --stride 4 --core 4 --pad 1
```

### Row 1152, 4× bin, 49 views

| Method and padding | Join (%) | RMS (%) | Seconds |
|---|---:|---:|---:|
| Single solve | 0 | 0 | 8.74 |
| Independent, 8 | 18.91 | 8.105 | 13.27 |
| FBP correction, 8 | 10.17 | 4.858 | 16.40 |
| Exchange, 8 | 28.6 | 21.69 | 16.76 |
| Both, 8 | 12.64 | 9.724 | 16.56 |
| Independent, 32 | 0.5206 | 0.4031 | 28.09 |
| Split | 0.0006247 | 0.0003246 | 10.30 |
| Independent, 16 | 5.357 | 2.342 | 17.63 |
| FBP correction, 16 | 4.24 | 2.332 | 18.43 |

### Row 1152, 8× bin, 98 views

| Method and padding | Join (%) | RMS (%) | Seconds |
|---|---:|---:|---:|
| Single solve | 0 | 0 | 1.47 |
| Independent, 8 | 12.79 | 6.999 | 2.73 |
| FBP correction, 8 | 3.14 | 1.97 | 2.90 |
| Exchange, 8 | 17.52 | 21.92 | 3.49 |
| Both, 8 | 3.524 | 4.122 | 3.52 |
| Independent, 32 | 0.3775 | 0.3446 | 5.02 |
| Split | 0.0005184 | 0.0003065 | 2.55 |

### Row 1408, 8× bin, 196 views

| Method and padding | Join (%) | RMS (%) | Seconds |
|---|---:|---:|---:|
| Single solve | 0 | 0 | 2.15 |
| Independent, 8 | 10.78 | 6.252 | 4.28 |
| FBP correction, 8 | 1.242 | 1.356 | 4.50 |
| Exchange, 8 | 14.15 | 20.26 | 5.10 |
| Both, 8 | 1.434 | 2.329 | 5.56 |
| Independent, 32 | 0.2065 | 0.2814 | 8.01 |
| Split | 0.0003355 | 0.0002086 | 4.25 |
| Independent, 16 | 2.51 | 1.568 | 5.97 |
| FBP correction, 16 | 0.5676 | 1.16 | 6.29 |
| Refresh, 8 | 0.5814 | 1.137 | 5.17 |
| Cropped | 0.005263 | 0.006315 | 4.13 |
| Cap | 0 | 0 | 2.33 |

### Row 1152, original padding thickness, 4× bin, 49 views

```text
python docs/validation/rwls_boundaries.py RUN RECIPE --row 1152 --bin 4 --stride 16 --core 8 --pad 1 --modes cropped plain correct
```

| Method and padding | Join (%) | RMS (%) | Seconds |
|---|---:|---:|---:|
| Single solve | 0 | 0 | 8.68 |
| Cropped | 0.0371 | 0.0317 | 11.41 |
| Independent, 4 | 32.34 | 13.83 | 11.97 |
| FBP correction, 4 | 15.25 | 7.64 | 12.27 |

## Implications for the GUI

Prefer a shared RWLS solve with bounded GPU projection jobs. The forced split
agreed with single-slab RWLS to within 0.001% join error on all three tests.
Limiting detector support also worked with slightly larger discrepancies.
Exchanging padding alone made errors worse in all three tests. FBP correction
helped, but even 16 equivalent slices left 4.24% join error in the finer test.

The prototype keeps all optimizer arrays in host memory. At native size,
six float32 arrays of 2297 × 2166 × 2166 alone would take about 241 GiB.
A practical intermediate design would group several cores into a shared
optimization with padding only at the two outer ends. Four 32-slice cores
with 32 slices per outer side would solve 192 slices instead of 384.
That is an arithmetic estimate. Verify the host working set, GPU allocation,
restart behavior and errors between groups at native resolution before use.
A truly global solve on this workstation would require an out-of-core optimizer
or a larger-memory host. Neither was benchmarked here.
