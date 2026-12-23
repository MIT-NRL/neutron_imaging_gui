# Testing LEAP chunk boundaries

## Finding a seam in an exported volume

Run `python docs/validation/tiff_seams.py VOLUME.ome.tif --core 32` in tomopy.
This assumes one grayscale page per slice in order, starting at a chunk boundary.
It decodes one central TIFF strip per page. At each predicted join it divides the
mean absolute voxel change by the median of the six changes on either side.
A ratio near one means a typical change. Compare with shifts away from the joins
to check for genuine sample structure. The 1.2 count is descriptive only.

On the 2,300-page chamber export the central 35 rows gave these results.

| Offset from join (slices) | Median ratio | Above 1.2 out of 71 |
|---:|---:|---:|
| 0 | 1.542 | 66 |
| −8 | 0.992 | 0 |
| +8 | 0.991 | 0 |
| +16 | 1.002 | 1 |

## Comparing with a single reconstruction

The installed tomopy environment used LEAP 1.26 on an RTX 3080. The local
rigid-alignment attempt used FBP initialization, 40 RWLS iterations, SQS,
no TV, 32 core slices and four padding slices per side. The attempt was
canceled and its prepared stack has 2,297 rows. Its link to the exact export
is unverified. The following tests use that attempt's read-only attenuation
checkpoint and frozen recipe at prepared row 1152.

```text
python docs/validation/chunk_seams.py --run-dir RUN --recipe RECIPE --row 1152 --bin 4 --stride 16 --methods RWLS --iterations 40 --core 8 --pads 1 2 4 6 8 12
python docs/validation/chunk_seams.py --run-dir RUN --recipe RECIPE --row 1152 --bin 8 --stride 4 --methods RWLS --iterations 40 --core 4 --pads 1 2 3 4 6 8
```

Each test compares two adjacent chunks with one reconstruction of the entire
sample window using the same projections and solver. Subtract the reference
first, then measure the RMS axial difference across the join as a percentage
of the reference signal RMS in the two adjacent slices. The script also reports
the largest nearby difference (`peak`) and relative RMS error over both cores
(`rms`). These are different from the TIFF ratios. Binning and view subsampling
change the inverse problem. Native equivalents specify physical thickness only.

| Native slices per side | 4× bin, 49 views | 8× bin, 196 views |
|---:|---:|---:|
| 4 | 32.49% | — |
| 8 | 19.02% | 11.66% |
| 16 | 5.45% | 3.28% |
| 24 | 1.65% | 1.01% |
| 32 | 0.87% | 0.60% |
| 48 | 0.59% | 0.40% |
| 64 | — | 0.32% |

Try 32 per side on a short native region if memory allows. Check both the join
and a shifted control in a uniform region. A 1% error here is a comparison point,
not a visibility threshold. With 32 core slices, going from 4 to 32 per side
raises the interior solve depth from 40 to 96. Check the GUI memory estimate.
A single slab spanning the region of interest avoids internal joins there.

## Why the method matters

The backend discards the padding and writes the core directly. In rigid geometry
a ray can traverse multiple heights. At the fitted maximum pitch of 0.75°, the
height change across 2,166 pixels can be about 28 pixels. This gives a scale,
not a padding formula. Extra detector rows alone cannot supply the missing
object outside a slab. LEAP RWLS also rescales FBP and computes conjugate
directions and step lengths using slab-wide inner products, even with TV off.

The script linearly blends two estimates of the same slice over twice the
smaller of half the padding and half the core, rounded down. At 32 equivalent
padding slices the join error changed from 0.87% to 0.78% at 4× and from
0.60% to 0.65% at 8×. Blending is unreliable as a substitute for support.

Run the script without arguments for a noisy parallel phantom or add
`--roll 4` for tilted geometry. At zero roll, 20 iterations and four slices
per side, the join errors were 0.31% for SIRT, 0.30% for MLTR, 0.25% for RWLS,
4.25% for RWLS with TV, 1.02% for MLTR with TV and 0.91% for ASDPOCS with TV.
TV used beta 100 and delta 0.01. Blending reduced the RWLS with TV error to
0.69%. The phantom has no per-view rigid alignment. Its padding requirements
do not transfer directly to a motion-corrected scan.
