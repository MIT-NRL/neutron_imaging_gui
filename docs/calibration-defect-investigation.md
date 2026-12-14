# iPod calibration investigation, 2026-11-11

The five invalid white-minus-dark values at 3×3 software binning are associated
with abnormal pixels already present in the native TIFF reference exposures.
The investigation reads the original, unmodified white and dark files. The
temporary transmission-interpolation implementation has been removed.

## Evidence from the raw files

All 15 white and 15 dark exposures were checked. Coordinates below are zero-based
`(row, column)` within the stored TIFF, before software binning, not full-sensor
coordinates. Each row identifies the highest-median dark pixel in one affected
3×3 block; other pixels in the same block can also be abnormal.

| Binned coordinate | Native coordinate | White temporal median | Dark temporal median | Observation |
| --- | --- | ---: | ---: | --- |
| (39, 234) | (118, 704) | 65,520 | 65,520 | Pinned at 65,520 in all 30 reference exposures; nearby pixels also have elevated dark signals. |
| (90, 139) | (270, 419) | 44,736 | 62,912 | Strong variable dark signal; reaches 65,520 in several exposures. |
| (97, 1251) | (293, 3755) | 8,512 | 65,520 | Reads 65,520 in 14/15 dark frames and 3/15 white frames. |
| (121, 48) | (364, 144) | 43,840 | 46,272 | Strong variable dark signal; neighboring dark temporal medians are about 1,280. |
| (162, 9) | (488, 27) | 2,944 | 17,792 | Dark readings range 12,288–25,152; neighboring dark temporal medians are about 1,408. |

These measurements are consistent with hot/stuck or unstable detector pixels.
The TIFFs alone do not establish their physical mechanism or the detector's
nominal clipping threshold. A pixel stuck at the same value in white and dark
does not by itself create a negative binned denominator; unequal abnormal
signals and weighting elsewhere in the block also matter.

The reference metadata agree on 240-second acquisition time, gain 340, offset 40,
native ROI, and hardware binning 1×1. Recorded temperature is −14.8 °C in the
white frames and −15.4 °C in the dark frames. Three sampled projection headers
match exposure/gain/offset/ROI and record −15.4 or −16.1 °C. A temperature effect
is possible but is not established as the cause by these data.

## Effect of merging and binning

The current scientific loader averages each native 3×3 block before temporal
reference merging. A hot native pixel therefore contaminates the block's average.
MAD merging can reject isolated temporal excursions, but a consistently abnormal
pixel can be near its own temporal median and survive rejection.

Independent full-image comparisons on the same binned references found:

| Reference combination | Nonpositive white-minus-dark pixels |
| --- | ---: |
| Mean | 43 |
| Median | 5 |
| MAD adaptive | 5 |

The locations differ between methods. The reference signal problem therefore
does not require the MAD adaptive implementation to occur. Switching merging
methods alone does not provide general detector-quality control.

## Corrected processing and historical repair

The temporary calibration-defect mask and transmission-interpolation policy were
removed. The processing correction is to bin and merge every image role, then
apply the same NIT outlier-filter settings to samples/projections and merged
white and dark references before checking white-minus-dark. Automatic thresholds
use each role's own noise estimate.

The subsequent native-resolution stripe test found 29 nonpositive denominators
inside the user's exact iPod detector crop, including weak-beam and zero-valued
reference positions. On November 11, 2026 the user authorized NaN or TomoPy-style
denominator-floor handling. Current processing uses NaN for invalid denominators,
then repairs only nonfinite transmission pixels from original finite neighbors
in a 5×5 window before dose/stripe processing. Unsupported neighborhoods fail;
finite transmission is unchanged. The normalized checkpoint records the policy,
counts and per-frame repair coordinates. This supersedes the blanket stop on any
invalid reference pixel, without restoring the earlier calibration-mask UI.

The raw-file evidence above remains valid. The counts in the merging comparison
precede the matched reference-filtering correction; they are not counts of
invalid denominators remaining after the corrected pipeline. A positive
denominator alone also does not establish detector health.

Diagnostic scripts, detailed per-frame patches, and logs are optional and live
in ignored `artifacts/bad-pixels/`; the bounded preparation validation is in
ignored `runs/ipod-3x3-calibration-check/`. Raw scratch files were read only.
