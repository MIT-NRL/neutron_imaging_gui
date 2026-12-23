# RWLS weights from the MITR 2026 chamber scans

The repeated white and dark fields support an approximate linear signal-dependent variance model. At the usual 3×3 binning, a scalar correction to LEAP's transmission weights would have only a small effect over most sampled rays in these scans. Accounting for the large variation of incident intensity across the detector could have a larger effect.

## Measurements

Read-only analysis on December 22, 2026 used data under `I:/Data/MITR/2026`.

| Sequence | Directory | Frames |
|---|---|---:|
| `Chamber_top_tomo_87a0214a` | `TomoTop` | 781 |
| `Chamber_middle_tomo_9ebcf1f6` | `MiddleTomo` | 487 |
| `WhiteField_c66fdcc1` | `TomoTop` | 15 |
| `DarkField_c5dfe8b7` | `MiddleTomo` | 15 |
| `WhiteField_642188f7` | `TomoTop` | 2 |

The first frame of each sequence records 180 s exposure, camera gain 300, offset 40 and detector temperature −16.1 °C. TIFFs are 4600×4600 uint16. The existing `TomoTop/fissionchamberrecon.json` selects the two early whites, no darks, 3×3 binning and MAD-adaptive merging. A local frozen reconstruction variant lists all 17 whites and no darks. The reference settings of existing checkpoints and workspace selections can differ. The calibration below assumes that both scans use the shared 15-white and 15-dark sequences, with the references averaged. The early pair was also measured as a consistency check.

The script samples a regular grid of 192×192 non-overlapping blocks, spaced 24 raw pixels apart over the detector. Variance is measured over repeated acquisitions at each pixel or block. The lowest/highest 1% of net flat intensities and averaged saturated blocks are excluded. Median flat ratios remove global illumination variation before estimating white-field variance. A 0.5% trim of each tail of the variance distribution reduces the influence of unusual pixels. The effective gain is the trimmed mean of the per-pixel variance excess divided by the net white intensity.

| Statistic | Native pixel | 3×3 pixel average |
|---|---:|---:|
| Median dark level (ADU) | 1,741 | 1,711 |
| Dark variance (ADU²) | 41,947 | 4,959 |
| Median net flat `F` (ADU) | 23,204 | 23,266 |
| Effective shot-noise slope `g` (ADU) | 150.85 | 19.87 |
| `a = dark variance / (gF)` | 0.01198 | 0.01073 |

The native-pixel slope is about 150–151 ADU in the first nine flat intensity deciles and 165 ADU in the highest decile. For 3×3 averages it is 18.8–23.0 ADU. The results are consistent with a variance that increases approximately linearly with detected signal. The 3×3 slope exceeds the independent-pixel prediction of 150.85/9 = 16.76 ADU, so spatial correlation or residual outliers may affect binning. This is an effective empirical slope in camera ADU, which incorporates detector response and counting statistics.

For 3×3 data, the 10th and 90th percentiles of net white intensity were 8,443 and 28,772 ADU. Flat frame scales span about 0.9989–1.0002, while the two early whites had scales 0.9980 and 0.9984 relative to the late whites. The early pair variance (trimmed mean 374,213 ADU²) is comparable with the variance of the late whites. These common-scale measurements do not establish spatial alignment or exclude local drift.

Three projections per scan (first, middle and last by filename) give the following transmission ranges, calculated against the 15-white and 15-dark means before dose normalization, filtering or ring removal.

| Scan | Range of 1st percentiles | Range of medians | Range of 99th percentiles |
|---|---:|---:|---:|
| TomoTop | 0.232–0.234 | 0.816–0.824 | 1.073–1.091 |
| MiddleTomo | 0.419–0.447 | 0.855–0.908 | 1.099–1.160 |

## Variance model

Let `P` be one raw projection, `W` the mean white and `D` the mean dark for the corresponding detector position. Define `F = W − D`, transmission `T = (P − D)/F` and attenuation `p = −log(T)`. Assume projection variance `Var(P) ≈ gFT + v_D`, with `v_D` the variance of one dark frame. For `n_W` white and `n_D` dark frames and independent projection/reference acquisitions, first-order propagation through `p` gives

$$V(p; F,T) \approx \frac{gFT+v_D}{F^2 T^2} + \frac{gF+v_D}{n_W F^2} + \frac{(1-T)^2v_D}{n_D F^2 T^2}.$$

The final term accounts for using the same dark reference in both the numerator and denominator of transmission. Shared references induce covariance between rays beyond these diagonal variances.

When a detector map of the net white is available, the relative RWLS weight is `V(p; F₀, 1) / V(p; F, T)`, with a common reference intensity `F₀` such as the median net flat. This common scaling gives unit weight to the median open-beam pixel and preserves differences in statistical precision across the detector.

If only attenuation is available, the median-flat scalar approximation has a convenient form,

$$a=\frac{v_D}{gF_0},\qquad c=\frac{1+a}{n_W},\qquad d=\frac{a}{n_D},\qquad w(T)=\frac{T^2(1+a+c)}{T+a+cT^2+d(1-T)^2}.$$

For these scans at 3×3 averages and 15+15 references, use `a = 0.01073`, `c = 0.06738`, `d = 0.000715` as initial estimates. At native sampling the corresponding values are `0.01198`, `0.06747` and `0.000799`. If using two white frames, the `c` term would be about 0.505 instead. The dark-corrected model requires valid dark correction and an appropriate signal estimate from the actual preprocessing.

| Transmission | Scalar inverse-variance weight | Transmission weight |
|---:|---:|---:|
| 0.01 | 0.0050 | 0.01 |
| 0.03 | 0.0234 | 0.03 |
| 0.10 | 0.0963 | 0.10 |
| 0.30 | 0.3060 | 0.30 |
| 0.50 | 0.5107 | 0.50 |
| 1.00 | 1.0000 | 1.00 |

The read-noise term increasingly downweights rays below about 3% transmission. Such rays are in the extreme lower tail of the measured projections. The detector's spatial variation in incident intensity is more pronounced and therefore warrants separate evaluation if a compatible net flat map is available.

## LEAP and preparation considerations

The installed `leapctype.py` implements `RWLS(..., W=None, ...)` by copying the attenuation data, applying `BlurFilter2D(W, 3.0)` and exponentiating its negative. LEAP accepts a C-contiguous float32 weight array of the same shape as the attenuation data, as the diagonal `W` in `0.5 (Af−p)ᵀW(Af−p) + R(f)`. For fair comparison, estimate the transmission entering the custom formula from comparably smoothed attenuation data. A common normalization of weights matters with TV because it changes the balance between the data residual and the regularizer.

The model assumes frame means and approximate independence prior to preprocessing. MAD-adaptive merging, raw outlier replacement, dose normalization, white alignment, striping correction and denoising modify the noise statistics or correlate observations. Their effective reference sample count and variance have not been measured here. The late whites and darks were acquired on different days from each other and the top scan, and calibration of residual spatial drift and projection noise at intermediate transmissions remains open. The measurements support an initial weighting experiment with shared references. Reconstruction quality and regularization strength still require validation using matched reconstructions.

## Reproduction

From the repository in the `tomopy` environment, run

```powershell
python docs/validation/reference_noise.py --root I:/Data/MITR/2026 --binning 3
python docs/validation/reference_noise.py --root I:/Data/MITR/2026 --binning 1
```

The script prints temporal statistics, flat intensity deciles, scalar weights and sampled projection transmission quantiles. It reads the TIFFs using a read-only memory map and writes no data files.

## GUI calibration and reconstruction check

The opt-in GUI uses up to 128 × 128 sampled bins from the selected crop,
including asymmetric binning. With the 15 late whites and 15 darks at 3×3,
the estimated ratio was 0.01051. The small difference from 0.01073 above
comes from the sampling grid. The coefficient is frozen into the recipe.
It is not automatically applied to the existing chamber reconstruction.

A read-only check used 196 views (every fourth top projection), rows
2268–2331 and columns 96–4415, averaged in 8×8 bins. The same white and
dark series provided the normalization and calibration. For this strip
the measured ratio was 0.00751. Two matched FBP-initialized global RWLS
solves with 40 iterations, SQS and no TV differed by **0.185% RMS** relative
to the default reconstruction. This simple centered, unregistered test
measures sensitivity, not which reconstruction is more accurate. It
does not include production motion correction, outlier repair or filtering.

```powershell
python docs/validation/chamber_weight_check.py I:/Data/MITR/2026
```
