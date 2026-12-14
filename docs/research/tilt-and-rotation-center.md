# Tilt and rotation-center estimation

For current GUI availability, known-truth comparisons and reproducible figures, see the [tested methods report](tested-tomography-methods.md).

Checked 2026-11-11. [Research index](README.md).

Make geometry an independently saved, inspectable result. Every trial must state
the coordinate frame, center, tilt model, correction mechanism, and estimator
provenance. The initial production path should preserve LEAP's geometry-aware
correction; compare additional estimators before replacing its defaults.

## Define the tilt before choosing a method

| Quantity | Meaning in this project | Required representation |
| --- | --- | --- |
| Center of rotation | Rotation-axis horizontal intercept at a specified reference detector row | Native detector column coordinate and reference row |
| In-plane axis slope / detector roll | Axis appears slanted across detector rows | Axis line plus signed roll angle and pixel pitches |
| Out-of-plane axis pitch | Axis is inclined toward/away from the beam | 3D axis direction; laminography-compatible geometry if appropriate |
| View-dependent motion/wobble | Geometry changes during acquisition | Per-view parameters and a separate motion model |

LEAP's `estimate_tilt` addresses detector rotation around the optical axis.
TomoCuPy separately provides projection roll correction and laminography pitch.
Neither a scalar center nor an image-plane rotation describes all four cases.
[LEAP geometry API](https://leapct.readthedocs.io/en/stable/ctgeometries.html),
[TomoCuPy parameters](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/config.py).

Use unambiguous persisted fields such as `detector_roll_deg`,
`rotation_axis_direction`, and `center_reference_row`. These are proposed schema
names, not a format already implemented by the application.

## Estimator shortlist

| Method | Evidence / available implementation | Useful case | Limitation to test |
| --- | --- | --- | --- |
| LEAP conjugate-ray center and tilt | `find_centerCol`, `estimate_tilt`, `conjugate_difference` | Primary geometry baseline | Truncation, bad edge columns, angular pairing |
| Opposite-pair phase correlation | TomoPy `find_center_pc`; Algotom alternatives | Fast independent center estimate | Weak texture, imperfect opposite views, masking |
| Multi-pair row-band axis fitting | ORNL public Rust companion tool | Estimate center and roll jointly with diagnostic fit | Pair disagreement, sample motion, empty bands |
| Vo Fourier consistency | TomoPy/Algotom `find_center_vo` | Approximately 180-degree parallel-beam sinograms | Angular coverage, truncation, low contrast |
| Vacek–Jacobsen low-frequency symmetry | Peer-reviewed 2022 method | Candidate for noisy, nearly opposite projections | Reproduce method and compare with phase correlation |
| SIFT feature registration | Current TomoCuPy center finder | Feature-rich opposite projections | Few matches or biased spatial coverage |
| Reconstruction sweep / entropy | TomoPy center sweep; LEAP parameter sweep; TomoCuPy entropy | Refine around a plausible center | Cost, mask dependence, metric-specific optimum |
| Learned center selection | `tomo-center`; current TomoCuPy AI path | Rank reconstructed center candidates | Neutron domain shift, sweep cost, score calibration |

Sources: [TomoPy rotation API](https://tomopy.readthedocs.io/en/latest/api/tomopy.recon.rotation.html),
[Algotom calculation code](https://github.com/algotom/algotom/blob/master/algotom/prep/calculation.py),
[ORNL row-band/consensus tool](https://github.com/ornlneutronimaging/rust_tilt_center_of_rotation),
[TomoCuPy center implementation](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/find_center.py).

Vacek and Jacobsen use Fourier symmetry of summed approximately opposite
projections, emphasizing lower spatial frequencies to reduce noise sensitivity.
This is a useful independently published candidate; its reported robustness is
not a measured guarantee on neutron datasets.
[2022 paper](https://journals.iucr.org/s/issues/2022/02/00/mo5249/).

## Proposed classical geometry workflow

1. Select normalized, detector-corrected projections with sufficient angular
   coverage. Record exactly which parent stage and view indices are used.
2. Estimate a coarse center with LEAP and an independent method. Select opposite
   pairs by measured angles and explicit tolerance; do not assume filenames or
   first/last views always form a suitable pair.
3. For approximately parallel-beam data, estimate centers in multiple row bands
   and across several opposite pairs. Fit a robust line and retain all band
   positions, residuals, rejected bands, and per-pair estimates.
4. Inspect center variation with view angle. Repeatable angular variation may
   indicate wobble or motion that a fixed roll correction cannot explain.
5. Refine center/roll through bounded sweeps on representative top/middle/bottom
   slices. Use matched reconstruction filters, ROI, and display levels.
6. Adopt a geometry artifact explicitly. Keep alternative estimates available
   without rewriting the projection checkpoint.

Treat simple same-row band matching as an initializer for small roll. Larger
roll changes row correspondence between conjugate images; use a coupled 2D
registration or geometry-aware consistency calculation and validate the range
in which the band approximation is accurate.

For a line `c(y) = c_ref + slope * (y - y_ref)`, express both coordinates in the
same detector frame. The physical slope includes the pixel-pitch ratio:
`slope_physical = slope * pixel_width / pixel_height`. Its angle is an apparent
axis angle; the sign of the backend's corrective rotation must be established by
synthetic tests. Anisotropic binning changes the pixel slope, not the physical
axis. A single image roll angle is only valid for the corresponding geometry.

Require an explicit pixel-center convention. For zero-based detector pixel
centers and block-mean binning, a possible mapping is
`x_binned = (x_native - crop_left - (bin_x - 1)/2) / bin_x`.
This is the proposed canonical mapping; each backend needs a tested conversion
to its own convention. Test odd/even widths, nonzero crop origins, flips,
transposes, and unequal x/y binning. Never infer a universal `width/2` convention.

## Applying the correction

### LEAP model-based path

Estimate with the appropriate original geometry, then reconstruct using a clean
model with the calibrated center and detector orientation. Save model parameters
and orientation vectors as reproducible data, not a serialized native pointer.
The current NIT path converts to modular geometry and rotates the detector.
Check signs, volume coverage, and analytic-method eligibility against forward
projections of a known tilted phantom.
[Upstream calibration example](https://github.com/LLNL/LEAP/blob/main/demo_leapctype/d12_geometric_calibration.py).

### Resampled projection path

For TomoCuPy's roll-corrected analytic path, create an explicit derived stage
describing the rotation pivot, interpolation order, boundary mode, center
transformation, crop, and valid-support mask. Its current processor rotates
transmission before the optional minus-log operation. A rotation applied to
attenuation is a different processing choice because interpolation and logarithms
do not generally commute.
[Processor source](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/processing/proc_functions.py).

Interpolate once from the selected parent. Repeated tilt adjustments should
produce new variants from that parent rather than repeatedly rotating an already
resampled image. Lossless checkpoint compression preserves the result exactly;
interpolation itself changes the samples. Never also apply LEAP detector roll to
data already corrected for that same roll.

Tilt mixes detector rows. Read the required source-row support when resampling;
small row blocks need computed halos. A single fixed row read across all angles
is not automatically a valid trial for a slanted axis.

## Learned rotation-center methods

Yang et al. (2017) provide an early peer-reviewed CNN center-calibration approach
evaluated on synthetic and experimental X-ray data.
[Paper](https://journals.iucr.org/s/issues/2017/02/00/vv5155/).

The newer **Tomo-center** author preprint was submitted July 10, 2026. It uses a
DINOv2-based transformer and attention aggregation to rank images reconstructed
at candidate centers. The authors report subpixel mean absolute error on their
two evaluated X-ray data sources. That result is not a neutron accuracy claim.
[2026 preprint](https://arxiv.org/abs/2607.09916v1).

The standalone implementation offers inference and fine-tuning, with CPU or GPU
execution and an externally supplied checkpoint. It can score a center sweep
reconstructed with our existing backend, avoiding an immediate TomoCuPy runtime
dependency for inference. This is our proposed integration, to be validated on
the selected reconstruction filter and scale.
[Implementation and training instructions](https://github.com/xray-imaging/tomo-center).

Proposed validation and provenance:

- Generate center sweeps with fixed geometry except for the tested center.
  Record sweep bounds/spacing and detect winners at a search boundary.
- Compare against reviewed centers and classical estimates on held-out neutron
  acquisitions; split by specimen/acquisition, not adjacent slices.
- Include low-count, low-contrast, cropped, and ring-corrupted examples. Evaluate
  uncertainty using held-out errors and score behavior; a sharp classifier score
  is not automatically a calibrated confidence interval.
- Check predictions at multiple detector heights. A center classifier does not
  by itself estimate out-of-plane pitch or view-dependent wobble.
- Record weights checksum, model/source version, preprocessing, patch selection,
  scores, candidate centers, inference runtime, and any manual override.
- Keep learned inference in a separate environment when its pinned Torch/NumPy
  dependencies conflict with the reconstruction environment. Stage model assets
  before offline cluster jobs; resolve code and model licensing before bundling.

## GUI outputs to retain

Show the adopted axis over projections, opposite-pair residual images, center
versus row with fit/residuals, pair-to-pair disagreement, and center/tilt sweep
thumbnails. Keep geometry estimation separate from its correction mechanism.
Allow manual refinement and branch creation with the same saved evidence.
