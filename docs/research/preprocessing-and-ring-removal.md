# Preprocessing and advanced ring removal

For current GUI availability, known-truth comparisons and reproducible figures, see the [tested methods report](tested-tomography-methods.md).

Checked 2026-11-11. [Research index](README.md).

Build a reproducible baseline, then compare methods from the same saved parent.
The first additions should be Algotom stripe variants and BM3DORNL. Learned and
joint reconstruction/correction methods belong in a separately evaluated research
track. “Advanced” does not mean stronger filtering is always appropriate.

## Proposed stage boundaries

| Stage | Methods to compare | Artifacts and diagnostics to save |
| --- | --- | --- |
| Acquisition validation | Exposure/angle audit, missing/duplicate views, reference chronology | File-to-angle mapping, excluded views, input identity |
| Detector/reference correction | Existing robust reference merging; adaptive gamma/outlier filtering; bad-pixel masks | Reference images, replacement mask, changed fraction |
| Normalization | White/dark correction, exposure correction, beam ROI; optional time-dependent flats | Denominator validity mask, dose curve, flat drift |
| Denoising | None, bilateral, non-local means; optional generic BM3D candidate | Residual image, edge profiles, noise and contrast measures |
| Stripe correction | Existing method, Algotom variants, BM3DORNL, Fourier-SVD | Sinogram residual, detector-column statistics, settings |
| Attenuation conversion | Explicit `-log(T)` with a documented invalid-value policy | Original validity mask, clipped/rejected fraction |
| Geometry/reconstruction | Calibrated backend-specific path | Geometry residuals, matched trial reconstructions |

The existing NIT workflow already implements several baseline operations. ORNL's
archived iMars3D includes median/bilateral denoising, gamma filtering, intensity
correction, and ring removal; it is an implementation reference rather than a
new dependency requirement.
[iMars3D corrections](https://github.com/ornlneutronimaging/iMars3D/tree/main/src/imars3d/backend/corrections).

Each adapter must declare its numerical input: raw detector values, transmission,
or attenuation line integrals. Stripe algorithms and their internal logarithm
options differ. Record operation order explicitly; do not pass attenuation into a
method that assumes it still needs a logarithm. Preserve unmodified parent stages
so alternative orderings can be compared.

## Ring and stripe candidates

Detector-response stripes map to rings under standard reconstruction geometry.
Detector-aligned correction should generally precede geometric resampling that
mixes detector pixels. This is our proposed default ordering, to be tested on
the actual data. A bad center or motion can also create ring-like structure;
diagnose geometry before attributing every circular artifact to detector gain.

| Candidate | Upstream evidence | Proposed role / limitation to test |
| --- | --- | --- |
| Vo combined stripe removal | Algotom `remove_all_stripe` and current NIT/TomoPy path | Baseline for mixed stripe types; sweep sensitivity and window widths |
| Sorting-based removal | Algotom `remove_stripe_based_sorting` | Compare on partial stripes; inspect residual sample structure |
| Dead/large-stripe detection and interpolation | Algotom `remove_dead_stripe`, `remove_large_stripe`, interpolation method | Explicit handling of failed columns; retain replacement masks |
| Fourier-wavelet | Algotom wavelet/FFT method; TomoCuPy `fw` | Frequency baseline; inspect broad attenuation bias and center artifacts |
| Regularization-based removal | Algotom regularization method; TomoCuPy `ti` | Compare broad/weak stripes and logarithm conventions |
| BM3DORNL streak mode | Rust-backed Python API, multiscale option | High-priority neutron-oriented candidate; calibrate noise scale |
| BM3DORNL Fourier-SVD | Separate frequency/SVD implementation | Fast alternative candidate; measure removed structural signal |
| Polar-domain postprocessing | Algotom ring-removal tools | Optional branch on reconstructed volumes; preserve quantitative original |

Sources: [Algotom implementation](https://github.com/algotom/algotom/blob/master/algotom/prep/removal.py),
[method guide](https://algotom.readthedocs.io/en/latest/toc/section4/section4_3.html),
[TomoCuPy options](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/config.py),
[BM3DORNL](https://github.com/ornlneutronimaging/bm3dornl/blob/next/README.md).

Algotom develops methods originally distributed in Sarepy. Prefer reviewing its
current implementation before adding the older package separately. Its
challenging-sinogram comparison includes partial stripes, varying specimen
shapes, and examples of side effects. Use those examples as stress cases, not a
universal ranking for neutron imaging.
[Comparison and data links](https://algotom.readthedocs.io/en/latest/toc/section4/section4_4.html).

## BM3DORNL integration questions

The documented API separates generic random-noise denoising from streak mode and
offers multiscale processing for wide stripes. For ring removal, begin with
streak mode and a low-strength sweep. Confirm the expected sinogram orientation
and intensity range in a pinned version. A stack of sinograms is not automatically
interchangeable with `(projection, detector_y, detector_x)` storage.
[Parameter guide](https://bm3dornl.readthedocs.io/en/latest/parameters.html).

Proposed experiments:

- Compare single-scale, multiscale, and Fourier-SVD against the same unfiltered
  and Vo-filtered parent.
- Save input/output/residual images on identical levels and representative rows.
- Compare ROI attenuation bias, fine-edge width, and preservation of real circular
  features as well as ring suppression.
- Benchmark Rust thread pools inside Slurm CPU limits; avoid nested worker pools
  each using the entire node.
- Include decompression and row-block assembly in throughput measurements.

Do not transfer upstream timing tables to our cluster estimates. We have not
measured these methods on our detector data or storage.

## Recent research track

The following are leads for controlled reproduction, not ready-made production
recommendations. Paper evidence below is limited to the accessible text/abstract;
we have not independently reproduced the reported results or audited full code.

| Work | Evidence and idea | Relevance / next check |
| --- | --- | --- |
| Zhu et al., 2024, dual-domain regularization | Author preprint describes alternating detector-response compensation and image regularization | Investigate whether joint fitting improves persistent stripes without attenuation bias; identify reproducible code first |
| Shi et al., revised 2025, implicit neural representation | Author abstract describes unsupervised sinogram correction; arXiv lists a 2025 IEEE TIP journal reference | Evaluate per-dataset optimization cost and whether real signal is removed |
| Zou et al., 2025, stripe classification | Author preprint combines stripe classification, filtering, and polyphase decomposition | Compare against the existing combined Vo baseline before introducing another dependency |
| Shi, Pelt, and Batenburg, 2025, multistage learning | Peer-reviewed paper separates projection, sinogram, and reconstruction models with bypass inputs | Useful staged-workflow reference; requires appropriate neutron training/validation data |

Primary sources:
[dual-domain preprint](https://arxiv.org/abs/2403.08247v2),
[implicit-representation paper record](https://arxiv.org/abs/2409.15731v3),
[classification preprint](https://arxiv.org/abs/2505.19513),
[multistage paper](https://journals.iucr.org/s/issues/2025/02/00/tv5069/).

The distinction between implementation-ready and research-only is intentional:
neutron validation, available code, runtime, and reproducibility determine
priority. Publication year alone does not establish a useful replacement.

## Neutron-specific controls

These are proposed scientific checks for our data:

- Separate impulsive gamma events, persistent failed pixels, smooth flat-field
  drift, and specimen-dependent scattering effects in the benchmark labels.
- Record exposure and white/dark provenance. Test time-interpolated references
  only when acquisition chronology supports them.
- Preserve transmission above one when scientifically meaningful. Record the
  policy for zero/negative transmission and failed normalization denominators.
- Test denoising in the intended intensity domain. Nonlinear normalization and
  logarithms change the noise distribution; a supplied noise sigma must carry
  its units and scaling convention.
- Keep X-ray energy-based beam-hardening and phase-retrieval options disabled in
  generic neutron presets. Their physical parameters need a neutron-specific
  model and validation rather than direct reuse of an X-ray recipe.
- Display residual structure and quantitative differences. A smoother image is
  insufficient evidence of preserved attenuation or spatial resolution.

## First implementation shortlist

1. Preserve the current workflow as a versioned baseline and add `none` branches.
2. Wrap Algotom sorting, combined, and wavelet/FFT methods with explicit domains.
3. Add optional BM3DORNL streak/multiscale and Fourier-SVD adapters.
4. Add paired trial comparisons and saved residual/metric artifacts.
5. Consider learned/joint methods after the [evaluation gates](evaluation-and-integration.md)
   establish baseline behavior and a reviewed neutron validation set.
