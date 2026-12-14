# Evaluation and integration plan

Checked 2026-11-11. [Research index](README.md).

This is a proposed implementation and experiment plan. No results in these
documents should be interpreted as completed GPU or cluster validation.

## Architecture and stage ownership

Keep numerical algorithms in NIT or optional backend adapters. Add a Qt-free
workflow runner shared by the GUI, local subprocesses, and Slurm scripts. A
backend should declare supported geometry, input domain, algorithms, precision,
resource needs, and restart granularity.

```mermaid
flowchart TD
    A[Acquisition manifest and raw references] --> B[Detector correction]
    B --> C[Normalized transmission checkpoint]
    C --> D[Stripe and denoising variants]
    D --> E[Attenuation checkpoint]
    E --> F[Geometry estimates and trials]
    F --> G[LEAP modeled geometry]
    F --> H[TomoCuPy adapter]
    D --> I[Explicit roll-resampled variant]
    I --> H
    G --> J[Reconstruction checkpoint and metrics]
    H --> J
```

The diagram shows relationships, not a universal operation order. For example,
TomoCuPy's roll processor operates before its optional logarithm. Record the
selected processing order and preserve the transmission parent for that path.
Geometry metadata can reference unchanged arrays; create another data stage only
when an operation changes samples.

## Zarr v3 checkpoint contract

Use independent immutable stage stores and a project manifest linking parents.
Use named dimensions/coordinates suitable for xarray, with explicit angle units,
pixel pitches, axis order, and coordinate transforms. Reconstructed attenuation
coefficients and projection line integrals need distinct units/quantity labels.

Suggested contents for each stage:

- Schema/version, stage ID, parent IDs and checksums, input manifest identity.
- Algorithm/source version, normalized parameters, data domain, operation order.
- Arrays, validity masks, coordinates, and applicable geometry reference.
- Dtype, chunk/shard layout, codecs, checksums, validated completion records.
- Diagnostics, timings, execution-attempt IDs, and scientific review status.

Zarr v3 sharding permits small independently readable compressed chunks inside
larger storage objects. Allocate one writer per shard and coordinate metadata
through the workflow runner. A store's existence or readable fill values do not
prove that a job completed. Publish validated completion records only after data
is durably available; recovery semantics must be tested for the chosen store.
[Zarr sharding specification](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/index.html).

Benchmark lossless Zstandard/Blosc configurations with representative values and
read patterns. Require bitwise round trips, including NaNs/infinities where
supported and used, without dtype conversion or quantization. Benchmark shard
size, chunk size, metadata overhead, and row/projection reads on cluster storage.
Do not assume that Python package version 3 means an external writer produces
Zarr format 3. Xarray metadata compatibility also needs an explicit round-trip
check.
[Zarr performance guidance](https://zarr.readthedocs.io/en/stable/user-guide/performance/),
[xarray I/O](https://docs.xarray.dev/en/stable/user-guide/io.html).

## Benchmark datasets

| Dataset group | Purpose |
| --- | --- |
| Analytic asymmetric phantoms with independent forward models | Center/sign/scale checks without relying only on the reconstruction backend's own projector |
| 3D tilted phantom with known roll and pitch separately | Validate geometry treatment and distinguish the two tilt effects |
| Noise/artifact phantoms | Controlled gamma outliers, dead columns, persistent/partial/broad stripes, flat drift |
| Reviewed neutron acquisitions | Detector-specific quantitative performance and real failure cases |
| Low-count and sparse-view variants | Robustness of preprocessing, geometry estimation, and iterative reconstruction |
| Cropped/offset and anisotropically binned variants | Coordinate mapping, truncation, support and center conventions |

Keep original data immutable. Freeze a compact development set and a separate
specimen-level validation set. Algotom's challenging sinograms are useful public
supplementary cases; they do not replace neutron validation.
[Algotom cases](https://algotom.readthedocs.io/en/latest/toc/section4/section4_4.html).

## Experiments and acceptance gates

| Experiment | Controlled variables | Required evidence |
| --- | --- | --- |
| Geometry convention | Positive/negative center offsets, odd/even sizes, crop, binning, flips | Error relative to known center and physical tilt; correct sign and frame |
| Roll correction | LEAP modeled roll versus TomoCuPy resampling; zero-roll control | Matched slice/slab results, valid FOV, interpolation bias, residuals |
| Pitch | Separate known out-of-plane inclination | Selected backend represents the intended geometry; unsupported combinations rejected |
| Center methods | Same parent, rows, angular coverage, search bounds | Pixel error, inter-row/pair disagreement, failure rate and runtime |
| Ring removal | Same parent and reconstruction settings; include no-filter baseline | Ring/stripe measures plus attenuation bias, edge width, residual structure |
| Reconstruction | Matched voxel grid, geometry, precision and filter | Quantitative scale, reconstruction/reprojection residuals, noise/resolution tradeoff |
| Iterative chunking | Increasing slabs/halos and fixed stopping settings | Convergence toward small full-volume reference; no unacceptable seams |
| Precision | float32 baseline versus optional float16 compute | Range, bias, spatial error and support changes explicitly measured |
| Recovery | Kill during write, after write before completion record, and between blocks | No partial artifact adopted; valid work reused; rerun agrees within stated tolerance |

Define numerical tolerances against the measurement purpose and phantom truth
before promoting a default. Report backend differences rather than expecting
bitwise equality across reconstruction engines. Sharpness, ring scores, and
reprojection error each have failure modes; combine quantitative and visual
evidence. A smaller residual alone can reflect overfitting.

For ring assessment, use masked regions and radial statistics with controls for
real circular features. Evaluate orthogonal volume slices as well as axial ones.
For learned methods, report held-out errors and failed cases alongside averages.

## Cluster execution and reproducibility

- GUI prepares a frozen scientific request; local and Slurm runners use the same
  processing entry point. Submission does not require a GPU on the GUI host.
- Freeze scientific inputs separately from resource attempts. Changing walltime
  can resume the same work; changing filtering or geometry creates a variant.
- Separate CPU preparation, GPU geometry/trials, and full reconstruction where
  useful. Choose dependent jobs only after artifact completion is verified.
- Record Slurm IDs, environment/container identity, GPU model, CPU allocation,
  thread limits, source versions, codec versions, and data/model checksums.
- Benchmark wall-clock time including loading, decompression, scratch staging,
  transfers, computation, writing, and checkpoint validation. Report peak RAM and
  GPU memory as well as compressed/uncompressed storage.
- Reconnect to jobs after GUI restart using scheduler and artifact records.
  Timeouts/cancellation stop at safe checkpoints; native calls may finish their
  active block before a graceful stop.
- Distinguish stage/block recovery from optimizer-state restart. Restarting an
  iterative solver mid-iteration requires its own complete state and backend
  support; otherwise repeat the interrupted block.

Borrow the existing CLI boundary and scheduler reconciliation patterns from the
local `molecular-md` application. Keep scientific workflow logic outside widgets.
HDF5 exchange files used by a third-party backend are adapter artifacts; the
project's durable scientific checkpoints remain Zarr v3.

## Proposed implementation order

1. Implement project/stage identities, Zarr round trips, immutable variants, and
   completion/recovery records around the current NIT baseline.
2. Extract the LEAP runner into a Qt-free process and validate known roll/center
   phantoms, geometry recreation, and chunk/overlap behavior.
3. Add Slurm submission, reconnectable monitoring, and a small interrupted/resumed
   end-to-end demonstration.
4. Add Algotom and BM3DORNL variants with saved residuals and paired comparisons.
5. Add a pinned TomoCuPy adapter with float32, explicit roll treatment, prepared
   data-domain checks, and Zarr v2/v3 conversion boundaries.
6. Compare geometry estimators and integrate optional `tomo-center` scoring of
   saved sweeps. Consider learned ring methods and MBIRTorch after baseline gates.

Before production defaults are selected, capture actual results in a dated
report linked from this directory, including requests, source versions, output
paths, failures, and unresolved limits. These notes are the plan for that work.
