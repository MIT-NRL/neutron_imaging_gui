# Reconstruction backends and algorithms

Checked 2026-11-11. [Research index](README.md).

Keep LEAP as the primary backend. Evaluate TomoCuPy for fast analytic GPU
reconstruction with an explicit, tested tilt path. Select algorithms using both
geometry and reconstruction quality; package availability alone is insufficient.

## Candidate matrix

The priorities and integration requirements are project recommendations.

| Backend | Upstream capability relevant here | Tilt treatment to validate | Priority |
| --- | --- | --- | --- |
| LEAP | 3D projectors, analytic and iterative reconstruction, CPU/GPU implementations | Model detector roll in modular geometry; test each analytic algorithm's geometry restrictions | Primary |
| TomoCuPy | GPU analytic tomography and laminography; GPU preprocessing | Projection resampling for detector roll; separate laminography pitch parameter | Second backend |
| TomoPy | CPU gridrec/FBP and iterative reference methods | Explicit upstream projection correction for the current slice-based trial path | Reference/testing |
| ASTRA | GPU projectors and iterative reconstruction with vector geometries | Encode calibrated ray/detector vectors; verify algorithm compatibility | Later geometry cross-check |
| MBIRTorch | Model-based iterative reconstruction with PyTorch and multiple geometries | Review the selected geometry API and tilt convention before integration | Later MBIR study |

Sources: [LEAP overview](https://github.com/LLNL/LEAP/blob/main/README.md),
[TomoCuPy overview](https://tomocupy.readthedocs.io/en/latest/),
[TomoPy recon API](https://tomopy.readthedocs.io/en/latest/api/tomopy.recon.algorithm.html),
[ASTRA vector geometries](https://astra-toolbox.com/docs/geom3d.html),
[MBIRTorch overview](https://github.com/cabouman/mbirtorch/blob/main/README.md).

## LEAP: preserve and strengthen the existing path

LEAP's geometry API supports conversion to modular geometry and detector
rotation. Its calibration demo estimates detector roll using conjugate
projections and illustrates center and tilt parameter sweeps. Estimation returns
a candidate angle; applying that angle is a separate operation.
[Geometry API](https://leapct.readthedocs.io/en/stable/ctgeometries.html),
[calibration demo](https://github.com/LLNL/LEAP/blob/main/demo_leapctype/d12_geometric_calibration.py).

The existing NIT adapter follows this pattern: estimate center, estimate tilt,
convert geometry, then call `rotate_detector`. Preserve the unmodified detector
data for this path. The geometry record must say whether roll is modeled or has
already been removed by resampling. Applying both would double-correct it.

Proposed work:

- Store geometry independently of the in-memory LEAP model so a compute-node
  process can recreate it from a checkpoint.
- Recreate a clean model before applying a new estimate; detector rotations are
  cumulative operations, not an assignment to an absolute tilt value.
- Check backend return values, calibrated field of view, and reconstructable
  output bounds before starting a full volume.
- Validate modular-geometry FBP eligibility for each supported tilt range. LEAP's
  geometry documentation describes angular restrictions on analytic
  reconstruction after coordinate rotation. General vector geometry does not
  imply every analytic formula supports arbitrary orientation.
- Report CPU and GPU capability by tested operation. The current GUI requires a
  detected GPU for LEAP availability; that is an application restriction, while
  upstream LEAP also provides CPU implementations.

## Reconstruction algorithm shortlist

LEAP documents SIRT/SART, transmission objectives such as RWLS and MLTR, and
special-purpose methods including RDLS and ASDPOCS. It also documents regularizer
sequences. The following ordering is our proposed evaluation strategy, not a
claim that all objectives are equivalent.
[Iterative methods](https://leapct.readthedocs.io/en/stable/iterative_reconstruction.html).

| Family | Initial experiment | Main question |
| --- | --- | --- |
| Analytic FBP / Fourier reconstruction | LEAP FBP, TomoCuPy float32, TomoPy gridrec | Do geometry, attenuation scale, support, and spatial resolution agree? |
| Algebraic iteration | LEAP SIRT, with fixed initialization and iteration budget | Does it improve sparse/noisy data enough to justify cost? |
| Penalized weighted fitting | LEAP RWLS with and without TV | What is the noise/detail/bias tradeoff, and are weights justified? |
| Transmission likelihood | LEAP MLTR after checking expected data and weight semantics | Does the objective match the measured detector statistics and adapter inputs? |
| Sparse/limited-angle regularization | LEAP ASDPOCS; later RDLS study | What features remain measurable under incomplete sampling? |
| Model-based priors | Later MBIRTorch comparison | Does an additional prior improve quantitative neutron results? |

The current GUI exposes FBP, RWLS, SIRT, MLTR, and ASDPOCS. NIT rejects TV filter
sequences for SIRT; expose regularizers per method instead of using one global TV
switch for every algorithm. Existing padded chunk reconstruction is useful, but
3D regularization can couple adjacent slices: compare larger slabs and overlap
widths against a small full-volume solve before declaring chunk independence.

Emission objectives such as MLEM/OSEM are not initial defaults for neutron
transmission data. Check the precise objective and implementation rather than
selecting an algorithm solely by its familiar name.

## TomoCuPy: what its tilt support actually means

TomoCuPy is a separate CuPy/CUDA reconstruction package; TomoPy also has backend
wrappers, so “TomoPy GPU” is not a unique backend name. Use the explicit package,
algorithm, and geometry in saved recipes.

The inspected TomoCuPy source provides:

- `fourierrec`, `lprec`, and `linerec` choices in `recon`; `recon_steps` has a
  different subset, so validate the selected entry point.
- `rotate-proj-angle` and `rotate-proj-order` for projection rotation.
- `lamino-angle` for stage pitch in laminography, with a pitch-search workflow.
- SIFT, Vo, entropy, and AI center-selection options.

These are source observations, not tested GUI capabilities.
[CLI configuration](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/config.py).

The projection processor describes rotation as roll correction. It rotates
detector image planes using interpolation, preserving array shape and extending
edges. Its steps pipeline processes sinograms, then projections, before
reconstruction. This supports a candidate roll-correction path, but requires
tests of crop origin, rotation pivot, center transformation, and valid support.
[Projection processing](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/processing/proc_functions.py),
[steps pipeline](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/rec_steps.py).

Do not substitute `lamino-angle` for detector roll. Out-of-plane axis pitch and
in-plane roll are separate calibrated quantities. Until our adapter is tested,
classify arbitrary general tilt/wobble support as unverified. Use LEAP for
geometries outside the validated TomoCuPy path.

### Zarr and prepared-data integration

The inspected reader-facing README describes HDF5 Data Exchange input, while
the writer supports Zarr output. Its writer explicitly creates **Zarr format v2**
even with zarr-python 3. Neither Zarr output nor a newer Python package version
establishes native Zarr v3 checkpoint input.
[Input description](https://github.com/tomography/tomocupy/blob/main/README.rst),
[writer implementation](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/dataio/writer.py).

Our proposed adapter should read owned Zarr blocks and feed a tested array-level
interface, or stage a bounded, documented exchange artifact if required. Keep
this conversion outside the scientific checkpoint identity. Verify that
normalization, minus-log conversion, stripes, and tilt are each applied exactly
once. In particular, bypassing all upstream preprocessing also bypasses its
projection rotation; the adapter must own the correction in that case.

Use float32 initially. Float16 computation can change numerical results even when
checkpoint compression is lossless. Compare precision modes only as separately
labeled scientific variants, including any automatic padding/cropping.

### Cluster execution

Start with one Slurm allocation and one GPU per TomoCuPy attempt. Its internal
overlap of reading, transfers, computation, and writing is useful, but does not
establish cross-node scheduling or application-level restart guarantees. Benchmark
end-to-end throughput including decompression and scratch transfers, then add
disjoint slab jobs if geometry permits.
[TomoCuPy paper / citation](https://tomocupy.readthedocs.io/en/latest/credits.html).

## Other backends worth tracking

ASTRA represents 3D parallel and cone geometries with per-view vectors. That
makes it a useful later independent projector/geometry check. Choose specific
3D iterative algorithms and verify their supported geometries; a 2D TomoPy/ASTRA
call does not acquire a general 3D tilt model automatically.
[ASTRA forward-projector compatibility](https://astra-toolbox.com/docs/algs/FP3D_CUDA.html).

As checked, the [MBIRJAX README](https://github.com/cabouman/mbirjax/blob/main/README.rst)
marks it legacy and directs new work to MBIRTorch. The successor's README lists
parallel/cone/multi-axis geometries, CPU/GPU operation, and neutron hyperspectral
tools. Treat it as a later candidate; this survey did not establish equivalent
tilt APIs or benchmark it against LEAP. Keep the first implementation focused on
LEAP and TomoCuPy.

## Integration acceptance

A backend is eligible only after it passes geometry/sign/unit phantoms, explicit
tilt treatment, subset/full-volume consistency, quantitative scaling, bounded
memory, and interrupted-attempt recovery. Persist algorithm, geometry, precision,
filter, initialization, iteration/stopping settings, and environment identity.
See the [evaluation plan](evaluation-and-integration.md).
