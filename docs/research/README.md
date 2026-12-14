# Tomography research and development notes

The [tested methods report from 2026-11-20](tested-tomography-methods.md) includes measured stripe errors, a working learned estimator and its failure cases.

The original planning documents below were checked on **2026-11-11**. These documents guide implementation; they do
not describe features already available in the application. This is a targeted
survey of maintained implementations and relevant recent research, rather than
an exhaustive literature review or a claim that one method is universally best.

| Document | Purpose |
| --- | --- |
| [Reconstruction backends and algorithms](reconstruction-backends.md) | LEAP, TomoCuPy, CPU references, other GPU candidates, and tilt requirements |
| [Preprocessing and advanced ring removal](preprocessing-and-ring-removal.md) | Detector corrections, denoising, stripe methods, and recent research |
| [Tilt and rotation-center estimation](tilt-and-rotation-center.md) | Geometry definitions, classical and learned methods, coordinate conventions |
| [Evaluation and integration plan](evaluation-and-integration.md) | Reproducible experiments, Zarr checkpoints, cluster execution, and acceptance gates |

## Working decisions

- Keep **LEAP** as the primary reconstruction backend and geometry reference.
- Evaluate **TomoCuPy** as a second GPU backend, initially in float32.
- Require a recorded tilt treatment for every reconstruction and trial.
- Use **Zarr v3** for new checkpoint design, with xarray-compatible dimensions
  and coordinates. External-library adapters may use other formats internally.
- Prioritize Algotom stripe methods, BM3DORNL, and classical geometry baselines.
- Evaluate learned center selection on reviewed neutron datasets before enabling
  automatic adoption. Preserve score curves and manual override.

## Evidence and uncertainty

Each document distinguishes upstream features, observations in this checkout,
and proposed work. A documented upstream feature is not an integration test.
Paper results on X-ray data do not establish performance on neutron data.
Published speed claims are not predictions for our cluster.

Primary sources are linked near the relevant claims. Recent paper descriptions
use the accessible publisher text or author abstracts; methods without reproduced
code/results are marked research candidates. Preprints are identified explicitly.
The original 2026-11-11 survey did not exercise the research candidates.

## Upstream snapshot

The branches below were inspected on the research date. A branch name is a moving
reference; before integration, record the exact commit, package/build version,
CUDA/runtime, and model checksum in the execution provenance. The repository
push date is context, not a release date or validation result.

| Repository | Inspected branch | Repository last push reported by GitHub |
| --- | --- | --- |
| [LLNL/LEAP](https://github.com/LLNL/LEAP) | `main` | 2026-11-07 |
| [tomography/tomocupy](https://github.com/tomography/tomocupy) | `main` | 2026-11-04 |
| [ornlneutronimaging/bm3dornl](https://github.com/ornlneutronimaging/bm3dornl) | `next` | 2026-11-10 |
| [algotom/algotom](https://github.com/algotom/algotom) | `master` | 2026-10-23 |
| [xray-imaging/tomo-center](https://github.com/xray-imaging/tomo-center) | `main` | 2026-09-07 |
| [cabouman/mbirjax](https://github.com/cabouman/mbirjax) | `main` | 2026-09-20 |

TomoCuPy's hosted documentation identifies itself as 1.0.4, while the inspected
source includes newer center-selection and output options. Use the source links
in these notes to resolve those differences, then pin the tested implementation.
The MBIRJAX README now identifies MBIRTorch as its successor; see the backend
document before choosing an additional MBIR dependency.

## Existing implementation to build on

The GUI already has NIT preparation, LEAP center/tilt estimation, reconstruction
trials, recipe export, and a chunked full-volume path. These are in
[`tomography.py`](../../src/neutron_imaging_gui/tomography.py) and
[`tomography_workspace.py`](../../src/neutron_imaging_gui/tomography_workspace.py).
Checkpoint branching and Slurm execution remain proposed work. NIT's existing
preprocessed cache uses uncompressed `.npy`; it does not satisfy the new
compressed-stage-storage design.

An earlier ORNL reference, NeCTAR / `rust_ct_reconstruction`, is identified in the
public [launcher configuration](https://github.com/ornlneutronimaging/rust_unified_launcher/blob/main/applications.toml).
Its repository returned 404 during the earlier investigation and an archive
snapshot could not be retrieved. Public companion tools remain useful references:
[tilt/center GUI](https://github.com/ornlneutronimaging/rust_tilt_center_of_rotation)
and [TomoPy optimizer](https://github.com/ornlneutronimaging/rust_tomopy_optimizer).
Their existence does not establish that NeCTAR itself is publicly downloadable.
