# Stripe-removal options

For current GUI availability, known-truth comparisons and reproducible figures, see the [tested methods report](research/tested-tomography-methods.md).

## Available in the current GUI

Stripe removal runs on normalized transmission before minus-log. All angles
for a detector row are processed together. CPU Vo uses bounded row workers.
GPU Vo transfers batches of detector rows to one visible CUDA device.

| GUI choice / NIT identifier | Implementation and comparison purpose |
| --- | --- |
| Vo · combined / `vo` | TomoPy `remove_all_stripe`: the existing mixed-stripe baseline, combining Vo algorithms 3–6, including sorting, detection, large-stripe and dead-stripe handling. It is already several methods together, not a single median filter. [TomoPy API](https://tomopy.readthedocs.io/en/latest/api/tomopy.prep.stripe.html) |
| Vo · combined (GPU) / `vo_gpu` | TomoCuPy's CuPy implementation of the combined Vo filter. It uses the same default SNR and window sizes as CPU Vo. [TomoCuPy API](https://tomocupy.readthedocs.io/en/latest/api/tomocupy.remove_stripe.html) |
| Sorting / `sorting` | Local NumPy/SciPy implementation of Vo sorting (algorithm 3). Compare when partial stripes dominate or a lighter operation suffices; it does not include the entire combined pipeline. [Vo paper](https://doi.org/10.1364/OE.26.028396) |
| Fourier-wavelet / `fourier_wavelet` | Algotom `remove_stripe_based_wavelet_fft`. Frequency/wavelet alternative to the Vo family. Algotom also supplies customizable sorting, filtering, fitting and wavelet tools; those additional variants are future adapters. No GPU path is selected here. [Algotom guide](https://algotom.readthedocs.io/en/latest/toc/section4/section4_3.html) |
| BM3D · streak / `bm3d` | BM3DORNL streak mode, using its Rust backend. Inspect real structure in residuals while tuning noise strength. [Parameters](https://bm3dornl.readthedocs.io/en/latest/parameters.html) |
| BM3D · multiscale / `bm3d`, `multiscale=True` | Same API with a multiscale pyramid for wider streaks. This is a parameterized mode, not a separate NIT backend identifier. [BM3DORNL README](https://github.com/ornlneutronimaging/bm3dornl/blob/next/README.md) |
| Fourier-SVD / `fourier_svd` | BM3DORNL FFT-guided low-rank alternative. A useful first CPU speed candidate alongside BM3D; published timings are not predictions for our scans. [BM3DORNL README](https://github.com/ornlneutronimaging/bm3dornl/blob/next/README.md) |

The current BM3DORNL API describes Rust processing, accepts NumPy input, and
lists no GPU/backend-selection argument. The reviewed documentation does **not**
verify an optional GPU backend; treat this integration as CPU processing rather
than labeling it GPU accelerated. Keep `log_domain_input=False` for the current
transmission pipeline. [BM3DORNL API](https://bm3dornl.readthedocs.io/en/latest/api.html)

## November 30 iPod validation

Slurm job `31103121` compared the production CPU and GPU Vo kernels on five
detector rows from the native iPod transmission cache. Each row contained all
961 angles and 3,552 columns. Both implementations used SNR 3, large window 61,
small window 21 and dimension 1.

| Execution | Filtering wall time |
| --- | ---: |
| TomoPy, one CPU worker | 19.26 s |
| TomoPy, four CPU workers | 12.66 s |
| L40S, first GPU call including kernel compilation | 15.75 s |
| L40S, warm GPU call including uploads and downloads | 0.080 s |

The warm GPU call was about 158× faster than four CPU workers on this batch.
These times cover filtering, exclude checkpoint I/O and reconstruction, and
represent one run at each setting. CPU results were bit-identical across
worker counts. GPU output differed from CPU output by 0.00343 RMS and 0.443
maximum absolute transmission on the sampled rows. The GPU choice is explicit
in the recipe so both methods can be compared on the same transmission.

The [workflow audit](workflow-audit.md#november-30-2026-parallelism-audit) records
verification of the stages around stripe removal.

## Additional GPU candidates

| Candidate | Verified implementation evidence | Practical boundary |
| --- | --- | --- |
| TomoCuPy Fourier-wavelet | `remove_stripe_fw` performs wavelet operations and FFT damping with CuPy. | Compare quality and runtime against the exposed Algotom Fourier-wavelet method; equal method names do not guarantee equal defaults/results. |
| TomoCuPy Titarenko | `remove_stripe_ti` uses CuPy projection averaging and FFT filtering. | Additional inexpensive-looking candidate, with quality to establish; no speed claim until measured. |

Both methods operate on CUDA projection stacks and were exercised in the
historical trial below. [TomoCuPy stripe source](https://github.com/tomography/tomocupy/blob/main/src/tomocupy/processing/remove_stripe.py)

HTTomolibgpu is another adapter route: its API explicitly takes CuPy arrays for
Fourier-wavelet and Titarenko stripe removal, with source attribution to TomoCuPy.
Evaluate it as an alternative implementation package rather than a distinct new
algorithm. [HTTomolibgpu stripe API](https://diamondlightsource.github.io/httomolibgpu/api/httomolibgpu.prep.stripe.html)

LEAP supplies `ringRemoval_fast`, `ringRemoval_median`, and `ringRemoval` through
its filtering primitives. These require **attenuation input**; even the fast
method's optional transmission averaging does not change its input contract.
The fast method estimates a gain map from a TV-smoothed average and documents
possible new rings at sharp transitions. Keep these as a separate post-log
experiment, not a drop-in transmission adapter. GPU execution of the complete
LEAP ring routines has not been validated here. [LEAP source](https://github.com/LLNL/LEAP/blob/main/src/leap_preprocessing_algorithms.py)

## Fair first benchmark

1. Save one valid, normalized transmission parent after the same reference
   filtering and dose correction. Include an uncorrected control. Use identical
   angles, rows, dtype, and input scaling; do not chain candidate filters.
2. Compare the exposed methods first, then GPU Vo, Fourier-wavelet and Titarenko
   when adapters exist. Tune small parameter sweeps on the same representative
   sinograms; include narrow, broad, partial and strong stripes.
3. Reconstruct the same slices with fixed geometry and settings. Compare residual
   rings, ROI attenuation bias/noise, edge widths, and input-minus-output images.
   Check that real circular features and specimen edges survive.
4. Record cold startup/compilation separately from warmed repeated timings.
   Synchronize GPU work before stopping timers. Report filtering-only time and
   end-to-end time including checkpoint reads, sinogram assembly, host/device
   transfers and output writes; also report peak CPU/GPU memory, row batch size,
   CPU threads, hardware and pinned package versions.

## November 11 binned iPod GPU trial

An unsandboxed driver check confirmed an **NVIDIA L40S on node3405**. The existing
`tomopy` environment has no CuPy/TomoCuPy/HTTomolibgpu installation. This trial
installed CuPy 14.2.0 and fastrlock into `/tmp/neutron-stripe-benchmark/py313`
without modifying that environment, and loaded the licensed upstream TomoCuPy
stripe module directly.

Input was the existing normalized transmission checkpoint from
`runs/real-ipod-smoke/checkpoints/normalized`: all 60 angles, detector rows
126–157, and 284 columns (`60 × 32 × 284`, float32). CPU Vo used two workers;
all methods used independent copies of the same parent. GPU timers explicitly
synchronized. One first-call measurement and two warm measurements gave:

| Method | First filter call | Mean warm filter time | Mean warm upload + download |
| --- | ---: | ---: | ---: |
| TomoPy combined Vo, CPU | 0.402 s | 0.363 s | — |
| TomoCuPy combined Vo, GPU | 7.903 s | 0.0124 s | 0.00064 s |
| TomoCuPy Fourier-wavelet, GPU | 1.414 s | 0.00103 s | 0.00058 s |
| TomoCuPy Titarenko, GPU | 0.994 s | 0.00052 s | 0.00056 s |

The matched combined-Vo family was about **29× faster in warm filter-only time**
on this small slab (about 28× including warm transfers). This comparison is
against two CPU workers, not an optimized whole-node CPU run. First GPU calls
include compilation/setup effects; disk I/O and reconstruction are excluded.
The later GPU methods also benefited from an already initialized CUDA context,
so these first calls are not independent fresh-process cold-start benchmarks.

Combined-Vo parameters were `snr=3, la_size=61, sm_size=21, dim=1` on both
implementations. GPU output differed from CPU by RMS **0.0001005** and maximum
absolute **0.01332** transmission: it is close but not numerically interchangeable.
Fourier-wavelet used `sigma=2, wname="db5", level=3`; Titarenko used `beta=0.1,
mask_size=1`. All four outputs were finite and positive on this slab. These
checks do not establish equivalent ring removal or preserved reconstruction
quality, and the methods' different strengths preclude ranking them by runtime
alone.

The ignored `artifacts/stripe-benchmark/` directory retains the script, JSON
measurements, output arrays, and upstream source with its license and SHA-256.

A separate, single-call CPU check exercised the current NIT adapter defaults on
three rows (126, 142, 157; all 60 angles): Sorting took 0.0149 s, Algotom
Fourier-wavelet 1.366 s, and Fourier-SVD 0.00778 s. BM3D streak took 0.0117 s
on **one row only** (126). These include first imports and use two-thread limits,
so they are capability/smoke timings, not warm throughput comparisons. Outputs
were finite and positive. Fourier-SVD returned the input unchanged on this small
case (zero correction RMS), which makes its short timing uninformative about
useful artifact removal. Different row counts and untuned defaults do not support
a speed or quality ranking. Details are in `cpu_alternatives.json` beside the
GPU artifacts.
