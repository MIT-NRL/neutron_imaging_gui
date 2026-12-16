# Radiography denoising

In Radiography → Process, choose a method in **Radiography denoising**, then choose **Process dataset**. The default is None. Samples with repeated static exposures and reference frames are merged, raw outliers are replaced, transmission is normalized (including optional dose correction), normalized outliers are replaced, and the chosen denoiser runs before attenuation is calculated.

BM3D offers CPU and GPU implementations. Non-local means can retain repeated texture, wavelets suppress fine noise, total variation favors piecewise smooth regions, and bilateral filtering preserves edges. Availability reflects installed dependencies; unavailable methods show their reason in the method tooltip. GPU runtime checks happen inside the worker, so opening the workspace does not initialize CUDA.

Auto sigma estimates noise from transmission. Manual sigma is a standard deviation in actual transmission units; transmission is not assumed to occupy 0–1. Strength multiplies that estimate. Expert method parameters accept a `denoise_params` JSON object; explicitly supplied sigma/strength values override their ordinary controls. Unsupported method options fail validation before processing.

Review keeps **Transmission** as the original normalized result. **Denoised transmission** and **Denoising difference** (denoised minus original; After − Before) become available after denoising. Comparison starts off when a new reduction finishes. Enable **Compare** and choose a sample group and product independently for each side; for example, original transmission on the left and denoised transmission on the right. Attenuation uses the denoised transmission when enabled. Dose ROIs retain native detector coordinates even when the result is cropped.

Settings persist in the workspace and reduction checkpoints. Export scientific reduction opens a product selection dialog with original, denoised, difference and attenuation products. Denoised categories are enabled only when available. Tomography's existing denoising controls remain independent.

Dose correction can be enabled before the first reduction. Use **Draw open-beam ROI** to inspect full-resolution raw sample frames, then move the ROI outside the specimen. The frame slider browses every selected exposure; tomography crop, binning, stride and limits do not affect these radiography coordinates. Reduction requires a valid ROI when dose correction is enabled.

For repeated static exposures, merge first to improve counting statistics, then denoise the normalized merged transmission. White and dark references are merged and may receive the configured raw outlier replacement, but spatial denoising is not applied to these reference fields. ORNL BM3D stack processing handles independent image batches; it does not perform temporal or angular denoising across exposure frames. Start with Auto sigma, then use a measured manual sigma in transmission units when an independent noise estimate is available.

For this default workflow, with the merged and cleaned images denoted S, W, D:

$$T=(S-D)/(W-D),\qquad \widehat T=\mathcal D(T),\qquad A=-\ln\max(\widehat T,10^{-6}).$$

With independent reference/sample uncertainty, a first-order estimate is

$$\mathrm{Var}(T)\approx[\mathrm{Var}(S)+T^2\mathrm{Var}(W)+(T-1)^2\mathrm{Var}(D)]/(W-D)^2.$$

This explains why transmission noise varies across the detector, especially in
weak beam. One global Gaussian sigma is an approximation. For quantitative work,
use noise measurements from suitable flat regions or repeat-image differences,
check removed-signal plots for specimen detail, and retain the original result.
Spatial smoothing of references is a separate experiment: it changes a shared
denominator and can introduce common bias into every normalized image. Individual
frame denoising may be useful for time-dependent measurements; distinct times or
angles must not be merged as static repeats. Ordinary BM3D's 3D blocks are groups
of similar 2D patches, rather than a temporal exposure model.

The new stationary data are under
the iPod radiography dataset: 15 sample exposures, 15 whites,
and 15 darks. A native 4552×4552 end-to-end GPU BM3D test processed all 45 TIFFs,
retained original/denoised transmission, and saved a lossless checkpoint. On the
current L40S it took 118 seconds including reduction and checkpointing; GPU BM3D
took 36 seconds with auto sigma(T)=0.02607 and chunk_size=512. This validates
execution, not an optimal strength or a CPU/GPU speed ratio. Optional results
and a before/after/difference figure are in ignored
`runs/radiography-ipod-denoising-20261112/`.

The November 30 iPod comparison used the same cropped transmission and
manual sigma of 0.02607 for both GUI choices. Timings are the median of two
warm denoising calls after a first call, including GPU transfers. The CPU
used eight Rayon threads and the GPU used one L40S and its default chunk
size of 2048.

| Detector crop | BM3DORNL CPU | CuPy BM3D GPU |
| --- | ---: | ---: |
| 512 × 512 | 0.142 s | 0.288 s |
| 1024 × 1024 | 0.580 s | 1.123 s |
| 2048 × 2048 | 2.269 s | 4.509 s |

The first GPU call took 15.59 seconds including startup. The two implementations
produced different results at the same sigma.

Implementation references: [BM3DORNL](https://github.com/ornlneutronimaging/bm3dornl),
[Python GPU BM3D](https://pypi.org/project/bm3d-cupy/), and
[scikit-image restoration](https://scikit-image.org/docs/stable/api/skimage.restoration.html).

### Local CPU BM3D memory on macOS

With the matching Neutron Imaging Tools memory policy, **View → Resource budget**
sets the ceiling for CPU BM3D estimates, capped at 80% of physical RAM. The
stage deducts tracked resident input arrays. macOS may reclaim memory, compress
pages or swap to disk, so the run can slow down. This estimate does not enforce
a hard process limit. Earlier processing steps, other denoisers, Linux, Slurm
and older Tools builds keep their available-memory checks.
