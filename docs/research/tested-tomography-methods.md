# Tested stripe and center methods

Checked on **2026-11-20** with the cluster's `tomopy` environment. The two experiments below use known ground truth. For real scans, compare the top, middle and bottom trial reconstructions before adopting an axis.

## Stripe removal on a known object

The clean reference was a 192 × 192 Shepp–Logan phantom projected at 180 one-degree angles. We converted its line integrals to transmission, then multiplied column 58 by 0.89 and columns 72–74 by 1.05 throughout the scan. Column 136 was multiplied by 0.90 for views 25–138. Each option ran through NIT's production `preprocess_projections` adapter. We computed ramp-filtered backprojection (FBP) from the negative logarithm of each result with identical geometry. Reconstruction error is relative to FBP of the clean transmission inside a radius of 80 pixels.

![Clean and striped sinograms, and reconstructed errors before and after correction, with RMSE for each method](../figures/rings-phantom.png)

The red/blue panels share a signed error range of −0.002 to +0.002. The dashed lines mark the uncorrected errors. ¹ The second Vo run uses large- and small-stripe filter widths of 21 and 7. Both BM3D runs use streak mode and `sigma_random=0.08`. All other options used their adapter defaults. The complete output includes error on both affected and unaffected detector samples. [Per-method results](../figures/rings-phantom.json)

| Option | Transmission RMSE | Reconstruction RMSE |
| --- | ---: | ---: |
| Uncorrected | 0.007842 | 0.000725 |
| Vo combined | 0.080945 | 0.002240 |
| Vo with widths 21 and 7 | 0.015034 | 0.000814 |
| Sorting | 0.006696 | 0.000415 |
| Fourier-wavelet | 0.007277 | 0.000431 |
| BM3D streak | 0.006849 | 0.000466 |
| BM3D multiscale | 0.010406 | 0.000474 |
| Fourier-SVD | 0.007842 | 0.000725 |

Sorting reduced reconstructed error by 43% for this mixed-stripe pattern. Default combined Vo altered the initially clean columns enough to exceed the uncorrected error. Narrower filters reduced this effect. Default Fourier-SVD returned the input unchanged. Detector width, dead pixels, count noise and actual specimen features can change these rankings. Compare the difference view and a reconstructed slice before committing to a filter.

A follow-up control ran combined Vo on the same phantom **before injecting any stripes**. With TomoPy's default 61- and 21-column windows, the clean-input reconstruction RMSE was 0.002236, almost identical to 0.002240 with the injected stripes. Only 834 of 34,560 transmission samples carried an injected defect. On those samples default Vo reduced transmission RMSE from 0.05048 to 0.02980, while introducing 0.08181 RMSE on the originally clean samples. Changing the windows to 21 and 7 gave clean/striped reconstruction RMSE of 0.000270/0.000814. Reducing them again to 9 and 3 gave 0.001243/0.001277. The GUI backend and direct TomoPy calls gave identical arrays in all six runs. These controls identify a strong interaction between the settings and this small, otherwise noiseless object. The reconstruction metric includes every image change inside the measurement disk, including changes to specimen structure. This experiment provides no ground-truth ranking for native neutron scans.

### Combining Vo with BM3DORNL

We ran the same projection adapter twice in sequence, in both orders, before the negative logarithm and FBP. The tomography GUI currently selects one ring method per preparation. Both BM3D choices here use streak mode with `sigma_random=0.08`. Multiscale also processes stripes at multiple widths. The noisy input is one Poisson realization with 4,000 expected counts at unit transmission. All reconstructions were compared to FBP of the original clean transmission in the same 80-pixel-radius disk.

| Method in execution order | Clean input | Injected stripes | Stripes + shot noise |
| --- | ---: | ---: | ---: |
| No correction | 0.000000 | 0.000725 | 0.001153 |
| Vo, windows 21 and 7 | 0.000270 | 0.000814 | 0.000940 |
| BM3D streak | 0.000446 | 0.000466 | 0.000526 |
| BM3D multiscale | 0.000272 | 0.000474 | 0.001025 |
| Vo → BM3D streak | 0.000483 | 0.000850 | 0.000565 |
| BM3D streak → Vo | 0.001676 | 0.001231 | 0.001082 |
| BM3D multiscale → Vo | 0.000388 | 0.000416 | 0.000966 |

The table reports reconstruction RMSE. Multiscale followed by narrow-window Vo reduced RMSE below either component alone on the injected stripes. Its higher clean-input error shows the cost to specimen detail. On the noisy input, plain BM3D streak had the lowest RMSE of these methods. The same trade-off appears when isolating circular structure: the RMS of the annular-mean residual for Vo on the striped phantom fell from 0.000449 uncorrected to 0.000236, even though its whole-image RMSE increased. This radial measure includes real circular structures that a filter changes. It complements inspection of fine features in the difference images.

![Signed reconstruction differences from clean FBP for Vo, BM3D and sequential combinations at identical display levels](../figures/vo-bm3d-chains.png)

The complete results include both processing orders, both BM3D modes and both Vo window pairs. Reproduce with `python docs/research/benchmark_geometry_and_stripes.py ring-chains`. The native iPod comparisons used individual filters and offer a visual check on experimental data without a clean reference. [All phantom measurements](../figures/vo-bm3d-chains.json)

## Learned rotation center

In **Tomography → Geometry**, first measure a working center and detector roll, then select **Learned center picker** and estimate again. The working center seeds a sweep of nine nearby FBP reconstructions. The geometry panel plots every candidate's model score and marks the current center. The numeric center is the highest-scoring candidate in zero-based prepared detector pixels. A peak on the edge prompts another sweep. You can adjust the result and compare reconstructions before adoption. The roll stays at its working value and the status labels it as retained.

The adapter uses the central detector row, averaging attenuation across the central two rows when the height is even. It selects up to 360 approximately uniform projections in acquisition order over one half turn, accounting for scans acquired in reverse. Widths above 1,024 are binned horizontally by the smallest integer factor that fits the limit. Candidates are one binned column apart, with a radius of four such columns. Both plot and result report the corresponding prepared-image coordinates. An incomplete half turn, irregular angular spacing, invalid transmission or a constant score curve raises a diagnostic. The estimate uses CPU inference, three sampled windows per candidate and seed 10.

![Three test objects and the model scores across a common nine-candidate search, with their independently specified centers](../figures/learned-center-sweeps.png)

All three parallel-beam phantoms used 544 columns and 180 angles. The starting center was always 272 px. We translated the projected sinogram by the separately assigned signed displacement and compared the estimator's pick to that known center. The test used the distributed checkpoint directly without fine-tuning. [All candidate scores and inference versions](../figures/learned-center-sweeps.json)

| Object | Displacement | True center | Pick | Absolute error |
| --- | ---: | ---: | ---: | ---: |
| Textured ellipses | +3.0 px | 275.0 px | 275.0 px | 0.0 px |
| Perforated disk | −2.5 px | 269.5 px | 275.0 px | 5.5 px |
| Low-texture disk | +1.5 px | 273.5 px | 274.0 px | 0.5 px |

The perforated disk produced an interior peak at the wrong center. A peak away from the sweep boundary therefore also needs an independent check. Half-pixel truths have a minimum possible error of 0.5 px on this sweep grid. The model's score measures preference among candidate reconstructions. Its calibration and typical error on neutron acquisitions remain open, pending independent, reviewed neutron centers across specimens and detectors.

A separate offscreen GUI check imported 90 synthetic TIFFs plus white and dark references, prepared a 160-column dataset, ran the actual estimator and froze the recipe. The GUI showed 81.000 px for a true center of 82 px, preserved a deliberately set +0.7500° roll and correctly displayed all nine scores. Moving the manual center moved the plot marker. Three TomoPy gridrec trial slices reconstructed successfully from the frozen numeric geometry after redirecting the model path to an empty location.

A read-only run on the prepared iPod neutron scan used 48 views from the first half turn. Starting from the multi-pair estimate of 143.4799 px and +0.3994° roll, the model selected 145.4799 px. The two nearest high scores were 0.1286 and 0.1241. This scan has no independently reviewed center, so the 2 px difference quantifies disagreement. [Measured iPod score curve](../figures/learned-ipod.json)

The three sweeps took 102 seconds combined using two CPU threads per inference on this allocation. The maximum reported single-process RSS was 1.84 GiB. The GUI requires a local budget of at least 3 GiB. Each measurement stores its reference row, source shape, selected projection indices, detector binning, sampled centers, scores, window size, seed, package versions and model checksum in `measured-geometry.json`. Reconstruction jobs read the explicit numeric geometry in their frozen recipe. Only the estimator needs access to weights.

## Upstream implementations and versions

| Component | Installed and exercised here | Upstream evidence |
| --- | --- | --- |
| TomoPy | 1.15.3, combined Vo stripes, phase/Vo geometry and reconstruction baselines | [Latest published release](https://github.com/tomopy/tomopy/releases/tag/1.15.3) |
| Algotom | 1.7.0, Fourier-wavelet stripe removal | [Latest published release](https://github.com/algotom/algotom/releases/tag/v1.7.0) |
| BM3DORNL | 0.12.1, Rust streak, multiscale and Fourier-SVD paths | [Release](https://github.com/ornlneutronimaging/bm3dornl/releases/tag/v0.12.1) and [2026 neutron imaging paper](https://joss.theoj.org/papers/10.21105/joss.11132) |
| LEAP | 1.26, parallel-beam geometry and reconstruction | [Latest published release](https://github.com/LLNL/LEAP/releases/tag/v1.26) |
| Argonne tomo-center | Current source commit `a233abb31b594f6be4199720f181f0b4b0d03430`; its package metadata reports 0.2.0 | [Pinned source](https://github.com/xray-imaging/tomo-center/tree/a233abb31b594f6be4199720f181f0b4b0d03430) and [author checkpoint](https://anl.box.com/s/k85a89kyplzd56hnjudw4ergt6ojfhoa) |

These release versions were the latest published by their respective projects at the check date. Development branches can contain additional changes. The tested stripe adapters cover the current GUI choices. ORNL also publishes a Rust tool for independent opposite-projection tilt/center measurements. Its latest inspected commit was `06dbd14077fc1aed00f5493954cab93b0da96a67`. It remains a candidate for a separate cross-check. [ORNL tilt/center source](https://github.com/ornlneutronimaging/rust_tilt_center_of_rotation/tree/06dbd14077fc1aed00f5493954cab93b0da96a67)

Yang et al. published an early CNN-based center calibration study in 2017. The newer 2026 Argonne preprint uses a DINOv2-based classifier to score candidate reconstructions. Its authors report subpixel mean absolute error on two synchrotron X-ray datasets. Our three phantom cases above include a substantially larger individual error. [2017 study](https://journals.iucr.org/s/issues/2017/02/00/vv5155/) and [2026 author preprint](https://arxiv.org/abs/2607.09916)

## Install the optional predictor on another GUI host

The model and a private Python package target have been installed for this cluster account in `~/.local/share/neutron-imaging-gui/tomo-center/`. The GUI also recognizes `NIG_TOMO_CENTER_DIR`. The author's checkpoint is 1,053,384,576 bytes. The worker verifies its SHA-256 on every run and uses PyTorch's weights-only loader.

To reproduce the tested environment, activate the GUI interpreter with PyTorch, Pillow, tifffile, SciPy and scikit-image installed. This allocation used PyTorch 2.10.0, NumPy 2.3.5 and einops 0.8.2. The upstream package declares `numpy<2`. The private target below installs its inference code and einops only. The exact tested inference path ran successfully with the GUI environment's NumPy 2.3.5. Training and other upstream entry points with this combination have not been validated.

```bash
model_dir="${NIG_TOMO_CENTER_DIR:-$HOME/.local/share/neutron-imaging-gui/tomo-center}"
mkdir -p "$model_dir/python"
python -m pip install --no-deps --target "$model_dir/python" 'einops==0.8.2' \
    'git+https://github.com/xray-imaging/tomo-center.git@a233abb31b594f6be4199720f181f0b4b0d03430'
curl --fail --location 'https://anl.box.com/shared/static/k85a89kyplzd56hnjudw4ergt6ojfhoa.pt' \
    --output "$model_dir/datav2_518_full_finetune_v2.pt"
(cd "$model_dir" && echo '0cb37f85a3921fdfeb329463702dbb2e09e0612d423e548f137902bea1c06163  datav2_518_full_finetune_v2.pt' | sha256sum --check)
```

To regenerate the figures and JSON measurements in the same GUI environment, run these commands from the GUI repository root:

```bash
python docs/research/benchmark_geometry_and_stripes.py rings
python docs/research/benchmark_geometry_and_stripes.py learned
```
