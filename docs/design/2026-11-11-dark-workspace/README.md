# Dark workspace design candidates

Prepared 2026-11-11 for design review. Status: **approved; interactive frontend
implemented**. The user selected a fully dark interface and requested simultaneous
top, middle, and bottom reconstruction slices in the geometry view. See the
[GUI preview guide](../../gui-preview.md).
These images show proposed layouts and simulated data, not implemented features
or actual reconstruction jobs. Raster mockups are visual references; typography,
precise values, and widget details will be finalized in the Qt implementation.

## Screens

| Screen | Purpose | Image |
| --- | --- | --- |
| 1. Radiography | Reference/sample navigation, normalization, ROI and display controls, linked image comparison | [Radiography mockup](01-radiography.png) |
| 2. Preprocessing | Compare methods from a shared saved parent, inspect sinograms and residuals, save a variant | [Preprocessing mockup](02-preprocessing.png) |
| 3. Geometry and trials | Inspect the adopted axis, row-band fit, center sweeps, and trial history | [Geometry mockup](03-geometry-and-trials.png) |
| 4. Reconstruction and results | Configure execution, inspect partial/complete volumes, and monitor jobs | [Reconstruction mockup](04-reconstruction-and-results.png) |

All four were generated separately using the built-in image-generation tool.
The [exact prompts](prompts.md) are saved for reproducibility and later edits.

## Shared layout

Use one application shell with Radiography and Tomography modes. Stage navigation
changes with the mode. A project tree on the left contains datasets, saved stages,
variants, geometry estimates, trials, and reconstructions. The center is the main
scientific viewer. A right inspector holds controls relevant to the current task.
A collapsible bottom drawer holds jobs and activity, retaining visible status
when closed.

Prefer resizable splitters and optional docks, with saved layout and a Reset
layout action. At smaller window sizes, collapse secondary panels while retaining
the current image, stage, and primary action. Remove the present rigid panel
widths as part of the redesign. Exact minimum sizes should follow tests on the
actual Qt widgets and X11 display, rather than being inferred from the images.
Qt documents central widgets, toolbars, docks, and automatic layout management
for this desktop pattern.
[Qt main windows](https://doc.qt.io/qt-6/mainwindow.html),
[Qt layouts](https://doc.qt.io/qt-6/layout.html).

Show common settings first and reveal advanced settings on demand. Keep current
dataset, parent stage, adopted geometry, and job state visible so users can
recognize context rather than remember it across pages. This applies progressive
disclosure and visible system-state principles to the scientific workflow.
[Progressive disclosure](https://www.nngroup.com/articles/progressive-disclosure/),
[recognition and recall](https://www.nngroup.com/articles/recognition-and-recall/).

## Visual language

The following colors are initial design tokens, to be contrast-tested in the
implemented controls. Generated raster shades are illustrative.

| Role | Starting color | Additional cue |
| --- | --- | --- |
| Application shell | `#161b22` | Stable structure |
| Panels | `#202730` | Thin borders and section headings |
| Image canvas | `#0c0f13` | Clear image boundaries |
| Main text | `#e8edf4` | Readable typography |
| Secondary text | `#a7b1c2` | Keep readable, not faint decorative text |
| Active selection / primary action | `#6aa5ff` | Underline, focus outline, or selected border |
| Saved / complete | `#65d7c0` | Check icon and explicit state label |
| ROI / review needed | `#f4bd61` | ROI outline or review icon with text |
| Alternative variant | `#c1a2ff` | Variant name / branch connection |
| Failure | `#ff7b86` | Error icon, explanation, and recovery action |

Use grayscale by default for radiographs and reconstructed slices. Offer useful
sequential maps for scalar data and a diverging map centered on zero for signed
differences. Avoid mixing categorical status colors with quantitative image
scales. Carbon distinguishes categorical and sequential color roles; that is a
useful basis for separating application state from measured data.
[Visualization palettes](https://carbondesignsystem.com/data-visualization/color-palettes/).

Pair colors with labels, icons, line styles, or shapes. Aim for at least 4.5:1
contrast for normal text and 3:1 for large text as a design benchmark, while also
testing disabled, selected, hover, and focus states. These WCAG references are
web guidance used here as practical accessibility targets for desktop controls,
not a claim of formal desktop conformance.
[Use of color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html),
[Text contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html).

Calculated sRGB contrasts for the starting tokens: main text on panel 12.80:1,
secondary text 6.96:1, blue 6.05:1, teal 8.63:1, amber 8.82:1, violet 7.09:1,
and failure red 6.05:1. Use shell-colored dark text on filled blue buttons
(6.95:1); near-white text on that blue would be only 2.12:1. These calculations
validate token pairs, not all pixels or states in the generated concept images.

## Section behavior

### Dataset and references

Support file/folder input, sample/reference roles, grouping, acquisition and angle
summaries, and clear invalid/missing-data states. The viewer previews selection
without starting processing. Keep raw inputs distinct from derived saved stages.

### Radiography and normalization

Retain grouping, white/dark merging, dose ROI, profiles, measurements, and export.
Separate display levels/gamma from scientific processing controls. Support linked
pan, zoom, and levels for comparisons; label image quantity and pixel calibration.

### Tomography preparation

Make enabled operations and their order visible. Selecting a method changes the
inspector and exposes only its relevant settings. Provide a preview action on a
small subset and a separate action to save a variant from the selected parent.
Show the compared parent, matched rows/views, residuals, and consistent levels.

### Geometry

Keep detector roll, out-of-plane pitch, and center conventions separate. Show an
axis overlay, fit residuals, pair disagreement, and center/tilt sweeps. Estimating
geometry and adopting it are distinct actions. Record whether correction is
modeled in reconstruction or resampled into projections.

### Trials

Provide named trial history, thumbnails, relevant parameters and metrics, linked
comparison, and explicit promotion of a compatible trial. Show which input stage
and geometry a trial used. Block promotion when those dependencies do not match.

### Run and jobs

Show local/cluster execution, backend/method, adopted geometry and volume scope.
Keep advanced resource settings collapsed. Display pending, running, interrupted,
failed, and complete states explicitly; expose logs and recovery actions. Backend
availability and implementation readiness must be visible. Preview images in
the mockups do not imply that partially reconstructed blocks always support all
orthogonal views; the real viewer must label unavailable regions.

### Results and export

Support orthogonal slice browsing, comparisons, profiles, physical units, result
provenance, and export. Separate quantitative data exports from presentation
images. Preserve viewer state when moving between stages.

## Implementation boundary after approval

The user authorizes changes in both `neutron_imaging_gui` and
`NeutronImagingTools`. The agreed order is visual approval, GUI implementation,
then backend configuration/integration.

The first GUI implementation should use explicit demo data and simulated job
states for new screens. It should deliver navigation, resizable panels, theme,
viewers, ROI interactions, comparisons, forms, and history/job states before
connecting new backend operations. Retain existing working processing through
adapters where practical. Clearly label any demo or unconnected action; never
report a simulated job as a real submission. New backend integration and changes
to NIT follow the approved UI work.

The user identifies this session as already running under:

```text
mit_normal_gpu -G 1 -c 10 --mem=20GB -t 300 --x11
```

Use the existing allocation for Qt preview/testing; do not submit a replacement
allocation merely to reproduce these resources. Image-generation service calls
do not use this allocation's GPU.

The active environment exports `SLURM_JOB_ID=28699546` and an X11 `DISPLAY`.
Individual resource variables were not exported; the resource profile above is
the user's description of this existing session.

## Scientific details to finalize in implementation

Generated plots, numeric values, and ROI positions are illustrative. A beam-dose
ROI must select an appropriate open-beam region, and validation should flag
sample overlap. Transmission is dimensionless; use calibrated units on profiles
and label arbitrary detector intensities separately. Display-only controls should
be visually separated from processing, with a clear statement that changing
levels or gamma does not change exported quantitative arrays.

## Review decisions

The user approved the shared layout and section treatments, with one change:
geometry validation shows slices from the top, middle, and bottom of the sample
together, each at an editable depth. Those views share levels and optional linked
zoom, and their positions are marked on the projection. The next review is of the
running frontend before connecting the new backend. Generated small text and
sample numeric values remain illustrative rather than a fixed specification.
