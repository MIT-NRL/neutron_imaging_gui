# Trying the dark workspace

Implemented 2026-11-11 after approval of the [design candidates](design/2026-11-11-dark-workspace/README.md).
The workspace now runs real processing, checkpoints, trials, and local/Slurm jobs.
See the [real workflow guide](real-workflows.md) for current behavior and limits.
The walkthrough below describes the explicitly selected `--demo` mode.

## Launch

From the repository root in an environment with the GUI dependencies:

```bash
python run_gui.py --demo
```

For the current cluster setup:

```bash
conda run --no-capture-output -n tomopy python run_gui.py --demo
```

Use the existing X11-forwarded interactive allocation; another GPU allocation is
not required. `--empty` starts a blank workspace, TIFF paths can be passed as
positional arguments, and `--project path/to/workspace.nig.json` restores saved
workspace metadata. `--classic` opens the existing processing interface directly.

## Suggested walkthrough

1. Start on **Tomography → Geometry**. Inspect the three actual, different demo
   depths labeled **Top**, **Middle**, and **Bottom**. Edit each z index and watch
   its matching height overlay on the projection. Percentages are measured from
   the top of this demo volume, alongside physical position.
2. Adjust center and detector roll. The illustrative misalignment changes with
   height. Toggle **Show uncorrected demo**, shared levels, or shared zoom. These
   synthetic previews demonstrate the interaction, not a real tilt estimator.
3. **Adopt geometry**, then **Create demo center sweep**. Trials retain geometry
   and the three selected heights. Select a trial to review all three slices;
   **Use selected trial** restores its geometry and method to the run settings.
4. Under **Prepare**, compare sinograms, projections, or signed differences.
   Change method settings and press **Preview demo method**. Save a named variant
   and compare it against the baseline. These arrays illustrate the workflow;
   the listed filtering algorithms are not executed yet.
5. Under **Run**, choose local/cluster, backend, method, and resource settings.
   **Simulate reconstruction** demonstrates progress, logs, stop-after-block,
   and resume. This never invokes Slurm or a reconstruction backend.
6. Under **Results**, use axial/sagittal/coronal sliders or click a slice to move
   linked crosshairs. These views use the synthetic volume generated in memory.
7. Switch to **Radiography → Review** for pan/zoom, image comparison, frame
   navigation, ROI profiles, histograms, gamma/levels, and draggable measurements.
   Dose ROI selection belongs in an appropriate open-beam region.
8. Save the workspace with **Ctrl+S**, reopen it with **Ctrl+O**, or use **Dataset**
   to add real TIFF images by projection/sample, white, and dark roles.

## Real data

Launch without `--demo` and use Dataset to import or reopen a scientific dataset.
Radiography, preprocessing, geometry trials, and LEAP jobs are implemented.
Consult the [real workflow guide](real-workflows.md); it supersedes the original
frontend-only limitations. Display gamma and levels still affect only the viewer.

## Layout and shortcuts

- Drag the separators to resize project, viewer, settings, and jobs panels.
- Use **View** to hide the project/settings panel, expand jobs, or reset layout.
- The last main splitter proportions are remembered between launches.
- **F** fits the current image views; individual image headers also provide Fit.
- **Ctrl+N** creates an empty workspace; **Ctrl+Shift+S** saves under another name.
- Advanced resources are collapsed by default. The context settings area scrolls
  when the window is short; the viewer retains the main area.

## Verification

The real workflow guide records current automated and real-data validation.
Approved mockups remain in docs/design. Optional local application captures are
stored in the ignored artifacts directory and are not required by the application.
