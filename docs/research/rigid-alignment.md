# Rigid parallel-beam alignment

Use matching NeutronImagingTools (NIT) and neutron_imaging_gui checkouts. NIT
owns the solver, pose validation, registration and reconstruction geometry.
Install its fast extra for Numba. The GUI controls fitting and stores the result
in the workspace and scientific recipe. Cluster workers also need the updated
NIT code to interpret these recipes.

## Workflow

1. Prepare the scan and check the rotation center and detector roll in Geometry.
2. Choose **Fit 3D rigid motion**. All views and the full detector extent are
   downsampled to fit the requested grid. The three preview rows do not restrict
   the fit. Disable centroid initialization for truncated objects or a dominant
   stationary background. It estimates horizontal deviations from the expected
   sinusoidal first moment of the attenuation.
3. Inspect the pose curves. Limits apply around the starting poses, including
   any centroid or prior correction. A large number of hits can indicate an
   overly tight bound, artifacts or a poor starting geometry. The default
   rotation limit is conservative. Check the acquisition before increasing it.
4. Reconstruct rows through distinct features and compare against an unaligned
   trial. Use **Inspect or refine rigid motion** to start another pass at a
   larger grid if needed. Increasing the grid increases CPU and memory use.
   For weakly textured objects, several poses may produce similar projections.
5. Adopt the geometry after reviewing it. Check the method and slab plan
   before starting a new reconstruction. Existing results remain unchanged.
   Disable the fit to return to the original geometry. Editing center or roll
   invalidates the alignment.

## Refinement and diagnostics

The GUI starts with 12 cycles divided across 64 and 96 pixel grids.
Larger final grids can add 160 and 256 pixel stages before the final pass
(up to 384 pixels). Each grid starts a fresh volume with poses from the
preceding grid. Limits remain anchored to the start of the complete fit.
Large grids can take substantial CPU time and RAM.

Adaptive mode stops inner volume updates when weighted residuals rise.
It ends a grid after three consecutive cycles with relative cost change
below 0.0001 and RMS pose change below 0.002 grid pixels. Each grid retains
the lowest cost poses encountered. Convergence shows cost relative to the
start of each grid. Pose change scales rotations by half the detector width.
Many views at a limit warrant checking the curves and reconstructed features
before adopting. More iterations alone cannot move a fit beyond a bound.

### Constraints and artifacts

These options start at zero. Compare one change at a time.

- Motion smoothing penalizes second differences in acquisition order.
  Leave off for abrupt motion or irregular time intervals.
- Detector bias estimates a shared column offset from the weighted
  projection residual. Only high spatial frequencies on the fitting grid
  are retained. The estimate is capped at 0.05 attenuation units and
  applied to transmission before image registration. This experimental
  model cannot recover features already erased by stripe removal.
- Cylinder wall weight blends a shared radial profile into selected bands
  of the fitting volume. Enter X and Y offsets from the uncropped slice
  center, band half-width, then one or more wall radii in prepared pixels.
  The solver samples nine heights to estimate a straight common axis and
  refine radii. Bands too narrow for coarse grids are skipped there.
  This assumes continuous coaxial walls of similar thickness along their
  height. Leave off when measuring deformation or varying wall thickness.

For dark displaced outlines, use **Set B to Sorting · 7 px** in Stripe
preview, then **Run preview**. This only changes candidate B. Inspect
several rows before applying B and preparing the new branch. The stripe
preview uses center and roll. Verify the final result in Geometry with
the full pose fit.

## Constrain motion with a cylinder

Choose **Track cylinder motion** before fitting. Select the same cylindrical
wall in three rows with clear edges. Then open **Fit 3D rigid motion** and
enable **Keep X close to the tracked cylinder**. The default tolerance of
0.5 prepared pixel bounds horizontal displacement around the measured track
at every iteration. Zero locks X. The general translation limit also applies.
Leaving the constraint off allows the track to serve only as a starting point.

The fit retains the track for subsequent refinement. The constraint applies
to the shared lateral displacement only. Other structures can have any shape.
The solver does not impose circular cross sections or a known radius. Verify
features outside the tracking rows before adopting, especially if the wall
is tilted, obscured or changing shape.

## Model and interpretation

This implements the alternating reconstruction and pose estimation approach of
[Optics Express, DOI 10.1364/OE.443248](https://doi.org/10.1364/OE.443248).
Each view has two detector translations, a scan angle correction, pitch about
the detector column direction and an in-plane roll. Translation along a
parallel ray is unobservable. Positive displacement moves observed features
right or down. The CSV uses prepared detector pixels and degrees.

NIT uses a trilinear ray projector, its matched transpose and analytic pose
derivatives compiled for parallel CPU execution with Numba. Volume steps use
nonnegative FISTA with an approximate 3D total variation proximal step.
Bounded L-BFGS-B minimizes the weighted projection residual over the poses.
The reduced grid, edge taper, optional initializer, iteration counts and
numerical implementation are engineering choices. The recovered poses are
relative estimates. This is an independent implementation without a direct
benchmark against the authors' software.

## Reconstruction

A new checkpoint combines image translation and roll in one resampling of
transmission before the negative logarithm. Exposed pixels receive open beam.
Angles include the fitted increment. The original prepared checkpoint remains
available. Large shifts can remove measured edges. Rigid alignment cannot
model bending, motion within a single exposure or independent components.

* LEAP uses nominal-angle filtering and backprojection with per-view rotated
  source and detector frames. This is approximate FBP for small perturbations.
  The iterative methods use the transformed geometry too. Slabs include extra
  detector rows for pitch.
* TomoPy slice trials use registered data with corrected angles. Refit with
  pitch disabled, since tilted rays cross detector rows.
* For external TomoCuPy use **Export TomoCuPy HDF5** with pitch disabled
  and h5py installed. The exchange group contains float transmission,
  unit white, zero dark and corrected theta in degrees. Apply minus log once.
  Set the center explicitly using the target program's pixel convention.
  The group records center_zero_based_px and pixel_height_over_width.
  Check angular sampling assumptions, especially for Fourier methods.
  This export does not launch TomoCuPy.
