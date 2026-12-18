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
