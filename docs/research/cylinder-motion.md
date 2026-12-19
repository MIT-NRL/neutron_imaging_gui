# Lateral motion of cylindrical samples

In Geometry, choose **Track cylinder**. Drag the blue guides to the first and exclusive last column
surrounding a high-contrast cylindrical wall in prepared projection zero, then place the three yellow guides on rows
where both edges stay visible. Coordinates are zero-based and include crop and binning.
Use a band away from the detector borders and avoid parts that rotate in front of the wall.
The tracker needs ordered angles covering at least 180 degrees. Reconstruct rows outside
the tracking bands as well. Disable correction to compare with the original.

This is an experimental horizontal translation model. It assumes one common shift for
every row in a view. Different motion at the top and bottom, pitch, angular errors,
nonrigid motion and independent supports can all leave artifacts. Matching the cylinder
can mask genuine deviations from roundness. Do not use the result alone for dimensional
metrology. Check independent features, the raw projections and the fitted shifts.

## Calculation

The tracker reads seven-row strips from the native attenuation cache and averages each
strip. A Gaussian derivative approximation emphasizes edges. OpenCV correlates each
view against the first template with normalized cross-correlation and a three-point
quadratic peak refinement. The search margin is bounded by one sixth of detector width
and the available detector area. Weak peaks, boundary hits and large jumps fail explicitly.

For measured horizontal displacement d relative to the first view, fit

    d(theta) = c + a cos(theta) + b sin(theta) + residual(theta)

using angles relative to the first view. The mean displacement at 0 and 180 degrees
anchors c. Least squares estimates a and b. Applying the negative residual preserves
the ordinary first harmonic of an off-axis feature. This cannot distinguish first-harmonic
motion from eccentricity. The fit is independent of the reconstruction engine.

The GUI saves the actual per-view shifts in geometry.motion_shift_px. The matching
NeutronImagingTools workflow changes are required on both local and cluster workers.
The runner shifts transmission with OpenCV linear interpolation, fills uncovered pixels
with unit transmission, then runs optional roll resampling and the existing clipped
negative log. It caches this stack separately by geometry, leaving prepared data
unchanged. Existing LEAP previews and volumes and TomoPy slice trials consume this
stack. A TomoCuPy adapter should read the same attenuation and angle arrays, bypass
normalization and log, and verify its center convention, units and rotation direction
against a phantom before enabling it. The current runner has no TomoCuPy execution
adapter. Reuse the same geometry for previews and volumes to reuse the shifted cache.

## Full rigid alignment

For a general rigid sample, use [Fit 3D motion](rigid-alignment.md).
You can initialize the five-parameter solver from this tracker or start directly
from the prepared attenuation. A cylinder is only required for the tracker.
