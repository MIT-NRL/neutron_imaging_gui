# Detector crop

In **Tomography → Prepare** or **Radiography → Process**, choose **Detector crop…** beside the open-beam dose ROI controls. Enable the crop, then adjust the four **X/Y minimum/maximum** sliders or numeric controls. The two vertical and two horizontal yellow lines bound the retained detector region. Disable the checkbox to use the full detector.

Coordinates are native detector pixels, before binning: minima are included and maxima are excluded. For example, Y 10–110 and X 20–220 retain 100 rows and 200 columns. The projection preview always shows the full, unbinned detector.

Scrub the projection slider through the acquisition to check that the sample stays inside the lines at every angle. This slider includes **every source projection**, even when preparation uses a projection stride or maximum projection count. Image reads run in the background; rapid scrubbing displays the latest requested frame. Choose **OK** to apply the crop or **Cancel** to retain the previous settings.

The open-beam dose ROI uses the cropped, binned image shown by **Draw open-beam ROI…**. Changing the crop preserves its native detector footprint where possible, clips it to the retained crop, and remaps it to fully retained binned pixels. If the crop excludes the whole ROI, draw a new open-beam ROI before preparing with dose normalization. Changing binning requires drawing a new ROI. Keep the dose ROI outside the specimen across the projection sequence.

Cropping creates a changed tomography preparation configuration; prepare again before reconstructing. Crop settings and the dose ROI coordinate state are saved with the workspace.

Radiography has its own crop setting, independent of tomography. Cropping applies
to samples, white fields, and dark fields before merging, without downsampling.
The radiography dose ROI editor shows the full native detector and allows
scrubbing every source exposure. ROIs keep their original detector coordinates;
processing clips them to the crop and rejects a completely excluded ROI. The
processed viewer draws the retained ROI in cropped image coordinates. Changing
the crop requires running reduction again; the current result retains the crop
with which it was calculated. Checkpoints and export metadata retain that crop
and the native detector origin.
