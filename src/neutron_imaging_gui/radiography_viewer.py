"""Shared display controls for the scientific radiography image panes."""

from .reconstruction_levels import ReconstructionLevelControls, ReconstructionLevels
from .view_navigation import LinkedImageViews


_QUANTITY = {
    "Raw detector image": "counts",
    "Merged counts": "counts",
    "White field": "counts",
    "Dark field": "counts",
    "Transmission": "transmission",
    "Denoised transmission": "transmission",
}
_DIFFERENCE = "Denoising difference"


class RadiographyViewer:
    """Share intensity scaling across comparable images and zoom across aligned grids."""

    def __init__(self, left, right):
        self.left = left
        self.right = right
        self.levels = ReconstructionLevels()
        self._left_levels = ReconstructionLevels()
        self._links = LinkedImageViews()
        self._linked = False
        self._grid_shape = None
        self._shared_levels = False
        self._signed = (False, False)
        self.active = False
        self.controls = ReconstructionLevelControls(self.levels, self.fit, editable=True)
        self.controls.colormap.setAccessibleName("Radiography colormap")
        self.controls.raw_toggle.setToolTip(
            "Use fixed intensity limits. Compare shares limits for matching quantities. "
            "For different quantities, the fixed limits apply to the right image."
        )
        self.levels.changed.connect(self.apply_display)

    def restore(self, display):
        state = display.get("radiography_levels")
        if state is None:
            state = {"limits": display.get("manual_levels"),
                     "colormap": display.get("colormap"), "gamma": display.get("gamma")}
            percentiles = (display.get("low"), display.get("high"))
            if percentiles != (0.5, 99.5):
                state["percentiles"] = percentiles
        self.levels.restore(state)
        if self.active:
            self._sample_images()

    def deactivate(self):
        self.active = False
        self.set_linked(False)
        self._grid_shape = None

    def set_images(self, left, right, *, compare, linked):
        left_image, left_title, left_kind = left
        right_image, right_title, right_kind = right
        if not self.active:
            self.right.view_box.setXLink(None)
            self.right.view_box.setYLink(None)
        same_grid = compare and left_image.shape == right_image.shape
        if not (linked and same_grid) or left_image.shape != self._grid_shape:
            self.set_linked(False)
        self.active = True
        self._shared_levels = (
            compare
            and _QUANTITY.get(left_kind, left_kind) == _QUANTITY.get(right_kind, right_kind)
        )
        self._signed = (left_kind == _DIFFERENCE, right_kind == _DIFFERENCE)
        with self._links.updating_images():
            self.left.setVisible(compare)
            self.left.set_image(left_image, title=left_title)
            self.right.set_image(right_image, title=right_title)
            self._sample_images()
        self.set_linked(linked and same_grid)

    def _sample_images(self):
        left = None if self.left.isHidden() else self.left.image
        if not self._shared_levels and left is not None:
            self._left_levels.set_images((left,))
        self.levels.set_images((left, self.right.image) if self._shared_levels else (self.right.image,))

    def set_linked(self, enabled):
        left, right = self.left.image, self.right.image
        enabled = bool(enabled and left is not None and right is not None and left.shape == right.shape)
        shape = left.shape if enabled else None
        if shape != self._grid_shape:
            self._links.reset()
            self._grid_shape = shape
        if enabled == self._linked:
            return
        self._linked = enabled
        if enabled:
            self._links.add(self.right)
            self._links.add(self.left)
            with self._links.updating_images():
                pass
        else:
            self._links.remove(self.right)
            self._links.remove(self.left)

    def apply_display(self):
        if not self.active:
            return
        for index, canvas in enumerate((self.left, self.right)):
            if canvas.image is None or canvas.isHidden():
                continue
            canvas.set_display(**self.display_for_side(index))

    def display_for_side(self, index):
        levels = self.levels
        if index == 0 and not self._shared_levels:
            self._left_levels.set_percentiles(*levels.percentiles)
            levels = self._left_levels
        low, high = levels.limits
        if self._signed[index] and not levels.raw:
            bound = max(abs(low), abs(high))
            low, high = -bound, bound
        return {"colormap": self.levels.colormap, "gamma": self.levels.gamma, "levels": (low, high)}

    def fit(self):
        if self._linked:
            self.right.fit()
        else:
            for canvas in (self.left, self.right):
                if not canvas.isHidden():
                    canvas.fit()
