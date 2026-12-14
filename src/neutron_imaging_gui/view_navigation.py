"""Consistent double-click view-all behavior for interactive scientific views."""

from __future__ import annotations

from contextlib import contextmanager

from qtpy import QtCore


class _ViewAllFilter(QtCore.QObject):
    def __init__(self, target, callback):
        super().__init__(target)
        self.callback = callback

    def eventFilter(self, watched, event):
        if (
            event.type() == QtCore.QEvent.MouseButtonDblClick
            and event.button() == QtCore.Qt.LeftButton
        ):
            self.callback()
            event.accept()
            return True
        return False


def install_view_all(widget, callback=None):
    """Fit a full image or autorange a plot on a left double-click.

    A viewport filter also works over ROI handles and graphics items that would
    otherwise consume the scene event. Installing again replaces the callback.
    """
    target = widget.viewport() if hasattr(widget, "viewport") else widget
    if callback is None:
        callback = lambda: widget.getViewBox().autoRange(padding=0.03)
    current = getattr(target, "_view_all_filter", None)
    if current is None:
        current = _ViewAllFilter(target, callback)
        target.installEventFilter(current)
        target._view_all_filter = current
    else:
        current.callback = callback
    return current


class LinkedImageViews:
    """Share one image-space rectangle while retaining each pane's pixel aspect."""

    def __init__(self):
        self._canvases = {}
        self._rect = None
        self._updating = False

    def add(self, canvas):
        self._canvases[canvas.view_box] = canvas
        canvas.view_box.sigStateChanged.connect(self._range_changed)

    def remove(self, canvas):
        view = canvas.view_box
        view.sigStateChanged.disconnect(self._range_changed)
        del self._canvases[view]

    def reset(self):
        self._rect = None

    @contextmanager
    def updating_images(self):
        # Loading an image may fit that pane. Keep the shared range until all
        # the new images are in place.
        previous = self._updating
        self._updating = True
        try:
            yield
        finally:
            self._updating = previous
            if not previous:
                self._sync()

    def _range_changed(self, view):
        if self._updating or self._canvases[view].image is None:
            return
        rect = view.targetRect()
        if rect != self._rect:
            self._rect = rect
            self._sync()

    def _sync(self):
        loaded = [view for view, canvas in self._canvases.items() if canvas.image is not None]
        if not loaded:
            return
        if self._rect is None:
            self._rect = loaded[0].targetRect()
        self._updating = True
        try:
            for view in loaded:
                if view.targetRect() != self._rect:
                    view.setRange(rect=self._rect, padding=0)
        finally:
            self._updating = False


def fit_matplotlib(canvas):
    for axis in canvas.figure.axes:
        if axis.get_label() != "<colorbar>":
            axis.relim()
            axis.autoscale(enable=True, axis="both")
    canvas.draw_idle()
