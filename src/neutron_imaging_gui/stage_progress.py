"""Stage timing for the live status and Jobs progress bars."""

import re
import time
from datetime import datetime

from qtpy import QtCore, QtWidgets


# The overall fraction includes cached steps and arbitrary stage weights.
# Only use completed work counters, never file paths or block-local iterations.
_COUNT = re.compile(
    r"(?P<stage>Denoising projection|Saving prepared projection|Filtered raw projection|"
    r"Filtered transmission|Flat corrected|Normalized|Ring correction|Postprocessing slice|"
    r"Attenuation conversion|Deskewing and calculating attenuation|Reconstructed) "
    r"(?P<done>[0-9]+)/(?P<total>[0-9]+)\b"
)
_BLOCK = re.compile(r"Ring correction rows [0-9]+[–-][0-9]+/([0-9]+)\b")


class StageProgressBar(QtWidgets.QProgressBar):
    """Estimate from the first completed unit, excluding setup and cache reads."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._note = ""
        self._key = None
        self._deadline = None

    def clear_timing(self, note=""):
        self._note = note
        self._key = self._deadline = None
        self.setToolTip(note)

    def report(self, message, *, fraction=None, source=None, note=""):
        self._note = note
        match = _COUNT.match(message)
        if match:
            stage, done, total = match["stage"], int(match["done"]), int(match["total"])
        elif fraction is not None and message.startswith("BM4D preview"):
            # The message names the next block. The fraction counts finished blocks.
            stage, done, total = "BM4D preview", fraction, 1
        elif fraction is not None and message.startswith(("Slices ", "Reconstructed slices ")):
            # Full reconstruction reports a cumulative fraction through the last
            # slab. Estimate its slope only after entering the slice loop.
            stage, done, total = "Reconstruction", fraction, 1
        else:
            # Stripe batches announce the next range before reporting rows.
            block = _BLOCK.match(message)
            if not block or self._key != (source, "Ring correction", int(block[1])):
                self.clear_timing(note)
            else:
                self._refresh_tip()
            return
        if not 0 < done < total:
            self.clear_timing(note)
            return
        key = (source, stage, total)
        now = time.monotonic()
        if key != self._key or done < self._last:
            self._key = key
            self._first = self._last = done
            self._start = now
            self._deadline = None
        elif done > self._last:
            self._last = done
            elapsed = now - self._start
            if elapsed >= 1:
                self._deadline = now + elapsed * (total - done) / (done - self._first)
        self._refresh_tip(now)

    def _refresh_tip(self, now=None):
        text = "Estimating time remaining for this stage…"
        if now is None:
            now = time.monotonic()
        if self._deadline is not None and self._deadline > now:
            seconds = self._deadline - now
            hours, minutes = divmod(round(seconds / 60), 60)
            if hours:
                duration = f"{hours} h {minutes} min"
            elif seconds >= 60:
                duration = f"{minutes} min"
            else:
                duration = f"{max(1, round(seconds))} s"
            wall = time.time()
            finish = datetime.fromtimestamp(wall + seconds).astimezone()
            fmt = "%I:%M %p %Z" if finish.date() == datetime.fromtimestamp(wall).date() else "%b %d, %I:%M %p %Z"
            text = (f"Time remaining in this stage: about {duration}\n"
                    f"Estimated completion: {finish.strftime(fmt)}")
        self.setToolTip(text + ("\n" + self._note if self._note else ""))

    def event(self, event):
        if event.type() == QtCore.QEvent.ToolTip and self._key is not None:
            self._refresh_tip()
        return super().event(event)
