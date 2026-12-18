"""Estimate lateral motion from a stable cylindrical feature in parallel-beam data."""

from concurrent.futures import CancelledError

import cv2
import numpy as np


def cylinder_shifts(projections, angles_deg, left, stop, rows, progress=None, cancel_event=None):
    """Track attenuation edges, preserving the first harmonic of physical rotation.

    Coordinates are zero-based prepared pixels. A conjugate pair anchors the
    constant term, which otherwise trades off against center of rotation.
    """
    count, height, width = projections.shape
    angles = np.unwrap(np.deg2rad(np.asarray(angles_deg, dtype=float)))
    if angles.shape != (count,) or count < 8 or not np.isfinite(angles).all():
        raise ValueError("Need at least eight projections with finite angles.")
    angles -= angles[0]
    if angles[-1] < 0:
        angles *= -1
    if np.any(np.diff(angles) <= 0) or angles[-1] < np.pi - 1e-6:
        raise ValueError("Motion tracking needs ordered views spanning at least 180°.")
    margin = min(left, width - stop, width // 6)
    if margin < 3 or stop - left < 12 or not rows or min(rows) < 3 or max(rows) >= height - 3:
        raise ValueError("Choose an interior cylinder band and rows with three pixels of margin.")
    offsets = np.empty(count)
    scores = np.empty(count)
    for i in range(count):
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError()
        profiles = np.stack([
            projections[i, y-3:y+4, left-margin:stop+margin].mean(axis=0) for y in rows
        ]).astype(np.float32)
        smooth = cv2.GaussianBlur(profiles, (11, 1), 1.5)
        gradient = np.gradient(smooth, axis=1)
        if not i:
            template = gradient[:, margin:-margin].copy()
        match = cv2.matchTemplate(gradient, template, cv2.TM_CCORR_NORMED).ravel()
        peak = int(match.argmax())
        if not 0 < peak < len(match)-1 or not np.isfinite(match[peak]) or match[peak] < 0.45:
            raise ValueError(f"Lost cylinder at view {i+1}. Choose a clearer band or disable motion.")
        a, b, c = match[peak-1:peak+2]
        if 2*b <= a+c:
            raise ValueError(f"Ambiguous cylinder match at view {i+1}.")
        offsets[i] = peak - margin + 0.5*(c-a)/(2*b-a-c)
        scores[i] = b
        if progress:
            progress((i+1)/count, f"Tracking cylinder · {i+1}/{count}")
    if np.max(np.abs(np.diff(offsets))) > max(4, (stop-left)*0.05):
        raise ValueError("Feature tracking jumped between views. Check the selected band.")
    basis = np.column_stack((np.cos(angles), np.sin(angles)))
    intercept = (offsets[0] + np.interp(np.pi, angles, offsets))/2
    coeff = np.linalg.lstsq(basis, offsets-intercept, rcond=None)[0]
    return intercept + basis @ coeff - offsets, float(scores.min())
