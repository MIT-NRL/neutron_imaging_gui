import numpy as np
import pytest

from neutron_imaging_gui.cylinder_motion import cylinder_shifts


def test_horizontal_motion_preserves_rotation():
    angles = np.linspace(0, 180, 121)
    t = np.deg2rad(angles)
    # The perturbation vanishes at opposite views and is orthogonal to rotation.
    drift = 3 * np.sin(3*t)
    center = 90 + 9*np.cos(t) - 4*np.sin(t) + drift
    x = np.arange(180) - center[:, None]
    data = np.exp(-((np.abs(x)-15)/3)**2)
    projections = np.broadcast_to(data[:, None, :], (len(t), 16, 180))
    dx, score = cylinder_shifts(projections, angles, 73, 125, [7])
    np.testing.assert_allclose(dx, -drift, atol=0.08)
    assert score > 0.95


def test_rejects_incomplete_scans_and_missing_edges():
    data = np.zeros((20, 16, 180))
    with pytest.raises(ValueError, match="180"):
        cylinder_shifts(data, np.arange(20), 73, 125, [7])
    with pytest.raises(ValueError, match="Lost cylinder"):
        cylinder_shifts(data, np.linspace(180, 0, 20), 73, 125, [7])
