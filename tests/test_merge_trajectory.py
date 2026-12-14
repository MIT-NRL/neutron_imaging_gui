from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import pytest
import tifffile

from neutron_imaging_gui.merge_trajectory import merge_trajectory
from neutron_imaging_tools.workflow_runner import _read


def test_trajectory_uses_all_tiffs_and_matching_cropped_binned_detector_pixel(tmp_path):
    crop = (1, 7, 2, 10)
    bins = (2, 2)
    field = np.arange(80, dtype=np.float32).reshape(8, 10)
    starts = [13, 3, 20, 0]
    paths = [tmp_path / f"reference-{frame}.tif" for frame in range(len(starts))]
    for path, start in zip(paths, starts):
        tifffile.imwrite(path, field + start)
    merged = np.mean([_read(path, crop, bins) for path in paths], axis=0)
    calls = []

    def read_row(path, row):
        calls.append((path, row))
        return _read(path, crop, bins, (row, row + 1))[0]

    trace = merge_trajectory(paths, merged, pixel_yx=(0, 2), read_frame=read_row)
    # Prepared pixel (0, 2) averages native rows 1:3 and columns 6:8.
    base = field[1:3, 6:8].mean()
    np.testing.assert_array_equal(trace["counts"], base + np.asarray(starts))
    assert trace["merged_count"] == merged[0, 2]
    assert trace["frame_index"] == [1, 2, 3, 4]
    assert trace["pixel_yx"] == [0, 2]
    assert calls == [(path, 0) for path in paths]


def test_offline_reference_keeps_merged_count_and_missing_frames(tmp_path):
    paths = [tmp_path / f"offline-{frame}.tif" for frame in range(3)]
    trace = merge_trajectory(paths, np.full((4, 6), 110), read_frame=lambda path, row: _read(path, (0, 4, 0, 6), (1, 1), (row, row + 1))[0])
    assert trace["pixel_yx"] == [2, 3]
    assert trace["counts"] == [None, None, None]
    assert trace["missing_count"] == 3
    assert trace["merged_count"] == 110
    assert not trace["available"]


def test_trajectory_validates_coordinates_and_stops_between_exposures(tmp_path):
    event = Event()
    paths = [tmp_path / "first.tif", tmp_path / "second.tif"]
    calls = []

    def read(path, row):
        calls.append(path)
        event.set()
        return np.ones(4)

    with pytest.raises(ValueError, match="outside"):
        merge_trajectory(paths, np.ones((3, 4)), pixel_yx=(3, 0), read_frame=read)
    with pytest.raises(CancelledError):
        merge_trajectory(paths, np.ones((3, 4)), cancel_event=event, read_frame=read)
    assert calls == paths[:1]
