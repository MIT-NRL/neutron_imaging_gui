from dataclasses import replace

import numpy as np
import pytest
import tifffile

from neutron_imaging_gui.dose_trend import preview_dose
from neutron_imaging_gui.processing import DoseRegionError, ReductionConfig


def _config(tmp_path):
    def write(name, value, pv=None):
        path = tmp_path / name
        a = np.full((30, 30), value, np.float32)
        if name != "white.tif":
            a[12:18, 12:18] = 50
        tags = [(65070, "s", 0, f"ReactorPower:{pv}", False)] if pv else []
        tifffile.imwrite(path, a, extratags=tags, metadata={"ReactorPowerThm": "5.3 MW", "Power": 12})
        return str(path)

    return ReductionConfig(
        white_files=(write("white.tif", 100),), dark_files=(),
        sample_files=(write("a_0001.tif", 80, 5), write("a_0002.tif", 80, 6), write("b.tif", 90)),
        crop=(2, 24, 3, 26), merge_method="mean", gamma_filter=False,
        dose_normalization=True, dose_roi=(4, 4, 4, 4),
    )


def test_power_detection_with_multiple_fields_and_reused_id(tmp_path):
    from neutron_imaging_gui.dose_trend import read_power

    path = tmp_path / "frame.tif"
    tifffile.imwrite(
        path, np.ones((4, 4), np.uint16),
        description="Motor:90; Reactor Thermal Power:5.45 MW; Gain:300",
        extratags=[(65036, "s", 0, "ScintillatorThickness:20", False)],
    )
    assert read_power(path) == {"Reactor Thermal Power (MW)": 5.45}
    assert read_power(path, "TIFF[65036] ReactorPowerThm") == {}


def test_dose_channel_override_and_missing_field(tmp_path):
    config = replace(_config(tmp_path), dose_channel="TIFF[270] Power")
    _, trend = preview_dose(config, "a", {})
    assert set(trend.power) == {"Power"}
    np.testing.assert_allclose(trend.power["Power"], 12)
    np.testing.assert_allclose(trend.after, 1)
    config = replace(config, dose_channel="TIFF[65070] OtherField")
    _, missing = preview_dose(config, "a", {}, trend)
    assert not missing.power


def test_dose_trend_native_shared_override_and_power(tmp_path):
    config = _config(tmp_path)
    cache = {}
    _, trend = preview_dose(config, "a", cache)
    assert trend.groups == ("a", "b")
    np.testing.assert_allclose(trend.before, [.8, .9])
    np.testing.assert_allclose(trend.after, 1)
    assert set(trend.power) == {"ReactorPower", "ReactorPowerThm (MW)"}
    np.testing.assert_allclose(trend.power["ReactorPower"], [5.5, np.nan])
    np.testing.assert_allclose(trend.power["ReactorPowerThm (MW)"], 5.3)
    assert preview_dose(config, "b", cache, trend)[1] is trend
    config = replace(config, dose_rois={"b": (12, 12, 4, 4)})
    _, updated = preview_dose(config, "b", cache, trend)
    np.testing.assert_allclose(updated.before, [.8, .5])
    np.testing.assert_allclose(updated.after, 1)
    _, disabled = preview_dose(replace(config, dose_normalization=False), "a", cache, updated)
    np.testing.assert_allclose(disabled.before, updated.before)
    assert disabled.after is None


def test_dose_trend_bad_roi_keeps_preview_editable_and_blocks_advance(tmp_path):
    config = replace(_config(tmp_path), dose_rois={"b": (25, 25, 3, 3)})
    cache = {}
    result, trend = preview_dose(config, "b", cache)
    assert set(trend.errors) == {"b"}
    assert np.isnan(trend.after[1])
    assert result.before is not None
    with pytest.raises(DoseRegionError, match="b:"):
        preview_dose(config, "b", cache, trend, advance=True)
