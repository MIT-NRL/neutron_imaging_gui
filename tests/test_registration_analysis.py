import threading

import cv2
import numpy as np
import pytest

from neutron_imaging_gui.registration import register
from neutron_imaging_gui.image_analysis import PixelBlocks, exposure_series, region_metrics
from neutron_imaging_gui.analysis_panel import measure
from neutron_imaging_gui.processing_resources import selection


def test_registration_rigid():
    white = cv2.GaussianBlur(np.random.default_rng(15).normal(size=(500,600)).astype("f"),(0,0),2)
    matrix = cv2.getRotationMatrix2D((299.5,249.5),.4,1)
    matrix[:,2] += [3,-5]
    sample = cv2.warpAffine(white,matrix,(600,500))
    settings = dict(method="patch",half=16,subpixel=True,smooth_sigma=1.,tilt=True)
    points = [(80,75),(415,400),(410,120),(120,480)]
    for method in ("patch", "grid"):
        aligned, info = register(white, sample, points, dict(settings,method=method))
        np.testing.assert_allclose(info["white_shift_yx_pixels"], [-5,3], atol=.2)
        assert abs(info["roll_degrees"]+.4)<.03
        assert np.std((sample-aligned)[20:-20,20:-20]) < .02
    with pytest.raises(ValueError):
        register(white,sample,points[:1],settings)
    with pytest.raises(ValueError):
        register(white*0,sample,points,settings)


def test_block_bounds_and_values():
    a = np.full((129,4552),100.,dtype=np.float32)
    b = a.copy()
    a[2,3], a[4,4], a[-1,-1] = 900,5,100.0001
    blocks = PixelBlocks((a,b),5,(10,20),(2,2))
    summary, rows = blocks.inspect(0,0)
    assert "2 changed" in summary and "both" in summary
    assert "x 26 y 14" in rows[0] and "Δ -800" in rows[0]
    assert "Δ +95" in rows[1]
    assert "Δ -" in blocks.inspect(910,25)[1][0]


def test_measurements_and_exposure():
    a = np.array([[1.,np.nan,3.,4.],[2.,np.nan,3.,5.]])
    rows,traces = measure((a,a),[[0,0,2,2],[2,0,2,2]],"X","sum")
    np.testing.assert_allclose(traces[0][1],[3,np.nan])
    assert rows[0]["valid"] == 2 and rows[0]["difference"] == -2.25
    assert region_metrics([1,1],[2,2])["cnr"] is None
    assert region_metrics([1,2],[0,0])["contrast_pct"] is None
    pairs = [(a[:,:1]+i,a[:,2:]) for i in range(5)]
    series = exposure_series(pairs,120,threading.Event())
    assert len(series)==31 and series[-1]["seconds"]==600
    assert selection((30,20,10),"Detector rows",0,2,4)==(list(range(30)),(2,4))
