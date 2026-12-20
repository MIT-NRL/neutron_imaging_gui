from neutron_imaging_tools.workflow import default_recipe
from neutron_imaging_gui.processing_resources import preparation_ram_estimate


def test_disk_cache_estimate_tracks_sampling_and_parallelism():
    recipe = default_recipe()
    recipe["input"].update(projection_files=["scan"] * 1800, white_files=["white"] * 15)
    native = (4472, 3552)
    recipe["preparation"]["outliers"]["enabled"] = True
    full = preparation_ram_estimate(recipe, native, 24)
    single = preparation_ram_estimate(recipe, native, 1)
    assert full["single_gib"] == single["suggested_gib"] < full["suggested_gib"]
    assert full["peak"] == "Raw outliers"
    recipe["loading"].update(binning=[2, 2], stride=2, max_projections=400)
    smaller = preparation_ram_estimate(recipe, native, 24)
    assert smaller["shape"] == (400, 2236, 1776)
    assert smaller["suggested_gib"] < full["suggested_gib"]


def test_stripes_use_all_selected_angles_and_bm3d_uses_one_frame():
    recipe = default_recipe()
    recipe["input"].update(projection_files=["scan"] * 1800, white_files=["white"])
    native = (4096, 4096)
    recipe["preparation"]["ring_method"] = "sorting"
    stripes = preparation_ram_estimate(recipe, native, 8)
    assert stripes["peak"] == "Stripes"
    recipe["loading"]["stride"] = 4
    assert preparation_ram_estimate(recipe, native, 8)["suggested_gib"] < stripes["suggested_gib"]
    recipe["preparation"].update(ring_method="none", denoise="bm3d_gpu")
    denoise = preparation_ram_estimate(recipe, native, 8)
    assert denoise["peak"] == "Denoise"
    assert denoise["single_gib"] == denoise["suggested_gib"]
