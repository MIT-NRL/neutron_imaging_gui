from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from neutron_imaging_gui.processing import ReductionConfig, run_reduction, _preflight_reduction_memory
from neutron_imaging_gui.exporting import image_export_metadata


@pytest.fixture
def acquisition(tmp_path):
    dark = np.arange(80, dtype=np.float32).reshape(8, 10)
    white = dark + 100 + np.arange(10, dtype=np.float32)
    sample = dark + (white - dark) * 0.5
    paths = []
    for name, array in [('white', white), ('dark', dark), ('sample', sample)]:
        path = tmp_path / f'{name}_0000.tif'
        tifffile.imwrite(path, array)
        paths.append(str(path))
    return ReductionConfig((paths[0],), (paths[1],), (paths[2],),
                           gamma_filter=False, merge_method='mean'), (white, dark, sample)


def test_crop_all_roles_and_native_roi(acquisition):
    config, arrays = acquisition
    config = replace(config, crop=(2, 7, 3, 9), dose_normalization=True,
                     dose_roi=(1, 1, 5, 4), dose_statistic='mean')
    result = run_reduction(config)
    product = next(iter(result.products.values()))
    for actual, native in zip((result.white, result.dark, product.combined), arrays):
        np.testing.assert_array_equal(actual, native[2:7, 3:9])
    np.testing.assert_allclose(product.transmission, 1)
    assert product.dose_scale == pytest.approx(0.5)
    assert product.normalization_diagnostics['dose_roi_valid_pixel_count'] == 9
    assert product.normalization_diagnostics['dose_roi_pixel_count'] == 9
    assert product.normalization_diagnostics['dose_roi_used_native'] == [3, 2, 3, 3]
    manifest = result.source_manifest
    assert manifest['processing']['crop'] == [2, 7, 3, 9]
    assert manifest['processing']['dose_roi'] == [1, 1, 5, 4]
    assert next(iter(manifest['products'].values()))['shape'] == [5, 6]
    metadata = image_export_metadata(manifest, 'sample_transmission', product.transmission,
                                     crop_bounds=(1, 1, 2, 2))
    assert metadata['source_crop'] == [2, 7, 3, 9]
    assert metadata['native_pixel_origin_xy'] == [4, 3]


@pytest.mark.parametrize('changes', [dict(crop=(0, 9, 0, 10)),
    dict(crop=(2, 7, 3, 9), dose_normalization=True, dose_roi=(0, 0, 1, 1)),
    dict(crop=(0, 0, 0, 4)), dict(crop=(0, 4.5, 0, 4))])
def test_invalid_crop_or_roi_before_decode(acquisition, changes):
    config, _ = acquisition
    with patch('neutron_imaging_gui.processing.load_image') as decode:
        with pytest.raises(ValueError):
            run_reduction(replace(config, **changes))
        decode.assert_not_called()


def test_memory_plan_uses_crop(acquisition):
    config, _ = acquisition
    full = _preflight_reduction_memory(config)
    cropped = _preflight_reduction_memory(replace(config, crop=(0, 4, 0, 5)))
    assert cropped['estimated_peak_memory_bytes'] * 4 == full['estimated_peak_memory_bytes']


def test_cropped_compressed_tiff_accounts_for_full_decode_before_reading(tmp_path):
    source = tmp_path / 'large_compressed.tif'
    tifffile.imwrite(source, np.zeros((1024, 1024), dtype=np.uint16), compression='deflate')
    config = ReductionConfig((), (), (str(source),), normalize=False, crop=(0, 8, 0, 8),
                             max_memory_mb=1, gamma_filter=False, merge_method='mean')
    with patch('neutron_imaging_gui.processing.load_image') as decode:
        with pytest.raises(MemoryError, match='Images have not been decoded'):
            run_reduction(config)
        decode.assert_not_called()


def test_parallel_crop_matches_serial(acquisition):
    config, _ = acquisition
    config = replace(config, crop=(2, 7, 3, 9), dose_normalization=True,
                     dose_roi=(1, 1, 5, 4))
    serial = run_reduction(config)
    parallel = run_reduction(replace(config, use_multiprocessing=True, process_count=2))
    assert parallel.source_manifest['execution']['actual_process_count'] == 2
    np.testing.assert_array_equal(serial.white, parallel.white)
    np.testing.assert_array_equal(serial.dark, parallel.dark)
    for name in serial.products:
        np.testing.assert_array_equal(serial.products[name].transmission,
                                      parallel.products[name].transmission)


def test_crop_checkpoint_preserves_native_coordinates(acquisition, tmp_path):
    from neutron_imaging_gui.processing import save_reduction_checkpoint, load_reduction_checkpoint

    config, _ = acquisition
    result = run_reduction(replace(config, crop=(2, 7, 3, 9), dose_normalization=True,
                                   dose_roi=(1, 1, 5, 4)))
    restored = load_reduction_checkpoint(save_reduction_checkpoint(result, tmp_path / 'cropped'))
    assert restored.config.crop == (2, 7, 3, 9)
    assert restored.config.dose_roi == (1, 1, 5, 4)
    product = next(iter(restored.products.values()))
    assert product.normalization_diagnostics['dose_roi_used_native'] == [3, 2, 3, 3]
    np.testing.assert_array_equal(product.transmission, next(iter(result.products.values())).transmission)
