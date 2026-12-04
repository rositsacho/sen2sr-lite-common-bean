import numpy as np
from affine import Affine
from src.super_resolution import (
    to_physical_reflectance,
    physical_to_model_input,
    model_output_to_physical,
    output_profile,
    mask_invalid_output,
    extract_patch,
)


def test_reflectance_conversion():
    dn = np.full((4, 2, 2), 3000)
    result = to_physical_reflectance(dn, 0.0001, -0.1)
    np.testing.assert_allclose(result, 0.2, atol=1e-6)


def test_normalization_roundtrip():
    physical = np.full((4, 2, 2), 0.2)
    normalized = physical_to_model_input(physical, -0.1)
    np.testing.assert_allclose(normalized, 0.3, atol=1e-6)
    restored = model_output_to_physical(normalized, -0.1)
    np.testing.assert_allclose(restored, physical, atol=1e-6)


def test_output_resolution():
    profile = {
        "width": 128,
        "height": 128,
        "crs": "EPSG:32635",
        "transform": Affine(10, 0, 1000, 0, -10, 2000),
    }
    result = output_profile(profile, 4)
    assert result["width"] == 512
    assert result["height"] == 512
    assert result["transform"].a == 2.5
    assert result["transform"].e == -2.5
    assert result["transform"].c == 1000
    assert result["transform"].f == 2000


def test_invalid_pixel_mask():
    output = np.ones((4, 8, 8), dtype=np.float32)
    mask = np.array([[True, False], [True, True]])
    result = mask_invalid_output(output, mask, 4)
    assert np.isnan(result[:, :4, 4:]).all()
    assert np.isfinite(result[:, :4, :4]).all()
    assert np.isnan(result).sum() == 64


def test_patch_extraction():
    source = np.arange(256 * 256).reshape(256, 256)
    patch = extract_patch(source, 10, 20, 128)
    assert patch.shape == (128, 128)
    assert patch[0, 0] == source[10, 20]
    assert patch[-1, -1] == source[137, 147]


def test_combined_scl_mask(tmp_path):
    import rasterio
    from src.super_resolution import combined_scl_mask

    scl = np.array([
        [4, 5, 8],
        [3, 9, 0],
        [4, 5, 10],
    ], dtype=np.uint8)

    profile = {
        "driver": "GTiff",
        "height": 3,
        "width": 3,
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:32635",
        "transform": Affine(10, 0, 1000, 0, -10, 2000),
    }

    with rasterio.open(tmp_path / "SCL.tif", "w", **profile) as dst:
        dst.write(scl, 1)

    valid = np.ones((3, 3), dtype=bool)
    valid[2, 0] = False

    result = combined_scl_mask(tmp_path, valid, profile)

    expected = np.array([
        [True, True, False],
        [False, False, False],
        [False, True, False],
    ])

    np.testing.assert_array_equal(result, expected)
