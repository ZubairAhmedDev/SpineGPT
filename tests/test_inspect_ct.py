from pathlib import Path
import sys

import numpy as np
import pytest
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from spinepipe.inspect_ct import inspect_ct


def test_inspect_ct_reports_geometry_and_statistics() -> None:
    array = np.arange(
        4 * 5 * 6,
        dtype=np.int16,
    ).reshape(4, 5, 6)

    image = sitk.GetImageFromArray(array)

    image.SetSpacing(
        (0.5, 0.75, 2.0)
    )

    image.SetOrigin(
        (10.0, 20.0, 30.0)
    )

    report = inspect_ct(image)

    assert report["size_xyz"] == (6, 5, 4)

    assert report["numpy_shape_zyx"] == (4, 5, 6)

    assert report["spacing_mm_xyz"] == (
        0.5,
        0.75,
        2.0,
    )

    assert report["field_of_view_mm_xyz"] == pytest.approx(
        (3.0, 3.75, 8.0)
    )

    assert report["center_extent_mm_xyz"] == pytest.approx(
        (2.5, 3.0, 6.0)
    )

    assert report["origin_xyz"] == (
        10.0,
        20.0,
        30.0,
    )

    assert report["voxel_count"] == 120

    assert report["min_intensity"] == 0.0
    assert report["max_intensity"] == 119.0

    assert report[
        "mean_intensity_whole_volume"
    ] == pytest.approx(
        float(array.mean())
    )

    assert report[
        "median_intensity_whole_volume"
    ] == pytest.approx(
        float(np.median(array))
    )

    assert report["possible_padding_value"] is None


def test_inspect_ct_flags_repeated_low_padding_candidate() -> None:
    array = np.zeros(
        (10, 10, 10),
        dtype=np.int16,
    )

    array[:5] = -3024

    image = sitk.GetImageFromArray(array)

    report = inspect_ct(image)

    assert report["min_intensity"] == -3024.0

    assert report["minimum_value_count"] == 500

    assert report["minimum_value_fraction"] == pytest.approx(
        0.5
    )

    assert report["possible_padding_value"] == -3024.0

    assert any(
        "padding" in warning.lower()
        for warning in report["warnings"]
    )


def test_inspect_ct_flags_strong_anisotropy() -> None:
    image = sitk.Image(
        [10, 10, 10],
        sitk.sitkInt16,
    )

    image.SetSpacing(
        (0.3, 0.3, 1.25)
    )

    report = inspect_ct(image)

    assert any(
        "anisotropic" in warning.lower()
        for warning in report["warnings"]
    )


def test_inspect_ct_rejects_2d_image() -> None:
    image = sitk.Image(
        [10, 10],
        sitk.sitkInt16,
    )

    with pytest.raises(
        ValueError,
        match="Expected a 3D image",
    ):
        inspect_ct(image)