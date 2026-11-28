from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk


def inspect_ct(image: sitk.Image) -> dict[str, Any]:
    """Inspect geometry and voxel statistics of a 3D CT volume.

    This function does not modify the input image.

    Parameters
    ----------
    image:
        Loaded 3D scalar SimpleITK image.

    Returns
    -------
    dict[str, Any]
        Geometry, intensity statistics, possible padding information,
        and validation warnings.

    Raises
    ------
    ValueError
        If the image is not a valid supported 3D scalar image.
    """

    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D image, received {image.GetDimension()}D."
        )

    if image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(
            "Expected a scalar CT image with one value per voxel."
        )

    size = tuple(int(v) for v in image.GetSize())
    spacing = tuple(float(v) for v in image.GetSpacing())
    origin = tuple(float(v) for v in image.GetOrigin())
    direction = tuple(float(v) for v in image.GetDirection())

    if any(v <= 0 for v in size):
        raise ValueError(f"Invalid image size: {size}")

    if any(v <= 0 for v in spacing):
        raise ValueError(f"Invalid voxel spacing: {spacing}")

    field_of_view_mm = tuple(
        size[i] * spacing[i]
        for i in range(3)
    )

    center_extent_mm = tuple(
        (size[i] - 1) * spacing[i]
        for i in range(3)
    )

    # SimpleITK -> NumPy order becomes [z, y, x].
    array = sitk.GetArrayViewFromImage(image)

    if array.size == 0:
        raise ValueError("CT image contains no voxels.")

    warnings: list[str] = []

    non_finite_count = int(
        np.count_nonzero(~np.isfinite(array))
    )

    if non_finite_count > 0:
        warnings.append(
            f"Image contains {non_finite_count} non-finite voxel values."
        )

    finite_values = array[np.isfinite(array)]

    if finite_values.size == 0:
        raise ValueError(
            "CT image contains no finite voxel values."
        )

    min_intensity = float(np.min(finite_values))
    max_intensity = float(np.max(finite_values))
    mean_intensity = float(np.mean(finite_values))
    median_intensity = float(np.median(finite_values))

    min_value_count = int(
        np.count_nonzero(finite_values == min_intensity)
    )

    min_value_fraction = (
        min_value_count / finite_values.size
    )

    possible_padding_value: float | None = None

    # This flags suspicious repeated extreme values.
    # It does NOT prove the value is padding.
    if (
        min_intensity < -1500
        and min_value_fraction >= 0.01
    ):
        possible_padding_value = min_intensity

        warnings.append(
            "A large fraction of voxels share an unusually low minimum "
            f"value ({min_intensity:g}). This may represent scanner or "
            "conversion padding and should be verified visually."
        )

    spacing_ratio = max(spacing) / min(spacing)

    if spacing_ratio >= 3.0:
        warnings.append(
            "Voxel spacing is strongly anisotropic. Sagittal/coronal "
            "visualization or resampling must account for voxel spacing."
        )

    direction_matrix = np.asarray(
        direction,
        dtype=float,
    ).reshape(3, 3)

    direction_is_orthonormal = bool(
        np.allclose(
            direction_matrix.T @ direction_matrix,
            np.eye(3),
            atol=1e-5,
        )
    )

    if not direction_is_orthonormal:
        warnings.append(
            "Direction matrix is not approximately orthonormal. "
            "Spatial metadata should be investigated."
        )

    report: dict[str, Any] = {
        "size_xyz": size,
        "spacing_mm_xyz": spacing,
        "field_of_view_mm_xyz": field_of_view_mm,
        "center_extent_mm_xyz": center_extent_mm,
        "origin_xyz": origin,
        "direction": direction,
        "direction_is_orthonormal": direction_is_orthonormal,
        "pixel_type": image.GetPixelIDTypeAsString(),
        "voxel_count": int(array.size),
        "numpy_shape_zyx": tuple(int(v) for v in array.shape),
        "min_intensity": min_intensity,
        "max_intensity": max_intensity,
        "mean_intensity_whole_volume": mean_intensity,
        "median_intensity_whole_volume": median_intensity,
        "minimum_value_count": min_value_count,
        "minimum_value_fraction": float(min_value_fraction),
        "possible_padding_value": possible_padding_value,
        "non_finite_count": non_finite_count,
        "warnings": warnings,
    }

    return report