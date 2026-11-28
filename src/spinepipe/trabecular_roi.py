from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk


def create_inner_roi(
    body_mask: sitk.Image,
    *,
    minimum_distance_mm: float,
) -> sitk.Image:
    """
    Keep only voxels that are at least a specified
    physical distance inside the vertebral-body boundary.

    Distance is measured in millimeters.
    """

    if body_mask.GetDimension() != 3:
        raise ValueError(
            "Expected a 3D vertebral-body mask."
        )

    if minimum_distance_mm <= 0:
        raise ValueError(
            "minimum_distance_mm must be greater than zero."
        )

    binary = sitk.Cast(
        body_mask > 0,
        sitk.sitkUInt8,
    )

    distance_filter = (
        sitk.SignedMaurerDistanceMapImageFilter()
    )

    distance_filter.SetUseImageSpacing(
    True
)

    distance_filter.SetInsideIsPositive(
    True
)

    distance_filter.SetSquaredDistance(
    False
)

    distance_map = distance_filter.Execute(
        binary
    )

    roi = sitk.Cast(
        distance_map >= minimum_distance_mm,
        sitk.sitkUInt8,
    )

    roi.CopyInformation(
        body_mask
    )

    return roi


def roi_statistics(
    body_mask: sitk.Image,
    roi_mask: sitk.Image,
    *,
    name: str,
    minimum_distance_mm: float,
) -> dict[str, Any]:
    """
    Calculate QC statistics for one candidate
    trabecular inner ROI.
    """

    body_array = sitk.GetArrayViewFromImage(
        body_mask
    )

    roi_array = sitk.GetArrayViewFromImage(
        roi_mask
    )

    body_voxels = int(
        np.count_nonzero(body_array)
    )

    roi_voxels = int(
        np.count_nonzero(roi_array)
    )

    if body_voxels == 0:
        raise ValueError(
            f"{name}: body mask is empty."
        )

    if roi_voxels == 0:
        raise ValueError(
            f"{name}: {minimum_distance_mm} mm ROI is empty."
        )

    voxel_volume_mm3 = float(
        np.prod(
            body_mask.GetSpacing()
        )
    )

    roi_volume_mm3 = (
        roi_voxels
        * voxel_volume_mm3
    )

    component_filter = (
        sitk.ConnectedComponentImageFilter()
    )

    component_filter.SetFullyConnected(
        True
    )

    connected = component_filter.Execute(
        roi_mask
    )

    shape_stats = (
        sitk.LabelShapeStatisticsImageFilter()
    )

    shape_stats.Execute(
        connected
    )

    labels = shape_stats.GetLabels()

    component_sizes = [
        int(
            shape_stats.GetNumberOfPixels(
                label
            )
        )
        for label in labels
    ]

    largest_component = max(
        component_sizes
    )

    largest_fraction = (
        largest_component
        / roi_voxels
    )

    warnings: list[str] = []

    if len(labels) > 1:
        warnings.append(
            f"{name} {minimum_distance_mm} mm ROI "
            f"has {len(labels)} connected components."
        )

    if largest_fraction < 0.99:
        warnings.append(
            f"{name} {minimum_distance_mm} mm ROI: "
            f"largest component contains only "
            f"{largest_fraction:.2%} of voxels."
        )

    return {
        "vertebra": name,
        "minimum_distance_mm": (
            minimum_distance_mm
        ),
        "body_voxels": body_voxels,
        "roi_voxels": roi_voxels,
        "roi_fraction_of_body": (
            roi_voxels / body_voxels
        ),
        "roi_volume_mm3": (
            roi_volume_mm3
        ),
        "roi_volume_ml": (
            roi_volume_mm3 / 1000.0
        ),
        "connected_components": (
            len(labels)
        ),
        "largest_component_fraction": (
            largest_fraction
        ),
        "warnings": warnings,
    }