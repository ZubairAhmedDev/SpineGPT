from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk

from spinepipe.segmentation_qc import validate_same_geometry


def analyze_segmentation(
    ct_image: sitk.Image,
    mask_image: sitk.Image,
    *,
    name: str,
) -> dict[str, Any]:
    """
    Calculate basic integrity and physical statistics
    for one vertebral segmentation mask.
    """

    validate_same_geometry(
        ct_image,
        mask_image,
        name=name,
    )

    mask_array = sitk.GetArrayViewFromImage(
        mask_image
    )

    unique_values = np.unique(mask_array)

    nonzero_voxels = int(
        np.count_nonzero(mask_array)
    )

    if nonzero_voxels == 0:
        raise ValueError(
            f"{name}: segmentation mask is empty."
        )

    binary_image = sitk.Cast(
        mask_image > 0,
        sitk.sitkUInt8,
    )

    #
    # Shape statistics for the whole vertebra.
    #
    shape_stats = (
        sitk.LabelShapeStatisticsImageFilter()
    )

    shape_stats.Execute(binary_image)

    voxel_count = int(
        shape_stats.GetNumberOfPixels(1)
    )

    volume_mm3 = float(
        shape_stats.GetPhysicalSize(1)
    )

    volume_ml = volume_mm3 / 1000.0

    centroid_xyz = tuple(
        float(value)
        for value in shape_stats.GetCentroid(1)
    )

    bounding_box = shape_stats.GetBoundingBox(1)

    bbox_index_xyz = tuple(
        int(value)
        for value in bounding_box[:3]
    )

    bbox_size_voxels_xyz = tuple(
        int(value)
        for value in bounding_box[3:]
    )

    spacing = ct_image.GetSpacing()

    bbox_size_mm_xyz = tuple(
        float(
            bbox_size_voxels_xyz[i]
            * spacing[i]
        )
        for i in range(3)
    )

    #
    # Connected-component analysis.
    #
    component_filter = (
        sitk.ConnectedComponentImageFilter()
    )

    component_filter.SetFullyConnected(True)

    component_image = component_filter.Execute(
        binary_image
    )

    component_stats = (
        sitk.LabelShapeStatisticsImageFilter()
    )

    component_stats.Execute(
        component_image
    )

    component_labels = (
        component_stats.GetLabels()
    )

    component_sizes = [
        int(
            component_stats.GetNumberOfPixels(
                label
            )
        )
        for label in component_labels
    ]

    number_of_components = len(
        component_sizes
    )

    largest_component_voxels = max(
        component_sizes
    )

    largest_component_fraction = (
        largest_component_voxels
        / voxel_count
    )

    warnings: list[str] = []

    if number_of_components > 1:
        warnings.append(
            f"{name} contains "
            f"{number_of_components} connected components."
        )

    if largest_component_fraction < 0.99:
        warnings.append(
            f"{name}: largest connected component "
            f"contains only "
            f"{largest_component_fraction:.2%} "
            f"of segmented voxels."
        )

    if not set(unique_values.tolist()).issubset(
        {0, 1}
    ):
        warnings.append(
            f"{name} is not strictly binary. "
            f"Values found: {unique_values.tolist()}"
        )

    return {
        "vertebra": name,
        "voxel_count": voxel_count,
        "volume_mm3": volume_mm3,
        "volume_ml": volume_ml,
        "centroid_physical_xyz": centroid_xyz,
        "bounding_box_index_xyz": bbox_index_xyz,
        "bounding_box_size_voxels_xyz": (
            bbox_size_voxels_xyz
        ),
        "bounding_box_size_mm_xyz": (
            bbox_size_mm_xyz
        ),
        "connected_components": (
            number_of_components
        ),
        "largest_component_voxels": (
            largest_component_voxels
        ),
        "largest_component_fraction": (
            largest_component_fraction
        ),
        "unique_values": (
            unique_values.tolist()
        ),
        "warnings": warnings,
    }