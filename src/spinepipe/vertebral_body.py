from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk

from spinepipe.segmentation_qc import validate_same_geometry


def build_level_body_mask(
    full_vertebra_mask: sitk.Image,
    body_mask: sitk.Image,
    *,
    name: str,
) -> sitk.Image:
    """
    Intersect one level-specific vertebra mask with the
    combined vertebral-body segmentation.

    Example:
        L3 full vertebra ∩ all vertebral bodies
        -> L3 vertebral body
    """

    validate_same_geometry(
        full_vertebra_mask,
        body_mask,
        name=f"{name}_body",
    )

    full_binary = sitk.Cast(
        full_vertebra_mask > 0,
        sitk.sitkUInt8,
    )

    body_binary = sitk.Cast(
        body_mask > 0,
        sitk.sitkUInt8,
    )

    result = sitk.And(
        full_binary,
        body_binary,
    )

    result.CopyInformation(
        full_vertebra_mask
    )

    return result


def body_mask_statistics(
    full_vertebra_mask: sitk.Image,
    body_mask: sitk.Image,
    *,
    name: str,
) -> dict[str, Any]:
    """
    Calculate basic QC statistics for one vertebral-body mask.
    """

    validate_same_geometry(
        full_vertebra_mask,
        body_mask,
        name=name,
    )

    full_array = sitk.GetArrayViewFromImage(
        full_vertebra_mask
    )

    body_array = sitk.GetArrayViewFromImage(
        body_mask
    )

    full_voxels = int(
        np.count_nonzero(full_array)
    )

    body_voxels = int(
        np.count_nonzero(body_array)
    )

    if body_voxels == 0:
        raise ValueError(
            f"{name}: resulting body mask is empty."
        )

    voxel_volume_mm3 = float(
        np.prod(
            body_mask.GetSpacing()
        )
    )

    body_volume_mm3 = (
        body_voxels
        * voxel_volume_mm3
    )

    body_fraction = (
        body_voxels
        / full_voxels
    )

    component_filter = (
        sitk.ConnectedComponentImageFilter()
    )

    component_filter.SetFullyConnected(
        True
    )

    connected = component_filter.Execute(
        sitk.Cast(
            body_mask > 0,
            sitk.sitkUInt8,
        )
    )

    stats = (
        sitk.LabelShapeStatisticsImageFilter()
    )

    stats.Execute(
        connected
    )

    labels = stats.GetLabels()

    component_sizes = [
        int(
            stats.GetNumberOfPixels(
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
        / body_voxels
    )

    warnings: list[str] = []

    if len(labels) > 1:
        warnings.append(
            f"{name} has {len(labels)} connected components."
        )

    if largest_fraction < 0.99:
        warnings.append(
            f"{name}: largest component contains only "
            f"{largest_fraction:.2%} of body voxels."
        )

    return {
        "vertebra": name,
        "full_vertebra_voxels": full_voxels,
        "body_voxels": body_voxels,
        "body_fraction_of_full_vertebra": (
            body_fraction
        ),
        "body_volume_mm3": (
            body_volume_mm3
        ),
        "body_volume_ml": (
            body_volume_mm3 / 1000.0
        ),
        "connected_components": (
            len(labels)
        ),
        "largest_component_fraction": (
            largest_fraction
        ),
        "warnings": warnings,
    }