from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk


def mask_centroid_physical(
    mask_image: sitk.Image,
    *,
    name: str,
) -> tuple[float, float, float]:
    """
    Return the physical-space centroid of a binary mask.
    """

    binary = sitk.Cast(
        mask_image > 0,
        sitk.sitkUInt8,
    )

    stats = (
        sitk.LabelShapeStatisticsImageFilter()
    )

    stats.Execute(binary)

    if not stats.HasLabel(1):
        raise ValueError(
            f"{name}: mask is empty."
        )

    centroid = stats.GetCentroid(1)

    return tuple(
        float(value)
        for value in centroid
    )


def normalize_vector(
    vector: np.ndarray,
) -> np.ndarray:
    """
    Convert a vector to unit length.
    """

    magnitude = float(
        np.linalg.norm(vector)
    )

    if magnitude == 0:
        raise ValueError(
            "Cannot normalize a zero-length vector."
        )

    return vector / magnitude


def analyze_spinal_orientation(
    ct_image: sitk.Image,
    centroids: dict[
        str,
        tuple[float, float, float],
    ],
) -> dict[str, Any]:
    """
    Estimate the global lumbar superior direction
    from the L5-to-L1 centroid vector.
    """

    if "L1" not in centroids:
        raise ValueError("L1 centroid missing.")

    if "L5" not in centroids:
        raise ValueError("L5 centroid missing.")

    l1 = np.asarray(
        centroids["L1"],
        dtype=np.float64,
    )

    l5 = np.asarray(
        centroids["L5"],
        dtype=np.float64,
    )

    #
    # Inferior -> superior direction
    #
    superior_vector = (
        l1 - l5
    )

    superior_unit = normalize_vector(
        superior_vector
    )

    direction_matrix = np.asarray(
        ct_image.GetDirection(),
        dtype=np.float64,
    ).reshape(3, 3)

    orientation_code = (
        sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
            ct_image.GetDirection()
        )
    )

    physical_x = np.array(
        [1.0, 0.0, 0.0]
    )

    physical_y = np.array(
        [0.0, 1.0, 0.0]
    )

    physical_z = np.array(
        [0.0, 0.0, 1.0]
    )

    alignment = {
        "physical_x": float(
            np.dot(
                superior_unit,
                physical_x,
            )
        ),
        "physical_y": float(
            np.dot(
                superior_unit,
                physical_y,
            )
        ),
        "physical_z": float(
            np.dot(
                superior_unit,
                physical_z,
            )
        ),
    }

    return {
        "image_orientation_code": (
            orientation_code
        ),
        "direction_matrix": (
            direction_matrix.tolist()
        ),
        "vertebral_centroids_xyz": {
            level: list(centroid)
            for level, centroid
            in centroids.items()
        },
        "L5_to_L1_vector_xyz": (
            superior_vector.tolist()
        ),
        "superior_unit_vector_xyz": (
            superior_unit.tolist()
        ),
        "alignment_with_physical_axes": (
            alignment
        ),
    }