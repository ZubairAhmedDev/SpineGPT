from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk


def normalize_vector(
    vector: np.ndarray,
) -> np.ndarray:
    magnitude = float(
        np.linalg.norm(vector)
    )

    if magnitude == 0:
        raise ValueError(
            "Cannot normalize zero vector."
        )

    return vector / magnitude


def analyze_disc_components(
    disc_image: sitk.Image,
    *,
    superior_vector: list[float],
    vertebral_centroids: dict[
        str,
        list[float],
    ],
) -> list[dict[str, Any]]:
    """
    Find connected disc components and describe
    their physical location and volume.
    """

    binary = sitk.Cast(
        disc_image > 0,
        sitk.sitkUInt8,
    )

    connected_filter = (
        sitk.ConnectedComponentImageFilter()
    )

    connected_filter.SetFullyConnected(
        True
    )

    labels = connected_filter.Execute(
        binary
    )

    stats = (
        sitk.LabelShapeStatisticsImageFilter()
    )

    stats.Execute(
        labels
    )

    spacing = np.asarray(
        disc_image.GetSpacing(),
        dtype=np.float64,
    )

    voxel_volume_mm3 = float(
        np.prod(spacing)
    )

    superior = normalize_vector(
        np.asarray(
            superior_vector,
            dtype=np.float64,
        )
    )

    #
    # Compute expected locations of the four
    # lumbar intervertebral discs.
    #
    lumbar_pairs = [
        ("L1", "L2"),
        ("L2", "L3"),
        ("L3", "L4"),
        ("L4", "L5"),
    ]

    expected_disc_positions = {}

    for upper, lower in lumbar_pairs:
        upper_centroid = np.asarray(
            vertebral_centroids[
                upper
            ],
            dtype=np.float64,
        )

        lower_centroid = np.asarray(
            vertebral_centroids[
                lower
            ],
            dtype=np.float64,
        )

        midpoint = (
            upper_centroid
            + lower_centroid
        ) / 2.0

        projection = float(
            np.dot(
                midpoint,
                superior,
            )
        )

        expected_disc_positions[
            f"{upper}-{lower}"
        ] = projection

    components = []

    for label in stats.GetLabels():
        voxel_count = int(
            stats.GetNumberOfPixels(
                label
            )
        )

        centroid = np.asarray(
            stats.GetCentroid(
                label
            ),
            dtype=np.float64,
        )

        volume_mm3 = (
            voxel_count
            * voxel_volume_mm3
        )

        projection = float(
            np.dot(
                centroid,
                superior,
            )
        )

        nearest_pair = None
        nearest_distance = None

        for (
            pair,
            expected_projection,
        ) in expected_disc_positions.items():
            distance = abs(
                projection
                - expected_projection
            )

            if (
                nearest_distance is None
                or distance < nearest_distance
            ):
                nearest_distance = distance
                nearest_pair = pair

        components.append(
            {
                "component_label": int(
                    label
                ),
                "voxel_count": (
                    voxel_count
                ),
                "volume_mm3": float(
                    volume_mm3
                ),
                "volume_ml": float(
                    volume_mm3
                    / 1000.0
                ),
                "centroid_xyz_mm": [
                    float(value)
                    for value
                    in centroid
                ],
                "superior_axis_projection_mm": (
                    projection
                ),
                "nearest_lumbar_pair": (
                    nearest_pair
                ),
                "distance_to_pair_midpoint_mm": (
                    float(
                        nearest_distance
                    )
                    if nearest_distance
                    is not None
                    else None
                ),
            }
        )

    #
    # Sort superior -> inferior.
    #
    components.sort(
        key=lambda item: (
            item[
                "superior_axis_projection_mm"
            ]
        ),
        reverse=True,
    )

    return components
