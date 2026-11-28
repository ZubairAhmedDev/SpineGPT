from __future__ import annotations

from typing import Any

import SimpleITK as sitk


TARGET_LEVELS = [
    "L1-L2",
    "L2-L3",
    "L3-L4",
    "L4-L5",
]


def select_lumbar_disc_components(
    components: list[dict[str, Any]],
    *,
    maximum_midpoint_distance_mm: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """
    Select the best disc component for each target
    lumbar level using the midpoint-distance result
    from Stage 20.
    """

    selected = {}

    for level in TARGET_LEVELS:
        candidates = [
            item
            for item in components
            if item[
                "nearest_lumbar_pair"
            ] == level
        ]

        if not candidates:
            raise ValueError(
                f"No disc candidate found for {level}."
            )

        best = min(
            candidates,
            key=lambda item: (
                item[
                    "distance_to_pair_midpoint_mm"
                ]
            ),
        )

        distance = float(
            best[
                "distance_to_pair_midpoint_mm"
            ]
        )

        if distance > maximum_midpoint_distance_mm:
            raise ValueError(
                f"{level}: closest disc is "
                f"{distance:.2f} mm from expected "
                "midpoint, which exceeds the "
                f"{maximum_midpoint_distance_mm:.2f} mm "
                "screening limit."
            )

        selected[level] = best

    labels = [
        int(
            selected[level][
                "component_label"
            ]
        )
        for level in TARGET_LEVELS
    ]

    if len(labels) != len(set(labels)):
        raise ValueError(
            "The same connected component was selected "
            "for more than one disc level."
        )

    return selected


def extract_disc_masks(
    combined_disc_image: sitk.Image,
    selections: dict[str, dict[str, Any]],
) -> dict[str, sitk.Image]:
    """
    Reproduce connected-component labeling and extract
    one binary mask per selected lumbar disc.
    """

    binary = sitk.Cast(
        combined_disc_image > 0,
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

    masks = {}

    for level, selection in selections.items():
        component_label = int(
            selection[
                "component_label"
            ]
        )

        mask = sitk.Cast(
            labels == component_label,
            sitk.sitkUInt8,
        )

        mask.CopyInformation(
            combined_disc_image
        )

        masks[level] = mask

    return masks