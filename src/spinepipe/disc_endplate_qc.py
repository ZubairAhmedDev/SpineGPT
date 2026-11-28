from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk

from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    generate_binary_structure,
)


def _validate_geometry(
    reference: sitk.Image,
    other: sitk.Image,
    *,
    name: str,
) -> None:
    if reference.GetSize() != other.GetSize():
        raise ValueError(
            f"{name}: size mismatch."
        )

    if not np.allclose(
        reference.GetSpacing(),
        other.GetSpacing(),
    ):
        raise ValueError(
            f"{name}: spacing mismatch."
        )

    if not np.allclose(
        reference.GetOrigin(),
        other.GetOrigin(),
    ):
        raise ValueError(
            f"{name}: origin mismatch."
        )

    if not np.allclose(
        reference.GetDirection(),
        other.GetDirection(),
    ):
        raise ValueError(
            f"{name}: direction mismatch."
        )


def _bounding_box(
    image: sitk.Image,
) -> tuple[int, int, int, int, int, int]:
    binary = sitk.Cast(
        image > 0,
        sitk.sitkUInt8,
    )

    stats = (
        sitk.LabelShapeStatisticsImageFilter()
    )

    stats.Execute(binary)

    if not stats.HasLabel(1):
        raise ValueError(
            "Mask is empty."
        )

    return tuple(
        int(value)
        for value
        in stats.GetBoundingBox(1)
    )


def _union_crop(
    images: list[sitk.Image],
    *,
    margin_mm: float = 5.0,
) -> list[sitk.Image]:
    """
    Crop all masks to the same local region.
    """

    reference = images[0]

    for index, image in enumerate(
        images[1:],
        start=1,
    ):
        _validate_geometry(
            reference,
            image,
            name=f"image {index}",
        )

    boxes = [
        _bounding_box(image)
        for image in images
    ]

    starts = np.asarray(
        [
            [
                box[0],
                box[1],
                box[2],
            ]
            for box in boxes
        ],
        dtype=int,
    )

    ends = np.asarray(
        [
            [
                box[0] + box[3],
                box[1] + box[4],
                box[2] + box[5],
            ]
            for box in boxes
        ],
        dtype=int,
    )

    minimum = np.min(
        starts,
        axis=0,
    )

    maximum = np.max(
        ends,
        axis=0,
    )

    spacing = np.asarray(
        reference.GetSpacing(),
        dtype=float,
    )

    margin_voxels = np.ceil(
        margin_mm / spacing
    ).astype(int)

    image_size = np.asarray(
        reference.GetSize(),
        dtype=int,
    )

    minimum = np.maximum(
        minimum - margin_voxels,
        0,
    )

    maximum = np.minimum(
        maximum + margin_voxels,
        image_size,
    )

    roi_size = (
        maximum - minimum
    ).astype(int)

    return [
        sitk.RegionOfInterest(
            image,
            size=[
                int(value)
                for value in roi_size
            ],
            index=[
                int(value)
                for value in minimum
            ],
        )
        for image in images
    ]


def _surface_voxels(
    mask: np.ndarray,
) -> np.ndarray:
    """
    Return the one-voxel-thick boundary
    of a binary 3-D mask.
    """

    structure = generate_binary_structure(
        3,
        1,
    )

    eroded = binary_erosion(
        mask,
        structure=structure,
        border_value=0,
    )

    return (
        mask
        & ~eroded
    )


def _summarize_distances(
    distances: np.ndarray,
) -> dict[str, float]:
    if distances.size == 0:
        raise ValueError(
            "No interface surface voxels found."
        )

    return {
        "minimum_mm": float(
            np.min(distances)
        ),
        "p10_mm": float(
            np.percentile(
                distances,
                10,
            )
        ),
        "p25_mm": float(
            np.percentile(
                distances,
                25,
            )
        ),
        "median_mm": float(
            np.median(distances)
        ),
        "p75_mm": float(
            np.percentile(
                distances,
                75,
            )
        ),
        "fraction_within_0_5_mm": float(
            np.mean(
                distances <= 0.5
            )
        ),
        "fraction_within_1_mm": float(
            np.mean(
                distances <= 1.0
            )
        ),
        "fraction_within_1_5_mm": float(
            np.mean(
                distances <= 1.5
            )
        ),
        "fraction_within_2_mm": float(
            np.mean(
                distances <= 2.0
            )
        ),
    }


def analyze_disc_surface_interfaces(
    *,
    upper_body: sitk.Image,
    lower_body: sitk.Image,
    disc: sitk.Image,
) -> dict[str, Any]:
    """
    Measure distances from the outer disc surface
    to the adjacent vertebral bodies.

    Each disc-surface voxel is classified as belonging
    to the upper or lower interface based on which
    vertebral body is closer.
    """

    (
        upper_body,
        lower_body,
        disc,
    ) = _union_crop(
        [
            upper_body,
            lower_body,
            disc,
        ],
        margin_mm=5.0,
    )

    upper = (
        sitk.GetArrayFromImage(
            upper_body
        ) > 0
    )

    lower = (
        sitk.GetArrayFromImage(
            lower_body
        ) > 0
    )

    disc_array = (
        sitk.GetArrayFromImage(
            disc
        ) > 0
    )

    if not np.any(disc_array):
        raise ValueError(
            "Disc mask is empty."
        )

    spacing_xyz = np.asarray(
        disc.GetSpacing(),
        dtype=np.float64,
    )

    sampling_zyx = (
        float(spacing_xyz[2]),
        float(spacing_xyz[1]),
        float(spacing_xyz[0]),
    )

    disc_surface = _surface_voxels(
        disc_array
    )

    surface_indices = np.argwhere(
        disc_surface
    )

    if len(surface_indices) == 0:
        raise ValueError(
            "Disc surface is empty."
        )

    #
    # Distance to each adjacent vertebral body.
    #
    upper_distance_map = (
        distance_transform_edt(
            ~upper,
            sampling=sampling_zyx,
        )
    )

    lower_distance_map = (
        distance_transform_edt(
            ~lower,
            sampling=sampling_zyx,
        )
    )

    upper_distances_all = (
        upper_distance_map[
            surface_indices[:, 0],
            surface_indices[:, 1],
            surface_indices[:, 2],
        ]
    )

    lower_distances_all = (
        lower_distance_map[
            surface_indices[:, 0],
            surface_indices[:, 1],
            surface_indices[:, 2],
        ]
    )

    #
    # Whichever vertebra is closer determines
    # which interface this surface voxel belongs to.
    #
    upper_selector = (
        upper_distances_all
        <= lower_distances_all
    )

    lower_selector = (
        ~upper_selector
    )

    upper_interface_distances = (
        upper_distances_all[
            upper_selector
        ]
    )

    lower_interface_distances = (
        lower_distances_all[
            lower_selector
        ]
    )

    upper_overlap = int(
        np.count_nonzero(
            disc_surface
            & upper
        )
    )

    lower_overlap = int(
        np.count_nonzero(
            disc_surface
            & lower
        )
    )

    return {
        "disc_surface_voxel_count": int(
            np.count_nonzero(
                disc_surface
            )
        ),
        "upper_interface": {
            "surface_voxel_count": int(
                np.count_nonzero(
                    upper_selector
                )
            ),
            "overlap_surface_voxel_count": (
                upper_overlap
            ),
            **_summarize_distances(
                upper_interface_distances
            ),
        },
        "lower_interface": {
            "surface_voxel_count": int(
                np.count_nonzero(
                    lower_selector
                )
            ),
            "overlap_surface_voxel_count": (
                lower_overlap
            ),
            **_summarize_distances(
                lower_interface_distances
            ),
        },
    }