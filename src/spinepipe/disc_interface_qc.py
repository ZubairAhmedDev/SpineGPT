from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt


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

    stats.Execute(
        binary
    )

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
    Crop all images to a shared local region.

    This keeps the distance-transform calculation
    memory-efficient.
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

    cropped = []

    for image in images:
        cropped.append(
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
        )

    return cropped


def _physical_projections(
    image: sitk.Image,
    indices_zyx: np.ndarray,
    superior_vector: np.ndarray,
) -> np.ndarray:
    """
    Convert NumPy voxel indices z,y,x to physical
    XYZ positions and project them onto the
    superior-inferior axis.
    """

    spacing = np.asarray(
        image.GetSpacing(),
        dtype=np.float64,
    )

    origin = np.asarray(
        image.GetOrigin(),
        dtype=np.float64,
    )

    direction = np.asarray(
        image.GetDirection(),
        dtype=np.float64,
    ).reshape(3, 3)

    indices_xyz = indices_zyx[
        :,
        [2, 1, 0]
    ].astype(
        np.float64
    )

    scaled = (
        indices_xyz
        * spacing
    )

    physical = (
        origin
        + scaled @ direction.T
    )

    return (
        physical
        @ superior_vector
    )


def _distance_summary(
    distances: np.ndarray,
) -> dict[str, float]:
    if distances.size == 0:
        raise ValueError(
            "No interface voxels available."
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
        "fraction_within_2_mm": float(
            np.mean(
                distances <= 2.0
            )
        ),
    }


def analyze_disc_interface(
    *,
    upper_body: sitk.Image,
    lower_body: sitk.Image,
    disc: sitk.Image,
    superior_vector: list[float],
) -> dict[str, Any]:
    """
    Quantify proximity of a disc to the vertebral
    body above and below it.

    The disc is divided into superior and inferior
    halves using the patient-specific spinal axis.
    """

    upper_body, lower_body, disc = (
        _union_crop(
            [
                upper_body,
                lower_body,
                disc,
            ],
            margin_mm=5.0,
        )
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

    voxel_volume_mm3 = float(
        np.prod(spacing_xyz)
    )

    #
    # For points outside a vertebral body, these
    # maps give Euclidean distance to the nearest
    # body voxel in physical millimetres.
    #
    upper_distance = (
        distance_transform_edt(
            ~upper,
            sampling=sampling_zyx,
        )
    )

    lower_distance = (
        distance_transform_edt(
            ~lower,
            sampling=sampling_zyx,
        )
    )

    disc_indices = np.argwhere(
        disc_array
    )

    superior = np.asarray(
        superior_vector,
        dtype=np.float64,
    )

    superior /= np.linalg.norm(
        superior
    )

    projections = _physical_projections(
        disc,
        disc_indices,
        superior,
    )

    center_projection = float(
        np.median(
            projections
        )
    )

    upper_half_selector = (
        projections
        >= center_projection
    )

    lower_half_selector = (
        projections
        < center_projection
    )

    upper_half_indices = (
        disc_indices[
            upper_half_selector
        ]
    )

    lower_half_indices = (
        disc_indices[
            lower_half_selector
        ]
    )

    upper_distances = upper_distance[
        upper_half_indices[:, 0],
        upper_half_indices[:, 1],
        upper_half_indices[:, 2],
    ]

    lower_distances = lower_distance[
        lower_half_indices[:, 0],
        lower_half_indices[:, 1],
        lower_half_indices[:, 2],
    ]

    upper_overlap_voxels = int(
        np.count_nonzero(
            disc_array & upper
        )
    )

    lower_overlap_voxels = int(
        np.count_nonzero(
            disc_array & lower
        )
    )

    return {
        "disc_voxel_count": int(
            np.count_nonzero(
                disc_array
            )
        ),
        "disc_volume_ml": float(
            np.count_nonzero(
                disc_array
            )
            * voxel_volume_mm3
            / 1000.0
        ),
        "upper_interface": {
            "disc_half_voxel_count": int(
                len(
                    upper_half_indices
                )
            ),
            "overlap_voxel_count": (
                upper_overlap_voxels
            ),
            "overlap_volume_mm3": float(
                upper_overlap_voxels
                * voxel_volume_mm3
            ),
            **_distance_summary(
                upper_distances
            ),
        },
        "lower_interface": {
            "disc_half_voxel_count": int(
                len(
                    lower_half_indices
                )
            ),
            "overlap_voxel_count": (
                lower_overlap_voxels
            ),
            "overlap_volume_mm3": float(
                lower_overlap_voxels
                * voxel_volume_mm3
            ),
            **_distance_summary(
                lower_distances
            ),
        },
    }