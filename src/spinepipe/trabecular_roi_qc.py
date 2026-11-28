from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

from spinepipe.segmentation_qc import validate_same_geometry


def mask_center_zyx(
    mask_image: sitk.Image,
) -> tuple[int, int, int]:
    """
    Return the center of a mask in NumPy z,y,x coordinates.
    """

    array = sitk.GetArrayViewFromImage(
        mask_image
    )

    coords = np.argwhere(
        array > 0
    )

    if coords.size == 0:
        raise ValueError(
            "Mask is empty."
        )

    center = np.round(
        coords.mean(axis=0)
    ).astype(int)

    return (
        int(center[0]),
        int(center[1]),
        int(center[2]),
    )


def save_trabecular_roi_qc(
    ct_image: sitk.Image,
    body_masks: dict[str, sitk.Image],
    roi_masks: dict[
        str,
        dict[str, sitk.Image],
    ],
    output_path: Path | str,
    *,
    distances: tuple[str, ...] = (
        "2mm",
        "3mm",
        "4mm",
    ),
    window_min: float = -300.0,
    window_max: float = 1500.0,
) -> Path:
    """
    Compare candidate trabecular ROIs.

    For each vertebra, all ROI candidates are shown
    on exactly the same axial and sagittal CT slices.
    """

    if not body_masks:
        raise ValueError(
            "No vertebral body masks supplied."
        )

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ct_array = sitk.GetArrayViewFromImage(
        ct_image
    )

    spacing_x, spacing_y, spacing_z = (
        ct_image.GetSpacing()
    )

    levels = list(
        body_masks.keys()
    )

    columns_per_distance = 2

    fig, axes = plt.subplots(
        len(levels),
        len(distances)
        * columns_per_distance,
        figsize=(18, 4 * len(levels)),
    )

    if len(levels) == 1:
        axes = np.expand_dims(
            axes,
            axis=0,
        )

    for row, level in enumerate(
        levels
    ):
        body_mask = body_masks[
            level
        ]

        validate_same_geometry(
            ct_image,
            body_mask,
            name=f"{level}_body",
        )

        z_mid, y_mid, x_mid = (
            mask_center_zyx(
                body_mask
            )
        )

        for distance_index, distance in enumerate(
            distances
        ):
            roi = roi_masks[
                level
            ][
                distance
            ]

            validate_same_geometry(
                ct_image,
                roi,
                name=f"{level}_{distance}",
            )

            roi_array = (
                sitk.GetArrayViewFromImage(
                    roi
                )
            )

            axial_col = (
                distance_index * 2
            )

            sagittal_col = (
                axial_col + 1
            )

            #
            # AXIAL
            #
            axes[
                row,
                axial_col,
            ].imshow(
                ct_array[
                    z_mid,
                    :,
                    :,
                ],
                cmap="gray",
                vmin=window_min,
                vmax=window_max,
                origin="lower",
                aspect=spacing_y / spacing_x,
            )

            axes[
                row,
                axial_col,
            ].imshow(
                np.ma.masked_where(
                    roi_array[
                        z_mid,
                        :,
                        :,
                    ] == 0,
                    roi_array[
                        z_mid,
                        :,
                        :,
                    ],
                ),
                alpha=0.4,
                origin="lower",
                aspect=spacing_y / spacing_x,
            )

            axes[
                row,
                axial_col,
            ].set_title(
                f"{level} {distance}\nAxial"
            )

            #
            # SAGITTAL
            #
            axes[
                row,
                sagittal_col,
            ].imshow(
                ct_array[
                    :,
                    :,
                    x_mid,
                ],
                cmap="gray",
                vmin=window_min,
                vmax=window_max,
                origin="lower",
                aspect=spacing_z / spacing_y,
            )

            axes[
                row,
                sagittal_col,
            ].imshow(
                np.ma.masked_where(
                    roi_array[
                        :,
                        :,
                        x_mid,
                    ] == 0,
                    roi_array[
                        :,
                        :,
                        x_mid,
                    ],
                ),
                alpha=0.4,
                origin="lower",
                aspect=spacing_z / spacing_y,
            )

            axes[
                row,
                sagittal_col,
            ].set_title(
                f"{level} {distance}\nSagittal"
            )

        for col in range(
            len(distances) * 2
        ):
            axes[
                row,
                col,
            ].set_xticks([])

            axes[
                row,
                col,
            ].set_yticks([])

    fig.suptitle(
        "Trabecular ROI Candidate QC — 2 mm vs 3 mm vs 4 mm",
        fontsize=16,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path.resolve()