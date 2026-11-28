from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


def validate_same_geometry(
    reference: sitk.Image,
    mask: sitk.Image,
    *,
    name: str = "mask",
) -> None:
    """Verify that a segmentation mask aligns with the CT geometry."""

    if reference.GetSize() != mask.GetSize():
        raise ValueError(
            f"{name}: size mismatch. "
            f"CT={reference.GetSize()}, mask={mask.GetSize()}"
        )

    if not np.allclose(
        reference.GetSpacing(),
        mask.GetSpacing(),
        atol=1e-6,
    ):
        raise ValueError(
            f"{name}: spacing mismatch. "
            f"CT={reference.GetSpacing()}, "
            f"mask={mask.GetSpacing()}"
        )

    if not np.allclose(
        reference.GetOrigin(),
        mask.GetOrigin(),
        atol=1e-6,
    ):
        raise ValueError(
            f"{name}: origin mismatch."
        )

    if not np.allclose(
        reference.GetDirection(),
        mask.GetDirection(),
        atol=1e-6,
    ):
        raise ValueError(
            f"{name}: direction mismatch."
        )


def mask_center_zyx(
    mask_array: np.ndarray,
) -> tuple[int, int, int]:
    """Return the center voxel of a binary mask in NumPy z,y,x order."""

    coords = np.argwhere(mask_array > 0)

    if coords.size == 0:
        raise ValueError(
            "Segmentation mask is empty."
        )

    center = np.round(
        coords.mean(axis=0)
    ).astype(int)

    return (
        int(center[0]),
        int(center[1]),
        int(center[2]),
    )


def save_segmentation_qc(
    ct_image: sitk.Image,
    masks: dict[str, sitk.Image],
    output_path: Path | str,
    *,
    window_min: float = -500.0,
    window_max: float = 1500.0,
) -> Path:
    """Create CT/mask overlay QC views for vertebral segmentations."""

    if ct_image.GetDimension() != 3:
        raise ValueError(
            "Expected a 3D CT image."
        )

    if not masks:
        raise ValueError(
            "No segmentation masks were supplied."
        )

    for name, mask in masks.items():
        validate_same_geometry(
            ct_image,
            mask,
            name=name,
        )

    output_path = Path(output_path)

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

    vertebra_names = list(masks.keys())

    fig, axes = plt.subplots(
        len(vertebra_names),
        3,
        figsize=(12, 4 * len(vertebra_names)),
    )

    if len(vertebra_names) == 1:
        axes = np.expand_dims(
            axes,
            axis=0,
        )

    for row, name in enumerate(
        vertebra_names
    ):
        mask_array = sitk.GetArrayViewFromImage(
            masks[name]
        )

        z_mid, y_mid, x_mid = mask_center_zyx(
            mask_array
        )

        # AXIAL
        axes[row, 0].imshow(
            ct_array[z_mid, :, :],
            cmap="gray",
            vmin=window_min,
            vmax=window_max,
            origin="lower",
            aspect=spacing_y / spacing_x,
        )

        axes[row, 0].imshow(
            np.ma.masked_where(
                mask_array[z_mid, :, :] == 0,
                mask_array[z_mid, :, :],
            ),
            alpha=0.35,
            origin="lower",
            aspect=spacing_y / spacing_x,
        )

        axes[row, 0].set_title(
            f"{name} | axial | z={z_mid}"
        )

        # CORONAL
        axes[row, 1].imshow(
            ct_array[:, y_mid, :],
            cmap="gray",
            vmin=window_min,
            vmax=window_max,
            origin="lower",
            aspect=spacing_z / spacing_x,
        )

        axes[row, 1].imshow(
            np.ma.masked_where(
                mask_array[:, y_mid, :] == 0,
                mask_array[:, y_mid, :],
            ),
            alpha=0.35,
            origin="lower",
            aspect=spacing_z / spacing_x,
        )

        axes[row, 1].set_title(
            f"{name} | coronal | y={y_mid}"
        )

        # SAGITTAL
        axes[row, 2].imshow(
            ct_array[:, :, x_mid],
            cmap="gray",
            vmin=window_min,
            vmax=window_max,
            origin="lower",
            aspect=spacing_z / spacing_y,
        )

        axes[row, 2].imshow(
            np.ma.masked_where(
                mask_array[:, :, x_mid] == 0,
                mask_array[:, :, x_mid],
            ),
            alpha=0.35,
            origin="lower",
            aspect=spacing_z / spacing_y,
        )

        axes[row, 2].set_title(
            f"{name} | sagittal | x={x_mid}"
        )

        for col in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    fig.suptitle(
        "Lumbar Vertebra Segmentation QC"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path.resolve()