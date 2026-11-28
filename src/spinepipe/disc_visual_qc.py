from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


def _load_binary(
    path: Path,
) -> tuple[sitk.Image, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing mask: {path}"
        )

    image = sitk.ReadImage(
        str(path)
    )

    array = (
        sitk.GetArrayFromImage(
            image
        ) > 0
    )

    return image, array


def _check_geometry(
    reference: sitk.Image,
    other: sitk.Image,
    *,
    name: str,
) -> None:
    if reference.GetSize() != other.GetSize():
        raise ValueError(
            f"{name}: image size mismatch."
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


def create_disc_qc_figure(
    *,
    upper_body_path: Path,
    lower_body_path: Path,
    disc_path: Path,
    level_name: str,
    output_path: Path,
) -> Path:
    """
    Create axial, coronal-like and sagittal-like
    overlays showing a disc between its adjacent
    vertebral bodies.
    """

    upper_image, upper = _load_binary(
        upper_body_path
    )

    lower_image, lower = _load_binary(
        lower_body_path
    )

    disc_image, disc = _load_binary(
        disc_path
    )

    _check_geometry(
        upper_image,
        lower_image,
        name="lower vertebra",
    )

    _check_geometry(
        upper_image,
        disc_image,
        name="disc",
    )

    if not np.any(disc):
        raise ValueError(
            f"{level_name}: disc mask is empty."
        )

    #
    # NumPy coordinates are z, y, x.
    #
    disc_indices = np.argwhere(
        disc
    )

    center_zyx = np.rint(
        np.mean(
            disc_indices,
            axis=0,
        )
    ).astype(int)

    z, y, x = (
        int(center_zyx[0]),
        int(center_zyx[1]),
        int(center_zyx[2]),
    )

    spacing_xyz = np.asarray(
        disc_image.GetSpacing(),
        dtype=float,
    )

    sx, sy, sz = (
        spacing_xyz[0],
        spacing_xyz[1],
        spacing_xyz[2],
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 6),
    )

    #
    # Axial-like: array[z, y, x]
    #
    axes[0].imshow(
        upper[z],
        cmap="Blues",
        alpha=0.55,
        origin="lower",
        aspect=sx / sy,
    )

    axes[0].imshow(
        lower[z],
        cmap="Greens",
        alpha=0.55,
        origin="lower",
        aspect=sx / sy,
    )

    axes[0].imshow(
        np.ma.masked_where(
            ~disc[z],
            disc[z],
        ),
        cmap="Reds",
        alpha=0.75,
        origin="lower",
        aspect=sx / sy,
    )

    axes[0].set_title(
        "Axial-like"
    )

    #
    # Coronal-like: array[z, y, x]
    # hold y fixed -> z/x
    #
    axes[1].imshow(
        upper[:, y, :],
        cmap="Blues",
        alpha=0.55,
        origin="lower",
        aspect=sx / sz,
    )

    axes[1].imshow(
        lower[:, y, :],
        cmap="Greens",
        alpha=0.55,
        origin="lower",
        aspect=sx / sz,
    )

    axes[1].imshow(
        np.ma.masked_where(
            ~disc[:, y, :],
            disc[:, y, :],
        ),
        cmap="Reds",
        alpha=0.75,
        origin="lower",
        aspect=sx / sz,
    )

    axes[1].set_title(
        "Coronal-like"
    )

    #
    # Sagittal-like:
    # hold x fixed -> z/y
    #
    axes[2].imshow(
        upper[:, :, x],
        cmap="Blues",
        alpha=0.55,
        origin="lower",
        aspect=sy / sz,
    )

    axes[2].imshow(
        lower[:, :, x],
        cmap="Greens",
        alpha=0.55,
        origin="lower",
        aspect=sy / sz,
    )

    axes[2].imshow(
        np.ma.masked_where(
            ~disc[:, :, x],
            disc[:, :, x],
        ),
        cmap="Reds",
        alpha=0.75,
        origin="lower",
        aspect=sy / sz,
    )

    axes[2].set_title(
        "Sagittal-like"
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        (
            f"{level_name} Disc QC\n"
            "Upper vertebra = blue | "
            "Lower vertebra = green | "
            "Disc = red"
        ),
        fontsize=14,
    )

    fig.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path.resolve()