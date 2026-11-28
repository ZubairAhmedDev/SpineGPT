from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import SimpleITK as sitk
def save_orthogonal_views(
    image: sitk.Image,
    output_path: Path | str,
    *,
    window_min: float = -1000.0,
    window_max: float = 1500.0,
) -> Path:
    """Save center axial-like, coronal-like, and sagittal-like CT views.

    The original image is not modified.

    Parameters
    ----------
    image:
        Loaded 3D scalar SimpleITK image.

    output_path:
        PNG file where the visualization will be written.

    window_min:
        Lower CT intensity used for display.

    window_max:
        Upper CT intensity used for display.

    Returns
    -------
    Path
        Resolved path to the generated PNG.
    """

    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D image, received {image.GetDimension()}D."
        )

    if image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(
            "Expected a scalar image with one value per voxel."
        )

    if window_min >= window_max:
        raise ValueError(
            "window_min must be smaller than window_max."
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # SimpleITK -> NumPy indexing order:
    #
    # [z, y, x]
    #
    # This is different from image.GetSize(),
    # which reports (x, y, z).
    array = sitk.GetArrayViewFromImage(image)

    z_size, y_size, x_size = array.shape

    z_mid = z_size // 2
    y_mid = y_size // 2
    x_mid = x_size // 2

    spacing_x, spacing_y, spacing_z = image.GetSpacing()

    # Center slices.
    axial = array[z_mid, :, :]
    coronal = array[:, y_mid, :]
    sagittal = array[:, :, x_mid]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6),
    )

    # Axial-like view:
    # horizontal = x
    # vertical   = y
    axes[0].imshow(
        axial,
        cmap="gray",
        vmin=window_min,
        vmax=window_max,
        origin="lower",
        aspect=spacing_y / spacing_x,
    )

    axes[0].set_title(
        f"Axial-like | z={z_mid}"
    )

    # Coronal-like view:
    # horizontal = x
    # vertical   = z
    axes[1].imshow(
        coronal,
        cmap="gray",
        vmin=window_min,
        vmax=window_max,
        origin="lower",
        aspect=spacing_z / spacing_x,
    )

    axes[1].set_title(
        f"Coronal-like | y={y_mid}"
    )

    # Sagittal-like view:
    # horizontal = y
    # vertical   = z
    axes[2].imshow(
        sagittal,
        cmap="gray",
        vmin=window_min,
        vmax=window_max,
        origin="lower",
        aspect=spacing_z / spacing_y,
    )

    axes[2].set_title(
        f"Sagittal-like | x={x_mid}"
    )

    for axis in axes:
        axis.set_xlabel("Voxel axis")
        axis.set_ylabel("Voxel axis")

    fig.suptitle(
        "CT Orthogonal Sanity-Check Views"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path.resolve()


def save_padding_check(
    image: sitk.Image,
    output_path: Path | str,
    *,
    candidate_value: float,
) -> Path:
    """Visualize where a candidate CT padding value occurs.

    This function does not remove or modify the candidate values.
    It only displays their spatial distribution.

    Parameters
    ----------
    image:
        Loaded 3D scalar SimpleITK image.

    output_path:
        PNG file where the padding visualization will be written.

    candidate_value:
        Intensity suspected to represent padding.

    Returns
    -------
    Path
        Resolved path to the generated PNG.
    """

    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D image, received {image.GetDimension()}D."
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    array = sitk.GetArrayViewFromImage(image)

    # True wherever the CT contains the suspected padding value.
    padding_mask = array == candidate_value

    z_mid = padding_mask.shape[0] // 2
    y_mid = padding_mask.shape[1] // 2
    x_mid = padding_mask.shape[2] // 2

    spacing_x, spacing_y, spacing_z = image.GetSpacing()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6),
    )

    axes[0].imshow(
        padding_mask[z_mid, :, :],
        cmap="gray",
        origin="lower",
        aspect=spacing_y / spacing_x,
    )

    axes[0].set_title(
        f"Padding candidate | Axial | {candidate_value:g}"
    )

    axes[1].imshow(
        padding_mask[:, y_mid, :],
        cmap="gray",
        origin="lower",
        aspect=spacing_z / spacing_x,
    )

    axes[1].set_title(
        "Padding candidate | Coronal"
    )

    axes[2].imshow(
        padding_mask[:, :, x_mid],
        cmap="gray",
        origin="lower",
        aspect=spacing_z / spacing_y,
    )

    axes[2].set_title(
        "Padding candidate | Sagittal"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path.resolve()